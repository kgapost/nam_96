"""
A deterministic "virtual amp" simulated at 768 kHz (16x oversampled). Its own
aliasing is about -155 dB ASR, so it serves as alias-free ground truth for
comparing NAMs trained at 48 kHz vs 96 kHz.

    python experiments/virtual_amp.py make-data --input-96k work/input_96k.wav --out-dir work
    python experiments/virtual_amp.py asr
"""

import argparse
import json
from pathlib import Path

import numpy as np
import wavio
from scipy.signal import butter, fftconvolve, oaconvolve, sosfilt

from nam.data import wav_to_np
from nam.models.base import resample_audio
from nam.train import aliasing

OS_RATE = 768_000


def _peaking(f0, gain_db, q, fs):
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a])
    den = np.array([1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a])
    return np.array([[*(b / den[0]), 1.0, *(den[1:] / den[0])]])


def _sos(order, fc, kind, fs):
    return butter(order, min(fc, 0.45 * fs), kind, fs=fs, output="sos")


def _preamp(x: np.ndarray, fs: float) -> np.ndarray:
    """Two gain stages and the tone stack."""

    def s(order, fc, kind):
        return _sos(order, fc, kind, fs)

    x = sosfilt(s(1, 60, "hp"), x)
    x = x + 0.6 * sosfilt(s(1, 2_500, "hp"), x)  # bright cap
    x = sosfilt(s(1, 12_000, "lp"), x)  # first-stage Miller pole
    # Stage 1: asymmetric soft clip (bias shifts the operating point)
    g1, b1 = 9.0, 0.35
    y = np.tanh(g1 * x + b1) - np.tanh(b1)
    y = sosfilt(s(1, 25, "hp"), y)  # coupling cap
    y = sosfilt(s(1, 8_000, "lp"), y)  # interstage pole
    # Stage 2
    y = np.tanh(2.5 * y)
    # Tone stack: mid scoop + low bump
    y = sosfilt(_peaking(550.0, -7.0, 0.6, fs), y)
    y = sosfilt(_peaking(110.0, 3.0, 0.7, fs), y)
    return y


def _power_amp(y: np.ndarray, fs: float, headroom=1.0) -> np.ndarray:
    """Softer saturation (ceiling = headroom) and the output transformer."""
    if np.isscalar(headroom) and headroom == 1.0:
        y = np.tanh(1.3 * y)
    else:
        y = headroom * np.tanh(1.3 * y / headroom)
    # Output transformer: LF roll-off, gentle HF roll-off well above 20 kHz
    y = sosfilt(_sos(1, 40, "hp", fs), y)
    y = sosfilt(_sos(2, 30_000, "lp", fs), y)
    return 0.5 * y


def amp(x: np.ndarray, fs: float = OS_RATE) -> np.ndarray:
    """Crunchy two-stage preamp + tone stack + power amp + output transformer.
    Memory: filters only (well under 85 ms)."""
    return _power_amp(_preamp(x, fs), fs)


# Slow dynamics are computed at this control rate, then interpolated back.
_CONTROL_RATE = 2_000


def _envelope(p: np.ndarray, rate: float, attack_ms: float, release_ms: float):
    """Causal one-pole envelope follower with separate attack and release."""
    a_att = float(np.exp(-1000.0 / (rate * attack_ms)))
    a_rel = float(np.exp(-1000.0 / (rate * release_ms)))
    out, state = [], 0.0
    for v in p.tolist():  # Runs at 2 kHz, so plain Python is fast enough
        a = a_att if v > state else a_rel
        state = a * state + (1.0 - a) * v
        out.append(state)
    return np.array(out)


def _slow_level(y: np.ndarray, fs: float, attack_ms: float, release_ms: float):
    """
    Mean-square level of y through an attack/release follower, at the sample
    rate of y. Strictly causal: each control value is used only after it exists.
    """
    step = max(1, int(round(fs / _CONTROL_RATE)))
    power = sosfilt(_sos(2, 100.0, "lp", fs), y * y)[step - 1 :: step]
    env = _envelope(power, fs / step, attack_ms, release_ms)
    available_at = (np.arange(len(env)) + 1) * step + step - 1
    return np.interp(np.arange(len(y)), available_at, env, left=0.0)


def amp_with_memory(x: np.ndarray, fs: float = OS_RATE) -> np.ndarray:
    """
    amp() plus slow dynamics that last hundreds of ms:

    * a compressor-like gain stage after the tone stack (attack 5 ms,
      release 150 ms), and
    * power-supply sag: loud playing lowers the power amp's ceiling (attack
      20 ms, recovery 250 ms).
    """
    y = _preamp(x, fs)
    y = y / (1.0 + 2.5 * _slow_level(y, fs, attack_ms=5.0, release_ms=150.0))
    headroom = 1.0 / (1.0 + 3.0 * _slow_level(y, fs, attack_ms=20.0, release_ms=250.0))
    return _power_amp(y, fs, headroom=headroom)


AMPS = {"amp": amp, "amp_with_memory": amp_with_memory}


# --- A full rig: amp -> 4x12 cab -> close mic + room mic ---
# The amp runs at 768 kHz. Cab and room are linear, so they run on the amp's
# output after it is "recorded" at RIG_RATE (alias-free up to 96 kHz).
RIG_RATE = 192_000
SPEED_OF_SOUND = 343.0
_ROOM_SIZE = (6.0, 4.5, 3.0)  # m
_CAB_POSITION = (1.5, 1.2, 0.5)
_ROOM_MIC_POSITION = (4.0, 2.8, 1.6)  # 3.1 m from the cab
# Energy reflection coefficients (amplitude = sqrt): walls x, walls y, floor/ceiling
_WALL_REFLECTION = (0.75, 0.75, 0.6)
# Axial room modes (Hz) and their decay times (T60, s): the long low resonances
_ROOM_MODES = (
    (28.6, 1.1),
    (38.1, 1.0),
    (57.2, 0.95),
    (76.2, 0.9),
    (85.8, 0.85),
    (114.3, 0.8),
)
# Diffuse tail: band edges (Hz) and T60 per band (s)
_TAIL_BANDS = ((20, 250, 0.8), (250, 2_000, 0.6), (2_000, 6_000, 0.45), (6_000, 20_000, 0.3))
_ROOM_IR_SECONDS = 1.5
# Room mic level relative to the close mic (dB, for pink-ish program material)
_ROOM_MIC_DB = -3.0
# Overall level: peaks about 0.49 on the extended input (like the amp alone),
# so the 24-bit recording has headroom
_RIG_GAIN = 0.4


def _resonant_highpass(fc, q, fs):
    w0 = 2 * np.pi * fc / fs
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    b = np.array([(1 + cw) / 2, -(1 + cw), (1 + cw) / 2])
    a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    return np.array([[*(b / a[0]), 1.0, *(a[1:] / a[0])]])


def _cab_sos(fs: float, off_axis: bool = False) -> np.ndarray:
    """A 4x12 cab: resonant low end, presence peak, cone break-up, steep top."""
    sections = [
        _resonant_highpass(75.0, 1.3, fs),
        _peaking(120.0, 3.0, 1.0, fs),
        _peaking(400.0, -3.0, 0.8, fs),
        _peaking(2_200.0, 6.0, 1.4, fs),
        _peaking(3_600.0, -5.0, 3.0, fs),
        _peaking(5_000.0, 3.0, 2.0, fs),
        _sos(4, 6_000, "lp", fs),
        _sos(2, 10_000, "lp", fs),
    ]
    if off_axis:  # What the room mic hears: darker
        sections += [_sos(2, 3_500, "lp", fs), _peaking(2_200.0, -3.0, 1.0, fs)]
    return np.concatenate(sections)


def room_ir(fs: float = RIG_RATE) -> np.ndarray:
    """
    Impulse response of the room mic: direct sound, early reflections (image
    sources up to 3rd order), a diffuse tail with frequency-dependent decay, and
    axial room modes that ring longer than the tail. Deterministic.
    """
    from itertools import product

    from scipy.signal import sosfiltfilt

    rng = np.random.default_rng(1234)
    n = int(_ROOM_IR_SECONDS * fs)
    t = np.arange(n) / fs
    src, mic = np.array(_CAB_POSITION), np.array(_ROOM_MIC_POSITION)
    size = np.array(_ROOM_SIZE)
    beta = np.sqrt(np.array(_WALL_REFLECTION))
    d_direct = np.linalg.norm(src - mic)
    t_direct = d_direct / SPEED_OF_SOUND

    early = np.zeros(n)
    for parity in product((0, 1), repeat=3):
        parity = np.array(parity)
        for lmn in product(range(-3, 4), repeat=3):
            lmn = np.array(lmn)
            bounces = np.abs(lmn - parity) + np.abs(lmn)
            order = bounces.sum()
            if order == 0 or order > 3:
                continue
            image = (1 - 2 * parity) * src + 2 * lmn * size
            d = np.linalg.norm(image - mic)
            i = int(round(d / SPEED_OF_SOUND * fs))
            if i < n:
                early[i] += np.prod(beta**bounces) * d_direct / d
    early = sosfilt(_sos(1, 9_000, "lp", fs), early)  # absorption, air

    onset = t - (t_direct + 0.02)
    ramp = np.clip(onset / 0.015, 0.0, 1.0)
    tail = np.zeros(n)
    for lo, hi, t60 in _TAIL_BANDS:
        band = sosfiltfilt(
            butter(4, (lo, min(hi, 0.45 * fs)), "bandpass", fs=fs, output="sos"),
            rng.standard_normal(n),
        )
        band /= np.sqrt(np.mean(band**2))
        tail += band * np.exp(-6.91 * np.clip(t - t_direct, 0, None) / t60)
    tail *= ramp * (onset > 0)

    modes = np.zeros(n)
    attack = np.clip((t - t_direct) / 0.01, 0.0, 1.0)
    for f, t60 in _ROOM_MODES:
        phase = rng.uniform(0, 2 * np.pi)
        modes += (
            np.sin(2 * np.pi * f * (t - t_direct) + phase)
            * np.exp(-6.91 * np.clip(t - t_direct, 0, None) / t60)
            * attack
        )

    direct = np.zeros(n)
    direct[int(round(t_direct * fs))] = 1.0
    # Energies relative to the direct sound: the room mic is beyond the critical
    # distance, so the reverberant sound is louder than the direct sound.
    tail *= np.sqrt(1.2 / np.sum(tail**2))
    modes *= np.sqrt(0.4 / np.sum(modes**2))
    h = direct + early + tail + modes
    fade = int(0.05 * fs)
    h[-fade:] *= np.linspace(1.0, 0.0, fade)
    return h


def _room_mic_gain(fs: float, ir: np.ndarray) -> float:
    """Room mic level for _ROOM_MIC_DB relative to the close mic (fixed)."""
    rng = np.random.default_rng(5678)
    noise = sosfilt(_sos(1, 1_000, "lp", fs), rng.standard_normal(int(2 * fs)))
    close = sosfilt(_cab_sos(fs), noise)
    room = fftconvolve(sosfilt(_cab_sos(fs, off_axis=True), noise), ir)[: len(noise)]
    tail = slice(len(ir), None)  # steady state
    return float(
        10 ** (_ROOM_MIC_DB / 20)
        * np.sqrt(np.mean(close[tail] ** 2) / np.mean(room[tail] ** 2))
    )


def cab_and_room(y: np.ndarray, fs: float = RIG_RATE) -> np.ndarray:
    """The amp's output through the cab, picked up by a close mic and a room mic."""
    ir = room_ir(fs)
    close = sosfilt(_cab_sos(fs), y)
    room = oaconvolve(sosfilt(_cab_sos(fs, off_axis=True), y), ir)[: len(y)]
    return _RIG_GAIN * (close + _room_mic_gain(fs, ir) * room)


def amp_at(
    x48: np.ndarray,
    out_rate: int = RIG_RATE,
    amp_fn=amp_with_memory,
    chunk_seconds: float = 20.0,
    preroll_seconds: float = 5.0,
    guard_seconds: float = 0.05,
) -> np.ndarray:
    """
    Run an amp at 768 kHz on a 48 kHz input and "record" it at `out_rate`.

    Long inputs are processed in chunks, each started `preroll_seconds` early so
    that the filters and the slow envelopes (release 250 ms) have settled: the
    error from chunking is below -150 dB.
    """
    rate_in = 48_000
    f = out_rate // rate_in
    n = len(x48)
    c, p, g = (int(s * rate_in) for s in (chunk_seconds, preroll_seconds, guard_seconds))
    out = np.zeros(n * f)
    for a in range(0, n, c):
        lo, hi = max(0, a - p), min(n, a + c + g)
        x_os = resample_audio(
            np.asarray(x48[lo:hi], dtype=np.float64),
            rate_in,
            OS_RATE,
            passband_fraction=0.95,
            stopband_attenuation_db=120.0,
        )
        y = resample_audio(amp_fn(x_os), OS_RATE, out_rate)
        b = min(a + c, n)
        out[a * f : b * f] = y[(a - lo) * f : (b - lo) * f]
    return out


RIGS = {
    "amp": lambda y192: y192,
    "rig_room": cab_and_room,
}


def rig_outputs(x48: np.ndarray, rates=(192_000, 96_000, 48_000), rigs=RIGS):
    """
    :return: {rig: {rate: output}} for a 48 kHz input (band-limited to 22.8 kHz,
        like `nam-hires make-input`'s files at any rate).
    """
    y192 = amp_at(x48, RIG_RATE, amp_with_memory)
    out = {}
    for name, fn in rigs.items():
        y = fn(y192)
        out[name] = {
            rate: y if rate == RIG_RATE else resample_audio(y, RIG_RATE, rate)
            for rate in rates
        }
    return out


def process_at(rate: float, amp_fn=amp):
    """A virtual amp as a system running at `rate` (internally 768 kHz)."""

    def process(x: np.ndarray) -> np.ndarray:
        x_os = resample_audio(x, rate, OS_RATE)
        return resample_audio(amp_fn(x_os), OS_RATE, rate)[: len(x)]

    return process


def write24(x, path, rate):
    data = np.round(np.clip(x, -1, 1 - 2**-23) * 2**23).astype(np.int32)
    wavio.write(str(path), data, int(rate), sampwidth=3, clip="raise")


def make_data(input_96k: Path, out_dir: Path, amp_fn=amp, rates=(96_000, 48_000)):
    """
    "Reamp" the 96 kHz input through a virtual amp at 768 kHz, then "record" it
    with ideal ADCs at the given rates. Needs about 5-8 GB of RAM.

    :return: paths of the outputs (output_96k.wav, output_48k.wav, ...)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    x96 = wav_to_np(input_96k)
    print("Virtual amp: upsampling to 768 kHz...", flush=True)
    x_os = resample_audio(x96, 96_000, OS_RATE)
    print(f"Virtual amp: processing ({amp_fn.__name__})...", flush=True)
    y_os = amp_fn(x_os)
    del x_os
    paths = []
    for rate in rates:
        print(f"Virtual amp: recording at {rate} Hz...", flush=True)
        y = resample_audio(y_os, OS_RATE, rate)[: len(x96) * rate // 96_000]
        if rate == 96_000:
            spec = np.abs(np.fft.rfft(y[96_000 * 20 : 96_000 * 60])) ** 2
            freqs = np.fft.rfftfreq(96_000 * 40, 1 / 96_000)
            above = spec[freqs > 24_000].sum() / spec.sum()
            print(
                f"Output peak {np.abs(y).max():.3f}, energy above 24 kHz "
                f"{10 * np.log10(above):.1f} dB re total"
            )
        path = out_dir / f"output_{rate // 1000}k.wav"
        write24(y, path, rate)
        paths.append(path)
    return tuple(paths)


def reference_asr(out_json: Path = None):
    r = aliasing.measure(process_at(48_000), model_rate=48_000)
    print(aliasing.format_report(r, "virtual amp (768 kHz internal)"))
    for rate in (48_000, 96_000):
        naive = aliasing.measure(lambda x: amp(x, fs=rate), model_rate=rate)
        print(
            f"virtual amp run naively at {rate} Hz: mean ASR "
            f"{naive['mean_asr_db']:.1f} dB, worst {naive['max_asr_db']:.1f} dB"
        )
    if out_json is not None:
        with open(out_json, "w") as fp:
            json.dump(r, fp, indent=2)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("make-data")
    p.add_argument("--input-96k", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--amp", choices=sorted(AMPS), default="amp")
    p = sub.add_parser("asr")
    p.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "make-data":
        make_data(args.input_96k, args.out_dir, amp_fn=AMPS[args.amp])
    else:
        reference_asr(args.json)


if __name__ == "__main__":
    main()
