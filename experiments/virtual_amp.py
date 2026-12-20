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
from scipy.signal import butter, sosfilt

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
