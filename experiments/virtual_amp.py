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


def amp(x: np.ndarray, fs: float = OS_RATE) -> np.ndarray:
    """Crunchy two-stage preamp + tone stack + power amp + output transformer."""

    def s(order, fc, kind):
        return butter(order, min(fc, 0.45 * fs), kind, fs=fs, output="sos")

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
    # Power amp: softer saturation
    y = np.tanh(1.3 * y)
    # Output transformer: LF roll-off, gentle HF roll-off well above 20 kHz
    y = sosfilt(s(1, 40, "hp"), y)
    y = sosfilt(s(2, 30_000, "lp"), y)
    return 0.5 * y


def process_at(rate: float):
    """The virtual amp as a system running at `rate` (internally 768 kHz)."""

    def process(x: np.ndarray) -> np.ndarray:
        x_os = resample_audio(x, rate, OS_RATE)
        return resample_audio(amp(x_os), OS_RATE, rate)[: len(x)]

    return process


def write24(x, path, rate):
    data = np.round(np.clip(x, -1, 1 - 2**-23) * 2**23).astype(np.int32)
    wavio.write(str(path), data, int(rate), sampwidth=3, clip="raise")


def make_data(input_96k: Path, out_dir: Path):
    """
    "Reamp" the 96 kHz input through the virtual amp at 768 kHz, then "record" it
    with ideal ADCs at 96 kHz and at 48 kHz. Needs about 5 GB of RAM.

    :return: paths of the 96 kHz and 48 kHz outputs
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    x96 = wav_to_np(input_96k)
    print("Virtual amp: upsampling to 768 kHz...", flush=True)
    x_os = resample_audio(x96, 96_000, OS_RATE)
    print("Virtual amp: processing...", flush=True)
    y_os = amp(x_os)
    del x_os
    print("Virtual amp: recording at 96 and 48 kHz...", flush=True)
    y96 = resample_audio(y_os, OS_RATE, 96_000)[: len(x96)]
    y48 = resample_audio(y_os, OS_RATE, 48_000)[: len(x96) // 2]
    del y_os
    spec = np.abs(np.fft.rfft(y96[96_000 * 20 : 96_000 * 60])) ** 2
    freqs = np.fft.rfftfreq(96_000 * 40, 1 / 96_000)
    above = spec[freqs > 24_000].sum() / spec.sum()
    print(
        f"Output peak {np.abs(y96).max():.3f}, energy above 24 kHz "
        f"{10 * np.log10(above):.1f} dB re total"
    )
    paths = out_dir / "output_96k.wav", out_dir / "output_48k.wav"
    write24(y96, paths[0], 96_000)
    write24(y48, paths[1], 48_000)
    return paths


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
    p = sub.add_parser("asr")
    p.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "make-data":
        make_data(args.input_96k, args.out_dir)
    else:
        reference_asr(args.json)


if __name__ == "__main__":
    main()
