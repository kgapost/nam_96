"""
Is the loss at a 48 kHz host caused by the plugin's resampler, or is it
unavoidable?

Compares, for the same model and the same tones:
  plugin : 48 kHz in -> plugin (Lanczos up, model at 96/192k, Lanczos down) -> 48 kHz
  ideal  : 48 kHz in -> high-quality up, same model, zero-phase brick wall down

If `ideal` is much cleaner than `plugin`, the benefit is being thrown away by
the plugin's resampling filter and could in principle be recovered. If they
agree, the loss is inherent to delivering the model's output at 48 kHz.
"""
import json
from pathlib import Path

import numpy as np
import torch

from plugin_path import HERE, model_path, run

import evaluate_ab
import run_grid
import virtual_amp
from nam.train import aliasing

HOST = 48_000
N_FFT = 1 << 15
FUNDAMENTALS = tuple(float(f) for f in np.round(np.geomspace(110.0, 4_000.0, 8), 1))
AMPLITUDES = (0.05, 0.2, 0.5)
AUDIBLE_MAX_HZ = 20_000.0
SETTLE = 1.0


def brick_wall(y, rate, max_hz):
    spectrum = np.fft.rfft(y)
    spectrum[np.fft.rfftfreq(len(y), 1 / rate) > max_hz] = 0.0
    return np.fft.irfft(spectrum, n=len(y))


def ideal_path(model, model_rate, x48):
    """Upsample well, run the model, brick-wall, then decimate."""
    x = virtual_amp.resample_audio(x48, HOST, model_rate)
    y = run_grid._predict(model, torch.Tensor(np.asarray(x, dtype=np.float32)),
                          torch.device("cpu"))
    # Remove everything the 48 kHz output cannot carry, then resample down.
    y = brick_wall(y, model_rate, 0.5 * HOST * 0.999)
    return virtual_amp.resample_audio(y, model_rate, HOST)


def measure_paths(name, model_rate):
    path = model_path(name)
    model = evaluate_ab.load(path)
    exclude_above = int(AUDIBLE_MAX_HZ * N_FFT / HOST)
    out = {"plugin": [], "ideal": []}
    n = int(np.ceil((SETTLE + 1.2 * N_FFT / HOST) * HOST))
    t = np.arange(n) / HOST
    for amplitude in AMPLITUDES:
        for f0 in FUNDAMENTALS:
            k, f = aliasing._bin_centered_frequency(f0, HOST, N_FFT)
            x48 = amplitude * np.sin(2 * np.pi * f * t)
            _, y_plugin = run(path, HOST, x48)
            y_ideal = ideal_path(model, model_rate, x48)
            for key, y in (("plugin", y_plugin), ("ideal", y_ideal)):
                y = np.asarray(y, dtype=np.float64)
                end = len(y) - int(0.1 * N_FFT)
                seg = y[end - N_FFT : end]
                out[key].append(
                    aliasing.asr_db(seg, k, N_FFT, exclude_bins_above=exclude_above)["asr_db"]
                )
    return {key: (float(np.max(v)), float(np.mean(v))) for key, v in out.items()}


def main():
    print(f"{'model':<16}{'model Hz':>9}{'plugin worst':>14}{'ideal worst':>13}"
          f"{'plugin mean':>13}{'ideal mean':>12}")
    print("-" * 78)
    rows = {}
    for name, rate in (("amp_85ms_48k", 48_000),
                       ("amp_85ms_96k", 96_000),
                       ("amp_85ms_192k", 192_000)):
        r = measure_paths(name, rate)
        rows[name] = r
        print(f"{name:<16}{rate:>9}{r['plugin'][0]:>14.1f}{r['ideal'][0]:>13.1f}"
              f"{r['plugin'][1]:>13.1f}{r['ideal'][1]:>12.1f}")
    with open(HERE / "plugin_vs_ideal.json", "w") as fp:
        json.dump(rows, fp, indent=2)


if __name__ == "__main__":
    main()
