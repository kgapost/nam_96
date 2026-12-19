"""
Compare NAMs of the same gear trained at 48 kHz vs 96 kHz: accuracy (ESR, also
per frequency band) and aliasing (ASR, heard at a 48 kHz host).

    python experiments/evaluate_ab.py model_48k.nam data_48k.json model_96k.nam data_96k.json [results.json]
"""

import json
import sys
from copy import deepcopy

import numpy as np
import torch

from nam.data import Split, init_dataset
from nam.models._from_nam import init_from_nam
from nam.models.base import resample_audio
from nam.train import aliasing

BANDS = [
    (20, 200),
    (200, 1_000),
    (1_000, 3_000),
    (3_000, 6_000),
    (6_000, 10_000),
    (10_000, 16_000),
    (16_000, 21_000),
]


def load(path):
    with open(path) as fp:
        model = init_from_nam(json.load(fp))
    model.eval()
    return model


def validation_pair(data_config_path, nx):
    with open(data_config_path) as fp:
        config = deepcopy(json.load(fp))
    config.pop("joint", None)  # The exported model already undoes normalization
    config.pop("_notes", None)
    config["common"]["nx"] = nx
    ds = init_dataset(config, Split.VALIDATION)
    return ds.x, ds.y.numpy().astype(np.float64), ds.sample_rate


def esr(pred, target):
    return float(np.mean((pred - target) ** 2) / np.mean(target**2))


def band_esr_db(pred, target, rate):
    """Error-to-signal ratio per frequency band, in dB."""
    e = np.abs(np.fft.rfft(pred - target)) ** 2
    t = np.abs(np.fft.rfft(target)) ** 2
    f = np.fft.rfftfreq(len(target), 1 / rate)
    out = {}
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out[f"{lo}-{hi}"] = float(10 * np.log10(e[m].sum() / t[m].sum()))
    return out


def evaluate(model_path, data_path):
    model = load(model_path)
    x, y, rate = validation_pair(data_path, model.receptive_field)
    with torch.no_grad():
        pred = model(x).numpy().astype(np.float64)
    trim = slice(int(0.05 * rate), None)  # Skip the model's warm-up
    pred, y = pred[trim], y[trim]
    result = {"rate": rate, "esr_native": esr(pred, y)}
    if rate != 48_000:
        m = slice(2_000, -2_000)
        pred48 = resample_audio(pred, rate, 48_000)[m]
        y48 = resample_audio(y, rate, 48_000)[m]
    else:
        pred48, y48 = pred, y
    result["esr_at_48k"] = esr(pred48, y48)
    result["band_esr_db_at_48k"] = band_esr_db(pred48, y48, 48_000)
    result["asr_heard_at_48k"] = aliasing.measure_nam_file(model_path, host_rate=48_000)
    if rate != 48_000:
        result["asr_heard_at_native"] = aliasing.measure_nam_file(
            model_path, host_rate=rate
        )
    return result


def report(results):
    for name, r in results.items():
        print(f"\n=== {name} model")
        print(f"ESR (native rate):          {r['esr_native']:.5f}")
        print(f"ESR (audible band, 48 kHz): {r['esr_at_48k']:.5f}")
        print(
            "Band ESR at 48 kHz (dB):    "
            + "  ".join(f"{k}: {v:.1f}" for k, v in r["band_esr_db_at_48k"].items())
        )
        print(aliasing.format_report(r["asr_heard_at_48k"], f"{name} model"))
        if "asr_heard_at_native" in r:
            a = r["asr_heard_at_native"]
            print(
                f"heard at native {a['host_rate']:.0f} Hz: mean ASR "
                f"{a['mean_asr_db']:.1f} dB, worst {a['max_asr_db']:.1f} dB"
            )


def main():
    m48, d48, m96, d96 = sys.argv[1:5]
    results = {"48k": evaluate(m48, d48), "96k": evaluate(m96, d96)}
    report(results)
    if len(sys.argv) > 5:
        with open(sys.argv[5], "w") as fp:
            json.dump(results, fp, indent=2)


if __name__ == "__main__":
    main()
