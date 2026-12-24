"""
Why doesn't a 341 ms model track the gear's gain recovery, when its window
already covers the whole of it?

The grid showed that past ~341 ms the receptive field stops being the binding
constraint: the gear settles to within 0.1 dB by 320 ms, yet the 683 ms model
is still 0.55 dB off over 85-341 ms, barely better than the 341 ms one (0.61
dB). Something other than the window is the limit. This script tests three
candidates, each as one arm, all at 341 ms / 96 kHz on the `amp` rig with the
grid's own recipe, changing one thing at a time:

    baseline   the grid's amp_341ms_96k (nothing re-trained)
    data       + ~80 s of "loud burst, then a quiet signal still playing"
    order      the control for `data`: the same 80 s of audio, the same
               length, with the silence moved so that no quiet signal ever
               follows a burst inside the window being measured
    capacity   48/24 channels instead of 24/12, the grid's data
    epochs     400 epochs instead of 200, the grid's data and architecture

`data` vs `order` is the real test of the hypothesis. They are the same audio
in the same amount, so the number of training steps, the loss normalization and
the spectral content all match exactly; the only difference is whether a quiet
signal ever runs while the gear is recovering. If `data` wins and `order` does
not, the model was missing the lesson rather than the capacity.

Why a quiet signal has to be running: the gear's gain recovery is only
observable while something is playing. Silence after a loud note teaches a
model nothing about the release curve, because there is no signal for the gain
to act on. The extended capture has plenty of phrases that stop into silence,
but only 17.9 s of training audio (5%) where a quiet signal is still playing
85-341 ms after a loud one, and the median such run is 20 ms long.

    python experiments/run_memory_test.py --steps data,train,evaluate,report
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import evaluate_ab
import run_ab
import run_grid
import virtual_amp
from nam.data import wav_to_np
from nam.train.hires import upsample_preserving_silence

REPO = Path(__file__).resolve().parents[1]
GRID = REPO / "experiments" / "work_grid"
RATE = 96_000
RIG = "amp"
WINDOW_MS = 341
SEED = 341_000
# The material to add, in seconds, and the shape of one unit of it. 160 s is a
# dose big enough that a null result means something: it roughly doubles the
# training audio in which a quiet signal is running while the gear recovers
# (17.9 s in the grid's capture), while staying under a third of the training
# region, so the data is not turned into mostly test tones. Validation ESR is
# reported for every arm, so a dose that skewed the data would show.
EXTRA_SECONDS = 160.0
BURST_SECONDS = (0.15, 0.50)
SUSTAIN_SECONDS = (0.80, 1.60)
# Long enough that in the `order` arm the quiet signal starts well past the
# 341 ms window, and past the 320 ms the gear takes to settle.
GAP_SECONDS = (0.75, 1.00)
BURST_PEAK_DB = (-6.0, -1.0)
SUSTAIN_PEAK_DB = (-40.0, -24.0)
# Where the grid's training region ends and validation begins.
INSERT_AT_SECONDS = 369.677875
# The v3 stretches the extension takes its guitar from.
V3_SOURCES = ((16.0, 75.0), (86.0, 150.0), (169.5, 180.0))

ARMS = ("data", "order", "capacity", "epochs")


def _db(x):
    return 10.0 ** (x / 20.0)


def _fade(x, rate=48_000, fade_in_ms=2.0, fade_out_ms=3.0):
    x = x.copy()
    for ms, sl in ((fade_in_ms, slice(None)), (fade_out_ms, slice(None, None, -1))):
        n = max(2, int(ms * rate / 1000))
        x[sl][:n] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))
    return x


def _peak(x, db):
    return x * (_db(db) / max(np.abs(x).max(), 1e-12))


# --- 1. data ---


def _units(x48: np.ndarray, rng):
    """
    (burst, sustain, gap) triples: a loud event, then a quiet signal that keeps
    running while the gear recovers, then silence.

    The quiet part is what the capture is missing. Its pitch is drawn
    log-uniformly over 70-700 Hz, so the probe's own 110 and 440 Hz are inside
    the range but never trained on exactly: this stays a test of what the model
    learned about recovery, not of what it memorised.
    """
    rate = 48_000
    units = []
    total = 0.0
    while total < EXTRA_SECONDS:
        # Burst: real playing from the v3 file, cut off abruptly.
        a, b = V3_SOURCES[rng.integers(len(V3_SOURCES))]
        n = int(rng.uniform(*BURST_SECONDS) * rate)
        i = int(rng.integers(int(a * rate), int(b * rate) - n))
        burst = x48[i : i + n]
        if np.sqrt(np.mean(burst**2)) < _db(-40.0):
            continue
        burst = _peak(_fade(burst.astype(np.float64)), rng.uniform(*BURST_PEAK_DB))

        # Sustain: a steady quiet signal, so the gain has something to act on.
        m = int(rng.uniform(*SUSTAIN_SECONDS) * rate)
        t = np.arange(m) / rate
        kind = rng.integers(3)
        if kind == 0:  # a tone
            f = float(np.exp(rng.uniform(np.log(70.0), np.log(700.0))))
            s = np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        elif kind == 1:  # a tone with a few harmonics, more guitar-like
            f = float(np.exp(rng.uniform(np.log(70.0), np.log(400.0))))
            s = sum(
                np.sin(2 * np.pi * f * k * t + rng.uniform(0, 2 * np.pi)) / k
                for k in range(1, 5)
            )
        else:  # band-limited noise, steady
            spectrum = np.fft.rfft(rng.standard_normal(m))
            freqs = np.fft.rfftfreq(m, 1 / rate)
            shape = np.zeros_like(freqs)
            band = (freqs >= 80.0) & (freqs <= 5_000.0)
            shape[band] = 1.0 / np.sqrt(freqs[band])
            s = np.fft.irfft(spectrum * shape, m)
        sustain = _peak(_fade(s, fade_in_ms=1.0, fade_out_ms=5.0),
                        rng.uniform(*SUSTAIN_PEAK_DB))

        gap = np.zeros(int(rng.uniform(*GAP_SECONDS) * rate))
        units.append((burst, sustain, gap))
        total += (len(burst) + len(sustain) + len(gap)) / rate
    return units


def build_extra(x48: np.ndarray):
    """
    The two arms' extra material: identical audio, identical length, differing
    only in where the silence sits.

    data:  burst, sustain, gap   -> the quiet signal runs through the recovery
    order: burst, gap, sustain   -> the quiet signal starts after the recovery

    The last unit is laid out `data`-style in both, so that the inserted block
    ends in silence: the loader requires the validation region to be preceded
    by silence, and the control would otherwise end mid-sustain. It costs the
    control one unit of its separation out of 66, and keeps the two arms
    exactly equal in length and in sample content, which matters more.
    """
    rng = np.random.default_rng(SEED)
    units = _units(x48, rng)
    data = np.concatenate([p for b, s, g in units for p in (b, s, g)])
    order = np.concatenate(
        [
            p
            for i, (b, s, g) in enumerate(units)
            for p in ((b, s, g) if i == len(units) - 1 else (b, g, s))
        ]
    )
    assert len(data) == len(order)
    assert np.allclose(np.sort(data), np.sort(order))
    return {"data": data, "order": order}, units


def arm_paths(work: Path, arm: str):
    return (
        work / f"input_{arm}_{RATE}.wav",
        work / f"output_{arm}_{RATE}.wav",
        work / f"data_{arm}_{RATE}.json",
    )


def step_data(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    x48 = np.asarray(
        wav_to_np(run_grid.input_path(GRID, 48_000)), dtype=np.float64
    )
    extra, units = build_extra(x48)
    insert = int(round(INSERT_AT_SECONDS * 48_000))
    summary = {
        "units": len(units),
        "extra_seconds": len(extra["data"]) / 48_000,
        "insert_at_seconds": INSERT_AT_SECONDS,
    }
    print(
        f"{summary['units']} units, {summary['extra_seconds']:.1f} s of extra "
        f"material, inserted at {INSERT_AT_SECONDS:.1f} s"
    )
    for arm in ("data", "order"):
        x_path, y_path, config_path = arm_paths(work, arm)
        new48 = np.concatenate([x48[:insert], extra[arm], x48[insert:]])
        if not x_path.exists():
            # The same upsampling path `nam-hires make-input` uses, so the only
            # difference from the grid's file is the inserted material.
            virtual_amp.write24(upsample_preserving_silence(new48, 2), x_path, RATE)
            print(f"Wrote {x_path} ({len(new48) / 48_000:.1f} s)")
        if not y_path.exists():
            print(f"Running the gear for {arm}...", flush=True)
            t0 = time.time()
            y = virtual_amp.rig_outputs(
                new48, rates=(RATE,), rigs={RIG: virtual_amp.RIGS[RIG]}
            )[RIG][RATE]
            virtual_amp.write24(y, y_path, RATE)
            print(f"Wrote {y_path} ({(time.time() - t0) / 60:.1f} min)")
        if not config_path.exists():
            config = run_ab._load(run_grid.data_config_path(GRID, RIG, RATE))
            shift = len(extra[arm]) / 48_000
            config["_notes"] = [
                f"Memory test, arm {arm!r}: the grid's extended capture with "
                f"{shift:.1f} s of extra material inserted at "
                f"{INSERT_AT_SECONDS:.1f} s, inside the training region.",
                "data: burst, quiet signal, silence. order: burst, silence, "
                "quiet signal. Same audio, same length; only the silence moves.",
                "The validation audio is the grid's, unchanged and untrained "
                "on, so validation ESR compares directly with the grid.",
            ]
            config["train"]["stop_seconds"] = INSERT_AT_SECONDS + shift
            config["validation"]["start_seconds"] = INSERT_AT_SECONDS + shift
            config["common"]["x_path"] = str(x_path)
            config["common"]["y_path"] = str(y_path)
            run_ab._dump(config, config_path)
            print(f"Wrote {config_path}")
    with open(work / "material.json", "w") as fp:
        json.dump(summary, fp, indent=4)


# --- 2. train ---


def wide_config(epochs: int) -> dict:
    """The grid's config with every channel count doubled."""
    config = run_grid.model_config(WINDOW_MS, RATE, epochs)
    arrays = config["net"]["config"]["layers_configs"]
    arrays[0]["channels"] = 48
    arrays[0]["head"]["out_channels"] = 24
    arrays[1]["input_size"] = 48
    arrays[1]["channels"] = 24
    config["_notes"] = [
        f"Memory test, arm 'capacity': the grid's {WINDOW_MS} ms / {RATE} Hz "
        "Large WaveNet with 48/24 channels instead of 24/12.",
        "A diagnostic, not a candidate to ship: it costs roughly four times "
        "the plugin CPU of the 24/12 model.",
    ]
    config["lr_scheduler"]["kwargs"]["gamma"] = 0.01 ** (1.0 / epochs)
    return config


def arm_settings(work: Path, arm: str, epochs: int):
    """(data config path, model config, epochs) for one arm."""
    if arm in ("data", "order"):
        return (
            arm_paths(work, arm)[2],
            run_grid.model_config(WINDOW_MS, RATE, epochs),
            epochs,
        )
    if arm == "capacity":
        return run_grid.data_config_path(GRID, RIG, RATE), wide_config(epochs), epochs
    if arm == "epochs":
        return (
            run_grid.data_config_path(GRID, RIG, RATE),
            run_grid.model_config(WINDOW_MS, RATE, 2 * epochs),
            2 * epochs,
        )
    raise SystemExit(f"Unknown arm {arm!r}")


def train_one(work: Path, arm: str, epochs: int):
    from nam.train import full

    outdir = work / f"out_{arm}"
    if (outdir / "model.nam").exists():
        print(f"{outdir / 'model.nam'} exists; skipping training")
        return
    data_path, model_config, arm_epochs = arm_settings(work, arm, epochs)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Training {arm} ({arm_epochs} epochs)", flush=True)
    t0 = time.time()
    full.main(
        run_ab._load(data_path),
        model_config,
        run_grid.learning_config(arm_epochs),
        outdir,
        no_show=True,
    )
    hours = (time.time() - t0) / 3600
    with open(outdir / "training_time.json", "w") as fp:
        json.dump({"hours": hours, "epochs": arm_epochs}, fp)
    print(f"{arm} trained in {hours:.2f} h", flush=True)


def step_train(work: Path, epochs: int, arms):
    for arm in arms:
        if (work / f"out_{arm}" / "model.nam").exists():
            print(f"{arm}: already trained; skipping")
            continue
        log_path = work / f"train_{arm}.log"
        print(f"Training {arm}; log: {log_path}", flush=True)
        with open(log_path, "w") as log:
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--work", str(work),
                    "--epochs", str(epochs),
                    "--steps", "train",
                    "--arm", arm,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode != 0:
            raise RuntimeError(f"Training {arm} failed; see {log_path}")


# --- 3. evaluate ---

FRAME_MS = 10.0
PROBE_WINDOW_MS = (85, 341)


def _envelope_db(signal, rate, frame_ms=FRAME_MS):
    frame = max(1, int(frame_ms * rate / 1000))
    n = len(signal) // frame
    frames = signal[: n * frame].reshape(n, frame)
    return 10 * np.log10(np.mean(frames**2, axis=1) + 1e-300)


def recovery_curves(model, device, rate=RATE):
    """
    {(tone, chord level): gain reduction in dB per 10 ms frame}, plus the gear's
    own curve, measured exactly as the long-memory figure measures it.
    """
    out = {}
    for description, probe48, _, event48 in run_grid.probe_signals_48k():
        key = (description["tone_hz"], description["chord_level"])
        lead = np.zeros(int(np.ceil(model.receptive_field * 48_000 / rate)) + 48_000)
        padded48 = np.concatenate([lead, probe48])
        truth = np.asarray(
            virtual_amp.rig_outputs(
                padded48, rates=(rate,), rigs={RIG: virtual_amp.RIGS[RIG]}
            )[RIG][rate],
            dtype=np.float64,
        )
        x = virtual_amp.resample_audio(padded48, 48_000, rate)
        n = min(len(x), len(truth))
        event = int(round((len(lead) + event48) * rate / 48_000))
        pred = run_grid._predict(
            model, torch.Tensor(np.asarray(x[:n], dtype=np.float32)), device
        )
        out[key] = {
            "gear": truth[:n][event:],
            "model": pred[event:],
        }
    return out


def recovery_gap(model, device, chord_level=0.6, rate=RATE):
    """
    Mean |model - gear| over the gain-recovery curve, 85-341 ms after a loud
    chord, averaged over both probe tones. This is the number the long-memory
    figure shows as the distance between a coloured line and the black one.
    """
    curves = recovery_curves(model, device, rate)
    ms0, ms1 = PROBE_WINDOW_MS
    gaps, model_db, gear_db = [], [], []
    for tone_hz in sorted({k[0] for k in curves}):
        with_chord = curves[(tone_hz, chord_level)]
        without = curves[(tone_hz, None)]
        traces = {}
        for who in ("gear", "model"):
            a = _envelope_db(with_chord[who], rate)
            b = _envelope_db(without[who], rate)
            n = min(len(a), len(b))
            traces[who] = (a[:n] - b[:n])
        n = min(len(traces["gear"]), len(traces["model"]))
        t = np.arange(n) * FRAME_MS
        sl = (t >= ms0) & (t < ms1)
        gaps.append(float(np.mean(np.abs(traces["model"][:n][sl] - traces["gear"][:n][sl]))))
        model_db.append(float(np.mean(traces["model"][:n][sl])))
        gear_db.append(float(np.mean(traces["gear"][:n][sl])))
    return {
        "recovery_gap_db": float(np.mean(gaps)),
        "model_gain_reduction_db": float(np.mean(model_db)),
        "gear_gain_reduction_db": float(np.mean(gear_db)),
    }


def evaluate_one(model_path: Path, data_path: Path):
    device = run_grid._device()
    model = evaluate_ab.load(model_path)
    x, y, rate = evaluate_ab.validation_pair(data_path, model.receptive_field)
    pred = run_grid._predict(model, x, device)
    trim = slice(int(0.05 * rate), None)
    pred, y = pred[trim], y[trim]
    result = {
        "esr_audible": run_grid._esr(
            run_grid._band_limit(pred, rate), run_grid._band_limit(y, rate)
        ),
        "size_bytes": model_path.stat().st_size,
    }
    result.update(recovery_gap(model, device))
    result["memory"] = run_grid.evaluate_memory(model, RIG, rate, GRID, device)
    result["chord_error_db"] = run_grid._memory_error_db(result, "85-341ms")
    return result


def targets(work: Path, arms):
    """(name, model path, data config path) for the baseline and each arm."""
    yield (
        "baseline",
        GRID / f"out_{run_grid.model_name(RIG, WINDOW_MS, RATE)}" / "model.nam",
        run_grid.data_config_path(GRID, RIG, RATE),
    )
    for arm in arms:
        # Every arm is scored on the grid's validation audio. For `data` and
        # `order` that is the same audio at a later offset, so their own config
        # is the one that points at it.
        config = (
            arm_paths(work, arm)[2]
            if arm in ("data", "order")
            else run_grid.data_config_path(GRID, RIG, RATE)
        )
        yield arm, work / f"out_{arm}" / "model.nam", config


def step_evaluate(work: Path, arms):
    results_path = work / "results_memory.json"
    results = run_ab._load(results_path) if results_path.exists() else {}
    for name, model_path, data_path in targets(work, arms):
        if name in results:
            print(f"{name}: already scored; skipping", flush=True)
            continue
        if not model_path.exists():
            print(f"{name}: {model_path} missing; skipping", flush=True)
            continue
        print(f"\n=== Scoring {name}", flush=True)
        t0 = time.time()
        results[name] = evaluate_one(model_path, data_path)
        results[name]["evaluate_seconds"] = time.time() - t0
        time_path = (
            GRID / f"out_{run_grid.model_name(RIG, WINDOW_MS, RATE)}"
            if name == "baseline"
            else work / f"out_{name}"
        ) / "training_time.json"
        if time_path.exists():
            results[name].update(run_ab._load(time_path))
        run_ab._dump(results, results_path)
        r = results[name]
        print(
            f"{name}: ESR {r['esr_audible']:.4f}, recovery gap "
            f"{r['recovery_gap_db']:.2f} dB, took "
            f"{r['evaluate_seconds'] / 60:.1f} min",
            flush=True,
        )
    return results


# --- 4. report ---

LABELS = {
    "baseline": "baseline (the grid's 341 ms model)",
    "data": "+ recovery material",
    "order": "+ the same audio, silence moved (control)",
    "capacity": "48/24 channels",
    "epochs": "400 epochs",
}


def step_report(work: Path):
    results = run_ab._load(work / "results_memory.json")
    gear = results.get("baseline", {}).get("gear_gain_reduction_db")
    lines = [
        "| Arm | Validation ESR | Gain reduction, 85-341 ms | Gap to gear | "
        "Error after a chord (dB) | Train (h) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if gear is not None:
        lines.append(
            f"| *the gear* | - | {gear:.2f} dB | - | - | - |"
        )
    for name in ["baseline"] + list(ARMS):
        r = results.get(name)
        if not r:
            continue
        lines.append(
            f"| {LABELS[name]} | {r['esr_audible']:.4f} | "
            f"{r['model_gain_reduction_db']:.2f} dB | "
            f"{r['recovery_gap_db']:.2f} dB | "
            f"{r['chord_error_db']:.0f} | "
            f"{r.get('hours', float('nan')):.2f} |"
        )
    table = "\n".join(lines)
    print(table)
    out = work / "results_memory_table.md"
    out.write_text(table + "\n")
    print(f"\nWrote {out}")
    return table


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--work", type=Path, default=REPO / "experiments" / "work_memory"
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--steps", default="data,train,evaluate,report")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--arm", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    steps = [s for s in args.steps.split(",") if s]
    arms = [a for a in args.arms.split(",") if a]
    if "data" in steps:
        step_data(args.work)
    if "train" in steps:
        if args.arm is not None:
            train_one(args.work, args.arm, args.epochs)
        else:
            step_train(args.work, args.epochs, arms)
    if "evaluate" in steps:
        step_evaluate(args.work, arms)
    if "report" in steps:
        step_report(args.work)


if __name__ == "__main__":
    main()
