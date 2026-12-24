"""
Compare an 85 ms and a 341 ms receptive field on gear with slow dynamics.

    python experiments/run_memory.py --v3-input /path/to/input.wav [--parallel]

Steps, each skipped if its output already exists in --work:

1. data:     96 kHz input (`nam-hires make-input`), the virtual amp *with memory*
             (compressor release 150 ms, power-supply sag recovery 250 ms)
             recorded at 96 kHz, and the data config.
2. train:    Large WaveNet at 96 kHz with an 85 ms window
             (models/wavenet_96k_large.json) and a 341 ms window
             (models/wavenet_96k_large_long.json), same recipe.
3. evaluate: validation ESR, and a dynamics probe: a loud chord followed by a
             quiet tone. How well does each model follow the gear's gain
             recovering over the next second? -> results.json, probe.png
"""

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import evaluate_ab
import run_ab
import virtual_amp
from nam.train import full, hires

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "nam_full_configs"
MODELS = {
    "85ms": CONFIGS / "models" / "wavenet_96k_large.json",
    "341ms": CONFIGS / "models" / "wavenet_96k_large_long.json",
}
RATE = 96_000
WINDOWS_MS = ((0, 85), (85, 341), (341, 1_200))


def step_data(v3_input: Path, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    input_96k = work / "input_96k.wav"
    if not input_96k.exists():
        hires.make_input(v3_input, input_96k)
    output_96k = work / "output_96k.wav"
    if not output_96k.exists():
        virtual_amp.make_data(
            input_96k, work, amp_fn=virtual_amp.amp_with_memory, rates=(RATE,)
        )
    hires.prepare(input_96k, output_96k, work / "data_96k.json")


def _learning(epochs: int) -> dict:
    _, learning = run_ab._configs(epochs)
    # Same micro-batching for both models; fits a 4 GB GPU with both training
    learning["train_dataloader"]["batch_size"] = 4
    learning["trainer"]["accumulate_grad_batches"] = 4
    return learning


def train_one(work: Path, name: str, epochs: int):
    outdir = work / f"out_{name}"
    if (outdir / "model.nam").exists():
        print(f"{outdir / 'model.nam'} exists; skipping training")
        return
    model = run_ab._load(MODELS[name])
    model["lr_scheduler"]["kwargs"]["gamma"] = 0.01 ** (1.0 / epochs)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Training the {name} model ({epochs} epochs)", flush=True)
    full.main(
        run_ab._load(work / "data_96k.json"),
        model,
        _learning(epochs),
        outdir,
        no_show=True,
    )


def step_train(work: Path, epochs: int, parallel: bool):
    if not parallel:
        for name in MODELS:
            train_one(work, name, epochs)
        return
    processes = []
    for name in MODELS:
        log = open(work / f"train_{name}.log", "w")
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--work",
            str(work),
            "--epochs",
            str(epochs),
            "--steps",
            "train",
            "--model",
            name,
        ]
        processes.append((name, subprocess.Popen(cmd, stdout=log, stderr=log), log))
        print(f"Training {name} in the background; log: {work / f'train_{name}.log'}")
    for name, process, log in processes:
        process.wait()
        log.close()
        if process.returncode != 0:
            raise RuntimeError(f"Training {name} failed; see its log")


# --- Dynamics probe ---


def _fade(signal: np.ndarray, ms: float = 2.0) -> np.ndarray:
    n = int(ms * RATE / 1000)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    signal = signal.copy()
    signal[:n] *= ramp
    signal[-n:] *= ramp[::-1]
    return signal


def probe_signals():
    """
    Yields (description, signal, quiet_tone_start). Each probe: 1 s silence, a
    0.4 s loud power chord (or silence for the reference), then a 1.2 s quiet
    tone.
    """
    t = lambda n: np.arange(n) / RATE  # noqa: E731
    n_burst, n_quiet = int(0.4 * RATE), int(1.2 * RATE)
    chord = sum(
        np.sin(2 * np.pi * f * k * t(n_burst)) / k
        for f in (82.41, 123.47, 164.81)
        for k in range(1, 6)
    )
    chord /= np.abs(chord).max()
    for tone_hz in (110.0, 220.0, 440.0):
        quiet = _fade(0.05 * np.sin(2 * np.pi * tone_hz * t(n_quiet)))
        for chord_level in (None, 0.3, 0.6):
            burst = (
                np.zeros(n_burst)
                if chord_level is None
                else _fade(chord_level * chord)
            )
            signal = np.concatenate([np.zeros(RATE), burst, quiet])
            yield (
                {"tone_hz": tone_hz, "chord_level": chord_level},
                signal,
                RATE + n_burst,
            )


def _on_gear_time(prediction: np.ndarray, delay: int) -> np.ndarray:
    """
    The model was trained with `delay`: its output at sample n estimates the
    gear's output at n + delay. Shift it onto the gear's time axis.
    """
    out = np.zeros_like(prediction)
    if delay < 0:
        out[: len(prediction) + delay] = prediction[-delay:]
    elif delay > 0:
        out[delay:] = prediction[:-delay]
    else:
        out[:] = prediction
    return out


def _window(signal, start, ms0, ms1):
    return signal[start + int(ms0 * RATE / 1000) : start + int(ms1 * RATE / 1000)]


def _rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)


def evaluate_probe(models: dict, delay: int):
    """
    Gain reduction: the quiet tone's level after the chord minus its level
    with no chord. For a model, both levels are the model's own, so its
    steady level error cancels and only what it remembers of the chord is left.
    """
    gear = virtual_amp.process_at(RATE, virtual_amp.amp_with_memory)
    rows, curves = [], None
    references = {}  # tone_hz -> {"gear": ..., model name: ...} with no chord
    for info, signal, q0 in probe_signals():
        outputs = {"gear": gear(signal)}
        for name, model in models.items():
            with torch.no_grad():
                y = model(torch.from_numpy(signal.astype(np.float32))).numpy()
            outputs[name] = _on_gear_time(y.astype(np.float64), delay)
        if info["chord_level"] is None:
            references[info["tone_hz"]] = outputs
        reference = references[info["tone_hz"]]
        truth = outputs["gear"]
        row = dict(info)
        for ms0, ms1 in WINDOWS_MS:
            key = f"{ms0}-{ms1}ms"
            t_w = _window(truth, q0, ms0, ms1)
            for name, out in outputs.items():
                row[f"{name}_gain_reduction_db_{key}"] = _rms_db(
                    _window(out, q0, ms0, ms1)
                ) - _rms_db(_window(reference[name], q0, ms0, ms1))
            for name in models:
                p_w = _window(outputs[name], q0, ms0, ms1)
                row[f"{name}_level_error_db_{key}"] = _rms_db(p_w) - _rms_db(t_w)
                row[f"{name}_esr_{key}"] = float(
                    np.mean((p_w - t_w) ** 2) / np.mean(t_w**2)
                )
        rows.append(row)
        if info == {"tone_hz": _PLOT_TONE_HZ, "chord_level": 0.6}:
            curves = (q0, truth, {n: outputs[n] for n in models})
    return rows, curves


_PLOT_TONE_HZ = 220.0
# Frames of exactly two periods of the plotted tone, so the level doesn't ripple
_PLOT_FRAME = int(round(2 * RATE / _PLOT_TONE_HZ))


def _frame_levels_db(x, start, total_ms=1_200.0):
    frames = int(total_ms / 1000 * RATE / _PLOT_FRAME)
    seg = x[start : start + frames * _PLOT_FRAME].reshape(frames, _PLOT_FRAME)
    return 20 * np.log10(np.sqrt(np.mean(seg**2, axis=1)) + 1e-12)


def _plot(curves, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q0, truth, predictions = curves
    levels = _frame_levels_db(truth, q0)
    t_ms = (np.arange(len(levels)) + 0.5) * _PLOT_FRAME / RATE * 1000
    plt.figure(figsize=(9, 4.5))
    plt.plot(t_ms, levels, "k", lw=2, label="Gear (truth)")
    for name, p in predictions.items():
        plt.plot(t_ms, _frame_levels_db(p, q0), label=f"{name} window")
    for edge in (85, 341):
        plt.axvline(edge, color="gray", ls=":", lw=1)
    plt.xlabel("Time after the loud chord (ms)")
    plt.ylabel("Level of the quiet tone (dB)")
    plt.title("Gain recovery after a loud chord (220 Hz tone, chord level 0.6)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def step_evaluate(work: Path):
    data_path = work / "data_96k.json"
    delay = run_ab._load(data_path)["common"]["delay"]
    models, results = {}, {"validation": {}}
    for name in MODELS:
        model_path = work / f"out_{name}" / "model.nam"
        model = evaluate_ab.load(model_path)
        models[name] = model
        x, y, rate = evaluate_ab.validation_pair(data_path, model.receptive_field)
        with torch.no_grad():
            pred = model(x).numpy().astype(np.float64)
        trim = slice(int(0.05 * rate), None)
        results["validation"][name] = {
            "receptive_field": model.receptive_field,
            "esr": evaluate_ab.esr(pred[trim], y[trim]),
            "band_esr_db": evaluate_ab.band_esr_db(pred[trim], y[trim], rate),
        }
    rows, curves = evaluate_probe(models, delay)
    results["probe"] = rows
    with_chord = [r for r in rows if r["chord_level"] is not None]
    summary = {}
    for ms0, ms1 in WINDOWS_MS:
        key = f"{ms0}-{ms1}ms"
        summary[key] = {
            **{
                f"{name}_gain_reduction_db": float(
                    np.mean([r[f"{name}_gain_reduction_db_{key}"] for r in with_chord])
                )
                for name in ("gear", *MODELS)
            },
            **{
                f"{name}_mean_abs_level_error_db": float(
                    np.mean([abs(r[f"{name}_level_error_db_{key}"]) for r in with_chord])
                )
                for name in MODELS
            },
            **{
                f"{name}_mean_esr": float(
                    np.mean([r[f"{name}_esr_{key}"] for r in with_chord])
                )
                for name in MODELS
            },
        }
    results["probe_summary"] = summary
    with open(work / "results.json", "w") as fp:
        json.dump(results, fp, indent=2)
    if curves is not None:
        _plot(curves, work / "probe.png")

    print("\nValidation ESR (9 s of held-out playing):")
    for name, r in results["validation"].items():
        print(f"  {name:>5} window: {r['esr']:.5f}")
    print("\nQuiet tone after a loud chord, gain reduction (mean over 6 probes):")
    print(
        "  window after chord |     gear |      85ms model |     341ms model "
        "| ESR 85ms | ESR 341ms"
    )
    for key, s in summary.items():
        gear_db = s["gear_gain_reduction_db"]

        def share(name):
            db = s[f"{name}_gain_reduction_db"]
            # "+ 0.0" turns -0.0 into 0.0
            pct = (
                f"({100 * db / gear_db + 0.0:3.0f}%)" if abs(gear_db) >= 0.5 else " " * 6
            )
            return f"{db:+6.2f} dB {pct}"

        print(
            f"  {key:>18} | {gear_db:+5.2f} dB | {share('85ms')} | {share('341ms')} "
            f"| {s['85ms_mean_esr']:8.4f} | {s['341ms_mean_esr']:9.4f}"
        )
    print(f"\nWrote {work / 'results.json'} and {work / 'probe.png'}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--v3-input", type=Path, help="Standard NAM v3 input")
    parser.add_argument(
        "--work", type=Path, default=REPO / "experiments" / "work_memory"
    )
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--steps", default="data,train,evaluate")
    parser.add_argument(
        "--parallel", action="store_true", help="Train both models at the same time"
    )
    parser.add_argument("--model", choices=sorted(MODELS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    steps = set(args.steps.split(","))
    if "data" in steps:
        if args.v3_input is None:
            parser.error("--v3-input is required for the data step")
        step_data(args.v3_input, args.work)
    if "train" in steps:
        if args.model is not None:
            train_one(args.work, args.model, args.epochs)
        else:
            step_train(args.work, args.epochs, args.parallel)
    if "evaluate" in steps:
        step_evaluate(args.work)


if __name__ == "__main__":
    main()
