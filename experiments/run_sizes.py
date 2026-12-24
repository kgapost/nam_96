"""
What do the window, the sample rate and the model size each do to each metric?

    python experiments/run_sizes.py --steps existing      # no training
    python experiments/run_sizes.py --steps train,new

The grid (run_grid.py) covers window x rate at one size, 24/12. This adds the
recovery gap for those models, and trains other sizes at the cells that show
what size does, and whether its effect depends on the window, rate or rig. Same
data, recipe, 200 epochs and scoring as the grid, one run each.

Writes results_sizes.json to --work, one entry per model, and
results_sizes_table.md: every window x rate x size, measured where a model
exists and inferred (marked ~) where none does.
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
import run_memory_test

REPO = Path(__file__).resolve().parents[1]
GRID = REPO / "experiments" / "work_grid"
MEMORY = REPO / "experiments" / "work_memory"
GRID_SIZE = 24
EPOCHS = 200
# (rig, window ms, rate, channels of the first layer array; the second has half)
NEW = (
    ("amp", 85, 48_000, 16),  # The stock NAM's size, window and rate
    ("amp", 85, 96_000, 16),
    ("amp", 341, 96_000, 16),
    ("amp", 85, 48_000, 48),
    ("amp", 85, 96_000, 48),
    ("rig_room", 341, 96_000, 16),
    ("amp", 341, 96_000, 32),
    ("rig_room", 341, 96_000, 48),
)


def name_of(rig, window_ms, rate, channels) -> str:
    return f"{run_grid.model_name(rig, window_ms, rate)}_{channels}ch"


def model_config(window_ms: int, rate: int, channels: int, epochs: int) -> dict:
    """The grid's config with another width; the second array has half of it."""
    config = run_grid.model_config(window_ms, rate, epochs)
    first, second = config["net"]["config"]["layers_configs"]
    first["channels"] = second["input_size"] = channels
    first["head"]["out_channels"] = second["channels"] = channels // 2
    config["_notes"][0] = (
        f"WaveNet {channels}/{channels // 2}, {window_ms} ms window at {rate} Hz."
    )
    return config


def train_one(work: Path, index: int, epochs: int):
    from nam.train import full

    rig, window_ms, rate, channels = NEW[index]
    outdir = work / f"out_{name_of(*NEW[index])}"
    outdir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    full.main(
        run_ab._load(run_grid.data_config_path(GRID, rig, rate)),
        model_config(window_ms, rate, channels, epochs),
        run_grid.learning_config(epochs),
        outdir,
        no_show=True,
    )
    hours = (time.time() - t0) / 3600
    run_ab._dump({"hours": hours, "epochs": epochs}, outdir / "training_time.json")


def score(work: Path, name: str, path: Path, rig: str, rate: int):
    results_path = work / "results_sizes.json"
    results = run_ab._load(results_path) if results_path.exists() else {}
    if name in results:
        return
    if not path.exists():
        print(f"{name}: {path} missing; skipping", flush=True)
        return
    grid = run_ab._load(GRID / "results_grid.json")
    # The grid's own scores are reused; only the recovery gap is new for them
    result = grid.get(name) or run_grid.evaluate_one(
        name, path, run_grid.data_config_path(GRID, rig, rate), rig, GRID
    )
    row = {
        "rig": rig,
        "rate": rate,
        "esr": result["esr_audible"],
        "worst_asr_db": result["asr"]["max_asr_db"],
        "chord_error_db": run_grid._memory_error_db(result),
    }
    if rig == run_memory_test.RIG:
        model = evaluate_ab.load(path)
        row.update(run_memory_test.recovery_gap(model, run_grid._device(), rate=rate))
    results[name] = row
    run_ab._dump(results, results_path)
    print(name, json.dumps(row), flush=True)


def step_existing(work: Path):
    for name, path, _, rig in run_grid.evaluation_targets(GRID):
        rate = run_ab._load(path)["sample_rate"]
        score(work, name, path, rig, int(rate))
    for arm in run_memory_test.LABELS:
        if arm != "baseline":  # The baseline is the grid's own model
            # `data` and `order` hold the grid's validation audio at another
            # offset, but were trained on the same rig: the grid's config serves
            score(work, f"memory_{arm}", MEMORY / f"out_{arm}" / "model.nam", "amp", 96_000)


def step_train(work: Path, epochs: int):
    failed = []
    for index, cell in enumerate(NEW):
        name = name_of(*cell)
        if (work / f"out_{name}" / "model.nam").exists():
            continue
        print(f"{time.strftime('%H:%M')} training {name}", flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--work", str(work)]
        command += ["--epochs", str(epochs), "--train-one", str(index)]
        with open(work / f"train_{name}.log", "w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        if code != 0:
            failed.append(name)
            print(f"{name}: FAILED", flush=True)
        else:
            step_new(work)  # Score as we go, so a stopped run still has results
    if failed:
        raise SystemExit(f"Training failed for {', '.join(failed)}; see the logs")


def step_new(work: Path):
    for cell in NEW:
        name = name_of(*cell)
        path = work / f"out_{name}" / "model.nam"
        if path.exists():
            score(work, name, path, cell[0], cell[2])


# --- report ---

SIZES = (16, 24, 32, 48)
# CPU against the 24/12 model of the same window and rate: NAM Core 98e6836,
# benchmodel, best of three, all sizes timed in one session on one machine. The
# ratio is applied to run_grid's published 24/12 figures, because that session
# ran beside a training job and was about 30% slower than theirs throughout.
CPU_VS_24 = {
    (85, 48_000): (0.531, 1.505, 2.907),
    (85, 96_000): (0.543, 1.529, 2.909),
    (85, 192_000): (0.533, 1.518, 3.002),
    (341, 48_000): (0.542, 1.533, 3.002),
    (341, 96_000): (0.546, 1.535, 2.982),
    (341, 192_000): (0.535, 1.544, 2.968),
    (683, 48_000): (0.521, 1.523, 2.969),
    (683, 96_000): (0.531, 1.519, 2.980),
    (683, 192_000): (0.531, 1.513, 2.986),
}


def cpu_percent(window_ms: int, rate: int, channels: int) -> float:
    base = run_grid.CPU_PERCENT_OF_ONE_CORE[window_ms][rate]
    if channels == GRID_SIZE:
        return base
    return base * CPU_VS_24[window_ms, rate][(16, 32, 48).index(channels)]


def step_report(work: Path) -> str:
    results = run_ab._load(work / "results_sizes.json")

    def measured(rig, window_ms, rate, channels, key):
        name = run_grid.model_name(rig, window_ms, rate)
        if channels != GRID_SIZE:
            name = name_of(rig, window_ms, rate, channels)
            if (rig, window_ms, rate, channels) == ("amp", 341, 96_000, 48):
                name = "memory_capacity"  # Trained for run_memory_test.py
        return results.get(name, {}).get(key)

    def size_effect(rig, window_ms, channels, key):
        """
        The change from 24/12 to this size at 96 kHz, as a factor for ESR and a
        difference for dB. 683 ms borrows 341 ms's; a size nobody trained is
        interpolated between its neighbours over log2(channels).
        """
        window_ms = min(window_ms, 341)
        known = {}
        for c in SIZES:
            value = measured(rig, window_ms, 96_000, c, key)
            if value is not None:
                known[c] = np.log(value) if key == "esr" else value
        delta = np.interp(np.log2(channels), np.log2(list(known)), list(known.values()))
        return float(delta - known[GRID_SIZE])

    def cell(rig, window_ms, rate, channels, key, fmt):
        value = measured(rig, window_ms, rate, channels, key)
        if value is not None:
            return fmt.format(value)
        if key == "worst_asr_db":
            # Size has no effect above the run-to-run spread, so: the rate's mean
            value = np.mean(
                [
                    v
                    for w in run_grid.WINDOWS
                    for c in SIZES
                    if (v := measured(rig, w, rate, c, key)) is not None
                ]
            )
        else:
            base = measured(rig, window_ms, rate, GRID_SIZE, key)
            if rig == "rig_room" and window_ms == 85:
                effect = 0.0  # The room is outside the window at any size
            else:
                effect = size_effect(rig, window_ms, channels, key)
            value = base * np.exp(effect) if key == "esr" else base + effect
        return "~" + fmt.format(value)

    lines = [
        "| Window | Rate | Size | ESR, amp | ESR, amp + cab + room | Worst ASR, amp (dB) "
        "| Error after a loud chord, amp (dB) | Recovery gap, amp (dB) | CPU |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for window_ms in run_grid.WINDOWS:
        for rate in sorted(run_grid.RATES):
            for channels in SIZES:
                at = (window_ms, rate, channels)
                cells = [
                    f"{window_ms} ms",
                    f"{rate // 1000} kHz",
                    f"{channels}/{channels // 2}",
                    cell("amp", *at, "esr", "{:.4f}"),
                    cell("rig_room", *at, "esr", "{:.3f}"),
                    cell("amp", *at, "worst_asr_db", "{:.0f}"),
                    cell("amp", *at, "chord_error_db", "{:.0f}"),
                    cell("amp", *at, "recovery_gap_db", "{:.1f}"),
                    f"{cpu_percent(*at):.0f}%",
                ]
                lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (work / "results_sizes_table.md").write_text(table + "\n")
    print(table)
    return table


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work", type=Path, default=REPO / "experiments" / "work_sizes")
    # The grid's count, not its new default: these are compared with its models
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--steps", default="existing,train,new,report")
    parser.add_argument("--train-one", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.train_one is not None:
        train_one(args.work, args.train_one, args.epochs)
        return
    steps = args.steps.split(",")
    if "existing" in steps:
        step_existing(args.work)
    if "train" in steps:
        step_train(args.work, args.epochs)
    if "new" in steps:
        step_new(args.work)
    if "report" in steps:
        step_report(args.work)


if __name__ == "__main__":
    main()
