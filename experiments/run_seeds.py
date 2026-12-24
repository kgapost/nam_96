"""
Is "converted from 48 kHz" really cleaner than "trained at 96 kHz" at 341 ms,
or is that one lucky training run?

    python experiments/run_seeds.py

In the grid, amp_341ms_48k converted to 96 kHz scored -54 dB worst-case aliasing
against -50 dB for amp_341ms_96k, while at 85 and 683 ms the trained model won.
Each was a single run. This trains both 341 ms models again with other random
seeds (the grid's data, recipe and 200 epochs; only the seed changes), converts
the 48 kHz ones, and compares the gap with the seed-to-seed spread. The grid's
own pair is seed 0.

Writes results_seeds.json and results_seeds_table.md to --work.
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

import evaluate_ab
import run_ab
import run_grid
from nam.train import aliasing, hires

REPO = Path(__file__).resolve().parents[1]
GRID = REPO / "experiments" / "work_grid"
RIG, WINDOW_MS = "amp", 341
RATES = (48_000, 96_000)
KINDS = ("trained", "converted", "native48")
# The tones where aliasing is well above the numerical floor in every model:
# a steadier score than the single worst tone.
LOUD_AMPLITUDE, HIGH_HZ = 0.5, 1_000.0


def model_path(work: Path, rate: int, seed: int) -> Path:
    if seed == 0:
        return GRID / f"out_{run_grid.model_name(RIG, WINDOW_MS, rate)}" / "model.nam"
    return work / f"out_{rate // 1000}k_seed{seed}" / "model.nam"


def converted_path(work: Path, seed: int) -> Path:
    return work / f"converted_seed{seed}.nam"


def train_one(work: Path, rate: int, seed: int, epochs: int):
    from nam.train import full  # Seeds torch with 0 on import, so seed after it

    outdir = model_path(work, rate, seed).parent
    outdir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    t0 = time.time()
    full.main(
        run_ab._load(run_grid.data_config_path(GRID, RIG, rate)),
        run_grid.model_config(WINDOW_MS, rate, epochs),
        run_grid.learning_config(epochs),
        outdir,
        no_show=True,
    )
    hours = (time.time() - t0) / 3600
    run_ab._dump(
        {"hours": hours, "epochs": epochs, "seed": seed}, outdir / "training_time.json"
    )


def step_train(work: Path, seeds, epochs: int, jobs: int):
    """Seed by seed, so an interrupted run still leaves complete pairs."""

    def launch(job):
        rate, seed = job
        name = f"{rate // 1000}k_seed{seed}"
        if model_path(work, rate, seed).exists():
            print(f"{name}: already trained; skipping", flush=True)
            return None
        log_path = work / f"train_{name}.log"
        print(f"Training {name}; log: {log_path}", flush=True)
        command = [sys.executable, str(Path(__file__).resolve())]
        command += ["--work", str(work), "--epochs", str(epochs)]
        command += ["--train-one", str(rate), str(seed)]
        with open(log_path, "w") as log:
            code = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        print(f"{name}: {'done' if code == 0 else 'FAILED'}", flush=True)
        return None if code == 0 else name

    todo = [(rate, seed) for seed in seeds if seed != 0 for rate in RATES]
    with ThreadPoolExecutor(jobs) as pool:
        failed = [name for name in pool.map(launch, todo) if name]
    if failed:
        raise SystemExit(f"Training failed for {', '.join(failed)}; see the logs")


def score(path: Path, rate: int) -> dict:
    """ESR and aliasing, measured the way the grid measures them."""
    model = evaluate_ab.load(path)
    x, y, _ = evaluate_ab.validation_pair(
        run_grid.data_config_path(GRID, RIG, rate), model.receptive_field
    )
    pred = run_grid._predict(model, x, run_grid._device())
    trim = slice(int(0.05 * rate), None)
    esr = run_grid._esr(
        run_grid._band_limit(pred[trim], rate), run_grid._band_limit(y[trim], rate)
    )
    asr = aliasing.measure_nam_file(
        path, host_rate=rate, max_frequency=run_grid.AUDIBLE_MAX_HZ
    )
    loud = [
        t["asr_db"]
        for t in asr["tones"]
        if t["amplitude"] == LOUD_AMPLITUDE and t["f0"] > HIGH_HZ
    ]
    return {
        "esr": esr,
        "worst_asr_db": asr["max_asr_db"],
        "loud_high_asr_db": float(np.mean(loud)),
        "tones": asr["tones"],
    }


def step_evaluate(work: Path, seeds) -> dict:
    jobs = {}
    for seed in seeds:
        source, converted = model_path(work, 48_000, seed), converted_path(work, seed)
        hires.convert(source, converted, factor=2, force=True)
        jobs[seed, "trained"] = (model_path(work, 96_000, seed), 96_000)
        jobs[seed, "converted"] = (converted, 96_000)
        jobs[seed, "native48"] = (source, 48_000)
    # Spawned, because CUDA does not survive a fork
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        futures = {key: pool.submit(score, *job) for key, job in jobs.items()}
        results = {str(seed): {} for seed in seeds}
        for (seed, kind), future in futures.items():
            results[str(seed)][kind] = future.result()
    run_ab._dump(results, work / "results_seeds.json")
    return results


def step_report(work: Path, results: dict):
    lines = []
    for key, title in (
        ("worst_asr_db", "Worst aliasing (dB)"),
        ("loud_high_asr_db", "Mean aliasing, loud tones above 1 kHz (dB)"),
        ("esr", "Validation ESR"),
    ):
        fmt = "{:.4f}" if key == "esr" else "{:.1f}"
        values = {k: np.array([r[k][key] for r in results.values()]) for k in KINDS}
        values["gap"] = values["trained"] - values["converted"]
        lines += [
            f"\n**{title}**\n",
            "| Seed | Trained at 96 | Converted to 96 | Trained - converted | 48 native |",
            "|---|---:|---:|---:|---:|",
        ]
        columns = [values[k] for k in ("trained", "converted", "gap", "native48")]
        for i, seed in enumerate(results):
            cells = " | ".join(fmt.format(c[i]) for c in columns)
            lines.append(f"| {seed} | {cells} |")
        for name, fn in (("mean", np.mean), ("std dev", lambda v: np.std(v, ddof=1))):
            if len(results) > 1:
                cells = " | ".join(fmt.format(fn(c)) for c in columns)
                lines.append(f"| *{name}* | {cells} |")
    table = "\n".join(lines).strip()
    print(table)
    (work / "results_seeds_table.md").write_text(table + "\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--work", type=Path, default=REPO / "experiments" / "work_seeds"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    # The grid's count, not its new default: seed 0 is the grid's 200-epoch pair.
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=3, help="Trainings at once")
    parser.add_argument(
        "--train-one", type=int, nargs=2, default=None, help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.train_one is not None:
        train_one(args.work, *args.train_one, args.epochs)
        return
    step_train(args.work, args.seeds, args.epochs, args.jobs)
    step_report(args.work, step_evaluate(args.work, args.seeds))


if __name__ == "__main__":
    main()
