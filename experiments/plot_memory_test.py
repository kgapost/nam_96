"""
The memory test's figure: how each arm's gain recovery compares with the gear.

    python experiments/plot_memory_test.py [--work work_memory]

The same measurement as the long-memory figure (experiments/plot_memory.py),
but holding the window fixed at 341 ms and varying what the grid held fixed:
the training material, the channel count and the number of epochs. Writes
experiments/results/memory_test.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import evaluate_ab
import run_grid
import run_memory_test as test

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "experiments" / "results"
FIGURE_TONE_HZ = 110.0
FIGURE_CHORD_LEVEL = 0.6
STYLES = {
    "gear": dict(color="black", lw=2.4, zorder=5, label="Gear"),
    "baseline": dict(color="#c44e52", lw=1.6, label="baseline"),
    "data": dict(color="#4c72b0", lw=1.8, label="+ recovery material"),
    "order": dict(color="#8dabd4", lw=1.4, ls="--", label="control (silence moved)"),
    "capacity": dict(color="#dd8452", lw=1.4, label="48/24 channels"),
    "epochs": dict(color="#55a868", lw=1.4, label="400 epochs"),
}


def curves(work: Path, arms, cache: Path = None):
    """{arm: gain-reduction trace in dB per 10 ms frame}, plus the gear's."""
    if cache is not None and cache.exists():
        stored = np.load(cache, allow_pickle=False)
        print(f"Loaded traces from {cache}")
        return {k: stored[k] for k in stored.files}
    device = run_grid._device()
    out = {}
    for name, model_path, _ in test.targets(work, arms):
        if not model_path.exists():
            print(f"{name}: {model_path} missing; skipping")
            continue
        model = evaluate_ab.load(model_path)
        probes = test.recovery_curves(model, device)
        with_chord = probes[(FIGURE_TONE_HZ, FIGURE_CHORD_LEVEL)]
        without = probes[(FIGURE_TONE_HZ, None)]
        for who, key in (("gear", "gear"), (name, "model")):
            a = test._envelope_db(with_chord[key], test.RATE)
            b = test._envelope_db(without[key], test.RATE)
            n = min(len(a), len(b))
            if who == "gear" and "gear" in out:
                continue
            out[who] = a[:n] - b[:n]
        print(f"Ran the probe through {name}", flush=True)
    if cache is not None:
        np.savez_compressed(cache, **out)
        print(f"Cached traces in {cache}")
    return out


def plot(traces, path: Path):
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for who in ["gear", "baseline", "order", "data", "capacity", "epochs"]:
        if who not in traces:
            continue
        y = traces[who]
        ax.plot(np.arange(len(y)) * test.FRAME_MS, y, **STYLES[who])
    for edge in test.PROBE_WINDOW_MS:
        ax.axvline(edge, color="0.8", ls=":", lw=1.0, zorder=0)
        ax.text(edge, 0.02, f" {edge} ms", color="0.45", fontsize=8,
                va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 500)
    ax.set_xlabel("Time after the chord ends (ms)")
    ax.set_ylabel("Gain reduction (dB)")
    ax.set_title(
        f"Gain recovery at a fixed {test.WINDOW_MS} ms window "
        f"({FIGURE_TONE_HZ:g} Hz tone, chord {FIGURE_CHORD_LEVEL}, 96 kHz)"
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(alpha=0.25, lw=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"\nWrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", type=Path, default=REPO / "experiments" / "work_memory"
    )
    parser.add_argument("--arms", default=",".join(test.ARMS))
    args = parser.parse_args()
    arms = [a for a in args.arms.split(",") if a]
    traces = curves(args.work, arms, cache=args.work / "memory_test_traces.npz")
    plot(traces, RESULTS / "memory_test.png")


if __name__ == "__main__":
    main()
