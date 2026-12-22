"""
The long-memory figure: how each receptive field follows the gear's gain
recovering after a loud chord.

    python experiments/plot_memory.py [--work work_grid]

Uses the grid's own `amp` models at 96 kHz, so the three windows (85, 341 and
683 ms) are the same recipe, the same data and the same 200 epochs, and the
gear is the one they were trained on: the simulated amp with a compressor
(150 ms release) and power-supply sag (250 ms recovery), taken from its DI out.

Writes experiments/results/memory_probe.png and prints the table that goes with
it in the README.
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
import virtual_amp

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "experiments" / "results"
RATE = 96_000
RIG = "amp"
WINDOWS_MS = run_grid.MEMORY_WINDOWS_MS
# The figure's trace: the loudest chord and the low tone, where the sag and the
# compressor both show most.
FIGURE_TONE_HZ = 110.0
FIGURE_CHORD_LEVEL = 0.6
FRAME_MS = 10.0


def _rms_db(x):
    return 10 * np.log10(float(np.mean(x**2)) + 1e-300)


def _envelope_db(signal, rate, frame_ms=FRAME_MS):
    """Short-term RMS in dB, one point per frame."""
    frame = max(1, int(frame_ms * rate / 1000))
    n = len(signal) // frame
    frames = signal[: n * frame].reshape(n, frame)
    return (
        np.arange(n) * frame_ms,
        10 * np.log10(np.mean(frames**2, axis=1) + 1e-300),
    )


def run_probes(work: Path, cache: Path = None):
    """
    {(tone_hz, chord_level): {"gear": y, model name: y}}, each aligned so that
    sample 0 of the returned arrays is the moment the chord ends.

    Cached, because running six probes through three models takes minutes and
    the figure usually needs more than one try.
    """
    names = [run_grid.model_name(RIG, w, RATE) for w in run_grid.WINDOWS]
    if cache is not None and cache.exists():
        stored = np.load(cache, allow_pickle=False)
        out = {}
        for key in stored.files:
            tone, level, who = key.split("|")
            k = (float(tone), None if level == "none" else float(level))
            out.setdefault(k, {})[who] = stored[key]
        print(f"Loaded probe runs from {cache}")
        return names, out
    models = {n: evaluate_ab.load(work / f"out_{n}" / "model.nam") for n in names}
    device = run_grid._device()
    longest = max(m.receptive_field for m in models.values())
    out = {}
    for description, probe48, _, event48 in run_grid.probe_signals_48k():
        key = (description["tone_hz"], description["chord_level"])
        lead = np.zeros(int(np.ceil(longest * 48_000 / RATE)) + 48_000)
        padded48 = np.concatenate([lead, probe48])
        truth = np.asarray(
            virtual_amp.rig_outputs(
                padded48, rates=(RATE,), rigs={RIG: virtual_amp.RIGS[RIG]}
            )[RIG][RATE],
            dtype=np.float64,
        )
        x = virtual_amp.resample_audio(padded48, 48_000, RATE)
        n = min(len(x), len(truth))
        event = int(round((len(lead) + event48) * RATE / 48_000))
        signals = {"gear": truth[:n][event:]}
        x_t = torch.Tensor(np.asarray(x[:n], dtype=np.float32))
        for name, model in models.items():
            signals[name] = run_grid._predict(model, x_t, device)[event:]
        out[key] = signals
        print(f"Ran the probe: tone {key[0]:g} Hz, chord {key[1]}", flush=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        flat = {}
        for (tone, level), signals in out.items():
            label = "none" if level is None else f"{level:g}"
            for who, signal in signals.items():
                flat[f"{tone:g}|{label}|{who}"] = signal
        np.savez_compressed(cache, **flat)
        print(f"Cached probe runs in {cache}")
    return names, out


def gain_reduction_table(names, probes, chord_level=FIGURE_CHORD_LEVEL):
    """
    How much quieter the tone is than with no chord, per window.

    Each signal is measured against its own no-chord run, so a model's standing
    level error cancels and what is left is only what it remembers of the
    chord. Averaged over the two tones.
    """
    rows = {}
    for ms0, ms1 in WINDOWS_MS:
        key = f"{ms0}-{ms1} ms"
        rows[key] = {}
        for who in ["gear"] + names:
            values = []
            for tone_hz in sorted({k[0] for k in probes}):
                with_chord = probes[(tone_hz, chord_level)][who]
                without = probes[(tone_hz, None)][who]
                a = _rms_db(run_grid._window(with_chord, 0, ms0, ms1, RATE))
                b = _rms_db(run_grid._window(without, 0, ms0, ms1, RATE))
                values.append(a - b)
            rows[key][who] = float(np.mean(values))
    return rows


def plot(names, probes, path: Path):
    key = (FIGURE_TONE_HZ, FIGURE_CHORD_LEVEL)
    reference = probes[(FIGURE_TONE_HZ, None)]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    styles = {
        "gear": dict(color="black", lw=2.4, zorder=5, label="Gear"),
    }
    colors = ["#c44e52", "#dd8452", "#4c72b0"]
    for name, color in zip(names, colors):
        window = name.split("_")[-2]
        styles[name] = dict(color=color, lw=1.6, label=f"{window} window")
    for who in ["gear"] + names:
        t, with_chord = _envelope_db(probes[key][who], RATE)
        _, without = _envelope_db(reference[who], RATE)
        n = min(len(with_chord), len(without))
        ax.plot(t[:n], (with_chord - without)[:n], **styles[who])
    for edge in (85, 341, 683):
        ax.axvline(edge, color="0.8", ls=":", lw=1.0, zorder=0)
        ax.text(edge, 0.02, f" {edge} ms", color="0.45", fontsize=8,
                va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 800)
    ax.set_xlabel("Time after the chord ends (ms)")
    ax.set_ylabel("Gain reduction (dB)")
    ax.set_title(
        f"Gain recovery after a loud chord "
        f"({FIGURE_TONE_HZ:g} Hz tone, chord {FIGURE_CHORD_LEVEL}, 96 kHz)"
    )
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.25, lw=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"\nWrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=REPO / "experiments" / "work_grid")
    args = parser.parse_args()
    names, probes = run_probes(args.work, cache=args.work / "memory_probe_runs.npz")
    rows = gain_reduction_table(names, probes)
    header = ["Gear"] + [n.split("_")[-2] + " window" for n in names]
    print("\n| Gain reduction | " + " | ".join(header) + " |")
    print("|---|" + "---:|" * len(header))
    for window, values in rows.items():
        cells = [f"{values[who]:.1f} dB" for who in ["gear"] + names]
        print(f"| {window} after | " + " | ".join(cells) + " |")
    plot(names, probes, RESULTS / "memory_probe.png")


if __name__ == "__main__":
    main()
