"""
Measure aliasing at the output of the NAM plugin's real signal path, using the
repo's own ASR measurement so the numbers are directly comparable with the
README's grid table.

The trick: nam.train.aliasing.measure() is told model_rate == host_rate, so it
generates the tone at the host rate and does no resampling of its own. All the
resampling that happens is the plugin's. `process` is the plugin.

Validation built in: run each model at its own native rate, where the plugin
does not resample, and the result must reproduce the grid's published ASR. If
it does, the harness is sound and the cross-rate numbers can be trusted.
"""
import json
from pathlib import Path

import numpy as np

from plugin_path import HERE, model_path, run
from nam.train import aliasing

AUDIBLE_MAX_HZ = 20_000.0
FUNDAMENTALS = tuple(float(f) for f in np.round(np.geomspace(110.0, 4_000.0, 8), 1))


def plugin_process(path, host_rate: int, facts_out: dict):
    """A `process` for aliasing.measure() that runs audio through the plugin."""

    def process(x: np.ndarray) -> np.ndarray:
        facts, y = run(path, host_rate, x)
        facts_out.update(facts)
        if y is None:
            raise RuntimeError(f"plugin_check failed: {facts}")
        return y

    return process


def settle_for(facts: dict, host_rate: int) -> float:
    """Comfortably past the model's history, expressed at the host rate."""
    prewarm = facts.get("prewarm_samples_host", 0)
    return max(0.6, 2.5 * prewarm / host_rate)


def run_case(name: str, host_rate: int):
    path = model_path(name)
    facts = {}
    process = plugin_process(path, host_rate, facts)
    # One throwaway call so `facts` is populated before we choose the settle time
    process(np.zeros(int(0.2 * host_rate)))
    settle = settle_for(facts, host_rate)
    result = aliasing.measure(
        process,
        model_rate=host_rate,      # no resampling by `measure`; the plugin does it all
        host_rate=host_rate,
        fundamentals=FUNDAMENTALS,
        settle_seconds=settle,
        max_frequency=AUDIBLE_MAX_HZ,
    )
    result["facts"] = facts
    result["settle_used"] = settle
    return result


# (model, host rate, what the case is for)
CASES = [
    ("amp_85ms_48k", 48_000, "native 48k, the baseline everyone has today"),
    ("amp_85ms_96k", 96_000, "native 96k: must reproduce the grid's -56 dB"),
    ("amp_85ms_192k", 192_000, "native 192k: must reproduce the grid's -103 dB"),
    ("amp_85ms_96k", 48_000, "THE TEST: 96k model on a 48 kHz host"),
    ("amp_85ms_192k", 48_000, "THE TEST: 192k model on a 48 kHz host"),
    ("amp_85ms_192k", 96_000, "192k model on a 96 kHz host"),
    ("amp_683ms_96k", 48_000, "long memory + resampling"),
    ("amp_683ms_96k", 96_000, "long memory, native"),
]


def main():
    rows = []
    for name, host, why in CASES:
        print(f"running {name} @ host {host} ...", flush=True)
        r = run_case(name, host)
        rows.append((name, host, why, r))
        print(f"   worst ASR {r['max_asr_db']:.1f} dB, mean {r['mean_asr_db']:.1f} dB "
              f"(settle {r['settle_used']:.2f} s, "
              f"plugin ran model at {r['facts']['encapsulated_rate_seen_by_plugin']:.0f} Hz)",
              flush=True)

    print("\n" + "=" * 104)
    print(f"{'model':<16}{'host Hz':>9}{'ran model at':>14}{'resampled':>11}"
          f"{'worst ASR':>11}{'mean ASR':>10}   what it tests")
    print("-" * 104)
    for name, host, why, r in rows:
        f = r["facts"]
        print(f"{name:<16}{host:>9}{f['encapsulated_rate_seen_by_plugin']:>14.0f}"
              f"{str(f['resampling']):>11}{r['max_asr_db']:>11.1f}{r['mean_asr_db']:>10.1f}   {why}")
    print("=" * 104)
    with open(HERE / "plugin_asr.json", "w") as fp:
        json.dump([
            {"model": n, "host_rate": h, "why": w,
             "max_asr_db": r["max_asr_db"], "mean_asr_db": r["mean_asr_db"],
             "facts": r["facts"]}
            for n, h, w, r in rows
        ], fp, indent=2)


if __name__ == "__main__":
    main()
