"""
Run audio through the plugin's real signal path, from Python.

Thin wrapper around the `plugin_check` binary (see README.md for how to build
it). Everything here is just moving float64 in and out of it.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXE = HERE / "plugin_check"
GRID = REPO / "experiments" / "work_grid"
BLOCK = 64

# So `from nam.train import aliasing` and the experiment helpers resolve.
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))


def require_exe():
    if not EXE.exists():
        raise SystemExit(
            f"{EXE} not built. See {HERE / 'README.md'} for the compile line."
        )


def run(model_path, host_rate: int, x: np.ndarray):
    """
    Push `x` (float64, mono, at `host_rate`) through the plugin.

    :return: (facts dict from the binary's stderr, output array) — the output is
        None if the run failed.
    """
    require_exe()
    xin = HERE / f"_in_{host_rate}.f64"
    xout = HERE / f"_out_{host_rate}.f64"
    np.asarray(x, dtype=np.float64).tofile(xin)
    proc = subprocess.run(
        [str(EXE), str(model_path), str(host_rate), str(BLOCK), str(xin), str(xout)],
        capture_output=True,
        text=True,
    )
    facts = {}
    for line in proc.stderr.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                facts.update(json.loads(line))
            except json.JSONDecodeError:
                facts["raw"] = line
    if proc.returncode != 0:
        facts["failed"] = True
        return facts, None
    return facts, np.fromfile(xout, dtype=np.float64)


def model_path(name: str) -> Path:
    """A model from the grid's work directory, by name."""
    return GRID / f"out_{name}" / "model.nam"
