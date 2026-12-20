"""
The receptive field x sample rate grid: 85/341/683 ms at 48/96/192 kHz, on two
simulated rigs, plus 48 kHz models converted to run natively at 96 and 192 kHz.

    python experiments/run_grid.py --v3-input /path/to/input.wav

Steps, each skipped if its output already exists in --work:

1. data:     the extended capture input at 48, 96 and 192 kHz
             (`nam-hires make-input --extended`), both rigs "recorded" at all
             three rates, and a data config for each. `amp` is the amp with
             compressor and sag, DI out; `rig_room` is the same amp into a 4x12
             cab with a close mic and a room mic.
2. train:    one Large WaveNet (24/12, Tanh) per window and rate, same recipe
             for all, plus one control per rig: 683 ms at 96 kHz trained on the
             plain v3 part only, to show whether the extended file earns its
             place.
3. convert:  each 48 kHz model converted to run natively at 96 and 192 kHz
             (`nam-hires convert`), the "96 conv." and "192 conv." columns.
4. evaluate: accuracy, aliasing and memory probes -> results_grid.json.
5. bench:    inference cost with the real plugin engine (NAM Core, C++).
6. report:   the README table.

Full precision throughout: TF32 is off, because the target ESRs are around 1e-4
and on this GPU TF32 was worth at most 9% in time (experiments/bench_grid.py).

Alignment: the data configs are written with `delay` 0 rather than a calibrated
latency. A simulated reamp has no interface latency to correct, and the blip
onset the calibration looks for arrives at a rate-dependent moment on gear this
nonlinear: on the `amp` rig it read -42 samples (48 kHz scale) from the 48 kHz
file but -106 from the 96 and 192 kHz files, a 1.3 ms difference. That would
offset the rate columns against each other, and a converted 48 kHz model would
be measured against validation audio aligned differently from its own training
data, which would look like error it doesn't have. The gear's own group delay
(3.1 ms on `amp`, 6.4 ms on `rig_room`) stays in the target, where it belongs:
it is part of what the model should reproduce.
"""

import argparse
import json
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import bench_grid
import run_ab
import virtual_amp
from nam.data import wav_to_np
from nam.train import hires

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "nam_full_configs"
RIGS = ("amp", "rig_room")
RATES = bench_grid.RATES
WINDOWS = bench_grid.WINDOWS
# Where the extended material starts: the control models train on the plain v3
# part only, which ends here.
V3_TRAIN_SECONDS = 181.0
# No interface latency in a simulated reamp; see the module docstring.
SIMULATED_LATENCY = 0
BATCH_SIZE = 16
ACCUMULATE = 1


def model_name(rig: str, window_ms: int, rate: int, v3_only: bool = False) -> str:
    return f"{rig}_{window_ms}ms_{rate // 1000}k" + ("_v3only" if v3_only else "")


def grid_models():
    """(name, rig, window_ms, rate, v3_only), cheapest to train first."""
    out = []
    for window_ms in WINDOWS:
        for rate in RATES:
            for rig in RIGS:
                out.append((model_name(rig, window_ms, rate), rig, window_ms, rate, False))
    for rig in RIGS:
        out.append(
            (model_name(rig, 683, 96_000, True), rig, 683, 96_000, True)
        )
    out.sort(key=lambda m: bench_grid.MAX_DILATION[m[2]][m[3]])
    return out


# --- 1. data ---


def input_path(work: Path, rate: int) -> Path:
    return work / f"input_ext_{rate}.wav"


def output_path(work: Path, rig: str, rate: int) -> Path:
    return work / f"output_{rig}_{rate}.wav"


def data_config_path(work: Path, rig: str, rate: int, v3_only: bool = False) -> Path:
    suffix = "_v3only" if v3_only else ""
    return work / f"data_{rig}_{rate}{suffix}.json"


def step_data(v3_input: Path, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    for rate in RATES:
        if not input_path(work, rate).exists():
            hires.make_input(v3_input, input_path(work, rate), rate=rate, extended=True)

    missing = [
        (rig, rate)
        for rig in RIGS
        for rate in RATES
        if not output_path(work, rig, rate).exists()
    ]
    if missing:
        print(f"\n=== Running the gear ({len(missing)} outputs missing)", flush=True)
        t0 = time.time()
        x48 = wav_to_np(input_path(work, 48_000))
        outputs = virtual_amp.rig_outputs(x48, rates=RATES)
        for rig, by_rate in outputs.items():
            for rate, y in by_rate.items():
                path = output_path(work, rig, rate)
                if not path.exists():
                    virtual_amp.write24(y, path, rate)
                    print(f"Wrote {path} (peak {np.abs(y).max():.3f})")
        del outputs
        print(f"The gear took {(time.time() - t0) / 60:.1f} min", flush=True)

    for rig in RIGS:
        for rate in RATES:
            path = data_config_path(work, rig, rate)
            if path.exists():
                print(f"{path} exists; skipping prepare")
                continue
            print(f"\n=== Preparing {rig} at {rate} Hz", flush=True)
            config = hires.prepare(
                input_path(work, rate),
                output_path(work, rig, rate),
                path,
                latency=SIMULATED_LATENCY,
            )
            config["_notes"] = config["_notes"] + [
                "delay is 0: a simulated reamp has no interface latency, and the "
                "same alignment at every rate keeps the rate columns, and the "
                "converted models, comparable (see the module docstring)."
            ]
            run_ab._dump(config, path)
        # The control: the same data, but training stops where the extension
        # starts. The validation part is untouched, so the two models are
        # compared on the same audio.
        control = data_config_path(work, rig, 96_000, v3_only=True)
        if not control.exists():
            config = run_ab._load(data_config_path(work, rig, 96_000))
            config["_notes"] = [
                "Control: trains on the plain v3 part only (the first "
                f"{V3_TRAIN_SECONDS:.0f} s), same validation as "
                f"data_{rig}_96000.json."
            ]
            config["train"]["stop_seconds"] = V3_TRAIN_SECONDS
            run_ab._dump(config, control)
            print(f"Wrote {control}")


# --- 2. train ---


def model_config(window_ms: int, rate: int, epochs: int) -> dict:
    """The Large 24/12 config, with the dilations this window and rate need."""
    config = run_ab._load(CONFIGS / "models" / "wavenet_96k_large.json")
    n_layers = bench_grid.num_layers_for(window_ms, rate)
    dilations = [2**i for i in range(n_layers)]
    for layer_array in config["net"]["config"]["layers_configs"]:
        layer_array["dilations"] = list(dilations)
    config["_notes"] = [
        f"Large 24/12 WaveNet, {window_ms} ms window at {rate} Hz: "
        f"dilations 1..{dilations[-1]} in both layer arrays.",
        f"gamma decays the learning rate to 1% over {epochs} epochs.",
    ]
    config["lr_scheduler"]["kwargs"]["gamma"] = 0.01 ** (1.0 / epochs)
    return config


def learning_config(epochs: int) -> dict:
    learning = run_ab._load(CONFIGS / "learning" / "hq_96k.json")
    learning["_notes"] = [
        f"{epochs} epochs, the same recipe for every model in the grid.",
        f"batch_size {BATCH_SIZE} x accumulate_grad_batches {ACCUMULATE}.",
    ]
    learning["trainer"]["max_epochs"] = epochs
    learning["trainer"]["accumulate_grad_batches"] = ACCUMULATE
    learning["train_dataloader"]["batch_size"] = BATCH_SIZE
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found; the grid needs one.")
    learning["trainer"]["accelerator"] = "gpu"
    return learning


def train_one(work: Path, name: str, epochs: int):
    from nam.train import full

    match = [m for m in grid_models() if m[0] == name]
    if not match:
        raise SystemExit(f"Unknown model {name!r}")
    _, rig, window_ms, rate, v3_only = match[0]
    outdir = work / f"out_{name}"
    if (outdir / "model.nam").exists():
        print(f"{outdir / 'model.nam'} exists; skipping training")
        return
    # Full precision, for the target ESRs and to match the earlier results
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    outdir.mkdir(parents=True, exist_ok=True)
    data = run_ab._load(data_config_path(work, rig, rate, v3_only))
    print(f"\n=== Training {name} ({epochs} epochs)", flush=True)
    t0 = time.time()
    full.main(
        data,
        model_config(window_ms, rate, epochs),
        learning_config(epochs),
        outdir,
        no_show=True,
    )
    hours = (time.time() - t0) / 3600
    with open(outdir / "training_time.json", "w") as fp:
        json.dump({"hours": hours, "epochs": epochs}, fp)
    print(f"{name} trained in {hours:.2f} h", flush=True)


def step_train(work: Path, epochs: int, only=None):
    """
    One subprocess per model, in sequence: a fresh process frees the GPU
    between models, and each model's output goes to its own log.
    """
    for name, *_ in grid_models():
        if only and name not in only:
            continue
        if (work / f"out_{name}" / "model.nam").exists():
            print(f"{name}: already trained; skipping")
            continue
        log_path = work / f"train_{name}.log"
        print(f"Training {name}; log: {log_path}", flush=True)
        with open(log_path, "w") as log:
            result = subprocess.run(
                [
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
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode != 0:
            raise RuntimeError(f"Training {name} failed; see {log_path}")


# --- 3. convert ---


def converted_name(rig: str, window_ms: int, factor: int) -> str:
    return f"{model_name(rig, window_ms, 48_000)}_conv{factor}"


def step_convert(work: Path):
    for rig in RIGS:
        for window_ms in WINDOWS:
            source = work / f"out_{model_name(rig, window_ms, 48_000)}" / "model.nam"
            if not source.exists():
                print(f"{source} missing; skipping conversion")
                continue
            for factor in (2, 4):
                name = converted_name(rig, window_ms, factor)
                destination = work / f"out_{name}" / "model.nam"
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    print(f"{destination} exists; skipping")
                    continue
                hires.convert(source, destination, factor=factor)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--v3-input", type=Path, help="Standard NAM v3 input (input.wav)"
    )
    parser.add_argument(
        "--work", type=Path, default=REPO / "experiments" / "work_grid"
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--steps", default="data,train,convert,evaluate")
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated model names to train (default: all that are missing)",
    )
    parser.add_argument("--model", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    steps = [s for s in args.steps.split(",") if s]
    if "data" in steps:
        if args.v3_input is None:
            parser.error("--v3-input is required for the data step")
        step_data(args.v3_input, args.work)
    if "train" in steps:
        if args.model is not None:
            train_one(args.work, args.model, args.epochs)
        else:
            step_train(
                args.work,
                args.epochs,
                only=set(args.only.split(",")) if args.only else None,
            )
    if "convert" in steps:
        step_convert(args.work)
    if "evaluate" in steps:
        raise SystemExit("The evaluate step is not written yet.")


if __name__ == "__main__":
    main()
