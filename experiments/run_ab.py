"""
Reproduce the 48 kHz vs 96 kHz comparison on a simulated amp.

    python experiments/run_ab.py --v3-input /path/to/input.wav

`input.wav` is the standard NAM v3 input (see the NAM docs). Steps, each skipped
if its output already exists in --work:

1. data:     96 kHz input (`nam-hires make-input`), virtual-amp "recordings" at
             96 and 48 kHz, and data configs for both.
2. train:    the Large WaveNet at 48 kHz (dilations 1..512) and at 96 kHz
             (1..1024) with the same recipe.
3. evaluate: accuracy (ESR) and aliasing (ASR) -> results.json
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

import evaluate_ab
import virtual_amp
from nam.data import wav_to_np
from nam.train import core, full, hires

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "nam_full_configs"


def _load(path: Path) -> dict:
    with open(path) as fp:
        return json.load(fp)


def _dump(obj: dict, path: Path):
    with open(path, "w") as fp:
        json.dump(obj, fp, indent=4)


def step_data(v3_input: Path, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    input_96k = work / "input_96k.wav"
    if not input_96k.exists():
        hires.make_input(v3_input, input_96k)
    out_96k, out_48k = work / "output_96k.wav", work / "output_48k.wav"
    if not (out_96k.exists() and out_48k.exists()):
        virtual_amp.make_data(input_96k, work)
    data_96k = hires.prepare(input_96k, out_96k, work / "data_96k.json")
    # 48 kHz counterpart: same layout and recipe, latency calibrated at 48 kHz
    calibration = core._calibrate_latency_v3(
        wav_to_np(out_48k),
        manual_available=False,
        show_plots=False,
        _override_suppress_plots=True,
    )
    data_48k = deepcopy(data_96k)
    data_48k["_notes"] = ["48 kHz counterpart of data_96k.json"]
    data_48k["train"]["ny"] = 8192
    data_48k["common"].update(
        x_path=str(v3_input.resolve()),
        y_path=str(out_48k.resolve()),
        delay=int(calibration.recommended),
    )
    _dump(data_48k, work / "data_48k.json")


def _configs(epochs: int):
    gamma = 0.01 ** (1.0 / epochs)
    model_96k = _load(CONFIGS / "models" / "wavenet_96k_large.json")
    model_96k["lr_scheduler"]["kwargs"]["gamma"] = gamma
    model_48k = deepcopy(model_96k)
    for layer_array in model_48k["net"]["config"]["layers_configs"]:
        layer_array["dilations"] = [2**i for i in range(10)]
    learning = _load(CONFIGS / "learning" / "hq_96k.json")
    learning["trainer"]["max_epochs"] = epochs
    if torch.cuda.is_available():
        learning["trainer"]["accelerator"] = "gpu"
    elif torch.backends.mps.is_available():
        learning["trainer"]["accelerator"] = "mps"
    else:
        print("WARNING: no GPU found; training on the CPU will be slow.")
        learning["trainer"]["accelerator"] = "cpu"
        learning["train_dataloader"]["pin_memory"] = False
    return {"48k": model_48k, "96k": model_96k}, learning


def step_train(work: Path, epochs: int):
    models, learning = _configs(epochs)
    for name, model in models.items():
        outdir = work / f"out_{name}"
        if (outdir / "model.nam").exists():
            print(f"{outdir / 'model.nam'} exists; skipping training")
            continue
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Training the {name} model ({epochs} epochs)")
        full.main(
            _load(work / f"data_{name}.json"),
            deepcopy(model),
            deepcopy(learning),
            outdir,
            no_show=True,
        )


def step_evaluate(work: Path):
    results = {
        name: evaluate_ab.evaluate(
            work / f"out_{name}" / "model.nam", work / f"data_{name}.json"
        )
        for name in ("48k", "96k")
    }
    evaluate_ab.report(results)
    with open(work / "results.json", "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nWrote {work / 'results.json'}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--v3-input", type=Path, help="Standard NAM v3 input (input.wav)"
    )
    parser.add_argument(
        "--work", type=Path, default=REPO / "experiments" / "work", help="Work folder"
    )
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--steps", default="data,train,evaluate")
    args = parser.parse_args()
    steps = set(args.steps.split(","))
    if "data" in steps:
        if args.v3_input is None:
            parser.error("--v3-input is required for the data step")
        step_data(args.v3_input, args.work)
    if "train" in steps:
        step_train(args.work, args.epochs)
    if "evaluate" in steps:
        step_evaluate(args.work)


if __name__ == "__main__":
    main()
