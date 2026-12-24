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
import evaluate_ab
import run_ab
import virtual_amp
from nam.data import wav_to_np
from nam.models.base import resample_audio
from nam.train import aliasing, hires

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

# --- Evaluation settings ---
# Every rate is scored over the same band, so the columns compare like with
# like: a 192 kHz model is not rewarded for error it puts above hearing, nor
# punished for detail a 48 kHz model never had the chance to get wrong.
AUDIBLE_MAX_HZ = 20_000.0
# Error energy over truth energy in each window after a loud event. The last
# window runs past the longest receptive field (683 ms) on purpose: whatever
# the gear still does there, no model in this grid can have learned it.
MEMORY_WINDOWS_MS = ((0, 85), (85, 341), (341, 683), (683, 1_500))
# Inference is chunked so a 192 kHz validation pass fits in GPU memory. The
# model is causal, so a chunk only needs the receptive field before it.
INFERENCE_CHUNK = 1 << 18
PROBE_SILENCE_MS = 1_500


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


# --- 4. evaluate ---


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _predict(model, x: torch.Tensor, device) -> np.ndarray:
    """
    Run a model over a long signal in chunks.

    The model pads internally, so it returns one output sample per input
    sample, and output n depends on inputs up to receptive_field - 1 before it.
    A chunk that is to produce outputs [a, b) is therefore fed inputs
    [a - (receptive_field - 1), b), and its first receptive_field - 1 outputs,
    which only re-derive history already covered, are dropped.

    The result is identical to one uncut call, including the warm-up at the
    very start, where there is no history to give either way.
    """
    model = model.to(device)
    receptive_field = model.receptive_field
    pieces = []
    with torch.no_grad():
        for start in range(0, len(x), INFERENCE_CHUNK):
            stop = min(start + INFERENCE_CHUNK, len(x))
            lo = max(0, start - (receptive_field - 1))
            out = model(x[lo:stop].to(device))
            pieces.append(out[start - lo :].cpu().numpy().astype(np.float64))
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(pieces)


def _band_limit(signal: np.ndarray, rate: int, max_hz: float = AUDIBLE_MAX_HZ):
    """
    Zero-phase brick wall. Measuring, not listening: the pre-ringing a brick
    wall causes does not matter for an energy ratio, and an exact cut is the
    same filter at every rate, which a filter with a transition band is not.
    """
    if max_hz >= 0.5 * rate:
        return signal
    spectrum = np.fft.rfft(signal)
    spectrum[np.fft.rfftfreq(len(signal), 1 / rate) > max_hz] = 0.0
    return np.fft.irfft(spectrum, n=len(signal))


def _esr(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2) / np.mean(target**2))


def _energy_dbfs(signal: np.ndarray) -> float:
    """RMS level in dB, full scale being 1.0."""
    if len(signal) == 0:
        return None
    return float(10 * np.log10(float(np.mean(signal**2)) + 1e-300))


def _fade(signal: np.ndarray, rate: int, ms: float = 2.0) -> np.ndarray:
    n = max(1, int(ms * rate / 1000))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    out = signal.copy()
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def probe_signals_48k():
    """
    Yields (description, signal at 48 kHz, index of the quiet part's start).

    1 s of silence, a 0.4 s loud power chord, then 1.5 s of quiet tone. The
    chord drives the compressor and the sag; how the quiet tone's level
    recovers over the next 1.5 s is what the receptive field has to carry. The
    no-chord case is the reference the others are measured against.
    """
    rate = 48_000
    t = lambda n: np.arange(n) / rate  # noqa: E731
    n_burst = int(0.4 * rate)
    n_quiet = int(PROBE_SILENCE_MS * rate / 1000)
    chord = sum(
        np.sin(2 * np.pi * f * k * t(n_burst)) / k
        for f in (82.41, 123.47, 164.81)
        for k in range(1, 6)
    )
    chord /= np.abs(chord).max()
    for tone_hz in (110.0, 440.0):
        quiet = _fade(0.05 * np.sin(2 * np.pi * tone_hz * t(n_quiet)), rate)
        # chord_level None is the reference: the same quiet tone with no chord
        # before it. Comparing against it separates what a model fails to
        # remember from what it simply cannot do with a quiet tone at all.
        for chord_level in (None, 0.3, 0.6):
            burst = (
                np.zeros(n_burst)
                if chord_level is None
                else _fade(chord_level * chord, rate)
            )
            yield (
                {"probe": "chord", "tone_hz": tone_hz, "chord_level": chord_level},
                np.concatenate([np.zeros(rate), burst, quiet]),
                rate,
                rate + n_burst,
            )


def phrase_that_stops_48k(work: Path, seconds: float = 3.0):
    """
    A real phrase, cut from the validation part of the extended capture, that
    stops dead into silence.

    This is the probe a cab and a room need: after the playing stops the gear
    keeps ringing, and only a model whose window reaches back far enough can
    keep ringing with it. The phrase is real playing the model never trained
    on; inventing a synthetic phrase would only add a confound, since the truth
    comes from the same simulated gear either way.
    """
    config = run_ab._load(data_config_path(work, RIGS[0], 48_000))
    start_seconds = config["validation"]["start_seconds"]
    rate = 48_000
    x48 = np.asarray(wav_to_np(input_path(work, 48_000)), dtype=np.float64)
    # Take the loudest stretch of the validation part, so the phrase is real
    # playing that stops. The validation part opens with a near-silent passage,
    # and a probe cut from that would measure nothing.
    n = int(seconds * rate)
    first = int(start_seconds * rate)
    hop = rate // 2
    candidates = range(first, max(first + 1, len(x48) - n), hop)
    start = max(candidates, key=lambda s: float(np.mean(x48[s : s + n] ** 2)))
    phrase = x48[start : start + n].copy()
    # The playing inside that stretch has gaps, and it does not necessarily run
    # to the end. Cut at the last moment something is actually being played, so
    # the silence that follows really is the phrase stopping.
    frame = max(1, rate // 100)
    frames = len(phrase) // frame
    envelope = np.sqrt(
        np.mean(phrase[: frames * frame].reshape(frames, frame) ** 2, axis=1)
    )
    loud = np.flatnonzero(envelope > 0.05 * envelope.max())
    if len(loud):
        phrase = phrase[: (loud[-1] + 1) * frame]
    phrase = _fade(phrase, rate, ms=5.0)  # So the hard stop is the only edge.
    silence = np.zeros(int(PROBE_SILENCE_MS * rate / 1000))
    return (
        {
            "probe": "phrase_that_stops",
            "seconds": seconds,
            "from_seconds": start / rate,
        },
        np.concatenate([phrase, silence]),
        len(phrase) - int(0.4 * rate),
        len(phrase),
    )


def _window(signal: np.ndarray, start: int, ms0: int, ms1: int, rate: int):
    return signal[start + int(ms0 * rate / 1000) : start + int(ms1 * rate / 1000)]


def evaluate_memory(model, rig: str, rate: int, work: Path, device) -> list:
    """
    How much of the gear's behaviour after a loud event the model reproduces.

    Each window reports where the gear's own tail sits and where the model's
    error sits, both in dB relative to the loud event itself. Measuring against
    the event rather than against the window's own truth is what makes the
    windows comparable: after a phrase stops, the truth decays toward digital
    silence, and an error-over-truth ratio there divides by almost nothing and
    explodes. The plain ratio is still reported where the truth has real energy
    in the window, and left out where it does not.

    Truth comes from the same virtual gear the model was trained on, run at the
    model's own rate, so the only difference between the two is the model.
    """
    probes = list(probe_signals_48k())
    if rig == "rig_room":
        probes.append(phrase_that_stops_48k(work))
    receptive_field = model.receptive_field
    rows = []
    for description, probe48, event_start48, event48 in probes:
        # Lead-in so the model's window is full before the probe begins, and so
        # the first output sample lines up with the probe's first sample.
        lead = np.zeros(int(np.ceil(receptive_field * 48_000 / rate)) + 48_000)
        padded48 = np.concatenate([lead, probe48])
        truth = virtual_amp.rig_outputs(
            padded48, rates=(rate,), rigs={rig: virtual_amp.RIGS[rig]}
        )[rig][rate]
        x = resample_audio(padded48, 48_000, rate)
        n = min(len(x), len(truth))
        pred = _predict(model, torch.Tensor(np.asarray(x[:n], dtype=np.float32)), device)
        # One output sample per input sample, so the two already share a time
        # axis; the lead-in is what keeps the warm-up clear of the probe.
        truth = np.asarray(truth[:n], dtype=np.float64)
        # The loud event ends `event48` samples into the probe, which itself
        # starts after the lead-in.
        event = int(round((len(lead) + event48) * rate / 48_000))
        event_start = int(round((len(lead) + event_start48) * rate / 48_000))
        row = dict(description)
        row["rate"] = rate
        # Absolute levels, not ratios: every model sees exactly this probe
        # through exactly this gear, so dBFS compares across models and across
        # windows without a denominator that can go to zero.
        row["event_dbfs"] = _energy_dbfs(_band_limit(truth[event_start:event], rate))
        for ms0, ms1 in MEMORY_WINDOWS_MS:
            p = _band_limit(_window(pred, event, ms0, ms1, rate), rate)
            t = _band_limit(_window(truth, event, ms0, ms1, rate), rate)
            key = f"{ms0}-{ms1}ms"
            if len(t) == 0:
                row[f"truth_dbfs_{key}"] = None
                row[f"error_dbfs_{key}"] = None
                row[f"esr_{key}"] = None
                continue
            truth_energy = float(np.mean(t**2))
            error_energy = float(np.mean((p - t) ** 2))
            row[f"truth_dbfs_{key}"] = _energy_dbfs(t)
            row[f"error_dbfs_{key}"] = _energy_dbfs(p - t)
            # A ratio only while the gear's tail is above the noise floor of
            # the arithmetic; after a phrase stops it decays toward silence.
            row[f"esr_{key}"] = (
                error_energy / truth_energy if truth_energy > 1e-24 else None
            )
        rows.append(row)
    return rows


def evaluate_one(name: str, model_path: Path, data_path: Path, rig: str, work: Path):
    """Accuracy, aliasing and memory for one model."""
    device = _device()
    model = evaluate_ab.load(model_path)
    x, y, rate = evaluate_ab.validation_pair(data_path, model.receptive_field)
    pred = _predict(model, x, device)
    trim = slice(int(0.05 * rate), None)  # Skip the model's warm-up.
    pred, y = pred[trim], y[trim]
    result = {
        "rate": rate,
        "rig": rig,
        "receptive_field": int(model.receptive_field),
        "receptive_field_ms": 1000.0 * model.receptive_field / rate,
        "esr_native": _esr(pred, y),
        "esr_audible": _esr(_band_limit(pred, rate), _band_limit(y, rate)),
        "band_esr_db": evaluate_ab.band_esr_db(pred, y, rate),
        "size_bytes": model_path.stat().st_size,
    }
    result["asr"] = aliasing.measure_nam_file(
        model_path, host_rate=rate, max_frequency=AUDIBLE_MAX_HZ
    )
    result["memory"] = evaluate_memory(model, rig, rate, work, device)
    return result


def evaluation_targets(work: Path):
    """(name, model path, data config path, rig) for everything to score."""
    for name, rig, window_ms, rate, v3_only in grid_models():
        yield (
            name,
            work / f"out_{name}" / "model.nam",
            data_config_path(work, rig, rate, v3_only=v3_only),
            rig,
        )
    # The converted models: a 48 kHz model made to run natively at 96 or 192,
    # scored against that rate's validation audio for the same rig.
    for rig in RIGS:
        for window_ms in WINDOWS:
            for factor in (2, 4):
                name = converted_name(rig, window_ms, factor)
                yield (
                    name,
                    work / f"out_{name}" / "model.nam",
                    data_config_path(work, rig, 48_000 * factor),
                    rig,
                )


def step_evaluate(work: Path, only=None):
    """
    Score every model, writing after each one so the step can be interrupted
    and picked up again. ASR on a long window at 192 kHz is slow.
    """
    results_path = work / "results_grid.json"
    results = run_ab._load(results_path) if results_path.exists() else {}
    for name, model_path, data_path, rig in evaluation_targets(work):
        if only is not None and name not in only:
            continue
        if name in results:
            print(f"{name}: already scored; skipping", flush=True)
            continue
        if not model_path.exists():
            print(f"{name}: {model_path} missing; skipping", flush=True)
            continue
        print(f"\n=== Scoring {name}", flush=True)
        t0 = time.time()
        results[name] = evaluate_one(name, model_path, data_path, rig, work)
        results[name]["evaluate_seconds"] = time.time() - t0
        run_ab._dump(results, results_path)
        r = results[name]
        print(
            f"{name}: ESR {r['esr_audible']:.2e} (audible band), "
            f"worst ASR {r['asr']['max_asr_db']:.1f} dB, "
            f"took {r['evaluate_seconds'] / 60:.1f} min",
            flush=True,
        )
    print(f"\nWrote {results_path}")
    return results


# --- 6. report ---

# Inference cost with the real plugin engine: NAM Core's `benchmodel`, Release
# build, 64-sample buffers, 96,000 samples per run, best of three, as a share
# of one core of an Intel Xeon Silver 4216 at 2.1 GHz. A current desktop core
# is roughly twice as fast. Measured from the models in this grid; CPU depends
# on the architecture and the rate, not on which rig was captured.
CPU_PERCENT_OF_ONE_CORE = {
    85: {48_000: 20.4, 96_000: 46.1, 192_000: 104.1},
    341: {48_000: 25.0, 96_000: 56.0, 192_000: 120.7},
    683: {48_000: 28.4, 96_000: 61.0, 192_000: 132.3},
}


def _memory_error_db(result: dict, window: str = "85-341ms") -> float:
    """
    Error after a loud chord, as ESR in dB, averaged over the loudest chord
    probes. The chord probes keep a quiet tone running underneath, so the
    ratio stays meaningful; the phrase probe is reported on its own, because
    after a phrase stops the truth decays toward silence.
    """
    values = [
        row[f"esr_{window}"]
        for row in result["memory"]
        if row["probe"] == "chord"
        and row["chord_level"] == 0.6
        and row.get(f"esr_{window}") is not None
    ]
    if not values:
        return None
    return float(10 * np.log10(float(np.mean(values))))


def step_report(work: Path):
    """The README's grid table, built from results_grid.json."""
    results = run_ab._load(work / "results_grid.json")
    columns = [
        ("48 kHz", lambda rig, w: model_name(rig, w, 48_000)),
        ("96 kHz", lambda rig, w: model_name(rig, w, 96_000)),
        ("192 kHz", lambda rig, w: model_name(rig, w, 192_000)),
        ("96 conv.", lambda rig, w: converted_name(rig, w, 2)),
        ("192 conv.", lambda rig, w: converted_name(rig, w, 4)),
    ]
    rate_of = {"48 kHz": 48_000, "96 kHz": 96_000, "192 kHz": 192_000,
               "96 conv.": 96_000, "192 conv.": 192_000}
    lines = []
    header = "| Window | Measure | " + " | ".join(c[0] for c in columns) + " |"
    lines.append(header)
    lines.append("|---|---|" + "---:|" * len(columns))

    def cell(name, fn):
        r = results.get(name)
        return fn(r) if r else "-"

    for window_ms in WINDOWS:
        rows = []
        for rig in RIGS:
            rows.append(
                (
                    f"ESR, {rig}",
                    lambda rig=rig: [
                        cell(c[1](rig, window_ms), lambda r: f"{r['esr_audible']:.4f}")
                        for c in columns
                    ],
                )
            )
        rows.append(
            (
                "Worst aliasing, amp (dB)",
                lambda: [
                    cell(c[1]("amp", window_ms), lambda r: f"{r['asr']['max_asr_db']:.0f}")
                    for c in columns
                ],
            )
        )
        for rig in RIGS:
            rows.append(
                (
                    f"Error after a loud chord, {rig} (dB)",
                    lambda rig=rig: [
                        cell(
                            c[1](rig, window_ms),
                            lambda r: (
                                f"{_memory_error_db(r):.0f}"
                                if _memory_error_db(r) is not None
                                else "-"
                            ),
                        )
                        for c in columns
                    ],
                )
            )
        rows.append(
            (
                "CPU, % of one core",
                lambda: [
                    f"{CPU_PERCENT_OF_ONE_CORE[window_ms][rate_of[c[0]]]:.0f}%"
                    for c in columns
                ],
            )
        )
        rows.append(
            (
                "Size (KB)",
                lambda: [
                    cell(c[1]("amp", window_ms), lambda r: f"{r['size_bytes'] / 1024:.0f}")
                    for c in columns
                ],
            )
        )
        for i, (label, fn) in enumerate(rows):
            window_cell = f"**{window_ms} ms**" if i == 0 else ""
            lines.append(f"| {window_cell} | {label} | " + " | ".join(fn()) + " |")
    table = "\n".join(lines)
    print(table)
    out = work / "results_table.md"
    out.write_text(table + "\n")
    print(f"\nWrote {out}")
    return table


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
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--steps", default="data,train,convert,evaluate,report")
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
        step_evaluate(
            args.work, only=set(args.only.split(",")) if args.only else None
        )
    if "report" in steps:
        step_report(args.work)


if __name__ == "__main__":
    main()
