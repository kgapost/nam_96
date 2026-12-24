"""
Capture and train NAMs at high sample rates (e.g. 96 kHz) to reduce aliasing.

Why: a NAM's nonlinear activations create harmonics. At 48 kHz, every harmonic
above 24 kHz folds back ("aliases") into the audible band as inharmonic noise.
At 96 kHz, harmonics up to 48 kHz are represented correctly, and only harmonics
above 72 kHz can fold back below 24 kHz.

Run the host at the model's rate. The official NAM plugin always runs a model at
the model's own rate, resampling if the host's differs, but its resampler has no
anti-aliasing filter: a 96 kHz model at a 48 kHz host measures worse than a plain
48 kHz model (see `plugin/host_test/README.md`).

Workflow (see `docs/source/tutorials/hires.rst`):

1. `nam-hires make-input v3_0_0.wav input_96k.wav`
   Upsamples the standard 48 kHz NAM v3 input file to 96 kHz.
2. Reamp `input_96k.wav` through your gear with your DAW / interface at 96 kHz.
3. `nam-hires prepare input_96k.wav output_96k.wav data_96k.json`
   Calibrates the latency at 96 kHz, checks the recording, and writes a data
   config for `nam-full`.
4. `nam-full data_96k.json nam_full_configs/models/wavenet_96k_large.json
   nam_full_configs/learning/hq_96k.json outputs/`
"""

import hashlib as _hashlib
import json as _json
from argparse import ArgumentParser as _ArgumentParser
from pathlib import Path as _Path
from typing import Optional as _Optional
from typing import Union as _Union

import numpy as _np
import wavio as _wavio

from ..data import wav_to_np as _wav_to_np
from ..models.base import resample_audio as _resample_audio
from ..models.losses import esr as _esr
from . import core as _core
from . import metadata as _metadata

STANDARD_SAMPLE_RATE = 48_000
DEFAULT_HIRES_SAMPLE_RATE = 96_000
# Output samples per training datum at 48 kHz. Scaled with the sample rate so that
# each datum spans the same time.
_NY_48K = 8192
# Upsampling filter: flat to 95% of 24 kHz (22.8 kHz), >= 120 dB down at 24 kHz.
_PASSBAND_FRACTION = 0.95
_STOPBAND_ATTENUATION_DB = 120.0
_SIDECAR_SUFFIX = ".nam-hires.json"
_REPLICATE_ESR_THRESHOLD = 0.01
# Output is allowed to be this much longer than the input (seconds); cf. core
_MAX_OUTPUT_OVERHANG_SECONDS = 1.0
_PathLike = _Union[str, _Path]


class HiResError(ValueError):
    pass


def rate_factor(rate: float) -> int:
    """
    How many times the standard 48 kHz the given rate is. Must be an integer.
    """
    factor = rate / STANDARD_SAMPLE_RATE
    if factor < 1 or not float(factor).is_integer():
        raise HiResError(
            f"Sample rate {rate} is not an integer multiple of {STANDARD_SAMPLE_RATE} "
            "Hz. Use 96000 or 192000."
        )
    return int(factor)


def _md5(path: _PathLike) -> str:
    md5 = _hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            md5.update(block)
    return md5.hexdigest()


def _sidecar_path(path: _PathLike) -> _Path:
    path = _Path(path)
    return path.with_name(path.name + _SIDECAR_SUFFIX)


def _zero_runs(x: _np.ndarray, min_length: int):
    """
    Yield (start, stop) of runs of exact zeros at least `min_length` long.
    """
    is_zero = _np.concatenate([[False], x == 0.0, [False]])
    edges = _np.flatnonzero(is_zero[1:] != is_zero[:-1])
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start >= min_length:
            yield int(start), int(stop)


def _isolated_samples(x: _np.ndarray, guard: int) -> _np.ndarray:
    """
    Indices of nonzero samples with at least `guard` zeros on both sides (e.g. the
    single-sample calibration blips).
    """
    nonzero = _np.flatnonzero(x != 0.0)
    if len(nonzero) == 0:
        return nonzero
    gap_before = _np.diff(nonzero, prepend=-(guard + 1))
    gap_after = _np.diff(nonzero, append=len(x) + guard)
    return nonzero[(gap_before > guard) & (gap_after > guard)]


def upsample_preserving_silence(x: _np.ndarray, factor: int) -> _np.ndarray:
    """
    Upsample a 48 kHz signal by an integer factor with a high-quality linear-phase
    filter, with two exceptions that keep NAM's checks and calibration working:

    * Stretches of digital silence stay exactly zero (except for the filter's
      settling at their edges), so the "silence before the data" checks pass.
    * Isolated impulses (the latency-calibration blips) are held for `factor`
      samples instead of being band-limited. A band-limited impulse "pre-rings"
      for hundreds of samples before its peak; amplified by the gear, that
      ringing would trip the latency trigger early. Holding the sample keeps a
      clean onset and the same pulse area (i.e. the same low-frequency energy) as
      the 48 kHz blip.
    """
    y = _resample_audio(
        x,
        STANDARD_SAMPLE_RATE,
        STANDARD_SAMPLE_RATE * factor,
        passband_fraction=_PASSBAND_FRACTION,
        stopband_attenuation_db=_STOPBAND_ATTENUATION_DB,
    )
    # Guard band (in 48 kHz samples) for the filter's ringing near transients.
    guard = 2_000
    for start, stop in _zero_runs(x, min_length=2 * guard + 1):
        y[(start + guard) * factor : (stop - guard) * factor] = 0.0
    for i in _isolated_samples(x, guard):
        y[(i - guard) * factor : (i + guard) * factor] = 0.0
        y[i * factor : (i + 1) * factor] = x[i]
    return y


def _write_wav_24bit(x: _np.ndarray, path: _PathLike, rate: int):
    full_scale = 2**23
    data = _np.round(x * full_scale)
    if data.max() > full_scale - 1 or data.min() < -full_scale:
        raise HiResError(
            f"Resampled signal would clip (peak {_np.abs(x).max():.4f}). Not writing "
            f"{path}."
        )
    _wavio.write(str(path), data.astype(_np.int32), int(rate), sampwidth=3, clip="raise")


def make_input(
    source_path: _PathLike,
    destination_path: _PathLike,
    rate: int = DEFAULT_HIRES_SAMPLE_RATE,
    force: bool = False,
    extended: bool = False,
    detailed: bool = False,
) -> _Path:
    """
    Make a hi-res reamp file from the standard 48 kHz NAM input file (v3).

    :param source_path: The standard NAM v3 input file (input.wav / v3_0_0.wav)
    :param destination_path: Where to write the hi-res file (24-bit PCM WAV)
    :param rate: Target sample rate; an integer multiple of 48 kHz (48 kHz itself
        is allowed, e.g. for an extended file at 48 kHz).
    :param force: Allow input files that aren't recognized as NAM v3.
    :param extended: Insert extra material for gear with long memory (see
        `nam.train.extended`). About 6.8 minutes instead of 3.2.
    :param detailed: Insert the larger extension instead, for detailed captures of
        gear and plugin chains with compressors, transient designers and
        saturation. 10 minutes.
    :return: Path to the written file
    """
    if extended and detailed:
        raise HiResError("Choose either the extended or the detailed input, not both.")
    destination_path = _Path(destination_path)
    factor = rate_factor(rate)
    x, info = _wav_to_np(source_path, info=True)
    if info.rate != STANDARD_SAMPLE_RATE:
        raise HiResError(
            f"{source_path} is at {info.rate} Hz; expected the standard 48 kHz file."
        )
    try:
        version, strong = _core._detect_input_version(source_path)
    except _core._InputValidationError:
        version, strong = None, False
    if version is None or version.major != 3:
        msg = (
            f"{source_path} is not recognized as the NAM v3 input file (found "
            f"{version}). `nam-hires prepare` assumes the v3 layout."
        )
        if not force:
            raise HiResError(msg + " Use --force to convert it anyway.")
        print("WARNING: " + msg)
    layout = None
    if extended or detailed:
        from . import extended as _extended

        build = _extended.build_detailed if detailed else _extended.build
        x, ext_train_start, ext_validation_start = build(x)
        layout = {
            "name": "v3+extension",
            "extension_version": (
                _extended.DETAILED_VERSION if detailed else _extended.VERSION
            ),
            "extension_train_start_seconds": ext_train_start / STANDARD_SAMPLE_RATE,
            "extension_validation_start_seconds": ext_validation_start
            / STANDARD_SAMPLE_RATE,
            "length_seconds": len(x) / STANDARD_SAMPLE_RATE,
        }
        print(
            f"Extended: {len(x) / STANDARD_SAMPLE_RATE:.1f} s, validation from "
            f"{layout['extension_validation_start_seconds']:.2f} s to the end"
        )
    if factor > 1:
        print(f"Upsampling {len(x) / info.rate:.2f} s from {info.rate} Hz to {rate} Hz...")
        y = upsample_preserving_silence(x, factor)
    else:
        y = x.astype(_np.float64)
    print(f"Peak: {_np.abs(x).max():.4f} (48 kHz) -> {_np.abs(y).max():.4f} ({rate} Hz)")
    _write_wav_24bit(y, destination_path, rate)
    sidecar = {
        "nam_hires_version": 1,
        "source_file": _Path(source_path).name,
        "source_md5": _md5(source_path),
        "source_version": None if version is None else str(version),
        "source_strong_match": strong,
        "sample_rate": rate,
        "factor": factor,
        "resampler": {
            "type": "kaiser-windowed sinc, polyphase, linear phase",
            "passband_hz": _PASSBAND_FRACTION * STANDARD_SAMPLE_RATE / 2,
            "stopband_hz": STANDARD_SAMPLE_RATE / 2,
            "stopband_attenuation_db": _STOPBAND_ATTENUATION_DB,
        },
    }
    if layout is not None:
        sidecar["layout"] = layout
    with open(_sidecar_path(destination_path), "w") as fp:
        _json.dump(sidecar, fp, indent=4)
    print(f"Wrote {destination_path} (24-bit, {rate} Hz)")
    print(
        f"Reamp it at {rate} Hz with the same levels you'd use for a 48 kHz capture."
    )
    return destination_path


def _read_layout(input_path: _PathLike) -> _Optional[dict]:
    """
    The extended layout from the input's sidecar, or None for the plain v3 layout.
    """
    sidecar_path = _sidecar_path(input_path)
    if not sidecar_path.exists():
        return None
    with open(sidecar_path, "r") as fp:
        return _json.load(fp).get("layout")


def _check_v3_layout(x: _np.ndarray, info: "_core._DataInfo", input_path: _PathLike):
    """
    Check that a hi-res input has the v3 layout (or v3 + extension): digital
    silence before the train start and before each validation segment, and the
    two blips.

    :return: list of problems (empty if OK)
    """
    problems = []
    rate = int(info.rate)
    sidecar_path = _sidecar_path(input_path)
    layout = None
    if sidecar_path.exists():
        with open(sidecar_path, "r") as fp:
            sidecar = _json.load(fp)
        layout = sidecar.get("layout")
        source_version = sidecar.get("source_version") or ""
        if not source_version.startswith("3."):
            problems.append(f"Sidecar says source version is {source_version!r}")
        if sidecar.get("sample_rate") != rate:
            problems.append(
                f"Sidecar sample rate {sidecar.get('sample_rate')} != file rate {rate}"
            )
    pre_silence = int(0.4 * rate)
    starts = [
        ("train start", info.train_start),
        ("validation start", len(x) + info.validation_start),
    ]
    if layout is not None:
        starts.append(
            (
                "extension's validation start",
                int(round(layout["extension_validation_start_seconds"] * rate)),
            )
        )
    for name, start in starts:
        if _np.any(x[start - pre_silence : start] != 0.0):
            problems.append(f"Input isn't silent in the 0.4 s before the {name}")
    half_window = 10 * (rate // STANDARD_SAMPLE_RATE)
    for loc in info.blip_locations[0]:
        window = _np.abs(x[loc - half_window : loc + half_window + 1])
        if window.max() < 0.5:
            problems.append(f"No blip found near sample {loc}")
    if layout is None:
        expected_length = 9_120_000 * (rate // STANDARD_SAMPLE_RATE)
    else:
        expected_length = int(round(layout["length_seconds"] * rate))
    if len(x) != expected_length:
        problems.append(f"Input has {len(x)} samples; expected {expected_length}")
    return problems


def prepare(
    input_path: _PathLike,
    output_path: _PathLike,
    data_config_path: _PathLike,
    latency: _Optional[int] = None,
    ny: _Optional[int] = None,
    ignore_checks: bool = False,
    normalize_dbfs: _Optional[float] = -18.0,
) -> dict:
    """
    Calibrate latency, check a hi-res reamp, and write a `nam-full` data config.

    :param input_path: The hi-res input (from `make_input`)
    :param output_path: The recording of your gear at the same rate
    :param data_config_path: Where to write the data config JSON
    :param latency: Manual latency, in samples at the hi-res rate. Overrides the
        automatic calibration.
    :param ny: Output samples per training datum. Default: 8192 * factor (the same
        duration as the standard 8192 at 48 kHz).
    :param ignore_checks: Write the config even if checks fail.
    :param normalize_dbfs: Normalize the training target to this RMS level (as the
        simplified trainer does); the export undoes it. None to disable.
    :return: the data config
    """
    input_path, output_path = _Path(input_path).resolve(), _Path(output_path).resolve()
    x, x_info = _wav_to_np(input_path, info=True)
    y, y_info = _wav_to_np(output_path, info=True)
    if x_info.rate != y_info.rate:
        raise HiResError(
            f"Input is at {x_info.rate} Hz but output is at {y_info.rate} Hz."
        )
    rate = x_info.rate
    factor = rate_factor(rate)
    data_info = _core._V3_DATA_INFO.scaled(factor)
    failed = []

    # Lengths
    overhang = (len(y) - len(x)) / rate
    if overhang < 0:
        raise HiResError(
            f"Output is {-overhang:.3f} s shorter than the input. Re-export the whole "
            "reamp."
        )
    if overhang > _MAX_OUTPUT_OVERHANG_SECONDS:
        failed.append(f"Output is {overhang:.2f} s longer than the input")

    # Layout
    problems = _check_v3_layout(x, data_info, input_path)
    for p in problems:
        print(f"Layout check: {p}")
    if problems:
        failed.append("Input doesn't look like the hi-res NAM v3 file")

    # Latency
    print("Calibrating latency...")
    calibration = _core._calibrate_latency_v_all(
        data_info,
        y,
        manual_available=latency is not None,
        show_plots=False,
        safety_factor=factor * _core._DELAY_CALIBRATION_SAFETY_FACTOR,
        _override_suppress_plots=True,
        lookahead=1_000 * factor,
        lookback=10_000 * factor,
    )
    latency_analysis = _metadata.Latency(manual=latency, calibration=calibration)
    try:
        final_latency = _core._get_final_latency(latency_analysis)
    except _core._FinalLatencyError as e:
        raise HiResError(
            f"{e} Pass --latency with the round-trip latency in samples at {rate} Hz."
        )
    if latency is None and any(calibration.warnings.model_dump().values()):
        failed.append(f"Latency calibration warnings: {calibration.warnings}")

    # Replicate check: the two validation segments should sound the same
    n = len(x)
    t_validate = data_info.t_validate
    y_val_1, y_val_2 = y[:t_validate], y[n - t_validate : n]
    import torch as _torch

    replicate_esr = _esr(_torch.Tensor(y_val_1), _torch.Tensor(y_val_2)).item()
    print(f"Replicate ESR is {replicate_esr:.8f}")
    if replicate_esr > _REPLICATE_ESR_THRESHOLD:
        print(_core._esr_validation_replicate_msg(_REPLICATE_ESR_THRESHOLD))
        failed.append(f"Replicate ESR {replicate_esr:.4g} > {_REPLICATE_ESR_THRESHOLD}")

    if failed:
        print("\nChecks FAILED:\n * " + "\n * ".join(failed))
        if not ignore_checks:
            raise HiResError("Checks failed; not writing a data config (see above).")
        _core._print_nasty_checks_warning()
    else:
        print("Checks passed.")

    ny = _NY_48K * factor if ny is None else ny
    layout = _read_layout(input_path)
    if layout is None:
        validation_start = data_info.validation_start / rate
        notes = [f"Written by `nam-hires prepare` for a {rate} Hz NAM v3 reamp."]
    else:
        # The extension's validation part runs straight into the v3 final clip.
        validation_start = layout["extension_validation_start_seconds"]
        notes = [
            f"Written by `nam-hires prepare` for a {rate} Hz extended NAM v3 reamp.",
            f"Validation is the extension's validation part plus the v3 final clip "
            f"({validation_start:.3f} s to the end).",
        ]
    data_config = {
        "_notes": notes
        + [
            "Training starts after the first validation segment (at 10 s) so the "
            "validation audio is never trained on.",
            f"delay is in samples at {rate} Hz.",
        ],
        "train": {
            "start_seconds": data_info.train_start / rate,
            "stop_seconds": validation_start,
            "ny": ny,
        },
        "validation": {
            "start_seconds": validation_start,
            "stop_seconds": None,
            "ny": None,
        },
        "common": {
            "x_path": str(input_path),
            "y_path": str(output_path),
            "delay": int(final_latency),
            "allow_unequal_lengths": True,
        },
    }
    if normalize_dbfs is not None:
        data_config["joint"] = [
            {
                "name": "nam.data.normalize_joint_dataset_output",
                "kwargs": {"level_rms_dbfs": normalize_dbfs},
            }
        ]
    data_config_path = _Path(data_config_path)
    with open(data_config_path, "w") as fp:
        _json.dump(data_config, fp, indent=4)
    print(f"\nLatency: {final_latency} samples at {rate} Hz")
    print(f"Wrote {data_config_path}")
    return data_config


def _refuse_head_with_memory(head, where: str):
    """
    A head convolution wider than one sample reads neighbouring samples, which
    are a different distance apart once the rate changes, so it cannot be
    converted by scaling dilations.
    """
    if head is None:
        return
    if isinstance(head, dict):
        kernel_sizes = head.get("kernel_sizes")
        if kernel_sizes is not None and any(int(k) != 1 for k in kernel_sizes):
            raise HiResError(
                f"{where}: head kernel sizes {kernel_sizes} are not all 1; "
                "this model can't be converted."
            )
        if int(head.get("kernel_size", 1)) != 1:
            raise HiResError(
                f"{where}: head kernel_size {head['kernel_size']} is not 1; "
                "this model can't be converted."
            )
        _refuse_head_with_memory(head.get("head"), where)


def convert_config(config: dict, factor: int) -> dict:
    """
    The `config` of a .nam file, with every dilation multiplied by `factor`.

    Each dilated convolution then looks at the same instants in time as before,
    so a model trained at 48 kHz computes the same thing at 48 kHz x factor,
    while its activations run on the finer grid and alias less.

    Raises HiResError for models where that equivalence doesn't hold.
    """
    config = _json.loads(_json.dumps(config))  # deep copy
    if "condition_dsp" in config and config["condition_dsp"] is not None:
        raise HiResError(
            "This model has a condition_dsp sub-model; conversion is not supported."
        )
    layers = config.get("layers")
    if not layers:
        raise HiResError("No WaveNet layer arrays found in the model config.")
    _refuse_head_with_memory(config.get("head"), "model head")
    for i, layer in enumerate(layers):
        dilations = layer.get("dilations")
        if not dilations:
            raise HiResError(f"Layer array {i} has no dilations.")
        layer["dilations"] = [int(d) * factor for d in dilations]
        _refuse_head_with_memory(layer.get("head"), f"layer array {i}")
    return config


def convert(
    source: _PathLike,
    destination: _PathLike,
    factor: int = 2,
    force: bool = False,
) -> dict:
    """
    Convert a .nam model to run natively at `factor` times its sample rate.

    The weights are unchanged. Only the dilations and the stated sample rate
    change, so the model computes the same thing on the audible band and its
    nonlinearities stop folding harmonics back into it.

    :return: the converted .nam contents.
    """
    if int(factor) != factor or factor < 1:
        raise HiResError(f"Factor must be a positive integer, got {factor}.")
    factor = int(factor)
    source, destination = _Path(source), _Path(destination)
    if destination.exists() and not force:
        raise HiResError(f"{destination} exists; pass --force to overwrite.")
    with open(source, "r") as fp:
        model = _json.load(fp)
    architecture = model.get("architecture")
    if architecture != "WaveNet":
        raise HiResError(
            f"Only WaveNet models can be converted, this one is {architecture!r}."
        )
    source_rate = model.get("sample_rate") or float(STANDARD_SAMPLE_RATE)
    model["config"] = convert_config(model["config"], factor)
    model["sample_rate"] = float(source_rate) * factor
    with open(destination, "w") as fp:
        _json.dump(model, fp)
    print(
        f"Wrote {destination}: {source_rate:.0f} Hz -> "
        f"{model['sample_rate']:.0f} Hz (dilations x{factor})"
    )
    return model


def main(argv=None):
    parser = _ArgumentParser(
        prog="nam-hires",
        description="Capture and train NAMs at high sample rates (e.g. 96 kHz).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_make = sub.add_parser(
        "make-input", help="Upsample the standard 48 kHz NAM v3 input for a reamp"
    )
    p_make.add_argument("source", help="Standard NAM v3 input (input.wav/v3_0_0.wav)")
    p_make.add_argument("destination", help="Where to write the hi-res input WAV")
    p_make.add_argument("--rate", type=int, default=DEFAULT_HIRES_SAMPLE_RATE)
    p_make.add_argument(
        "--force", action="store_true", help="Convert even if not the v3 file"
    )
    p_make_kind = p_make.add_mutually_exclusive_group()
    p_make_kind.add_argument(
        "--detailed",
        action="store_true",
        help="10 minutes: the most complete input, for detailed captures of gear and "
        "plugin chains (compressors, transient designers, saturation, rooms)",
    )
    p_make_kind.add_argument(
        "--extended",
        action="store_true",
        help="Add material for gear with long memory (compressors, sag, room mics)",
    )

    p_prep = sub.add_parser(
        "prepare", help="Check a hi-res reamp and write a nam-full data config"
    )
    p_prep.add_argument("input", help="Hi-res input WAV (from make-input)")
    p_prep.add_argument("output", help="Hi-res recording of your gear")
    p_prep.add_argument("data_config", help="Where to write the data config JSON")
    p_prep.add_argument(
        "--latency",
        type=int,
        default=None,
        help="Manual latency in samples at the hi-res rate (overrides calibration)",
    )
    p_prep.add_argument("--ny", type=int, default=None)
    p_prep.add_argument("--ignore-checks", action="store_true")
    p_prep.add_argument(
        "--no-normalize", action="store_true", help="Don't normalize the target level"
    )

    p_convert = sub.add_parser(
        "convert",
        help="Convert a .nam model to run natively at an integer multiple of its "
        "sample rate (same weights, dilations scaled)",
    )
    p_convert.add_argument("source", help="Input .nam file")
    p_convert.add_argument("destination", help="Output .nam file")
    p_convert.add_argument(
        "--factor",
        type=int,
        default=2,
        help="Rate multiplier, e.g. 2 for 48 -> 96 kHz, 4 for 48 -> 192 kHz",
    )
    p_convert.add_argument(
        "--force", action="store_true", help="Overwrite the destination"
    )

    p_alias = sub.add_parser(
        "aliasing",
        help="Measure the aliasing-to-signal ratio (ASR) of .nam files with pure tones",
    )
    p_alias.add_argument("models", nargs="+", help=".nam file(s)")
    p_alias.add_argument(
        "--host-rate",
        type=float,
        default=None,
        help="Rate the model is heard at. Default: the model's own rate, with no "
        "resampling. Any other rate assumes an ideal resampler, which the stock "
        "plugin does not have, so its real result is worse",
    )
    p_alias.add_argument(
        "--max-frequency",
        type=float,
        default=None,
        help="Count only harmonics and aliases up to this frequency (Hz), e.g. 20000",
    )
    p_alias.add_argument(
        "--settle-seconds",
        type=float,
        default=None,
        help="Tone length before the analyzed segment. Default: the model's "
        "receptive field plus 0.1 s",
    )
    p_alias.add_argument("--json", default=None, help="Also write results to JSON")

    args = parser.parse_args(argv)
    try:
        if args.command == "make-input":
            make_input(
                args.source,
                args.destination,
                rate=args.rate,
                force=args.force,
                extended=args.extended,
                detailed=args.detailed,
            )
        elif args.command == "prepare":
            prepare(
                args.input,
                args.output,
                args.data_config,
                latency=args.latency,
                ny=args.ny,
                ignore_checks=args.ignore_checks,
                normalize_dbfs=None if args.no_normalize else -18.0,
            )
        elif args.command == "convert":
            convert(
                args.source, args.destination, factor=args.factor, force=args.force
            )
        elif args.command == "aliasing":
            from . import aliasing as _aliasing

            all_results = {}
            kwargs = {"max_frequency": args.max_frequency}
            if args.settle_seconds is not None:
                kwargs["settle_seconds"] = args.settle_seconds
            for path in args.models:
                result = _aliasing.measure_nam_file(
                    path, host_rate=args.host_rate, **kwargs
                )
                print(_aliasing.format_report(result, name=str(path)))
                all_results[str(path)] = result
            if args.json is not None:
                with open(args.json, "w") as fp:
                    _json.dump(all_results, fp, indent=4)
    except HiResError as e:
        parser.exit(1, f"ERROR: {e}\n")


if __name__ == "__main__":
    main()
