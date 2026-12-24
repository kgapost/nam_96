"""
Measure how much a model aliases, using pure tones.

A memoryless-in-steady-state nonlinear system driven by a sine at f0 should only
produce harmonics (n * f0). Anything else in the output spectrum is aliasing (or
noise). We report the aliasing-to-signal ratio (ASR, cf. Sato & Smith, "Aliasing
Reduction in Neural Amp Modeling by Smoothing Activations", DAFx25):

    ASR = power in non-harmonic bins / power in harmonic bins   (in dB; lower is better)

Tones are placed exactly on FFT bins with an odd bin index, so every harmonic and
every alias falls exactly on a bin (no window or leakage needed), and aliases
almost never coincide with harmonic bins.

By default a .nam file is measured at its own rate, with no resampling. If a
different host rate is given, the resampling is ideal: the tone is generated at the
model's rate (identical to upsampling a band-limited host-rate tone), and the
model's output is resampled to the host rate with a filter that removes everything
above the host's Nyquist frequency. The stock NAM plugin has no such filter, so it
aliases more than this reports; `plugin/host_test` measures the plugin itself.
"""

import json as _json
from typing import Callable as _Callable
from typing import Dict as _Dict
from typing import List as _List
from typing import Optional as _Optional
from typing import Sequence as _Sequence
from typing import Tuple as _Tuple

import numpy as _np

from ..models.base import resample_audio as _resample_audio

# Fundamentals (Hz): roughly the guitar's range plus the upper harmonics region
# where aliasing is worst.
DEFAULT_FUNDAMENTALS = tuple(
    float(f) for f in _np.round(_np.geomspace(110.0, 4_000.0, 12), 1)
)
DEFAULT_AMPLITUDES = (0.05, 0.2, 0.5)
_N_FFT = 1 << 15
_SETTLE_SECONDS = 0.5


def _bin_centered_frequency(f0: float, rate: float, n_fft: int) -> _Tuple:
    k = int(round(f0 * n_fft / rate))
    if k % 2 == 0:
        k += 1
    return k, k * rate / n_fft


def asr_db(
    y: _np.ndarray,
    k: int,
    n_fft: int,
    exclude_bins_below: int = 3,
    exclude_bins_above: _Optional[int] = None,
) -> _Dict[str, float]:
    """
    :param y: The last `n_fft` samples of the response to a tone at bin `k`
    :param exclude_bins_below: Ignore bins below this (DC and drift)
    :param exclude_bins_above: Ignore bins above this (e.g. above 20 kHz, which
        no one hears). `None` counts every bin up to Nyquist.
    """
    assert len(y) == n_fft
    power = _np.abs(_np.fft.rfft(y)) ** 2
    harmonic = _np.zeros_like(power, dtype=bool)
    harmonic[k::k] = True
    bins = _np.arange(len(power))
    valid = bins >= exclude_bins_below
    if exclude_bins_above is not None:
        valid &= bins <= exclude_bins_above
    p_harm = power[harmonic & valid].sum()
    p_alias = power[~harmonic & valid].sum()
    return {
        "asr_db": float(10.0 * _np.log10(p_alias / p_harm + 1e-30)),
        "signal_power": float(p_harm),
    }


def measure(
    process: _Callable[[_np.ndarray], _np.ndarray],
    model_rate: float,
    host_rate: float = 48_000.0,
    fundamentals: _Sequence[float] = DEFAULT_FUNDAMENTALS,
    amplitudes: _Sequence[float] = DEFAULT_AMPLITUDES,
    n_fft: int = _N_FFT,
    settle_seconds: float = _SETTLE_SECONDS,
    max_frequency: _Optional[float] = None,
) -> _Dict:
    """
    :param process: Maps a 1D input at `model_rate` to the same-length output.
    :param settle_seconds: How long the tone plays before the analyzed segment
        starts. Must exceed the model's receptive field, or the segment still
        contains the tone's onset and everything looks like aliasing.
        `measure_nam_file` sets this from the model.
    :param max_frequency: Count only aliases and harmonics up to this frequency
        (Hz), e.g. 20 kHz. `None` counts everything up to the host's Nyquist.
    :return: dict with per-tone results and summary statistics.
    """
    results: _List[_Dict] = []
    exclude_bins_above = (
        None if max_frequency is None else int(max_frequency * n_fft / host_rate)
    )
    n_model = int(_np.ceil((settle_seconds + 1.2 * n_fft / host_rate) * model_rate))
    t = _np.arange(n_model) / model_rate
    for amplitude in amplitudes:
        for f0 in fundamentals:
            k, f = _bin_centered_frequency(f0, host_rate, n_fft)
            x = amplitude * _np.sin(2.0 * _np.pi * f * t)
            y = _np.asarray(process(x.astype(_np.float32)), dtype=_np.float64)
            if model_rate != host_rate:
                y = _resample_audio(y, model_rate, host_rate)
            # Stay clear of the resampler's edge at the end
            end = len(y) - int(0.1 * n_fft)
            segment = y[end - n_fft : end]
            r = asr_db(segment, k, n_fft, exclude_bins_above=exclude_bins_above)
            results.append({"f0": f, "amplitude": amplitude, **r})
    asrs = _np.array([r["asr_db"] for r in results])
    return {
        "model_rate": model_rate,
        "host_rate": host_rate,
        "settle_seconds": float(settle_seconds),
        "max_frequency": None if max_frequency is None else float(max_frequency),
        "mean_asr_db": float(asrs.mean()),
        "max_asr_db": float(asrs.max()),
        "tones": results,
    }


def process_for_nam_model(model) -> _Callable[[_np.ndarray], _np.ndarray]:
    import torch as _torch

    model.eval()

    def process(x: _np.ndarray) -> _np.ndarray:
        with _torch.no_grad():
            return model(_torch.from_numpy(x)).cpu().numpy()

    return process


def settle_seconds_for(model, model_rate: float, margin_seconds: float = 0.1) -> float:
    """
    Long enough that the analyzed segment holds no part of the tone's onset: the
    model's receptive field plus a margin, and never less than the old default.
    """
    try:
        receptive_field = int(model.receptive_field)
    except (AttributeError, NotImplementedError):
        return _SETTLE_SECONDS
    return max(_SETTLE_SECONDS, receptive_field / model_rate + margin_seconds)


def measure_nam_file(path, host_rate: _Optional[float] = None, **kwargs) -> _Dict:
    """
    :param host_rate: Rate the model is heard at. `None` means the model's own
        rate. Any other rate goes through an ideal resampler.
    """
    from ..models._from_nam import init_from_nam as _init_from_nam

    with open(path, "r") as fp:
        model = _init_from_nam(_json.load(fp))
    model_rate = model.sample_rate or 48_000.0
    if host_rate is None:
        host_rate = model_rate
    kwargs.setdefault("settle_seconds", settle_seconds_for(model, model_rate))
    return measure(
        process_for_nam_model(model), model_rate, host_rate=host_rate, **kwargs
    )


def format_report(result: _Dict, name: str = "") -> str:
    lines = [
        f"{name} (model {result['model_rate']:.0f} Hz, heard at "
        f"{result['host_rate']:.0f} Hz): mean ASR {result['mean_asr_db']:.1f} dB, "
        f"worst {result['max_asr_db']:.1f} dB"
    ]
    if result["model_rate"] != result["host_rate"]:
        lines.append(
            "  NOTE: assumes an ideal resampler. The stock NAM plugin's has no "
            "anti-aliasing filter and does worse; run the host at the model's rate."
        )
    amplitudes = sorted({r["amplitude"] for r in result["tones"]})
    header = "  f0 (Hz) " + "".join(f"| amp {a:<5g}" for a in amplitudes)
    lines.append(header)
    for f0 in sorted({r["f0"] for r in result["tones"]}):
        row = f"  {f0:7.1f} "
        for a in amplitudes:
            r = next(
                r for r in result["tones"] if r["f0"] == f0 and r["amplitude"] == a
            )
            row += f"| {r['asr_db']:7.1f}  "
        lines.append(row)
    return "\n".join(lines)
