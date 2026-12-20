"""
Extra capture material for gear with long memory, inserted into the NAM v3 input.

The v3 file's training audio has almost no silence after loud playing (one gap
longer than 0.6 s). A model with a long receptive field (341 or 683 ms) then has
little to learn slow behavior from: a compressor's release, power-supply sag
recovering, or the tail of a room picked up by a room mic. The extension adds,
at 48 kHz:

* phrases cut from the v3 guitar DI that stop abruptly and are followed by
  0.8-2 s of silence (tails, release, recovery);
* the same an octave down (bass gear);
* loud/quiet level steps with holds from 50 ms to 1.5 s (attack and release);
* exponential sine sweeps at three levels, each followed by 1.5 s of silence
  (cab and room response);
* low sine bursts, 30-250 Hz, each followed by silence (room modes ringing);
* pink-noise bursts with hard stops (broadband tails);
* a validation section built only from the v3 *validation* clip and from new
  test signals, so nothing in it is ever trained on.

Layout of the extended file (times at any sample rate):

    [0, 181 s)          the v3 file up to its final validation clip (unchanged)
    [181 s, val)        extension, training
    [val, end - 9 s)    extension, validation
    [end - 9 s, end)    the v3 final validation clip (unchanged)

Everything is generated deterministically from the v3 file, so the same v3 file
always gives the same extended file.
"""

from typing import List as _List
from typing import Sequence as _Sequence
from typing import Tuple as _Tuple

import numpy as _np
from scipy.signal import resample_poly as _resample_poly

RATE = 48_000
VERSION = 1
_SEED = 96_000
# v3: the final validation clip is the last 9 s
V3_VALIDATION_SECONDS = 9.0
# Guitar playing in the v3 file's training region (seconds), and in its
# validation clip. Test tones, blips and the very quiet passages are left out.
_V3_TRAIN_SOURCES = ((16.0, 75.0), (86.0, 150.0), (169.5, 180.0))
_V3_VALIDATION_SOURCES = ((1.0, 3.6), (5.0, 8.0))
# Peaks stay below -1 dBFS so that upsampling can't clip.
_MAX_PEAK_DB = -1.0


def _db(x):
    return 10.0 ** (x / 20.0)


def _silence(seconds: float) -> _np.ndarray:
    return _np.zeros(int(round(seconds * RATE)))


def _fade(x: _np.ndarray, fade_in_ms: float, fade_out_ms: float) -> _np.ndarray:
    x = x.copy()
    for ms, sl in ((fade_in_ms, slice(None)), (fade_out_ms, slice(None, None, -1))):
        n = max(2, int(ms * RATE / 1000))
        ramp = 0.5 - 0.5 * _np.cos(_np.linspace(0.0, _np.pi, n))
        x[sl][:n] *= ramp
    return x


def _normalize_peak(x: _np.ndarray, peak_db: float) -> _np.ndarray:
    return x * (_db(peak_db) / _np.abs(x).max())


class _Builder:
    def __init__(self, v3: _np.ndarray, rng: _np.random.Generator):
        self._v3 = v3
        self._rng = rng
        self.parts: _List[_np.ndarray] = []

    def add(self, x: _np.ndarray, gap_seconds: float):
        assert _np.abs(x).max() <= _db(_MAX_PEAK_DB) + 1e-9
        self.parts.append(x)
        self.parts.append(_silence(gap_seconds))

    def chunk(self, sources: _Sequence[_Tuple[float, float]], seconds: float):
        """A chunk of v3 playing that isn't (nearly) silent."""
        n = int(seconds * RATE)
        lengths = _np.array([b - a for a, b in sources])
        for _ in range(1000):
            a, b = sources[self._rng.choice(len(sources), p=lengths / lengths.sum())]
            if (b - a) * RATE <= n:
                continue
            i = int(self._rng.integers(int(a * RATE), int(b * RATE) - n))
            x = self._v3[i : i + n]
            if _np.sqrt(_np.mean(x**2)) > _db(-50.0):
                return x.astype(_np.float64)
        raise RuntimeError("Couldn't find playing in the v3 file; is it the v3 file?")

    def log_uniform(self, low: float, high: float) -> float:
        return float(_np.exp(self._rng.uniform(_np.log(low), _np.log(high))))

    def phrase(self, sources, seconds, octave_down=False, peak_db=None):
        if octave_down:
            # Half speed: an octave down and twice as long
            x = _resample_poly(self.chunk(sources, seconds / 2), 2, 1)
        else:
            x = self.chunk(sources, seconds)
        # Abrupt stop (3 ms), like a choked or palm-muted note
        x = _fade(x, 2.0, 3.0)
        if peak_db is None:
            peak_db = self._rng.uniform(-30.0, _MAX_PEAK_DB)
        return _normalize_peak(x, peak_db)


def _sweep(f1: float, f2: float, seconds: float) -> _np.ndarray:
    t = _np.arange(int(seconds * RATE)) / RATE
    k = _np.log(f2 / f1)
    x = _np.sin(2 * _np.pi * f1 * seconds / k * (_np.exp(t * k / seconds) - 1.0))
    return _fade(x, 10.0, 20.0)


def _tone_burst(f: float, seconds: float) -> _np.ndarray:
    t = _np.arange(int(seconds * RATE)) / RATE
    return _fade(_np.sin(2 * _np.pi * f * t), 5.0, 5.0)


def _pink_noise(n: int, rng: _np.random.Generator) -> _np.ndarray:
    spectrum = _np.fft.rfft(rng.standard_normal(n))
    f = _np.fft.rfftfreq(n, 1 / RATE)
    shape = _np.zeros_like(f)
    band = (f >= 20.0) & (f <= 20_000.0)
    shape[band] = 1.0 / _np.sqrt(f[band])
    return _np.fft.irfft(spectrum * shape, n)


def _training_section(b: _Builder):
    rng = b._rng
    # Phrases that stop, then silence
    for _ in range(40):
        b.add(
            b.phrase(_V3_TRAIN_SOURCES, b.log_uniform(0.12, 2.0)),
            rng.uniform(0.8, 2.0),
        )
    # Sweeps at three levels
    for peak_db in (-30.0, -15.0, -3.0):
        b.add(_normalize_peak(_sweep(20.0, 20_000.0, 2.5), peak_db), 1.5)
    # Low tone bursts (room modes)
    for f in rng.permutation(_np.geomspace(30.0, 250.0, 16)):
        b.add(
            _normalize_peak(_tone_burst(f, 0.3), rng.uniform(-24.0, -3.0)),
            0.9,
        )
    # An octave down (bass)
    for _ in range(15):
        b.add(
            b.phrase(_V3_TRAIN_SOURCES, b.log_uniform(0.3, 2.5), octave_down=True),
            rng.uniform(0.8, 2.0),
        )
    # Level steps: loud <-> quiet with holds from 50 ms to 1.5 s
    levels_db = _np.array([0.0, -8.0, -16.0, -24.0, -32.0])
    for _ in range(6):
        x = _normalize_peak(b.chunk(((16.0, 75.0),), 4.0), _MAX_PEAK_DB)
        gain_db = _np.empty(len(x))
        i, level = 0, rng.choice(levels_db)
        while i < len(x):
            n = int(b.log_uniform(0.05, 1.5) * RATE)
            gain_db[i : i + n] = level
            i += n
            level = rng.choice(levels_db[levels_db != level])
        # 1 ms transitions
        kernel = _np.ones(RATE // 1000) / (RATE // 1000)
        gain = _np.convolve(_db(gain_db), kernel, mode="same")
        b.add(_fade(x * gain, 2.0, 3.0), 1.0)
    # Pink-noise bursts with hard stops
    for _ in range(10):
        n = int(b.log_uniform(0.05, 0.5) * RATE)
        x = _fade(_pink_noise(n, rng), 2.0, 2.0)
        b.add(_normalize_peak(x, rng.uniform(-30.0, -6.0)), 1.0)


def _validation_section(b: _Builder):
    rng = b._rng
    b.parts.append(_silence(1.0))
    for _ in range(8):
        b.add(
            b.phrase(_V3_VALIDATION_SOURCES, b.log_uniform(0.15, 1.2)),
            rng.uniform(1.0, 1.5),
        )
    b.add(_normalize_peak(_sweep(25.0, 18_000.0, 1.7), -9.0), 1.5)
    for f in (36.0, 52.0, 95.0, 170.0):
        b.add(_normalize_peak(_tone_burst(f, 0.25), -9.0), 1.0)
    for _ in range(2):
        b.add(
            b.phrase(_V3_VALIDATION_SOURCES, b.log_uniform(0.4, 1.2), octave_down=True),
            1.2,
        )


def build(v3: _np.ndarray) -> _Tuple[_np.ndarray, int, int]:
    """
    Insert the extension into the 48 kHz v3 input.

    :param v3: The v3 input file at 48 kHz
    :return: (extended input at 48 kHz, start of the extension's training part,
        start of its validation part), in samples
    """
    split = len(v3) - int(V3_VALIDATION_SECONDS * RATE)
    rng = _np.random.default_rng(_SEED)
    train = _Builder(v3, rng)
    _training_section(train)
    validation = _Builder(v3, rng)
    _validation_section(validation)
    ext_train = _np.concatenate(train.parts)
    ext_validation = _np.concatenate(validation.parts)
    x = _np.concatenate([v3[:split], ext_train, ext_validation, v3[split:]])
    return x, split, split + len(ext_train)
