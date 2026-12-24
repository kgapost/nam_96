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

There are two extensions with that layout. `build` makes the first (6.8 minutes),
which the README's grid was trained on, so it must never change. `build_detailed`
makes the second (10 minutes), for detailed captures of gear and plugin chains with
compressors, transient designers and saturation. It adds:

* a quiet signal that keeps playing before, under and after a loud burst. Gain
  recovery can only be heard while something is playing, and the first extension
  has little of that; adding it was the only change of *material* that improved
  recovery in experiments/run_memory_test.py;
* percussive hits with attacks from 0.1 to 20 ms, at different spacings
  (transient designers, compressor attack);
* slow level ramps (compression curves, saturation knees);
* high notes and two-note intervals at many levels (saturation, intermodulation).
"""

from typing import List as _List
from typing import Sequence as _Sequence
from typing import Tuple as _Tuple

import numpy as _np
from scipy.signal import resample_poly as _resample_poly

RATE = 48_000
VERSION = 1
DETAILED_VERSION = 2
DETAILED_SECONDS = 600.0
_SEED = 96_000
_DETAILED_SEED = 600_000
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


# --- The detailed extension ---

# Seconds of each kind of training material. What is left of the 10 minutes after
# these, the v3 file and the validation section is silence before validation.
_DETAILED_BUDGET = {
    "recovery": 132.0,
    "phrases": 60.0,
    "hits": 45.0,
    "octave_down": 35.0,
    "level_steps": 30.0,
    "notes": 25.0,
}
# Long enough that a slow release (or a room) is not cut short by the next event.
_QUIET_AFTER_SECONDS = (0.6, 1.8)


def _seconds(parts: _Sequence[_np.ndarray]) -> float:
    return sum(len(p) for p in parts) / RATE


def _quiet_signal(b: _Builder, sources, n: int, peak_db: float) -> _np.ndarray:
    """Something steady and quiet, for the gear's gain to act on."""
    rng = b._rng
    t = _np.arange(n) / RATE
    kind = rng.integers(4)
    if kind == 0:
        x = _np.sin(2 * _np.pi * b.log_uniform(60.0, 1_500.0) * t)
    elif kind == 1:
        f = b.log_uniform(60.0, 500.0)
        x = sum(
            _np.sin(2 * _np.pi * f * k * t + rng.uniform(0, 2 * _np.pi)) / k
            for k in range(1, 7)
        )
    elif kind == 2:
        x = _pink_noise(n, rng)
    else:
        # Real playing, repeated back and forth if the source is too short
        longest = max(e - s for s, e in sources)
        x = b.chunk(sources, min(n / RATE, 0.9 * longest))
        while len(x) < n:
            x = _np.concatenate([x, x[::-1]])
        x = x[:n]
    return _normalize_peak(_fade(x, 5.0, 5.0), peak_db)


def _recovery(b: _Builder, sources):
    """
    A quiet signal that runs before, under and after a loud burst: the gear's
    attack, then its release, both audible. Bursts from 50 ms to 2 s, because many
    compressors release more slowly after longer loud passages.
    """
    rng = b._rng
    burst = b.phrase(sources, b.log_uniform(0.05, 2.0), peak_db=rng.uniform(-9.0, -2.0))
    before = int(rng.uniform(0.2, 0.5) * RATE)
    after = int(b.log_uniform(0.4, 1.8) * RATE)
    x = _quiet_signal(
        b, sources, before + len(burst) + after, rng.uniform(-46.0, -24.0)
    )
    x[before : before + len(burst)] += burst
    b.add(x, rng.uniform(0.05, 0.3))


def _hits(b: _Builder, seconds: float):
    """A run of percussive hits: sharp to soft, short to long, sparse to dense."""
    rng = b._rng
    x = _np.zeros(int(seconds * RATE))
    spacing = b.log_uniform(0.08, 0.7)
    start = 0
    while start < len(x):
        n = min(len(x) - start, int(1.0 * RATE))
        t = _np.arange(n) / RATE
        attack, decay = b.log_uniform(0.0001, 0.02), b.log_uniform(0.02, 0.3)
        body = _np.sin(2 * _np.pi * b.log_uniform(60.0, 2_500.0) * t)
        noise = _pink_noise(int(RATE), rng)[:n]
        mix = rng.uniform(0.0, 1.0)
        hit = mix * body + (1 - mix) * noise / _np.abs(noise).max()
        hit *= _np.minimum(t / attack, 1.0) * _np.exp(-t / decay)
        peak = _np.abs(hit).max()
        if peak > 0:
            x[start : start + n] += hit / peak * _db(rng.uniform(-24.0, 0.0))
        start += int(spacing * rng.uniform(0.7, 1.4) * RATE)
    b.add(
        _normalize_peak(_fade(x, 0.05, 5.0), rng.uniform(-15.0, -3.0)),
        rng.uniform(*_QUIET_AFTER_SECONDS),
    )


def _notes(b: _Builder):
    """One or two plucked notes, up to well above the guitar's range."""
    rng = b._rng
    n = int(rng.uniform(0.3, 0.9) * RATE)
    t = _np.arange(n) / RATE
    f = b.log_uniform(200.0, 5_000.0)
    x = _np.sin(2 * _np.pi * f * t)
    if rng.random() < 0.5:
        x += _np.sin(2 * _np.pi * f * 2 ** (rng.integers(1, 13) / 12) * t)
    x *= _np.exp(-t / rng.uniform(0.2, 1.0))
    b.add(_normalize_peak(_fade(x, 1.0, 5.0), rng.uniform(-40.0, -2.0)), 0.15)


def _level_ramp(f: float, seconds: float, up: bool) -> _np.ndarray:
    n = int(seconds * RATE)
    level_db = _np.linspace(-60.0, -2.0, n)
    x = _np.sin(2 * _np.pi * f * _np.arange(n) / RATE)
    return _fade(x * _db(level_db if up else level_db[::-1]), 5.0, 5.0)


def _level_steps(b: _Builder, sources, seconds: float):
    """Playing whose level jumps every 50 ms to 1.5 s."""
    rng = b._rng
    levels_db = _np.array([0.0, -8.0, -16.0, -24.0, -32.0])
    x = _normalize_peak(b.chunk(sources, seconds), -2.0)
    gain_db = _np.empty(len(x))
    i, level = 0, rng.choice(levels_db)
    while i < len(x):
        n = int(b.log_uniform(0.05, 1.5) * RATE)
        gain_db[i : i + n] = level
        i += n
        level = rng.choice(levels_db[levels_db != level])
    kernel = _np.ones(RATE // 1000) / (RATE // 1000)  # 1 ms transitions
    gain = _np.convolve(_db(gain_db), kernel, mode="same")
    b.add(_fade(x * gain, 2.0, 3.0), 1.0)


def _detailed_training_section(b: _Builder):
    rng = b._rng
    loud = ((16.0, 75.0),)

    def fill(name, make):
        stop = _seconds(b.parts) + _DETAILED_BUDGET[name]
        while _seconds(b.parts) < stop:
            make()

    def phrase(low, high, **kwargs):
        x = b.phrase(_V3_TRAIN_SOURCES, b.log_uniform(low, high), **kwargs)
        b.add(x, rng.uniform(*_QUIET_AFTER_SECONDS))

    fill("recovery", lambda: _recovery(b, _V3_TRAIN_SOURCES))
    fill("phrases", lambda: phrase(0.12, 2.0))
    fill("hits", lambda: _hits(b, rng.uniform(1.5, 3.0)))
    fill("octave_down", lambda: phrase(0.3, 2.5, octave_down=True))
    fill("level_steps", lambda: _level_steps(b, loud, 4.0))
    fill("notes", lambda: _notes(b))
    for peak_db in (-30.0, -15.0, -3.0):
        b.add(_normalize_peak(_sweep(20.0, 20_000.0, 2.5), peak_db), 1.2)
    for f, up in ((110.0, True), (440.0, False), (1_760.0, True)):
        b.add(_level_ramp(f, 3.0, up), 0.5)
    for f in rng.permutation(_np.geomspace(30.0, 250.0, 12)):
        burst = _normalize_peak(_tone_burst(f, 0.3), rng.uniform(-24.0, -3.0))
        b.add(burst, 0.8)


def _detailed_validation_section(b: _Builder):
    """The first extension's validation material, plus the new kinds."""
    _validation_section(b)
    for _ in range(4):
        _recovery(b, _V3_VALIDATION_SOURCES)
    for _ in range(2):
        _hits(b, 1.5)
    b.parts.append(_silence(1.0))


def build_detailed(v3: _np.ndarray) -> _Tuple[_np.ndarray, int, int]:
    """
    Like `build`, with the detailed extension. Exactly `DETAILED_SECONDS` long for
    the standard 190 s v3 file.
    """
    split = len(v3) - int(V3_VALIDATION_SECONDS * RATE)
    # Separate generators, so changing one section leaves the other alone
    train = _Builder(v3, _np.random.default_rng(_DETAILED_SEED))
    _detailed_training_section(train)
    validation = _Builder(v3, _np.random.default_rng(_DETAILED_SEED + 1))
    _detailed_validation_section(validation)
    ext_train = _np.concatenate(train.parts)
    ext_validation = _np.concatenate(validation.parts)
    extension = int(DETAILED_SECONDS * RATE) - int(190.0 * RATE)
    padding = extension - len(ext_train) - len(ext_validation)
    if padding < 0:
        raise RuntimeError(f"The extension is {-padding / RATE:.2f} s too long")
    ext_train = _np.concatenate([ext_train, _np.zeros(padding)])
    x = _np.concatenate([v3[:split], ext_train, ext_validation, v3[split:]])
    return x, split, split + len(ext_train)
