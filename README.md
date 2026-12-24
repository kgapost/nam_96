# nam_96: Neural Amp Modeler at 96 kHz

Capture and train [NAM](https://github.com/sdatkinson/neural-amp-modeler) models at 96 kHz to reduce aliasing.

## Why nam_96

### Two things a standard NAM gets wrong

**It aliases.** An amp distorts, and distortion makes harmonics above the note you
played. At 48 kHz, every harmonic above 24 kHz folds back down into the audible band
and lands on frequencies that have nothing to do with what you played. It sounds like
grit or buzz that does not track the music, and it is worst on high notes hit hard.

**It forgets too fast.** A standard NAM sees 85 ms of history. A compressor releasing,
a power supply sagging back, a cab ringing in a room: all of that runs for hundreds of
milliseconds. A model whose window is shorter than the behaviour it is modelling cannot
represent that behaviour at all. It has to guess, and it guesses the average.

### Two things that fix them

**Run the model at a higher rate.** Capture, train and export at 96 kHz, so the
harmonics the model creates have somewhere to go instead of folding back.

**Give the model a longer memory.** Widen the receptive field to 341 or 683 ms, so the
slow behaviour is inside the window the model can actually see.

### What that buys

Measured on simulated gear. The aliasing row is the average of every amp model we
trained at each rate (9 and 16 models), because single trainings differ by several dB.
The accuracy row is one pair from the 32-model grid below, both 96 kHz and the Large
(24/12) size, so there "Standard NAM" means the standard window, not the smaller stock
16/8 network:

| | Standard NAM | nam_96 | |
|---|---:|---:|---|
| Aliasing, amp (worst ASR) | −33 dB at 48 kHz | **−54 dB at 96 kHz** | 21 dB less folded-back junk |
| Accuracy, amp + cab + room (ESR) | 0.2346 at 85 ms | **0.0165 at 341 ms** | 14x less error |

Both numbers are errors, so lower is better ([the metrics, explained](#the-metrics)).
The cost is CPU: a 96 kHz model with a 341 ms window runs at about 56% of one older
desktop core, against 20% for a 48 kHz model of the same Large size with an 85 ms
window.

### Two more things that help: training longer, and the right audio

**More epochs.** Stock NAM trains for 100 epochs by default. Our 96 kHz recipe
(`hq_96k`) uses 800. Doubling the grid's 200 epochs to 400 on one model (amp, 341 ms,
96 kHz) cut its error by more than half. It costs only training time: the finished
model uses the same CPU.

**More training audio, of the right kind.** The standard NAM capture file is 3 min
10 s long. `nam-hires make-input --extended` makes it 6 min 46 s, adding phrases that
stop into silence, level jumps and sweeps. That helps most when the gear has a long
tail to learn:

| Validation ESR (lower is better) | Less | More | |
|---|---:|---:|---|
| Epochs, 200 to 400: amp, 341 ms | 0.0034 | **0.0014** | 59% less error |
| Audio, standard to extended: amp + cab + room, 683 ms | 0.0194 | **0.0120** | 38% less error |
| Audio, standard to extended: amp alone, 683 ms | 0.0031 | 0.0030 | almost no change |

All at 96 kHz, one training run each.

**One condition, and it is not optional.** The rate advantage only survives if your DAW
runs at the model's rate. The stock plugin's resampler has no anti-aliasing filter, so
playing a 96 kHz model on a 48 kHz host folds the model's own harmonics straight back
and leaves you worse off than a plain 48 kHz model. Measured in
[Which rate should I run?](#which-rate-should-i-run). The long-memory advantage has no
such condition: it holds at any host rate.

## The metrics

**Lower is better for every one of these.** For values in dB, lower means more
negative, except the recovery gap, where 0 dB is perfect.

| Metric | What it measures | Perfect | Good | How to read it | What influences it, strongest first |
|---|---|---:|---:|---|---|
| **ESR** (error-to-signal ratio) | How far the model's output is from the real gear's, on audio it never trained on | 0 | below 0.01 | 0.01 = the error has 1% of the signal's energy, or 10% of its amplitude | Window, if the gear has a room or slow behaviour. Then epochs and model size, then the training audio. **Not** the sample rate. [All settings compared](#every-window-rate-and-size) |
| **ASR** (aliasing-to-signal ratio) | False tones added by aliasing, 20 Hz to 20 kHz. We quote the worst test tone | −∞ dB | below −50 dB | Every −20 dB is 10x less amplitude: −40 dB is 1/100, −60 dB is 1/1000 | Sample rate the model runs at, and a DAW at that same rate. **Not** window or model size. Luck matters: identical trainings differ by up to 13 dB. The gear matters too: more high harmonics, more aliasing |
| **Error after a loud chord** | ESR in dB, only 85 to 341 ms after a loud chord, while the gear's gain recovers | −∞ dB | below −20 dB | −10 dB = 10% of the energy, −20 dB = 1% | Window. Then, by 1 to 2 dB each, model size, epochs and the structure of the training audio. The sample rate changes little |
| **Recovery gap** | How far the model's volume is from the gear's over that same stretch | 0 dB | below 1 dB | 1.7 dB = the volume is off by 1.7 dB on average (our amp, 341 ms at 96 kHz) | Window. Then model size, the *structure* of the training audio (quiet sound must keep playing while the gear recovers), and epochs |
| **Replicate ESR** | How much the gear differs from itself when the same audio is played twice. It checks the capture, not the model | 0 | below 0.01 | Above 0.01, `nam-hires prepare` rejects the capture: look for noise, drift or modulation effects | The capture only: noise, cables, gear that drifts or modulates. **Not** the training |
| **CPU** | Share of one processor core needed to play the model | 0% | below about 60% | At 100% it cannot keep up in real time | Sample rate, then window and model size. **Not** the training audio or epochs |

What each change was worth, on the simulated amp with a 341 ms window at 96 kHz:

| Change | ESR | Recovery gap |
|---|---:|---:|
| Starting point: 24/12 channels, 200 epochs, extended audio | 0.0034 | 1.7 dB |
| 400 epochs | **0.0014** | 1.5 dB |
| Bigger model, 48/24 channels (costs CPU) | 0.0015 | **1.3 dB** |
| + 160 s of loud bursts, each with quiet sound playing right after | 0.0025 | 1.4 dB |
| + the same 160 s, but with silence right after each burst | 0.0030 | 1.7 dB |

The last two rows add the same sounds and the same length: for recovery, the structure
of the audio is what counts. These are single training runs, so treat small differences
with care. The replicate ESR row above is general capture advice, not a measurement.

For ESR, the stock NAM trainer calls below 0.01 "Great!" and below 0.035 "Not bad!".
The "good" values for ASR, the two recovery metrics and CPU are our rules of thumb, not
the result of listening tests.

No single number is enough. ESR is dominated by the loud parts, so it can look fine
while aliasing or slow recovery is still wrong. Compare ESRs only when they were
measured on the same gear and the same validation audio. Training also uses two internal
losses, MSE (plain squared error) and MRSTFT (difference between spectrograms); the
exported model is the epoch with the best validation ESR.

## Results

Thirty-two models: three windows (85, 341, 683 ms) at three rates (48, 96, 192 kHz),
on two simulated rigs, plus every 48 kHz model converted to run natively at 96 and
192 kHz. Large WaveNet (24/12), the same recipe and 200 epochs throughout. The rigs
are simulated at 768 kHz, so the truth they are scored against has no aliasing of its
own. The full numbers are in [the grid table](#the-full-grid).

200 epochs leaves accuracy unclaimed. Retraining one cell (amp, 341 ms, 96 kHz) for
400 epochs cut its ESR from 0.0034 to 0.0014. The comparisons are between models
trained alike, but read the absolute ESRs as undertrained. The recipe for your own
captures (`hq_96k`) runs 800 epochs, and that is now the grid runner's default too.

Three things came out of it.

**The sample rate buys cleanliness, not accuracy.** Going from 48 to 96 to 192 kHz
leaves the error almost where it was, and takes tens of dB off the aliasing at each
doubling: about 21 dB on the first step and another 46 dB on the second, averaged over
every amp model we trained. The single models below show a bigger first step, by luck:

| Amp, 85 ms window        | 48 kHz  | 96 kHz  | 192 kHz |
|--------------------------|--------:|--------:|--------:|
| Validation ESR           | 0.0056  | 0.0054  | 0.0050  |
| Worst aliasing (ASR)     | -27 dB  | -56 dB  | -103 dB |

**The window buys accuracy, and a room needs one.** On the plain amp a longer window
helps moderately. On the amp into a 4x12 with a close mic and a room mic, an 85 ms
window is not close to enough: going to 341 ms cuts the error by a factor of 15.

| Validation ESR, 96 kHz   | 85 ms   | 341 ms  | 683 ms  |
|--------------------------|--------:|--------:|--------:|
| Amp (DI)                 | 0.0054  | 0.0034  | 0.0030  |
| Amp + cab + room         | 0.2346  | 0.0165  | 0.0120  |

**An existing 48 kHz model can be converted, and it helps.** `nam-hires convert`
multiplies every dilation, so the model computes the same thing on the audible band
while its nonlinearities run on a finer grid. The accuracy is unchanged to four
decimal places and the aliasing drops by about 20 dB, for no retraining:

| Amp, 85 ms           | 48 kHz native | converted to 96 | trained at 96 |
|----------------------|--------------:|----------------:|--------------:|
| Validation ESR       | 0.0056        | 0.0055          | 0.0054        |
| Worst aliasing (ASR) | -27 dB        | -47 dB          | -56 dB        |

So conversion is worth doing to models you already have. The table makes training at
96 kHz look cleaner still, but that is luck. Repeating both five times with different
random seeds (amp, 341 ms) gave −52 dB on average for trained and −54 dB for converted,
with single runs anywhere from −47 to −60 dB. Accuracy was the same too (ESR 0.0033 and
0.0032). `experiments/run_seeds.py` runs the comparison.

**What to use:** 96 kHz, with a 341 ms window for most gear and 683 ms if it has a
room or a long decay in it. That costs 56 to 61% of one older desktop core. 192 kHz
pushes the aliasing far lower still, but needs more than a whole core of that CPU to
do it, and at 96 kHz the aliasing is already well below anything you can hear.

ESR here is measured through the same 20 kHz low-pass at every rate, so the rates are
compared over one band. No filter is used in the player to produce these numbers.

## Optional: long memory (341 or 683 ms)

For gear that reacts over hundreds of ms (power-supply sag, compressor release,
transient designers), widening the window from the 85 ms default helps.
`nam_full_configs/models/wavenet_96k_large_long.json` gives 341 ms; the grid runner
also builds 683 ms. Neither adds latency. At 96 kHz they cost 56% and 61% of one core
against 46%, and about 1.9x and 3.4x the training time.

Test: the simulated amp plus a compressor (150 ms release) and sag (250 ms recovery),
taken from its DI out. The grid's own 96 kHz models, 200 epochs. A loud chord, then a
quiet tone: how much quieter is the tone than with no chord?

| Gain reduction after the chord | Gear    | 85 ms   | 341 ms  | 683 ms  |
|--------------------------------|--------:|--------:|--------:|--------:|
| 0-85 ms                        | -5.8 dB | -2.2 dB | -4.6 dB | -5.0 dB |
| 85-341 ms                      | -2.1 dB | -0.0 dB | -0.4 dB | -0.8 dB |
| 341-683 ms                     | -0.3 dB |  0.0 dB | -0.0 dB | -0.0 dB |

![Gain recovery after a loud chord](experiments/results/memory_probe.png)

Each window follows the gear further than the one before it, and each still lets go
too early. The 85 ms model is back to full gain the moment its window runs out. The
341 ms and 683 ms models track the first 100 ms closely and then recover by about 250
and 300 ms, where the gear takes nearer 400. Widening the window keeps buying
accuracy, with falling returns: on this gear the error drops 36% from 85 to 341 ms,
and a further 13% from 341 to 683 ms.

The gain the chord probe cannot show is the one a room makes. On the rig with a cab
and a room mic, the same step from 85 to 341 ms is worth a factor of 15 in ESR. If
what you are capturing has a space in it, use 341 ms at least.

For gear without slow dynamics, keep the 85 ms default.

## Train your NAM model, and play

### 1. Train (Linux, macOS or Windows)

Training is plain Python and PyTorch, so it runs wherever they do. A CUDA GPU is
strongly recommended — see [Training time](#training-time) for the numbers.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Python 3.10 or newer (on Debian/Ubuntu, `apt install python3-venv`). On Linux, PyTorch
from pip already includes CUDA. On Windows it does not, so install the CUDA build
first: `pip install torch --index-url https://download.pytorch.org/whl/cu121`.

#### If you already have two WAV files

The usual case: one file of the dry signal (DI) and one of the same performance through
the gear (the amp's output). Both must be:

- **The same sample rate**, and that rate is the rate your model will run at. To get the
  aliasing benefit the capture itself has to be at 96 kHz — a 48 kHz capture can only
  make a 48 kHz model.
- **Aligned in time, or close to it.** Any round-trip latency from reamping has to be
  declared, see below.
- **Mono, 24-bit, unprocessed.** No normalizing, trimming, resampling or plugins. The
  dry file must be the exact signal that went into the gear.
- **Roughly the same length.** The output may be up to a second longer than the input.

Copy the single-pair template and point it at your files:

```bash
cp nam_full_configs/data/single_pair_96k.json data.json
```

Edit `common.x_path` (dry) and `common.y_path` (through the gear) to absolute paths.
The template holds out the last 9 seconds for validation (`"stop_seconds": -9.0` on
train, `"start_seconds": -9.0` on validation, negative meaning "from the end"); widen
that if your files are long, and make sure the held-out part contains real playing.

Then set `common.delay`, the number of samples the output lags the input. If the two
files were rendered through a plugin, or your DAW compensated for latency, it is 0. To
measure it:

```python
import numpy as np
from scipy.signal import correlate
from nam.data import wav_to_np

rate = 96_000
x = np.asarray(wav_to_np("di_96k.wav"), dtype=np.float64)
y = np.asarray(wav_to_np("amp_96k.wav"), dtype=np.float64)
n = min(len(x), len(y), rate * 20)
c = correlate(y[:n] - y[:n].mean(), x[:n] - x[:n].mean(), mode="full", method="fft")
print("delay =", int(np.argmax(np.abs(c))) - (n - 1), "samples")
```

That lag includes the gear's own group delay as well as the interface's latency. Only
the interface part should be removed; a few samples of gear delay belongs in the target,
because it is part of what the model should reproduce. In practice interface latency is
hundreds or thousands of samples and gear delay is a handful, so the measured number is
the right answer unless it comes back very small.

Now train. Pick the model config by how long the gear's memory is:

| Config | Window | Use it for |
|---|---|---|
| `models/wavenet_96k_large.json` | 85 ms | A plain amp or pedal |
| `models/wavenet_96k_large_long.json` | 341 ms | Compression, sag, a cab or a room |

```bash
nam-full data.json nam_full_configs/models/wavenet_96k_large.json \
    nam_full_configs/learning/hq_96k.json outputs/ --no-show
```

Training writes `outputs/<date>/model.nam`. On Windows use `^` instead of `\` to
continue a line, or put it all on one. `--no-show` matters: without it the run opens a
plot window at the end and waits, which hangs on a headless machine. Add `--no-plots`
to skip the plots entirely.

#### If you don't have a capture yet

Capturing with this repo's own input file is the better path: it gets you latency
calibration, data checks, and the extended material that long windows need.

```bash
nam-hires make-input input.wav input_96k.wav --detailed
# Reamp input_96k.wav through your gear at 96 kHz -> output_96k.wav
nam-hires prepare input_96k.wav output_96k.wav data_96k.json
nam-full data_96k.json nam_full_configs/models/wavenet_96k_large.json \
    nam_full_configs/learning/hq_96k.json outputs/ --no-show
```

Get `input.wav` (the standard NAM v3 input)
[here](https://drive.google.com/file/d/1KbaS4oXXNEuh2aCPLwKrPdf5KFOjda8G/view).

There are three input files to choose from. Each contains the whole standard file:

| Option | Length | Use it for |
|---|---|---|
| (none) | 3 min 10 s | A plain amp or pedal, 85 ms window |
| `--extended` | 6 min 46 s | Long windows. The grid below was trained on this one |
| `--detailed` | 10 min | Compressors, transient designers, saturation, rooms, whole plugin chains |

`--detailed` has about twice the extended file's audio in which a quiet signal is still
playing while the gear recovers from a loud one, plus percussive hits, slow level ramps
and high notes. It is newer than the grid and no model has been trained on it yet.
Training takes about 1.5x as long per epoch as the extended file. Add `--rate 192000`
only if you will train a 192 kHz model: the audio content is the same at every rate.

The reamp is the only manual step. Play `input_96k.wav` out of your interface into the
device, record what comes back on another input, in one session at 96 kHz and 24-bit
mono. What matters:

- **Don't resample, trim, normalize or process the recording**, and don't put anything
  else in the signal path. `nam-hires prepare` calibrates the round-trip latency itself
  from the calibration blips at the start of the file, so you don't measure it by hand.
- The recording must be at least as long as the input, and no more than a second longer.
- Leave headroom: the loudest part should peak below 0 dBFS, with the device set the way
  you actually play it.
- Any DAW or recorder that does sample-accurate loopback works — Reaper, Ardour, or
  `jack`/PipeWire plus a recorder on Linux; Reaper or your usual DAW on Windows and
  macOS.

`nam-hires prepare` then checks the capture and refuses to write a data config if the
layout, latency or the two repeated validation segments don't look right, so a bad reamp
fails before you spend time training.

#### Either way

`nam-hires aliasing outputs/*/model.nam --max-frequency 20000` reports how much the
finished model aliases.

The official NAM trainer refuses 96 and 192 kHz input files. It does accept an extended
or detailed file made with `--rate 48000`, because it only checks the first 17 and last
9 seconds, but it trains its own short-window 48 kHz model. Use `nam-full` as above.

More detail: [docs/source/tutorials/hires.rst](docs/source/tutorials/hires.rst).

### 2. Play the model (Windows)

**The stock [NeuralAmpModelerPlugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin)
loads and runs these models with no source change — but only run it at the model's own
sample rate.** This trainer writes `.nam` version 0.7.0, and NAM Core reads 0.5.0 to
0.7.0. Checked here by running 48, 96 and 192 kHz models with 85, 341 and 683 ms
windows through the plugin's own `ResamplingNAM`, at host rates of 48, 96 and 192 kHz:
every combination loads and runs, the plugin always runs the model at the model's own
rate (it never quietly downsamples the model to save CPU), and it scales a long model's
prewarm correctly — 65533 model samples becomes 131066 host samples for a 683 ms model
on a 192 kHz host. The harness reproduces this repo's own measurements to floating
point, and at native rates reproduces the grid's published −27.2 / −55.2 / −102.7 dB.

What it does *not* do correctly is resample, and that costs more than everything above
is worth: see the warning below. If an older released binary refuses a file, build the
plugin from source:

```
git clone --recurse-submodules https://github.com/sdatkinson/NeuralAmpModelerPlugin
cd NeuralAmpModelerPlugin
iPlug2/Dependencies/IPlug/download-iplug-sdks.sh     # Git Bash
iPlug2/Dependencies/download-prebuilt-libs.sh
NeuralAmpModeler\scripts\makedist-win.bat full zip   # or open NeuralAmpModeler.sln
```

The VST3 lands in `NeuralAmpModeler/build-win/`; copy it to
`C:\Program Files\Common Files\VST3`.

**Run the session at the model's own rate.** The plugin resamples between the host's
rate and the model's, and its resampler has no anti-aliasing filter on either leg:
measured, a 47 kHz tone inside a 96 kHz model arrives at a 48 kHz output at full
amplitude, folded down to 1 kHz. A 96 kHz model in a 48 kHz session therefore scores
−23.4 dB worst-case aliasing, against −27.2 dB for a plain 48 kHz model and −55.1 dB
for the same 96 kHz model through a correct resampler. The model is not at fault and
loses nothing; the resampler undoes the benefit and then some. See
[Which rate should I run?](#which-rate-should-i-run) for the measurements.

The aliasing figures elsewhere in this README are measured with the host at the
model's own rate, which is the model on its own with no resampler in the way. They
are what you get in a 96 kHz session, and only there.

**CPU is set by the model's sample rate, not the host's**: a 96 kHz model costs the
same in a 48 kHz session as in a 96 kHz one, because it runs at 96 kHz either way.
Measured with NAM Core itself, 64-sample buffers, Release build, as a share of one
core of a 2.1 GHz Xeon Silver 4216 (a modern desktop core is roughly twice as
fast):

| Window | 48 kHz | 96 kHz | 192 kHz |
|--------|-------:|-------:|--------:|
| 85 ms  | 20%    | 46%    | 104%    |
| 341 ms | 25%    | 56%    | 121%    |
| 683 ms | 28%    | 61%    | 132%    |

96 kHz is comfortable at any window. **192 kHz models exceed one core on that CPU**,
so measure before building a session around them.

To play a 48 kHz model you already have at 96 or 192 kHz, convert it instead of
retraining: `nam-hires convert model.nam model_96k.nam --factor 2`. It scales every
dilation, so the model computes the same thing on the audible band while its
nonlinearities run on the finer grid; CPU then costs what that rate's column says.
Measured on the grid, that is worth about 20 dB less aliasing for no retraining and
no change in accuracy.

On Linux there is no official plugin; an [LV2 port](https://github.com/mikeoliphant/neural-amp-modeler-lv2)
exists, untested here with hi-res models.

## Which rate should I run?

Say two models are equally accurate. Then one thing sets the quality: **the rate the
model runs at inside. The rate your DAW runs at barely matters.**

Here is why, in plain words. An amp distorts, and distortion makes new high sounds on
top of the note you played. Some of them are too high for the rate to hold. Those do
not just vanish: they fold back down and land on wrong notes. That is aliasing, and
it sounds like grit or buzz that does not follow what you play. The higher the rate
inside the model, the more room there is up top, so less folds back down.

The aliasing is made inside the model, at the model's rate. The DAW rate decides
whether the plugin has to resample — and that turns out to matter enormously, because
**the stock plugin's resampler has no anti-aliasing filter.**

That is measured, not guessed. Running the plugin's own `ResamplingNAM` with a tone
generated inside it at the model's rate, here is what reaches a 48 kHz output:

| Tone inside a 96 kHz model | Should reach a 48 kHz output at | Actually arrives at |
|---|---|---|
| 23 kHz | full level, 23 kHz | full level, 23 kHz (correct) |
| 30 kHz | nothing | **full level, folded to 18 kHz** |
| 47 kHz | nothing | **full level, folded to 1 kHz** |

Nothing above the output's Nyquist is attenuated even slightly. So every harmonic the
model makes between 24 kHz and its own Nyquist lands back in the audible band at full
amplitude. The effect on a real model, same tones, same measurement as the grid:

| Amp, 85 ms window | Worst aliasing through the stock plugin | Through a correct resampler |
|---|---:|---:|
| 48 kHz model, 48 kHz DAW | −27.2 dB | −27.2 dB (nothing resamples) |
| 96 kHz model, 48 kHz DAW | **−23.4 dB** | −55.1 dB |
| 192 kHz model, 48 kHz DAW | **−25.5 dB** | −100.9 dB |

The models are fine: with a correct resampler they deliver their full advantage. The
plugin throws away 32 dB of it for a 96 kHz model and 75 dB for a 192 kHz one, leaving
you slightly *worse* off than plain 48 kHz NAM. The same flaw hits stock NAM users in
the other direction: a 48 kHz model on a 96 kHz host folds anything above 24 kHz in the
input straight into what the model sees.

So, best first:

| Place | DAW | Inside the model | What you get |
|-------|-----|------------------|--------------|
| 1 | 192 kHz | 192 kHz | Least aliasing, and no resampling. The heaviest by far, for a gain over 2nd place you will most likely never hear. |
| 2 | 96 kHz  | 96 kHz  | **The one to use.** No resampling, about 21 dB less aliasing than plain NAM, cheap enough to play. |
| 3 | 48 kHz  | 48 kHz  | Plain NAM. Not good, but at least nothing resamples. |
| 4 | 48 kHz  | 96 or 192 kHz | **Avoid.** Measurably worse than plain NAM until the resampler is fixed. |
| 4 | 96 kHz  | 192 kHz | **Avoid**, for the same reason. |

**Match your DAW's rate to the model's rate.** That is the whole rule, and with this
resampler it is not a tie-breaker — it is the difference between the model's advantage
arriving and being destroyed.

**The one real step is 48 kHz to 96 kHz inside the model**: about 21 dB less aliasing
on the amp, averaged over every model we trained. The next doubling keeps paying in dB:
96 to 192 kHz is another 46 dB, from -54 to -100 on average. What it does not do is
improve accuracy, which moves from 0.0054 to 0.0050 at an 85 ms window. So 192 kHz buys more of something that
was already inaudible at 96, for more than double the CPU. That is why the
recommendation above stops at 96.

One caution for a 192 kHz DAW: these models were trained on captures made at 96 kHz,
so they have never been shown anything above 48 kHz. Feeding them a signal that
carries such content is a guess on their part. A guitar has almost nothing up there,
so in practice this is a footnote, not a problem.

## The full grid

Every model, scored the same way. Columns are the rate the model runs at; "conv." is
a 48 kHz model converted to that rate with `nam-hires convert` rather than trained
there. Rows repeat for each window.

| Window | Measure | 48 kHz | 96 kHz | 192 kHz | 96 conv. | 192 conv. |
|---|---|---:|---:|---:|---:|---:|
| **85 ms** | ESR, amp | 0.0056 | 0.0054 | 0.0050 | 0.0055 | 0.0055 |
|  | ESR, rig_room | 0.2412 | 0.2346 | 0.2426 | 0.2412 | 0.2412 |
|  | Worst aliasing, amp (dB) | -27 | -56 | -103 | -47 | -74 |
|  | Error after a loud chord, amp (dB) | -11 | -10 | -10 | -11 | -11 |
|  | Error after a loud chord, rig_room (dB) | -6 | -6 | -6 | -6 | -6 |
|  | CPU, % of one core | 20% | 46% | 104% | 46% | 104% |
|  | Size (KB) | 644 | 707 | 771 | 644 | 644 |
| **341 ms** | ESR, amp | 0.0036 | 0.0034 | 0.0028 | 0.0035 | 0.0035 |
|  | ESR, rig_room | 0.0158 | 0.0165 | 0.0175 | 0.0157 | 0.0157 |
|  | Worst aliasing, amp (dB) | -30 | -50 | -96 | -54 | -82 |
|  | Error after a loud chord, amp (dB) | -13 | -13 | -14 | -13 | -13 |
|  | Error after a loud chord, rig_room (dB) | -13 | -11 | -12 | -13 | -13 |
|  | CPU, % of one core | 25% | 56% | 121% | 56% | 121% |
|  | Size (KB) | 771 | 834 | 897 | 771 | 771 |
| **683 ms** | ESR, amp | 0.0031 | 0.0030 | 0.0025 | 0.0031 | 0.0031 |
|  | ESR, rig_room | 0.0116 | 0.0120 | 0.0112 | 0.0116 | 0.0116 |
|  | Worst aliasing, amp (dB) | -34 | -59 | -101 | -52 | -80 |
|  | Error after a loud chord, amp (dB) | -17 | -16 | -19 | -17 | -17 |
|  | Error after a loud chord, rig_room (dB) | -14 | -14 | -15 | -14 | -14 |
|  | CPU, % of one core | 28% | 61% | 132% | 61% | 132% |
|  | Size (KB) | 835 | 898 | 961 | 835 | 835 |

How to read it:

- **ESR** is error over signal on validation audio, through a 20 kHz low-pass at
  every rate. Lower is better. `amp` is the amp's DI out; `rig_room` is the same amp
  into a 4x12 with a close mic and a room mic.
- **Worst aliasing** is the worst ASR over the tones and levels tested, counting only
  20 Hz to 20 kHz. It is quoted for the amp, which aliases more than the cab-and-room
  rig because the cab filters the high harmonics away before they can fold back.
- **Error after a loud chord** is the error in the 85 to 341 ms window after a loud
  chord, as a ratio to the truth in that window, in dB. It is an error too, so a more
  negative number is better.
- **CPU** is NAM Core itself, 64-sample buffers, Release build, as a share of one
  core of a 2.1 GHz Xeon Silver 4216; a current desktop core is roughly twice as
  fast. It follows the model's rate, not the host's.
- **Size** is the `.nam` file. The converted files are byte-identical in size to
  their 48 kHz source, because conversion only rewrites the dilations.

Two things in the table are worth saying out loud.

**Aliasing is not perfectly ordered by window.** At 96 kHz the 341 ms model aliases
6 dB more than the 85 ms one, and at 192 kHz it aliases 7 dB more. The differences
between windows at one rate are run-to-run variation in what each model happened to
learn, not an effect of the window. The differences between rates, which are 20 to
50 dB, are the real signal.

**`rig_room` at 85 ms is a failure, not a near miss.** An ESR of 0.24 means the error
is about half the amplitude of the signal. The room is simply not inside an 85 ms
window, and no sample rate rescues it: 0.2412 at 48 kHz, 0.2346 at 96, 0.2426 at 192.
Reach for the window, not the rate.

### Every window, rate and size

Size is the channel count of the two layer arrays: 16/8 is stock NAM's, 24/12 is Large
and 32/16 is XL. **A `~` means inferred, not measured**; everything else is a trained
model scored like the grid, one run each at 200 epochs. Lower is better in every column.

| Window | Rate | Size | ESR, amp | ESR, amp + cab + room | Worst ASR, amp (dB) | Error after a loud chord, amp (dB) | Recovery gap, amp (dB) | CPU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 85 ms | 48 kHz | 16/8 | 0.0076 | ~0.241 | -32 | -11 | 2.1 | 11% |
| 85 ms | 48 kHz | 24/12 | 0.0056 | 0.241 | -27 | -11 | 2.1 | 20% |
| 85 ms | 48 kHz | 32/16 | ~0.0053 | ~0.241 | ~-31 | ~-11 | ~2.1 | 31% |
| 85 ms | 48 kHz | 48/24 | 0.0043 | ~0.241 | -32 | -11 | 2.1 | 59% |
| 85 ms | 96 kHz | 16/8 | 0.0069 | ~0.235 | -49 | -11 | 2.1 | 25% |
| 85 ms | 96 kHz | 24/12 | 0.0054 | 0.235 | -56 | -10 | 2.1 | 46% |
| 85 ms | 96 kHz | 32/16 | ~0.0051 | ~0.235 | ~-54 | ~-10 | ~2.1 | 70% |
| 85 ms | 96 kHz | 48/24 | 0.0048 | ~0.235 | -52 | -10 | 2.1 | 134% |
| 85 ms | 192 kHz | 16/8 | ~0.0064 | ~0.243 | ~-100 | ~-11 | ~2.1 | 55% |
| 85 ms | 192 kHz | 24/12 | 0.0050 | 0.243 | -103 | -10 | 2.1 | 104% |
| 85 ms | 192 kHz | 32/16 | ~0.0048 | ~0.243 | ~-100 | ~-10 | ~2.1 | 158% |
| 85 ms | 192 kHz | 48/24 | ~0.0044 | ~0.243 | ~-100 | ~-10 | ~2.1 | 313% |
| 341 ms | 48 kHz | 16/8 | ~0.0050 | ~0.022 | ~-31 | ~-12 | ~1.8 | 14% |
| 341 ms | 48 kHz | 24/12 | 0.0036 | 0.016 | -30 | -13 | 1.7 | 25% |
| 341 ms | 48 kHz | 32/16 | ~0.0026 | ~0.015 | ~-31 | ~-14 | ~1.6 | 38% |
| 341 ms | 48 kHz | 48/24 | ~0.0016 | ~0.014 | ~-31 | ~-15 | ~1.3 | 75% |
| 341 ms | 96 kHz | 16/8 | 0.0048 | 0.023 | -54 | -12 | 1.8 | 31% |
| 341 ms | 96 kHz | 24/12 | 0.0034 | 0.016 | -50 | -13 | 1.7 | 56% |
| 341 ms | 96 kHz | 32/16 | 0.0025 | ~0.016 | -58 | -14 | 1.6 | 86% |
| 341 ms | 96 kHz | 48/24 | 0.0015 | 0.015 | -55 | -15 | 1.3 | 167% |
| 341 ms | 192 kHz | 16/8 | ~0.0040 | ~0.024 | ~-100 | ~-13 | ~1.6 | 65% |
| 341 ms | 192 kHz | 24/12 | 0.0028 | 0.017 | -96 | -14 | 1.5 | 121% |
| 341 ms | 192 kHz | 32/16 | ~0.0020 | ~0.017 | ~-100 | ~-15 | ~1.4 | 186% |
| 341 ms | 192 kHz | 48/24 | ~0.0013 | ~0.016 | ~-100 | ~-17 | ~1.1 | 358% |
| 683 ms | 48 kHz | 16/8 | ~0.0044 | ~0.016 | ~-31 | ~-16 | ~1.5 | 15% |
| 683 ms | 48 kHz | 24/12 | 0.0031 | 0.012 | -34 | -17 | 1.4 | 28% |
| 683 ms | 48 kHz | 32/16 | ~0.0023 | ~0.011 | ~-31 | ~-17 | ~1.4 | 43% |
| 683 ms | 48 kHz | 48/24 | ~0.0014 | ~0.010 | ~-31 | ~-19 | ~1.0 | 84% |
| 683 ms | 96 kHz | 16/8 | ~0.0042 | ~0.016 | ~-54 | ~-15 | ~1.3 | 32% |
| 683 ms | 96 kHz | 24/12 | 0.0030 | 0.012 | -59 | -16 | 1.3 | 61% |
| 683 ms | 96 kHz | 32/16 | ~0.0021 | ~0.011 | ~-54 | ~-17 | ~1.2 | 93% |
| 683 ms | 96 kHz | 48/24 | ~0.0013 | ~0.011 | ~-54 | ~-18 | ~0.8 | 182% |
| 683 ms | 192 kHz | 16/8 | ~0.0035 | ~0.015 | ~-100 | ~-18 | ~1.1 | 70% |
| 683 ms | 192 kHz | 24/12 | 0.0025 | 0.011 | -101 | -19 | 1.0 | 132% |
| 683 ms | 192 kHz | 32/16 | ~0.0018 | ~0.011 | ~-100 | ~-19 | ~1.0 | 200% |
| 683 ms | 192 kHz | 48/24 | ~0.0011 | ~0.010 | ~-100 | ~-21 | ~0.6 | 395% |

What it shows:

- **Window** decides whether slow behaviour can be learned at all. At 85 ms the recovery
  gap is 2.1 dB at every size and rate, which means the model recovers nothing. For the
  room, 341 ms cuts the error about 15x.
- **Rate** decides aliasing, and little else.
- **Size** improves accuracy on the amp, and more so with a long window: at 341 ms,
  48/24 has under half the error of 24/12, but costs 3x the CPU. At 85 ms, or with the
  room, a bigger model helps much less. It does not change aliasing.
- **Best value:** 96 kHz, 341 ms, 24/12. If your CPU is tight, 16/8 costs about half as
  much for about 40% more error, with the same aliasing.

How the `~` values were inferred: accuracy and recovery take the 24/12 model at that
window and rate and apply the size effect measured at 96 kHz (683 ms borrows the one from
341 ms; an untrained size is interpolated between its neighbours). Aliasing is the average
of the measured models at that rate. With the room at 85 ms, size is assumed not to
matter. CPU was timed for every shape: the 24/12 figures are the ones above, the others
are scaled from them by measured ratios. Differences of a few dB of aliasing, or of
10 to 20% in ESR, are within run-to-run luck. Made by `experiments/run_sizes.py`.

### What the extended capture is worth

Two control models trained on the plain v3 capture only, everything else identical:

| Validation ESR, 683 ms at 96 kHz | v3 capture only | extended capture |
|----------------------------------|----------------:|-----------------:|
| Amp (DI)                         | 0.0031          | 0.0030           |
| Amp + cab + room                 | 0.0194          | 0.0120           |

The extension is worth almost nothing on the plain amp and 38% on the rig with a
room, which is what you would expect: the longer file is what gives a long window
enough different history to learn from.

### What no model in the grid captured

After a phrase stops, a room keeps ringing. Scored on a phrase cut from the
validation audio that stops dead into silence, every `rig_room` model puts out about
as much error as there is tail left to get right, in every window from 0 to 1500 ms.
This is not a measurement artifact: cross-correlation puts the model and the truth at
exactly 0 lag, and the same model scores 0.0126 ESR on the phrase itself.

It matters less than it sounds. The gear's tail is at -48 dBFS in the first 85 ms and
-99 dBFS by 683 ms, and the models' error is around -76 dBFS throughout. The ratio is
bad because the signal is tiny, not because the error is loud. Still, a reverberant
tail is the one thing in these rigs that none of these models reproduces, and a
longer window alone did not fix it.

## Training time

How long one model of your own gear takes, with the standard v3 capture (3:10, about
1,000 training segments per epoch at every rate, because `ny` scales with the rate),
batch 16, full FP32, including about 20% for validation, checkpointing and data
loading. Measure your own card with `python experiments/bench_approaches.py`.

RTX 4090 (measured):

| Approach                             | Window | 100 epochs | 800 epochs (`hq_96k`) |
|--------------------------------------|--------|-----------:|----------------------:|
| 48 kHz standard (16/8)               | 85 ms  | 5 min      | 41 min                |
| 48 kHz large (24/12)                 | 85 ms  | 5 min      | 42 min                |
| 48 kHz xl (32/16)                    | 85 ms  | 5 min      | 39 min                |
| 48 kHz large, long window            | 341 ms | 5 min      | 42 min                |
| 48 kHz large, long window            | 683 ms | 8 min      | 1.1 h                 |
| 96 kHz standard                      | 85 ms  | 5 min      | 42 min                |
| **96 kHz large** (recommended)       | 85 ms  | **5 min**  | **40 min**            |
| 96 kHz xl                            | 85 ms  | 6 min      | 47 min                |
| 96 kHz large, long window            | 341 ms | 11 min     | 1.5 h                 |
| 96 kHz large, long window            | 683 ms | 21 min     | 2.7 h                 |
| 192 kHz standard                     | 85 ms  | 7 min      | 52 min                |
| 192 kHz large                        | 85 ms  | 11 min     | 1.5 h                 |
| 192 kHz large, long window           | 341 ms | 26 min     | 3.5 h                 |
| 192 kHz large, long window           | 683 ms | 47 min     | 6.2 h                 |
| Convert a 48 kHz model (`nam-hires convert`) | any | seconds | -                 |

GTX 1650 (the large rows measured, the standard and xl rows scaled from them, so
±20%):

| Approach                             | Window | 100 epochs | 800 epochs (`hq_96k`) |
|--------------------------------------|--------|-----------:|----------------------:|
| 48 kHz standard (16/8)               | 85 ms  | 12 min     | 1.6 h                 |
| 48 kHz large (24/12)                 | 85 ms  | 18 min     | 2.4 h                 |
| 48 kHz xl (32/16)                    | 85 ms  | 24 min     | 3.2 h                 |
| 48 kHz large, long window            | 341 ms | 38 min     | 5.1 h                 |
| 48 kHz large, long window            | 683 ms | 1.1 h      | 8.7 h                 |
| 96 kHz standard                      | 85 ms  | 26 min     | 3.5 h                 |
| **96 kHz large** (recommended)       | 85 ms  | **39 min** | **5.2 h**             |
| 96 kHz xl                            | 85 ms  | 51 min     | 6.8 h                 |
| 96 kHz large, long window            | 341 ms | 1.4 h      | 10.8 h                |
| 96 kHz large, long window            | 683 ms | 2.3 h      | 18.6 h                |
| 192 kHz standard                     | 85 ms  | 57 min     | 7.6 h                 |
| 192 kHz large                        | 85 ms  | 1.4 h      | 11.1 h                |
| 192 kHz large, long window           | 341 ms | 2.9 h      | 23.3 h                |
| 192 kHz large, long window           | 683 ms | 5.0 h      | 40.1 h                |

The extended capture file is 2.1x these times (about 2,100 segments per epoch), and
epochs scale linearly.

On the 4090 every model from 48 kHz standard to 96 kHz xl at an 85 ms window costs
the same 2.5 ms per segment, within noise: they are too small to fill the card, so
the time goes on kernel launches rather than arithmetic. Model size is effectively
free there up to 96 kHz; only the long windows and 192 kHz cost real time. On the
GTX 1650, size cost about what its parameter count suggests.

Training the grid checked these numbers against the clock. The 4090 row for 96 kHz
large at 85 ms predicts 0.35 h for 200 epochs of the extended file; it took 0.368 h.
The 192 kHz, 341 ms row predicts 1.8 h and took 1.61 h. The longest cell, 192 kHz at
683 ms, predicts 3.3 h and took 2.8 h. So the estimates run a little high on the big
models and are close everywhere else.

Based on [sdatkinson/neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) (MIT, see [LICENSE](LICENSE)).
