# nam_96: Neural Amp Modeler at 96 kHz

Capture and train [NAM](https://github.com/sdatkinson/neural-amp-modeler) models at 96 kHz to reduce aliasing.

## Goal

At 48 kHz, the harmonics a NAM's activations create above 24 kHz fold back into the audible band as inharmonic noise (aliasing), most audible on high notes played hard. Here the capture, training and export all run at 96 kHz. The receptive field and training windows are doubled, so the model sees the same 85 ms of history as at 48 kHz. The official NAM plugin plays 96 kHz models directly, or 2x oversampled at a 48 kHz host.

## Results

Thirty-two models: three windows (85, 341, 683 ms) at three rates (48, 96, 192 kHz),
on two simulated rigs, plus every 48 kHz model converted to run natively at 96 and
192 kHz. Large WaveNet (24/12), the same recipe and 200 epochs throughout. The rigs
are simulated at 768 kHz, so the truth they are scored against has no aliasing of its
own. The full numbers are in [the grid table](#the-full-grid).

Three things came out of it.

**The sample rate buys cleanliness, not accuracy.** Going from 48 to 96 to 192 kHz
leaves the error almost where it was, and takes tens of dB off the aliasing at each
doubling: 29 dB on the first step here, another 47 dB on the second.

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

So conversion is worth doing to models you already have, and training at the rate is
still worth about 9 dB more on top.

**What to use:** 96 kHz, with a 341 ms window for most gear and 683 ms if it has a
room or a long decay in it. That costs 56 to 61% of one older desktop core. 192 kHz
pushes the aliasing far lower still, but needs more than a whole core of that CPU to
do it, and at 96 kHz the aliasing is already well below anything you can hear.

ASR is the aliasing-to-signal ratio for pure tones, counting only 20 Hz to 20 kHz;
lower is better. ESR is the error-to-signal ratio on validation audio the model never
trained on, measured through the same 20 kHz low-pass at every rate so the rates are
compared over one band. No low-pass or other filter is used anywhere in the player to
produce these numbers.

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

## Use (Ubuntu)

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python >= 3.10 (apt install python3-venv)
pip install -e .                                     # On Linux, PyTorch from pip includes CUDA

nam-hires make-input input.wav input_96k.wav         # input.wav: the standard NAM v3 input
# Reamp input_96k.wav through your gear at 96 kHz -> output_96k.wav
nam-hires prepare input_96k.wav output_96k.wav data_96k.json
nam-full data_96k.json nam_full_configs/models/wavenet_96k_large.json \
    nam_full_configs/learning/hq_96k.json outputs/
nam-hires aliasing outputs/*/model.nam               # Optional: measure aliasing
```

Get `input.wav` (the NAM v3 input) [here](https://drive.google.com/file/d/1KbaS4oXXNEuh2aCPLwKrPdf5KFOjda8G/view).
Reproduce the results with `python experiments/run_ab.py --v3-input input.wav` and `python experiments/run_memory.py --v3-input input.wav --parallel`.
More detail: [docs/source/tutorials/hires.rst](docs/source/tutorials/hires.rst).

## Capture your gear on Ubuntu, play it on Windows

### 1. Capture and train (Ubuntu)

```bash
nam-hires make-input input.wav input_96k.wav          # add --extended for 341/683 ms windows
# Reamp (below) -> output_96k.wav
nam-hires prepare input_96k.wav output_96k.wav data_96k.json
nam-full data_96k.json nam_full_configs/models/wavenet_96k_large.json \
    nam_full_configs/learning/hq_96k.json outputs/
```

The reamp is the only manual step. Play `input_96k.wav` out of your interface into
the device, record what comes back on another input, in one session at 96 kHz and
24-bit mono. What matters:

- **Don't resample, trim, normalize or process the recording**, and don't put
  anything else in the signal path. `nam-hires prepare` calibrates the round-trip
  latency itself from the calibration blips at the start of the file.
- The recording must be at least as long as the input, and no more than a second
  longer.
- Leave headroom: the loudest part should peak below 0 dBFS, with the device set
  the way you actually play it.
- Any DAW or recorder that does sample-accurate loopback works (Reaper for Linux,
  Ardour, or `jack`/PipeWire plus a recorder of your choice).

`nam-hires prepare` then checks the capture and refuses to write a data config if
the layout, latency or the two repeated validation segments don't look right, so a
bad reamp fails before you spend time training. Training writes
`outputs/<date>/model.nam`; see [Training time](#training-time) for how long it
takes. `nam-hires aliasing outputs/*/model.nam --max-frequency 20000` reports how
much the finished model aliases.

The official NAM GUI trainer won't accept hi-res or extended input files. Use
`nam-hires prepare` plus `nam-full`, as above.

### 2. Play the model (Windows)

**The stock [NeuralAmpModelerPlugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin)
plays these models with no source change.** This trainer writes `.nam` version
0.7.0, and NAM Core reads 0.5.0 to 0.7.0. Checked here by loading 48, 96 and
192 kHz models with 85, 341 and 683 ms windows into NeuralAmpModelerCore 0.7.0 and
into commit `c52bc01` (Core 0.6.2), which is the submodule the plugin currently
pins: all of them load and run. If an older released binary refuses a file, build
the plugin from source:

```
git clone --recurse-submodules https://github.com/sdatkinson/NeuralAmpModelerPlugin
cd NeuralAmpModelerPlugin
iPlug2/Dependencies/IPlug/download-iplug-sdks.sh     # Git Bash
iPlug2/Dependencies/download-prebuilt-libs.sh
NeuralAmpModeler\scripts\makedist-win.bat full zip   # or open NeuralAmpModeler.sln
```

The VST3 lands in `NeuralAmpModeler/build-win/`; copy it to
`C:\Program Files\Common Files\VST3`.

The plugin resamples between the host's rate and the model's, so a 96 kHz model
plays in a 48 kHz session, 2x oversampled. Running the session at the model's own
rate skips the resampler. The aliasing figures in this README are measured with the
host at the model's own rate, which is the model on its own without the resampler in
the way.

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

So the DAW rate does not change how much aliasing is made. It is made inside the
model, at the model's rate. All the DAW rate decides is whether the plugin has to
resample. Resampling costs a little quality, but far less than the aliasing it saves.

Best first:

| Place | DAW | Inside the model | What you get |
|-------|-----|------------------|--------------|
| 1 | 192 kHz | 192 kHz | Least aliasing. No resampling. Also by far the heaviest, for a gain over 2nd place you will most likely never hear. |
| 1 | 96 kHz  | 192 kHz | The same low aliasing. The plugin resamples, which costs very little. |
| 3 | 96 kHz  | 96 kHz  | **The one to use.** Clearly better than 5th place, cheap enough to play, nothing to think about. |
| 3 | 48 kHz  | 96 kHz  | The same model, so the same low aliasing, then resampled down to 48 kHz. |
| 5 | 48 kHz  | 48 kHz  | The most aliasing. This is plain NAM. |

The two pairs really are ties, so they share a place. 1st and 2nd run the same model,
and so do 3rd and 4th; all that separates each pair is the resampler, and it is far
too quiet to matter either way. If you want to split them: matching the DAW to the
model skips the resampler, while a 48 kHz DAW cuts off everything above 24 kHz on the
way out, which throws away the part of the aliasing you could not hear anyway. That
is tidier if a distorting plugin comes after the amp, because such a plugin can drag
ultrasonic junk back down into hearing. Both effects are small.

**The one real step is 48 kHz to 96 kHz inside the model**: 29 dB less aliasing on
the amp at an 85 ms window, measured. The grid has since answered what the next
doubling is worth, and the answer is that it keeps paying in dB: 96 to 192 kHz is
another 47 dB on that same model, -56 to -103. What it does not do is improve
accuracy, which moves from 0.0054 to 0.0050. So 192 kHz buys more of something that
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
  chord, as a ratio to the truth in that window, in dB.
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
