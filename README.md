# nam_96: Neural Amp Modeler at 96 kHz

Capture and train [NAM](https://github.com/sdatkinson/neural-amp-modeler) models at 96 kHz to reduce aliasing.

## Goal

At 48 kHz, the harmonics a NAM's activations create above 24 kHz fold back into the audible band as inharmonic noise (aliasing), most audible on high notes played hard. Here the capture, training and export all run at 96 kHz. The receptive field and training windows are doubled, so the model sees the same 85 ms of history as at 48 kHz. The official NAM plugin plays 96 kHz models directly, or 2x oversampled at a 48 kHz host.

## Results

Simulated amp (run at 768 kHz, so alias-free), Large WaveNet (24/12 channels), same recipe, 100 epochs:

|                                       | 48 kHz model | 96 kHz model |
|---------------------------------------|-------------:|-------------:|
| Validation ESR                        | 0.00031      | 0.00030      |
| Error, 16-21 kHz band                 | -13.3 dB     | -17.2 dB     |
| Aliasing (ASR), mean                  | -90 dB       | -118 dB      |
| Aliasing (ASR), worst (4 kHz, loud)   | -28.6 dB     | -44.8 dB     |

Same accuracy, 16-27 dB less aliasing on high notes. ASR is the aliasing-to-signal ratio for pure tones, heard at 48 kHz; lower is better.

## Optional: long memory (341 ms)

For gear that reacts over hundreds of ms (power-supply sag, compressor release, transient designers), `nam_full_configs/models/wavenet_96k_large_long.json` widens the window from 85 ms to 341 ms. Cost: +18% plugin CPU, about 2.1x training time, no added latency.

Test: the simulated amp plus a compressor (150 ms release) and sag (250 ms recovery). Large models, 100 epochs, one run each. A loud chord, then a quiet tone: how much quieter is the tone than with no chord?

|                                    | Gear    | 85 ms window | 341 ms window |
|------------------------------------|--------:|-------------:|--------------:|
| Validation ESR                     |         | 0.0054       | 0.0030        |
| Gain reduction, 0-85 ms after      | -5.6 dB | -2.3 dB      | -4.8 dB       |
| Gain reduction, 85-341 ms after    | -2.0 dB | 0.0 dB       | -0.6 dB       |

![Gain recovery after a loud chord](experiments/results/memory_probe.png)

The long window has 44% less error and follows the start of the release much better. It still recovers too early (about 250 ms vs 600 ms for the gear). For gear without slow dynamics, keep the 85 ms default.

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
plays in a 48 kHz session (2x oversampled, which is where the aliasing figures at
the top come from). Running the session at the model's own rate skips the
resampler.

**CPU is set by the model's sample rate, not the host's**: a 96 kHz model costs the
same in a 48 kHz session as in a 96 kHz one, because it runs at 96 kHz either way.
Measured with NAM Core itself, 64-sample buffers, Release build, as a share of one
core of a 2.1 GHz Xeon Silver 4216 (a modern desktop core is roughly twice as
fast):

| Window | 48 kHz | 96 kHz | 192 kHz |
|--------|-------:|-------:|--------:|
| 85 ms  | 22%    | 48%    | 109%    |
| 341 ms | 27%    | 59%    | 128%    |

96 kHz is comfortable. **192 kHz models exceed one core on that CPU**, so measure
before building a session around them.

To play a 48 kHz model you already have at 96 or 192 kHz, convert it instead of
retraining: `nam-hires convert model.nam model_96k.nam --factor 2`. It scales every
dilation, so the model computes the same thing on the audible band while its
nonlinearities run on the finer grid; CPU then costs what that rate's column says.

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

**The one real step is 48 kHz to 96 kHz inside the model**: 16 to 27 dB less aliasing,
measured, at the top of this README. Going on to 192 kHz inside is a smaller step for
double the CPU, and how much smaller is what the grid below is being run to find out.

One caution for a 192 kHz DAW: these models were trained on captures made at 96 kHz,
so they have never been shown anything above 48 kHz. Feeding them a signal that
carries such content is a guess on their part. A guitar has almost nothing up there,
so in practice this is a footnote, not a problem.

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

Based on [sdatkinson/neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) (MIT, see [LICENSE](LICENSE)).

---

## Handoff: continue on Ubuntu + RTX 4090 (work in progress)

Written for whoever continues this work next, a developer or an AI coding agent. Everything needed is in this repo, except the NAM v3 input file (`input.wav`, link above), which the owner downloads.

### Working rules from the repo owner

- Ask before you install, download, push or do anything hard to undo. Ask for missing information up front, in one go.
- Change things only when you are sure they improve model quality, and back that with a measurement. If you are not sure, don't.
- Quality matters more than training time. Real-time CPU cost in the plugin still matters.
- Default model size: Large WaveNet (24/12 channels).
- Keep the code platform-agnostic.
- Commits: author `GrimFix <34130203+kgapost@users.noreply.github.com>`. No co-author trailers and no names of AI tools in commits, PRs or files. Push only when the owner asks.

### Setup

```bash
sudo apt install python3-venv python3-dev git build-essential cmake libportaudio2
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.14.1        # The Linux wheel includes CUDA; the 4090 is sm_89
pip install -e ".[test]" -c experiments/constraints-tested.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
pytest -q tests                   # On the old PC: 495 passed, 22 skipped
```

Decide for yourself:

- **Versions.** [experiments/constraints-tested.txt](experiments/constraints-tested.txt) lists the versions this was developed and tested with (Windows, Python 3.12.10, GTX 1650, torch 2.14.1+cu126). Newer versions are probably fine, but `pytorch_lightning<=2.6.1` is pinned upstream (issue 656). If the NVIDIA driver is too old for the default wheel's CUDA version, install torch from a `https://download.pytorch.org/whl/cuXXX` index that matches the driver.
- **TF32.** On the GTX 1650 everything ran in full FP32. On a 4090, PyTorch runs convolutions in TF32 by default (`torch.backends.cudnn.allow_tf32 = True`), which is faster but less precise. Target ESRs are around 1e-4, so for quality and for comparison with the earlier results, either set `torch.backends.cudnn.allow_tf32 = False` and `torch.backends.cuda.matmul.allow_tf32 = False` before training, or measure the difference first.
- **Batch.** The GTX 1650 needed `batch_size` 4 × `accumulate_grad_batches` 4. With 24 GB, 16 × 1 gives the same effective batch. The heaviest model (683 ms at 192 kHz) needs about 2.4 GB per 4 segments, so about 10 GB at 16. Use the same setting for every model in the grid.

### Current task: the 85/341/683 ms × 48/96/192 kHz grid

The owner asked for this on 2026-12-20:

1. Compare three receptive fields (85, 341, 683 ms) at 48, 96 and 192 kHz. Also include 48 kHz models converted to run natively at 96 and 192 kHz ("96 conv.", "192 conv."). Assume the DAW runs at the model's rate, so the plugin doesn't resample.
2. Put one table in this README to showcase the code: accuracy, aliasing, inference time (CPU) and model size, with sample rates as columns (48, 96, 192, 96 conv., 192 conv.).
3. An extended capture file that also suits other gear, especially a cab miked in a room with a room mic (long room resonances), with training material for the long windows.
4. A way to convert existing 48 kHz models to run at 96/192 kHz, if that is sound. The owner thinks it should help, because the audio would alias less.

Decisions the owner already made:

- **Two simulated rigs, a full grid each.** `amp` is the amp with compressor and sag, DI out. `rig_room` is the same amp into a 4x12 cab, recorded with a close mic and a room mic.
- **200 epochs per model**, with the same recipe for all, including the control models. This was first planned as 100 for the GTX 1650; the owner raised it for the 4090. The earlier experiments in *History* used 100, so their numbers aren't directly comparable with the grid's.
- **One extra control model per rig:** 683 ms at 96 kHz, trained only on the plain v3 part. It proves the extended file helps; if it doesn't, don't recommend the extended file.

- **One extended capture file** (one reamp), not two.

**Model configs.** All are Large 24/12 with Tanh and kernel 3, and both layer arrays use dilations 1, 2, 4, ... up to:

| Window | 48 kHz | 96 kHz | 192 kHz |
|--------|--------|--------|---------|
| 85 ms  | 512 (RF 4093)   | 1024 (RF 8189)  | 2048 (RF 16381)   |
| 341 ms | 2048 (RF 16381) | 4096 (RF 32765) | 8192 (RF 65533)   |
| 683 ms | 4096 (RF 32765) | 8192 (RF 65533) | 16384 (RF 131069) |

Everything else comes from `nam_full_configs/models/wavenet_96k_large.json`:
- `head_scale` 0.02;
- loss MSE + MRSTFT 5e-4, `val_loss` esr;
- lr 0.004, ExponentialLR gamma `0.01 ** (1 / 200)` (about 0.97724), so the learning rate decays to 1% over the 200 epochs.

`ny` is 8192 × rate / 48 kHz, and `nam-hires prepare` writes it.

**Steps:**

1. **Inputs (done).**
   `nam-hires make-input --extended input.wav input_ext_96k.wav --rate 96000`. Do the same with `--rate 48000` and `--rate 192000`.
2. **Gear (done, not yet run on the full file).**
   `rig_outputs(x48)` in `experiments/virtual_amp.py` takes the 48 kHz extended file and returns `{rig: {rate: output}}`:
   - The amp runs at 768 kHz in chunks.
   - Cab and room run at 192 kHz.
   - The result is resampled to 96 and 48 kHz.

   Write each output with `write24`. On the old PC this took about 2 minutes per 3 minutes of audio.
3. **Data configs (done).**
   Run `nam-hires prepare input_ext_96k.wav output_<rig>_96k.wav data_<rig>_96k.json` for each rig and rate. For the v3-only control, copy the 96 kHz config and set `train.stop_seconds` to `181.0`, where the extension starts. Keep the validation the same, so the two models are compared on the same audio.
4. **TODO: `experiments/run_grid.py`.**
   Steps: data, train, convert, evaluate, bench, report. Skip outputs that already exist, and log each model to its own file. Copy the patterns in `experiments/run_memory.py`, and train the cheap models first.
5. **TODO: `nam-hires convert in.nam out.nam --factor 2|4`** (in `nam/train/hires.py`). See *Converting 48 kHz models* below.
6. **TODO: evaluation.** See *Metrics* below.
7. **TODO: README table and docs.**
   Rates are columns. Each window (85/341/683 ms) gets a group of rows:
   - ESR for each rig;
   - worst ASR (amp);
   - error after a loud event (85–683 ms) for each rig;
   - CPU % of one core;
   - size.

   Add the extended-file control result, and update [docs/source/tutorials/hires.rst](docs/source/tutorials/hires.rst).

**Converting 48 kHz models.** This is designed but not yet written.

How it works:
- Multiply every layer's dilation by F, and set `sample_rate` to 48 kHz × F.
- Each layer still looks at the same instants in time (taps 1/48000 s apart). The nonlinearities now run on the finer grid, so harmonics below 24 kHz × F no longer fold back.
- In this NAM version every time-domain convolution is a dilated layer conv. The head, head1x1, layer1x1 and FiLM convs are 1×1.

When to refuse:
- any `head.kernel_size` or top-level `head.kernel_sizes` > 1;
- a `condition_dsp`;
- LSTM or other architectures.

Test for exactness: with every dilation × 2, output sample 2m depends only on even input samples. So for any `x96` with `x96[::2] == x48`, `converted(x96)[::2]` must equal `model48(x48)` to float precision.

Limits:
- It does not teach the model how the gear behaves above 24 kHz. The 24–48 kHz part of its output is a mirror-like extrapolation, inaudible at a 96 kHz host.
- CPU cost is F × the 48 kHz model's, which is less than a native model (native models have extra layers).
- Integer factors only. A 44.1 kHz model converts to 88.2 kHz.

**Metrics.**

- **Accuracy:** ESR on the validation part (the extension's validation plus the v3 final clip, 36.5 s). Low-pass both signals at 20 kHz with the same zero-phase filter at every rate, so all columns compare the audible band. Run converted models on the same rig's 96/192 kHz validation input.
- **Memory:** probes after a loud event, as in `run_memory.py`: a loud chord, then a quiet tone. For `rig_room`, also a phrase that stops, then silence. Report error energy / truth energy in the windows 0–85, 85–341, 341–683 and 683–1500 ms after the event. Get the truth from `rig_outputs` on the probe signals.
- **Aliasing:** ASR with the host at the model's own rate, counting only 20 Hz–20 kHz.
  - **Known bug to fix first:** `nam/train/aliasing.py` waits a fixed 0.5 s before analyzing, which is too short for 683 ms models. The analysis window would then include the tone's onset. Make the settle time at least RF + 0.1 s, and add a max-frequency option.
- **CPU:** NAM Core, as % of one core to process audio at the model's rate in 64-sample buffers. State the CPU and the compiler flags. Check that NAM Core reads `.nam` files of version 0.7.0, which is what this trainer writes.
- **Size:** `.nam` file size and parameter count.

**Time and memory.** On the GTX 1650 (batch 4), training cost per segment was:

| ms per segment | 85 ms | 341 ms | 683 ms |
|----------------|------:|-------:|-------:|
| 48 kHz         | 9.0   | 19.0   | 32.6   |
| 96 kHz         | 19.4  | 40.6   | 69.6   |
| 192 kHz        | 41.5  | 87.4   | 150.2  |

The extended file gives about 2,100 training segments per epoch at every rate. On the GTX 1650 that would be about 66 h per rig for 200 epochs. A 4090 should be many times faster, but re-measure before planning, in the style of `experiments/bench_gpu.py`, and tell the owner the expected total before starting.

Validation is one datum (the whole 36.5 s). Its forward pass needs 5.8 GB at 683 ms / 192 kHz and 2.9 GB at 683 ms / 96 kHz.

### History: what was tried and learned

**2026-12-19: 96 kHz support.**
- Added:
  - `nam-hires`, with make-input, prepare and aliasing;
  - MRSTFT sizes scaled with the rate;
  - rate-aware loudness metadata;
  - the 96 kHz configs and the `hq_96k` recipe;
  - docs and tests.
- Problems solved:
  - A band-limited calibration blip pre-rings and trips the latency detection early, so isolated impulses are held for F samples instead.
  - Training starts at 10 s, so the v3 validation clip (which also plays at the end) is never trained on.
- A/B on an amp simulated at 768 kHz, so the truth has no aliasing. Large models at 96 vs 48 kHz, 100 epochs each:
  - same ESR (0.00030 vs 0.00031);
  - 16–27 dB less aliasing (worst ASR −44.8 vs −28.6 dB);
  - the best checkpoints came at the end, so longer training helps (`hq_96k` uses 800 epochs).
- Kept on purpose: Tanh, because smooth activations alias less than ReLU-like ones (Sato & Smith, DAFx25). Also kept: full precision (no mixed precision) and NAM's loss and recipe otherwise.

**2026-12-20: long memory.**
- Added `amp_with_memory`: a compressor (attack 5 ms, release 150 ms) plus sag (20 ms / 250 ms), at a 2 kHz control rate.
- 85 vs 341 ms at 96 kHz (Large, 100 epochs, one run each):
  - Validation ESR: 0.0054 vs 0.0030.
  - Gain reduction reproduced after a loud chord: 41% vs 86% in the first 85 ms, and 0% vs 29% from 85 to 341 ms.
  - Both recover too early: the 341 ms model by about 250 ms, the gear by about 600 ms.
  - The 341 ms model was slightly worse on a steady quiet tone long after the chord (ESR 0.0040 vs 0.0029).
- Results: [experiments/results/results_memory.json](experiments/results/results_memory.json).

**2026-12-20: grid preparation (this commit).**
- **Extended capture file** (`nam/train/extended.py`, `nam-hires make-input --extended`).
  - Why: v3's training part (10–181 s) has only one silence longer than 0.6 s, so long windows had almost nothing to learn tails or release from.
  - What it adds (3:09 of training material, built from the v3 file with a fixed seed):
    - phrases cut from the v3 guitar DI that stop abruptly, followed by 0.8–2 s of silence;
    - the same an octave down, for bass gear;
    - loud/quiet level steps with holds from 50 ms to 1.5 s;
    - sweeps at three levels, low sine bursts at 30–250 Hz and pink-noise bursts, each followed by silence.
  - A new 27.5 s validation section, cut from v3's validation clip, so nothing in it is trained on.
  - The v3 audio is unchanged: the first 181 s and the last 9 s are byte-identical. The file is 6:46 in total.
  - The official NAM GUI trainer won't accept it; `nam-hires prepare` + `nam-full` do.
- **`rig_room`.**
  - Room: 6 × 4.5 × 3 m, mic 3.1 m from the cab; reverberant sound 3 dB louder than the direct sound.
  - Early reflections from image sources up to 3rd order.
  - Diffuse tail T60 by band: 0.8 / 0.6 / 0.45 / 0.3 s.
  - Axial room modes 28.6–114 Hz with T60 0.8–1.1 s.
  - Energy left in the room response: −9 dB from 85 to 341 ms, −30 dB from 341 to 683 ms, −50 dB after 683 ms. So each window has something to capture.
  - Room mic mixed 3 dB below the close mic; `_RIG_GAIN` 0.4, so the peak is about 0.49.
- **Verified:**
  - The chunked 768 kHz simulation matches the unchunked one (difference −232 dB).
  - Extended make-input + prepare work end to end at 48 and 96 kHz: latency calibrates and the checks pass.
  - New tests in `tests/test_nam/test_train/test_hires.py`.
- Then the owner moved the work to the RTX 4090. Nothing in the grid has been trained yet.

### File map

- `nam/train/hires.py`: `nam-hires` (make-input [--extended], prepare, aliasing). Add `convert` here.
- `nam/train/extended.py`: the extended capture material.
- `nam/train/aliasing.py`: ASR measurement. Needs the settle fix above.
- `nam_full_configs/models/wavenet_96k*.json`, `learning/hq_96k.json`: user-facing configs.
- `experiments/virtual_amp.py`: the virtual amp, `amp_with_memory`, `rig_room`, `rig_outputs`.
- `experiments/run_ab.py`, `evaluate_ab.py`: the 48 vs 96 kHz A/B.
- `experiments/run_memory.py`: 85 vs 341 ms, including the probe code to reuse.
- `experiments/results/`: results of the finished experiments.
- Work folders `experiments/work*/` are git-ignored (audio, checkpoints).
