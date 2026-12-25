# nam_96: Neural Amp Modeler at 96 kHz

Train [NAM](https://github.com/sdatkinson/neural-amp-modeler) models that sound cleaner
and remember longer.

## Why

A standard NAM has five problems:

- **It aliases.** Distortion makes new high sounds. At 48 kHz, some are too high to fit,
  so they fold back down onto wrong notes. You hear grit or buzz.
- **It forgets fast.** It only sees the last 85 ms. Compressors, power-supply sag and
  rooms last much longer.
- **It hears too little.** The standard input file is about 3 minutes long. Slow gear and
  rooms need more examples than that.
- **It hears the wrong things.** That file has almost no pauses after loud playing, and
  little quiet sound right after loud sound. That is where you hear a compressor let go or
  a room ring out. A model can't learn what it never hears.
- **It stops learning too early.** Training goes through the file 100 times (100
  "epochs"). The model is still improving at that point.

nam_96 makes five changes, one for each problem:

| | Change | Standard NAM | nam_96 | What we measured |
|---|---|---|---|---|
| 1 | **Higher sample rate** | 48 kHz | 96 kHz | Aliasing, amp: −33 to **−54 dB** |
| 2 | **Longer memory** (the "window") | 85 ms | 341 ms | Error, amp + cab + room: 0.2346 to **0.0165** |
| 3 | **More training data** | 3 min | 7 or 10 min | Error, amp + cab + room: 0.0194 to **0.0120** with the 7 min file |
| 4 | **Better training data** | Mostly normal playing | Adds stops, level jumps, sweeps, and quiet sound after loud sound | Error, amp: 0.0030 to **0.0025** when quiet sound, not silence, follows the loud bursts |
| 5 | **More epochs** | 100 | 800 | Error, amp: 0.0034 to **0.0014** from 200 to 400 epochs |

Lower is better. Each row is its own test, so the gains do not simply add up. All results
come from simulated gear. Row 1 is an average over many models, the others compare single
96 kHz models. The 7 min file in row 3 also has better material, so part of that gain
belongs to change 4. The 10 min file is new and no model has been trained on it yet.

Changes 3, 4 and 5 only make training longer. They cost no extra CPU when you play.

**What to use:** 96 kHz, 341 ms window, Large (24/12) model, 800 epochs. Use 683 ms for
rooms and long decays. For a plain amp or pedal, 85 ms and the standard input file are
enough.

> **Set your DAW to the model's sample rate.** The stock plugin has no anti-aliasing
> filter when it changes rates. A 96 kHz model in a 48 kHz session sounds *worse* than a
> plain 48 kHz model. [Details](#which-rate-should-i-run)

## Install

Works on Linux, macOS and Windows. You need Python 3.10 or newer. A CUDA GPU is strongly
recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

On Windows, install the CUDA version of PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cu121`

## Capture and train

### 1. Get an input file

Download one from
[Google Drive](https://drive.google.com/drive/folders/1r_PJlXlB2Qe5IDyLUilKSUf_ya535NhT?usp=sharing).
If there is a `.nam-hires.json` file with the same name, download it too and keep it next
to the WAV.

| File | Length | Use it for |
|---|---|---|
| `input_standard_96k.wav` | 3 min 10 s | A plain amp or pedal |
| `input_extended_96k.wav` | 6 min 46 s | Long windows. Our tests used this one |
| `input_detailed_96k.wav` | 10 min | Compressors, transient designers, saturation, rooms, plugin chains |

There are 48 and 192 kHz versions too. The sound is the same. Pick the rate you want your
model to run at.

You can also make the files yourself from the
[standard NAM input](https://drive.google.com/file/d/1KbaS4oXXNEuh2aCPLwKrPdf5KFOjda8G/view):
`nam-hires make-input input.wav input_96k.wav --detailed` (or `--extended`, or neither;
add `--rate 192000` for 192 kHz).

### 2. Record your gear

Play the file through your gear and record the result, at 96 kHz, 24-bit, mono.

- Do not trim, normalize, resample or process the recording.
- Keep the peaks below 0 dBFS.
- The recording must be as long as the input, or up to one second longer.

### 3. Train

```bash
nam-hires prepare input_detailed_96k.wav output_96k.wav data_96k.json
nam-full data_96k.json nam_full_configs/models/wavenet_96k_large_long.json \
    nam_full_configs/learning/hq_96k.json outputs/ --no-show
```

`prepare` finds the latency and stops if the recording looks wrong. The model is saved as
`outputs/<date>/model.nam`. On Windows, put each command on one line, without the `\`.

| Model config | Window | Use it for |
|---|---|---|
| `wavenet_96k_large.json` | 85 ms | A plain amp or pedal |
| `wavenet_96k_large_long.json` | 341 ms | Compression, sag, cabs, rooms |

To check the aliasing of your model:
`nam-hires aliasing model.nam --max-frequency 20000`

The official NAM trainer refuses 96 and 192 kHz files. It accepts our 48 kHz files, but
trains its own short-window 48 kHz model.

### If you already have two WAV files

You need the dry signal and the same performance through the gear. Both must be mono,
24-bit, unprocessed and at the same rate. A 48 kHz recording can only make a 48 kHz model.

1. Copy the template: `cp nam_full_configs/data/single_pair_96k.json data.json`
2. Set `common.x_path` (dry) and `common.y_path` (through the gear) to full paths.
3. Set `common.delay`: how many samples the output is late. For a plugin render it is
   usually 0. To measure it:

   ```python
   import numpy as np
   from scipy.signal import correlate
   from nam.data import wav_to_np

   x = np.asarray(wav_to_np("di_96k.wav"), dtype=np.float64)
   y = np.asarray(wav_to_np("amp_96k.wav"), dtype=np.float64)
   n = min(len(x), len(y), 96_000 * 20)
   c = correlate(y[:n] - y[:n].mean(), x[:n] - x[:n].mean(), mode="full", method="fft")
   print("delay =", int(np.argmax(np.abs(c))) - (n - 1), "samples")
   ```

   If the result is only a few samples, use 0: that delay belongs to the gear.
4. Run `nam-full` as above, with `data.json`.

The last 9 seconds are kept for testing the model, so make sure they contain real playing.

### Training time

For 800 epochs (our default recipe) with the standard input file:

| Model | Window | RTX 4090 | GTX 1650 |
|---|---|---:|---:|
| 48 kHz Large | 85 ms | 42 min | 2.4 h |
| 96 kHz Large | 85 ms | 40 min | 5.2 h |
| **96 kHz Large** | **341 ms** | **1.5 h** | **10.8 h** |
| 96 kHz Large | 683 ms | 2.7 h | 18.6 h |
| 192 kHz Large | 341 ms | 3.5 h | 23.3 h |

The extended file takes about 2x as long, the detailed file about 3x. Half the epochs
take half the time.

## Convert a 48 kHz model

No retraining needed:

```bash
nam-hires convert model.nam model_96k.nam --factor 2
```

This cuts aliasing by about 20 dB and keeps the accuracy. In five repeated runs it was as
clean as training at 96 kHz (−54 dB converted, −52 dB trained).

## Play

The stock [NAM plugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin) loads these
models. If an old version refuses a file, get a newer one or build it from source. On
Linux there is an [LV2 port](https://github.com/mikeoliphant/neural-amp-modeler-lv2),
which we have not tested.

### Which rate should I run?

**Use the same rate in the DAW and the model.** Best first:

| | DAW | Model | Result |
|---|---|---|---|
| 1 | 192 kHz | 192 kHz | Least aliasing, but very heavy. You will most likely not hear the gain |
| 2 | **96 kHz** | **96 kHz** | **The one to use** |
| 3 | 48 kHz | 48 kHz | Plain NAM |
| 4 | Lower than the model | 96 or 192 kHz | **Avoid.** Worse than plain NAM |

We measured this with the plugin's own code, in a 48 kHz session:

| Model | Aliasing in the stock plugin | With a proper filter |
|---|---:|---:|
| 48 kHz | −27 dB | −27 dB |
| 96 kHz | **−23 dB** | −55 dB |
| 192 kHz | **−26 dB** | −101 dB |

### CPU

Share of one core of a 2.1 GHz Xeon Silver 4216, for the Large model. A modern desktop
core is about twice as fast. The model's rate sets the cost, not the DAW's.

| Window | 48 kHz | 96 kHz | 192 kHz |
|---|---:|---:|---:|
| 85 ms | 20% | 46% | 104% |
| 341 ms | 25% | 56% | 121% |
| 683 ms | 28% | 61% | 132% |

## The metrics

**Lower is better for all of them.**

| Metric | What it measures | Good | What changes it most |
|---|---|---:|---|
| **ESR** | Error compared with the real gear. 0.01 = 1% of the signal's energy | below 0.01 | Window (for slow gear and rooms), epochs, model size, training audio |
| **ASR** | False tones from aliasing. −40 dB = 1/100 of the signal's level | below −50 dB | Sample rate |
| **Error after a loud chord** | ESR in dB, 85 to 341 ms after a loud chord | below −20 dB | Window |
| **Recovery gap** | How far off the volume is in that same moment | below 1 dB | Window, model size, training audio |
| **Replicate ESR** | How much the gear differs from itself when you play the same thing twice | below 0.01 | Noise, drift and modulation in your capture |
| **CPU** | Share of one core | below 60% | Sample rate, window, model size |

The 0.01 limits come from the NAM trainer. The others are our rules of thumb. No single
number is enough: ESR can look fine while aliasing is still bad.

## Results

- **Sample rate** sets the aliasing: −33 dB at 48 kHz, −54 at 96, −100 at 192. It hardly
  changes accuracy.
- **Window** decides if slow behaviour can be learned. At 85 ms, no model learns the slow
  recovery after a loud chord. A longer window helps, but none gets it fully right.
- **Model size** improves the amp, mostly with long windows. It costs a lot of CPU and
  does not change aliasing.
- **More epochs** help a lot.
- **More audio** helps slow gear and rooms, not a plain amp. The *kind* of audio matters too.
- **Not solved:** the very quiet end of a room's tail, after the playing stops.

![Gain recovery after a loud chord](experiments/results/memory_probe.png)

What each change gave (96 kHz):

| Change | ESR before | ESR after | Recovery gap |
|---|---:|---:|---|
| 200 to 400 epochs (amp, 341 ms) | 0.0034 | **0.0014** | 1.7 to 1.5 dB |
| 24/12 to 48/24 size (amp, 341 ms) | 0.0034 | **0.0015** | 1.7 to 1.3 dB |
| + 160 s of loud bursts, then quiet sound (amp, 341 ms) | 0.0034 | 0.0025 | 1.7 to 1.4 dB |
| + the same sounds, but silence after the bursts (amp, 341 ms) | 0.0034 | 0.0030 | no change |
| Standard to extended audio (amp + cab + room, 683 ms) | 0.0194 | **0.0120** | not measured |
| Standard to extended audio (amp, 683 ms) | 0.0031 | 0.0030 | no gain |

### Every window, rate and size

Most rows are one training run of 200 epochs, so ignore small differences: the same
training repeated can differ by up to 13 dB in aliasing. **`~` means estimated, not
measured.** Sizes: 16/8 is stock NAM, 24/12 is Large, 32/16 is XL.

<details>
<summary>Show all 36 combinations</summary>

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

Estimates start from the 24/12 model at the same window and rate, and add the size effect
measured at 96 kHz. Estimated aliasing is the average for that rate. CPU was timed for
every model shape.

</details>

To repeat the tests, see the scripts in [experiments/](experiments/). More detail:
[hires.rst](docs/source/tutorials/hires.rst).

---

Based on [sdatkinson/neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler)
(MIT, see [LICENSE](LICENSE)).
