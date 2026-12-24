# Does the plugin actually deliver what the model is worth?

A model that aliases 21 dB less is worth nothing if the thing playing it folds
the difference straight back. These are the harnesses that settled that, by
running audio through the NeuralAmpModelerPlugin's **own** `ResamplingNAM`
rather than by reading its source.

The answer, in one line: **the models are fine and the plugin runs them
correctly, but its resampler has no anti-aliasing filter on either leg**, so a
96 or 192 kHz model played in a 48 kHz session ends up worse than a plain
48 kHz model. Run the session at the model's own rate.

## What is here

| File | What it does |
|---|---|
| `plugin_check.cpp` | Loads a `.nam` with `nam::get_dsp`, wraps it in the plugin's `ResamplingNAM` at a given host rate, pushes raw float64 through in fixed blocks like a DAW. Reports model rate, the rate the plugin actually ran the model at, whether it resampled, latency and prewarm, as JSON on stderr. |
| `resampler_probe.cpp` | Isolates the resampler's **output** leg. Supplies an "encapsulated model" that ignores its input and emits a tone at the internal rate; whatever reaches the host output above its Nyquist is fold-back. |
| `probe_in.cpp` | The same for the **input** leg: feeds a host-rate tone and records what the model actually receives. |
| `measure_plugin_aliasing.py` | Drives `plugin_check` with `nam.train.aliasing`'s own tones and metric, so the numbers compare directly with the README's grid. Self-checks against the published native-rate figures. |
| `compare_resamplers.py` | The same tones through the plugin versus an ideal resampler (high-quality up, brick wall, decimate), which separates the model's fault from the plugin's. |

## Building

Needs NeuralAmpModelerCore, AudioDSPTools and Eigen. The plugin's own tree has
them as submodules; Core also ships AudioDSPTools and Eigen under
`Dependencies/`. `ResamplingNAM.h` includes one iPlug2 header for two
constants, so point it at `IPlugConstants_stub.h` if you don't have iPlug2
checked out.

    CORE=/path/to/NeuralAmpModelerCore
    PLUG=/path/to/NeuralAmpModelerPlugin
    g++ -O2 -std=c++20 -include cstring -include algorithm \
      -I"$CORE" -I"$CORE/Dependencies/eigen" -I"$CORE/Dependencies/nlohmann" \
      -I"$CORE/Dependencies/AudioDSPTools/dsp" -I"$PLUG/NeuralAmpModeler" \
      plugin_check.cpp $CORE/NAM/*.cpp $CORE/NAM/*/*.cpp $CORE/NAM/*/*/*.cpp \
      -o plugin_check

Measured with Core at `98e6836` and the plugin at `698c4e2` (0.8.2).

## What it found

`plugin_check` is trustworthy because it reproduces this repo's own Python
inference to ESR 1e-14, and because `measure_plugin_aliasing.py` reproduces the
grid's published ASR at native rates: -27.2 / -55.2 / -102.7 dB against a
published -27 / -56 / -103.

**The plugin never downsamples the model.** In all fifteen (model rate, host
rate) combinations it ran the model at exactly the model's own rate. 192 kHz
models and 683 ms windows all load and run, and prewarm is scaled correctly:
65533 model samples becomes 131066 host samples for a 683 ms model on a 192 kHz
host.

**Neither resampling leg filters.** A tone inside a 96 kHz model, arriving at a
48 kHz output:

| Tone inside the model | Should arrive as | Actually arrives as |
|---|---|---|
| 23 kHz | full level at 23 kHz | full level at 23 kHz |
| 30 kHz | nothing | full level, folded to 18 kHz |
| 47 kHz | nothing | full level, folded to 1 kHz |

The input leg behaves the same way, which also affects stock NAM: a 48 kHz
model on a 96 kHz host sees anything above 24 kHz folded into its input.

**So the advantage is destroyed in transit, not in the model:**

| Amp, 85 ms window | Through the plugin | Through an ideal resampler |
|---|---:|---:|
| 48 kHz model, 48 kHz host | -27.2 dB | -27.2 dB (nothing resamples) |
| 96 kHz model, 48 kHz host | **-23.4 dB** | -55.1 dB |
| 192 kHz model, 48 kHz host | **-25.5 dB** | -100.9 dB |

The ideal column matches what those models score running natively, so they lose
nothing of their own. The plugin gives away 32 dB for a 96 kHz model and 75 dB
for a 192 kHz one.
