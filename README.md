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
Reproduce the results with `python experiments/run_ab.py --v3-input input.wav`.
More detail: [docs/source/tutorials/hires.rst](docs/source/tutorials/hires.rst).

Based on [sdatkinson/neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) (MIT, see [LICENSE](LICENSE)).
