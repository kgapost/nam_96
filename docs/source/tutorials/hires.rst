Capturing and training at 96 kHz (less aliasing)
=================================================

Why
---

A NAM's activation functions are nonlinear, so they create harmonics. At 48 kHz,
any harmonic above 24 kHz folds back ("aliases") into the audible band as
inharmonic, un-amp-like noise. You hear it most on high notes played hard.

A model that runs at 96 kHz represents harmonics up to 48 kHz correctly, and only
harmonics above 72 kHz can fold back below 24 kHz.

**Run the DAW at the model's rate.** The official NAM plugin always runs a 96 kHz
model at 96 kHz:

* With the DAW at 96 kHz, the model runs directly, with no resampling.
* With the DAW at 48 kHz, the plugin resamples both ways, but its resampler has no
  anti-aliasing filter. The harmonics above 24 kHz fold back at full level, and the
  result measures worse than a plain 48 kHz model (worst case -23.4 dB against
  -27.2 dB). ``plugin/host_test/README.md`` has the measurements.

What changes at 96 kHz
----------------------

Everything that is counted in samples is doubled, so the model "sees" the same
stretch of time as at 48 kHz:

* **Receptive field.** Each layer array gets one more dilated layer (dilations
  1..1024 instead of 1..512). The receptive field becomes 8189 samples = 85.3 ms,
  the same as 4093 samples at 48 kHz. The extra dilation-1 layer handles the
  extra octave (24-48 kHz).
* **Training segments.** ``ny`` is 16384 instead of 8192.
* **Latency** (``delay``) is in samples at 96 kHz, so it is about twice the 48 kHz
  number.
* **MRSTFT loss.** Its FFT, hop and window sizes are doubled automatically
  (``mrstft_scale_with_sample_rate``, on by default; no effect at 44.1/48 kHz).
* **Loudness and gain metadata.** The 48 kHz test signal is resampled to the
  model's rate and the response is resampled back before measuring. A 96 kHz
  model therefore reports the same loudness as an equivalent 48 kHz one.

Steps
-----

1. **Make the 96 kHz input file** from the standard v3 input (``input.wav`` /
   ``v3_0_0.wav``):

   .. code-block:: console

      $ nam-hires make-input input.wav input_96k.wav

   This uses a high-quality linear-phase resampler (flat to 22.8 kHz, 120 dB down
   at 24 kHz). Digital silence stays exactly silent, and the single-sample
   calibration blips are held instead of filtered, so latency calibration works
   at 96 kHz. A small ``input_96k.wav.nam-hires.json`` file is written next to it;
   keep it with the WAV.

2. **Reamp** ``input_96k.wav`` through your gear with the DAW and interface at
   96 kHz. Use the same levels as for a 48 kHz capture, and record the whole file.

3. **Check the recording and write the data config:**

   .. code-block:: console

      $ nam-hires prepare input_96k.wav output_96k.wav data_96k.json

   This checks the sample rates, the lengths and the v3 layout. It calibrates the
   latency from the blips (or use ``--latency N`` with N in samples at 96 kHz),
   and checks that the two validation takes match (replicate ESR).

   The data config it writes:

   * trains from 10 s to 9 s before the end, so the validation audio (which the
     v3 file plays at both the start and the end) is never trained on;
   * normalizes the target to -18 dBFS RMS, like the simplified trainer (the
     export undoes it).

   A template is in ``nam_full_configs/data/single_pair_96k.json``.

4. **Train:**

   .. code-block:: console

      $ nam-full data_96k.json nam_full_configs/models/wavenet_96k_large.json nam_full_configs/learning/hq_96k.json outputs/

5. **Optional: measure aliasing** of the result, or compare it with a 48 kHz
   model of the same gear:

   .. code-block:: console

      $ nam-hires aliasing outputs/<timestamp>/model.nam my_48k_model.nam

   This plays pure tones (110 Hz to 4 kHz, at three levels) and reports the
   aliasing-to-signal ratio (ASR) with each model at its own rate. Lower is
   better. ``--host-rate`` measures another rate through an ideal resampler; the
   stock plugin's resampler does worse than that.

Model sizes
-----------

All three use Tanh. Smooth activations alias less than kinked ones like
(Leaky)ReLU (Sato & Smith, DAFx25).

=====================================  ==========  ====================================  ====================
Config                                 Channels    Plugin CPU vs a 48 kHz Standard NAM   GTX 1650 per epoch
=====================================  ==========  ====================================  ====================
``models/wavenet_96k.json``            16 / 8      about 2.2x                            about 15 s
``models/wavenet_96k_large.json``      24 / 12     about 5x                              about 22 s
``models/wavenet_96k_xl.json``         32 / 16     about 9x                              about 29 s
=====================================  ==========  ====================================  ====================

The training recipe (``learning/hq_96k.json`` plus the loss/optimizer in the model
configs) is NAM's default loss (MSE + MRSTFT, best checkpoint by validation ESR),
trained for 800 epochs with the learning rate decaying to 1% of its start. The
best epoch is exported, so the long run cannot make the exported model worse. If
you change ``max_epochs``, set the model's ``gamma`` to ``0.01 ** (1 / max_epochs)``.

It uses ``batch_size`` 8 with ``accumulate_grad_batches`` 2 (an effective batch of
16, as usual) to halve GPU memory. Peak use is about 0.65 GB for Large and
0.85 GB for XL. If your GPU has room, ``batch_size`` 16 with ``accumulate_grad_batches`` 1 is about 2% faster.

Test on a simulated amp
-----------------------

A two-stage "virtual amp" was simulated at 768 kHz, so it is alias-free (ASR
about -155 dB). It was "recorded" at 48 kHz and at 96 kHz, and Large models were
trained on each with the same recipe (100 epochs):

==============================================  =============  =============
                                                48 kHz model   96 kHz model
==============================================  =============  =============
Validation ESR (audible band)                   0.00031        0.00030
Error, 16-21 kHz band                           -13.3 dB       -17.2 dB
Mean ASR, heard at 48 kHz                       -90 dB         -118 dB
Worst ASR (4 kHz tone, loud)                    -28.6 dB       -44.8 dB
==============================================  =============  =============

Accuracy is the same or slightly better, and aliasing on high notes is 16-27 dB
lower. The 96 kHz model's ASR here assumes an ideal resampler down to 48 kHz, which
the stock plugin does not have.

To reproduce this (the simulation needs about 5 GB of RAM; training takes about
40 minutes on a GTX 1650):

.. code-block:: console

   $ python experiments/run_ab.py --v3-input input.wav --epochs 100

Long memory (341 ms), an optional switch
----------------------------------------

The 85 ms window covers an amp's filters and the fast part of its dynamics.
Some gear reacts over hundreds of ms: power-supply sag, a compressor's release,
a transient designer's sustain. A model cannot know what happened before its
window, so after a loud passage it recovers too early.

``models/wavenet_96k_large_long.json`` is the switch for such gear. Each layer
array has two more dilated layers (1..4096), so the window is 32765 samples =
341 ms. Compared with ``wavenet_96k_large.json``:

* plugin CPU is 18% higher (about 6x a 48 kHz Standard NAM), with no added
  latency;
* training takes about 2.1x as long per epoch and about 2x the GPU memory. On
  a 4 GB GPU, use ``batch_size`` 4 with ``accumulate_grad_batches`` 4.

For gear without slow dynamics there is nothing for the longer window to learn,
so keep the 85 ms default there.

**Test.** The virtual amp above got a compressor after the tone stack (attack
5 ms, release 150 ms) and power-supply sag (attack 20 ms, recovery 250 ms).
Large models with each window were trained on it with the same recipe (100
epochs, one run each). The probe plays a loud chord for 0.4 s, then a quiet
tone, and measures how much quieter the tone is than with no chord (gain
reduction; mean of 3 tones x 2 chord levels):

==================================  ==========  ==============  ===============
                                    Gear        85 ms window    341 ms window
==================================  ==========  ==============  ===============
Validation ESR                                  0.0054          0.0030
Gain reduction, 0-85 ms after       -5.6 dB     -2.3 dB (41%)   -4.8 dB (86%)
Gain reduction, 85-341 ms after     -2.0 dB     0.0 dB (0%)     -0.6 dB (29%)
Gain reduction, 341-1200 ms after   -0.1 dB     0.0 dB          0.0 dB
==================================  ==========  ==============  ===============

The plot is in ``experiments/results/memory_probe.png``, and all the numbers
are in ``experiments/results/results_memory.json``.

* The long window has 44% less validation error, and 1.7-4.1 dB less in every
  frequency band.
* Right after the chord, the 85 ms model sees less and less of the chord, and
  it is back to full level by 85 ms. The 341 ms model follows most of the
  gear's gain reduction.
* After 85 ms the 85 ms model has forgotten the chord completely. The 341 ms
  model still keeps part of it, but it is back to full level by about 250 ms,
  while the gear takes about 600 ms. The slow tail is still a blurry copy, but
  a closer one.
* On the quiet tone long after the chord (341-1200 ms), the 341 ms model is
  slightly less accurate (ESR 0.0040 vs 0.0029).

To reproduce this (about 2 hours on a GTX 1650, with both models training at the
same time):

.. code-block:: console

   $ python experiments/run_memory.py --v3-input input.wav --epochs 100 --parallel
