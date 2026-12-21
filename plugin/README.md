# Plugin extras (parked, not wired into the plugin yet)

## LowPassFilter.h

An optional steep low-pass for the end of the NeuralAmpModeler chain, for
taking the fizz off without pre-ringing.

Minimum phase by construction: a cascade of Butterworth biquads is causal, so
nothing can leave the filter before it enters. A linear-phase FIR would ring
*before* the pick attack; this cannot.

Build and run the checks:

    g++ -O2 -std=c++17 -include algorithm -I. test_lowpass.cpp -o test_lowpass && ./test_lowpass

Measured here, order 8, 12 kHz, 48 kHz host: passband flat to -0.15 dB,
-3.01 dB at the cutoff, -39 dB at 16 kHz, -92 dB at 20 kHz. Pre-ringing is
exactly zero at orders 2 to 12. Post-ringing to -60 dB runs 0.17 ms at order 2
to 1.08 ms at order 12. Block-size invariant, channels independent, stable from
44.1 to 192 kHz, and a cutoff sweep glides instead of clicking.

**This is a tone control, not an aliasing fix.** Measured on
`amp_85ms_48k`, worst-case aliasing is -27.2 dB over the full band and -34.7 dB
counting only below 12 kHz. So a 12 kHz low-pass removes about 7.5 dB of the
worst aliasing, but cannot touch what already folded below 12 kHz. A 96 kHz
model reaches -44.8 dB while keeping the treble, which is the better answer.

**Never enabled when measuring.** Every number in the top-level README comes
from raw model output, with no filter in the path.

Still to do if it is ever wired in: two parameters (enable, cutoff), the call
after the DC blocker in `_ProcessBlock`, and a third column on the settings
page. None of that is written, and none of it can be compiled on Linux.
