// Checks on the low-pass: response, pre-ringing, stability, continuity.
#include "LowPassFilter.h"
#include <cmath>
#include <cstdio>
#include <vector>

using nam_lowpass::ButterworthLowPass;

static double MagnitudeDb(const double sampleRate, const double cutoff, const int order, const double freq)
{
  ButterworthLowPass f;
  f.SetParams(sampleRate, cutoff, order);
  // Settle, then measure the amplitude of a steady sine.
  const size_t settle = static_cast<size_t>(sampleRate * 0.5);
  const size_t measure = static_cast<size_t>(sampleRate * 0.5);
  std::vector<double> buf(settle + measure);
  for (size_t i = 0; i < buf.size(); ++i)
    buf[i] = std::sin(2.0 * M_PI * freq * static_cast<double>(i) / sampleRate);
  double* ptr = buf.data();
  f.ProcessInPlace(&ptr, 1, buf.size());
  double peak = 0.0;
  for (size_t i = settle; i < buf.size(); ++i)
    peak = std::max(peak, std::fabs(buf[i]));
  return 20.0 * std::log10(peak < 1e-300 ? 1e-300 : peak);
}

int main()
{
  const double fs = 48000.0;
  int failures = 0;

  // 1. Magnitude response at 12 kHz, order 8.
  printf("Order 8, cutoff 12 kHz, 48 kHz host:\n");
  const double freqs[] = {100.0, 1000.0, 6000.0, 11000.0, 12000.0, 14000.0, 16000.0, 18000.0, 20000.0, 23000.0};
  for (double fr : freqs)
    printf("  %7.0f Hz  %8.2f dB\n", fr, MagnitudeDb(fs, 12000.0, 8, fr));

  // Passband must be flat and the cutoff must be -3 dB.
  const double dcGain = MagnitudeDb(fs, 12000.0, 8, 100.0);
  const double atCutoff = MagnitudeDb(fs, 12000.0, 8, 12000.0);
  if (std::fabs(dcGain) > 0.1)
  {
    printf("FAIL: passband gain %.3f dB, expected 0\n", dcGain);
    ++failures;
  }
  if (std::fabs(atCutoff + 3.0) > 0.5)
  {
    printf("FAIL: gain at cutoff %.3f dB, expected -3\n", atCutoff);
    ++failures;
  }

  // 2. Slope: an octave above the cutoff an 8th-order filter must be far down.
  const double octaveUp = MagnitudeDb(fs, 6000.0, 8, 12000.0); // 6 kHz cutoff, measured at 12 kHz
  printf("One octave above a 6 kHz cutoff: %.1f dB (8th order, ideal -48)\n", octaveUp);
  if (octaveUp > -40.0)
  {
    printf("FAIL: not steep enough\n");
    ++failures;
  }

  // 3. No pre-ringing: feed an impulse at index 1000 and prove the output is
  // exactly zero before it. This is the property the whole design is for.
  for (int order : {2, 4, 8, 12})
  {
    ButterworthLowPass f;
    f.SetParams(fs, 12000.0, order);
    std::vector<double> buf(4000, 0.0);
    const size_t impulseAt = 1000;
    buf[impulseAt] = 1.0;
    double* ptr = buf.data();
    f.ProcessInPlace(&ptr, 1, buf.size());
    double maxBefore = 0.0;
    for (size_t i = 0; i < impulseAt; ++i)
      maxBefore = std::max(maxBefore, std::fabs(buf[i]));
    // Post-ringing: how long until it decays below -60 dB of the peak.
    double peak = 0.0;
    for (size_t i = impulseAt; i < buf.size(); ++i)
      peak = std::max(peak, std::fabs(buf[i]));
    size_t decayed = impulseAt;
    for (size_t i = impulseAt; i < buf.size(); ++i)
      if (std::fabs(buf[i]) > peak * 1e-3)
        decayed = i;
    printf("Order %2d: max before impulse %.3e, post-ring to -60 dB %.2f ms\n", order, maxBefore,
           1000.0 * static_cast<double>(decayed - impulseAt) / fs);
    if (maxBefore != 0.0)
    {
      printf("FAIL: pre-ringing detected\n");
      ++failures;
    }
  }

  // 4. Stability at every host rate the plugin can see, cutoff above Nyquist
  // at the low rates so the clamp gets exercised.
  for (double rate : {44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0})
    for (double cutoff : {2000.0, 12000.0, 20000.0, 30000.0})
    {
      ButterworthLowPass f;
      const double used = f.SetParams(rate, cutoff, 12);
      std::vector<double> buf(static_cast<size_t>(rate));
      for (size_t i = 0; i < buf.size(); ++i)
        buf[i] = std::sin(2.0 * M_PI * 1000.0 * static_cast<double>(i) / rate);
      double* ptr = buf.data();
      f.ProcessInPlace(&ptr, 1, buf.size());
      double peak = 0.0;
      for (double v : buf)
        peak = std::max(peak, std::fabs(v));
      if (!(peak < 2.0) || !std::isfinite(peak))
      {
        printf("FAIL: unstable at %.0f Hz, cutoff %.0f (used %.0f), peak %g\n", rate, cutoff, used, peak);
        ++failures;
      }
    }
  printf("Stability across rates and cutoffs: checked\n");

  // 5. Clamp: asking for 30 kHz at 48 kHz must come back below Nyquist.
  {
    ButterworthLowPass f;
    const double used = f.SetParams(48000.0, 30000.0, 8);
    printf("Asked 30000 Hz at 48 kHz, got %.0f Hz\n", used);
    if (used >= 24000.0)
    {
      printf("FAIL: cutoff not clamped below Nyquist\n");
      ++failures;
    }
  }

  // 6. Block-size invariance: the result must not depend on how the host
  // chops the stream up.
  {
    std::vector<double> whole(10000), chopped(10000);
    for (size_t i = 0; i < whole.size(); ++i)
      whole[i] = chopped[i] = std::sin(2.0 * M_PI * 440.0 * static_cast<double>(i) / fs)
                             + 0.3 * std::sin(2.0 * M_PI * 15000.0 * static_cast<double>(i) / fs);
    ButterworthLowPass a, b;
    a.SetParams(fs, 12000.0, 8);
    b.SetParams(fs, 12000.0, 8);
    double* pw = whole.data();
    a.ProcessInPlace(&pw, 1, whole.size());
    size_t done = 0;
    const size_t blocks[] = {64, 1, 512, 3, 128};
    int bi = 0;
    while (done < chopped.size())
    {
      size_t n = std::min(blocks[bi++ % 5], chopped.size() - done);
      double* pc = chopped.data() + done;
      b.ProcessInPlace(&pc, 1, n);
      done += n;
    }
    double maxDiff = 0.0;
    for (size_t i = 0; i < whole.size(); ++i)
      maxDiff = std::max(maxDiff, std::fabs(whole[i] - chopped[i]));
    printf("Block-size invariance: max difference %.3e\n", maxDiff);
    if (maxDiff > 1e-12)
    {
      printf("FAIL: result depends on block size\n");
      ++failures;
    }
  }

  // 7. Two channels must not leak into each other.
  {
    ButterworthLowPass f;
    f.SetParams(fs, 12000.0, 8);
    std::vector<double> left(2000, 0.0), right(2000, 0.0);
    left[100] = 1.0; // Right stays silent.
    double* ptrs[] = {left.data(), right.data()};
    f.ProcessInPlace(ptrs, 2, left.size());
    double rightPeak = 0.0;
    for (double v : right)
      rightPeak = std::max(rightPeak, std::fabs(v));
    printf("Channel independence: silent channel peak %.3e\n", rightPeak);
    if (rightPeak != 0.0)
    {
      printf("FAIL: channels share state\n");
      ++failures;
    }
  }

  // 8. Moving the cutoff must not produce a click: compare the sample either
  // side of a parameter change on a steady low tone well inside the passband.
  {
    ButterworthLowPass f;
    f.SetParams(fs, 12000.0, 8);
    std::vector<double> buf(2000);
    for (size_t i = 0; i < buf.size(); ++i)
      buf[i] = std::sin(2.0 * M_PI * 200.0 * static_cast<double>(i) / fs);
    double* p1 = buf.data();
    f.ProcessInPlace(&p1, 1, 1000);
    f.SetParams(fs, 5000.0, 8); // Knob moves mid-stream.
    double* p2 = buf.data() + 1000;
    f.ProcessInPlace(&p2, 1, 1000);
    const double jump = std::fabs(buf[1000] - buf[999]);
    // A 200 Hz sine advances about 0.026 per sample at 48 kHz.
    printf("Cutoff change mid-stream: step at the boundary %.5f\n", jump);
    if (jump > 0.05)
    {
      printf("FAIL: parameter change clicks\n");
      ++failures;
    }
  }

  printf(failures == 0 ? "\nAll checks passed.\n" : "\n%d check(s) FAILED.\n", failures);
  return failures == 0 ? 0 : 1;
}
