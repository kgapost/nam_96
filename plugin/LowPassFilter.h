// LowPassFilter.h
//
// An optional steep low-pass for the end of the NeuralAmpModeler chain.
//
// Why minimum phase: a linear-phase FIR low-pass has a symmetric impulse
// response, so energy appears *before* the transient that caused it
// (pre-ringing), which is audible on a pick attack as a soft "pre-click".
// A cascade of biquads is causal and minimum phase, so nothing can come out
// before it goes in: there is no pre-ringing at all, by construction.
//
// The price is post-ringing and a frequency-dependent group delay near the
// cutoff, both of which grow with the order. Butterworth is chosen over
// Chebyshev/elliptic because its passband is maximally flat and its response
// monotonic, which keeps that ringing to the least a given steepness allows.
//
// Self-contained: plain doubles, no AudioDSPTools dependency, so it can be
// unit-tested away from the plugin.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace nam_lowpass
{
// Keep the cutoff this far below Nyquist. A bilinear-transformed biquad
// degenerates as its cutoff approaches Nyquist, so refuse to go there.
constexpr double kMaxCutoffFractionOfNyquist = 0.9;
constexpr double kMinCutoffHz = 200.0;
constexpr int kMinOrder = 2;
constexpr int kMaxOrder = 12;
constexpr int kDefaultOrder = 8;
// Swapping coefficients under a running filter steps the output, because the
// history in the delay line belongs to the old coefficients. So the cutoff
// glides to its target instead of jumping, recomputed every few samples.
constexpr double kGlideSeconds = 0.02;
constexpr size_t kGlideChunkSamples = 32;

// One biquad section's coefficients, already normalized by a0.
struct BiquadCoefficients
{
  double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
};

// One biquad section's history. Direct Form II transposed, double precision.
// State is kept apart from the coefficients on purpose: moving the cutoff then
// replaces the coefficients while the history carries on, so the audio stays
// continuous instead of clicking.
struct BiquadState
{
  double z1 = 0.0, z2 = 0.0;

  void Reset()
  {
    z1 = 0.0;
    z2 = 0.0;
  }

  inline double Process(const BiquadCoefficients& c, const double x)
  {
    const double y = c.b0 * x + z1;
    z1 = c.b1 * x - c.a1 * y + z2;
    z2 = c.b2 * x - c.a2 * y;
    return y;
  }
};

// A Butterworth low-pass of even order, as a cascade of order/2 biquads.
//
// Order 2 is 12 dB/octave, 4 is 24, 8 is 48, 12 is 72. Eight is a good
// default: steep enough that little survives an octave above the cutoff,
// gentle enough that the post-ringing stays short.
class ButterworthLowPass
{
public:
  // Safe to call per block; it only recomputes when something actually moved.
  // Returns the target cutoff, which may have been clamped against Nyquist.
  // The filter then glides to it over about kGlideSeconds.
  double SetParams(const double sampleRate, const double cutoffHz, const int order)
  {
    int clampedOrder = order < kMinOrder ? kMinOrder : (order > kMaxOrder ? kMaxOrder : order);
    clampedOrder += clampedOrder % 2; // Even orders only; biquads come in pairs.

    const double nyquist = 0.5 * sampleRate;
    double cutoff = cutoffHz;
    const double maxCutoff = kMaxCutoffFractionOfNyquist * nyquist;
    if (cutoff > maxCutoff)
      cutoff = maxCutoff;
    if (cutoff < kMinCutoffHz)
      cutoff = kMinCutoffHz;

    mTargetCutoffHz = cutoff;
    // The sample rate and the order cannot be glided: the first comes from the
    // host on a reset, the second changes the number of sections. Take both at
    // once and restart the glide from wherever the cutoff had got to.
    if (sampleRate != mSampleRate || clampedOrder != mOrder)
    {
      mSampleRate = sampleRate;
      mOrder = clampedOrder;
      mCoefficients.resize(static_cast<size_t>(clampedOrder / 2));
      if (mCutoffHz <= 0.0)
        mCutoffHz = cutoff; // First call: start where we were asked to.
      UpdateCoefficients();
    }
    return cutoff;
  }

  // Drop all history and land on the target at once, with no glide. Call on
  // transport reset or a sample-rate change, never mid-stream.
  void Reset()
  {
    for (auto& channel : mState)
      for (auto& section : channel)
        section.Reset();
    if (mTargetCutoffHz > 0.0)
    {
      mCutoffHz = mTargetCutoffHz;
      UpdateCoefficients();
    }
  }

  double GetCutoffHz() const { return mCutoffHz; }
  double GetTargetCutoffHz() const { return mTargetCutoffHz; }
  int GetOrder() const { return mOrder; }
  size_t GetNumSections() const { return mCoefficients.size(); }

  // Filters in place, with independent history per channel. The cutoff glides
  // toward its target across the block, so a knob sweep does not click.
  void ProcessInPlace(double** buffers, const size_t numChannels, const size_t numFrames)
  {
    if (mCoefficients.empty())
      return;
    PrepareState(numChannels);
    size_t done = 0;
    while (done < numFrames)
    {
      const size_t chunk = std::min(kGlideChunkSamples, numFrames - done);
      AdvanceGlide(chunk);
      ProcessChunk(buffers, numChannels, done, chunk);
      done += chunk;
    }
  }

private:
  // Step the cutoff toward the target, in log frequency so the steps stay
  // proportional, then rebuild the coefficients if it actually moved.
  void AdvanceGlide(const size_t chunkFrames)
  {
    if (mCutoffHz == mTargetCutoffHz || mTargetCutoffHz <= 0.0 || mSampleRate <= 0.0)
      return;
    const double tauSamples = kGlideSeconds * mSampleRate;
    const double alpha = 1.0 - std::exp(-static_cast<double>(chunkFrames) / tauSamples);
    const double logNow = std::log(mCutoffHz);
    const double logTarget = std::log(mTargetCutoffHz);
    double logNext = logNow + alpha * (logTarget - logNow);
    // Land exactly, rather than creeping forever within an epsilon.
    if (std::fabs(logTarget - logNext) < 1e-4)
      logNext = logTarget;
    mCutoffHz = std::exp(logNext);
    UpdateCoefficients();
  }

  void ProcessChunk(double** buffers, const size_t numChannels, const size_t offset, const size_t chunkFrames)
  {
    const size_t numSections = mCoefficients.size();
    for (size_t c = 0; c < numChannels; ++c)
    {
      std::vector<BiquadState>& sections = mState[c];
      double* buffer = buffers[c] + offset;
      for (size_t i = 0; i < chunkFrames; ++i)
      {
        double y = buffer[i];
        for (size_t s = 0; s < numSections; ++s)
          y = sections[s].Process(mCoefficients[s], y);
        // A NaN would otherwise sit in the history forever and jam the filter.
        if (!std::isfinite(y))
        {
          for (auto& section : sections)
            section.Reset();
          y = 0.0;
        }
        buffer[i] = y;
      }
    }
  }

  void UpdateCoefficients()
  {
    if (mCoefficients.empty() || mSampleRate <= 0.0)
      return;
    const double w0 = 2.0 * M_PI * mCutoffHz / mSampleRate;
    const double cosW0 = std::cos(w0);
    const double sinW0 = std::sin(w0);
    for (size_t s = 0; s < mCoefficients.size(); ++s)
    {
      // Butterworth pole Qs: the section nearest the cutoff has the highest Q.
      const double q = 1.0 / (2.0 * std::cos((2.0 * static_cast<double>(s) + 1.0) * M_PI / (2.0 * mOrder)));
      const double alpha = sinW0 / (2.0 * q);
      // Audio EQ Cookbook, low-pass.
      const double a0 = 1.0 + alpha;
      BiquadCoefficients& c = mCoefficients[s];
      c.b0 = 0.5 * (1.0 - cosW0) / a0;
      c.b1 = (1.0 - cosW0) / a0;
      c.b2 = c.b0;
      c.a1 = (-2.0 * cosW0) / a0;
      c.a2 = (1.0 - alpha) / a0;
    }
  }

  // Grow, never shrink, so a channel-count change cannot free memory on the
  // audio thread more than once.
  void PrepareState(const size_t numChannels)
  {
    if (mState.size() < numChannels)
      mState.resize(numChannels);
    for (auto& channel : mState)
      if (channel.size() < mCoefficients.size())
        channel.resize(mCoefficients.size());
  }

  std::vector<BiquadCoefficients> mCoefficients; // Shared by every channel.
  std::vector<std::vector<BiquadState>> mState; // One history per channel.
  double mSampleRate = 0.0;
  double mCutoffHz = 0.0; // Where the filter is right now.
  double mTargetCutoffHz = 0.0; // Where the knob says to go.
  int mOrder = 0;
};
}; // namespace nam_lowpass
