// Isolate the plugin's resampler and measure its downsampling leg.
//
//   probe_in <host_rate> <model_rate> <tone_hz_at_model_rate> <out.f64>
//
// Sets up the same ResamplingContainer the plugin uses, then supplies an
// "encapsulated model" that ignores its input and emits a pure tone at the
// internal (model) rate. When that tone is above the host's Nyquist, a correct
// decimator would output silence. Whatever comes out is fold-back, and its
// level is the decimation filter's stopband attenuation.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#include "../iPlug2/IPlug/IPlugConstants.h"
namespace dsp { using iplug::DEFAULT_BLOCK_SIZE; }
#include "ResamplingContainer/ResamplingContainer.h"

int main(int argc, char** argv)
{
  if (argc != 5)
  {
    std::cerr << "usage: probe_in <host> <model> <tone_hz> <out.f64>\n";
    return 2;
  }
  const double hostRate = std::atof(argv[1]);
  const double modelRate = std::atof(argv[2]);
  const double toneHz = std::atof(argv[3]);
  const int block = 64;
  const int seconds = 2;
  const size_t n = static_cast<size_t>(seconds * hostRate);

  dsp::ResamplingContainer<double, 1, 12, 1> rc(modelRate);
  rc.Reset(hostRate, block);

  std::vector<double> seen;
  auto func = [&](double** in, double** out, int frames) {
    for (int i = 0; i < frames; ++i)
    {
      seen.push_back(in[0][i]);   // what the model actually receives
      out[0][i] = 0.0;
    }
  };

  std::vector<double> x(n, 0.0), y(n, 0.0);
  for (size_t i = 0; i < n; ++i)
    x[i] = std::sin(2.0 * iplug::PI * toneHz * static_cast<double>(i) / hostRate);
  for (size_t i = 0; i < n; i += static_cast<size_t>(block))
  {
    const int frames = static_cast<int>(std::min<size_t>(block, n - i));
    double* ip = x.data() + i;
    double* op = y.data() + i;
    double** ips = &ip;
    double** ops = &op;
    rc.ProcessBlock(ips, ops, frames, func);
  }
  std::ofstream out(argv[4], std::ios::binary);
  out.write(reinterpret_cast<const char*>(seen.data()), static_cast<std::streamsize>(seen.size() * sizeof(double)));
  return 0;
}
