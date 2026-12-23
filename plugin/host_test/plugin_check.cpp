// Run audio through the NAM plugin's real signal path.
//
//   plugin_check <model.nam> <host_rate> <block_size> <in.f64> <out.f64>
//
// Loads the model exactly as the plugin does (nam::get_dsp), wraps it in the
// plugin's own ResamplingNAM at the given host rate, and pushes the input
// through in fixed blocks, as a DAW would. Input and output are raw float64,
// mono, at the host rate. Facts about the loaded model go to stderr as JSON so
// the caller can assert on them.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

#include "NAM/get_dsp.h"
#include "NAM/dsp.h"
#include "ResamplingNAM.h"

int main(int argc, char** argv)
{
  if (argc != 6)
  {
    std::cerr << "usage: plugin_check <model.nam> <host_rate> <block> <in.f64> <out.f64>\n";
    return 2;
  }
  const std::string modelPath = argv[1];
  const double hostRate = std::atof(argv[2]);
  const int block = std::atoi(argv[3]);

  std::unique_ptr<nam::DSP> model;
  try
  {
    model = nam::get_dsp(std::filesystem::path(modelPath));
  }
  catch (const std::exception& e)
  {
    std::cerr << "{\"loaded\": false, \"error\": \"" << e.what() << "\"}\n";
    return 1;
  }

  const double modelRate = model->GetExpectedSampleRate();
  const bool arbitrary = model->SupportsArbitrarySampleRate();
  const int encapsulatedPrewarm = model->GetPrewarmSamples();

  std::unique_ptr<ResamplingNAM> wrapped;
  try
  {
    wrapped = std::make_unique<ResamplingNAM>(std::move(model), hostRate);
  }
  catch (const std::exception& e)
  {
    std::cerr << "{\"loaded\": true, \"wrapped\": false, \"error\": \"" << e.what() << "\"}\n";
    return 1;
  }

  // Read the input
  std::ifstream in(argv[4], std::ios::binary);
  if (!in)
  {
    std::cerr << "{\"error\": \"cannot open input\"}\n";
    return 1;
  }
  in.seekg(0, std::ios::end);
  const std::streamsize bytes = in.tellg();
  in.seekg(0, std::ios::beg);
  const size_t n = static_cast<size_t>(bytes) / sizeof(double);
  std::vector<double> xs(n), ys(n, 0.0);
  if (!in.read(reinterpret_cast<char*>(xs.data()), static_cast<std::streamsize>(n * sizeof(double))))
  {
    std::cerr << "{\"error\": \"short read\"}\n";
    return 1;
  }

  // Report before processing, so a crash still leaves the facts behind.
  std::cerr << "{"
            << "\"loaded\": true, \"wrapped\": true, "
            << "\"model_rate\": " << modelRate << ", "
            << "\"host_rate\": " << hostRate << ", "
            << "\"supports_arbitrary_rate\": " << (arbitrary ? "true" : "false") << ", "
            << "\"encapsulated_rate_seen_by_plugin\": " << wrapped->GetEncapsulatedSampleRate() << ", "
            << "\"resampling\": " << (wrapped->GetEncapsulatedSampleRate() != hostRate ? "true" : "false") << ", "
            << "\"latency_samples\": " << wrapped->GetLatency() << ", "
            << "\"prewarm_samples_encapsulated\": " << encapsulatedPrewarm << ", "
            << "\"prewarm_samples_host\": " << wrapped->GetPrewarmSamples() << ", "
            << "\"block_size\": " << block << ", "
            << "\"frames\": " << n << "}\n";

  wrapped->Reset(hostRate, block);
  wrapped->prewarm();

  // Push it through in fixed blocks, the way a host does.
  for (size_t i = 0; i < n; i += static_cast<size_t>(block))
  {
    const int frames = static_cast<int>(std::min<size_t>(block, n - i));
    double* inPtr = xs.data() + i;
    double* outPtr = ys.data() + i;
    double** inPtrs = &inPtr;
    double** outPtrs = &outPtr;
    try
    {
      wrapped->process(inPtrs, outPtrs, frames);
    }
    catch (const std::exception& e)
    {
      std::cerr << "{\"process_error\": \"" << e.what() << "\", \"at_frame\": " << i << "}\n";
      return 1;
    }
  }

  std::ofstream out(argv[5], std::ios::binary);
  out.write(reinterpret_cast<const char*>(ys.data()), static_cast<std::streamsize>(n * sizeof(double)));
  return 0;
}
