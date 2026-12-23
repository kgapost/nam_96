#pragma once
// Minimal stand-in for iPlug2's constants header. ResamplingNAM.h includes it
// only for DEFAULT_BLOCK_SIZE, which ResamplingContainer uses as a default
// argument; ResamplingNAM always passes an explicit block size, so the value
// here never reaches the code under test.
namespace iplug
{
constexpr int DEFAULT_BLOCK_SIZE = 1024;
}
