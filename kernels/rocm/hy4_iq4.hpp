// The non-linear 4-bit codebook of ggml's IQ4_NL and IQ4_XS blocks
// (kvalues_iq4nl in ggml-common.h), looked up four nibbles at a time.
#ifndef HY4_IQ4_HPP_
#define HY4_IQ4_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hy4_iq4 {

/// The 16 values plus 128, four to a word:
/// -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113.
constexpr std::uint32_t kBiased0 = 0x3F2D1801U;
constexpr std::uint32_t kBiased1 = 0x766A5D4FU;
constexpr std::uint32_t kBiased2 = 0xA6998D81U;
constexpr std::uint32_t kBiased3 = 0xF1D9C5B5U;

/// Four nibbles (one per byte of `n`, each below 16) to four bytes
/// value + 128: a byte permute per half of the codebook, then bit 3 selects.
__device__ __forceinline__ std::uint32_t Biased4(std::uint32_t n) {
  const std::uint32_t at = n & 0x07070707U;
  const std::uint32_t low = __builtin_amdgcn_perm(kBiased1, kBiased0, at);
  const std::uint32_t high = __builtin_amdgcn_perm(kBiased3, kBiased2, at);
  const std::uint32_t top = n & 0x08080808U;
  const std::uint32_t mask =
      (top << 5) - (top >> 3);  // 0xff where bit 3 is set
  return (high & mask) | (low & ~mask);
}

}  // namespace hy4_iq4

#endif  // HY4_IQ4_HPP_
