// HaloTQ trellis quantization format primitives shared by host reference,
// loader, and gfx1151 HIP kernels.
//
// Layout: run-group-contiguous planar 16-bit trellis tiles
//   [expert][run = 0..out/256-1][g = 0..in/128-1][tin = 0..15][planes of 128 cols]
// where each 16-row tile x 128-col group has B = (v == 1 ? 2 * step_bits : step_bits)
// bytes per column stored as (B / 2) u16[128] planes + optional trailing u8[128] plane.
#ifndef HY4FLASH_HALOTQ_FORMAT_HPP_
#define HY4FLASH_HALOTQ_FORMAT_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace gufo::models::hy4_flash::halotq {

inline constexpr std::uint32_t kA0 = 0xB5297BU;
inline constexpr std::uint32_t kB0 = 0x2545F491U;
inline constexpr std::uint32_t kA1 = 0xF5A8B3U;
inline constexpr std::uint32_t kB1 = 0xE635B171U;

inline constexpr std::uint32_t kHadamardSize = 128;
inline constexpr float kInvSqrt128 = 0.08838834764831845F;
inline constexpr std::uint32_t kRunRows = 256;
inline constexpr std::uint32_t kTileRows = 16;

[[nodiscard]] constexpr bool ValidMode(int v, int step_bits) noexcept {
  return (v == 2 && step_bits >= 5 && step_bits <= 8) ||
         (v == 1 && step_bits >= 3 && step_bits <= 5);
}

[[nodiscard]] constexpr int BytesPerColTile(int v, int step_bits) noexcept {
  return (v == 1) ? (2 * step_bits) : step_bits;
}

[[nodiscard]] constexpr std::size_t ExpertCodeWords(int v, int step_bits,
                                                    std::uint32_t out,
                                                    std::uint32_t in) noexcept {
  const std::size_t b = static_cast<std::size_t>(BytesPerColTile(v, step_bits));
  return static_cast<std::size_t>(out / kRunRows) *
         (static_cast<std::size_t>(in) * 4 * b);
}

[[nodiscard]] inline std::int8_t HostCodebookQ(std::uint32_t state,
                                               std::uint32_t a,
                                               std::uint32_t b) noexcept {
  const std::uint32_t h = (state * a + b) & 0x3F3F3F3FU;
  return static_cast<std::int8_t>(
      static_cast<int>((h & 63U) + ((h >> 8) & 63U) + ((h >> 16) & 63U) +
                       ((h >> 24) & 63U)) -
      126);
}

inline void HostWht128InPlace(float* x) noexcept {
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += 2 * h) {
      for (int j = i; j < i + h; ++j) {
        const float a = x[j];
        const float b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

/// Decodes a single HaloTQ matrix [out][in] from run-group-contiguous codes
/// into signed int8 codebook values (before row scale multiplication).
inline void HostDecodeRunGroupInt8(const std::uint32_t* codes,
                                   std::uint32_t out, std::uint32_t in, int v,
                                   int step_bits, std::int8_t* dst) noexcept {
  const int b = BytesPerColTile(v, step_bits);
  const int steps = 16 / v;
  const std::uint32_t n_tiles = out / kTileRows;
  const int n_u16 = b / 2;
  const std::uint32_t mask = (1U << step_bits) - 1U;

  auto read_col = [&](std::uint32_t tile, std::uint32_t j, std::uint64_t& lo,
                      std::uint32_t& hi) {
    const std::uint32_t run = tile >> 4;
    const std::uint32_t tin = tile & 15U;
    const std::uint32_t g = j >> 7;
    const std::uint32_t jl = j & 127U;
    const auto* base = reinterpret_cast<const std::uint8_t*>(
        codes + static_cast<std::size_t>(run) *
                    (static_cast<std::size_t>(in) * 4 * b) +
        static_cast<std::size_t>(g) * (512 * b) +
        static_cast<std::size_t>(tin) * (32 * b));
    lo = 0;
    hi = 0;
    for (int p = 0; p < n_u16; ++p) {
      const std::uint32_t v16 =
          static_cast<std::uint32_t>(base[static_cast<std::size_t>(p) * 256 +
                                          jl * 2]) |
          (static_cast<std::uint32_t>(base[static_cast<std::size_t>(p) * 256 +
                                           jl * 2 + 1])
           << 8);
      if (p * 16 < 64) {
        lo |= static_cast<std::uint64_t>(v16) << (p * 16);
      } else {
        hi |= v16 << (p * 16 - 64);
      }
    }
    if (b & 1) {
      const std::uint32_t v8 =
          base[static_cast<std::size_t>(n_u16) * 256 + jl];
      const int bit = n_u16 * 16;
      if (bit < 64) {
        lo |= static_cast<std::uint64_t>(v8) << bit;
      } else {
        hi |= v8 << (bit - 64);
      }
    }
  };

  for (std::uint32_t t = 0; t < n_tiles; ++t) {
    const std::uint32_t prev = (t & ~15U) | ((t - 1U) & 15U);
    for (std::uint32_t j = 0; j < in; ++j) {
      std::uint64_t plo = 0;
      std::uint64_t clo = 0;
      std::uint32_t phi = 0;
      std::uint32_t chi = 0;
      read_col(prev, j, plo, phi);
      read_col(t, j, clo, chi);
      std::uint32_t s = static_cast<std::uint32_t>(plo & 0xFFFFU);
      for (int st_i = 0; st_i < steps; ++st_i) {
        const int bit = (steps - 1 - st_i) * step_bits;
        std::uint32_t sym = 0;
        if (bit + step_bits <= 64) {
          sym = static_cast<std::uint32_t>(clo >> bit) & mask;
        } else if (bit >= 64) {
          sym = (chi >> (bit - 64)) & mask;
        } else {
          sym = static_cast<std::uint32_t>(
                    (clo >> bit) |
                    (static_cast<std::uint64_t>(chi) << (64 - bit))) &
                mask;
        }
        s = ((s << step_bits) | sym) & 0xFFFFU;
        if (v == 1) {
          const std::size_t r = static_cast<std::size_t>(t) * 16 + st_i;
          dst[r * in + j] = HostCodebookQ(s, kA0, kB0);
        } else {
          const std::size_t r0 = static_cast<std::size_t>(t) * 16 + st_i * 2;
          dst[r0 * in + j] = HostCodebookQ(s, kA0, kB0);
          dst[(r0 + 1) * in + j] = HostCodebookQ(s, kA1, kB1);
        }
      }
    }
  }
}

}  // namespace gufo::models::hy4_flash::halotq

#endif  // HY4FLASH_HALOTQ_FORMAT_HPP_
