// HaloTQ gfx1151 HIP kernels (v2 optimized):
//   - Wave32 DPP WHT128 + a8g128 activation quantizer (F32, F16, fused SwiGLU)
//   - M=1 dense GEMV + intra-workgroup Split-K=4 for low-N wide-K (wo)
//   - M=1..16 fused MoE gate+up+SwiGLU+WHT128 (9.6 waves/SIMD, 0 wave tail)
//     and 2-tile-per-wave MoE down (register-chained prev_w, 0 wave tail)
//   - M=2..16 wave-local LDS INT8 WMMA verify (0 cross-wave barriers, 0 spills)
//   - M>16 512-thread (16-wave) 128x256 dense & fused routed INT8 WMMA prefill
//     (100% decode utilization, register-cached B fragments, dynamic live tiles,
//     fused SwiGLU+WHT128 epilogue, coalesced float4 stores, 0 spills)
#include "halotq/rocm/halotq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace gufo::models::hy4_flash::halotq::rocm {
namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32x4 = __attribute__((__vector_size__(16))) int;
using i32x8 = __attribute__((__vector_size__(32))) int;

__device__ __forceinline__ u32 MadU24(u32 s, u32 a, u32 b) {
  u32 h;
  asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(h) : "v"(s), "v"(a), "v"(b));
  return h;
}

__device__ __forceinline__ int SuDot4(u32 h_u8, u32 x_i8, int acc) {
  return __builtin_amdgcn_sudot4(false, h_u8, true, x_i8, acc, false);
}

__device__ __forceinline__ int ByteSumCentered(u32 h) {
  return __builtin_amdgcn_sudot4(false, h & 0x3F3F3F3FU, false, 0x01010101U,
                                 -126, false);
}

__device__ __forceinline__ float Silu(float x) {
  return x / (1.0F + __builtin_amdgcn_exp2f(0x1.715476p+0f * -x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0F / (1.0F + __builtin_amdgcn_exp2f(0x1.715476p+0f * -x));
}

// =============================================================================
// 1. Wave32 DPP WHT128 + a8g128 Quantizer (0 LDS, 0 barriers, 0 spills)
// =============================================================================
__device__ __forceinline__ void Wht128WaveQuant(float v[4], u32* out_q,
                                                float* out_scale) {
  const int lane = threadIdx.x & 31;
  {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = a0 + a1;
    v[1] = a0 - a1;
    v[2] = a2 + a3;
    v[3] = a2 - a3;
  }
  {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = a0 + a2;
    v[2] = a0 - a2;
    v[1] = a1 + a3;
    v[3] = a1 - a3;
  }
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool neg = (lane & mask) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float partner = __shfl_xor(v[j], mask);
      v[j] = neg ? (partner - v[j]) : (v[j] + partner);
    }
  }

  float amax = 0.0F;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] *= kInvSqrt128;
    amax = fmaxf(amax, fabsf(v[j]));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, mask));
  }

  const float scale = (amax > 0.0F) ? (amax * (1.0F / 127.0F)) : 0.0F;
  const float inv = (amax > 0.0F) ? (127.0F / amax) : 0.0F;
  u32 packed = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int qi = max(-127, min(127, __float2int_rn(v[j] * inv)));
    packed |= (static_cast<u32>(qi) & 0xFFU) << (j * 8);
  }
  out_q[lane] = packed;
  if (lane == 0) *out_scale = scale;
}

__global__ void Wht128QuantA8F32Kernel(const float* __restrict__ x,
                                       u32* __restrict__ q,
                                       float* __restrict__ xs, int rows,
                                       int K) {
  const int n_groups = K >> 7;
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= rows * n_groups) return;
  const int row = wg / n_groups;
  const int g = wg - row * n_groups;
  const float4 f4 = *reinterpret_cast<const float4*>(
      x + static_cast<std::size_t>(row) * K + (g << 7) + (lane << 2));
  float v[4] = {f4.x, f4.y, f4.z, f4.w};
  Wht128WaveQuant(v, q + static_cast<std::size_t>(row) * (K >> 2) + (g << 5),
                  xs + static_cast<std::size_t>(row) * n_groups + g);
}

__global__ void Wht128QuantA8F16Kernel(const __half* __restrict__ x,
                                       u32* __restrict__ q,
                                       float* __restrict__ xs, int rows,
                                       int K) {
  const int n_groups = K >> 7;
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= rows * n_groups) return;
  const int row = wg / n_groups;
  const int g = wg - row * n_groups;
  const uint2 raw = *reinterpret_cast<const uint2*>(
      x + static_cast<std::size_t>(row) * K + (g << 7) + (lane << 2));
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  float v[4] = {p0.x, p0.y, p1.x, p1.y};
  Wht128WaveQuant(v, q + static_cast<std::size_t>(row) * (K >> 2) + (g << 5),
                  xs + static_cast<std::size_t>(row) * n_groups + g);
}

__global__ void SwigluWht128QuantA8Kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          const float* __restrict__ route_w,
                                          float limit, u32* __restrict__ q,
                                          float* __restrict__ xs, int rows,
                                          int K) {
  const int n_groups = K >> 7;
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= rows * n_groups) return;
  const int row = wg / n_groups;
  const int g = wg - row * n_groups;
  const float rw = route_w ? route_w[row] : 1.0F;
  const std::size_t off =
      static_cast<std::size_t>(row) * K + (g << 7) + (lane << 2);
  const float4 g4 = *reinterpret_cast<const float4*>(gate + off);
  const float4 u4 = *reinterpret_cast<const float4*>(up + off);
  auto act = [&](float gv, float uv) -> float {
    if (limit > 0.0F) {
      gv = fminf(gv, limit);
      uv = fminf(fmaxf(uv, -limit), limit);
    }
    return Silu(gv) * uv * rw;
  };
  float v[4] = {act(g4.x, u4.x), act(g4.y, u4.y), act(g4.z, u4.z),
                act(g4.w, u4.w)};
  Wht128WaveQuant(v, q + static_cast<std::size_t>(row) * (K >> 2) + (g << 5),
                  xs + static_cast<std::size_t>(row) * n_groups + g);
}

// =============================================================================
// 2. Run-Group-Contiguous Bit Loader & State Extractor
// =============================================================================
template <int B>
__device__ __forceinline__ uint2 LoadColBitsGroupWithPrev(
    const u32* __restrict__ p_grp, uint2 old, int lane, u64& lo0, u32& hi0,
    u64& lo1, u32& hi1, u64& lo2, u32& hi2, u64& lo3, u32& hi3) {
  const u32 prev_w[2] = {old.x, old.y};
  constexpr int n_u16 = B / 2;
  u32 pl[n_u16][2];
#pragma unroll
  for (int p = 0; p < n_u16; ++p) {
    const uint2 z =
        *reinterpret_cast<const uint2*>(p_grp + p * 64 + (lane << 1));
    pl[p][0] = z.x;
    pl[p][1] = z.y;
  }
  u32 odd_b = 0;
  if constexpr (B & 1) {
    odd_b = p_grp[n_u16 * 64 + lane];
  }

  auto build = [&](int j, u64& lo, u32& hi) {
    const int sh = (j & 1) * 16;
    const int w = j >> 1;
    lo = 0;
    hi = 0;
#pragma unroll
    for (int p = 0; p < n_u16; ++p) {
      const u32 v16 = (pl[p][w] >> sh) & 0xFFFFU;
      const int bit = p * 16;
      if (bit < 64) {
        lo |= static_cast<u64>(v16) << bit;
      } else {
        hi |= v16 << (bit - 64);
      }
    }
    if constexpr (B & 1) {
      const u32 v8 = (odd_b >> (j * 8)) & 0xFFU;
      constexpr int bit = n_u16 * 16;
      if constexpr (bit < 64) {
        lo |= static_cast<u64>(v8) << bit;
      } else {
        hi |= v8 << (bit - 64);
      }
    }
    const u32 pv = (prev_w[w] >> sh) & 0xFFFFU;
    constexpr int pbit = B * 8;
    if constexpr (pbit <= 48) {
      lo |= static_cast<u64>(pv) << pbit;
    } else if constexpr (pbit == 56) {
      lo |= static_cast<u64>(pv & 0xFFU) << 56;
      hi |= (pv >> 8);
    } else if constexpr (pbit == 64) {
      hi |= pv;
    } else if constexpr (pbit == 80) {
      hi |= pv << 16;
    }
  };
  build(0, lo0, hi0);
  build(1, lo1, hi1);
  build(2, lo2, hi2);
  build(3, lo3, hi3);
  return make_uint2(pl[0][0], pl[0][1]);
}

template <int B>
__device__ __forceinline__ uint2 LoadColBitsGroup(
    const u32* __restrict__ p_grp, const u32* __restrict__ p_prev_grp, int lane,
    u64& lo0, u32& hi0, u64& lo1, u32& hi1, u64& lo2, u32& hi2, u64& lo3,
    u32& hi3) {
  const uint2 old = *reinterpret_cast<const uint2*>(p_prev_grp + (lane << 1));
  return LoadColBitsGroupWithPrev<B>(p_grp, old, lane, lo0, hi0, lo1, hi1, lo2,
                                     hi2, lo3, hi3);
}

__device__ __forceinline__ u32 ExtractState16(u64 lo, u32 hi, int bit_pos) {
  if (bit_pos + 16 <= 64) {
    return static_cast<u32>(lo >> bit_pos) & 0xFFFFU;
  }
  if (bit_pos >= 64) {
    return (hi >> (bit_pos - 64)) & 0xFFFFU;
  }
  return static_cast<u32>((lo >> bit_pos) |
                          (static_cast<u64>(hi) << (64 - bit_pos))) &
         0xFFFFU;
}

__device__ __forceinline__ u32 AlignBitR(u32 lo, u32 hi, int shift) {
  u32 res;
  asm("v_alignbit_b32 %0, %1, %2, %3"
      : "=v"(res)
      : "v"(hi), "v"(lo), "n"(shift));
  return res;
}

template <int BitPos>
__device__ __forceinline__ u32 ExtractState3W(u32 d0, u32 d1, u32 d2) {
  if constexpr (BitPos == 0) {
    return d0 & 0xFFFFU;
  } else if constexpr (BitPos < 16) {
    return (d0 >> BitPos) & 0xFFFFU;
  } else if constexpr (BitPos == 16) {
    return d0 >> 16;
  } else if constexpr (BitPos < 32) {
    return AlignBitR(d0, d1, BitPos) & 0xFFFFU;
  } else if constexpr (BitPos == 32) {
    return d1 & 0xFFFFU;
  } else if constexpr (BitPos < 48) {
    return (d1 >> (BitPos - 32)) & 0xFFFFU;
  } else if constexpr (BitPos == 48) {
    return d1 >> 16;
  } else if constexpr (BitPos < 64) {
    return AlignBitR(d1, d2, BitPos - 32) & 0xFFFFU;
  } else if constexpr (BitPos == 64) {
    return d2 & 0xFFFFU;
  } else {
    return (d2 >> (BitPos - 64)) & 0xFFFFU;
  }
}

__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

template <int B>
struct RawTile {
  uint2 old;
  uint2 pl[B / 2];
  u32 odd_b;
};

template <int B>
__device__ __forceinline__ RawTile<B> LoadRawTile(const u32* __restrict__ p_rg,
                                                  int tin, int lane) {
  const int pin = (tin - 1) & 15;
  const u32* p_grp = p_rg + static_cast<std::size_t>(tin) * (32 * B);
  const u32* p_prev = p_rg + static_cast<std::size_t>(pin) * (32 * B);
  RawTile<B> r;
  r.old = *reinterpret_cast<const uint2*>(p_prev + (lane << 1));
#pragma unroll
  for (int p = 0; p < B / 2; ++p) {
    r.pl[p] = *reinterpret_cast<const uint2*>(p_grp + p * 64 + (lane << 1));
  }
  if constexpr (B & 1) {
    r.odd_b = p_grp[(B / 2) * 64 + lane];
  } else {
    r.odd_b = 0;
  }
  return r;
}

template <int V, int StepBits>
__device__ __forceinline__ void DecodeRawTileToLds(
    const RawTile<(V == 1) ? (2 * StepBits) : StepBits>& r, int lane,
    u32* __restrict__ lds_tile) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  constexpr int Steps = 16 / V;
  if constexpr (V == 1 && StepBits == 5) {
    const u32 d0[4] = {(r.pl[0].x & 0xFFFFU) | (r.pl[1].x << 16),
                       (r.pl[0].x >> 16) | (r.pl[1].x & 0xFFFF0000U),
                       (r.pl[0].y & 0xFFFFU) | (r.pl[1].y << 16),
                       (r.pl[0].y >> 16) | (r.pl[1].y & 0xFFFF0000U)};
    const u32 d1[4] = {(r.pl[2].x & 0xFFFFU) | (r.pl[3].x << 16),
                       (r.pl[2].x >> 16) | (r.pl[3].x & 0xFFFF0000U),
                       (r.pl[2].y & 0xFFFFU) | (r.pl[3].y << 16),
                       (r.pl[2].y >> 16) | (r.pl[3].y & 0xFFFF0000U)};
    const u32 d2[4] = {(r.pl[4].x & 0xFFFFU) | (r.old.x << 16),
                       (r.pl[4].x >> 16) | (r.old.x & 0xFFFF0000U),
                       (r.pl[4].y & 0xFFFFU) | (r.old.y << 16),
                       (r.pl[4].y >> 16) | (r.old.y & 0xFFFF0000U)};
    auto emit_row = [&]<int StIdx>() {
      constexpr int bp = (15 - StIdx) * 5;
      const u32 s0 = ExtractState3W<bp>(d0[0], d1[0], d2[0]);
      const u32 s1 = ExtractState3W<bp>(d0[1], d1[1], d2[1]);
      const u32 s2 = ExtractState3W<bp>(d0[2], d1[2], d2[2]);
      const u32 s3 = ExtractState3W<bp>(d0[3], d1[3], d2[3]);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 p01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 p23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[StIdx * 33 + lane] =
          __builtin_amdgcn_perm(p23, p01, 0x05040100U);
    };
    emit_row.template operator()<0>();
    emit_row.template operator()<1>();
    emit_row.template operator()<2>();
    emit_row.template operator()<3>();
    emit_row.template operator()<4>();
    emit_row.template operator()<5>();
    emit_row.template operator()<6>();
    emit_row.template operator()<7>();
    emit_row.template operator()<8>();
    emit_row.template operator()<9>();
    emit_row.template operator()<10>();
    emit_row.template operator()<11>();
    emit_row.template operator()<12>();
    emit_row.template operator()<13>();
    emit_row.template operator()<14>();
    emit_row.template operator()<15>();
    return;
  }
  if constexpr (V == 2 && StepBits == 8) {
    const u32 d0[4] = {(r.pl[0].x & 0xFFFFU) | (r.pl[1].x << 16),
                       (r.pl[0].x >> 16) | (r.pl[1].x & 0xFFFF0000U),
                       (r.pl[0].y & 0xFFFFU) | (r.pl[1].y << 16),
                       (r.pl[0].y >> 16) | (r.pl[1].y & 0xFFFF0000U)};
    const u32 d1[4] = {(r.pl[2].x & 0xFFFFU) | (r.pl[3].x << 16),
                       (r.pl[2].x >> 16) | (r.pl[3].x & 0xFFFF0000U),
                       (r.pl[2].y & 0xFFFFU) | (r.pl[3].y << 16),
                       (r.pl[2].y >> 16) | (r.pl[3].y & 0xFFFF0000U)};
    const u32 d2[4] = {r.old.x & 0xFFFFU, r.old.x >> 16, r.old.y & 0xFFFFU,
                       r.old.y >> 16};
    auto state_at = [&](int j, int st_i) -> u32 {
      switch (st_i) {
        case 0:
          return __builtin_amdgcn_alignbyte(d2[j], d1[j], 3) & 0xFFFFU;
        case 1:
          return d1[j] >> 16;
        case 2:
          return (d1[j] >> 8) & 0xFFFFU;
        case 3:
          return d1[j] & 0xFFFFU;
        case 4:
          return __builtin_amdgcn_alignbyte(d1[j], d0[j], 3) & 0xFFFFU;
        case 5:
          return d0[j] >> 16;
        case 6:
          return (d0[j] >> 8) & 0xFFFFU;
        default:
          return d0[j] & 0xFFFFU;
      }
    };
#pragma unroll
    for (int st_i = 0; st_i < 8; ++st_i) {
      const u32 s0 = state_at(0, st_i);
      const u32 s1 = state_at(1, st_i);
      const u32 s2 = state_at(2, st_i);
      const u32 s3 = state_at(3, st_i);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 pa01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 pa23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[(st_i * 2) * 33 + lane] =
          __builtin_amdgcn_perm(pa23, pa01, 0x05040100U);

      const u32 b0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA1, kB1)));
      const u32 b1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA1, kB1)));
      const u32 b2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA1, kB1)));
      const u32 b3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA1, kB1)));
      const u32 pb01 = __builtin_amdgcn_perm(b1, b0, 0x00000400U);
      const u32 pb23 = __builtin_amdgcn_perm(b3, b2, 0x00000400U);
      lds_tile[(st_i * 2 + 1) * 33 + lane] =
          __builtin_amdgcn_perm(pb23, pb01, 0x05040100U);
    }
    return;
  }

  constexpr int n_u16 = B / 2;
  const u32 prev_w[2] = {r.old.x, r.old.y};
  u64 lo[4];
  u32 hi[4];
  auto build = [&](int j, u64& lo_j, u32& hi_j) {
    const int sh = (j & 1) * 16;
    const int w = j >> 1;
    lo_j = 0;
    hi_j = 0;
#pragma unroll
    for (int p = 0; p < n_u16; ++p) {
      const u32 pw = (w == 0) ? r.pl[p].x : r.pl[p].y;
      const u32 v16 = (pw >> sh) & 0xFFFFU;
      const int bit = p * 16;
      if (bit < 64) {
        lo_j |= static_cast<u64>(v16) << bit;
      } else {
        hi_j |= v16 << (bit - 64);
      }
    }
    if constexpr (B & 1) {
      const u32 v8 = (r.odd_b >> (j * 8)) & 0xFFU;
      constexpr int bit = n_u16 * 16;
      if constexpr (bit < 64) {
        lo_j |= static_cast<u64>(v8) << bit;
      } else {
        hi_j |= v8 << (bit - 64);
      }
    }
    const u32 pv = (prev_w[w] >> sh) & 0xFFFFU;
    constexpr int pbit = B * 8;
    if constexpr (pbit <= 48) {
      lo_j |= static_cast<u64>(pv) << pbit;
    } else if constexpr (pbit == 56) {
      lo_j |= static_cast<u64>(pv & 0xFFU) << 56;
      hi_j |= (pv >> 8);
    } else if constexpr (pbit == 64) {
      hi_j |= pv;
    } else if constexpr (pbit == 80) {
      hi_j |= pv << 16;
    }
  };
  build(0, lo[0], hi[0]);
  build(1, lo[1], hi[1]);
  build(2, lo[2], hi[2]);
  build(3, lo[3], hi[3]);

#pragma unroll
  for (int st_i = 0; st_i < Steps; ++st_i) {
    const int bp = (Steps - 1 - st_i) * StepBits;
    const u32 s0 = ExtractState16(lo[0], hi[0], bp);
    const u32 s1 = ExtractState16(lo[1], hi[1], bp);
    const u32 s2 = ExtractState16(lo[2], hi[2], bp);
    const u32 s3 = ExtractState16(lo[3], hi[3], bp);
    if constexpr (V == 1) {
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 p01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 p23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[st_i * 33 + lane] = __builtin_amdgcn_perm(p23, p01, 0x05040100U);
    } else {
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 pa01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 pa23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[(st_i * 2) * 33 + lane] =
          __builtin_amdgcn_perm(pa23, pa01, 0x05040100U);

      const u32 b0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA1, kB1)));
      const u32 b1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA1, kB1)));
      const u32 b2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA1, kB1)));
      const u32 b3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA1, kB1)));
      const u32 pb01 = __builtin_amdgcn_perm(b1, b0, 0x00000400U);
      const u32 pb23 = __builtin_amdgcn_perm(b3, b2, 0x00000400U);
      lds_tile[(st_i * 2 + 1) * 33 + lane] =
          __builtin_amdgcn_perm(pb23, pb01, 0x05040100U);
    }
  }
}

template <int V, int StepBits>
__device__ __forceinline__ void DecodeTileToLds(const u32* __restrict__ p_rg,
                                                int tin, int lane,
                                                u32* __restrict__ lds_tile) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  DecodeRawTileToLds<V, StepBits>(LoadRawTile<B>(p_rg, tin, lane), lane,
                                  lds_tile);
}

__device__ __forceinline__ uint2 LoadAndAccum1D5WithPrev(
    const u32* __restrict__ p_grp, uint2 old, int lane, u32 a, int corr,
    float sc, float sum[16]) {
  const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
  const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
  const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
  const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
  const uint2 p4 = *reinterpret_cast<const uint2*>(p_grp + 256 + (lane << 1));
  const u32 d0[4] = {(p0.x & 0xFFFFU) | (p1.x << 16),
                     (p0.x >> 16) | (p1.x & 0xFFFF0000U),
                     (p0.y & 0xFFFFU) | (p1.y << 16),
                     (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
  const u32 d1[4] = {(p2.x & 0xFFFFU) | (p3.x << 16),
                     (p2.x >> 16) | (p3.x & 0xFFFF0000U),
                     (p2.y & 0xFFFFU) | (p3.y << 16),
                     (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
  const u32 d2[4] = {(p4.x & 0xFFFFU) | (old.x << 16),
                     (p4.x >> 16) | (old.x & 0xFFFF0000U),
                     (p4.y & 0xFFFFU) | (old.y << 16),
                     (p4.y >> 16) | (old.y & 0xFFFF0000U)};
  int acc[16] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 ax = ((a >> (8 * j)) & 0xFFU) * 0x01010101U;
    auto step = [&]<int StIdx>() {
      constexpr int bp = (15 - StIdx) * 5;
      const u32 s = ExtractState3W<bp>(d0[j], d1[j], d2[j]);
      acc[StIdx] = SuDot4(MadU24(s, kA0, kB0) & 0x3F3F3F3FU, ax, acc[StIdx]);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
    step.template operator()<4>();
    step.template operator()<5>();
    step.template operator()<6>();
    step.template operator()<7>();
    step.template operator()<8>();
    step.template operator()<9>();
    step.template operator()<10>();
    step.template operator()<11>();
    step.template operator()<12>();
    step.template operator()<13>();
    step.template operator()<14>();
    step.template operator()<15>();
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    sum[i] = __builtin_fmaf(static_cast<float>(acc[i] - corr), sc, sum[i]);
  }
  return p0;
}

__device__ __forceinline__ uint2 LoadAndAccumB8WithPrev(
    const u32* __restrict__ p_grp, uint2 old, int lane, u32 a, int corr,
    float sc, float sum[16]) {
  const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
  const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
  const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
  const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
  const u32 d0[4] = {(p0.x & 0xFFFFU) | (p1.x << 16),
                     (p0.x >> 16) | (p1.x & 0xFFFF0000U),
                     (p0.y & 0xFFFFU) | (p1.y << 16),
                     (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
  const u32 d1[4] = {(p2.x & 0xFFFFU) | (p3.x << 16),
                     (p2.x >> 16) | (p3.x & 0xFFFF0000U),
                     (p2.y & 0xFFFFU) | (p3.y << 16),
                     (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
  const u32 d2[4] = {old.x & 0xFFFFU, old.x >> 16, old.y & 0xFFFFU,
                     old.y >> 16};
  int acc[16] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 ax = ((a >> (8 * j)) & 0xFFU) * 0x01010101U;
    const u32 s[8] = {
        __builtin_amdgcn_alignbyte(d2[j], d1[j], 3) & 0xFFFFU,
        d1[j] >> 16,
        (d1[j] >> 8) & 0xFFFFU,
        d1[j] & 0xFFFFU,
        __builtin_amdgcn_alignbyte(d1[j], d0[j], 3) & 0xFFFFU,
        d0[j] >> 16,
        (d0[j] >> 8) & 0xFFFFU,
        d0[j] & 0xFFFFU,
    };
#pragma unroll
    for (int st_i = 0; st_i < 8; ++st_i) {
      acc[st_i * 2] =
          SuDot4(MadU24(s[st_i], kA0, kB0) & 0x3F3F3F3FU, ax, acc[st_i * 2]);
      acc[st_i * 2 + 1] = SuDot4(MadU24(s[st_i], kA1, kB1) & 0x3F3F3F3FU, ax,
                                 acc[st_i * 2 + 1]);
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    sum[i] = __builtin_fmaf(static_cast<float>(acc[i] - corr), sc, sum[i]);
  }
  return p0;
}

template <int V, int StepBits>
__device__ __forceinline__ void AccumTileGemv(const u64 lo[4], const u32 hi[4],
                                              u32 a, int corr, float sc,
                                              float sum[16]) {
  constexpr int Steps = 16 / V;
  int acc[16] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 ax = ((a >> (8 * j)) & 0xFFU) * 0x01010101U;
    const u64 lj = lo[j];
    const u32 hj = hi[j];
#pragma unroll
    for (int st_i = 0; st_i < Steps; ++st_i) {
      const u32 state = ExtractState16(lj, hj, (Steps - 1 - st_i) * StepBits);
      if constexpr (V == 1) {
        acc[st_i] =
            SuDot4(MadU24(state, kA0, kB0) & 0x3F3F3F3FU, ax, acc[st_i]);
      } else {
        acc[st_i * 2] =
            SuDot4(MadU24(state, kA0, kB0) & 0x3F3F3F3FU, ax, acc[st_i * 2]);
        acc[st_i * 2 + 1] = SuDot4(MadU24(state, kA1, kB1) & 0x3F3F3F3FU, ax,
                                   acc[st_i * 2 + 1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    sum[i] = __builtin_fmaf(static_cast<float>(acc[i] - corr), sc, sum[i]);
  }
}

// =============================================================================
// 3. M=1 Dense GEMV (standard + intra-workgroup Split-K=4 for low-N wide-K)
// =============================================================================
template <int V, int StepBits>
__global__ void HaloTqGemvM1Kernel(const u32* __restrict__ w,
                                   const float* __restrict__ ws,
                                   const u32* __restrict__ x,
                                   const float* __restrict__ xs,
                                   float* __restrict__ y_f32,
                                   __half* __restrict__ y_f16,
                                   float* __restrict__ gate_y,
                                   const float* __restrict__ add, int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int run = t >> 4;
  const int tin = t & 15;
  const int pin = (tin - 1) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);

  float sum[16] = {};
#pragma unroll 1
  for (int g = 0; g < (K >> 7); ++g) {
    const int col = (g << 7) + (lane << 2);
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[col >> 2];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    if constexpr (V == 1 && StepBits == 5) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin) * (32 * 10) + (lane << 1));
      LoadAndAccum1D5WithPrev(p_rg + static_cast<std::size_t>(tin) * (32 * 10),
                              old0, lane, a, corr, xs[g], sum);
    } else if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin) * (32 * 8) + (lane << 1));
      LoadAndAccumB8WithPrev(p_rg + static_cast<std::size_t>(tin) * (32 * 8),
                             old0, lane, a, corr, xs[g], sum);
    } else {
      u64 lo[4];
      u32 hi[4];
      LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                          p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3],
                          hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, xs[g], sum);
    }
  }

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    for (int step = 16; step > 0; step >>= 1) sum[i] += __shfl_xor(sum[i], step);
    if (lane == 0) {
      const std::size_t idx = static_cast<std::size_t>(t) * 16 + i;
      float val = sum[i] * ws[idx];
      if (gate_y) {
        gate_y[idx] *= Sigmoid(val);
      } else {
        if (add) val += add[idx];
        if (y_f32) y_f32[idx] = val;
        if (y_f16) y_f16[idx] = __float2half_rn(val);
      }
    }
  }
}

// Intra-workgroup Split-K=8 2-tile-per-wave M=1 GEMV for low-N wide-K dense
// matrices (e.g., wo 3072x16384: 96 blocks x 8 waves = 768 waves = 9.6
// waves/SIMD, 1 KiB LDS, register-chained prev_w halves p_prev_grp loads!).
template <int V, int StepBits, int S>
__global__ void __launch_bounds__(S * 32)
    HaloTqGemvM1SplitKKernel(const u32* __restrict__ w,
                             const float* __restrict__ ws,
                             const u32* __restrict__ x,
                             const float* __restrict__ xs,
                             float* __restrict__ y_f32,
                             __half* __restrict__ y_f16,
                             float* __restrict__ gate_y,
                             const float* __restrict__ add, int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  __shared__ float partial[S][32];

  const int pair = static_cast<int>(blockIdx.x);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int run = pair >> 3;
  const int tin0 = (pair & 7) * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);

  const int ng = K >> 7;
  const int chunk = (ng + S - 1) / S;
  const int g0 = wave * chunk;
  const int g1 = min(ng, g0 + chunk);
  float sum0[16] = {};
  float sum1[16] = {};
#pragma unroll 1
  for (int g = g0; g < g1; ++g) {
    const int col = (g << 7) + (lane << 2);
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[col >> 2];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    const float sc = xs[g];
    if constexpr (V == 1 && StepBits == 5) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 10) + (lane << 1));
      const uint2 next_prev = LoadAndAccum1D5WithPrev(
          p_rg + static_cast<std::size_t>(tin0) * (32 * 10), old0, lane, a,
          corr, sc, sum0);
      LoadAndAccum1D5WithPrev(p_rg + static_cast<std::size_t>(tin1) * (32 * 10),
                              next_prev, lane, a, corr, sc, sum1);
    } else if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 8) + (lane << 1));
      const uint2 next_prev = LoadAndAccumB8WithPrev(
          p_rg + static_cast<std::size_t>(tin0) * (32 * 8), old0, lane, a, corr,
          sc, sum0);
      LoadAndAccumB8WithPrev(p_rg + static_cast<std::size_t>(tin1) * (32 * 8),
                             next_prev, lane, a, corr, sc, sum1);
    } else {
      u64 lo[4];
      u32 hi[4];
      const uint2 next_prev = LoadColBitsGroup<B>(
          p_rg + static_cast<std::size_t>(tin0) * (32 * B),
          p_rg + static_cast<std::size_t>(pin0) * (32 * B), lane, lo[0], hi[0],
          lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, sc, sum0);
      LoadColBitsGroupWithPrev<B>(
          p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, sc, sum1);
    }
  }

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    for (int step = 16; step > 0; step >>= 1) {
      sum0[i] += __shfl_xor(sum0[i], step);
      sum1[i] += __shfl_xor(sum1[i], step);
    }
    if (lane == 0) {
      partial[wave][i] = sum0[i];
      partial[wave][16 + i] = sum1[i];
    }
  }
  __syncthreads();

  if (wave == 0) {
    float tot = 0.0F;
#pragma unroll
    for (int s = 0; s < S; ++s) tot += partial[s][lane];
    const std::size_t idx = static_cast<std::size_t>(pair) * 32 + lane;
    float val = tot * ws[idx];
    if (gate_y) {
      gate_y[idx] *= Sigmoid(val);
    } else {
      if (add) val += add[idx];
      if (y_f32) y_f32[idx] = val;
      if (y_f16) y_f16[idx] = __float2half_rn(val);
    }
  }
}

// =============================================================================
// 4. M=1..16 Wave-Local LDS INT8 WMMA Verify Kernel (0 cross-wave barriers)
// =============================================================================
template <int V, int StepBits>
__global__ void HaloTqVerifyWmma16Kernel(
    const u32* __restrict__ w, const float* __restrict__ ws,
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    float* __restrict__ Y_f32, __half* __restrict__ Y_f16,
    float* __restrict__ gate_y, const float* __restrict__ add, int M, int N,
    int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  __shared__ u32 lds_w[4][16][33];

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = (blockIdx.x << 2) + wave;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int run = t >> 4;
  const int tin = t & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const int n_groups = K >> 7;

  float acc[8] = {};
#pragma unroll 1
  for (int g = 0; g < n_groups; ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    DecodeTileToLds<V, StepBits>(p_rg, tin, lane, &lds_w[wave][0][0]);
    __builtin_amdgcn_wave_barrier();

    i32x8 c = {};
    const int row_x = (l16 < M) ? l16 : 0;
    const std::int8_t* x_ptr = X + static_cast<std::size_t>(row_x) * K + (g << 7);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
      const i32x4 b_vec =
          *reinterpret_cast<const i32x4*>(&lds_w[wave][l16][ks * 4]);
      c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                     c, false);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 2 * e + half;
      const float s =
          (m < M) ? xs[static_cast<std::size_t>(m) * n_groups + g] : 0.0F;
      acc[e] = __builtin_fmaf(static_cast<float>(c[e]), s, acc[e]);
    }
  }

  const int col_n = t * 16 + l16;
  const float wsc = ws[col_n];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int m = 2 * e + half;
    if (m < M) {
      const std::size_t idx = static_cast<std::size_t>(m) * N + col_n;
      float val = acc[e] * wsc;
      if (gate_y) {
        gate_y[idx] *= Sigmoid(val);
      } else {
        if (add) val += add[idx];
        if (Y_f32) Y_f32[idx] = val;
        if (Y_f16) Y_f16[idx] = __float2half_rn(val);
      }
    }
  }
}

// =============================================================================
// 5. M>16 Dense Prefill: 512-Thread (16-Wave) 128x256 INT8 WMMA
//    All 16 waves decode 1 HaloTQ tile each (= 1 full 256-row run), cache
//    b_vec[8] in VGPRs, and iterate over live 16-row M tiles.
// =============================================================================
template <int V, int StepBits>
__global__ void __launch_bounds__(512, 2)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
    HaloTqWmmaPrefill128x256Kernel(const std::int8_t* __restrict__ X,
                               const float* __restrict__ xs,
                               const u32* __restrict__ w,
                               const float* __restrict__ ws,
                               float* __restrict__ Y_f32,
                               __half* __restrict__ Y_f16, int M, int N,
                               int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  __shared__ u32 lds_x[128][33];
  __shared__ u32 lds_w[16][16][33];
  __shared__ float s_xs[128];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  // L2-swizzled block order: sweep 4 weight runs across all M tiles so each
  // 256-row run stays hot in L2 across all M tiles (up to 16x less DRAM traffic).
  const int n_runs = N >> 8;
  const int m_tiles = (M + 127) >> 7;
  const int lin = static_cast<int>(blockIdx.y) * n_runs +
                  static_cast<int>(blockIdx.x);
  constexpr int kChunkN = 4;
  const int grp = lin / (kChunkN * m_tiles);
  const int rem = lin - grp * (kChunkN * m_tiles);
  const int n_here = min(kChunkN, n_runs - grp * kChunkN);
  const int m_tile = rem / n_here;
  const int run_blk = grp * kChunkN + (rem - m_tile * n_here);

  const int m_block = m_tile * 128;
  const int m_cnt = min(128, M - m_block);
  const int live = (m_cnt + 15) >> 4;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const u32* p_run =
      w + static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);

  const int gr0 = m_block + load_r;
  const int gr1 = gr0 + 64;
  const int gr_s = m_block + tid;
  const std::int8_t* xp0 =
      (gr0 < M) ? (X + static_cast<std::size_t>(gr0) * K + load_c * 4) : nullptr;
  const std::int8_t* xp1 =
      (gr1 < M) ? (X + static_cast<std::size_t>(gr1) * K + load_c * 4) : nullptr;
  const float* xsp =
      (tid < 128 && gr_s < M) ? (xs + static_cast<std::size_t>(gr_s) * n_groups)
                              : nullptr;

  // Software-pipelined prefetch for g = 0
  uint4 xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0, 0, 0, 0);
  uint4 xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  RawTile<B> raw_w = LoadRawTile<B>(p_run, wave, lane);

  float acc[8][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    *reinterpret_cast<uint4*>(&lds_x[load_r][load_c]) = xv0;
    *reinterpret_cast<uint4*>(&lds_x[load_r + 64][load_c]) = xv1;
    if (tid < 128) s_xs[tid] = xsv;
    DecodeRawTileToLds<V, StepBits>(raw_w, lane, &lds_w[wave][0][0]);
    LdsBarrier();

    // Overlap g+1 global loads with g's WMMA phase (LdsBarrier does not wait vmcnt!)
    if (g + 1 < n_groups) {
      const int kn = (g + 1) << 7;
      xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kn)
                : make_uint4(0, 0, 0, 0);
      xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kn)
                : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadRawTile<B>(
          p_run + static_cast<std::size_t>(g + 1) * (512 * B), wave, lane);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t0 = p * 2;
      if (t0 >= live) break;
      const int t1 = t0 + 1;
      const bool has1 = (t1 < live);
      const int xm0 = t0 * 16 + l16;
      const int xm1 = t1 * 16 + l16;
      i32x8 c0 = {};
      i32x8 c1 = {};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const i32x4 b_vec =
            *reinterpret_cast<const i32x4*>(&lds_w[wave][l16][ks * 4]);
        const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm0][ks * 4]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b_vec,
                                                        c0, false);
        if (has1) {
          const i32x4 a1 = *reinterpret_cast<const i32x4*>(&lds_x[xm1][ks * 4]);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b_vec,
                                                          c1, false);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[t0][e] = __builtin_fmaf(static_cast<float>(c0[e]),
                                    s_xs[t0 * 16 + 2 * e + half], acc[t0][e]);
        if (has1) {
          acc[t1][e] = __builtin_fmaf(static_cast<float>(c1[e]),
                                      s_xs[t1 * 16 + 2 * e + half], acc[t1][e]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  const int col_n = run_blk * 256 + wave * 16 + l16;
  const float wsc = ws[col_n];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live) break;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row_m = m_block + t * 16 + 2 * e + half;
      if (row_m < M) {
        const float val = acc[t][e] * wsc;
        const std::size_t idx = static_cast<std::size_t>(row_m) * N + col_n;
        if (Y_f32) Y_f32[idx] = val;
        if (Y_f16) Y_f16[idx] = __float2half_rn(val);
      }
    }
  }
}

// =============================================================================
// 6. Batched MoE Decode/Verify (n = 1..16):
//    - Fused Gate+Up+SwiGLU+WHT128+a8g128: grid=(N/128, slots), 128 threads
//      (4 waves x 2 tiles/wave = 768 waves = 9.6 waves/SIMD for M=1, 0 tail!)
//    - 2-Tile-Per-Wave Down: grid=(N/128, slots), 128 threads
//      (4 waves x 2 tiles/wave = 768 waves, register-chained prev_w, 0 tail!)
// =============================================================================
template <int V, int StepBits>
__global__ void HaloTqMoePairedGemvKernel(
    const u32* __restrict__ w0, const float* __restrict__ ws0,
    const u32* __restrict__ w1, const float* __restrict__ ws1,
    const std::int32_t* __restrict__ ids, const u32* __restrict__ x_all,
    const float* __restrict__ xs_all, float* __restrict__ y0_all,
    float* __restrict__ y1_all, int N, int K, int slots, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  const bool second = (static_cast<int>(blockIdx.y) >= slots);
  const int slot = second ? (static_cast<int>(blockIdx.y) - slots)
                          : static_cast<int>(blockIdx.y);
  const int exp_id = ids[slot];
  const u32* w_all = second ? w1 : w0;
  const float* ws_all = second ? ws1 : ws0;
  float* y_all = second ? y1_all : y0_all;

  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int run = t >> 4;
  const int tin = t & 15;
  const int pin = (tin - 1) & 15;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      w_all + static_cast<std::size_t>(exp_id) * exp_u32 +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = ws_all + static_cast<std::size_t>(exp_id) * N;
  const int x_row = slot / x_div;
  const u32* x = x_all + static_cast<std::size_t>(x_row) * (K >> 2);
  const float* xs = xs_all + static_cast<std::size_t>(x_row) * (K >> 7);

  float sum[16] = {};
#pragma unroll 1
  for (int g = 0; g < (K >> 7); ++g) {
    const int col = (g << 7) + (lane << 2);
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[col >> 2];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    const float sc = xs[g];
    if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin) * (32 * 8) + (lane << 1));
      LoadAndAccumB8WithPrev(p_rg + static_cast<std::size_t>(tin) * (32 * 8),
                             old0, lane, a, corr, sc, sum);
    } else {
      u64 lo[4];
      u32 hi[4];
      LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                          p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3],
                          hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, sc, sum);
    }
  }

  float* y = y_all + static_cast<std::size_t>(slot) * N;
  const int base = t * 16;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    for (int step = 16; step > 0; step >>= 1) sum[i] += __shfl_xor(sum[i], step);
    if (lane == 0) y[base + i] = sum[i] * ws[base + i];
  }
}

template <int V, int StepBits>
__global__ void HaloTqMoeSingle2TileKernel(
    const u32* __restrict__ w_all, const float* __restrict__ ws_all,
    const std::int32_t* __restrict__ ids, const u32* __restrict__ x_all,
    const float* __restrict__ xs_all, float* __restrict__ y_all, int N, int K,
    int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int slot = static_cast<int>(blockIdx.y);
  const int exp_id = ids[slot];
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + wave * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      w_all + static_cast<std::size_t>(exp_id) * exp_u32 +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = ws_all + static_cast<std::size_t>(exp_id) * N;
  const int x_row = slot / x_div;
  const u32* x = x_all + static_cast<std::size_t>(x_row) * (K >> 2);
  const float* xs = xs_all + static_cast<std::size_t>(x_row) * (K >> 7);

  float sum0[16] = {};
  float sum1[16] = {};
#pragma unroll 1
  for (int g = 0; g < (K >> 7); ++g) {
    const int col = (g << 7) + (lane << 2);
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[col >> 2];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    const float sc = xs[g];
    u64 lo[4];
    u32 hi[4];
    const uint2 next_prev = LoadColBitsGroup<B>(
        p_rg + static_cast<std::size_t>(tin0) * (32 * B),
        p_rg + static_cast<std::size_t>(pin0) * (32 * B), lane, lo[0], hi[0],
        lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
    AccumTileGemv<V, StepBits>(lo, hi, a, corr, sc, sum0);
    LoadColBitsGroupWithPrev<B>(
        p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
    AccumTileGemv<V, StepBits>(lo, hi, a, corr, sc, sum1);
  }

  float* y = y_all + static_cast<std::size_t>(slot) * N;
  const int base0 = run * 256 + tin0 * 16;
  const int base1 = base0 + 16;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    for (int step = 16; step > 0; step >>= 1) {
      sum0[i] += __shfl_xor(sum0[i], step);
      sum1[i] += __shfl_xor(sum1[i], step);
    }
    if (lane == 0) {
      y[base0 + i] = sum0[i] * ws[base0 + i];
      y[base1 + i] = sum1[i] * ws[base1 + i];
    }
  }
}

// =============================================================================
// 7. Routed MoE Prefill: 512-Thread (16-Wave) INT8 WMMA Kernels
//    - Fused Gate+Up+SwiGLU+WHT128+a8g128: waves 0..7 gate, waves 8..15 up
//      (128 N cols/block -> exact WHT128 group, skips empty 16-slot tiles!)
//    - Single (Down & fallback): 256 N cols/block (= 1 full run), coalesced
//      float4 stores via LDS, skips empty 16-slot tiles!
// =============================================================================
template <int V, int StepBits>
__global__ void __launch_bounds__(512, 2)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
    HaloTqRoutedGateUpFusedWmmaKernel(
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    const u32* __restrict__ wg_all, const float* __restrict__ wsg_all,
    const u32* __restrict__ wu_all, const float* __restrict__ wsu_all,
    const std::int32_t* __restrict__ d_rows,
    const std::int32_t* __restrict__ d_bounds,
    const std::int32_t* __restrict__ d_tiles, const float* __restrict__ route_w,
    float limit, u32* __restrict__ out_xq, float* __restrict__ out_xs, int N,
    int K, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int tile = d_tiles[blockIdx.y];
  if (tile < 0) return;
  const int expert = tile & 0xFFFF;
  const int m_start = d_bounds[expert] + (tile >> 16) * 128;
  const int m_end = min(d_bounds[expert + 1], m_start + 128);
  const int m_cnt = m_end - m_start;
  if (m_cnt <= 0) return;
  const int live = (m_cnt + 15) >> 4;

  union SharedMem {
    struct {
      u32 x[128][33];     // 16,896 B
      u32 w[16][16][33];  // 33,792 B
    } main;
    struct {
      float g[16][132];  // 8,448 B
      float u[16][132];  // 8,448 B
    } epi;
  };
  __shared__ SharedMem smem;
  __shared__ std::int32_t s_slot[128];
  __shared__ float s_xs[128];

  const int tid = threadIdx.x;
  if (tid < 128) {
    s_slot[tid] = (tid < m_cnt) ? d_rows[m_start + tid] : -1;
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const bool is_up = (wave >= 8);
  const int w8 = wave & 7;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run_blk = blk_x >> 1;
  const int tin = (blk_x & 1) * 8 + w8;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const std::size_t run_off =
      static_cast<std::size_t>(expert) * exp_u32 +
      static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run = (is_up ? wu_all : wg_all) + run_off;
  const float* ws =
      (is_up ? wsu_all : wsg_all) + static_cast<std::size_t>(expert) * N;

  const int live_rows = live * 16;
  const int sl0 = (load_r < live_rows) ? s_slot[load_r] : -1;
  const int sl1 = (load_r + 64 < live_rows) ? s_slot[load_r + 64] : -1;
  const int sls = (tid < live_rows) ? s_slot[tid] : -1;
  const std::int8_t* xp0 =
      (sl0 >= 0) ? (X + static_cast<std::size_t>(sl0 / x_div) * K + load_c * 4)
                 : nullptr;
  const std::int8_t* xp1 =
      (sl1 >= 0) ? (X + static_cast<std::size_t>(sl1 / x_div) * K + load_c * 4)
                 : nullptr;
  const float* xsp =
      (sls >= 0) ? (xs + static_cast<std::size_t>(sls / x_div) * n_groups)
                 : nullptr;

  uint4 xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0, 0, 0, 0);
  uint4 xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  RawTile<B> raw_w = LoadRawTile<B>(p_run, tin, lane);

  float acc[8][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    if (load_r < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r][load_c]) = xv0;
    if (load_r + 64 < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r + 64][load_c]) = xv1;
    if (tid < live_rows) s_xs[tid] = xsv;
    DecodeRawTileToLds<V, StepBits>(raw_w, lane, &smem.main.w[wave][0][0]);
    LdsBarrier();

    if (g + 1 < n_groups) {
      const int kn = (g + 1) << 7;
      xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kn)
                : make_uint4(0, 0, 0, 0);
      xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kn)
                : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadRawTile<B>(
          p_run + static_cast<std::size_t>(g + 1) * (512 * B), tin, lane);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t0 = p * 2;
      if (t0 >= live) break;
      const int t1 = t0 + 1;
      const bool has1 = (t1 < live);
      const int xm0 = t0 * 16 + l16;
      const int xm1 = t1 * 16 + l16;
      i32x8 c0 = {};
      i32x8 c1 = {};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const i32x4 b_vec =
            *reinterpret_cast<const i32x4*>(&smem.main.w[wave][l16][ks * 4]);
        const i32x4 a0 =
            *reinterpret_cast<const i32x4*>(&smem.main.x[xm0][ks * 4]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b_vec,
                                                        c0, false);
        if (has1) {
          const i32x4 a1 =
              *reinterpret_cast<const i32x4*>(&smem.main.x[xm1][ks * 4]);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b_vec,
                                                          c1, false);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[t0][e] = __builtin_fmaf(static_cast<float>(c0[e]),
                                    s_xs[t0 * 16 + 2 * e + half], acc[t0][e]);
        if (has1) {
          acc[t1][e] = __builtin_fmaf(static_cast<float>(c1[e]),
                                      s_xs[t1 * 16 + 2 * e + half], acc[t1][e]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  // Fused SwiGLU + WHT128 + a8g128 epilogue: one 16-slot tile per iteration,
  // all 16 waves quantize 16 tokens in parallel.
  const int col_local = w8 * 16 + l16;
  const float wsc = ws[blk_x * 128 + col_local];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live) break;
    if (!is_up) {
#pragma unroll
      for (int e = 0; e < 8; ++e)
        smem.epi.g[2 * e + half][col_local] = acc[t][e] * wsc;
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e)
        smem.epi.u[2 * e + half][col_local] = acc[t][e] * wsc;
    }
    LdsBarrier();

    const int slot = s_slot[t * 16 + wave];
    if (slot >= 0) {
      const float rw = route_w ? route_w[slot] : 1.0F;
      const float4 g4 =
          *reinterpret_cast<const float4*>(&smem.epi.g[wave][lane << 2]);
      const float4 u4 =
          *reinterpret_cast<const float4*>(&smem.epi.u[wave][lane << 2]);
      auto act = [&](float gv, float uv) -> float {
        if (limit > 0.0F) {
          gv = fminf(gv, limit);
          uv = fminf(fmaxf(uv, -limit), limit);
        }
        return Silu(gv) * uv * rw;
      };
      float v[4] = {act(g4.x, u4.x), act(g4.y, u4.y), act(g4.z, u4.z),
                    act(g4.w, u4.w)};
      Wht128WaveQuant(
          v, out_xq + static_cast<std::size_t>(slot) * (N >> 2) + (blk_x << 5),
          out_xs + static_cast<std::size_t>(slot) * (N >> 7) + blk_x);
    }
    LdsBarrier();
  }
}

template <int V, int StepBits>
__global__ void __launch_bounds__(512, 2)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
    HaloTqRoutedSingleWmmaKernel(const std::int8_t* __restrict__ X,
                             const float* __restrict__ xs,
                             const u32* __restrict__ w_all,
                             const float* __restrict__ ws_all,
                             const std::int32_t* __restrict__ d_rows,
                             const std::int32_t* __restrict__ d_bounds,
                             const std::int32_t* __restrict__ d_tiles,
                             float* __restrict__ Y, int N, int K, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int tile = d_tiles[blockIdx.y];
  if (tile < 0) return;
  const int expert = tile & 0xFFFF;
  const int m_start = d_bounds[expert] + (tile >> 16) * 128;
  const int m_end = min(d_bounds[expert + 1], m_start + 128);
  const int m_cnt = m_end - m_start;
  if (m_cnt <= 0) return;
  const int live = (m_cnt + 15) >> 4;

  union SharedMem {
    struct {
      u32 x[128][33];     // 16,896 B
      u32 w[16][16][33];  // 33,792 B
    } main;
    float stage[16][260];  // 16,640 B
  };
  __shared__ SharedMem smem;
  __shared__ std::int32_t s_slot[128];
  __shared__ float s_xs[128];

  const int tid = threadIdx.x;
  if (tid < 128) {
    s_slot[tid] = (tid < m_cnt) ? d_rows[m_start + tid] : -1;
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int run_blk = static_cast<int>(blockIdx.x);
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      w_all + static_cast<std::size_t>(expert) * exp_u32 +
      static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = ws_all + static_cast<std::size_t>(expert) * N;

  const int live_rows = live * 16;
  const int sl0 = (load_r < live_rows) ? s_slot[load_r] : -1;
  const int sl1 = (load_r + 64 < live_rows) ? s_slot[load_r + 64] : -1;
  const int sls = (tid < live_rows) ? s_slot[tid] : -1;
  const std::int8_t* xp0 =
      (sl0 >= 0) ? (X + static_cast<std::size_t>(sl0 / x_div) * K + load_c * 4)
                 : nullptr;
  const std::int8_t* xp1 =
      (sl1 >= 0) ? (X + static_cast<std::size_t>(sl1 / x_div) * K + load_c * 4)
                 : nullptr;
  const float* xsp =
      (sls >= 0) ? (xs + static_cast<std::size_t>(sls / x_div) * n_groups)
                 : nullptr;

  uint4 xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0, 0, 0, 0);
  uint4 xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  RawTile<B> raw_w = LoadRawTile<B>(p_run, wave, lane);

  float acc[8][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    if (load_r < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r][load_c]) = xv0;
    if (load_r + 64 < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r + 64][load_c]) = xv1;
    if (tid < live_rows) s_xs[tid] = xsv;
    DecodeRawTileToLds<V, StepBits>(raw_w, lane, &smem.main.w[wave][0][0]);
    LdsBarrier();

    if (g + 1 < n_groups) {
      const int kn = (g + 1) << 7;
      xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kn)
                : make_uint4(0, 0, 0, 0);
      xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kn)
                : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadRawTile<B>(
          p_run + static_cast<std::size_t>(g + 1) * (512 * B), wave, lane);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t0 = p * 2;
      if (t0 >= live) break;
      const int t1 = t0 + 1;
      const bool has1 = (t1 < live);
      const int xm0 = t0 * 16 + l16;
      const int xm1 = t1 * 16 + l16;
      i32x8 c0 = {};
      i32x8 c1 = {};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const i32x4 b_vec =
            *reinterpret_cast<const i32x4*>(&smem.main.w[wave][l16][ks * 4]);
        const i32x4 a0 =
            *reinterpret_cast<const i32x4*>(&smem.main.x[xm0][ks * 4]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b_vec,
                                                        c0, false);
        if (has1) {
          const i32x4 a1 =
              *reinterpret_cast<const i32x4*>(&smem.main.x[xm1][ks * 4]);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b_vec,
                                                          c1, false);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[t0][e] = __builtin_fmaf(static_cast<float>(c0[e]),
                                    s_xs[t0 * 16 + 2 * e + half], acc[t0][e]);
        if (has1) {
          acc[t1][e] = __builtin_fmaf(static_cast<float>(c1[e]),
                                      s_xs[t1 * 16 + 2 * e + half], acc[t1][e]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  // Coalesced float4 stores via LDS staging (16 tokens x 256 cols per tile).
  const int col_local = wave * 16 + l16;
  const float wsc = ws[run_blk * 256 + col_local];
  const int s_col = lane * 8;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live) break;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      smem.stage[2 * e + half][col_local] = acc[t][e] * wsc;
    LdsBarrier();

    const int slot = s_slot[t * 16 + wave];
    if (slot >= 0) {
      const float4 lo =
          *reinterpret_cast<const float4*>(&smem.stage[wave][s_col]);
      const float4 hi =
          *reinterpret_cast<const float4*>(&smem.stage[wave][s_col + 4]);
      float* dst = Y + static_cast<std::size_t>(slot) * N + run_blk * 256 +
                   s_col;
      *reinterpret_cast<float4*>(dst) = lo;
      *reinterpret_cast<float4*>(dst + 4) = hi;
    }
    LdsBarrier();
  }
}

template <typename Fn>
bool DispatchMode(int v, int step_bits, Fn&& fn) {
  if (v == 2 && step_bits == 5) {
    fn.template operator()<2, 5>();
    return true;
  }
  if (v == 2 && step_bits == 6) {
    fn.template operator()<2, 6>();
    return true;
  }
  if (v == 2 && step_bits == 7) {
    fn.template operator()<2, 7>();
    return true;
  }
  if (v == 2 && step_bits == 8) {
    fn.template operator()<2, 8>();
    return true;
  }
  if (v == 1 && step_bits == 3) {
    fn.template operator()<1, 3>();
    return true;
  }
  if (v == 1 && step_bits == 4) {
    fn.template operator()<1, 4>();
    return true;
  }
  if (v == 1 && step_bits == 5) {
    fn.template operator()<1, 5>();
    return true;
  }
  return false;
}

}  // namespace

bool HaloTqQuantizeInput(const float* x_f32, const __half* x_f16,
                         std::uint32_t rows, std::uint32_t k,
                         const HaloTqScratch& scratch, hipStream_t stream) {
  if (rows == 0 || k == 0 || (k % 128) != 0) return false;
  const std::size_t need_xq = static_cast<std::size_t>(rows) * (k / 4);
  const std::size_t need_xs = static_cast<std::size_t>(rows) * (k / 128);
  if (!scratch.xq || !scratch.xs || need_xq > scratch.xq_words ||
      need_xs > scratch.xs_floats)
    return false;
  const std::uint32_t total_waves = rows * (k / 128);
  const std::uint32_t blocks = (total_waves + 7U) / 8U;
  if (x_f16) {
    Wht128QuantA8F16Kernel<<<blocks, 256, 0, stream>>>(
        x_f16, scratch.xq, scratch.xs, static_cast<int>(rows),
        static_cast<int>(k));
  } else if (x_f32) {
    Wht128QuantA8F32Kernel<<<blocks, 256, 0, stream>>>(
        x_f32, scratch.xq, scratch.xs, static_cast<int>(rows),
        static_cast<int>(k));
  } else {
    return false;
  }
  return hipGetLastError() == hipSuccess;
}

bool HaloTqSwigluQuantizeInput(const float* gate, const float* up,
                               const float* route_w, float limit,
                               std::uint32_t rows, std::uint32_t k,
                               const HaloTqScratch& scratch,
                               hipStream_t stream) {
  if (!gate || !up || rows == 0 || k == 0 || (k % 128) != 0) return false;
  const std::size_t need_xq = static_cast<std::size_t>(rows) * (k / 4);
  const std::size_t need_xs = static_cast<std::size_t>(rows) * (k / 128);
  if (!scratch.xq || !scratch.xs || need_xq > scratch.xq_words ||
      need_xs > scratch.xs_floats)
    return false;
  const std::uint32_t total_waves = rows * (k / 128);
  const std::uint32_t blocks = (total_waves + 7U) / 8U;
  SwigluWht128QuantA8Kernel<<<blocks, 256, 0, stream>>>(
      gate, up, route_w, limit, scratch.xq, scratch.xs, static_cast<int>(rows),
      static_cast<int>(k));
  return hipGetLastError() == hipSuccess;
}

bool HaloTqDense(const HaloTqWeights& w, const float* x_f32,
                 const __half* x_f16, float* y_f32, __half* y_f16,
                 std::uint32_t rows, bool batched,
                 const HaloTqScratch& scratch, hipStream_t stream,
                 float* gate_y, const float* add, bool input_ready) {
  if (!w.codes || !w.scales || !ValidMode(w.v, w.step_bits) ||
      (w.out % 256) != 0 || (w.in % 128) != 0 || rows == 0)
    return false;
  if (!input_ready &&
      !HaloTqQuantizeInput(x_f32, x_f16, rows, w.in, scratch, stream))
    return false;

  const auto* x_i8 = reinterpret_cast<const std::int8_t*>(scratch.xq);
  const bool use_m1 = (rows == 1) && !batched;
  const bool use_verify = (rows <= 16) && (!batched || gate_y || add);
  const bool ok = DispatchMode(w.v, w.step_bits, [&]<int V, int StepBits>() {
    if (use_m1) {
      if ((w.out / 16U) < 512U && (w.in / 128U) >= 8U) {
        HaloTqGemvM1SplitKKernel<V, StepBits, 8><<<w.out / 32U, 256, 0, stream>>>(
            w.codes, w.scales, scratch.xq, scratch.xs, y_f32, y_f16, gate_y,
            add, static_cast<int>(w.in));
      } else {
        HaloTqGemvM1Kernel<V, StepBits><<<w.out / 64U, 128, 0, stream>>>(
            w.codes, w.scales, scratch.xq, scratch.xs, y_f32, y_f16, gate_y,
            add, static_cast<int>(w.in));
      }
    } else if (use_verify) {
      HaloTqVerifyWmma16Kernel<V, StepBits><<<w.out / 64U, 128, 0, stream>>>(
          w.codes, w.scales, x_i8, scratch.xs, y_f32, y_f16, gate_y, add,
          static_cast<int>(rows), static_cast<int>(w.out),
          static_cast<int>(w.in));
    } else {
      dim3 grid(w.out / 256U, (rows + 127U) / 128U);
      HaloTqWmmaPrefill128x256Kernel<V, StepBits><<<grid, 512, 0, stream>>>(
          x_i8, scratch.xs, w.codes, w.scales, y_f32, y_f16,
          static_cast<int>(rows), static_cast<int>(w.out),
          static_cast<int>(w.in));
    }
  });
  return ok && hipGetLastError() == hipSuccess;
}

bool HaloTqDensePair(const HaloTqWeights& w1, float* y1,
                     const HaloTqWeights& w2, float* y2, const float* x_f32,
                     const __half* x_f16, std::uint32_t rows, bool batched,
                     const HaloTqScratch& scratch, hipStream_t stream) {
  if (w1.in != w2.in) return false;
  if (!HaloTqQuantizeInput(x_f32, x_f16, rows, w1.in, scratch, stream))
    return false;
  return HaloTqDense(w1, nullptr, nullptr, y1, nullptr, rows, batched, scratch,
                     stream, nullptr, nullptr, /*input_ready=*/true) &&
         HaloTqDense(w2, nullptr, nullptr, y2, nullptr, rows, batched, scratch,
                     stream, nullptr, nullptr, /*input_ready=*/true);
}

bool HaloTqMoeDecode(const HaloTqWeights& gate_w, const HaloTqWeights& up_w,
                     const HaloTqWeights& down_w, const float* latent,
                     const std::int32_t* ids, const float* route_w, float limit,
                     std::uint32_t n, std::uint32_t used, float* ffn_a,
                     float* ffn_b, float* out_slots,
                     const HaloTqScratch& scratch, hipStream_t stream) {
  if (n == 0 || used == 0 || gate_w.in != up_w.in || gate_w.out != up_w.out ||
      down_w.in != gate_w.out)
    return false;
  const std::uint32_t slots = n * used;
  if (!HaloTqQuantizeInput(latent, nullptr, n, gate_w.in, scratch, stream))
    return false;

  const u32* down_xq = scratch.xq;
  const float* down_xs = scratch.xs;
  if (gate_w.v == up_w.v && gate_w.step_bits == up_w.step_bits) {
    // Paired gate+up across 2*slots with full 16 waves/SIMD (VGPR<=92, 0 tail
    // across 3072 waves!) + fused SwiGLU+WHT128+a8g128 is faster than
    // serialized gate-then-up on M=1 decode (~170 us vs 186 us).
    const bool ok = DispatchMode(
        gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoePairedGemvKernel<V, StepBits>
              <<<dim3(gate_w.out / 64U, 2 * slots), 128, 0, stream>>>(
                  gate_w.codes, gate_w.scales, up_w.codes, up_w.scales, ids,
                  scratch.xq, scratch.xs, ffn_a, ffn_b,
                  static_cast<int>(gate_w.out), static_cast<int>(gate_w.in),
                  static_cast<int>(slots), static_cast<int>(used));
        });
    if (!ok || hipGetLastError() != hipSuccess) return false;
    if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots,
                                   down_w.in, scratch, stream))
      return false;
  } else {
    const bool ok_g = DispatchMode(
        gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeSingle2TileKernel<V, StepBits>
              <<<dim3(gate_w.out / 128U, slots), 128, 0, stream>>>(
                  gate_w.codes, gate_w.scales, ids, scratch.xq, scratch.xs,
                  ffn_a, static_cast<int>(gate_w.out),
                  static_cast<int>(gate_w.in), static_cast<int>(used));
        });
    const bool ok_u = DispatchMode(
        up_w.v, up_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeSingle2TileKernel<V, StepBits>
              <<<dim3(up_w.out / 128U, slots), 128, 0, stream>>>(
                  up_w.codes, up_w.scales, ids, scratch.xq, scratch.xs, ffn_b,
                  static_cast<int>(up_w.out), static_cast<int>(up_w.in),
                  static_cast<int>(used));
        });
    if (!ok_g || !ok_u || hipGetLastError() != hipSuccess) return false;
    if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots,
                                   down_w.in, scratch, stream))
      return false;
  }

  const bool ok_d = DispatchMode(
      down_w.v, down_w.step_bits, [&]<int V, int StepBits>() {
        HaloTqMoeSingle2TileKernel<V, StepBits>
            <<<dim3(down_w.out / 128U, slots), 128, 0, stream>>>(
                down_w.codes, down_w.scales, ids, down_xq, down_xs, out_slots,
                static_cast<int>(down_w.out), static_cast<int>(down_w.in), 1);
      });
  return ok_d && hipGetLastError() == hipSuccess;
}

bool HaloTqMoePrefill(const HaloTqWeights& gate_w, const HaloTqWeights& up_w,
                      const HaloTqWeights& down_w, const __half* latent_f16,
                      const std::int32_t* d_rows, const std::int32_t* d_bounds,
                      const std::int32_t* d_tiles, std::uint32_t max_tiles,
                      const float* route_w, float limit, std::uint32_t n,
                      std::uint32_t used, float* ffn_a, float* ffn_b,
                      float* out_slots, const HaloTqScratch& scratch,
                      hipStream_t stream) {
  if (n == 0 || used == 0 || max_tiles == 0 || gate_w.in != up_w.in ||
      gate_w.out != up_w.out || down_w.in != gate_w.out)
    return false;
  const std::uint32_t slots = n * used;
  if (!HaloTqQuantizeInput(nullptr, latent_f16, n, gate_w.in, scratch, stream))
    return false;

  const auto* x_i8 = reinterpret_cast<const std::int8_t*>(scratch.xq);
  const std::int8_t* down_xi8 = x_i8;
  const float* down_xs = scratch.xs;

  if (gate_w.v == up_w.v && gate_w.step_bits == up_w.step_bits) {
    // Pack fused SwiGLU+WHT128+a8g128 activations inside ffn_b (caller passes
    // s.ffn_c so s.ffn_b stays exclusive to overlap_shared on side_stream_!).
    auto* mid_xq = reinterpret_cast<u32*>(ffn_b);
    float* mid_xs =
        ffn_b + static_cast<std::size_t>(slots) * (gate_w.out / 4U);
    const bool ok = DispatchMode(
        gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqRoutedGateUpFusedWmmaKernel<V, StepBits>
              <<<dim3(gate_w.out / 128U, max_tiles), 512, 0, stream>>>(
                  x_i8, scratch.xs, gate_w.codes, gate_w.scales, up_w.codes,
                  up_w.scales, d_rows, d_bounds, d_tiles, route_w, limit,
                  mid_xq, mid_xs, static_cast<int>(gate_w.out),
                  static_cast<int>(gate_w.in), static_cast<int>(used));
        });
    if (!ok || hipGetLastError() != hipSuccess) return false;
    down_xi8 = reinterpret_cast<const std::int8_t*>(mid_xq);
    down_xs = mid_xs;
  } else {
    const bool ok_g = DispatchMode(
        gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqRoutedSingleWmmaKernel<V, StepBits>
              <<<dim3(gate_w.out / 256U, max_tiles), 512, 0, stream>>>(
                  x_i8, scratch.xs, gate_w.codes, gate_w.scales, d_rows,
                  d_bounds, d_tiles, ffn_a, static_cast<int>(gate_w.out),
                  static_cast<int>(gate_w.in), static_cast<int>(used));
        });
    const bool ok_u = DispatchMode(
        up_w.v, up_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqRoutedSingleWmmaKernel<V, StepBits>
              <<<dim3(up_w.out / 256U, max_tiles), 512, 0, stream>>>(
                  x_i8, scratch.xs, up_w.codes, up_w.scales, d_rows, d_bounds,
                  d_tiles, ffn_b, static_cast<int>(up_w.out),
                  static_cast<int>(up_w.in), static_cast<int>(used));
        });
    if (!ok_g || !ok_u || hipGetLastError() != hipSuccess) return false;
    if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots,
                                   down_w.in, scratch, stream))
      return false;
  }

  const bool ok_d = DispatchMode(
      down_w.v, down_w.step_bits, [&]<int V, int StepBits>() {
        HaloTqRoutedSingleWmmaKernel<V, StepBits>
            <<<dim3(down_w.out / 256U, max_tiles), 512, 0, stream>>>(
                down_xi8, down_xs, down_w.codes, down_w.scales, d_rows,
                d_bounds, d_tiles, out_slots, static_cast<int>(down_w.out),
                static_cast<int>(down_w.in), 1);
      });
  return ok_d && hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::hy4_flash::halotq::rocm
