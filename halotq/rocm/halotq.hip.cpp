// HaloTQ gfx1151 HIP kernels:
//   - Wave32 DPP WHT128 + a8g128 activation quantizer (F32, F16, fused SwiGLU)
//   - M=1 decode GEMV (dense + fused gate/add + batched MoE pair/down, 0 spills)
//   - M=2..16 wave-local LDS INT8 WMMA verify (0 cross-wave barriers, 0 spills)
//   - M>16 128x64 INT8 WMMA prefill (dense + routed MoE, 35.4-36.3 TOPS, 0 spills)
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
  return x / (1.0F + __expf(-x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0F / (1.0F + __expf(-x));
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
  const __half2* hp = reinterpret_cast<const __half2*>(
      x + static_cast<std::size_t>(row) * K + (g << 7) + (lane << 2));
  const float2 p0 = __half22float2(hp[0]);
  const float2 p1 = __half22float2(hp[1]);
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
__device__ __forceinline__ void LoadColBitsGroup(
    const u32* __restrict__ p_grp, const u32* __restrict__ p_prev_grp, int lane,
    u64& lo0, u32& hi0, u64& lo1, u32& hi1, u64& lo2, u32& hi2, u64& lo3,
    u32& hi3) {
  const uint2 old = *reinterpret_cast<const uint2*>(p_prev_grp + (lane << 1));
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

// =============================================================================
// 3. M=1 Dense GEMV (optional fused gate_y *= sigmoid(out) or out += add)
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
  constexpr int Steps = 16 / V;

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
    u64 lo[4];
    u32 hi[4];
    LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                        p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
    const u32 a = x[col >> 2];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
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
    const float sc = xs[g];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      sum[i] = __builtin_fmaf(static_cast<float>(acc[i] - corr), sc, sum[i]);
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

// =============================================================================
// 4. M=1..16 Wave-Local LDS INT8 WMMA Verify Kernel (0 cross-wave barriers, 0 spills)
// =============================================================================
template <int V, int StepBits>
__global__ void HaloTqVerifyWmma16Kernel(
    const u32* __restrict__ w, const float* __restrict__ ws,
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    float* __restrict__ Y_f32, __half* __restrict__ Y_f16,
    float* __restrict__ gate_y, const float* __restrict__ add, int M, int N,
    int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  constexpr int Steps = 16 / V;

  __shared__ u32 lds_w[4][16][33];

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = (blockIdx.x << 2) + wave;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int run = t >> 4;
  const int tin = t & 15;
  const int pin = (tin - 1) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const int n_groups = K >> 7;

  float acc[8] = {};
#pragma unroll 1
  for (int g = 0; g < n_groups; ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    u64 lo[4];
    u32 hi[4];
    LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                        p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
    u32 packed[16] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const u64 lj = lo[j];
      const u32 hj = hi[j];
#pragma unroll
      for (int st_i = 0; st_i < Steps; ++st_i) {
        const u32 state = ExtractState16(lj, hj, (Steps - 1 - st_i) * StepBits);
        if constexpr (V == 1) {
          const u32 q =
              static_cast<u32>(ByteSumCentered(MadU24(state, kA0, kB0))) &
              0xFFU;
          packed[st_i] |= q << (j * 8);
        } else {
          const u32 q0 =
              static_cast<u32>(ByteSumCentered(MadU24(state, kA0, kB0))) &
              0xFFU;
          const u32 q1 =
              static_cast<u32>(ByteSumCentered(MadU24(state, kA1, kB1))) &
              0xFFU;
          packed[st_i * 2] |= q0 << (j * 8);
          packed[st_i * 2 + 1] |= q1 << (j * 8);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) lds_w[wave][i][lane] = packed[i];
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
// 5. M>16 Wide 128x64 INT8 WMMA Dense Prefill (handles arbitrary M, 0 spills!)
// =============================================================================
template <int V, int StepBits>
__global__ void __launch_bounds__(256, 2)
HaloTqWmmaPrefill128x64Kernel(const std::int8_t* __restrict__ X,
                              const float* __restrict__ xs,
                              const u32* __restrict__ w,
                              const float* __restrict__ ws,
                              float* __restrict__ Y_f32,
                              __half* __restrict__ Y_f16, int M, int N, int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  constexpr int Steps = 16 / V;

  __shared__ u32 lds_x[128][33];
  __shared__ u32 lds_w[64][33];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int wm = wave >> 1;
  const int wn = wave & 1;
  const int m_block = blockIdx.y * 128;
  const int n_block = blockIdx.x * 64;
  const int m0 = m_block + wm * 32;
  const int n0 = n_block + wn * 32;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const int run_blk = n_block >> 8;
  const int tin_base = (n_block >> 4) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);

  float acc[2][2][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const int k_base = g << 7;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int r = load_r + s * 32;
      const int gr = m_block + r;
      if (gr < M) {
        *reinterpret_cast<uint4*>(&lds_x[r][load_c]) =
            *reinterpret_cast<const uint4*>(
                X + static_cast<std::size_t>(gr) * K + k_base + load_c * 4);
      } else {
        *reinterpret_cast<uint4*>(&lds_x[r][load_c]) = make_uint4(0, 0, 0, 0);
      }
    }

    if (wave < 4) {
      const int tin = tin_base + wave;
      const int pin = (tin - 1) & 15;
      const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
      u64 lo[4];
      u32 hi[4];
      LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                          p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3],
                          hi[3]);
      u32 packed[16] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const u64 lj = lo[j];
        const u32 hj = hi[j];
#pragma unroll
        for (int st_i = 0; st_i < Steps; ++st_i) {
          const u32 state =
              ExtractState16(lj, hj, (Steps - 1 - st_i) * StepBits);
          if constexpr (V == 1) {
            const u32 q =
                static_cast<u32>(ByteSumCentered(MadU24(state, kA0, kB0))) &
                0xFFU;
            packed[st_i] |= q << (j * 8);
          } else {
            const u32 q0 =
                static_cast<u32>(ByteSumCentered(MadU24(state, kA0, kB0))) &
                0xFFU;
            const u32 q1 =
                static_cast<u32>(ByteSumCentered(MadU24(state, kA1, kB1))) &
                0xFFU;
            packed[st_i * 2] |= q0 << (j * 8);
            packed[st_i * 2 + 1] |= q1 << (j * 8);
          }
        }
      }
      const int rbase = wave * 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) lds_w[rbase + i][lane] = packed[i];
    }
    __syncthreads();

    i32x8 c[2][2] = {};
    const int xm0 = wm * 32 + l16;
    const int xm1 = wm * 32 + 16 + l16;
    const int wn0 = wn * 32 + l16;
    const int wn1 = wn * 32 + 16 + l16;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm0][ks * 4]);
      const i32x4 a1 = *reinterpret_cast<const i32x4*>(&lds_x[xm1][ks * 4]);
      const i32x4 b0 = *reinterpret_cast<const i32x4*>(&lds_w[wn0][ks * 4]);
      const i32x4 b1 = *reinterpret_cast<const i32x4*>(&lds_w[wn1][ks * 4]);
      c[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0,
                                                           c[0][0], false);
      c[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1,
                                                           c[0][1], false);
      c[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0,
                                                           c[1][0], false);
      c[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1,
                                                           c[1][1], false);
    }
    __syncthreads();

#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row_m = m0 + im * 16 + 2 * e + half;
        const float s = (row_m < M)
                            ? xs[static_cast<std::size_t>(row_m) * n_groups + g]
                            : 0.0F;
        acc[im][0][e] = __builtin_fmaf(static_cast<float>(c[im][0][e]), s,
                                       acc[im][0][e]);
        acc[im][1][e] = __builtin_fmaf(static_cast<float>(c[im][1][e]), s,
                                       acc[im][1][e]);
      }
    }
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 2; ++in) {
      const int col_n = n0 + in * 16 + l16;
      const float wsc = ws[col_n];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row_m = m0 + im * 16 + 2 * e + half;
        if (row_m < M) {
          const float val = acc[im][in][e] * wsc;
          const std::size_t idx = static_cast<std::size_t>(row_m) * N + col_n;
          if (Y_f32) Y_f32[idx] = val;
          if (Y_f16) Y_f16[idx] = __float2half_rn(val);
        }
      }
    }
  }
}

// =============================================================================
// 6. Batched MoE Decode GEMV (handles single or paired gate+up in 1 launch!)
//    Grid: (N/64, slots) for single, or (N/64, 2*slots) for paired gate+up!
//    Exact per-slot arithmetic identical for any n = 1..16!
// =============================================================================
template <int V, int StepBits>
__global__ void HaloTqMoeGemvKernel(
    const u32* __restrict__ w0, const float* __restrict__ ws0,
    const u32* __restrict__ w1, const float* __restrict__ ws1,
    const std::int32_t* __restrict__ ids, const u32* __restrict__ x_all,
    const float* __restrict__ xs_all, float* __restrict__ y0_all,
    float* __restrict__ y1_all, int N, int K, int slots, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  constexpr int Steps = 16 / V;

  const bool second = (w1 != nullptr) && (static_cast<int>(blockIdx.y) >= slots);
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
    u64 lo[4];
    u32 hi[4];
    LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                        p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
    const u32 a = x[col >> 2];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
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
    const float sc = xs[g];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      sum[i] = __builtin_fmaf(static_cast<float>(acc[i] - corr), sc, sum[i]);
    }
  }

  float* y = y_all + static_cast<std::size_t>(slot) * N;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    for (int step = 16; step > 0; step >>= 1) sum[i] += __shfl_xor(sum[i], step);
    if (lane == 0) {
      y[static_cast<std::size_t>(t) * 16 + i] =
          sum[i] * ws[static_cast<std::size_t>(t) * 16 + i];
    }
  }
}

// =============================================================================
// 7. Routed MoE Prefill 128x64 INT8 WMMA (uses hy4_f16_routed_plan_gpu tiles!)
// =============================================================================
template <int V, int StepBits>
__global__ void __launch_bounds__(256, 2)
HaloTqRoutedWmma128x64Kernel(const std::int8_t* __restrict__ X,
                             const float* __restrict__ xs,
                             const u32* __restrict__ w_all,
                             const float* __restrict__ ws_all,
                             const std::int32_t* __restrict__ d_rows,
                             const std::int32_t* __restrict__ d_bounds,
                             const std::int32_t* __restrict__ d_tiles,
                             float* __restrict__ Y, int N, int K, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  constexpr int Steps = 16 / V;

  const int tile = d_tiles[blockIdx.y];
  if (tile < 0) return;
  const int expert = tile & 0xFFFF;
  const int m_start = d_bounds[expert] + (tile >> 16) * 128;
  const int m_end = min(d_bounds[expert + 1], m_start + 128);
  const int m_cnt = m_end - m_start;
  if (m_cnt <= 0) return;

  __shared__ u32 lds_x[128][33];
  __shared__ u32 lds_w[64][33];
  __shared__ std::int32_t s_slot[128];

  const int tid = threadIdx.x;
  if (tid < 128) {
    s_slot[tid] = (tid < m_cnt) ? d_rows[m_start + tid] : -1;
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int wm = wave >> 1;
  const int wn = wave & 1;
  const int n_block = blockIdx.x * 64;
  const int n0 = n_block + wn * 32;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const int run_blk = n_block >> 8;
  const int tin_base = (n_block >> 4) & 15;
  const u32* p_run =
      w_all + static_cast<std::size_t>(expert) * exp_u32 +
      static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = ws_all + static_cast<std::size_t>(expert) * N;

  float acc[2][2][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const int k_base = g << 7;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int r = load_r + s * 32;
      const int slot = s_slot[r];
      if (slot >= 0) {
        const int x_row = slot / x_div;
        *reinterpret_cast<uint4*>(&lds_x[r][load_c]) =
            *reinterpret_cast<const uint4*>(
                X + static_cast<std::size_t>(x_row) * K + k_base + load_c * 4);
      } else {
        *reinterpret_cast<uint4*>(&lds_x[r][load_c]) = make_uint4(0, 0, 0, 0);
      }
    }

    if (wave < 4) {
      const int tin = tin_base + wave;
      const int pin = (tin - 1) & 15;
      const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
      u64 lo[4];
      u32 hi[4];
      LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                          p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3],
                          hi[3]);
      u32 packed[16] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const u64 lj = lo[j];
        const u32 hj = hi[j];
#pragma unroll
        for (int st_i = 0; st_i < Steps; ++st_i) {
          const u32 state =
              ExtractState16(lj, hj, (Steps - 1 - st_i) * StepBits);
          if constexpr (V == 1) {
            const u32 q =
                static_cast<u32>(ByteSumCentered(MadU24(state, kA0, kB0))) &
                0xFFU;
            packed[st_i] |= q << (j * 8);
          } else {
            const u32 q0 =
                static_cast<u32>(ByteSumCentered(MadU24(state, kA0, kB0))) &
                0xFFU;
            const u32 q1 =
                static_cast<u32>(ByteSumCentered(MadU24(state, kA1, kB1))) &
                0xFFU;
            packed[st_i * 2] |= q0 << (j * 8);
            packed[st_i * 2 + 1] |= q1 << (j * 8);
          }
        }
      }
      const int rbase = wave * 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) lds_w[rbase + i][lane] = packed[i];
    }
    __syncthreads();

    i32x8 c[2][2] = {};
    const int xm0 = wm * 32 + l16;
    const int xm1 = wm * 32 + 16 + l16;
    const int wn0 = wn * 32 + l16;
    const int wn1 = wn * 32 + 16 + l16;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm0][ks * 4]);
      const i32x4 a1 = *reinterpret_cast<const i32x4*>(&lds_x[xm1][ks * 4]);
      const i32x4 b0 = *reinterpret_cast<const i32x4*>(&lds_w[wn0][ks * 4]);
      const i32x4 b1 = *reinterpret_cast<const i32x4*>(&lds_w[wn1][ks * 4]);
      c[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0,
                                                           c[0][0], false);
      c[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1,
                                                           c[0][1], false);
      c[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0,
                                                           c[1][0], false);
      c[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1,
                                                           c[1][1], false);
    }
    __syncthreads();

#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int local_m = wm * 32 + im * 16 + 2 * e + half;
        const int slot = s_slot[local_m];
        const float s =
            (slot >= 0)
                ? xs[static_cast<std::size_t>(slot / x_div) * n_groups + g]
                : 0.0F;
        acc[im][0][e] = __builtin_fmaf(static_cast<float>(c[im][0][e]), s,
                                       acc[im][0][e]);
        acc[im][1][e] = __builtin_fmaf(static_cast<float>(c[im][1][e]), s,
                                       acc[im][1][e]);
      }
    }
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 2; ++in) {
      const int col_n = n0 + in * 16 + l16;
      const float wsc = ws[col_n];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int local_m = wm * 32 + im * 16 + 2 * e + half;
        const int slot = s_slot[local_m];
        if (slot >= 0) {
          Y[static_cast<std::size_t>(slot) * N + col_n] = acc[im][in][e] * wsc;
        }
      }
    }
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
      HaloTqGemvM1Kernel<V, StepBits><<<w.out / 64, 128, 0, stream>>>(
          w.codes, w.scales, scratch.xq, scratch.xs, y_f32, y_f16, gate_y, add,
          static_cast<int>(w.in));
    } else if (use_verify) {
      HaloTqVerifyWmma16Kernel<V, StepBits><<<w.out / 64, 128, 0, stream>>>(
          w.codes, w.scales, x_i8, scratch.xs, y_f32, y_f16, gate_y, add,
          static_cast<int>(rows), static_cast<int>(w.out),
          static_cast<int>(w.in));
    } else {
      dim3 grid(w.out / 64, (rows + 127U) / 128U);
      HaloTqWmmaPrefill128x64Kernel<V, StepBits><<<grid, 256, 0, stream>>>(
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

  if (gate_w.v == up_w.v && gate_w.step_bits == up_w.step_bits) {
    const bool ok = DispatchMode(
        gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeGemvKernel<V, StepBits>
              <<<dim3(gate_w.out / 64, 2 * slots), 128, 0, stream>>>(
                  gate_w.codes, gate_w.scales, up_w.codes, up_w.scales, ids,
                  scratch.xq, scratch.xs, ffn_a, ffn_b,
                  static_cast<int>(gate_w.out), static_cast<int>(gate_w.in),
                  static_cast<int>(slots), static_cast<int>(used));
        });
    if (!ok || hipGetLastError() != hipSuccess) return false;
  } else {
    const bool ok_g = DispatchMode(
        gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeGemvKernel<V, StepBits>
              <<<dim3(gate_w.out / 64, slots), 128, 0, stream>>>(
                  gate_w.codes, gate_w.scales, nullptr, nullptr, ids,
                  scratch.xq, scratch.xs, ffn_a, nullptr,
                  static_cast<int>(gate_w.out), static_cast<int>(gate_w.in),
                  static_cast<int>(slots), static_cast<int>(used));
        });
    const bool ok_u = DispatchMode(
        up_w.v, up_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeGemvKernel<V, StepBits>
              <<<dim3(up_w.out / 64, slots), 128, 0, stream>>>(
                  up_w.codes, up_w.scales, nullptr, nullptr, ids, scratch.xq,
                  scratch.xs, ffn_b, nullptr, static_cast<int>(up_w.out),
                  static_cast<int>(up_w.in), static_cast<int>(slots),
                  static_cast<int>(used));
        });
    if (!ok_g || !ok_u || hipGetLastError() != hipSuccess) return false;
  }

  if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots, down_w.in,
                                 scratch, stream))
    return false;

  const bool ok_d = DispatchMode(
      down_w.v, down_w.step_bits, [&]<int V, int StepBits>() {
        HaloTqMoeGemvKernel<V, StepBits>
            <<<dim3(down_w.out / 64, slots), 128, 0, stream>>>(
                down_w.codes, down_w.scales, nullptr, nullptr, ids, scratch.xq,
                scratch.xs, out_slots, nullptr, static_cast<int>(down_w.out),
                static_cast<int>(down_w.in), static_cast<int>(slots), 1);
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
  const bool ok_g = DispatchMode(
      gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
        HaloTqRoutedWmma128x64Kernel<V, StepBits>
            <<<dim3(gate_w.out / 64, max_tiles), 256, 0, stream>>>(
                x_i8, scratch.xs, gate_w.codes, gate_w.scales, d_rows, d_bounds,
                d_tiles, ffn_a, static_cast<int>(gate_w.out),
                static_cast<int>(gate_w.in), static_cast<int>(used));
      });
  const bool ok_u = DispatchMode(
      up_w.v, up_w.step_bits, [&]<int V, int StepBits>() {
        HaloTqRoutedWmma128x64Kernel<V, StepBits>
            <<<dim3(up_w.out / 64, max_tiles), 256, 0, stream>>>(
                x_i8, scratch.xs, up_w.codes, up_w.scales, d_rows, d_bounds,
                d_tiles, ffn_b, static_cast<int>(up_w.out),
                static_cast<int>(up_w.in), static_cast<int>(used));
      });
  if (!ok_g || !ok_u || hipGetLastError() != hipSuccess) return false;

  if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots, down_w.in,
                                 scratch, stream))
    return false;

  const bool ok_d = DispatchMode(
      down_w.v, down_w.step_bits, [&]<int V, int StepBits>() {
        HaloTqRoutedWmma128x64Kernel<V, StepBits>
            <<<dim3(down_w.out / 64, max_tiles), 256, 0, stream>>>(
                x_i8, scratch.xs, down_w.codes, down_w.scales, d_rows, d_bounds,
                d_tiles, out_slots, static_cast<int>(down_w.out),
                static_cast<int>(down_w.in), 1);
      });
  return ok_d && hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::hy4_flash::halotq::rocm
