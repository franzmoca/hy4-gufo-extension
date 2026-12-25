// HIP launchers for HaloTQ trellis linears on RDNA 3.5 (gfx1151).
#ifndef HY4FLASH_HALOTQ_ROCM_HALOTQ_HPP_
#define HY4FLASH_HALOTQ_ROCM_HALOTQ_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "halotq/format.hpp"

namespace gufo::models::hy4_flash::halotq::rocm {

struct HaloTqWeights {
  const std::uint32_t* codes{nullptr};  ///< [experts][out/256][in/128][16][32*B]
  const float* scales{nullptr};         ///< [experts][out]
  std::uint32_t in{0};
  std::uint32_t out{0};
  std::uint32_t experts{1};
  int v{0};          ///< 1 (HaloTQ-1D) or 2 (HaloTQ-2D B2)
  int step_bits{0};  ///< 3..5 for v=1; 5..8 for v=2

  [[nodiscard]] __host__ __device__ std::size_t ExpertWords() const noexcept {
    const std::size_t b =
        static_cast<std::size_t>(v == 1 ? 2 * step_bits : step_bits);
    return static_cast<std::size_t>(out / 256) *
           (static_cast<std::size_t>(in) * 4 * b);
  }
};

/// Shared device scratch for on-the-fly rotated a8g128 activations.
struct HaloTqScratch {
  std::uint32_t* xq{nullptr};  ///< packed int8 activations [rows * in / 4]
  std::size_t xq_words{0};
  float* xs{nullptr};          ///< per-128 group scales [rows * in / 128]
  std::size_t xs_floats{0};
};

/// Quantizes `rows` x `k` activations (FP32 or FP16) via Wave32 DPP WHT128
/// into rotated int8 + per-128 FP32 scales in `scratch`.
[[nodiscard]] bool HaloTqQuantizeInput(const float* x_f32, const __half* x_f16,
                                       std::uint32_t rows, std::uint32_t k,
                                       const HaloTqScratch& scratch,
                                       hipStream_t stream);

/// Fused SwiGLU(gate, up, route_w, limit) -> WHT128 -> a8g128 into `scratch`.
[[nodiscard]] bool HaloTqSwigluQuantizeInput(
    const float* gate, const float* up, const float* route_w, float limit,
    std::uint32_t rows, std::uint32_t k, const HaloTqScratch& scratch,
    hipStream_t stream);

/// Dense linear y[rows][out] = x[rows][in] W^T (x from x_f32 or x_f16; output
/// to y_f32 or y_f16). Optional `gate_y` applies gate_y *= sigmoid(out);
/// optional `add` applies out += add. If `input_ready` is true, skips input
/// quantization and reuses `scratch.{xq,xs}`.
[[nodiscard]] bool HaloTqDense(
    const HaloTqWeights& w, const float* x_f32, const __half* x_f16,
    float* y_f32, __half* y_f16, std::uint32_t rows, bool batched,
    const HaloTqScratch& scratch, hipStream_t stream,
    float* gate_y = nullptr, const float* add = nullptr,
    bool input_ready = false);

/// Two dense linears over the same input x: quantizes x once, runs w1 and w2.
[[nodiscard]] bool HaloTqDensePair(
    const HaloTqWeights& w1, float* y1, const HaloTqWeights& w2, float* y2,
    const float* x_f32, const __half* x_f16, std::uint32_t rows, bool batched,
    const HaloTqScratch& scratch, hipStream_t stream);

/// Routed MoE decode/verify (n <= 16 tokens, slots = n * used).
/// Computes gate_exps + up_exps -> SwiGLU(route_w, limit) -> down_exps.
/// Writes `out_slots[slots][down.out]`.
[[nodiscard]] bool HaloTqMoeDecode(
    const HaloTqWeights& gate_w, const HaloTqWeights& up_w,
    const HaloTqWeights& down_w, const float* latent, const std::int32_t* ids,
    const float* route_w, float limit, std::uint32_t n, std::uint32_t used,
    float* ffn_a, float* ffn_b, float* out_slots, const HaloTqScratch& scratch,
    hipStream_t stream);

/// Routed MoE batched prefill (n tokens, slots = n * used) using the GPU
/// routed plan from `hy4_f16_routed_plan_gpu` (128-row tiles).
/// Input `latent_f16` [n][gate.in], outputs `out_slots[slots][down.out]`.
[[nodiscard]] bool HaloTqMoePrefill(
    const HaloTqWeights& gate_w, const HaloTqWeights& up_w,
    const HaloTqWeights& down_w, const __half* latent_f16,
    const std::int32_t* d_rows, const std::int32_t* d_bounds,
    const std::int32_t* d_tiles, std::uint32_t max_tiles, const float* route_w,
    float limit, std::uint32_t n, std::uint32_t used, float* ffn_a,
    float* ffn_b, float* out_slots, const HaloTqScratch& scratch,
    hipStream_t stream);

}  // namespace gufo::models::hy4_flash::halotq::rocm

#endif  // HY4FLASH_HALOTQ_ROCM_HALOTQ_HPP_
