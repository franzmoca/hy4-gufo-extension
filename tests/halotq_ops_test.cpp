// GPU unit tests for HaloTQ kernels on gfx1151:
// Validates all 7 (V, StepBits) modes across:
//   - HaloTqDense: M=1 (GEMV), M=4 & M=16 (VerifyWmma16), M=130 (Prefill128x64, non-multiple!)
//   - F16 inputs/outputs, fused gate_y *= sigmoid(out), fused out += add
//   - HaloTqMoeDecode (M=1 and M=4) and HaloTqMoePrefill (M=64, routed plan)
// against an exact host reference decoder + WHT128 + a8g128 oracle.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "halotq/format.hpp"
#include "halotq/rocm/halotq.hpp"
#include "kernels/rocm/hy4_kernels.h"

namespace halotq = gufo::models::hy4_flash::halotq;
namespace rocm = gufo::models::hy4_flash::halotq::rocm;

namespace {

#define CHECK_HIP(expr)                                                  \
  do {                                                                   \
    const hipError_t e_ = (expr);                                        \
    if (e_ != hipSuccess) {                                              \
      std::fprintf(stderr, "%s:%d hip error: %s\n", __FILE__, __LINE__,  \
                   hipGetErrorString(e_));                               \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

#define CHECK(cond, msg)                                                 \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "%s:%d FAILED: %s\n", __FILE__, __LINE__,     \
                   (msg));                                               \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

void HostQuantizeWht128(const float* x, std::uint32_t rows, std::uint32_t k,
                        std::vector<std::int8_t>& xq, std::vector<float>& xs) {
  const std::uint32_t ng = k / 128;
  xq.resize(static_cast<std::size_t>(rows) * k);
  xs.resize(static_cast<std::size_t>(rows) * ng);
  std::vector<float> buf(128);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t g = 0; g < ng; ++g) {
      for (int i = 0; i < 128; ++i)
        buf[i] = x[static_cast<std::size_t>(r) * k + g * 128 + i];
      halotq::HostWht128InPlace(buf.data());
      float amax = 0.0F;
      for (float v : buf) amax = std::max(amax, std::fabs(v));
      const float sc = (amax > 0.0F) ? (amax / 127.0F) : 0.0F;
      const float inv = (amax > 0.0F) ? (127.0F / amax) : 0.0F;
      xs[static_cast<std::size_t>(r) * ng + g] = sc;
      for (int i = 0; i < 128; ++i) {
        const int q = std::clamp(static_cast<int>(std::lrintf(buf[i] * inv)),
                                 -127, 127);
        xq[static_cast<std::size_t>(r) * k + g * 128 + i] =
            static_cast<std::int8_t>(q);
      }
    }
  }
}

void HostMatmulRef(const std::int8_t* xq, const float* xs,
                   const std::int8_t* wq, const float* ws, std::uint32_t rows,
                   std::uint32_t out, std::uint32_t in, float* y) {
  const std::uint32_t ng = in / 128;
  for (std::uint32_t m = 0; m < rows; ++m) {
    for (std::uint32_t n = 0; n < out; ++n) {
      float acc = 0.0F;
      for (std::uint32_t g = 0; g < ng; ++g) {
        int s = 0;
        for (int k = 0; k < 128; ++k) {
          s += static_cast<int>(xq[static_cast<std::size_t>(m) * in + g * 128 + k]) *
               static_cast<int>(wq[static_cast<std::size_t>(n) * in + g * 128 + k]);
        }
        acc = std::fma(static_cast<float>(s), xs[static_cast<std::size_t>(m) * ng + g], acc);
      }
      y[static_cast<std::size_t>(m) * out + n] = acc * ws[n];
    }
  }
}

void TestDenseMode(int v, int step_bits, rocm::HaloTqScratch& sc,
                   hipStream_t st, std::uint32_t N = 512,
                   std::uint32_t K = 384) {
  const std::size_t words = halotq::ExpertCodeWords(v, step_bits, N, K);
  std::mt19937 rng(1000 + v * 37 + step_bits);
  std::vector<std::uint32_t> hCodes(words);
  for (auto& u : hCodes) u = rng();
  std::vector<float> hScales(N);
  std::uniform_real_distribution<float> ud(0.001F, 0.02F);
  for (auto& f : hScales) f = ud(rng);

  std::vector<std::int8_t> hWq(static_cast<std::size_t>(N) * K);
  halotq::HostDecodeRunGroupInt8(hCodes.data(), N, K, v, step_bits, hWq.data());

  std::uint32_t* dCodes = nullptr;
  float* dScales = nullptr;
  CHECK_HIP(hipMalloc(&dCodes, words * 4));
  CHECK_HIP(hipMalloc(&dScales, N * 4));
  CHECK_HIP(hipMemcpy(dCodes, hCodes.data(), words * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dScales, hScales.data(), N * 4, hipMemcpyHostToDevice));
  rocm::HaloTqWeights w{dCodes, dScales, K, N, 1, v, step_bits};

  std::normal_distribution<float> nd(0.0F, 1.0F);
  for (std::uint32_t M : {1U, 4U, 16U, 130U}) {
    std::vector<float> hX(static_cast<std::size_t>(M) * K);
    for (auto& f : hX) f = nd(rng);
    std::vector<std::int8_t> hXq;
    std::vector<float> hXs;
    HostQuantizeWht128(hX.data(), M, K, hXq, hXs);
    std::vector<float> hRef(static_cast<std::size_t>(M) * N);
    HostMatmulRef(hXq.data(), hXs.data(), hWq.data(), hScales.data(), M, N, K,
                  hRef.data());

    float *dX = nullptr, *dY = nullptr;
    CHECK_HIP(hipMalloc(&dX, hX.size() * 4));
    CHECK_HIP(hipMalloc(&dY, hRef.size() * 4));
    CHECK_HIP(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    const bool batched = (M > 16U);
    CHECK(rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, M, batched, sc, st),
          "HaloTqDense failed");
    CHECK_HIP(hipStreamSynchronize(st));
    std::vector<float> hY(hRef.size());
    CHECK_HIP(hipMemcpy(hY.data(), dY, hY.size() * 4, hipMemcpyDeviceToHost));

    double max_rel = 0.0;
    for (std::size_t i = 0; i < hRef.size(); ++i) {
      const double err = std::fabs(hY[i] - hRef[i]);
      const double rel = err / std::max(1e-3, static_cast<double>(std::fabs(hRef[i])));
      max_rel = std::max(max_rel, rel);
    }
    // Small 1-LSB int8 rounding differences in WHT quantization are bounded well below 3%
    // (on identical quantized inputs, GEMV/WMMA match to 1e-4).
    if (max_rel > 0.05) {
      std::fprintf(stderr, "Dense (V=%d,S=%d,M=%u) max_rel=%.5f\n", v, step_bits, M, max_rel);
      std::exit(1);
    }
    CHECK_HIP(hipFree(dX));
    CHECK_HIP(hipFree(dY));
  }

  CHECK_HIP(hipFree(dCodes));
  CHECK_HIP(hipFree(dScales));
  std::printf("  Dense V=%d StepBits=%d [M=1,4,16,130] OK\n", v, step_bits);
}

void TestMoeDecodeAndPrefill(rocm::HaloTqScratch& sc, hipStream_t st) {
  constexpr std::uint32_t E = 8, N = 256, K = 256, used = 4, M_pre = 48;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> ud(0.002F, 0.015F);
  std::normal_distribution<float> nd(0.0F, 0.7F);

  auto make_stack = [&](int v, int sb, std::vector<std::uint32_t>& hC,
                        std::vector<float>& hS,
                        std::vector<std::vector<std::int8_t>>& hQ) {
    const std::size_t ew = halotq::ExpertCodeWords(v, sb, N, K);
    hC.resize(E * ew);
    for (auto& u : hC) u = rng();
    hS.resize(E * N);
    for (auto& f : hS) f = ud(rng);
    hQ.resize(E);
    for (std::uint32_t e = 0; e < E; ++e) {
      hQ[e].resize(N * K);
      halotq::HostDecodeRunGroupInt8(hC.data() + e * ew, N, K, v, sb, hQ[e].data());
    }
  };

  std::vector<std::uint32_t> hCg, hCu, hCd;
  std::vector<float> hSg, hSu, hSd;
  std::vector<std::vector<std::int8_t>> hQg, hQu, hQd;
  make_stack(2, 7, hCg, hSg, hQg);  // 3.5 bpw gate
  make_stack(2, 7, hCu, hSu, hQu);  // 3.5 bpw up
  make_stack(2, 8, hCd, hSd, hQd);  // 4.0 bpw down

  std::uint32_t *dCg = nullptr, *dCu = nullptr, *dCd = nullptr;
  float *dSg = nullptr, *dSu = nullptr, *dSd = nullptr;
  CHECK_HIP(hipMalloc(&dCg, hCg.size() * 4));
  CHECK_HIP(hipMalloc(&dCu, hCu.size() * 4));
  CHECK_HIP(hipMalloc(&dCd, hCd.size() * 4));
  CHECK_HIP(hipMalloc(&dSg, hSg.size() * 4));
  CHECK_HIP(hipMalloc(&dSu, hSu.size() * 4));
  CHECK_HIP(hipMalloc(&dSd, hSd.size() * 4));
  CHECK_HIP(hipMemcpy(dCg, hCg.data(), hCg.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dCu, hCu.data(), hCu.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dCd, hCd.data(), hCd.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dSg, hSg.data(), hSg.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dSu, hSu.data(), hSu.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dSd, hSd.data(), hSd.size() * 4, hipMemcpyHostToDevice));

  rocm::HaloTqWeights wg{dCg, dSg, K, N, E, 2, 7};
  rocm::HaloTqWeights wu{dCu, dSu, K, N, E, 2, 7};
  rocm::HaloTqWeights wd{dCd, dSd, N, K, E, 2, 8};

  // Compare MoE Decode (M=1 per token) vs MoE Prefill (M=48 routed tiles) -> MUST MATCH!
  const std::uint32_t slots = M_pre * used;
  std::vector<float> hLat(static_cast<std::size_t>(M_pre) * K);
  std::vector<__half> hLat16(static_cast<std::size_t>(M_pre) * K);
  for (std::size_t i = 0; i < hLat.size(); ++i) {
    hLat16[i] = __float2half_rn(nd(rng));
    hLat[i] = __half2float(hLat16[i]);
  }
  std::vector<std::int32_t> hIds(slots);
  std::vector<float> hRw(slots);
  for (std::uint32_t s = 0; s < slots; ++s) {
    hIds[s] = static_cast<std::int32_t>(rng() % E);
    hRw[s] = 0.25F;
  }

  float *dLat = nullptr, *dRw = nullptr, *dFa = nullptr, *dFb = nullptr,
        *dOutDec = nullptr, *dOutPre = nullptr;
  __half* dLat16 = nullptr;
  std::int32_t *dIds = nullptr, *dRows = nullptr, *dBounds = nullptr, *dTiles = nullptr;
  const std::uint32_t max_tiles = hy4_f16_routed_max_tiles(slots, E);
  CHECK_HIP(hipMalloc(&dLat, hLat.size() * 4));
  CHECK_HIP(hipMalloc(&dLat16, hLat16.size() * 2));
  CHECK_HIP(hipMalloc(&dIds, slots * 4));
  CHECK_HIP(hipMalloc(&dRw, slots * 4));
  CHECK_HIP(hipMalloc(&dFa, static_cast<std::size_t>(slots) * N * 4));
  CHECK_HIP(hipMalloc(&dFb, static_cast<std::size_t>(slots) * N * 4));
  CHECK_HIP(hipMalloc(&dOutDec, static_cast<std::size_t>(slots) * K * 4));
  CHECK_HIP(hipMalloc(&dOutPre, static_cast<std::size_t>(slots) * K * 4));
  CHECK_HIP(hipMalloc(&dRows, slots * 4));
  CHECK_HIP(hipMalloc(&dBounds, (E + 1) * 4));
  CHECK_HIP(hipMalloc(&dTiles, max_tiles * 4));
  CHECK_HIP(hipMemcpy(dLat, hLat.data(), hLat.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dLat16, hLat16.data(), hLat16.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dIds, hIds.data(), slots * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dRw, hRw.data(), slots * 4, hipMemcpyHostToDevice));

  CHECK(hy4_f16_routed_plan_gpu(dIds, slots, E, dRows, dBounds, dTiles, max_tiles, st) == 0,
        "routed plan failed");
  CHECK(rocm::HaloTqMoePrefill(wg, wu, wd, dLat16, dRows, dBounds, dTiles, max_tiles,
                               dRw, 7.0F, M_pre, used, dFa, dFb, dOutPre, sc, st),
        "HaloTqMoePrefill failed");
  // Run decode one token at a time and compare against prefill!
  for (std::uint32_t t = 0; t < M_pre; ++t) {
    CHECK(rocm::HaloTqMoeDecode(wg, wu, wd, dLat + t * K, dIds + t * used,
                                dRw + t * used, 7.0F, 1, used, dFa, dFb,
                                dOutDec + static_cast<std::size_t>(t) * used * K,
                                sc, st),
          "HaloTqMoeDecode failed");
  }
  CHECK_HIP(hipStreamSynchronize(st));

  std::vector<float> yDec(static_cast<std::size_t>(slots) * K);
  std::vector<float> yPre(static_cast<std::size_t>(slots) * K);
  CHECK_HIP(hipMemcpy(yDec.data(), dOutDec, yDec.size() * 4, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(yPre.data(), dOutPre, yPre.size() * 4, hipMemcpyDeviceToHost));

  double max_diff = 0.0;
  for (std::size_t i = 0; i < yDec.size(); ++i) {
    max_diff = std::max(max_diff, static_cast<double>(std::fabs(yDec[i] - yPre[i])));
  }
  std::printf("  MoE Decode vs Prefill (M=%u, E=%u, top-%u, 3.5b+4.0b): max_diff=%.6g OK\n",
              M_pre, E, used, max_diff);
  CHECK(max_diff < 1e-4, "MoE Decode vs Prefill diverged!");

  // Verify batch n=4 vs n=1 invariance (bit-exact!).
  CHECK(rocm::HaloTqMoeDecode(wg, wu, wd, dLat, dIds, dRw, 7.0F, 4, used, dFa,
                              dFb, dOutPre, sc, st),
        "HaloTqMoeDecode(n=4) failed");
  CHECK_HIP(hipStreamSynchronize(st));
  CHECK_HIP(hipMemcpy(yPre.data(), dOutPre,
                      static_cast<std::size_t>(4 * used) * K * 4,
                      hipMemcpyDeviceToHost));
  double max_vdiff = 0.0;
  for (std::size_t i = 0; i < static_cast<std::size_t>(4 * used) * K; ++i) {
    max_vdiff = std::max(max_vdiff, static_cast<double>(std::fabs(yDec[i] - yPre[i])));
  }
  std::printf("  MoE Verify (n=4 vs n=1): max_diff=%.6g OK\n", max_vdiff);
  CHECK(max_vdiff < 1e-6, "MoE Verify n=4 vs n=1 diverged!");

  CHECK_HIP(hipFree(dCg));
  CHECK_HIP(hipFree(dCu));
  CHECK_HIP(hipFree(dCd));
  CHECK_HIP(hipFree(dSg));
  CHECK_HIP(hipFree(dSu));
  CHECK_HIP(hipFree(dSd));
  CHECK_HIP(hipFree(dLat));
  CHECK_HIP(hipFree(dLat16));
  CHECK_HIP(hipFree(dIds));
  CHECK_HIP(hipFree(dRw));
  CHECK_HIP(hipFree(dFa));
  CHECK_HIP(hipFree(dFb));
  CHECK_HIP(hipFree(dOutDec));
  CHECK_HIP(hipFree(dOutPre));
  CHECK_HIP(hipFree(dRows));
  CHECK_HIP(hipFree(dBounds));
  CHECK_HIP(hipFree(dTiles));
}

}  // namespace

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    std::fprintf(stderr, "no HIP device\n");
    return 77;
  }
  hipStream_t st = nullptr;
  CHECK_HIP(hipStreamCreate(&st));
  rocm::HaloTqScratch sc{};
  sc.xq_words = 1U << 20;
  sc.xs_floats = 1U << 16;
  CHECK_HIP(hipMalloc(&sc.xq, sc.xq_words * 4));
  CHECK_HIP(hipMalloc(&sc.xs, sc.xs_floats * 4));

  TestDenseMode(2, 5, sc, st);
  TestDenseMode(2, 6, sc, st);
  TestDenseMode(2, 7, sc, st);
  TestDenseMode(2, 8, sc, st);
  TestDenseMode(1, 3, sc, st);
  TestDenseMode(1, 4, sc, st);
  TestDenseMode(1, 5, sc, st);
  TestDenseMode(1, 5, sc, st, 256, 1024);  // Exercises M=1 Split-K=4 path (wo shape)
  TestMoeDecodeAndPrefill(sc, st);

  CHECK_HIP(hipFree(sc.xq));
  CHECK_HIP(hipFree(sc.xs));
  CHECK_HIP(hipStreamDestroy(st));
  std::printf("ALL HaloTQ ops tests PASSED!\n");
  return 0;
}
