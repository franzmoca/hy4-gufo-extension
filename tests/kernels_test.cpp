// Every entry of kernels/rocm/hy4_kernels.h against a double precision host
// reference of its documented contract, on small random inputs: ring
// wrap-around, windows, selections, sinks, ties and the M-RoPE sections.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "kernels/rocm/hy4_kernels.h"
#include "kernels/rocm/mmq/hy4_mmq.h"

namespace {

int g_failures = 0;
std::mt19937 g_rng(20261119);

std::vector<float> Random(std::size_t count, float lo = -1.0f,
                          float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(count);
  for (float& x : v)
    x = dist(g_rng);
  return v;
}

template<typename T>
T* Device(const std::vector<T>& host) {
  void* p = nullptr;
  if (hipMalloc(&p, std::max<std::size_t>(host.size(), 1) * sizeof(T)) !=
      hipSuccess) {
    std::fprintf(stderr, "hipMalloc failed\n");
    std::exit(1);
  }
  if (!host.empty())
    (void)hipMemcpy(p, host.data(), host.size() * sizeof(T),
                    hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

template<typename T>
std::vector<T> Host(const T* device, std::size_t count) {
  std::vector<T> host(count);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(host.data(), device, count * sizeof(T),
                  hipMemcpyDeviceToHost);
  return host;
}

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

// Max |got - want| relative to max(|want|, 1e-3) over the arrays; infinities
// must match exactly.
void Near(const std::vector<float>& got, const std::vector<double>& want,
          double tol, const std::string& what) {
  if (got.size() != want.size()) {
    Expect(false, what + ": size");
    return;
  }
  double scale = 1e-3, worst = 0.0;
  std::size_t at = 0;
  for (double w : want) {
    if (std::isfinite(w))
      scale = std::max(scale, std::fabs(w));
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::isinf(want[i]) || std::isinf(got[i])) {
      if (got[i] != want[i]) {
        Expect(false, what + ": infinity at " + std::to_string(i));
        return;
      }
      continue;
    }
    const double d = std::fabs(got[i] - want[i]);
    if (!(d <= worst)) {
      worst = d;
      at = i;
    }
  }
  const double rel = worst / scale;
  if (!(rel <= tol)) {
    std::fprintf(stderr, "FAIL %s: error %.3g at %zu (got %.7g, want %.7g)\n",
                 what.c_str(), rel, at, got[at], want[at]);
    ++g_failures;
  }
}

double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

// Binary16 bits of v (round to nearest even; up to the normal range's top,
// which the test values keep to) and back.
uint16_t HalfBits(float v) {
  uint32_t x;
  std::memcpy(&x, &v, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
  const uint32_t mant = x & 0x7fffffu;
  if (exp <= 0)  // subnormal or zero: a multiple of 2^-24
    return (uint16_t)(sign |
                      (uint32_t)std::nearbyint(std::fabs(v) * 16777216.0f));
  uint32_t half = ((uint32_t)exp << 10) | (mant >> 13);
  const uint32_t rest = mant & 0x1fffu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1)))
    ++half;
  return (uint16_t)(sign | half);
}
double HalfValue(uint16_t h) {
  const int exp = (h >> 10) & 0x1f;
  const int mant = h & 0x3ff;
  const double v =
      exp == 0 ? std::ldexp(mant, -24) : std::ldexp(1024 + mant, exp - 25);
  return h & 0x8000 ? -v : v;
}

#pragma pack(push, 1)
struct BlockQ8_0 {
  uint16_t d;
  int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34);

std::vector<BlockQ8_0> RandomQ8_0(std::size_t blocks) {
  std::uniform_int_distribution<int> q(-127, 127), s(1, 60);
  std::vector<BlockQ8_0> v(blocks);
  for (auto& b : v) {
    b.d = HalfBits((float)s(g_rng) / 1024.0f);
    for (auto& x : b.qs)
      x = (int8_t)q(g_rng);
  }
  return v;
}
double Q8Value(const std::vector<BlockQ8_0>& v, std::size_t i) {
  return HalfValue(v[i / 32].d) * v[i / 32].qs[i % 32];
}

double E4M3(uint8_t v) {
  const int exp = (v >> 3) & 0xF, man = v & 7;
  const double r =
      exp == 0 ? std::ldexp(man, -9) : std::ldexp(1.0 + man / 8.0, exp - 7);
  return v & 0x80 ? -r : r;
}

std::vector<double> RmsRow(const float* x, uint32_t dim, double eps) {
  double ss = 0;
  for (uint32_t i = 0; i < dim; ++i)
    ss += (double)x[i] * x[i];
  const double s = 1.0 / std::sqrt(ss / dim + eps);
  std::vector<double> out(dim);
  for (uint32_t i = 0; i < dim; ++i)
    out[i] = x[i] * s;
  return out;
}

void TestQ8_0() {
  const uint32_t rows = 9, dim = 96, n = 4;
  const auto table = RandomQ8_0(rows * dim / 32);
  const std::vector<int32_t> tokens{3, 0, 8, 3};
  auto* dt = Device(table);
  auto* dtok = Device(tokens);
  float* out = Device(std::vector<float>(n * dim));
  Expect(hy4_embed_q8_0(dt, dtok, n, dim, out, nullptr) == 0,
         "embed_q8_0 status");
  std::vector<double> want(n * dim);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t i = 0; i < dim; ++i)
      want[t * dim + i] = Q8Value(table, (std::size_t)tokens[t] * dim + i);
  Near(Host(out, n * dim), want, 0, "embed_q8_0");

  float* all = Device(std::vector<float>(rows * dim));
  Expect(hy4_dequant_q8_0(dt, rows * dim / 32, all, nullptr) == 0,
         "dequant_q8_0 status");
  std::vector<double> full(rows * dim);
  for (std::size_t i = 0; i < full.size(); ++i)
    full[i] = Q8Value(table, i);
  Near(Host(all, rows * dim), full, 0, "dequant_q8_0");
}

void TestRmsNorm() {
  const uint32_t rows = 5, dim = 200, stride = 256;
  const auto x = Random(rows * stride, -3, 3);
  const auto w = Random(dim, 0.5f, 1.5f);
  auto* dx = Device(x);
  auto* dw = Device(w);
  for (bool weighted : {true, false}) {
    float* out = Device(x);  // untouched padding stays as x
    Expect(hy4_rms_norm(dx, weighted ? dw : nullptr, out, rows, dim, stride,
                        1e-6f, nullptr) == 0,
           "rms_norm status");
    std::vector<double> want(x.begin(), x.end());
    for (uint32_t r = 0; r < rows; ++r) {
      const auto n = RmsRow(&x[r * stride], dim, 1e-6);
      for (uint32_t i = 0; i < dim; ++i)
        want[r * stride + i] = n[i] * (weighted ? w[i] : 1.0);
    }
    Near(Host(out, rows * stride), want, 2e-6,
         weighted ? "rms_norm" : "rms_norm unweighted");
    // The binary16 copy: the FP32 outputs rounded once, bit for bit.
    float* out2 = Device(x);
    auto* half = Device(std::vector<uint16_t>(rows * stride));
    Expect(hy4_rms_norm_half(dx, weighted ? dw : nullptr, out2, half, rows, dim,
                             stride, 1e-6f, nullptr) == 0,
           "rms_norm_half status");
    const auto f = Host(out2, rows * stride);
    const auto hb = Host(half, rows * stride);
    Expect(f == Host(out, rows * stride), "rms_norm_half FP32 output");
    bool same = true;
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t i = 0; i < dim; ++i)
        same &= hb[r * stride + i] == HalfBits(f[r * stride + i]);
    Expect(same, "rms_norm_half rounds the FP32 output");
  }
}

void TestHyperConnections() {
  const uint32_t n = 11, hc = 4, dim = 96, flat = hc * dim;
  const float eps = 1e-6f, hc_eps = 1e-6f, magnitude = 2.0f;
  const auto x = Random(n * dim);
  float* dh = Device(std::vector<float>(n * flat));
  Expect(hy4_hc_init(Device(x), dh, n, hc, dim, nullptr) == 0,
         "hc_init status");
  std::vector<double> init(n * flat);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t i = 0; i < hc; ++i)
      for (uint32_t c = 0; c < dim; ++c)
        init[(t * hc + i) * dim + c] = x[t * dim + c];
  Near(Host(dh, n * flat), init, 0, "hc_init");

  const auto h = Random(n * flat, -2, 2);
  const auto scale = Random(2, 0.5f, 1.5f);
  const auto base = Random(2 * hc);
  for (bool layer : {true, false}) {
    const uint32_t n_mix = layer ? 2 * hc : hc;
    const auto fn = Random(n_mix * flat, -0.1f, 0.1f);
    float* out = Device(std::vector<float>(n * dim));
    float* post = layer ? Device(std::vector<float>(n * hc)) : nullptr;
    Expect(hy4_hc_pre(Device(h), Device(fn), Device(scale), Device(base), out,
                      post, n, hc, dim, eps, hc_eps, magnitude, nullptr) == 0,
           "hc_pre status");
    std::vector<double> want(n * dim), want_post(n * hc);
    for (uint32_t t = 0; t < n; ++t) {
      const float* ht = &h[t * flat];
      double ss = 0;
      for (uint32_t i = 0; i < flat; ++i)
        ss += (double)ht[i] * ht[i];
      const double rs = 1.0 / std::sqrt(ss / flat + eps);
      std::vector<double> mix(n_mix, 0.0);
      for (uint32_t m = 0; m < n_mix; ++m)
        for (uint32_t i = 0; i < flat; ++i)
          mix[m] += (double)fn[m * flat + i] * ht[i];
      for (uint32_t i = 0; i < hc; ++i) {
        const double pre = Sigmoid(mix[i] * rs * scale[0] + base[i]) + hc_eps;
        for (uint32_t c = 0; c < dim; ++c)
          want[t * dim + c] += pre * ht[i * dim + c];
        if (layer)
          want_post[t * hc + i] =
              Sigmoid(mix[hc + i] * rs * scale[1] + base[hc + i]) * magnitude +
              hc_eps;
      }
    }
    Near(Host(out, n * dim), want, 1e-5, layer ? "hc_pre" : "hc_pre head");
    if (layer)
      Near(Host(post, n * hc), want_post, 1e-5, "hc_pre post");
    // Passes under 8 tokens mix one token per block: bit-identical results.
    const uint32_t few = 3;
    float* out_few = Device(std::vector<float>(few * dim));
    float* post_few = layer ? Device(std::vector<float>(few * hc)) : nullptr;
    Expect(hy4_hc_pre(Device(h), Device(fn), Device(scale), Device(base),
                      out_few, post_few, few, hc, dim, eps, hc_eps, magnitude,
                      nullptr) == 0,
           "hc_pre few status");
    const auto a = Host(out, few * dim), b = Host(out_few, few * dim);
    Expect(a == b, "hc_pre identical for 3 and 11 tokens");
    if (layer)
      Expect(Host(post, few * hc) == Host(post_few, few * hc),
             "hc_pre post identical for 3 and 11 tokens");
  }

  const auto y = Random(n * dim);
  const auto residual = Random(n * flat);
  const auto post = Random(n * hc, 0, 2);
  float* dres = Device(residual);
  Expect(hy4_hc_post(Device(y), dres, Device(post), dres, n, hc, dim,
                     nullptr) == 0,
         "hc_post status");
  std::vector<double> want(n * flat);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t i = 0; i < hc; ++i)
      for (uint32_t c = 0; c < dim; ++c)
        want[(t * hc + i) * dim + c] =
            residual[(t * hc + i) * dim + c] +
            (double)y[t * dim + c] * post[t * hc + i];
  Near(Host(dres, n * flat), want, 1e-6, "hc_post in place");

  // hc_post_pre: bit-identical to hc_post then hc_pre, with post_prev and
  // post the same buffer as the forward pass uses them, on the batched (11
  // tokens) and the per-token (3) paths.
  for (uint32_t m : {n, 3u})
    for (bool layer : {true, false}) {
      const uint32_t n_mix = layer ? 2 * hc : hc;
      const auto fn = Random(n_mix * flat, -0.1f, 0.1f);
      float* dy = Device(y);
      float* h_a = Device(residual);
      float* h_b = Device(residual);
      float* post_a = Device(post);
      float* post_b = Device(post);
      float* out_a = Device(std::vector<float>(m * dim));
      float* out_b = Device(std::vector<float>(m * dim));
      Expect(hy4_hc_post(dy, h_a, post_a, h_a, m, hc, dim, nullptr) == 0 &&
                 hy4_hc_pre(h_a, Device(fn), Device(scale), Device(base), out_a,
                            layer ? post_a : nullptr, m, hc, dim, eps, hc_eps,
                            magnitude, nullptr) == 0,
             "hc_post, hc_pre status");
      Expect(hy4_hc_post_pre(dy, post_b, h_b, Device(fn), Device(scale),
                             Device(base), out_b, layer ? post_b : nullptr, m,
                             hc, dim, eps, hc_eps, magnitude, nullptr) == 0,
             "hc_post_pre status");
      Expect(Host(h_a, m * flat) == Host(h_b, m * flat),
             "hc_post_pre streams identical");
      Expect(Host(out_a, m * dim) == Host(out_b, m * dim),
             "hc_post_pre output identical");
      Expect(Host(post_a, m * hc) == Host(post_b, m * hc),
             "hc_post_pre post identical");
    }
}

// hy4_hc_decode: bit-identical to the kernels it replaces (rms_norm of y,
// hc_post_pre or hc_pre, rms_norm of the mix) at the model's width, with and
// without the post, norm weights and post output, for 1, 3 and 11 tokens.
void TestHcDecodeShape(uint32_t hc, uint32_t dim) {
  const uint32_t flat = hc * dim;
  const float eps = 1e-6f, hc_eps = 1e-6f, magnitude = 2.0f;
  const auto scale = Random(2, 0.5f, 1.5f);
  const auto base = Random(2 * hc);
  const auto wy = Random(dim, 0.5f, 1.5f), wx = Random(dim, 0.5f, 1.5f);
  for (uint32_t n : {1u, 3u, 11u})
    for (bool with_y : {true, false})
      for (bool layer : {true, false})
        for (bool weights : {true, false}) {
          const std::string what =
              "hc_decode hc=" + std::to_string(hc) +
              " dim=" + std::to_string(dim) + " n=" + std::to_string(n) +
              (with_y ? " post" : "") + (layer ? " layer" : " head") +
              (weights ? " weights" : "");
          const uint32_t n_mix = layer ? 2 * hc : hc;
          const auto fn = Random(n_mix * flat, -0.1f, 0.1f);
          const auto h = Random(n * flat, -2, 2), y = Random(n * dim, -3, 3);
          const auto post0 = Random(n * hc, 0, 2);
          const float* dwy = weights ? Device(wy) : nullptr;
          const float* dwx = weights ? Device(wx) : nullptr;
          // The kernels it replaces.
          float *y_a = Device(y), *h_a = Device(h), *p_a = Device(post0);
          float *x_a = Device(std::vector<float>(n * dim)),
                *o_a = Device(std::vector<float>(n * dim));
          bool ok = true;
          if (with_y) {
            ok &= hy4_rms_norm(y_a, dwy, y_a, n, dim, dim, eps, nullptr) == 0;
            ok &=
                hy4_hc_post_pre(y_a, p_a, h_a, Device(fn), Device(scale),
                                Device(base), x_a, layer ? p_a : nullptr, n, hc,
                                dim, eps, hc_eps, magnitude, nullptr) == 0;
          } else {
            ok &= hy4_hc_pre(h_a, Device(fn), Device(scale), Device(base), x_a,
                             layer ? p_a : nullptr, n, hc, dim, eps, hc_eps,
                             magnitude, nullptr) == 0;
          }
          ok &= hy4_rms_norm(x_a, dwx, o_a, n, dim, dim, eps, nullptr) == 0;
          // The fused boundary.
          float *y_b = Device(y), *h_b = Device(h), *p_b = Device(post0);
          float *x_b = Device(std::vector<float>(n * dim)),
                *o_b = Device(std::vector<float>(n * dim));
          ok &= hy4_hc_decode(with_y ? y_b : nullptr, dwy, p_b, h_b, Device(fn),
                              Device(scale), Device(base), x_b, o_b, dwx,
                              layer ? p_b : nullptr, n, hc, dim, eps, hc_eps,
                              magnitude, nullptr) == 0;
          Expect(ok, what + " status");
          Expect(Host(h_a, n * flat) == Host(h_b, n * flat),
                 what + " streams identical");
          Expect(Host(x_a, n * dim) == Host(x_b, n * dim),
                 what + " mix identical");
          Expect(Host(o_a, n * dim) == Host(o_b, n * dim),
                 what + " normed mix identical");
          Expect(Host(p_a, n * hc) == Host(p_b, n * hc),
                 what + " post identical");
          Expect(Host(y_b, n * dim) == y, what + " leaves y");
          // Batched fused boundary (hy4_hc_post_pre_norm): bit-identical to
          // hy4_hc_post_pre / hy4_hc_pre + hy4_rms_norm_half (including FP16).
          uint16_t* oh_a = Device(std::vector<uint16_t>(n * dim));
          Expect(hy4_rms_norm_half(x_a, dwx, o_a, oh_a, n, dim, dim, eps,
                                   nullptr) == 0,
                 what + " norm_half ref status");
          float *h_c = Device(h), *p_c = Device(post0);
          float *x_c = Device(std::vector<float>(n * dim)),
                *o_c = Device(std::vector<float>(n * dim));
          uint16_t* oh_c = Device(std::vector<uint16_t>(n * dim));
          Expect(
              hy4_hc_post_pre_norm(with_y ? y_a : nullptr, p_c, h_c, Device(fn),
                                   Device(scale), Device(base), x_c, o_c, oh_c,
                                   dwx, layer ? p_c : nullptr, n, hc, dim, eps,
                                   hc_eps, magnitude, nullptr) == 0,
              what + " post_pre_norm status");
          Expect(Host(h_a, n * flat) == Host(h_c, n * flat),
                 what + " post_pre_norm streams identical");
          Expect(Host(o_a, n * dim) == Host(o_c, n * dim),
                 what + " post_pre_norm f32 identical");
          Expect(Host(oh_a, n * dim) == Host(oh_c, n * dim),
                 what + " post_pre_norm f16 identical");
          Expect(Host(p_a, n * hc) == Host(p_c, n * hc),
                 what + " post_pre_norm post identical");
        }
}

// The model's shape (the fast kernels), and two the general ones take.
void TestHcDecode() {
  TestHcDecodeShape(4, 3072);
  TestHcDecodeShape(3, 96);
  TestHcDecodeShape(4, 3500);
}

void TestGemv() {
  const uint32_t m = 37, k = 256;
  for (uint32_t n : {1u, 3u, 11u}) {
    const auto x = Random(n * k);
    const auto w = Random(m * k);
    std::vector<uint16_t> wh(m * k);
    for (std::size_t i = 0; i < wh.size(); ++i)
      wh[i] = HalfBits(w[i]);
    for (int type : {HY4_TYPE_F32, HY4_TYPE_F16}) {
      float* y = Device(std::vector<float>(n * m));
      const void* dw = type == HY4_TYPE_F32 ? (const void*)Device(w)
                                            : (const void*)Device(wh);
      Expect(hy4_gemv_float(type, dw, Device(x), y, m, k, n, nullptr) == 0,
             "gemv_float status");
      std::vector<double> want(n * m, 0.0);
      for (uint32_t t = 0; t < n; ++t)
        for (uint32_t r = 0; r < m; ++r)
          for (uint32_t i = 0; i < k; ++i)
            want[t * m + r] +=
                (type == HY4_TYPE_F32 ? (double)w[r * k + i]
                                      : HalfValue(wh[r * k + i])) *
                x[t * k + i];
      Near(Host(y, n * m), want, 1e-5,
           std::string("gemv_float ") + (type == HY4_TYPE_F32 ? "f32" : "f16") +
               " n=" + std::to_string(n));
      // A multi-token call computes each token as a one-token call would.
      const auto many = Host(y, n * m);
      float* dx = Device(x);
      bool same = true;
      for (uint32_t t = 0; t < n; ++t) {
        float* y1 = Device(std::vector<float>(m));
        Expect(hy4_gemv_float(type, dw, dx + t * k, y1, m, k, 1, nullptr) == 0,
               "gemv_float one-token status");
        const auto one = Host(y1, m);
        same &= std::memcmp(one.data(), many.data() + t * m, m * 4) == 0;
      }
      Expect(same,
             "gemv_float tokens equal one-token calls n=" + std::to_string(n));
    }
  }
  Expect(hy4_gemv_float(HY4_TYPE_Q8_0, nullptr, nullptr, nullptr, 1, 8, 1,
                        nullptr) != 0,
         "gemv_float rejects other types");

  // Grouped Q8_0 with padded token and group strides: k = 96 takes the
  // generic kernel, 192 and 512 (wk_b, wv_b) the whole-block rows; m - 2
  // rows (a partial row group) the generic one again.
  for (auto [mk, kk] :
       {std::pair<uint32_t, uint32_t>{64, 96}, {64, 192}, {32, 512}}) {
    const uint32_t groups = 3, n = 10;
    const std::string shape =
        " m=" + std::to_string(mk) + " k=" + std::to_string(kk);
    const uint64_t x_grp = kk + 32, x_tok = groups * x_grp + 16, y_grp = mk + 8,
                   y_tok = groups * y_grp + 4;
    const auto w = RandomQ8_0(groups * mk * kk / 32);
    const auto x = Random(n * x_tok);
    float* y = Device(std::vector<float>(n * y_tok, 7.0f));
    Expect(hy4_gemv_q8_0_grouped(Device(w), Device(x), y, mk, kk, groups, n,
                                 x_tok, x_grp, y_tok, y_grp, nullptr) == 0,
           "gemv_q8_0_grouped status");
    std::vector<double> want(n * y_tok, 7.0);
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t g = 0; g < groups; ++g)
        for (uint32_t r = 0; r < mk; ++r) {
          double acc = 0;
          for (uint32_t i = 0; i < kk; ++i)
            acc += Q8Value(w, ((std::size_t)g * mk + r) * kk + i) *
                   x[t * x_tok + g * x_grp + i];
          want[t * y_tok + g * y_grp + r] = acc;
        }
    Near(Host(y, n * y_tok), want, 1e-5, "gemv_q8_0_grouped" + shape);
    {  // Each token as a one-token call computes it, also with a partial row
       // group (m = 62).
      for (const uint32_t m2 : {mk, mk - 2}) {
        auto* dw = Device(w);
        auto* dx = Device(x);
        float* many = Device(std::vector<float>(n * y_tok, 7.0f));
        Expect(hy4_gemv_q8_0_grouped(dw, dx, many, m2, kk, groups, n, x_tok,
                                     x_grp, y_tok, y_grp, nullptr) == 0,
               "gemv_q8_0_grouped many status");
        const auto hm = Host(many, n * y_tok);
        bool same = true;
        for (uint32_t t = 0; t < n; ++t) {
          float* one = Device(std::vector<float>(y_tok, 7.0f));
          Expect(
              hy4_gemv_q8_0_grouped(dw, dx + t * x_tok, one, m2, kk, groups, 1,
                                    x_tok, x_grp, y_tok, y_grp, nullptr) == 0,
              "gemv_q8_0_grouped one status");
          const auto ho = Host(one, y_tok);
          same &= std::memcmp(ho.data(), hm.data() + t * y_tok, y_tok * 4) == 0;
        }
        Expect(same, "gemv_q8_0_grouped tokens equal one-token calls" + shape +
                         " m2=" + std::to_string(m2));
      }
    }
  }

  // The prefill absorption at Hy4's shape (wk_b 512 x 192, rope 64), with a
  // partial token tile: [W . q_nope, q_rope] as binary16, q rounded to
  // binary16 first.
  {
    const uint32_t m = 512, nope = 192, n_rot = 64, hk = nope + n_rot,
                   heads = 2, nt = 77, row = m + n_rot;
    const auto aw = RandomQ8_0(heads * m * nope / 32);
    const auto aq = Random(nt * heads * hk);
    uint16_t* out = Device(std::vector<uint16_t>(nt * heads * row));
    const auto* daw = Device(aw);
    const auto* daq = Device(aq);
    Expect(
        hy4_mla_absorb(daw, daq, out, nt, heads, nope, n_rot, m, nullptr) == 0,
        "mla_absorb status");
    const auto got_bits = Host(out, nt * heads * row);
    std::vector<float> got(nt * heads * row);
    std::vector<double> want(nt * heads * row);
    for (uint32_t t = 0; t < nt; ++t)
      for (uint32_t h = 0; h < heads; ++h) {
        const float* qr = &aq[(t * heads + h) * hk];
        const std::size_t o = ((std::size_t)t * heads + h) * row;
        for (uint32_t r = 0; r < m; ++r) {
          double acc = 0;
          for (uint32_t i = 0; i < nope; ++i)
            acc += Q8Value(aw, ((std::size_t)h * m + r) * nope + i) *
                   HalfValue(HalfBits(qr[i]));
          want[o + r] = acc;
        }
        for (uint32_t i = 0; i < n_rot; ++i)
          want[o + m + i] = HalfValue(HalfBits(qr[nope + i]));
        for (uint32_t i = 0; i < row; ++i)
          got[o + i] = (float)HalfValue(got_bits[o + i]);
      }
    Near(got, want, 1e-3, "mla_absorb");
    {
      // Fused RoPE inside MlaAbsorb must be bit-identical to hy4_rope_3d +
      // hy4_mla_absorb for both 1D and 3D M-RoPE positions.
      std::vector<int32_t> pos(nt), pos_hw(2 * nt);
      for (uint32_t t = 0; t < nt; ++t) {
        pos[t] = (int32_t)(t * 17 + 3);
        pos_hw[2 * t] = (int32_t)(t * 5 + 1);
        pos_hw[2 * t + 1] = (int32_t)(t * 7 + 2);
      }
      int32_t* dpos = Device(pos);
      int32_t* dhw = Device(pos_hw);
      for (const int32_t* hw_ptr :
           {(const int32_t*)nullptr, (const int32_t*)dhw}) {
        float* dq_sep = Device(aq);
        uint16_t* out_sep = Device(std::vector<uint16_t>(nt * heads * row));
        uint16_t* out_fus = Device(std::vector<uint16_t>(nt * heads * row));
        Expect(
            hy4_rope_3d(dq_sep, dpos, hw_ptr, nt, heads, (uint64_t)heads * hk,
                        hk, nope, n_rot, 10000.0f, nullptr) == 0 &&
                hy4_mla_absorb(daw, dq_sep, out_sep, nt, heads, nope, n_rot, m,
                               nullptr) == 0 &&
                hy4_mla_absorb_rope(daw, daq, dpos, hw_ptr, 10000.0f, out_fus,
                                    nt, heads, nope, n_rot, m, nullptr) == 0,
            "mla_absorb_rope status");
        const auto hsep = Host(out_sep, nt * heads * row);
        const auto hfus = Host(out_fus, nt * heads * row);
        bool nope_exact = true;
        int max_rope_ulp = 0;
        for (uint32_t t = 0; t < nt; ++t)
          for (uint32_t h = 0; h < heads; ++h) {
            const std::size_t base_idx = ((std::size_t)t * heads + h) * row;
            for (uint32_t c = 0; c < m; ++c)
              nope_exact &= (hsep[base_idx + c] == hfus[base_idx + c]);
            for (uint32_t c = m; c < row; ++c) {
              const uint16_t a = hsep[base_idx + c], b = hfus[base_idx + c];
              if (a != b) {
                const int d =
                    (a & 0x8000u) == (b & 0x8000u)
                        ? std::abs((int)(a & 0x7fffu) - (int)(b & 0x7fffu))
                        : 1000;
                max_rope_ulp = std::max(max_rope_ulp, d);
              }
            }
          }
        Expect(nope_exact && max_rope_ulp <= 1,
               hw_ptr ? "mla_absorb_rope 3d matches"
                      : "mla_absorb_rope 1d matches");
        // Token-invariant: running one token at a time is bit-identical.
        uint16_t* out_one = Device(std::vector<uint16_t>(heads * row));
        const uint32_t check_t = 16;
        Expect(hy4_mla_absorb_rope(
                   daw, daq + (std::size_t)check_t * heads * hk, dpos + check_t,
                   hw_ptr ? hw_ptr + 2 * check_t : nullptr, 10000.0f, out_one,
                   1, heads, nope, n_rot, m, nullptr) == 0,
               "mla_absorb_rope single-token status");
        const auto hone = Host(out_one, heads * row);
        Expect(std::equal(hone.begin(), hone.end(),
                          hfus.begin() + (std::size_t)check_t * heads * row),
               hw_ptr ? "mla_absorb_rope 3d token-invariant"
                      : "mla_absorb_rope 1d token-invariant");
      }
      Expect(hy4_mla_absorb_rope(daw, daq, dpos, dhw, 10000.0f, out, nt, heads,
                                 nope, 32, m, nullptr) != 0,
             "mla_absorb_rope rejects 3d n_rot != 64");
    }
    Expect(hy4_mla_absorb(nullptr, nullptr, nullptr, 1, 1, nope, n_rot, 256,
                          nullptr) != 0,
           "mla_absorb rejects kv_lora 256");
  }
}

void TestRope() {
  const uint32_t n = 3, heads = 2, n_rot = 64, offset = 8, head_stride = 80,
                 tok_stride = heads * head_stride + 4;
  const float base = 10000.0f;
  const std::vector<int32_t> pos{0, 17, 4093};
  const std::vector<int32_t> hw{0, 0, 21, 5, 4090, 4100};
  const auto x = Random(n * tok_stride);
  auto reference = [&](bool three_d) {
    std::vector<double> want(x.begin(), x.end());
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t h = 0; h < heads; ++h)
        for (uint32_t i = 0; i < n_rot / 2; ++i) {
          int32_t p = pos[t];
          if (three_d && i < 30 && i % 3 != 0)
            p = hw[2 * t + (i % 3 - 1)];
          const double theta = p * std::pow((double)base, -2.0 * i / n_rot);
          const std::size_t at =
              t * tok_stride + h * head_stride + offset + 2 * i;
          want[at] = x[at] * std::cos(theta) - x[at + 1] * std::sin(theta);
          want[at + 1] = x[at] * std::sin(theta) + x[at + 1] * std::cos(theta);
        }
    return want;
  };
  float* a = Device(x);
  Expect(hy4_rope(a, Device(pos), n, heads, tok_stride, head_stride, offset,
                  n_rot, base, nullptr) == 0,
         "rope status");
  const auto rope = Host(a, x.size());
  Near(rope, reference(false), 2e-4, "rope");
  float* b = Device(x);
  Expect(hy4_rope_3d(b, Device(pos), Device(hw), n, heads, tok_stride,
                     head_stride, offset, n_rot, base, nullptr) == 0,
         "rope_3d status");
  Near(Host(b, x.size()), reference(true), 2e-4, "rope_3d");
  // Text positions: a null pos_hw, or pos_hw equal to pos, is hy4_rope.
  float* c = Device(x);
  (void)hy4_rope_3d(c, Device(pos), nullptr, n, heads, tok_stride, head_stride,
                    offset, n_rot, base, nullptr);
  Expect(Host(c, x.size()) == rope, "rope_3d without pos_hw equals rope");
  std::vector<int32_t> same;
  for (int32_t p : pos)
    same.insert(same.end(), {p, p});
  float* d = Device(x);
  (void)hy4_rope_3d(d, Device(pos), Device(same), n, heads, tok_stride,
                    head_stride, offset, n_rot, base, nullptr);
  Expect(Host(d, x.size()) == rope, "rope_3d at text positions equals rope");
  Expect(hy4_rope_3d(d, Device(pos), Device(same), n, heads, tok_stride,
                     head_stride, 0, 32, base, nullptr) != 0,
         "rope_3d rejects n_rot != 64");
}

// softmax(scale q.k, sink) . latent over the given key positions.
std::vector<double> MlaReference(const std::vector<float>& q,
                                 const std::vector<float>& cache, uint32_t ring,
                                 const std::vector<std::vector<int32_t>>& keys,
                                 const float* sinks, float scale,
                                 uint32_t heads, uint32_t dk, uint32_t dv) {
  const uint32_t n = (uint32_t)keys.size();
  std::vector<double> out(n * heads * dv, 0.0);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t h = 0; h < heads; ++h) {
      std::vector<double> s;
      double mx = sinks ? sinks[h] : -INFINITY;
      for (int32_t p : keys[t]) {
        double d = 0;
        for (uint32_t i = 0; i < dk; ++i)
          d += (double)q[(t * heads + h) * dk + i] * cache[(p % ring) * dk + i];
        s.push_back(d * scale);
        mx = std::max(mx, s.back());
      }
      double den = sinks ? std::exp(sinks[h] - mx) : 0.0;
      for (double& e : s)
        den += (e = std::exp(e - mx));
      for (std::size_t j = 0; j < s.size(); ++j)
        for (uint32_t c = 0; c < dv; ++c)
          out[(t * heads + h) * dv + c] +=
              s[j] / den * cache[(keys[t][j] % ring) * dk + c];
    }
  return out;
}

// Decode attention at Hy4's shape against the reference: spans of one key,
// of a split boundary and of more than 2,048 keys (larger splits), windows
// wrapping the ring, and selections with empty, future and repeated slots.
// A token's result is bitwise the same alone or in a pass, and selecting
// every visible key gives the causal result bitwise.
// The decode MLA's fused prep and query rope: bit for bit what the norms,
// ropes and copy they replace compute, with 1-D and 3-D positions.
void TestMlaPrep() {
  const uint32_t n = 3, q_lora = 1024, kv_lora = 512, n_rot = 64,
                 dk = kv_lora + n_rot, heads = 8, head_k = 192,
                 nope = head_k - n_rot;
  const float base = 10000.0f, eps = 1e-6f;
  const std::vector<int32_t> pos = {5, 900, 70000};
  const std::vector<int32_t> hw = {1, 2, 30, 40, 7, 9};
  const auto qn = Random(q_lora, 0.5f, 1.5f), kn = Random(kv_lora, 0.5f, 1.5f);
  for (bool three_d : {false, true}) {
    const int32_t* dhw = three_d ? Device(hw) : nullptr;
    const auto qr = Random(n * q_lora, -3, 3), kva = Random(n * dk, -3, 3);
    float *qa = Device(qr), *ka = Device(kva), *qb = Device(qr),
          *kb = Device(kva);
    bool ok =
        hy4_rms_norm(qa, Device(qn), qa, n, q_lora, q_lora, eps, nullptr) ==
            0 &&
        hy4_rms_norm(ka, Device(kn), ka, n, kv_lora, dk, eps, nullptr) == 0 &&
        hy4_rope_3d(ka, Device(pos), dhw, n, 1, dk, 0, kv_lora, n_rot, base,
                    nullptr) == 0;
    ok &= hy4_mla_prep(qb, Device(qn), q_lora, kb, Device(kn), kv_lora, dk,
                       Device(pos), dhw, n_rot, base, eps, n, nullptr) == 0;
    Expect(ok, "mla_prep status");
    Expect(Host(qa, n * q_lora) == Host(qb, n * q_lora),
           std::string("mla_prep query latent") + (three_d ? " 3-D" : ""));
    Expect(Host(ka, n * dk) == Host(kb, n * dk),
           std::string("mla_prep key latent") + (three_d ? " 3-D" : ""));

    const auto q = Random(n * heads * head_k, -3, 3);
    const auto full = Random(n * heads * dk);
    float *q1 = Device(q), *q2 = Device(q), *f1 = Device(full),
          *f2 = Device(full);
    ok = hy4_rope_3d(q1, Device(pos), dhw, n, heads, heads * head_k, head_k,
                     nope, n_rot, base, nullptr) == 0 &&
         hy4_copy_2d(f1 + kv_lora, dk, q1 + nope, head_k, n_rot, n * heads,
                     nullptr) == 0;
    ok &= hy4_rope_3d_copy(q2, Device(pos), dhw, n, heads, heads * head_k,
                           head_k, nope, n_rot, base, f2 + kv_lora, heads * dk,
                           dk, nullptr) == 0;
    Expect(ok, "rope_3d_copy status");
    Expect(Host(q1, n * heads * head_k) == Host(q2, n * heads * head_k),
           std::string("rope_3d_copy rows") + (three_d ? " 3-D" : ""));
    Expect(Host(f1, n * heads * dk) == Host(f2, n * heads * dk),
           std::string("rope_3d_copy copies") + (three_d ? " 3-D" : ""));
  }
}

void TestMlaAttention() {
  const uint32_t dk = 576, dv = 512, ring = 2600;
  const float scale = 1.0f / 16.0f;
  // Binary16 cache rows; the reference reads their exact values.
  auto cache = Random(ring * dk, -1, 1);
  std::vector<uint16_t> cbits(cache.size());
  for (std::size_t i = 0; i < cache.size(); ++i) {
    cbits[i] = HalfBits(cache[i]);
    cache[i] = (float)HalfValue(cbits[i]);
  }
  uint16_t* dc = Device(cbits);
  auto run = [&](const std::vector<float>& q, const std::vector<int32_t>& pos,
                 uint32_t ring_used, uint32_t window,
                 const std::vector<int32_t>& sel, uint32_t n_sel,
                 const std::vector<float>& sinks, uint32_t heads) {
    const uint32_t n = (uint32_t)pos.size();
    const uint64_t work = hy4_mla_attention_work(n, heads, n_sel);
    float* dw = Device(std::vector<float>(work));
    float* out = Device(std::vector<float>(n * heads * dv));
    Expect(hy4_mla_attention(Device(q), dc, ring_used, Device(pos), window,
                             sel.empty() ? nullptr : Device(sel), n_sel,
                             sinks.empty() ? nullptr : Device(sinks), scale,
                             out, n, heads, dk, dv, dw, work, nullptr) == 0,
           "mla_attention status");
    return Host(out, n * heads * dv);
  };
  auto alone = [&](const std::vector<float>& q, const std::vector<int32_t>& pos,
                   uint32_t ring_used, uint32_t window,
                   const std::vector<int32_t>& sel, uint32_t n_sel,
                   const std::vector<float>& sinks, uint32_t heads) {
    std::vector<float> all;
    for (std::size_t t = 0; t < pos.size(); ++t) {
      const std::vector<float> qt(q.begin() + t * heads * dk,
                                  q.begin() + (t + 1) * heads * dk);
      const std::vector<int32_t> st =
          sel.empty() ? sel
                      : std::vector<int32_t>(sel.begin() + t * n_sel,
                                             sel.begin() + (t + 1) * n_sel);
      const auto o =
          run(qt, {pos[t]}, ring_used, window, st, n_sel, sinks, heads);
      all.insert(all.end(), o.begin(), o.end());
    }
    return all;
  };
  for (uint32_t window : {0u, 512u}) {
    const uint32_t heads = window ? 64 : 32;
    const uint32_t ring_used = window ? 700 : ring;
    const std::vector<int32_t> pos =
        window ? std::vector<int32_t>{0, 40, 1500, 2899}
               : std::vector<int32_t>{0, 31, 32, 2500};
    const uint32_t n = (uint32_t)pos.size();
    const auto q = Random(n * heads * dk, -1, 1);
    const auto sinks = Random(heads, -1, 1);
    for (bool sink : {true, false}) {
      const std::vector<float> sk = sink ? sinks : std::vector<float>{};
      std::vector<std::vector<int32_t>> keys(n);
      for (uint32_t t = 0; t < n; ++t)
        for (int32_t p = window ? std::max(0, pos[t] - (int32_t)window + 1) : 0;
             p <= pos[t]; ++p)
          keys[t].push_back(p);
      const auto got = run(q, pos, ring_used, window, {}, 0, sk, heads);
      const std::string what = "mla_attention window " +
                               std::to_string(window) + (sink ? " sinks" : "");
      Near(got,
           MlaReference(q, cache, ring_used, keys,
                        sink ? sinks.data() : nullptr, scale, heads, dk, dv),
           1e-5, what);
      Expect(got == alone(q, pos, ring_used, window, {}, 0, sk, heads),
             what + " equals one-token calls");
    }
  }
  // Selections: shuffled positions with -1, future and repeated slots; the
  // last token selects every key at or below its position.
  const uint32_t heads = 32, n_sel = 2048;
  const std::vector<int32_t> pos{100, 2000, 2400};
  const uint32_t n = (uint32_t)pos.size();
  std::vector<int32_t> sel(n * n_sel, -1);
  std::vector<std::vector<int32_t>> keys(n);
  for (uint32_t t = 0; t < n; ++t) {
    std::vector<int32_t> pick;
    if (t + 1 < n) {
      for (int32_t p = 0; p <= pos[t] + 20; p += 3)
        pick.push_back(p);
      pick.push_back(pos[t]);
      pick.push_back(6);  // repeated
    } else {
      for (int32_t p = pos[t] - (int32_t)n_sel + 1; p <= pos[t]; ++p)
        pick.push_back(p);
    }
    std::shuffle(pick.begin(), pick.end(), g_rng);
    pick.resize(std::min<std::size_t>(pick.size(), n_sel - 10));
    for (std::size_t i = 0; i < pick.size(); ++i)
      sel[t * n_sel + i] = pick[i];
    std::set<int32_t> uniq;
    for (int32_t p : pick)
      if (p <= pos[t])
        uniq.insert(p);
    keys[t].assign(uniq.begin(), uniq.end());
  }
  const auto q = Random(n * heads * dk, -1, 1);
  const auto sinks = Random(heads, -1, 1);
  const auto got = run(q, pos, ring, 0, sel, n_sel, sinks, heads);
  Near(got,
       MlaReference(q, cache, ring, keys, sinks.data(), scale, heads, dk, dv),
       1e-5, "mla_attention selection");
  Expect(got == alone(q, pos, ring, 0, sel, n_sel, sinks, heads),
         "mla_attention selection equals one-token calls");
  // Selecting every visible key equals no selection (positions 0 .. pos).
  const std::vector<int32_t> p1{1000};
  std::vector<int32_t> every(n_sel, -1);
  for (int32_t p = 0; p <= p1[0]; ++p)
    every[(p * 7) % 1003] = p;  // shuffled slots
  const std::vector<float> q1(q.begin(), q.begin() + heads * dk);
  Expect(run(q1, p1, ring, 0, every, n_sel, sinks, heads) ==
             run(q1, p1, ring, 0, {}, 0, sinks, heads),
         "mla_attention selecting every key equals the causal span");
  Expect(hy4_mla_attention(nullptr, dc, ring, nullptr, 0, nullptr, 0, nullptr,
                           scale, nullptr, 1, heads, 96, 64, nullptr, 0,
                           nullptr) != 0,
         "mla_attention rejects other shapes");
}

// The matrix-core prefill attention against the same reference, at Hy4's
// shape: full causal spans, a gathered window starting past position 0, and
// indexer selections with empty, future and out-of-window slots.
void TestMlaPrefill() {
  const uint32_t heads = 32, dk = 576, dv = 512, ring = 400;
  const float scale = 1.0f / 24.0f;
  const auto cache = Random(ring * dk, -1, 1);
  const auto sinks = Random(heads, -1, 1);
  const std::vector<int32_t> pos{0, 31, 32, 150, 299};
  const uint32_t n = (uint32_t)pos.size();
  auto q = Random(n * heads * dk, -1, 1);
  std::vector<uint16_t> qbits(q.size());
  for (std::size_t i = 0; i < q.size(); ++i) {
    qbits[i] = HalfBits(q[i]);
    q[i] = (float)HalfValue(qbits[i]);
  }
  auto* dq = Device(qbits);
  // The binary16 cache rows, as hy4_store_rows_half writes them.
  std::vector<uint16_t> cbits(cache.size());
  for (std::size_t i = 0; i < cache.size(); ++i)
    cbits[i] = HalfBits(cache[i]);
  auto* dc = Device(cbits);
  auto* dp = Device(pos);
  auto* ds = Device(sinks);
  const auto run = [&](uint32_t ring_used, int32_t lo, uint32_t window,
                       const std::vector<int32_t>* sel, uint32_t n_sel,
                       bool sink,
                       const std::vector<std::vector<int32_t>>& want_keys,
                       const std::string& what) -> std::vector<uint16_t> {
    auto* out = Device(std::vector<uint16_t>(n * heads * dv));
    Expect(hy4_mla_prefill(dq, dc, ring_used, lo, dp, window,
                           sel ? Device(*sel) : nullptr, n_sel,
                           sink ? ds : nullptr, scale, out, n, heads, dk, dv,
                           nullptr) == 0,
           what + " status");
    const auto bits = Host(out, n * heads * dv);
    std::vector<float> got(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i)
      got[i] = (float)HalfValue(bits[i]);
    Near(got,
         MlaReference(q, cache, ring_used, want_keys,
                      sink ? sinks.data() : nullptr, scale, heads, dk, dv),
         4e-3, what);
    return bits;
  };
  std::vector<uint16_t> causal_sinks;
  for (bool sink : {true, false}) {
    std::vector<std::vector<int32_t>> keys(n);
    for (uint32_t t = 0; t < n; ++t)
      for (int32_t k = 0; k <= pos[t]; ++k)
        keys[t].push_back(k);
    const auto bits =
        run(ring, 0, 0, nullptr, 0, sink, keys,
            std::string("mla_prefill causal") + (sink ? " sinks" : ""));
    if (sink)
      causal_sinks = bits;
  }
  {
    // Window 64 from position 20 (positions below 20 are never read: token 0
    // sees none and keeps only the sink), in a 256-row ring that position
    // 299's window wraps.
    const int32_t lo = 20;
    const uint32_t window = 64;
    std::vector<std::vector<int32_t>> keys(n);
    for (uint32_t t = 0; t < n; ++t)
      for (int32_t k = std::max(lo, pos[t] - (int32_t)window + 1); k <= pos[t];
           ++k)
        keys[t].push_back(k);
    run(256, lo, window, nullptr, 0, true, keys, "mla_prefill window");
  }
  {
    const uint32_t n_sel = 40;
    std::vector<int32_t> sel(n * n_sel, -1);
    std::vector<std::vector<int32_t>> keys(n);
    std::uniform_int_distribution<int32_t> any(0, ring - 1);
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t i = 0; i < n_sel; ++i) {
        if (i % 5 == 4)
          continue;  // empty slot
        const int32_t k = any(g_rng);
        sel[t * n_sel + i] = k;
        if (k <= pos[t] && pos[t] >= (int32_t)n_sel)
          keys[t].push_back(k);  // a future key is skipped
      }
    // A token below position n_sel selects every earlier position, so it
    // reads them in causal order whatever its selection row holds.
    for (uint32_t t = 0; t < n; ++t)
      for (int32_t k = 0; pos[t] < (int32_t)n_sel && k <= pos[t]; ++k)
        keys[t].push_back(k);
    const auto bits =
        run(ring, 0, 0, &sel, n_sel, true, keys, "mla_prefill selection");
    int differ = 0;
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t i = 0; pos[t] < (int32_t)n_sel && i < heads * dv; ++i)
        differ += bits[t * heads * dv + i] != causal_sinks[t * heads * dv + i];
    Expect(differ == 0, "mla_prefill selection below n_sel matches causal (" +
                            std::to_string(differ) + ")");
  }
  {  // 64-head causal + sparse selection (MlaPrefill64<64>).
    const uint32_t h64 = 64, n_sel = 40;
    auto q64 = Random(n * h64 * dk, -1, 1);
    std::vector<uint16_t> q64bits(q64.size());
    for (std::size_t i = 0; i < q64.size(); ++i) {
      q64bits[i] = HalfBits(q64[i]);
      q64[i] = (float)HalfValue(q64bits[i]);
    }
    const auto s64 = Random(h64, -1, 1);
    std::vector<int32_t> sel(n * n_sel, -1);
    std::vector<std::vector<int32_t>> keys(n);
    std::uniform_int_distribution<int32_t> any(0, ring - 1);
    for (uint32_t t = 0; t < n; ++t) {
      if (pos[t] < (int32_t)n_sel) {
        for (int32_t k = 0; k <= pos[t]; ++k)
          keys[t].push_back(k);
      } else {
        for (uint32_t i = 0; i < n_sel; ++i) {
          if (i % 5 == 4)
            continue;
          const int32_t k = any(g_rng);
          sel[t * n_sel + i] = k;
          if (k <= pos[t])
            keys[t].push_back(k);
        }
      }
    }
    auto* out64 = Device(std::vector<uint16_t>(n * h64 * dv));
    Expect(hy4_mla_prefill(Device(q64bits), dc, ring, 0, dp, 0, Device(sel),
                           n_sel, Device(s64), scale, out64, n, h64, dk, dv,
                           nullptr) == 0,
           "mla_prefill 64h sparse status");
    const auto bits64 = Host(out64, n * h64 * dv);
    std::vector<float> got64(bits64.size());
    for (std::size_t i = 0; i < bits64.size(); ++i)
      got64[i] = (float)HalfValue(bits64[i]);
    Near(got64,
         MlaReference(q64, cache, ring, keys, s64.data(), scale, h64, dk, dv),
         4e-3, "mla_prefill 64h sparse");
  }
  Expect(hy4_mla_prefill(dq, dc, ring, 0, dp, 0, nullptr, 0, ds, scale, nullptr,
                         n, 24, dk, dv, nullptr) != 0,
         "mla_prefill rejects 24 heads");
}

void TestRows() {
  const uint32_t ring = 6, dim = 40, n = 4;
  const uint64_t src_stride = 48;
  const auto src = Random(n * src_stride);
  const auto start = Random(ring * dim);
  const std::vector<int32_t> pos{4, 5, 6, 7};  // 6 and 7 wrap to rows 0 and 1
  float* ring_rows = Device(start);
  Expect(hy4_store_rows(Device(src), src_stride, ring_rows, ring, Device(pos),
                        n, dim, nullptr) == 0,
         "store_rows status");
  std::vector<double> want(start.begin(), start.end());
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t c = 0; c < dim; ++c)
      want[(pos[t] % ring) * dim + c] = src[t * src_stride + c];
  Near(Host(ring_rows, ring * dim), want, 0, "store_rows");

  // The same rows into a binary16 ring: each value rounded once.
  auto* half_rows = Device(std::vector<uint16_t>(ring * dim));
  Expect(hy4_store_rows_half(Device(src), src_stride, half_rows, ring,
                             Device(pos), n, dim, nullptr) == 0,
         "store_rows_half status");
  const auto half_stored = Host(half_rows, ring * dim);
  bool rounded = true;
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t c = 0; c < dim; ++c)
      rounded = rounded && half_stored[(pos[t] % ring) * dim + c] ==
                               HalfBits(src[t * src_stride + c]);
  Expect(rounded, "store_rows_half");

  const std::vector<int32_t> idx{7, -1, 2, 9, 5};
  const int32_t limit = 7;
  const uint32_t mask_rows = 2, n_keys = 8;
  float* gathered = Device(std::vector<float>(idx.size() * dim));
  float* mask = Device(std::vector<float>(mask_rows * n_keys, 3.0f));
  Expect(hy4_gather_indexed(half_rows, ring, Device(idx), (uint32_t)idx.size(),
                            limit, dim, gathered, mask, mask_rows, n_keys,
                            nullptr) == 0,
         "gather_indexed status");
  std::vector<double> g(idx.size() * dim, 0.0), m(mask_rows * n_keys, 0.0);
  for (uint32_t r = 0; r < idx.size(); ++r) {
    const bool ok = idx[r] >= 0 && idx[r] <= limit;
    for (uint32_t c = 0; c < dim; ++c)
      g[r * dim + c] =
          ok ? HalfValue(half_stored[(idx[r] % ring) * dim + c]) : 0.0;
    for (uint32_t t = 0; t < mask_rows; ++t)
      m[t * n_keys + r] = ok ? 0.0 : -INFINITY;
  }
  Near(Host(gathered, idx.size() * dim), g, 0, "gather_indexed rows");
  Near(Host(mask, mask_rows * n_keys), m, 0, "gather_indexed mask");
}

void TestElementwise() {
  const uint32_t rows = 6, dim = 100;
  const uint64_t count = rows * dim;
  const auto a = Random(count, -6, 6), b = Random(count, -6, 6);
  {
    float* x = Device(a);
    Expect(hy4_sigmoid_mul(x, Device(b), count, nullptr) == 0,
           "sigmoid_mul status");
    std::vector<double> want(count);
    for (uint64_t i = 0; i < count; ++i)
      want[i] = a[i] * Sigmoid(b[i]);
    Near(Host(x, count), want, 1e-6, "sigmoid_mul");
  }
  const auto rw = Random(rows, 0, 1);
  for (float limit : {0.0f, 3.5f}) {
    for (bool weighted : {false, true}) {
      float* y = Device(std::vector<float>(count));
      Expect(hy4_swiglu(Device(a), Device(b), weighted ? Device(rw) : nullptr,
                        y, rows, dim, limit, nullptr) == 0,
             "swiglu status");
      std::vector<double> want(count);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < dim; ++c) {
          double g = a[r * dim + c], u = b[r * dim + c];
          if (limit > 0) {
            g = std::min(g, (double)limit);
            u = std::clamp(u, -(double)limit, (double)limit);
          }
          want[r * dim + c] = g * Sigmoid(g) * u * (weighted ? rw[r] : 1.0);
        }
      Near(Host(y, count), want, 1e-6,
           "swiglu limit " + std::to_string(limit) +
               (weighted ? " weighted" : ""));
    }
  }
  {
    float* x = Device(a);
    Expect(hy4_add(x, Device(b), x, count, nullptr) == 0, "add status");
    std::vector<double> want(count);
    for (uint64_t i = 0; i < count; ++i)
      want[i] = (double)a[i] + b[i];
    Near(Host(x, count), want, 1e-7, "add in place");
  }
  {
    const uint32_t n = 2, k = 3;
    float* out = Device(std::vector<float>(n * dim));
    Expect(hy4_sum_slots(Device(a), out, n, k, dim, nullptr) == 0,
           "sum_slots status");
    std::vector<double> want(n * dim, 0.0);
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t s = 0; s < k; ++s)
        for (uint32_t c = 0; c < dim; ++c)
          want[t * dim + c] += a[(t * k + s) * dim + c];
    Near(Host(out, n * dim), want, 1e-6, "sum_slots");
  }
  {
    const uint32_t n = 2, per = 3;
    const auto bias = Random(per * dim);
    float* x = Device(a);
    Expect(hy4_add_bias_rows(x, Device(bias), n, per, dim, nullptr) == 0,
           "add_bias_rows status");
    std::vector<double> want(a.begin(), a.end());
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t r = 0; r < per; ++r)
        for (uint32_t c = 0; c < dim; ++c)
          want[(t * per + r) * dim + c] += bias[r * dim + c];
    Near(Host(x, count), want, 1e-7, "add_bias_rows");
  }
  {
    const uint64_t period = 150;
    const auto c = Random(period);
    float* x = Device(a);
    Expect(hy4_mul_add(x, Device(b), Device(c), count, period, nullptr) == 0,
           "mul_add status");
    std::vector<double> want(count);
    for (uint64_t i = 0; i < count; ++i)
      want[i] = a[i] + (double)b[i] * c[i % period];
    Near(Host(x, count), want, 1e-6, "mul_add");
  }
}

void TestArgmax() {
  float* work = Device(std::vector<float>(hy4_argmax_work_floats()));
  int32_t* out = Device(std::vector<int32_t>(1));
  auto check = [&](const std::vector<float>& x, const std::string& what) {
    Expect(hy4_argmax(Device(x), (uint32_t)x.size(), work, out, nullptr) == 0,
           what + " status");
    int32_t want = 0;
    auto key = [&](std::size_t i) {
      return std::isnan(x[i]) ? -INFINITY : x[i];
    };
    for (std::size_t i = 1; i < x.size(); ++i)
      if (key(i) > key(want))
        want = (int32_t)i;
    Expect(Host(out, 1)[0] == want, what);
  };
  // The Hy4 vocabulary: a tie across blocks goes to the lower index.
  auto x = Random(120832, -4, 4);
  x[77001] = x[501] = 9.0f;
  x[3] = NAN;
  check(x, "argmax tie");
  x[64000] = INFINITY;
  check(x, "argmax inf");
  // Most blocks hold only -inf; NaN never wins.
  std::vector<float> sparse(5000, -INFINITY);
  sparse[17] = NAN;
  sparse[4999] = 1.0f;
  check(sparse, "argmax sparse");
  check(std::vector<float>(300, -INFINITY), "argmax all -inf");
  check(Random(1), "argmax one");
}

void TestQuantizeHalf() {
  const uint64_t blocks = 3000;
  std::vector<uint16_t> src(blocks * 32);
  std::vector<float> values(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    const _Float16 h = (_Float16)Random(1, -3, 3)[0];
    std::memcpy(&src[i], &h, 2);
    values[i] = (float)h;
  }
  for (int i = 0; i < 32; ++i) {  // an all-zero block
    src[32 + i] = 0;
    values[32 + i] = 0.0f;
  }
  BlockQ8_0* out = Device(std::vector<BlockQ8_0>(blocks));
  Expect(hy4_quantize_q8_0_half(Device(src), blocks, out, nullptr) == 0,
         "quantize_q8_0_half status");
  const auto got = Host(out, blocks);
  int mismatches = 0;
  for (uint64_t b = 0; b < blocks; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i)
      amax = std::max(amax, std::fabs(values[b * 32 + i]));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    const _Float16 dh = (_Float16)d;
    uint16_t dbits;
    std::memcpy(&dbits, &dh, 2);
    mismatches += got[b].d != dbits;
    for (int i = 0; i < 32; ++i)
      mismatches +=
          got[b].qs[i] != (int8_t)std::nearbyint(values[b * 32 + i] * inv);
  }
  Expect(mismatches == 0,
         "quantize_q8_0_half (" + std::to_string(mismatches) + " mismatches)");
}

// The same blocks over bfloat16 weights, the LM head of a trunk quantized
// with BF16 matrices.
void TestQuantizeBf16() {
  const uint64_t blocks = 3000;
  std::vector<uint16_t> src(blocks * 32);
  std::vector<float> values(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    uint32_t u;
    const float x = Random(1, -3, 3)[0];
    std::memcpy(&u, &x, 4);
    // Round to the nearest bfloat16, then widen back as the kernel does.
    const uint16_t bits =
        static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    src[i] = bits;
    const uint32_t widened = static_cast<uint32_t>(bits) << 16;
    std::memcpy(&values[i], &widened, 4);
  }
  for (int i = 0; i < 32; ++i) {  // an all-zero block
    src[32 + i] = 0;
    values[32 + i] = 0.0f;
  }
  BlockQ8_0* out = Device(std::vector<BlockQ8_0>(blocks));
  Expect(hy4_quantize_q8_0_bf16(Device(src), blocks, out, nullptr) == 0,
         "quantize_q8_0_bf16 status");
  const auto got = Host(out, blocks);
  int mismatches = 0;
  for (uint64_t b = 0; b < blocks; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i)
      amax = std::max(amax, std::fabs(values[b * 32 + i]));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    const _Float16 dh = (_Float16)d;
    uint16_t dbits;
    std::memcpy(&dbits, &dh, 2);
    mismatches += got[b].d != dbits;
    for (int i = 0; i < 32; ++i)
      mismatches +=
          got[b].qs[i] != (int8_t)std::nearbyint(values[b * 32 + i] * inv);
  }
  Expect(mismatches == 0,
         "quantize_q8_0_bf16 (" + std::to_string(mismatches) + " mismatches)");
}

// ggml's make_qkx2_quants(32, 15, x, w, L, &the_min, Laux, -1, 0.1, 20,
// false) and quantize_row_q4_K_ref, in single precision without
// contraction, as the reference for hy4_quantize_q4_k_*.
float RefQkx2(const float* x, const float* w, uint8_t* L, float* the_min) {
#pragma clang fp contract(off)
  float min = x[0], max = x[0], sum_w = w[0], sum_x = sum_w * x[0];
  for (int i = 1; i < 32; ++i) {
    min = std::min(min, x[i]);
    max = std::max(max, x[i]);
    sum_w += w[i];
    sum_x += w[i] * x[i];
  }
  if (min > 0.0f)
    min = 0.0f;
  if (max == min) {
    std::fill(L, L + 32, 0);
    *the_min = -min;
    return 0.0f;
  }
  float iscale = 15.0f / (max - min);
  float scale = 1.0f / iscale;
  float best_error = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const int l = (int)std::nearbyint(iscale * (x[i] - min));
    L[i] = (uint8_t)std::max(0, std::min(15, l));
    const float diff = scale * L[i] + min - x[i];
    best_error += w[i] * (diff * diff);
  }
  uint8_t laux[32];
  for (int is = 0; is <= 20; ++is) {
    iscale = (-1.0f + 0.1f * is + 15.0f) / (max - min);
    float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const int l = (int)std::nearbyint(iscale * (x[i] - min));
      laux[i] = (uint8_t)std::max(0, std::min(15, l));
      sum_l += w[i] * laux[i];
      sum_l2 += w[i] * laux[i] * laux[i];
      sum_xl += w[i] * laux[i] * x[i];
    }
    const float det = sum_w * sum_l2 - sum_l * sum_l;
    if (det <= 0.0f)
      continue;
    float this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
    float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
    if (this_min > 0.0f) {
      this_min = 0.0f;
      this_scale = sum_xl / sum_l2;
    }
    float error = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float diff = this_scale * laux[i] + this_min - x[i];
      error += w[i] * (diff * diff);
    }
    if (error < best_error) {
      std::copy(laux, laux + 32, L);
      best_error = error;
      scale = this_scale;
      min = this_min;
    }
  }
  *the_min = -min;
  return scale;
}

std::vector<uint8_t> RefQ4K(const float* x) {
#pragma clang fp contract(off)
  uint8_t L[256];
  float scales[8], mins[8], max_scale = 0.0f, max_min = 0.0f;
  for (int j = 0; j < 8; ++j) {
    float sum_x2 = 0.0f;
    for (int l = 0; l < 32; ++l)
      sum_x2 += x[32 * j + l] * x[32 * j + l];
    const float av_x = std::sqrt(sum_x2 / 32.0f);
    float w[32];
    for (int l = 0; l < 32; ++l)
      w[l] = av_x + std::fabs(x[32 * j + l]);
    scales[j] = RefQkx2(x + 32 * j, w, L + 32 * j, &mins[j]);
    max_scale = std::max(max_scale, scales[j]);
    max_min = std::max(max_min, mins[j]);
  }
  const float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
  const float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
  std::vector<uint8_t> out(144, 0);
  uint8_t* sc = out.data() + 4;
  for (int j = 0; j < 8; ++j) {
    const uint8_t ls =
        (uint8_t)std::min(63, (int)std::nearbyint(inv_scale * scales[j]));
    const uint8_t lm =
        (uint8_t)std::min(63, (int)std::nearbyint(inv_min * mins[j]));
    if (j < 4) {
      sc[j] = ls;
      sc[j + 4] = lm;
    } else {
      sc[j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
      sc[j - 4] |= (uint8_t)((ls >> 4) << 6);
      sc[j] |= (uint8_t)((lm >> 4) << 6);
    }
  }
  const _Float16 d16 = (_Float16)(max_scale / 63.0f);
  const _Float16 dmin16 = (_Float16)(max_min / 63.0f);
  std::memcpy(out.data(), &d16, 2);
  std::memcpy(out.data() + 2, &dmin16, 2);
  for (int j = 0; j < 8; ++j) {
    const uint8_t s =
        j < 4 ? sc[j] & 63
              : (uint8_t)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
    const uint8_t m = j < 4 ? sc[j + 4] & 63
                            : (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    const float d = (float)d16 * s;
    if (d == 0.0f)
      continue;  // keeps make_qkx2_quants' codes
    const float dm = (float)dmin16 * m;
    for (int i = 0; i < 32; ++i) {
      const int l = (int)std::nearbyint((x[32 * j + i] + dm) / d);
      L[32 * j + i] = (uint8_t)std::max(0, std::min(15, l));
    }
  }
  uint8_t* q = out.data() + 16;
  for (int j = 0; j < 256; j += 64, q += 32)
    for (int l = 0; l < 32; ++l)
      q[l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
  return out;
}

// hy4_quantize_q4_k_half byte for byte against ggml's reference, with a
// sub-block whose scale rounds to 0 next to its neighbours and an all-zero
// super-block.
void TestQuantizeQ4KGgml() {
  const uint64_t superblocks = 600;
  std::vector<uint16_t> src(superblocks * 256);
  std::vector<float> values(src.size());
  const auto r = Random(src.size(), -3, 3);
  for (std::size_t i = 0; i < src.size(); ++i) {
    float v = r[i];
    if (i / 32 % 8 == 3 && i / 256 % 5 == 1)
      v *= 1e-4f;  // tiny sub-block: its 6-bit scale rounds to 0
    if (i / 256 == 7)
      v = 0.0f;
    const _Float16 h = (_Float16)v;
    std::memcpy(&src[i], &h, 2);
    values[i] = (float)h;
  }
  auto* out = Device(std::vector<uint8_t>(superblocks * 144));
  Expect(hy4_quantize_q4_k_half(Device(src), superblocks, out, nullptr) == 0,
         "quantize_q4_k_half status");
  const auto got = Host(out, superblocks * 144);
  int mismatches = 0;
  for (uint64_t b = 0; b < superblocks; ++b) {
    const auto want = RefQ4K(values.data() + b * 256);
    for (int i = 0; i < 144; ++i)
      mismatches += got[b * 144 + i] != want[i];
  }
  Expect(mismatches == 0, "quantize_q4_k_half (" + std::to_string(mismatches) +
                              " byte mismatches)");
}

void TestGatherRows() {
  const uint32_t rows = 50, words = 816;  // a 3,072-wide Q8_0 row
  std::vector<uint32_t> src(rows * words);
  for (std::size_t i = 0; i < src.size(); ++i)
    src[i] = (uint32_t)(i * 2654435761u);
  const std::vector<int32_t> ids = {49, 0, 7, 7, 31};
  uint32_t* dst = Device(std::vector<uint32_t>(ids.size() * words));
  Expect(hy4_gather_rows(Device(src), words * 4, Device(ids),
                         (uint32_t)ids.size(), dst, nullptr) == 0,
         "gather_rows status");
  const auto got = Host(dst, ids.size() * words);
  int mismatches = 0;
  for (std::size_t r = 0; r < ids.size(); ++r)
    for (uint32_t w = 0; w < words; ++w)
      mismatches += got[r * words + w] != src[ids[r] * words + w];
  Expect(mismatches == 0,
         "gather_rows (" + std::to_string(mismatches) + " mismatches)");
}

void TestRoute() {
  const uint32_t n = 3, experts = 192, k = 8;
  const float scale = 2.5f;
  const auto logits = Random(n * experts, -4, 4);
  const auto bias = Random(experts, -0.2f, 0.2f);
  for (int norm : {1, 0}) {
    int32_t* ids = Device(std::vector<int32_t>(n * k));
    float* weights = Device(std::vector<float>(n * k));
    Expect(hy4_route(Device(logits), Device(bias), ids, weights, n, experts, k,
                     norm, scale, nullptr) == 0,
           "route status");
    std::vector<int32_t> want_ids(n * k);
    std::vector<double> want_w(n * k);
    for (uint32_t t = 0; t < n; ++t) {
      std::vector<int32_t> order(experts);
      std::iota(order.begin(), order.end(), 0);
      auto sel = [&](int32_t e) {
        return Sigmoid(logits[t * experts + e]) + bias[e];
      };
      std::stable_sort(order.begin(), order.end(),
                       [&](int32_t x, int32_t y) { return sel(x) > sel(y); });
      double sum = 0;
      for (uint32_t s = 0; s < k; ++s)
        sum += Sigmoid(logits[t * experts + order[s]]);
      for (uint32_t s = 0; s < k; ++s) {
        want_ids[t * k + s] = order[s];
        want_w[t * k + s] = Sigmoid(logits[t * experts + order[s]]) /
                            (norm ? sum : 1.0) * scale;
      }
    }
    Expect(Host(ids, n * k) == want_ids,
           std::string("route ids") + (norm ? "" : " unnormalized"));
    Near(Host(weights, n * k), want_w, 1e-6,
         std::string("route weights") + (norm ? "" : " unnormalized"));
  }
  // Ties pick the lowest index first; 512 experts, the model's count, and
  // 16 picks. Logits take 24 distinct values, so every pick ties.
  {
    const uint32_t ne = 512, kk = 16;
    std::vector<float> tied(ne);
    for (uint32_t e = 0; e < ne; ++e)
      tied[e] = (float)((e * 7) % 24) / 8.0f - 1.5f;
    int32_t* ids = Device(std::vector<int32_t>(kk));
    float* weights = Device(std::vector<float>(kk));
    Expect(hy4_route(Device(tied), nullptr, ids, weights, 1, ne, kk, 1, 1.0f,
                     nullptr) == 0,
           "route ties status");
    std::vector<int32_t> order(ne);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t x, int32_t y) { return tied[x] > tied[y]; });
    order.resize(kk);
    Expect(Host(ids, kk) == order, "route ties pick the lowest index");
    // Batched warp fast path (n >= 128, ragged tail n = 130) must be
    // bit-identical to single-row Route() on both tied and random rows.
    const uint32_t nb = 130;
    auto batch_logits = Random(nb * ne, -4, 4);
    std::copy(tied.begin(), tied.end(), batch_logits.begin());
    std::copy(tied.begin(), tied.end(),
              batch_logits.begin() + (nb - 1) * (std::size_t)ne);
    const auto b_bias = Random(ne, -0.2f, 0.2f);
    float* db_logits = Device(batch_logits);
    float* db_bias = Device(b_bias);
    int32_t* b_ids = Device(std::vector<int32_t>(nb * kk));
    float* b_w = Device(std::vector<float>(nb * kk));
    Expect(hy4_route(db_logits, db_bias, b_ids, b_w, nb, ne, kk, 1, 2.5f,
                     nullptr) == 0,
           "route warp batch status");
    const auto got_ids = Host(b_ids, nb * kk);
    const auto got_w = Host(b_w, nb * kk);
    for (uint32_t row : {0u, 7u, 64u, nb - 1}) {
      int32_t* r_ids = Device(std::vector<int32_t>(kk));
      float* r_w = Device(std::vector<float>(kk));
      Expect(hy4_route(db_logits + (std::size_t)row * ne, db_bias, r_ids, r_w,
                       1, ne, kk, 1, 2.5f, nullptr) == 0,
             "route single ref status");
      const auto ref_ids = Host(r_ids, kk);
      const auto ref_w = Host(r_w, kk);
      Expect(std::equal(ref_ids.begin(), ref_ids.end(),
                        got_ids.begin() + (std::size_t)row * kk),
             "route warp ids bit-identical");
      Expect(std::equal(ref_w.begin(), ref_w.end(),
                        got_w.begin() + (std::size_t)row * kk),
             "route warp weights bit-identical");
    }
  }
  Expect(hy4_route(nullptr, nullptr, nullptr, nullptr, 1, 8, 9, 1, 1.0f,
                   nullptr) != 0,
         "route rejects k > experts");
}

void TestEngram() {
  const uint32_t n = 3, cols = 5, d = 64;
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<uint8_t> rows(n * cols * d);
  for (auto& b : rows) {
    do
      b = (uint8_t)byte(g_rng);
    while ((b & 0x7f) == 0x7f);  // NaN codes
  }
  std::vector<float> valid(n * cols);
  for (std::size_t i = 0; i < valid.size(); ++i)
    valid[i] = i % 4 == 2 ? 0.0f : 1.0f;
  const auto norm_w = Random(cols * d, 0.5f, 1.5f);
  float* out = Device(std::vector<float>(n * cols * d));
  Expect(hy4_engram_rows(Device(rows), Device(valid), Device(norm_w), out, n,
                         cols, d, 1e-6f, nullptr) == 0,
         "engram_rows status");
  std::vector<double> want(n * cols * d);
  for (uint32_t r = 0; r < n * cols; ++r) {
    double ss = 0;
    for (uint32_t i = 0; i < d; ++i)
      ss += E4M3(rows[r * d + i]) * E4M3(rows[r * d + i]);
    const double s = 1.0 / std::sqrt(ss / d + 1e-6);
    for (uint32_t i = 0; i < d; ++i)
      want[r * d + i] =
          E4M3(rows[r * d + i]) * s * norm_w[(r % cols) * d + i] * valid[r];
  }
  Near(Host(out, n * cols * d), want, 2e-6, "engram_rows");

  const uint32_t hc = 4, dim = 128;
  const float eps = 1e-6f;
  const auto h = Random(n * hc * dim, -2, 2);
  const auto kv = Random(n * (hc + 1) * dim, -2, 2);
  const auto gate_w = Random(hc * dim, 0, 2);
  const auto hc_scale = Random(hc * dim);
  const auto gamma = Random(dim, 0.5f, 1.5f);
  const std::vector<float> any{1.0f, 0.0f, 1.0f};
  float* dh = Device(h);
  Expect(hy4_engram_apply(dh, Device(kv), Device(gate_w), Device(hc_scale),
                          Device(gamma), Device(any), n, hc, dim, eps,
                          nullptr) == 0,
         "engram_apply status");
  std::vector<double> want_h(h.begin(), h.end());
  for (uint32_t t = 0; t < n; ++t) {
    const auto value = RmsRow(&kv[(t * (hc + 1) + hc) * dim], dim, eps);
    for (uint32_t i = 0; i < hc; ++i) {
      const auto hn = RmsRow(&h[(t * hc + i) * dim], dim, eps);
      const auto key = RmsRow(&kv[(t * (hc + 1) + i) * dim], dim, eps);
      double dot = 0;
      for (uint32_t c = 0; c < dim; ++c)
        dot += hn[c] * key[c] * gate_w[i * dim + c];
      dot /= std::sqrt((double)dim);
      const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
      const double g = Sigmoid(dot < 0 ? -mag : mag);
      for (uint32_t c = 0; c < dim; ++c)
        want_h[(t * hc + i) * dim + c] += (any[t] > 0 ? 1.0 : 0.0) * value[c] *
                                          gamma[c] *
                                          (g + hc_scale[i * dim + c]);
    }
  }
  Near(Host(dh, n * hc * dim), want_h, 1e-5, "engram_apply");
}

void TestKpool() {
  const uint32_t dim = 128, kpool = 4, ring = 12, pool_ring = 5;
  const float eps = 1e-6f;
  const auto rows = Random(ring * 2 * dim, -2, 2);
  const auto ape = Random(kpool * dim);
  const auto norm_w = Random(dim, 0.5f, 1.5f);
  const std::vector<int32_t> groups{
      2, 3, 4};  // 3 and 4 wrap the row ring and the pool ring
  const auto start = Random(pool_ring * dim);
  float* pooled = Device(start);
  Expect(
      hy4_kpool_pool(Device(rows), ring, Device(groups),
                     (uint32_t)groups.size(), kpool, Device(ape),
                     Device(norm_w), eps, pooled, pool_ring, dim, nullptr) == 0,
      "kpool_pool status");
  std::vector<double> want(start.begin(), start.end());
  for (int32_t g : groups) {
    std::vector<double> p(dim);
    for (uint32_t c = 0; c < dim; ++c) {
      double mx = -INFINITY, den = 0, acc = 0;
      for (uint32_t j = 0; j < kpool; ++j)
        mx = std::max(
            mx, (double)rows[((g * kpool + j) % ring) * 2 * dim + dim + c] +
                    ape[j * dim + c]);
      for (uint32_t j = 0; j < kpool; ++j) {
        const float* r = &rows[((g * kpool + j) % ring) * 2 * dim];
        const double e = std::exp(r[dim + c] + (double)ape[j * dim + c] - mx);
        den += e;
        acc += e * r[c];
      }
      p[c] = acc / den;
    }
    double ss = 0;
    for (double v : p)
      ss += v * v;
    const double s = 1.0 / std::sqrt(ss / dim + eps);
    for (uint32_t c = 0; c < dim; ++c)
      want[(g % pool_ring) * dim + c] = p[c] * s * norm_w[c];
  }
  Near(Host(pooled, pool_ring * dim), want, 1e-5, "kpool_pool");

  // Indexer scores over each token's visible pools, then the top-k selection.
  const uint32_t n = 3, heads = 4, n_pool_max = 9, k = 4;
  const auto q = Random(n * heads * dim);
  const auto w = Random(n * heads, 0, 1);
  const auto pool_rows = Random(n_pool_max * dim);
  const std::vector<int32_t> n_pool{2, 9, 6};
  float* score = Device(std::vector<float>(n * n_pool_max));
  Expect(
      hy4_indexer_score(Device(q), Device(w), Device(pool_rows), Device(n_pool),
                        n_pool_max, score, n, heads, dim, nullptr) == 0,
      "indexer_score status");
  std::vector<double> want_score(n * n_pool_max, -INFINITY);
  for (uint32_t t = 0; t < n; ++t)
    for (int32_t g = 0; g < n_pool[t]; ++g) {
      double total = 0;
      for (uint32_t h = 0; h < heads; ++h) {
        double d = 0;
        for (uint32_t i = 0; i < dim; ++i)
          d += (double)q[(t * heads + h) * dim + i] * pool_rows[g * dim + i];
        total += std::max(d, 0.0) * w[t * heads + h];
      }
      want_score[t * n_pool_max + g] = total;
    }
  auto scores = Host(score, n * n_pool_max);
  Near(scores, want_score, 1e-5, "indexer_score");
  {  // The model's 16 heads, several blocks of groups and of tokens.
    const uint32_t n2 = 6, heads2 = 16, groups2 = 300;
    const auto q2 = Random(n2 * heads2 * dim);
    const auto w2 = Random(n2 * heads2, 0, 1);
    const auto rows2 = Random(groups2 * dim);
    const std::vector<int32_t> visible{1, 300, 257, 0, 120, 299};
    float* score2 = Device(std::vector<float>(n2 * groups2));
    Expect(hy4_indexer_score(Device(q2), Device(w2), Device(rows2),
                             Device(visible), groups2, score2, n2, heads2, dim,
                             nullptr) == 0,
           "indexer_score 16 heads status");
    std::vector<double> want2(n2 * groups2, -INFINITY);
    for (uint32_t t = 0; t < n2; ++t)
      for (int32_t g = 0; g < visible[t]; ++g) {
        double total = 0;
        for (uint32_t h = 0; h < heads2; ++h) {
          double d = 0;
          for (uint32_t i = 0; i < dim; ++i)
            d += (double)q2[(t * heads2 + h) * dim + i] * rows2[g * dim + i];
          total += std::max(d, 0.0) * w2[t * heads2 + h];
        }
        want2[t * groups2 + g] = total;
      }
    Near(Host(score2, n2 * groups2), want2, 1e-5, "indexer_score 16 heads");
  }

  // Equal scores pick the lower group first.
  scores[1 * n_pool_max + 7] = scores[1 * n_pool_max + 3] = 1e3f;
  const std::vector<int32_t> pos{9, 37, 24};
  const uint32_t n_sel = (k + 1) * kpool;
  int32_t* sel = Device(std::vector<int32_t>(n * n_sel, 99));
  Expect(hy4_kpool_select(Device(scores), Device(n_pool), n_pool_max,
                          Device(pos), k, kpool, sel, n, nullptr) == 0,
         "kpool_select status");
  std::vector<int32_t> want_sel(n * n_sel, -1);
  for (uint32_t t = 0; t < n; ++t) {
    std::vector<int32_t> order(n_pool[t]);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return scores[t * n_pool_max + a] > scores[t * n_pool_max + b];
    });
    for (uint32_t s = 0; s < std::min<uint32_t>(k, n_pool[t]); ++s)
      for (uint32_t j = 0; j < kpool; ++j)
        want_sel[t * n_sel + s * kpool + j] = order[s] * kpool + j;
    const int32_t first = pos[t] - pos[t] % kpool;
    for (uint32_t j = 0; j < kpool; ++j)
      want_sel[t * n_sel + k * kpool + j] =
          first + (int32_t)j <= pos[t] ? first + (int32_t)j : -1;
  }
  Expect(Host(sel, n * n_sel) == want_sel, "kpool_select");
}

void TestAttnSoftmax() {
  const uint32_t n = 3, heads = 2, n_keys = 24;
  const int32_t key_pos0 = 10;
  const std::vector<int32_t> pos{12, 25, 40};
  const auto scores = Random(n * heads * n_keys, -3, 3);
  const auto sinks = Random(heads);
  // Selection mask: token 0 sees nothing selected (only the sink).
  const std::vector<int32_t> sel{-1, -1, -1, 3, 5, 6, 20, 23, -1};
  std::vector<float> mask_host(n * n_keys, -INFINITY);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t i = 0; i < 3; ++i)
      if (sel[t * 3 + i] >= 0)
        mask_host[t * n_keys + sel[t * 3 + i]] = 0.0f;
  float* mask = Device(mask_host);

  for (uint32_t window : {0u, 6u}) {
    for (bool masked : {false, true}) {
      for (bool sink : {true, false}) {
        float* s = Device(scores);
        Expect(hy4_attn_softmax(s, n, heads, n_keys, key_pos0, Device(pos),
                                window, masked ? mask : nullptr,
                                sink ? Device(sinks) : nullptr, nullptr) == 0,
               "attn_softmax status");
        std::vector<double> want(n * heads * n_keys, 0.0);
        for (uint32_t t = 0; t < n; ++t)
          for (uint32_t h = 0; h < heads; ++h) {
            const uint32_t r = t * heads + h;
            auto visible = [&](uint32_t j) {
              const int32_t kp = key_pos0 + (int32_t)j;
              return kp <= pos[t] &&
                     (!window || kp > pos[t] - (int32_t)window) &&
                     (!masked || mask_host[t * n_keys + j] == 0.0f);
            };
            double mx = sink ? sinks[h] : -INFINITY;
            for (uint32_t j = 0; j < n_keys; ++j)
              if (visible(j))
                mx = std::max(mx, (double)scores[r * n_keys + j]);
            double den = sink ? std::exp(sinks[h] - mx) : 0.0;
            for (uint32_t j = 0; j < n_keys; ++j)
              if (visible(j))
                den += std::exp(scores[r * n_keys + j] - mx);
            for (uint32_t j = 0; j < n_keys; ++j)
              if (visible(j) && den > 0)
                want[r * n_keys + j] =
                    std::exp(scores[r * n_keys + j] - mx) / den;
          }
        Near(Host(s, n * heads * n_keys), want, 1e-6,
             "attn_softmax window " + std::to_string(window) +
                 (masked ? " masked" : "") + (sink ? " sinks" : ""));
      }
    }
  }
}

}  // namespace

// Random Q8_0, Q4_K or Q6_K rows as raw blocks, and their values from the
// ggml reference dequantization (dequantize_row_q4_K / _q6_K).
std::vector<uint8_t> RandomQuant(int type, std::size_t rows, std::size_t k) {
  const std::size_t bytes = type == HY4_TYPE_Q5_0   ? 22
                            : type == HY4_TYPE_Q8_0 ? 34
                            : type == HY4_TYPE_Q4_K ? 144
                            : type == HY4_TYPE_Q5_K ? 176
                                                    : 210;
  const std::size_t values =
      (type == HY4_TYPE_Q5_0 || type == HY4_TYPE_Q8_0) ? 32 : 256;
  std::uniform_int_distribution<int> byte(0, 255), s(1, 60);
  std::vector<uint8_t> v(rows * k / values * bytes);
  for (auto& b : v)
    b = (uint8_t)byte(g_rng);
  for (std::size_t i = 0; i < v.size() / bytes; ++i) {
    uint8_t* b = v.data() + i * bytes;
    const auto put = [&](std::size_t at, float x) {
      const uint16_t h = HalfBits(x);
      std::memcpy(b + at, &h, 2);
    };
    // Weights of magnitude up to about 0.1, as in a trained model.
    if (type == HY4_TYPE_Q5_0 || type == HY4_TYPE_Q8_0) {
      put(0, (float)s(g_rng) / 65536.0f);
    } else if (type == HY4_TYPE_Q4_K || type == HY4_TYPE_Q5_K) {
      put(0, (float)s(g_rng) / 262144.0f);
      put(2, (float)s(g_rng) / 262144.0f);
    } else {
      put(208, (float)s(g_rng) / 4194304.0f);
    }
  }
  return v;
}

std::vector<double> Dequant(int type, const std::vector<uint8_t>& v) {
  std::vector<double> y;
  if (type == HY4_TYPE_Q5_0) {
    for (std::size_t i = 0; i < v.size(); i += 22) {
      const uint8_t* b = &v[i];
      uint16_t dh;
      std::memcpy(&dh, b, 2);
      const double d = HalfValue(dh);
      const uint32_t qh = (uint32_t)b[2] | ((uint32_t)b[3] << 8) |
                          ((uint32_t)b[4] << 16) | ((uint32_t)b[5] << 24);
      const uint8_t* qs = b + 6;
      for (int j = 0; j < 16; ++j) {
        const int q = (int)(qs[j] & 0x0f) | (int)(((qh >> j) & 1u) << 4);
        y.push_back(d * (q - 16));
      }
      for (int j = 0; j < 16; ++j) {
        const int q = (int)(qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
        y.push_back(d * (q - 16));
      }
    }
    return y;
  }
  if (type == HY4_TYPE_Q8_0) {
    for (std::size_t i = 0; i < v.size(); i += 34) {
      uint16_t d;
      std::memcpy(&d, &v[i], 2);
      for (int j = 0; j < 32; ++j)
        y.push_back(HalfValue(d) * (int8_t)v[i + 2 + j]);
    }
    return y;
  }
  if (type == HY4_TYPE_Q4_K || type == HY4_TYPE_Q5_K) {
    const std::size_t stride = type == HY4_TYPE_Q5_K ? 176 : 144;
    for (std::size_t i = 0; i < v.size(); i += stride) {
      const uint8_t* b = &v[i];
      uint16_t dh, mh;
      std::memcpy(&dh, b, 2);
      std::memcpy(&mh, b + 2, 2);
      const double d = HalfValue(dh), dmin = HalfValue(mh);
      const uint8_t* sc = b + 4;
      const uint8_t* qh = type == HY4_TYPE_Q5_K ? b + 16 : nullptr;
      const uint8_t* q = b + (type == HY4_TYPE_Q5_K ? 48 : 16);
      const auto scale_min = [&](int j, int* scale, int* min) {
        if (j < 4) {
          *scale = sc[j] & 63;
          *min = sc[j + 4] & 63;
        } else {
          *scale = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
          *min = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
      };
      for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
        int s1, m1, s2, m2;
        scale_min(is, &s1, &m1);
        scale_min(is + 1, &s2, &m2);
        for (int l = 0; l < 32; ++l) {
          const int hi = qh ? (((qh[l] >> is) & 1) << 4) : 0;
          y.push_back(d * s1 * ((q[l] & 0xF) | hi) - dmin * m1);
        }
        for (int l = 0; l < 32; ++l) {
          const int hi = qh ? (((qh[l] >> (is + 1)) & 1) << 4) : 0;
          y.push_back(d * s2 * ((q[l] >> 4) | hi) - dmin * m2);
        }
      }
    }
    return y;
  }
  for (std::size_t i = 0; i < v.size(); i += 210) {
    const uint8_t* ql = &v[i];
    const uint8_t* qh = ql + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(ql + 192);
    uint16_t dh;
    std::memcpy(&dh, ql + 208, 2);
    const double d = HalfValue(dh);
    double out[256];
    for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8)
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        out[n + l] =
            d * sc[is] * (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
        out[n + l + 32] =
            d * sc[is + 2] *
            (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        out[n + l + 64] =
            d * sc[is + 4] * (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        out[n + l + 96] =
            d * sc[is + 6] *
            (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
      }
    y.insert(y.end(), out, out + 256);
  }
  return y;
}

// The FP16 matrix-core projections against the dequantized weights and the
// FP16-rounded activations: rows past 256-row blocks, partial token tiles,
// groups, pairs of different heights, FP16 inputs and outputs, and routed
// experts with a bucket over one tile, an empty expert and the clamp.
void TestSgemm() {
  const uint32_t m = 150, k = 96, n = 70;
  const auto x = Random(n * k), w = Random(m * k);
  std::vector<double> want(n * m);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t r = 0; r < m; ++r) {
      double acc = 0;
      for (uint32_t c = 0; c < k; ++c)
        acc += (double)x[t * k + c] * w[r * k + c];
      want[t * m + r] = acc;
    }
  auto* dx = Device(x);
  auto* dw = Device(w);
  float* dy = Device(std::vector<float>(n * m));
  Expect(hy4_sgemm_nt(dx, dw, dy, n, m, k, nullptr) == 0, "sgemm_nt status");
  const auto got = Host(dy, n * m);
  Near(got, want, 1e-6, "sgemm_nt");
  float* d5 = Device(std::vector<float>(5 * m));
  Expect(hy4_sgemm_nt(dx, dw, d5, 5, m, k, nullptr) == 0, "sgemm_nt 5 status");
  Expect(std::memcmp(Host(d5, 5 * m).data(), got.data(),
                     5 * m * sizeof(float)) == 0,
         "sgemm_nt rows independent of the pass");
  Expect(hy4_sgemm_nt(dx, dw, dy, n, m, 100, nullptr) != 0,
         "sgemm_nt rejects k % 32");
}

// BF16 weights (the router): the conversion's exactness flag and rounding,
// the split GEMV against double precision and its one-token calls, and the
// batched GEMM against the F32 GEMM on the widened weights.
void TestBf16() {
  const auto bf16 = [](float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>(u >> 16);
  };
  const auto widen = [](uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
  };
  const uint32_t m = 37, k = 256;
  auto w = Random(m * k);
  std::vector<uint16_t> wb(m * k);
  for (std::size_t i = 0; i < w.size(); ++i) {
    wb[i] = bf16(w[i]);
    w[i] = widen(wb[i]);
  }
  int32_t* flag = Device(std::vector<int32_t>(1, 0));
  uint16_t* conv = Device(std::vector<uint16_t>(m * k));
  Expect(hy4_f32_to_bf16(Device(w), m * k, conv, flag, nullptr) == 0,
         "f32_to_bf16 status");
  Expect(Host(flag, 1)[0] == 0, "f32_to_bf16 exact values");
  Expect(Host(conv, m * k) == wb, "f32_to_bf16 exact bits");
  // 1 + 2^-8 + 2^-9 rounds up to 1 + 2^-7; 1 + 2^-8 ties to even (1).
  const std::vector<float> odd = {1.0f + 0x1p-8f + 0x1p-9f, 1.0f + 0x1p-8f};
  uint16_t* oc = Device(std::vector<uint16_t>(2));
  Expect(hy4_f32_to_bf16(Device(odd), 2, oc, flag, nullptr) == 0,
         "f32_to_bf16 inexact status");
  Expect(Host(flag, 1)[0] == 1, "f32_to_bf16 flags inexact values");
  const auto ob = Host(oc, 2);
  Expect(ob[0] == bf16(1.0f + 0x1p-7f) && ob[1] == bf16(1.0f),
         "f32_to_bf16 rounds to nearest even");

  const uint16_t* dwb = Device(wb);
  for (uint32_t n : {1u, 3u, 11u}) {
    const auto x = Random(n * k);
    float* dx = Device(x);
    float* y = Device(std::vector<float>(n * m));
    Expect(hy4_gemv_float(HY4_TYPE_BF16, dwb, dx, y, m, k, n, nullptr) == 0,
           "gemv_float bf16 status");
    std::vector<double> want(n * m, 0.0);
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t r = 0; r < m; ++r)
        for (uint32_t i = 0; i < k; ++i)
          want[t * m + r] += (double)w[r * k + i] * x[t * k + i];
    const auto many = Host(y, n * m);
    Near(many, want, 1e-5, "gemv_float bf16 n=" + std::to_string(n));
    bool same = true;
    for (uint32_t t = 0; t < n; ++t) {
      float* y1 = Device(std::vector<float>(m));
      Expect(hy4_gemv_float(HY4_TYPE_BF16, dwb, dx + t * k, y1, m, k, 1,
                            nullptr) == 0,
             "gemv_float bf16 one-token status");
      same &= std::memcmp(Host(y1, m).data(), many.data() + t * m, m * 4) == 0;
    }
    Expect(same, "gemv_float bf16 tokens equal one-token calls n=" +
                     std::to_string(n));
  }
  Expect(hy4_gemv_float(HY4_TYPE_BF16, dwb, nullptr, nullptr, m, 72, 1,
                        nullptr) != 0,
         "gemv_float bf16 rejects k % 32");

  const uint32_t n = 70;
  const auto x = Random(n * k);
  float* dx = Device(x);
  float* a = Device(std::vector<float>(n * m));
  float* b = Device(std::vector<float>(n * m));
  Expect(hy4_sgemm_nt(dx, Device(w), a, n, m, k, nullptr) == 0 &&
             hy4_sgemm_nt_bf16(dx, dwb, b, n, m, k, nullptr) == 0,
         "sgemm_nt_bf16 status");
  Expect(Host(a, n * m) == Host(b, n * m),
         "sgemm_nt_bf16 equals sgemm_nt on the widened weights");
  {
    float* bw = Device(std::vector<float>(n * m));
    Expect(hy4_gemm_nt_bf16_wmma(dx, dwb, bw, n, m, k, nullptr) == 0,
           "gemm_nt_bf16_wmma status");
    const auto ref = Host(a, n * m);
    std::vector<double> ref_d(ref.begin(), ref.end());
    const auto all = Host(bw, n * m);
    Near(all, ref_d, 1e-3, "gemm_nt_bf16_wmma vs sgemm_nt");
    // A row's logits do not depend on the pass's size.
    for (const uint32_t rows : {1u, 2u, 17u, 64u, 65u}) {
      float* part = Device(std::vector<float>(rows * m));
      Expect(hy4_gemm_nt_bf16_wmma(dx, dwb, part, rows, m, k, nullptr) == 0,
             "gemm_nt_bf16_wmma short status");
      Expect(Host(part, rows * m) ==
                 std::vector<float>(all.begin(), all.begin() + rows * m),
             "gemm_nt_bf16_wmma rows independent of n=" + std::to_string(rows));
    }
  }

  // Binary16 weights, as EXL3 checkpoints store routers and projections.
  std::vector<uint16_t> wh(m * k);
  std::vector<float> wf(m * k);
  for (std::size_t i = 0; i < wh.size(); ++i) {
    wh[i] = HalfBits(w[i]);
    wf[i] = static_cast<float>(HalfValue(wh[i]));
  }
  float* c = Device(std::vector<float>(n * m));
  Expect(hy4_sgemm_nt(dx, Device(wf), a, n, m, k, nullptr) == 0 &&
             hy4_sgemm_nt_f16(dx, Device(wh), c, n, m, k, nullptr) == 0,
         "sgemm_nt_f16 status");
  Expect(Host(a, n * m) == Host(c, n * m),
         "sgemm_nt_f16 equals sgemm_nt on the widened weights");
  Expect(hy4_sgemm_nt_f16(dx, Device(wh), c, n, m, 100, nullptr) != 0,
         "sgemm_nt_f16 rejects k % 32");
}

// The FP32-activation decode GEMVs against double precision on the
// dequantized weights: rows past a 32-row tile, every token count the
// dispatch distinguishes, each token equal to a one-token call, the split
// layout (scratch) equal to the lane layout (none), pairs equal to single
// calls, and the fused SwiGLU.
// Exercise both sides of the 16-row boundary, including the final partial
// workgroup, with single-slot, grouped, task-major and prefill readers.
void TestExpertPanels() {
  constexpr uint32_t m = 48, k = 1536, experts = 16, slots = 129 * experts;
  constexpr uint64_t bytes = m * k / 256 * 144;
  auto* g = Device(RandomQuant(HY4_TYPE_Q4_K, m * experts, k));
  auto* u = Device(RandomQuant(HY4_TYPE_Q4_K, m * experts, k));
  std::vector<int32_t> ids(slots);
  for (uint32_t i = 0; i < slots; ++i)
    ids[i] = i % experts;
  auto* did = Device(ids);
  auto* plan = Device(std::vector<int32_t>(hy4_expert_plan_ints()));
  auto* dx = Device(Random(16 * k));
  auto* rw = Device(Random(slots, 0.1f, 1.0f));
  auto* y = Device(std::vector<float>(slots * m));
  const auto x = Random(slots * k);
  std::vector<uint16_t> half(x.size());
  std::transform(x.begin(), x.end(), half.begin(), HalfBits);
  auto* xh = Device(half);
  auto* yh = Device(std::vector<uint16_t>(slots * m));
  auto* dr = Device(std::vector<int32_t>(slots));
  auto* db = Device(std::vector<int32_t>(experts + 1));
  auto* dt =
      Device(std::vector<int32_t>(hy4_f16_routed_max_tiles(slots, experts)));
  auto* routes = Device(std::vector<int32_t>(16, 1));
  const auto run = [&](int type) {
    std::vector<uint8_t> results;
    const auto capture = [&](auto* p, uint32_t count) {
      const auto offset = results.size();
      const auto size = count * sizeof(*p);
      results.resize(offset + size);
      Expect(hipDeviceSynchronize() == hipSuccess &&
                 hipMemcpy(results.data() + offset, p, size,
                           hipMemcpyDeviceToHost) == hipSuccess,
             "panel readback");
    };
    const int sentinel = type == HY4_TYPE_Q4_K ? 0x5c : 0xa3;
    for (uint32_t n : {1u, 2u, 4u, 6u, 7u, 8u, 13u, 16u}) {
      Expect(hy4_expert_plan(routes, n, plan, nullptr) == 0, "panel plan");
      for (bool pair : {false, true}) {
        Expect(hipMemset(y, sentinel, n * m * sizeof(*y)) == hipSuccess &&
                   hy4_gemv_experts(type, g, pair ? u : nullptr, bytes, dx, 1,
                                    routes, plan, pair ? rw : nullptr, 0.3f, y,
                                    m, k, n, n, nullptr) == 0,
               "panel decode");
        capture(y, n * m);
      }
    }
    for (uint32_t n : {127u, 128u, 129u}) {
      const auto count = n * experts;
      const auto nt = hy4_f16_routed_max_tiles(count, experts);
      Expect(hy4_f16_routed_plan_gpu(did, count, experts, dr, db, dt, nt,
                                     nullptr) == 0,
             "panel prefill plan");
      Expect(hipMemset(yh, sentinel, count * m * sizeof(*yh)) == hipSuccess &&
                 hy4_f16_routed(type, g, u, bytes, xh, experts, dr, db, dt, nt,
                                rw, 0.3f, yh, m, k, nullptr) == 0,
             "panel prefill gate/up");
      capture(yh, count * m);
      Expect(hipMemset(y, sentinel, count * m * sizeof(*y)) == hipSuccess &&
                 hy4_f16_routed(type, g, nullptr, bytes, xh, 1, dr, db, dt, nt,
                                nullptr, 0.0f, y, m, k, nullptr) == 0,
             "panel prefill down");
      capture(y, count * m);
    }
    return results;
  };
  const auto raw = run(HY4_TYPE_Q4_K);
  for (auto* p : {g, u})
    Expect(hy4_pack_q4_experts(p, m * experts, nullptr) == 0, "pack experts");
  Expect(run(HY4_TYPE_Q4_PANEL) == raw, "panels match row-major experts");
  for (auto* p : {g, u})
    (void)hipFree(p);
  for (auto* p : {did, routes, plan, dr, db, dt})
    (void)hipFree(p);
  for (auto* p : {dx, rw, y})
    (void)hipFree(p);
  for (auto* p : {xh, yh})
    (void)hipFree(p);
}

// hy4_gemv_experts against a double reference, and verify passes (slots
// sharing experts) bit for bit against one-slot launches.
void TestExpertGemv() {
  const uint32_t m = 70, k = 512;
  std::mt19937 rng(17);
  for (int type : {HY4_TYPE_Q8_0, HY4_TYPE_Q4_K, HY4_TYPE_Q5_K, HY4_TYPE_Q6_K})
    for (auto [n_exp, used] : {std::pair<uint32_t, uint32_t>{6, 3}, {24, 16}}) {
      const std::string name = "experts type " + std::to_string(type) +
                               " used " + std::to_string(used);
      const uint64_t bytes = RandomQuant(type, m, k).size();
      std::vector<uint8_t> gq, uq, dq;
      for (uint32_t e = 0; e < n_exp; ++e) {
        for (auto* v : {&gq, &uq}) {
          const auto q = RandomQuant(type, m, k);
          v->insert(v->end(), q.begin(), q.end());
        }
        // The down matrices: also m x k, over their own input rows.
        const auto q = RandomQuant(type, m, k);
        dq.insert(dq.end(), q.begin(), q.end());
      }
      const auto gd = Dequant(type, gq), ud = Dequant(type, uq),
                 dd = Dequant(type, dq);
      const uint8_t *dg = Device(gq), *du = Device(uq), *ddn = Device(dq);
      for (uint32_t n : {1u, 2u, 3u, 5u, 8u, 16u}) {
        const uint32_t slots = n * used;
        std::vector<int32_t> ids(slots);
        for (uint32_t t = 0; t < n; ++t) {
          std::vector<int32_t> p(n_exp);
          for (uint32_t e = 0; e < n_exp; ++e)
            p[e] = (int32_t)e;
          std::shuffle(p.begin(), p.end(), rng);
          for (uint32_t j = 0; j < used; ++j)
            ids[t * used + j] = p[j];
        }
        const auto x = Random(n * k), rw = Random(slots, 0.1f, 1.0f);
        const auto mid = Random(slots * k);
        int32_t* did = Device(ids);
        int32_t* dplan = Device(std::vector<int32_t>(hy4_expert_plan_ints()));
        Expect(hy4_expert_plan(did, slots, dplan, nullptr) == 0,
               name + " plan status");
        float *dx = Device(x), *drw = Device(rw), *dmid = Device(mid);
        for (float limit : {0.0f, 0.05f}) {
          std::vector<double> want(slots * m), want_d(slots * m);
          for (uint32_t j = 0; j < slots; ++j) {
            const uint64_t e = ids[j];
            const float* xr = x.data() + (j / used) * k;
            for (uint32_t r = 0; r < m; ++r) {
              double g = 0, u = 0, d = 0;
              for (uint32_t i = 0; i < k; ++i) {
                g += gd[(e * m + r) * k + i] * xr[i];
                u += ud[(e * m + r) * k + i] * xr[i];
                d += dd[(e * m + r) * k + i] * mid[j * k + i];
              }
              if (limit > 0) {
                u = std::min(std::max(u, (double)-limit), (double)limit);
                g = std::min(g, (double)limit);
              }
              want[j * m + r] = g / (1 + std::exp(-g)) * u * rw[j];
              want_d[j * m + r] = d;
            }
          }
          std::vector<float> one, one_d;
          for (uint32_t cols : {1u, n}) {
            const int32_t* plan = cols > 1 ? dplan : nullptr;
            float *y = Device(std::vector<float>(slots * m)),
                  *yd = Device(std::vector<float>(slots * m));
            Expect(
                hy4_gemv_experts(type, dg, du, bytes, dx, used, did, plan, drw,
                                 limit, y, m, k, slots, cols, nullptr) == 0 &&
                    hy4_gemv_experts(type, ddn, nullptr, bytes, dmid, 1, did,
                                     plan, nullptr, 0.0f, yd, m, k, slots, cols,
                                     nullptr) == 0,
                name + " status");
            const auto got = Host(y, slots * m), got_d = Host(yd, slots * m);
            const std::string what = name + " n=" + std::to_string(n) +
                                     " limit=" + std::to_string(limit);
            if (cols == 1) {
              Near(got, want, 1e-5, what + " swiglu");
              Near(got_d, want_d, 1e-5, what + " down");
              one = got;
              one_d = got_d;
            } else {
              Expect(got == one && got_d == one_d,
                     what + " shared experts equal one-slot launches");
            }
          }
        }
      }
    }
}

void TestDecodeGemv() {
  const uint32_t k = 512;
  void* scratch = nullptr;
  Expect(hipMalloc(&scratch, hy4_gemv_scratch_bytes()) == hipSuccess &&
             hipMemset(scratch, 0, hy4_gemv_scratch_bytes()) == hipSuccess,
         "gemv scratch");
  for (int type :
       {HY4_TYPE_Q8_0, HY4_TYPE_Q4_K, HY4_TYPE_Q5_K, HY4_TYPE_Q6_K}) {
    const std::string name = "gemv type " + std::to_string(type);
    for (uint32_t m : {96u, 70u}) {
      const auto wq = RandomQuant(type, m, k);
      const auto wd = Dequant(type, wq);
      const auto x = Random(16 * k);
      const uint8_t* dw = Device(wq);
      float* dx = Device(x);
      std::vector<std::vector<float>> one(16);
      for (uint32_t t = 0; t < 16; ++t) {
        float* y = Device(std::vector<float>(m));
        Expect(
            hy4_gemv(type, dw, dx + t * k, y, m, k, 1, scratch, nullptr) == 0,
            name + " status");
        one[t] = Host(y, m);
      }
      std::vector<double> want(16 * m, 0.0);
      for (uint32_t t = 0; t < 16; ++t)
        for (uint32_t r = 0; r < m; ++r)
          for (uint32_t i = 0; i < k; ++i)
            want[t * m + r] += wd[r * k + i] * x[t * k + i];
      std::vector<float> got;
      for (const auto& v : one)
        got.insert(got.end(), v.begin(), v.end());
      Near(got, want, 1e-5, name + " m=" + std::to_string(m));
      for (uint32_t n : {2u, 3u, 4u, 5u, 6u, 8u, 11u, 16u}) {
        for (void* sc : {scratch, static_cast<void*>(nullptr)}) {
          float* y = Device(std::vector<float>(n * m));
          Expect(hy4_gemv(type, dw, dx, y, m, k, n, sc, nullptr) == 0,
                 name + " status");
          const auto many = Host(y, n * m);
          bool same = true;
          for (uint32_t t = 0; t < n; ++t)
            same &= std::memcmp(many.data() + t * m, one[t].data(), m * 4) == 0;
          Expect(same,
                 name + " m=" + std::to_string(m) + " n=" + std::to_string(n) +
                     (sc ? " split" : " lanes") + " equals one-token calls");
        }
      }
    }
    // A pair as two single calls, and the SwiGLU of gate and up.
    const uint32_t m1 = 64, m2 = 96, n = 6;
    const auto w1 = RandomQuant(type, m1, k), w2 = RandomQuant(type, m2, k);
    const auto x = Random(n * k);
    const uint8_t *d1 = Device(w1), *d2 = Device(w2);
    float* dx = Device(x);
    float *a1 = Device(std::vector<float>(n * m1)),
          *a2 = Device(std::vector<float>(n * m2)),
          *b1 = Device(std::vector<float>(n * m1)),
          *b2 = Device(std::vector<float>(n * m2));
    Expect(hy4_gemv_pair(type, d1, a1, m1, d2, a2, m2, dx, k, n, scratch,
                         nullptr) == 0 &&
               hy4_gemv(type, d1, dx, b1, m1, k, n, scratch, nullptr) == 0 &&
               hy4_gemv(type, d2, dx, b2, m2, k, n, scratch, nullptr) == 0,
           name + " pair status");
    Expect(Host(a1, n * m1) == Host(b1, n * m1) &&
               Host(a2, n * m2) == Host(b2, n * m2),
           name + " pair equals single calls");
    const auto up = RandomQuant(type, m1, k);
    const uint8_t* du = Device(up);
    float* u = Device(std::vector<float>(n * m1));
    for (uint32_t cols : {1u, n}) {
      for (float limit : {0.0f, 0.05f}) {
        float* y = Device(std::vector<float>(cols * m1));
        Expect(
            hy4_gemv_swiglu(type, d1, du, dx, y, m1, k, limit, cols, scratch,
                            nullptr) == 0 &&
                hy4_gemv(type, du, dx, u, m1, k, cols, scratch, nullptr) == 0,
            name + " swiglu status");
        const auto g = Host(b1, cols * m1), uv = Host(u, cols * m1);
        std::vector<double> want(cols * m1);
        for (std::size_t i = 0; i < want.size(); ++i) {
          double gi = g[i], ui = uv[i];
          if (limit > 0) {
            gi = std::min<double>(gi, limit);
            ui = std::clamp<double>(ui, -limit, limit);
          }
          want[i] = gi / (1.0 + std::exp(-gi)) * ui;
        }
        Near(Host(y, cols * m1), want, 1e-6,
             name + " swiglu n=" + std::to_string(cols) +
                 " limit=" + std::to_string(limit));
        // As hy4_gemv's gate and up then hy4_swiglu compute it.
        float* s2 = Device(std::vector<float>(cols * m1));
        Expect(hy4_swiglu(b1, u, nullptr, s2, cols, m1, limit, nullptr) == 0,
               name + " swiglu reference status");
        Expect(Host(y, cols * m1) == Host(s2, cols * m1),
               name + " swiglu equals hy4_swiglu n=" + std::to_string(cols));
      }
    }
  }
  for (int type : {HY4_TYPE_Q8_0, HY4_TYPE_Q4_K, HY4_TYPE_Q5_K, HY4_TYPE_Q6_K})
    for (uint32_t n : {1u, 2u, 6u, 16u}) {  // the lane and split layouts
      const uint32_t m = 96;
      const auto wq = RandomQuant(type, m, k);
      const auto x = Random(n * k), add = Random(n * m);
      float *a = Device(std::vector<float>(n * m)),
            *b = Device(std::vector<float>(n * m));
      Expect(hy4_gemv(type, Device(wq), Device(x), a, m, k, n, scratch,
                      nullptr) == 0 &&
                 hy4_add(a, Device(add), a, n * m, nullptr) == 0 &&
                 hy4_gemv_add(type, Device(wq), Device(x), Device(add), b, m, k,
                              n, scratch, nullptr) == 0,
             "gemv_add status");
      Expect(Host(a, n * m) == Host(b, n * m),
             "gemv_add equals gemv then add, type " + std::to_string(type) +
                 " n=" + std::to_string(n));
      // The gate mode: y *= sigmoid(W x), as hy4_sigmoid_mul scales it.
      const auto y0 = Random(n * m, -2, 2);
      float *g = Device(std::vector<float>(n * m)), *ya = Device(y0),
            *yb = Device(y0);
      Expect(hy4_gemv(type, Device(wq), Device(x), g, m, k, n, scratch,
                      nullptr) == 0 &&
                 hy4_sigmoid_mul(ya, g, n * m, nullptr) == 0 &&
                 hy4_gemv_gate(type, Device(wq), Device(x), yb, m, k, n,
                               scratch, nullptr) == 0,
             "gemv_gate status");
      Expect(Host(ya, n * m) == Host(yb, n * m),
             "gemv_gate equals gemv then sigmoid_mul, type " +
                 std::to_string(type) + " n=" + std::to_string(n));
    }
  Expect(hy4_gemv(HY4_TYPE_Q8_0, nullptr, nullptr, nullptr, 32, 96, 1, scratch,
                  nullptr) != 0,
         "gemv rejects k % 256");
  Expect(hy4_gemv(HY4_TYPE_Q8_0, nullptr, nullptr, nullptr, 32, 256, 17,
                  scratch, nullptr) != 0,
         "gemv rejects more than 16 tokens");
  Expect(hy4_gemv(HY4_TYPE_F16, nullptr, nullptr, nullptr, 32, 256, 1, scratch,
                  nullptr) != 0,
         "gemv rejects other types");
  (void)hipFree(scratch);
}

// The two projections exchange their input and output widths. The latent
// branch consumes a different activation and must not read the shared one.
void TestSharedLatent() {
  constexpr uint32_t h = 3072, d = 1536, n = HY4_GEMV_MAX_TOKENS;
  auto* down = Device(RandomQuant(HY4_TYPE_Q8_0, h, d));
  auto* route = Device(RandomQuant(HY4_TYPE_Q8_0, d, h));
  auto* mid = Device(Random(n * d));
  auto* cur = Device(Random(n * h));
  auto* shared = Device(std::vector<float>(n * h));
  auto* latent = Device(std::vector<float>(n * d));
  auto* scratch = Device(std::vector<uint8_t>(hy4_gemv_scratch_bytes()));
  Expect(hy4_gemv(HY4_TYPE_Q8_0, down, mid, shared, h, d, n, nullptr,
                  nullptr) == 0 &&
             hy4_gemv(HY4_TYPE_Q8_0, route, cur, latent, d, h, n, nullptr,
                      nullptr) == 0,
         "separate shared and latent projections");
  const auto a = Host(shared, n * h), b = Host(latent, n * d);
  for (uint32_t cols : {3u, 5u, 7u, 9u, 16u, 4u, 6u, 8u}) {
    (void)hipMemset(shared, 0xff, n * h * sizeof(float));
    (void)hipMemset(latent, 0xff, n * d * sizeof(float));
    Expect(hy4_gemv_q8_0_shared_latent(down, mid, shared, route, cur, latent,
                                       cols, scratch, nullptr) == 0,
           "joint projection status");
    Expect(std::memcmp(Host(shared, cols * h).data(), a.data(),
                       cols * h * sizeof(float)) == 0 &&
               std::memcmp(Host(latent, cols * d).data(), b.data(),
                           cols * d * sizeof(float)) == 0,
           "joint projection equals two lane launches");
  }
  for (auto* p : {down, route, scratch})
    (void)hipFree(p);
  for (auto* p : {mid, cur, shared, latent})
    (void)hipFree(p);
}

void TestF16Matmul() {
  Expect(hy4_f16_dense(HY4_TYPE_Q8_0, nullptr, nullptr, nullptr, 256, 128, 0, 1,
                       HY4_F16_X_HALF, nullptr) != 0,
         "f16_dense rejects empty K before preloading weights");
  const auto half_round = [](const std::vector<float>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      r[i] = HalfValue(HalfBits(x[i]));
    return r;
  };
  const auto project = [](const std::vector<double>& w,
                          const std::vector<double>& x, uint32_t m, uint32_t n,
                          uint32_t k, uint32_t groups) {
    std::vector<double> y((std::size_t)n * groups * m);
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t z = 0; z < groups; ++z)
        for (uint32_t r = 0; r < m; ++r) {
          double acc = 0;
          for (uint32_t c = 0; c < k; ++c)
            acc += w[((std::size_t)z * m + r) * k + c] *
                   x[((std::size_t)t * groups + z) * k + c];
          y[((std::size_t)t * groups + z) * m + r] = acc;
        }
    return y;
  };
  struct Case {
    int type;
    uint32_t m, k, n, groups;
    const char* name;
  };
  for (const Case& c : {Case{HY4_TYPE_Q8_0, 272, 512, 150, 1, "q8_0"},
                        Case{HY4_TYPE_Q4_K, 48, 256, 37, 1, "q4_k"},
                        Case{HY4_TYPE_Q5_K, 64, 512, 53, 1, "q5_k"},
                        Case{HY4_TYPE_Q6_K, 32, 512, 130, 3, "q6_k grouped"}}) {
    const auto w = RandomQuant(c.type, (std::size_t)c.m * c.groups, c.k);
    const auto x = Random((std::size_t)c.n * c.groups * c.k);
    const auto want =
        project(Dequant(c.type, w), half_round(x), c.m, c.n, c.k, c.groups);
    auto* dw = Device(w);
    auto* dx = Device(x);
    const std::size_t outs = (std::size_t)c.n * c.groups * c.m;
    float* dy = Device(std::vector<float>(outs));
    Expect(hy4_f16_dense(c.type, dw, dx, dy, c.m, c.n, c.k, c.groups, 0,
                         nullptr) == 0,
           std::string("f16_dense status ") + c.name);
    const auto full = Host(dy, outs);
    Near(full, want, 2e-3, std::string("f16_dense ") + c.name);
    // A token's rows do not depend on the pass it is in: the first 5 tokens
    // alone give the same bits (prompt passes rely on it).
    {
      const uint32_t few = 5;
      const std::size_t few_outs = (std::size_t)few * c.groups * c.m;
      float* dyf = Device(std::vector<float>(few_outs));
      Expect(hy4_f16_dense(c.type, dw, dx, dyf, c.m, few, c.k, c.groups, 0,
                           nullptr) == 0,
             std::string("f16_dense few status ") + c.name);
      const auto part = Host(dyf, few_outs);
      Expect(
          std::memcmp(part.data(), full.data(), few_outs * sizeof(float)) == 0,
          std::string("f16_dense rows independent of the pass ") + c.name);
      (void)hipFree(dyf);
    }
    // FP16 in and out: the same sums, rounded once more on the way out.
    std::vector<uint16_t> xh(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      xh[i] = HalfBits(x[i]);
    auto* dxh = Device(xh);
    auto* dyh = Device(std::vector<uint16_t>(outs));
    Expect(hy4_f16_dense(c.type, dw, dxh, dyh, c.m, c.n, c.k, c.groups,
                         HY4_F16_X_HALF | HY4_F16_OUT_HALF, nullptr) == 0,
           std::string("f16_dense half status ") + c.name);
    const auto yh = Host(dyh, outs);
    std::vector<float> got(outs);
    for (std::size_t i = 0; i < outs; ++i)
      got[i] = (float)HalfValue(yh[i]);
    Near(got, want, 3e-3, std::string("f16_dense half ") + c.name);
    (void)hipFree(dw);
    (void)hipFree(dx);
    (void)hipFree(dy);
    (void)hipFree(dxh);
    (void)hipFree(dyh);
  }

  {  // Gated: outputs times sigmoid(gate), stored as binary16.
    const uint32_t m = 48, k = 256, n = 140, groups = 2;
    const auto w = RandomQuant(HY4_TYPE_Q8_0, (std::size_t)m * groups, k);
    const auto x = Random((std::size_t)n * groups * k);
    const auto g = Random((std::size_t)n * groups * m, -4.0f, 4.0f);
    auto want =
        project(Dequant(HY4_TYPE_Q8_0, w), half_round(x), m, n, k, groups);
    for (std::size_t i = 0; i < want.size(); ++i)
      want[i] *= Sigmoid(g[i]);
    auto* dw = Device(w);
    auto* dx = Device(x);
    auto* dg = Device(g);
    auto* dy = Device(std::vector<uint16_t>(want.size()));
    Expect(hy4_f16_dense_gated(HY4_TYPE_Q8_0, dw, dx, dy, m, n, k, groups,
                               HY4_F16_OUT_HALF, dg, nullptr) == 0,
           "f16_dense_gated status");
    const auto bits = Host(dy, want.size());
    std::vector<float> got(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i)
      got[i] = (float)HalfValue(bits[i]);
    Near(got, want, 3e-3, "f16_dense_gated");
    for (void* p : {(void*)dw, (void*)dx, (void*)dg, (void*)dy})
      (void)hipFree(p);
  }

  {  // Pair of different heights, both partial 256-row blocks.
    const uint32_t m1 = 32, m2 = 48, k = 256, n = 140;
    const auto w1 = RandomQuant(HY4_TYPE_Q4_K, m1, k),
               w2 = RandomQuant(HY4_TYPE_Q4_K, m2, k);
    const auto x = Random((std::size_t)n * k);
    const auto xr = half_round(x);
    auto* dw1 = Device(w1);
    auto* dw2 = Device(w2);
    auto* dx = Device(x);
    float* y1 = Device(std::vector<float>((std::size_t)n * m1));
    float* y2 = Device(std::vector<float>((std::size_t)n * m2));
    Expect(hy4_f16_dense_pair(HY4_TYPE_Q4_K, dw1, y1, m1, dw2, y2, m2, dx, n, k,
                              0, nullptr) == 0,
           "f16_dense_pair status");
    Near(Host(y1, (std::size_t)n * m1),
         project(Dequant(HY4_TYPE_Q4_K, w1), xr, m1, n, k, 1), 2e-3,
         "f16_dense_pair first");
    Near(Host(y2, (std::size_t)n * m2),
         project(Dequant(HY4_TYPE_Q4_K, w2), xr, m2, n, k, 1), 2e-3,
         "f16_dense_pair second");
    (void)hipFree(dw1);
    (void)hipFree(dw2);
    (void)hipFree(dx);
    (void)hipFree(y1);
    (void)hipFree(y2);
  }

  {  // Routed: gate/up (Q4_K) with SwiGLU, then down (Q6_K).
    const uint32_t experts = 5, used = 2, n = 140, f = 256, lat = 256, out = 48;
    const uint32_t slots = n * used;
    std::vector<int32_t> ids(slots);
    std::uniform_int_distribution<int> pick(
        1, experts - 2);  // expert 4 stays empty
    for (uint32_t t = 0; t < n; ++t) {
      ids[t * used] = 0;  // 140 slots: a full tile and a partial one
      ids[t * used + 1] = pick(g_rng);
    }
    const auto rw = Random(slots, 0.1f, 1.0f);
    const auto wg = RandomQuant(HY4_TYPE_Q4_K, (std::size_t)experts * f, lat);
    const auto wu = RandomQuant(HY4_TYPE_Q4_K, (std::size_t)experts * f, lat);
    const auto wd = RandomQuant(HY4_TYPE_Q6_K, (std::size_t)experts * out, f);
    const auto x = Random((std::size_t)n * lat);
    const auto xr = half_round(x);
    const auto g = Dequant(HY4_TYPE_Q4_K, wg), u = Dequant(HY4_TYPE_Q4_K, wu),
               dn = Dequant(HY4_TYPE_Q6_K, wd);
    const float limit = 0.3f;  // clamps some gate and up sums
    std::vector<double> mid((std::size_t)slots * f);
    std::size_t clamped = 0;
    for (uint32_t s = 0; s < slots; ++s)
      for (uint32_t r = 0; r < f; ++r) {
        double a = 0, b = 0;
        for (uint32_t c = 0; c < lat; ++c) {
          a += g[((std::size_t)ids[s] * f + r) * lat + c] *
               xr[(std::size_t)(s / used) * lat + c];
          b += u[((std::size_t)ids[s] * f + r) * lat + c] *
               xr[(std::size_t)(s / used) * lat + c];
        }
        clamped += a > limit || std::fabs(b) > limit;
        a = std::min<double>(a, limit);
        b = std::clamp<double>(b, -limit, limit);
        mid[(std::size_t)s * f + r] = a * Sigmoid(a) * b * rw[s];
      }
    Expect(clamped > 0 && clamped < mid.size() / 2,
           "f16_routed clamp engaged " + std::to_string(clamped));
    std::vector<int32_t> rows(slots), bounds(experts + 1),
        tiles(slots / 128 + experts);
    const uint32_t n_tiles = hy4_f16_routed_plan(
        ids.data(), slots, experts, rows.data(), bounds.data(), tiles.data());
    Expect(n_tiles == 2 + 3,
           "f16_routed_plan tiles " + std::to_string(n_tiles));
    // Verify on-GPU routed plan matches bounds, active tiles, sentinels, and
    // partitions every slot into its expert bucket.
    {
      const uint32_t max_tiles = hy4_f16_routed_max_tiles(slots, experts);
      int32_t* d_in_ids = Device(ids);
      int32_t* d_grows = Device(std::vector<int32_t>(slots, -1));
      int32_t* d_gbounds = Device(std::vector<int32_t>(experts + 1, -1));
      int32_t* d_gtiles = Device(std::vector<int32_t>(max_tiles, 99));
      Expect(
          hy4_f16_routed_plan_gpu(d_in_ids, slots, experts, d_grows, d_gbounds,
                                  d_gtiles, max_tiles, nullptr) == 0,
          "f16_routed_plan_gpu status");
      const auto gbounds = Host(d_gbounds, experts + 1);
      const auto gtiles = Host(d_gtiles, max_tiles);
      const auto grows = Host(d_grows, slots);
      Expect(gbounds == bounds, "f16_routed_plan_gpu bounds");
      for (uint32_t t = 0; t < n_tiles; ++t)
        Expect(gtiles[t] == tiles[t], "f16_routed_plan_gpu tile");
      for (uint32_t t = n_tiles; t < max_tiles; ++t)
        Expect(gtiles[t] == -1, "f16_routed_plan_gpu sentinel");
      std::vector<int> seen(slots, 0);
      for (uint32_t e = 0; e < experts; ++e) {
        for (int32_t p = gbounds[e]; p < gbounds[e + 1]; ++p) {
          const int32_t s = grows[p];
          Expect(s >= 0 && s < (int32_t)slots && ids[s] == (int32_t)e,
                 "f16_routed_plan_gpu bucket");
          ++seen[s];
        }
      }
      for (uint32_t s = 0; s < slots; ++s)
        Expect(seen[s] == 1, "f16_routed_plan_gpu bijective");
      (void)hipFree(d_in_ids);
      (void)hipFree(d_grows);
      (void)hipFree(d_gbounds);
      (void)hipFree(d_gtiles);
    }
    auto* dids = Device(rows);
    auto* dbounds = Device(bounds);
    auto* dtiles = Device(tiles);
    auto* dwg = Device(wg);
    auto* dwu = Device(wu);
    auto* dwd = Device(wd);
    std::vector<uint16_t> xh(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      xh[i] = HalfBits(x[i]);
    auto* dx = Device(xh);
    auto* drw = Device(rw);
    auto* dmid = Device(std::vector<uint16_t>((std::size_t)slots * f));
    float* dy = Device(std::vector<float>((std::size_t)slots * out));
    Expect(
        hy4_f16_routed(HY4_TYPE_Q4_K, dwg, dwu, (uint64_t)f * lat / 256 * 144,
                       dx, used, dids, dbounds, dtiles, n_tiles, drw, limit,
                       dmid, f, lat, nullptr) == 0,
        "f16_routed gate/up status");
    const auto mh = Host(dmid, (std::size_t)slots * f);
    std::vector<float> got(mh.size());
    std::vector<double> mid_r(mh.size());
    for (std::size_t i = 0; i < mh.size(); ++i)
      got[i] = (float)(mid_r[i] = HalfValue(mh[i]));
    Near(got, mid, 4e-3, "f16_routed gate/up");
    Expect(hy4_f16_routed(HY4_TYPE_Q6_K, dwd, nullptr,
                          (uint64_t)out * f / 256 * 210, dmid, 1, dids, dbounds,
                          dtiles, n_tiles, nullptr, 0.0f, dy, out, f,
                          nullptr) == 0,
           "f16_routed down status");
    std::vector<double> want((std::size_t)slots * out);
    for (uint32_t s = 0; s < slots; ++s)
      for (uint32_t r = 0; r < out; ++r) {
        double a = 0;
        for (uint32_t c = 0; c < f; ++c)
          a += dn[((std::size_t)ids[s] * out + r) * f + c] *
               mid_r[(std::size_t)s * f + c];
        want[(std::size_t)s * out + r] = a;
      }
    Near(Host(dy, (std::size_t)slots * out), want, 2e-3, "f16_routed down");
    for (void* p :
         {(void*)dids, (void*)dbounds, (void*)dtiles, (void*)dwg, (void*)dwu,
          (void*)dwd, (void*)dx, (void*)drw, (void*)dmid, (void*)dy})
      (void)hipFree(p);
  }
}

// The verify pass's shared-expert matvecs against the one-token calls the
// decoder makes: bitwise equal, with experts repeated across tokens and an
// invalid (-1) router id.
void TestMoeShared() {
  Expect(hy4_mmq_init(0) == 0, "mmq init");
  const uint32_t experts = 6, used = 4, n = 5, k = 512, m = 96;
  std::vector<int32_t> ids(n * used);
  for (uint32_t t = 0; t < n; ++t) {
    std::vector<int32_t> e(experts);
    std::iota(e.begin(), e.end(), 0);
    std::shuffle(e.begin(), e.end(), g_rng);
    for (uint32_t j = 0; j < used; ++j)
      ids[t * used + j] = e[j];
  }
  ids[2 * used + 1] = -1;
  auto* dids = Device(ids);
  {  // gate/up: one launch per token before
    const auto w = RandomQuant(HY4_TYPE_Q4_K, (std::size_t)experts * m, k);
    const auto x = Random(n * k);
    auto* dw = Device(w);
    auto* dx = Device(x);
    float* a = Device(std::vector<float>(n * used * m, 7.0f));
    float* b = Device(std::vector<float>(n * used * m, 9.0f));
    bool ok = true;
    for (uint32_t t = 0; t < n; ++t)
      ok &= hy4_mmq_moe_vec_typed(HY4_TYPE_Q4_K, dw, dx + t * k,
                                  dids + t * used, a + t * used * m, m, k, 1,
                                  experts, used, nullptr) == 0;
    ok &= hy4_mmq_moe_vec_tokens_typed(HY4_TYPE_Q4_K, dw, dx, dids, b, m, k, n,
                                       experts, used, nullptr) == 0;
    Expect(ok, "moe_vec_tokens status");
    Expect(Host(a, n * used * m) == Host(b, n * used * m),
           "moe_vec_tokens equals one-token calls");
  }
  for (int type : {HY4_TYPE_Q4_K, HY4_TYPE_Q6_K}) {  // down, every slot
    const uint32_t slots = n * used;
    const auto w = RandomQuant(type, (std::size_t)experts * m, k);
    const auto x = Random(slots * k);
    auto* dw = Device(w);
    auto* dx = Device(x);
    float* a = Device(std::vector<float>(slots * m, 7.0f));
    float* b = Device(std::vector<float>(slots * m, 9.0f));
    Expect(hy4_mmq_moe_vec_typed(type, dw, dx, dids, a, m, k, slots, experts, 1,
                                 nullptr) == 0 &&
               hy4_mmq_moe_vec_slots_typed(type, dw, dx, dids, b, m, k, slots,
                                           experts, nullptr) == 0,
           "moe_vec_slots status");
    Expect(
        Host(a, slots * m) == Host(b, slots * m),
        "moe_vec_slots equals the slot matvec, type " + std::to_string(type));
  }
}

void TestDflyAttention() {
  const uint32_t dk = 576, dv = 512, ring = 128, heads = 32, n = 8,
                 sel_count = 70;
  const int32_t limit = 90;
  const float scale = 1.0f / 16.0f;
  auto cache = Random(ring * dk, -1, 1);
  std::vector<uint16_t> cbits(cache.size());
  for (std::size_t i = 0; i < cache.size(); ++i) {
    cbits[i] = HalfBits(cache[i]);
    cache[i] = (float)HalfValue(cbits[i]);
  }
  const auto q = Random(n * heads * dk, -1, 1);
  const auto kva = Random(n * dk, -1, 1);
  const auto sinks = Random(heads, -1, 1);
  std::vector<int32_t> sel(sel_count);
  for (uint32_t j = 0; j < sel_count; ++j) {
    if (j % 11 == 0)
      sel[j] = -1;
    else if (j % 13 == 0)
      sel[j] = limit + 5;
    else
      sel[j] = (int32_t)((j * 7) % (limit + 1));
  }
  const uint64_t work = hy4_dfly_attention_work(n, heads);
  float* dw = Device(std::vector<float>(work));
  float* out = Device(std::vector<float>(n * heads * dv));
  Expect(hy4_dfly_attention(Device(q), Device(cbits), ring, Device(sel),
                            sel_count, limit, Device(kva), Device(sinks), scale,
                            out, n, heads, dk, dv, dw, work, nullptr) == 0,
         "dfly_attention status");
  std::vector<double> want(n * heads * dv, 0.0);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t h = 0; h < heads; ++h) {
      std::vector<double> sc;
      std::vector<const float*> rows;
      double mx = sinks[h];
      for (uint32_t j = 0; j < sel_count; ++j) {
        if (sel[j] < 0 || sel[j] > limit)
          continue;
        const float* kr = &cache[((uint32_t)sel[j] % ring) * dk];
        double d = 0;
        for (uint32_t i = 0; i < dk; ++i)
          d += (double)q[(t * heads + h) * dk + i] * kr[i];
        sc.push_back(d * scale);
        rows.push_back(kr);
        mx = std::max(mx, sc.back());
      }
      for (uint32_t j = 0; j <= t; ++j) {
        const float* kr = &kva[j * dk];
        double d = 0;
        for (uint32_t i = 0; i < dk; ++i)
          d += (double)q[(t * heads + h) * dk + i] * kr[i];
        sc.push_back(d * scale);
        rows.push_back(kr);
        mx = std::max(mx, sc.back());
      }
      double den = std::exp(sinks[h] - mx);
      for (double& e : sc)
        den += (e = std::exp(e - mx));
      for (std::size_t j = 0; j < sc.size(); ++j)
        for (uint32_t c = 0; c < dv; ++c)
          want[(t * heads + h) * dv + c] += sc[j] / den * rows[j][c];
    }
  Near(Host(out, n * heads * dv), want, 1e-5, "dfly_attention");

  // Context-only mode (kva == nullptr, used by DFly2-B6 AttentiveCorrection)
  // plus hy4_dfly_block_gated_attn on top.
  const uint32_t slot = 4;
  const auto q1 = Random(heads * dk, -1, 1);
  const auto block_kv = Random((slot + 1) * dk, -1, 1);
  const auto rel_bias = Random(heads * 16, -0.5f, 0.5f);
  const auto block_sink = Random(heads, -1, 1);
  const auto gate_raw = Random(heads, -1, 1);
  const auto gate_bias = Random(heads * 16, -0.5f, 0.5f);
  float* out1 = Device(std::vector<float>(heads * dv));
  Expect(hy4_dfly_attention(Device(q1), Device(cbits), ring, Device(sel),
                            sel_count, limit, nullptr, Device(sinks), scale,
                            out1, 1, heads, dk, dv, dw, work, nullptr) == 0,
         "dfly_attention context-only status");
  Expect(hy4_dfly_block_gated_attn(Device(q1), Device(block_kv),
                                   Device(rel_bias), Device(block_sink),
                                   Device(gate_raw), Device(gate_bias), scale,
                                   slot, heads, dk, dv, out1, nullptr) == 0,
         "dfly_block_gated_attn status");
  std::vector<double> want1(heads * dv, 0.0);
  for (uint32_t h = 0; h < heads; ++h) {
    // Context-only read.
    std::vector<double> sc;
    std::vector<const float*> rows;
    double mx = sinks[h];
    for (uint32_t j = 0; j < sel_count; ++j) {
      if (sel[j] < 0 || sel[j] > limit)
        continue;
      const float* kr = &cache[((uint32_t)sel[j] % ring) * dk];
      double d = 0;
      for (uint32_t i = 0; i < dk; ++i)
        d += (double)q1[h * dk + i] * kr[i];
      sc.push_back(d * scale);
      rows.push_back(kr);
      mx = std::max(mx, sc.back());
    }
    double den = std::exp(sinks[h] - mx);
    for (double& e : sc)
      den += (e = std::exp(e - mx));
    for (std::size_t j = 0; j < sc.size(); ++j)
      for (uint32_t c = 0; c < dv; ++c)
        want1[h * dv + c] += sc[j] / den * rows[j][c];

    // Gated block-prefix read over 0..slot.
    double bmx = block_sink[h];
    std::vector<double> bsc(slot + 1);
    for (uint32_t t = 0; t <= slot; ++t) {
      double d = 0;
      for (uint32_t i = 0; i < dk; ++i)
        d += (double)q1[h * dk + i] * block_kv[t * dk + i];
      bsc[t] = d * scale + rel_bias[h * 16 + (slot - t)];
      bmx = std::max(bmx, bsc[t]);
    }
    double bden = std::exp(block_sink[h] - bmx);
    for (uint32_t t = 0; t <= slot; ++t)
      bden += (bsc[t] = std::exp(bsc[t] - bmx));
    const double g = std::tanh((double)gate_raw[h] + gate_bias[h * 16 + slot]);
    for (uint32_t t = 0; t <= slot; ++t)
      for (uint32_t c = 0; c < dv; ++c)
        want1[h * dv + c] += g * (bsc[t] / bden) * block_kv[t * dk + c];
  }
  Near(Host(out1, heads * dv), want1, 1e-5, "dfly_block_gated_attn");
}

void TestQuantizeQ4K() {
  const uint64_t sbs = 6;
  const auto vals = Random(sbs * 256, -2.0f, 2.0f);
  std::vector<uint16_t> half_in(sbs * 256), bf16_in(sbs * 256);
  std::vector<double> half_ref(sbs * 256), bf16_ref(sbs * 256);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    half_in[i] = HalfBits(vals[i]);
    half_ref[i] = HalfValue(half_in[i]);
    uint32_t bits;
    std::memcpy(&bits, &vals[i], 4);
    bf16_in[i] = static_cast<uint16_t>(bits >> 16);
    const uint32_t wide = static_cast<uint32_t>(bf16_in[i]) << 16;
    float f;
    std::memcpy(&f, &wide, 4);
    bf16_ref[i] = f;
  }
  uint8_t* dq_h = Device(std::vector<uint8_t>(sbs * 144));
  uint8_t* dq_b = Device(std::vector<uint8_t>(sbs * 144));
  uint8_t* dq_q8 = Device(std::vector<uint8_t>(sbs * 144));
  void* d_q8 = Device(std::vector<uint8_t>(sbs * 8 * 34));
  Expect(hy4_quantize_q4_k_half(Device(half_in), sbs, dq_h, nullptr) == 0 &&
             hy4_quantize_q4_k_bf16(Device(bf16_in), sbs, dq_b, nullptr) == 0 &&
             hy4_quantize_q8_0_half(Device(half_in), sbs * 8, d_q8, nullptr) ==
                 0 &&
             hy4_quantize_q4_k_q8_0(d_q8, sbs, dq_q8, nullptr) == 0,
         "quantize_q4_k status");
  auto rms_err = [](const std::vector<double>& a,
                    const std::vector<double>& b) {
    double se = 0, ss = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double d = a[i] - b[i];
      se += d * d;
      ss += b[i] * b[i];
    }
    return std::sqrt(se / ss);
  };
  const auto deq_h = Dequant(HY4_TYPE_Q4_K, Host(dq_h, sbs * 144));
  const auto deq_b = Dequant(HY4_TYPE_Q4_K, Host(dq_b, sbs * 144));
  const auto deq_q8 = Dequant(HY4_TYPE_Q4_K, Host(dq_q8, sbs * 144));
  // Theoretical 4-bit uniform RMS floor on [-2, 2] is 1/15 ~= 0.0667.
  Expect(rms_err(deq_h, half_ref) < 0.08, "quantize_q4_k_half accuracy");
  Expect(rms_err(deq_b, bf16_ref) < 0.08, "quantize_q4_k_bf16 accuracy");
  Expect(rms_err(deq_q8, half_ref) < 0.08, "quantize_q4_k_q8_0 accuracy");
  // Exact 4-bit grid values (sub-block j uses values -1 + (0..15) / 8) must
  // round-trip with negligible error, verifying scale/min/nibble layout.
  std::vector<uint16_t> grid_h(256);
  std::vector<double> grid_ref(256);
  for (int j = 0; j < 8; ++j)
    for (int i = 0; i < 32; ++i) {
      const float v = -1.0f + static_cast<float>((i + j) % 16) * 0.125f;
      grid_h[j * 32 + i] = HalfBits(v);
      grid_ref[j * 32 + i] = v;
    }
  uint8_t* dq_grid = Device(std::vector<uint8_t>(144));
  Expect(hy4_quantize_q4_k_half(Device(grid_h), 1, dq_grid, nullptr) == 0,
         "quantize_q4_k grid status");
  const auto deq_grid = Dequant(HY4_TYPE_Q4_K, Host(dq_grid, 144));
  Expect(rms_err(deq_grid, grid_ref) < 1e-3, "quantize_q4_k grid round-trip");
}

// Row i's noise of a draw, as the head screen's kernels compute it.
double HeadGumbel(uint64_t seed, uint32_t i) {
  uint64_t h = seed + (uint64_t{i} + 1) * 0x9E3779B97F4A7C15ull;
  h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
  h ^= h >> 31;
  const double v = (static_cast<double>(h >> 32) + 0.5) * 0x1p-32;
  return -std::log(-std::log1p(-v));
}

void TestSampleAndArgmaxBatch() {
  const uint32_t rows = 5, dim = 4099;
  std::vector<float> x(rows * dim);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
  for (float& v : x)
    v = dist(rng);
  // Plant ties, NaNs, infinities, and known winners.
  x[0 * dim + 100] = 9.0f;
  x[0 * dim + 200] = 9.0f;  // lower index 100 wins
  x[0 * dim + 300] = std::numeric_limits<float>::quiet_NaN();
  x[0 * dim + 400] = std::numeric_limits<float>::infinity();
  x[1 * dim + 4098] = 12.0f;
  for (uint32_t i = 0; i < dim; ++i)
    x[2 * dim + i] =
        std::numeric_limits<float>::quiet_NaN();  // no finite -> -1

  float* dx = Device(x);
  float* work = Device(std::vector<float>(hy4_argmax_work_floats_batch(rows)));
  int32_t* dout = Device(std::vector<int32_t>(rows, -99));
  Expect(hy4_argmax_rows(dx, rows, dim, work, dout, nullptr) == 0,
         "argmax_rows status");
  const auto got = Host(dout, rows);
  Expect(got[0] == 100, "argmax_rows tie and non-finite");
  Expect(got[1] == 4098, "argmax_rows tail");
  Expect(got[2] == -1, "argmax_rows all NaN");
  for (uint32_t r = 3; r < rows; ++r) {
    int32_t ref = -1;
    float best = -INFINITY;
    for (uint32_t i = 0; i < dim; ++i) {
      const float v = x[r * dim + i];
      if (std::isfinite(v) && (ref < 0 || v > best)) {
        best = v;
        ref = static_cast<int32_t>(i);
      }
    }
    Expect(got[r] == ref, "argmax_rows random");
  }

  // Device sampling: unmasked softmax, masked softmax, and masked greedy.
  void* scratch = Device(std::vector<uint8_t>(HY4_SAMPLE_SCRATCH_BYTES));
  const uint32_t nwords = (dim + 31) / 32;
  std::vector<uint32_t> mask(nwords, 0);
  // Admit only tokens 7, 1001, 2500, 4097 (excludes raw argmax 100 and 200).
  const uint32_t allowed[] = {7, 1001, 2500, 4097};
  for (uint32_t a : allowed)
    mask[a >> 5] |= 1u << (a & 31);
  x[0 * dim + 7] = 1.0f;
  x[0 * dim + 1001] = 4.0f;
  x[0 * dim + 2500] = 2.0f;
  x[0 * dim + 4097] = 3.0f;
  (void)hipMemcpy(dx, x.data(), dim * sizeof(float), hipMemcpyHostToDevice);
  uint32_t* dmask = Device(mask);

  hy4_sample_result res{};
  // Masked greedy (temperature == 0).
  Expect(hy4_sample_row(dx, dim, dmask, 0.0f, 0, scratch, &res, nullptr) == 0,
         "sample_row masked greedy status");
  Expect(res.degenerate == 0 && res.token == 1001 && res.argmax == 100,
         "sample_row masked greedy winner and raw argmax");

  // Draws: the largest logit + temperature * noise, masked and not.
  const float temp = 0.8f;
  for (const bool masked : {true, false}) {
    for (uint64_t d = 0; d < 50; ++d) {
      const uint64_t seed = 0x3fe5a5a5deadbeefull + d * 0x10001ull;
      const float* row = x.data() + 3 * dim;
      int32_t ref = -1, raw = -1;
      double best = 0.0;
      for (uint32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(row[i]))
          continue;
        if (raw < 0 || row[i] > row[raw])
          raw = static_cast<int32_t>(i);
        if (masked && !((mask[i >> 5] >> (i & 31)) & 1u))
          continue;
        const double v = row[i] + temp * HeadGumbel(seed, i);
        if (ref < 0 || v > best) {
          best = v;
          ref = static_cast<int32_t>(i);
        }
      }
      Expect(hy4_sample_row(dx + 3 * dim, dim, masked ? dmask : nullptr, temp,
                            seed, scratch, &res, nullptr) == 0,
             "sample_row draw status");
      Expect(res.degenerate == 0 && res.token == ref && res.argmax == raw,
             "sample_row draw");
    }
  }

  // Their frequencies against softmax over the four admitted tokens.
  double wts[4], total = 0.0;
  for (int k = 0; k < 4; ++k)
    total += wts[k] = std::exp((x[allowed[k]] - 4.0) / temp);
  constexpr int kDraws = 4000;
  int count[4] = {};
  std::uniform_real_distribution<double> uniform;
  for (int d = 0; d < kDraws; ++d) {
    const double u = uniform(rng);
    uint64_t seed;
    std::memcpy(&seed, &u, 8);
    (void)hy4_sample_row(dx, dim, dmask, temp, seed, scratch, &res, nullptr);
    for (int k = 0; k < 4; ++k)
      count[k] += res.token == static_cast<int32_t>(allowed[k]);
  }
  Expect(count[0] + count[1] + count[2] + count[3] == kDraws,
         "sample_row stays in the mask");
  for (int k = 0; k < 4; ++k) {
    const double p = wts[k] / total;
    Expect(std::fabs(count[k] - p * kDraws) <
               5.0 * std::sqrt(p * (1 - p) * kDraws) + 1.0,
           "sample_row frequencies");
  }

  // Empty mask -> degenerate.
  uint32_t* dzero = Device(std::vector<uint32_t>(nwords, 0));
  Expect(hy4_sample_row(dx, dim, dzero, temp, 1, scratch, &res, nullptr) == 0,
         "sample_row empty mask status");
  Expect(res.degenerate == 1, "sample_row empty mask degenerate");
}

void TestHeadScreen() {
  constexpr uint32_t rows = 8192, k = HY4_HEAD_SCREEN_COLS, n = 11;
  std::mt19937 rng(17);
  std::normal_distribution<float> gauss;
  // Rows of different sizes with a part along the inputs, so that logits
  // spread as a real head's do.
  std::vector<float> x(n * k), dir(k);
  for (float& v : dir)
    v = gauss(rng);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t j = 0; j < k; ++j)
      x[t * k + j] = 0.5f * dir[j] + gauss(rng) * (j % 97 == 0 ? 8.0f : 1.0f);
  std::vector<uint16_t> w(std::size_t{rows} * k);
  for (uint32_t r = 0; r < rows; ++r) {
    const float size = 0.02f + 0.03f * static_cast<float>(r % 7) / 7.0f;
    const float along = 0.004f * gauss(rng);
    for (uint32_t j = 0; j < k; ++j) {
      const float v = size * gauss(rng) + along * dir[j];
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      w[std::size_t{r} * k + j] = static_cast<uint16_t>(bits >> 16);
    }
  }
  // Equal rows tie: the lower one wins.
  std::copy_n(w.begin() + 5000 * k, k, w.begin() + 77 * k);

  uint16_t* dw = Device(w);
  float* dx = Device(x);
  float* dy = Device(std::vector<float>(n * rows));
  Expect(hy4_gemv_float(HY4_TYPE_BF16, dw, dx, dy, rows, k, n, nullptr) == 0,
         "head screen full head");
  const auto y = Host(dy, n * rows);
  void* sketch = Device(std::vector<uint8_t>(hy4_head_sketch_bytes(rows)));
  void* scratch =
      Device(std::vector<uint8_t>(hy4_head_screen_scratch_bytes(rows)));
  int32_t* dout = Device(std::vector<int32_t>(n, -9));
  Expect(hy4_head_sketch(dw, rows, sketch, nullptr) == 0, "head sketch");
  Expect(hy4_head_screen(sketch, rows, dx, n, scratch, nullptr) == 0,
         "head screen status");

  std::vector<uint32_t> mask(rows / 32);
  for (uint32_t& v : mask)
    v = rng() & rng() & rng();
  uint32_t* dmask = Device(mask);
  for (const bool masked : {false, true}) {
    for (const float temp : {0.0f, 0.3f, 0.9f, 2.0f}) {
      for (uint64_t draw = 0; draw < (temp > 0.0f ? 20 : 1); ++draw) {
        const uint64_t seed = 0x3fe5a5a5deadbeefull + draw * 0x10001ull;
        Expect(hy4_head_select(dw, rows, dx, 0, n, masked ? dmask : nullptr,
                               temp, seed, scratch, dout, nullptr) == 0,
               "head select status");
        const auto got = Host(dout, n);
        for (uint32_t t = 0; t < n; ++t) {
          int32_t ref = -1;
          double best = 0.0;
          for (uint32_t i = 0; i < rows; ++i) {
            if (masked && !((mask[i / 32] >> (i % 32)) & 1u))
              continue;
            const double v = y[t * rows + i] +
                             (temp > 0.0f ? temp * HeadGumbel(seed, i) : 0.0);
            if (ref < 0 || v > best) {
              best = v;
              ref = static_cast<int32_t>(i);
            }
          }
          Expect(got[t] == ref,
                 masked ? "head select masked row" : "head select row");
        }
      }
    }
  }

  // hy4_add_gumbel on the full logits, their last rows permuted as a drafter's
  // table is, has its maximum at hy4_head_select's draw.
  constexpr uint32_t kHead = 5000;
  std::vector<int32_t> ids(rows - kHead);
  std::iota(ids.begin(), ids.end(), static_cast<int32_t>(kHead));
  std::shuffle(ids.begin(), ids.end(), rng);
  int32_t* dids = Device(ids);
  for (uint32_t t = 0; t < n; ++t) {
    const uint64_t seed = 0x3fd1234500000000ull + t * 0x10001ull;
    std::vector<float> l(y.begin() + t * rows, y.begin() + t * rows + kHead);
    for (const int32_t id : ids)
      l.push_back(y[t * rows + id]);
    float* dl = Device(l);
    Expect(hy4_add_gumbel(dl, kHead, dids, rows - kHead, 0.9f, seed, nullptr) ==
                   0 &&
               hy4_head_select(dw, rows, dx, t, 1, nullptr, 0.9f, seed, scratch,
                               dout, nullptr) == 0,
           "add gumbel status");
    const auto noisy = Host(dl, rows);
    const auto at = static_cast<uint32_t>(
        std::max_element(noisy.begin(), noisy.end()) - noisy.begin());
    Expect((at < kHead ? static_cast<int32_t>(at) : ids[at - kHead]) ==
               Host(dout, 1)[0],
           "add gumbel draws hy4_head_select's row");
  }

  // One input of the batch, and its draws against softmax over four rows.
  const uint32_t t = 9, four[] = {12, 77, 4000, 8191};
  std::vector<uint32_t> few(rows / 32, 0);
  double weight[4], total = 0.0, top = -INFINITY;
  for (uint32_t i : four) {
    few[i / 32] |= 1u << (i % 32);
    top = std::max<double>(top, y[t * rows + i]);
  }
  const float temp = 3.0f;
  for (int j = 0; j < 4; ++j)
    total += weight[j] = std::exp((y[t * rows + four[j]] - top) / temp);
  uint32_t* dfew = Device(few);
  constexpr int kDraws = 4000;
  int count[4] = {};
  std::uniform_real_distribution<double> uniform;
  for (int d = 0; d < kDraws; ++d) {
    const double u = uniform(rng);
    uint64_t seed;
    std::memcpy(&seed, &u, 8);
    (void)hy4_head_select(dw, rows, dx, t, 1, dfew, temp, seed, scratch, dout,
                          nullptr);
    const int32_t got = Host(dout, 1)[0];
    for (int j = 0; j < 4; ++j)
      count[j] += got == static_cast<int32_t>(four[j]);
  }
  Expect(count[0] + count[1] + count[2] + count[3] == kDraws,
         "head select stays in the mask");
  for (int j = 0; j < 4; ++j) {
    const double p = weight[j] / total;
    Expect(std::fabs(count[j] - p * kDraws) <
               5.0 * std::sqrt(p * (1 - p) * kDraws) + 1.0,
           "head select frequencies");
  }

  uint32_t* dnone = Device(std::vector<uint32_t>(rows / 32, 0));
  Expect(hy4_head_select(dw, rows, dx, 0, 1, dnone, 0.9f, 1, scratch, dout,
                         nullptr) == 0 &&
             Host(dout, 1)[0] == -1,
         "head select empty mask");

  // Filtered sampling (top_k, top_k+top_p, min_p, top_p alone, min_p+top_p,
  // combined) with Gumbel-max on both screened BF16 head and unscreened logits.
  auto ref_filtered = [&](uint32_t row_t, bool masked, float temperature,
                          int32_t top_k, float top_p, float min_p,
                          uint64_t seed) {
    std::vector<std::pair<float, int32_t>> cand;
    for (uint32_t i = 0; i < rows; ++i) {
      if (masked && !((mask[i / 32] >> (i % 32)) & 1u))
        continue;
      cand.push_back({y[row_t * rows + i], static_cast<int32_t>(i)});
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (top_k > 0 && static_cast<size_t>(top_k) < cand.size())
      cand.resize(static_cast<size_t>(top_k));
    const double mx = static_cast<double>(cand[0].first);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    if (top_p < 1.0f && cand.size() > 1) {
      double sum = 0.0;
      for (const auto& c : cand)
        sum += std::exp((static_cast<double>(c.first) - mx) * inv_t);
      double cum = 0.0;
      size_t keep = 0;
      while (keep < cand.size()) {
        cum += std::exp((static_cast<double>(cand[keep].first) - mx) * inv_t);
        ++keep;
        if (cum >= static_cast<double>(top_p) * sum)
          break;
      }
      cand.resize(keep);
    }
    if (min_p > 0.0f && cand.size() > 1) {
      const double thr = static_cast<double>(temperature) *
                         std::log(static_cast<double>(min_p));
      size_t keep = 0;
      while (keep < cand.size() &&
             static_cast<double>(cand[keep].first) - mx >= thr)
        ++keep;
      cand.resize(std::max<size_t>(1, keep));
    }
    int32_t best_row = -1;
    float best_sc = 0.0f;
    for (const auto& c : cand) {
      const float sc =
          c.first +
          temperature * HeadGumbel(seed, static_cast<uint32_t>(c.second));
      if (best_row < 0 || sc > best_sc ||
          (sc == best_sc && c.second < best_row)) {
        best_sc = sc;
        best_row = c.second;
      }
    }
    return best_row;
  };
  struct FilterCase {
    int32_t top_k;
    float top_p;
    float min_p;
  };
  const FilterCase fcases[] = {
      {40, 1.0f, 0.0f}, {40, 0.9f, 0.0f}, {0, 1.0f, 0.05f},
      {0, 0.9f, 0.0f},  {0, 0.9f, 0.05f}, {64, 0.95f, 0.05f},
  };
  void* s_scratch = Device(std::vector<uint8_t>(HY4_SAMPLE_SCRATCH_BYTES));
  int32_t ref_raw_argmax = -1;
  float ref_raw_best = 0.0f;
  for (uint32_t i = 0; i < rows; ++i) {
    if (ref_raw_argmax < 0 || y[3 * rows + i] > ref_raw_best) {
      ref_raw_best = y[3 * rows + i];
      ref_raw_argmax = static_cast<int32_t>(i);
    }
  }
  for (const auto& fc : fcases) {
    for (const bool masked : {false, true}) {
      for (uint64_t draw = 0; draw < 5; ++draw) {
        const uint64_t seed = 0x3fe5a5a5deadbeefull + draw * 0x10001ull;
        const int32_t want =
            ref_filtered(3, masked, 0.9f, fc.top_k, fc.top_p, fc.min_p, seed);
        Expect(hy4_head_sample_filtered(
                   dw, rows, dx, 3, masked ? dmask : nullptr, 0.9f, fc.top_k,
                   fc.top_p, fc.min_p, 1, seed, scratch, dout, nullptr) == 0,
               "head sample filtered status");
        const int32_t got = Host(dout, 1)[0];
        // Screened top_p may return -1 when its tail bound straddles a boundary
        // (caller falls back to exact host Gumbel-max), otherwise must match.
        if (got >= 0) {
          Expect(got == want, "head sample filtered exact match");
        } else {
          Expect(fc.top_k == 0 && fc.top_p < 1.0f,
                 "non-top_p filtered screen should not return -1");
        }
        hy4_sample_result sres{};
        Expect(hy4_sample_row_filtered(dy + 3 * rows, rows,
                                       masked ? dmask : nullptr, 0.9f, fc.top_k,
                                       fc.top_p, fc.min_p, 1, seed, s_scratch,
                                       &sres, nullptr) == 0,
               "sample row filtered status");
        Expect(sres.argmax == ref_raw_argmax, "sample row filtered raw argmax");
        if (!sres.degenerate) {
          Expect(sres.token == want, "sample row filtered exact match");
        } else {
          Expect(fc.top_k == 0 && fc.top_p < 1.0f,
                 "non-top_p sample row filtered should not degenerate");
        }
      }
    }
  }

  w[123] = 0x7f80;  // infinity
  Expect(hy4_head_sketch(Device(w), rows, sketch, nullptr) != 0,
         "head sketch refuses infinite weights");
}

void TestDecodeFusions() {
  // 1. hy4_rms_norm_add == hy4_rms_norm + hy4_add
  const uint32_t rows = 5, dim = 256;
  const float eps = 1e-6f;
  const auto y = Random(rows * dim), x = Random(rows * dim), w = Random(dim);
  float* dy = Device(y);
  float* dx1 = Device(x);
  float* dx2 = Device(x);
  float* dw = Device(w);
  float* tmp = Device(std::vector<float>(rows * dim));
  Expect(hy4_rms_norm(dy, dw, tmp, rows, dim, dim, eps, nullptr) == 0 &&
             hy4_add(dx1, tmp, dx1, rows * dim, nullptr) == 0,
         "rms_norm_add ref status");
  Expect(hy4_rms_norm_add(dy, dw, dx2, rows, dim, eps, nullptr) == 0,
         "rms_norm_add status");
  const auto r1 = Host(dx1, rows * dim), r2 = Host(dx2, rows * dim);
  Expect(std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(float)) == 0,
         "rms_norm_add bit-exact");

  // 2. hy4_rms_norm_pair_cat == 2x hy4_rms_norm into [rows][2*dim]
  const auto w2 = Random(dim);
  float* dw2 = Device(w2);
  float* cat1 = Device(std::vector<float>(rows * 2 * dim));
  float* cat2 = Device(std::vector<float>(rows * 2 * dim));
  Expect(
      hy4_copy_2d(cat1, 2 * dim, dy, dim, dim, rows, nullptr) == 0 &&
          hy4_copy_2d(cat1 + dim, 2 * dim, dx1, dim, dim, rows, nullptr) == 0 &&
          hy4_rms_norm(cat1, dw, cat1, rows, dim, 2 * dim, eps, nullptr) == 0 &&
          hy4_rms_norm(cat1 + dim, dw2, cat1 + dim, rows, dim, 2 * dim, eps,
                       nullptr) == 0,
      "rms_norm_pair_cat ref status");
  Expect(hy4_rms_norm_pair_cat(dy, dw, dx1, dw2, cat2, rows, dim, eps,
                               nullptr) == 0,
         "rms_norm_pair_cat status");
  const auto c1 = Host(cat1, rows * 2 * dim), c2 = Host(cat2, rows * 2 * dim);
  Expect(std::memcmp(c1.data(), c2.data(), c1.size() * sizeof(float)) == 0,
         "rms_norm_pair_cat bit-exact");

  // 3. Compare both projections, including a one-token tail after two tiles.
  const uint32_t m = 128, k = 128, n = 7;
  const auto qw1 = RandomQuant(HY4_TYPE_Q8_0, m, k);
  const auto qw2 = RandomQuant(HY4_TYPE_Q8_0, m, k);
  auto* dqw1 = Device(qw1);
  auto* dqw2 = Device(qw2);
  auto check_pair = [&](const std::vector<float>& input) {
    const auto count = static_cast<uint32_t>(input.size() / k);
    auto* dix = Device(input);
    float* out1 = Device(std::vector<float>(count * 2 * m));
    float* out2 = Device(std::vector<float>(count * 2 * m));
    Expect(hy4_gemv_q8_0_grouped(dqw1, dix, out1, m, k, 1, count, k, 0, 2 * m,
                                 0, nullptr) == 0 &&
               hy4_gemv_q8_0_grouped(dqw2, dix, out1 + m, m, k, 1, count, k, 0,
                                     2 * m, 0, nullptr) == 0,
           "gemv_q8_0_pair_strided ref status");
    Expect(hy4_gemv_q8_0_pair_strided(dqw1, dqw2, dix, out2, m, k, count,
                                      nullptr) == 0,
           "gemv_q8_0_pair_strided status");
    const auto p1 = Host(out1, count * 2 * m), p2 = Host(out2, count * 2 * m);
    Expect(std::memcmp(p1.data(), p2.data(), p1.size() * sizeof(float)) == 0,
           "gemv_q8_0_pair_strided bit-exact");
  };
  check_pair(Random(n * k));
  std::vector<float> tail(17 * k);
  std::iota(tail.begin(), tail.end(), 1.0f);
  check_pair(tail);

  // 4. hy4_mla_prep_store == hy4_mla_prep + hy4_store_rows_half
  const uint32_t ql = 256, kvl = 128, nrot = 64, dk = kvl + nrot, ring = 32;
  const auto qr = Random(n * ql), kva = Random(n * dk);
  const auto qn = Random(ql), kvn = Random(kvl);
  std::vector<int32_t> pos(n);
  for (uint32_t i = 0; i < n; ++i)
    pos[i] = 10 + static_cast<int32_t>(i);
  float *dqr1 = Device(qr), *dqr2 = Device(qr);
  float *dkva1 = Device(kva), *dkva2 = Device(kva);
  float *dqn = Device(qn), *dkvn = Device(kvn);
  int32_t* dpos = Device(pos);
  uint16_t* kv1 = Device(std::vector<uint16_t>(ring * dk, 0));
  uint16_t* kv2 = Device(std::vector<uint16_t>(ring * dk, 0));
  Expect(
      hy4_mla_prep(dqr1, dqn, ql, dkva1, dkvn, kvl, dk, dpos, nullptr, nrot,
                   10000.0f, eps, n, nullptr) == 0 &&
          hy4_store_rows_half(dkva1, dk, kv1, ring, dpos, n, dk, nullptr) == 0,
      "mla_prep_store ref status");
  Expect(
      hy4_mla_prep_store(dqr2, dqn, ql, dkva2, dkvn, kvl, dk, dpos, nullptr,
                         nrot, 10000.0f, eps, kv2, ring, dpos, n, nullptr) == 0,
      "mla_prep_store status");
  const auto k1 = Host(kv1, ring * dk), k2 = Host(kv2, ring * dk);
  Expect(std::memcmp(k1.data(), k2.data(), k1.size() * sizeof(uint16_t)) == 0,
         "mla_prep_store bit-exact");

  // 5. hy4_kpool_pool_rope == hy4_kpool_pool + hy4_rope_3d
  const uint32_t kpool = 4, d = 128, ng = 3, pring = 16;
  const auto krows = Random(ring * 2 * d);
  const auto ape = Random(kpool * d), nw = Random(d);
  std::vector<int32_t> grps{2, 3, 4}, gpos{8, 12, 16};
  float *dkr = Device(krows), *dape = Device(ape), *dnw = Device(nw);
  int32_t *dgrps = Device(grps), *dgpos = Device(gpos);
  float* po1 = Device(std::vector<float>(pring * d, 0.0f));
  float* po2 = Device(std::vector<float>(pring * d, 0.0f));
  Expect(hy4_kpool_pool(dkr, ring, dgrps, ng, kpool, dape, dnw, eps, po1, pring,
                        d, nullptr) == 0 &&
             hy4_rope_3d(po1 + std::size_t{grps[0]} * d, dgpos, nullptr, ng, 1,
                         d, 0, d - nrot, nrot, 10000.0f, nullptr) == 0,
         "kpool_pool_rope ref status");
  Expect(hy4_kpool_pool_rope(dkr, ring, dgrps, dgpos, nullptr, ng, kpool, dape,
                             dnw, eps, nrot, 10000.0f, po2, pring, d,
                             nullptr) == 0,
         "kpool_pool_rope status");
  const auto pr1 = Host(po1, pring * d), pr2 = Host(po2, pring * d);
  Expect(std::memcmp(pr1.data(), pr2.data(), pr1.size() * sizeof(float)) == 0,
         "kpool_pool_rope bit-exact");

  // 6. Prefill FP16 activation fusions: swiglu_half, sum_slots_half,
  // add_rms_norm (both fast dim<=3072 and general dim>3072).
  {
    const uint32_t rows = 5, dim = 512, k = 8;
    const auto ga = Random(rows * dim, -4, 4), up = Random(rows * dim, -4, 4);
    float* yf = Device(std::vector<float>(rows * dim));
    uint16_t* yh = Device(std::vector<uint16_t>(rows * dim));
    uint16_t* yh_ref = Device(std::vector<uint16_t>(rows * dim));
    std::vector<int32_t> pos(rows);
    for (uint32_t i = 0; i < rows; ++i)
      pos[i] = (int32_t)i;
    int32_t* dpos = Device(pos);
    Expect(hy4_swiglu(Device(ga), Device(up), nullptr, yf, rows, dim, 0.0f,
                      nullptr) == 0 &&
               hy4_store_rows_half(yf, dim, yh_ref, rows, dpos, rows, dim,
                                   nullptr) == 0 &&
               hy4_swiglu_half(Device(ga), Device(up), nullptr, yh, rows, dim,
                               0.0f, nullptr) == 0,
           "swiglu_half status");
    Expect(Host(yh, rows * dim) == Host(yh_ref, rows * dim),
           "swiglu_half bit-exact");

    const auto sl = Random(rows * k * dim, -2, 2);
    float* sf = Device(std::vector<float>(rows * dim));
    uint16_t* sh = Device(std::vector<uint16_t>(rows * dim));
    uint16_t* sh_ref = Device(std::vector<uint16_t>(rows * dim));
    Expect(hy4_sum_slots(Device(sl), sf, rows, k, dim, nullptr) == 0 &&
               hy4_store_rows_half(sf, dim, sh_ref, rows, dpos, rows, dim,
                                   nullptr) == 0 &&
               hy4_sum_slots_half(Device(sl), sh, rows, k, dim, nullptr) == 0,
           "sum_slots_half status");
    Expect(Host(sh, rows * dim) == Host(sh_ref, rows * dim),
           "sum_slots_half bit-exact");

    for (uint32_t adim : {3072u, 3328u}) {
      const auto a = Random(rows * adim, -3, 3), b = Random(rows * adim, -3, 3);
      const auto w = Random(adim, 0.5f, 1.5f);
      float *da1 = Device(a), *db1 = Device(b), *dw = Device(w);
      float *da2 = Device(a), *db2 = Device(b);
      Expect(
          hy4_add(da1, db1, da1, uint64_t{rows} * adim, nullptr) == 0 &&
              hy4_rms_norm(da1, dw, da1, rows, adim, adim, eps, nullptr) == 0 &&
              hy4_add_rms_norm(da2, db2, dw, da2, rows, adim, eps, nullptr) ==
                  0,
          "add_rms_norm status");
      Expect(Host(da1, rows * adim) == Host(da2, rows * adim),
             "add_rms_norm bit-exact");
    }
  }
}

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::fprintf(stderr, "SKIP: no HIP device\n");
    return 77;
  }
  TestQ8_0();
  TestRmsNorm();
  TestHyperConnections();
  TestHcDecode();
  TestGemv();
  TestRope();
  TestMlaPrep();
  TestMlaAttention();
  TestDflyAttention();
  TestMlaPrefill();
  TestRows();
  TestArgmax();
  TestSampleAndArgmaxBatch();
  TestHeadScreen();
  TestDecodeFusions();
  TestQuantizeHalf();
  TestQuantizeBf16();
  TestQuantizeQ4KGgml();
  TestQuantizeQ4K();
  TestGatherRows();
  TestElementwise();
  TestRoute();
  TestEngram();
  TestKpool();
  TestAttnSoftmax();
  TestF16Matmul();
  TestDecodeGemv();
  TestExpertGemv();
  TestSgemm();
  TestBf16();
  TestMoeShared();
  // Q5_0 Engram + Q5_0 indexer pair + mixed Q4_K/Q6_K & Q5_K routed experts.
  {
    const uint32_t n = 7, cols = 8, d = 96;
    const auto q5_rows = RandomQuant(HY4_TYPE_Q5_0, n * cols, d);
    const auto q5_dec = Dequant(HY4_TYPE_Q5_0, q5_rows);
    const auto valid = Random(n * cols, 0.0f, 1.0f);
    const auto norm_w = Random(cols * d, 0.5f, 1.5f);
    float* out = Device(std::vector<float>(n * cols * d));
    Expect(hy4_engram_rows_q5_0(Device(q5_rows), Device(valid), Device(norm_w),
                                out, n, cols, d, 1e-6f, nullptr) == 0,
           "engram_rows_q5_0 status");
    std::vector<double> want(n * cols * d);
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t c = 0; c < cols; ++c) {
        double ss = 0;
        const std::size_t off = ((std::size_t)t * cols + c) * d;
        for (uint32_t i = 0; i < d; ++i)
          ss += q5_dec[off + i] * q5_dec[off + i];
        const double s = 1.0 / std::sqrt(ss / d + 1e-6);
        for (uint32_t i = 0; i < d; ++i)
          want[off + i] =
              q5_dec[off + i] * s * norm_w[c * d + i] * valid[t * cols + c];
      }
    Near(Host(out, n * cols * d), want, 2e-5, "engram_rows_q5_0");

    // Q5_0 grouped & pair strided (indexer 128x128).
    const uint32_t m = 128, k = 128;
    const auto w1 = RandomQuant(HY4_TYPE_Q5_0, m, k);
    const auto w2 = RandomQuant(HY4_TYPE_Q5_0, m, k);
    const auto d1 = Dequant(HY4_TYPE_Q5_0, w1);
    const auto d2 = Dequant(HY4_TYPE_Q5_0, w2);
    auto *dw1 = Device(w1), *dw2 = Device(w2);
    for (uint32_t nt : {1u, 5u, 37u}) {
      const auto x = Random(nt * k, -2.0f, 2.0f);
      float* dx = Device(x);
      float* y1 = Device(std::vector<float>(nt * m));
      float* yp = Device(std::vector<float>(nt * 2 * m));
      Expect(hy4_gemv_q5_0_grouped(dw1, dx, y1, m, k, 1, nt, k, 0, m, 0,
                                   nullptr) == 0 &&
                 hy4_gemv_q5_0_pair_strided(dw1, dw2, dx, yp, m, k, nt,
                                            nullptr) == 0,
             "gemv_q5_0 status");
      std::vector<double> want1(nt * m), wantp(nt * 2 * m);
      for (uint32_t t = 0; t < nt; ++t)
        for (uint32_t r = 0; r < m; ++r) {
          double a1 = 0, a2 = 0;
          for (uint32_t c = 0; c < k; ++c) {
            a1 += d1[r * k + c] * x[t * k + c];
            a2 += d2[r * k + c] * x[t * k + c];
          }
          want1[t * m + r] = a1;
          wantp[t * 2 * m + r] = a1;
          wantp[t * 2 * m + m + r] = a2;
        }
      Near(Host(y1, nt * m), want1, 2e-5, "gemv_q5_0_grouped");
      Near(Host(yp, nt * 2 * m), wantp, 2e-5, "gemv_q5_0_pair_strided");
    }

    // Mixed Q4_K gate + Q6_K up routed experts (decode & prefill) + Q5_K down.
    const uint32_t experts = 8, used = 4, f = 64, lat = 512, out_d = 48;
    const uint64_t g_bytes = (uint64_t)f * lat / 256 * 144;
    const uint64_t u_bytes = (uint64_t)f * lat / 256 * 210;
    const uint64_t d_bytes = (uint64_t)out_d * f / 256 * 176;
    const auto wg = RandomQuant(HY4_TYPE_Q4_K, (std::size_t)experts * f, lat);
    const auto wu = RandomQuant(HY4_TYPE_Q6_K, (std::size_t)experts * f, lat);
    const auto wd =
        RandomQuant(HY4_TYPE_Q5_K, (std::size_t)experts * out_d, lat);
    const auto gd = Dequant(HY4_TYPE_Q4_K, wg);
    const auto ud = Dequant(HY4_TYPE_Q6_K, wu);
    const auto dd = Dequant(HY4_TYPE_Q5_K, wd);
    auto *dwg = Device(wg), *dwu = Device(wu), *dwd = Device(wd);
    std::mt19937 rng(42);
    for (uint32_t nt : {1u, 3u, 8u, 16u}) {
      const uint32_t slots = nt * used;
      std::vector<int32_t> ids(slots);
      for (uint32_t t = 0; t < nt; ++t)
        for (uint32_t j = 0; j < used; ++j)
          ids[t * used + j] = (int32_t)((t + j) % experts);
      const auto x = Random(nt * lat);
      const auto rw = Random(slots, 0.1f, 1.0f);
      int32_t* did = Device(ids);
      int32_t* dplan = Device(std::vector<int32_t>(hy4_expert_plan_ints()));
      Expect(hy4_expert_plan(did, slots, dplan, nullptr) == 0,
             "mixed experts plan");
      float *dx = Device(x), *drw = Device(rw);
      std::vector<double> want_m(slots * f);
      for (uint32_t j = 0; j < slots; ++j) {
        const uint64_t e = ids[j];
        const float* xr = x.data() + (j / used) * lat;
        for (uint32_t r = 0; r < f; ++r) {
          double g = 0, u = 0;
          for (uint32_t c = 0; c < lat; ++c) {
            g += gd[(e * f + r) * lat + c] * xr[c];
            u += ud[(e * f + r) * lat + c] * xr[c];
          }
          want_m[j * f + r] = g / (1.0 + std::exp(-g)) * u * rw[j];
        }
      }
      std::vector<float> one;
      for (uint32_t cols_m : {1u, nt}) {
        float* y = Device(std::vector<float>(slots * f));
        Expect(hy4_gemv_experts_mixed(
                   HY4_TYPE_Q4_K, dwg, g_bytes, HY4_TYPE_Q6_K, dwu, u_bytes, dx,
                   used, did, cols_m > 1 ? dplan : nullptr, drw, 0.0f, y, f,
                   lat, slots, cols_m, nullptr) == 0,
               "gemv_experts_mixed status");
        const auto got = Host(y, slots * f);
        if (cols_m == 1) {
          Near(got, want_m, 1e-5, "gemv_experts_mixed q4k+q6k");
          one = got;
        } else {
          Expect(got == one, "gemv_experts_mixed shared == single");
        }
      }
    }
    // Prefill mixed Q4_K gate + Q6_K up, and Q5_K down (with f_k = 256).
    {
      const uint32_t pf_n = 40, pf_slots = pf_n * used;
      std::vector<int32_t> ids(pf_slots);
      for (uint32_t s = 0; s < pf_slots; ++s)
        ids[s] = (int32_t)(rng() % experts);
      const auto x = Random(pf_n * lat);
      std::vector<uint16_t> xh(x.size());
      for (std::size_t i = 0; i < x.size(); ++i)
        xh[i] = HalfBits(x[i]);
      const auto rw = Random(pf_slots, 0.1f, 1.0f);
      std::vector<int32_t> rows(pf_slots), bounds(experts + 1),
          tiles(hy4_f16_routed_max_tiles(pf_slots, experts));
      const uint32_t n_tiles =
          hy4_f16_routed_plan(ids.data(), pf_slots, experts, rows.data(),
                              bounds.data(), tiles.data());
      auto* dmid = Device(std::vector<uint16_t>(pf_slots * f));
      Expect(hy4_f16_routed_mixed(HY4_TYPE_Q4_K, dwg, g_bytes, HY4_TYPE_Q6_K,
                                  dwu, u_bytes, Device(xh), used, Device(rows),
                                  Device(bounds), Device(tiles), n_tiles,
                                  Device(rw), 0.0f, dmid, f, lat, nullptr) == 0,
             "f16_routed_mixed status");
      const auto mh = Host(dmid, pf_slots * f);
      std::vector<float> got(mh.size());
      for (std::size_t i = 0; i < mh.size(); ++i)
        got[i] = (float)HalfValue(mh[i]);
      std::vector<double> want_mid(pf_slots * f);
      for (uint32_t s = 0; s < pf_slots; ++s) {
        const uint64_t e = ids[s];
        const uint16_t* xr = xh.data() + (s / used) * lat;
        for (uint32_t r = 0; r < f; ++r) {
          double g = 0, u = 0;
          for (uint32_t c = 0; c < lat; ++c) {
            const double xv = HalfValue(xr[c]);
            g += gd[(e * f + r) * lat + c] * xv;
            u += ud[(e * f + r) * lat + c] * xv;
          }
          want_mid[s * f + r] = g / (1.0 + std::exp(-g)) * u * rw[s];
        }
      }
      Near(got, want_mid, 4e-3, "f16_routed_mixed q4k+q6k");
      // Also test Q5_K routed down (k = lat = 512, m = out_d = 48).
      float* ddown = Device(std::vector<float>(pf_slots * out_d));
      Expect(hy4_f16_routed(
                 HY4_TYPE_Q5_K, dwd, nullptr, (uint64_t)out_d * lat / 256 * 176,
                 Device(xh), used, Device(rows), Device(bounds), Device(tiles),
                 n_tiles, nullptr, 0.0f, ddown, out_d, lat, nullptr) == 0,
             "f16_routed q5_k down status");
      std::vector<double> want_dn(pf_slots * out_d);
      for (uint32_t s = 0; s < pf_slots; ++s) {
        const uint64_t e = ids[s];
        const uint16_t* xr = xh.data() + (s / used) * lat;
        for (uint32_t r = 0; r < out_d; ++r) {
          double a = 0;
          for (uint32_t c = 0; c < lat; ++c)
            a += dd[(e * out_d + r) * lat + c] * HalfValue(xr[c]);
          want_dn[s * out_d + r] = a;
        }
      }
      Near(Host(ddown, pf_slots * out_d), want_dn, 2e-3, "f16_routed q5_k");
    }
    (void)d_bytes;
  }
  TestExpertPanels();
  TestSharedLatent();
  if (g_failures) {
    std::fprintf(stderr, "%d failures\n", g_failures);
    return 1;
  }
  std::printf("hy4 kernels: all checks passed\n");
  return 0;
}
