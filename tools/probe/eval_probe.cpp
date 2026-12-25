// Evaluates token ids with the Hy4 Flash runtime: prints the top logits after
// the prompt and a greedy continuation, for comparison with the llama.cpp
// reference (docs/PLAN.md, correctness oracle).
//
//   hy4_eval_probe MODEL.gguf TOKENS [--gen N] [--ctx N] [--logits FILE]
//   hy4_eval_probe MODEL.gguf TOKENS --ppl N
//   hy4_eval_probe MODEL.gguf - --kl BASE
//
// TOKENS is a comma-separated id list or @FILE with whitespace-separated ids;
// several prompts joined with '+' each run in a fresh session (after the
// first, only their top probabilities are printed).
// --logits writes the prompt's last-token logits as raw float32. --hidden
// PREFIX evaluates the prompt in prompt passes and writes every layer's
// hyper-connection streams (PREFIX.h, float32 [layer][token][hc][n_embd])
// and every token's logits (PREFIX.logits, float32 [token][vocab]). --ppl N
// scores like llama-perplexity -c N: chunks of N tokens in fresh sessions,
// the second half of each chunk scored. --kl BASE reads a llama-perplexity
// --kl-divergence-base file (its tokens and log-probabilities) and reports
// the KL divergence from it, the same-top-token rate and the perplexity;
// --kl-decode BASE scores the same way with the scored half run as one-token
// decoding passes. --keepcheck N verifies the prompt's last N tokens and
// checks that after Keep the device draws from the kept row.

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/hy4_runtime.hpp"

namespace hy4 = gufo::models::hy4_flash;

namespace {

std::vector<std::int32_t> ParseTokens(const std::string& arg) {
  std::string text = arg;
  if (!arg.empty() && arg[0] == '@') {
    std::ifstream f(arg.substr(1));
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
  }
  std::replace(text.begin(), text.end(), ',', ' ');
  std::vector<std::int32_t> out;
  std::istringstream in(text);
  long v = 0;
  while (in >> v) out.push_back(static_cast<std::int32_t>(v));
  return out;
}

std::int32_t Argmax(const float* x, std::size_t n) {
  return static_cast<std::int32_t>(std::max_element(x, x + n) - x);
}

// Softmax probabilities of the ten likeliest tokens.
void PrintTop(const std::vector<float>& logits, std::size_t vocab, std::size_t n_prompt) {
  std::vector<std::int32_t> order(vocab);
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                    [&](std::int32_t a, std::int32_t b) { return logits[a] > logits[b]; });
  const float mx = logits[order[0]];
  double den = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) den += std::exp(static_cast<double>(logits[i] - mx));
  std::printf("probs[%zu]:", n_prompt);
  for (int i = 0; i < 10; ++i) std::printf(" %d:%.4f", order[i], std::exp(logits[order[i]] - mx) / den);
  std::printf("\n");
}

double Seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf TOKENS [--gen N] [--ctx N] [--logits "
                 "FILE] [--repeat N]\n",
                 argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];
  std::vector<std::vector<std::int32_t>> extra;
  std::string first_arg = argv[2];
  for (std::size_t at; (at = first_arg.rfind('+')) != std::string::npos;) {
    extra.insert(extra.begin(), ParseTokens(first_arg.substr(at + 1)));
    first_arg.resize(at);
  }
  const std::vector<std::int32_t> prompt = ParseTokens(first_arg);
  int gen = 16;
  int screen_gen = 0;
  std::uint32_t ctx = 8192;
  std::string logits_path;
  std::string hidden_prefix;
  std::string calib_dir;
  std::uint32_t ppl = 0;
  std::string kl_path;
  bool kl_decode = false;
  std::uint32_t passcheck = 0;
  std::uint32_t batchcheck = 0;
  std::uint32_t chunkcheck = 0;
  std::uint32_t keepcheck = 0;
  int repeat =
      1;  // timed prefills, each on a fresh session; the last one decodes
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--gen") gen = std::atoi(argv[i + 1]);
    else if (a == "--screen-gen") screen_gen = std::atoi(argv[i + 1]);
    else if (a == "--ctx") ctx = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
    else if (a == "--logits") logits_path = argv[i + 1];
    else if (a == "--hidden")
      hidden_prefix = argv[i + 1];
    else if (a == "--calib-dump")
      calib_dir = argv[i + 1];
    else if (a == "--ppl") ppl = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
    else if (a == "--kl") kl_path = argv[i + 1];
    else if (a == "--kl-decode") {
      kl_path = argv[i + 1];
      kl_decode = true;
    } else if (a == "--passcheck")
      passcheck = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
    else if (a == "--batchcheck")
      batchcheck = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
    else if (a == "--keepcheck")
      keepcheck = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
    else if (a == "--chunkcheck") chunkcheck = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
    else if (a == "--repeat")
      repeat = std::max(1, std::atoi(argv[i + 1]));
  }
  if (prompt.empty() && kl_path.empty()) {
    std::fprintf(stderr, "no tokens\n");
    return 2;
  }

  std::string error;
  const auto t0 = std::chrono::steady_clock::now();
  auto model = hy4::Model::Load(model_path, &error, ctx);
  if (!model) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  std::fprintf(stderr, "loaded in %.1f s\n", Seconds(t0, t1));
  auto session = model->CreateSession(ctx, &error);
  if (!session) {
    std::fprintf(stderr, "session failed: %s\n", error.c_str());
    return 1;
  }

  std::vector<float> logits;
  if (!calib_dir.empty()) {
    std::filesystem::create_directories(calib_dir);
    struct CalibState {
      std::string dir;
      std::uint32_t n_expert_used = 16;
      hipblasHandle_t blas = nullptr;
      float* dH = nullptr;
      std::size_t dH_cap = 0;
      std::vector<float> hTmp;
      // Accumulated double-precision Hessians keyed by filename (e.g. "layer_01_H_attn_in.f32")
      std::unordered_map<std::string, std::vector<double>> hess;
      std::unordered_map<std::string, std::uint64_t> counts;
      std::uint64_t moe_tokens = 0;

      void EnsureDH(std::size_t elems) {
        if (elems > dH_cap) {
          if (dH) (void)hipFree(dH);
          (void)hipMalloc(&dH, elems * sizeof(float));
          dH_cap = elems;
        }
        if (hTmp.size() < elems) hTmp.resize(elems);
      }

      void AccumGram(const std::string& key, const void* x_dev, bool is_f16,
                     std::uint32_t rows, std::uint32_t cols,
                     std::uint32_t blk_size, hipStream_t st) {
        (void)hipblasSetStream(blas, st);
        const std::uint32_t n_blk = cols / blk_size;
        const std::size_t blk_elems = std::size_t{blk_size} * blk_size;
        EnsureDH(blk_elems);
        auto& acc = hess[key];
        if (acc.empty()) acc.assign(n_blk * blk_elems, 0.0);
        counts[key] += rows;
        const float one = 1.0f, zero = 0.0f;
        const hipDataType dt = is_f16 ? HIP_R_16F : HIP_R_32F;
        const std::size_t elem_b = is_f16 ? 2 : 4;
        for (std::uint32_t b = 0; b < n_blk; ++b) {
          const void* ptr =
              static_cast<const std::uint8_t*>(x_dev) + std::size_t{b} * blk_size * elem_b;
          (void)hipblasGemmEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_T,
                              static_cast<int>(blk_size), static_cast<int>(blk_size),
                              static_cast<int>(rows), &one,
                              ptr, dt, static_cast<int>(cols),
                              ptr, dt, static_cast<int>(cols),
                              &zero, dH, HIP_R_32F, static_cast<int>(blk_size),
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
          (void)hipMemcpyAsync(hTmp.data(), dH, blk_elems * sizeof(float),
                               hipMemcpyDeviceToHost, st);
          (void)hipStreamSynchronize(st);
          double* dst = acc.data() + std::size_t{b} * blk_elems;
          for (std::size_t i = 0; i < blk_elems; ++i) dst[i] += hTmp[i];
        }
      }
    } cs;
    cs.dir = calib_dir;
    cs.n_expert_used = model->config().n_expert_used;
    (void)hipblasCreate(&cs.blas);

    auto tap = [](void* user, int layer, hy4::CalibPoint pt, const void* data,
                  const std::int32_t* ids, const float* route_w,
                  std::uint32_t rows, std::uint32_t cols, hipStream_t st) {
      auto* s = static_cast<CalibState*>(user);
      char pfx[32];
      if (layer >= 0) std::snprintf(pfx, sizeof(pfx), "layer_%02d", layer);
      else std::snprintf(pfx, sizeof(pfx), "head");

      switch (pt) {
        case hy4::CalibPoint::kAttnIn:
          s->AccumGram(std::string(pfx) + "_H_attn_in.f32", data, false, rows, cols, cols, st);
          break;
        case hy4::CalibPoint::kWqAOut:
          s->AccumGram(std::string(pfx) + "_H_wqa_out.f32", data, false, rows, cols, cols, st);
          break;
        case hy4::CalibPoint::kWoInHalf:
          s->AccumGram(std::string(pfx) + "_H_wo_blk1024.f32", data, true, rows, cols, 1024, st);
          break;
        case hy4::CalibPoint::kFfnIn:
          s->AccumGram(std::string(pfx) + "_H_ffn_in.f32", data, false, rows, cols, cols, st);
          break;
        case hy4::CalibPoint::kL0DownHalf:
          s->AccumGram(std::string(pfx) + "_H_l0down_blk1536.f32", data, true, rows, cols, 1536, st);
          break;
        case hy4::CalibPoint::kShexpDownHalf:
          s->AccumGram(std::string(pfx) + "_H_shexp_down.f32", data, true, rows, cols, cols, st);
          break;
        case hy4::CalibPoint::kRoutedUpHalf:
          s->AccumGram(std::string(pfx) + "_H_routed_up.f32", data, true, rows, cols, cols, st);
          break;
        case hy4::CalibPoint::kHeadIn:
          s->AccumGram("head_H_in.f32", data, false, rows, cols, cols, st);
          break;
        case hy4::CalibPoint::kMoeLatent: {
          const std::size_t lat_bytes = std::size_t{rows} * cols * 2;
          const std::size_t slots = std::size_t{rows} * s->n_expert_used;
          std::vector<std::uint16_t> hLat(std::size_t{rows} * cols);
          std::vector<std::int32_t> hIds32(slots);
          std::vector<float> hRw(slots);
          (void)hipMemcpyAsync(hLat.data(), data, lat_bytes, hipMemcpyDeviceToHost, st);
          (void)hipMemcpyAsync(hIds32.data(), ids, slots * 4, hipMemcpyDeviceToHost, st);
          (void)hipMemcpyAsync(hRw.data(), route_w, slots * 4, hipMemcpyDeviceToHost, st);
          (void)hipStreamSynchronize(st);
          std::vector<std::int16_t> hIds16(slots);
          for (std::size_t i = 0; i < slots; ++i)
            hIds16[i] = static_cast<std::int16_t>(hIds32[i]);
          std::ofstream(s->dir + "/" + pfx + "_moe_lat.f16",
                        std::ios::binary | std::ios::app)
              .write(reinterpret_cast<const char*>(hLat.data()),
                     static_cast<std::streamsize>(lat_bytes));
          std::ofstream(s->dir + "/" + pfx + "_moe_ids.i16",
                        std::ios::binary | std::ios::app)
              .write(reinterpret_cast<const char*>(hIds16.data()),
                     static_cast<std::streamsize>(slots * 2));
          std::ofstream(s->dir + "/" + pfx + "_moe_rw.f32",
                        std::ios::binary | std::ios::app)
              .write(reinterpret_cast<const char*>(hRw.data()),
                     static_cast<std::streamsize>(slots * 4));
          if (layer == 1) s->moe_tokens += rows;
          break;
        }
      }
    };

    // Remove any stale appended MoE files before capture
    for (std::uint32_t il = 0; il < model->config().n_layer; ++il) {
      char pfx[32];
      std::snprintf(pfx, sizeof(pfx), "layer_%02u", il);
      std::filesystem::remove(calib_dir + "/" + pfx + "_moe_lat.f16");
      std::filesystem::remove(calib_dir + "/" + pfx + "_moe_ids.i16");
      std::filesystem::remove(calib_dir + "/" + pfx + "_moe_rw.f32");
    }

    const std::uint32_t chunk_len = 2048;
    const std::size_t n_chunks = prompt.size() / chunk_len;
    const auto ct0 = std::chrono::steady_clock::now();
    for (std::size_t ch = 0; ch < n_chunks; ++ch) {
      auto s = model->CreateSession(chunk_len + 16, &error);
      if (!s) {
        std::fprintf(stderr, "calib session failed: %s\n", error.c_str());
        return 1;
      }
      s->SetCalibTap(tap, &cs);
      std::span<const std::int32_t> span(prompt.data() + ch * chunk_len, chunk_len);
      if (!s->Evaluate(span, nullptr, false, &error, true)) {
        std::fprintf(stderr, "calib evaluate failed: %s\n", error.c_str());
        return 1;
      }
      std::fprintf(stderr, "calib chunk %zu/%zu done (%.1f s)\n", ch + 1, n_chunks,
                   Seconds(ct0, std::chrono::steady_clock::now()));
    }

    // Flush normalized (divided by token count) FP32 dense Hessians to disk!
    for (const auto& [name, acc] : cs.hess) {
      const double inv = 1.0 / std::max<double>(1.0, static_cast<double>(cs.counts[name]));
      std::vector<float> out(acc.size());
      for (std::size_t i = 0; i < acc.size(); ++i) out[i] = static_cast<float>(acc[i] * inv);
      std::ofstream(calib_dir + "/" + name, std::ios::binary)
          .write(reinterpret_cast<const char*>(out.data()),
                 static_cast<std::streamsize>(out.size() * sizeof(float)));
    }
    if (cs.dH) (void)hipFree(cs.dH);
    (void)hipblasDestroy(cs.blas);
    std::fprintf(stderr, "calib dump complete: %zu dense Hessians + %llu MoE tokens -> %s (%.1f s)\n",
                 cs.hess.size(), static_cast<unsigned long long>(cs.moe_tokens),
                 calib_dir.c_str(), Seconds(ct0, std::chrono::steady_clock::now()));
    return 0;
  }
  if (!hidden_prefix.empty()) {
    struct All {
      std::vector<float> h;
      std::size_t width;
    } all{{}, std::size_t{model->config().hc} * model->config().n_embd};
    auto keep = [](void* user, int layer, const float* h, std::uint32_t n) {
      auto* a = static_cast<All*>(user);
      if (layer >= 0)
        a->h.insert(a->h.end(), h, h + std::size_t{n} * a->width);
    };
    auto s = model->CreateSession(ctx, &error);
    if (!s) {
      std::fprintf(stderr, "session failed: %s\n", error.c_str());
      return 1;
    }
    s->SetLayerProbe(keep, &all);
    std::vector<float> rows;
    if (!s->Evaluate(prompt, &rows, true, &error, true)) {
      std::fprintf(stderr, "evaluate failed: %s\n", error.c_str());
      return 1;
    }
    std::ofstream(hidden_prefix + ".h", std::ios::binary)
        .write(reinterpret_cast<const char*>(all.h.data()),
               static_cast<std::streamsize>(all.h.size() * sizeof(float)));
    std::ofstream(hidden_prefix + ".logits", std::ios::binary)
        .write(reinterpret_cast<const char*>(rows.data()),
               static_cast<std::streamsize>(rows.size() * sizeof(float)));
    return 0;
  }
  if (chunkcheck) {
    // The prompt prefilled whole (passes of MaxChunk() from token 0) and split
    // at token `chunkcheck` (as after a prompt-cache restore there): the
    // first layer where token `chunkcheck`'s streams differ, and the logits
    // of every token after the split.
    if (chunkcheck >= prompt.size()) {
      std::fprintf(stderr, "--chunkcheck must be below the prompt length %zu\n", prompt.size());
      return 2;
    }
    const std::size_t vocab = model->config().n_vocab;
    const std::size_t width = std::size_t{model->config().hc} * model->config().n_embd;
    struct Rows {
      std::uint32_t want_pass;  // the pass holding the token, counted by layer-0 calls
      std::uint32_t row;
      std::size_t width;
      std::int64_t passes = -1;
      std::vector<std::vector<float>> layers;
    };
    auto record = [](void* user, int layer, const float* h, std::uint32_t) {
      auto* r = static_cast<Rows*>(user);
      if (layer == 0) ++r->passes;
      if (r->passes != r->want_pass) return;
      const float* row = h + std::size_t{r->row} * r->width;
      r->layers.emplace_back(row, row + r->width);
    };
    const std::uint32_t split = chunkcheck;
    Rows whole{
        split / model->MaxChunk(), split % model->MaxChunk(), width, -1, {}};
    Rows cut{0, 0, width, -1, {}};
    std::vector<float> whole_logits, cut_logits;
    {
      auto a = model->CreateSession(ctx, &error);
      if (!a) return 1;
      a->SetLayerProbe(record, &whole);
      if (!a->Evaluate(prompt, &whole_logits, true, &error, true))
        return 1;
      auto b = model->CreateSession(ctx, &error);
      if (!b || !b->Evaluate(std::span(prompt.data(), split), &logits, false,
                             &error, true))
        return 1;
      b->SetLayerProbe(record, &cut);
      if (!b->Evaluate(std::span(prompt.data() + split, prompt.size() - split),
                       &cut_logits, true, &error, true))
        return 1;
    }
    for (std::size_t l = 0; l < whole.layers.size() && l < cut.layers.size(); ++l) {
      double d = 0.0;
      for (std::size_t i = 0; i < width; ++i) d = std::max(d, double(std::fabs(whole.layers[l][i] - cut.layers[l][i])));
      if (d > 0 || l + 1 == whole.layers.size()) {
        std::printf("token %u: first differing layer %zu, max diff %.3g\n", split, l, d);
        break;
      }
    }
    const std::size_t rows = prompt.size() - split;
    int same = 0;
    double max_diff = 0.0, sum_kl = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
      const float* p = whole_logits.data() + (split + r) * vocab;
      const float* q = cut_logits.data() + r * vocab;
      same += std::max_element(p, p + vocab) - p == std::max_element(q, q + vocab) - q;
      const double mp = *std::max_element(p, p + vocab), mq = *std::max_element(q, q + vocab);
      double zp = 0.0, zq = 0.0;
      for (std::size_t v = 0; v < vocab; ++v) {
        zp += std::exp(p[v] - mp);
        zq += std::exp(q[v] - mq);
        max_diff = std::max(max_diff, double(std::fabs(p[v] - q[v])));
      }
      double kl = 0.0;
      for (std::size_t v = 0; v < vocab; ++v) {
        const double lp = p[v] - mp - std::log(zp), lq = q[v] - mq - std::log(zq);
        kl += std::exp(lp) * (lp - lq);
      }
      sum_kl += kl;
    }
    std::printf("chunkcheck %u: %d/%zu same top, max |dlogit| %.4f, mean KL %.6f\n", split, same, rows, max_diff,
                sum_kl / double(rows));
    return 0;
  }
  if (keepcheck) {
    // Verify the prompt's last `keepcheck` tokens, keep the first k of them
    // and draw greedily on the device: the draw must be the host argmax of
    // the kept row, with or without a host download of the pass logits
    // before Keep (as a host-sampled verify row does).
    const std::uint32_t n = std::min<std::uint32_t>(
        keepcheck, static_cast<std::uint32_t>(prompt.size()) - 1);
    const std::size_t head = prompt.size() - n;
    int bad = 0, cases = 0;
    for (int downloaded = 0; downloaded < 2; ++downloaded) {
      for (std::uint32_t k = 1; k <= n; ++k) {
        auto se = model->CreateSession(ctx, &error);
        if (!se || !se->Prompt(std::span(prompt.data(), head), &error) ||
            !se->Verify(std::span(prompt.data() + head, n), &error)) {
          std::fprintf(stderr, "keepcheck failed: %s\n", error.c_str());
          return 1;
        }
        if (downloaded)
          (void)se->PassLogits(0);
        se->Keep(k);
        std::int32_t device = -1;
        const bool ok = se->DeviceSampleLast(nullptr, 0, 0.0f, 0.0, &device);
        const auto& l = se->LastLogits();
        const auto host = static_cast<std::int32_t>(
            std::max_element(l.begin(), l.end()) - l.begin());
        ++cases;
        if (!ok || device != host) {
          ++bad;
          std::printf("keep %u of %u (%s): device %d, host %d\n", k, n,
                      downloaded ? "downloaded" : "resident", ok ? device : -1,
                      host);
        }
      }
    }
    std::printf("keepcheck %u: %d of %d device draws differ from the kept row\n",
                n, bad, cases);
    return bad == 0 ? 0 : 1;
  }
  if (batchcheck) {
    // Three sessions over the prompt's first 100%, 60% and 30%: `batchcheck`
    // rounds of A stepping one token, B verifying three and C stepping one,
    // each session alone and then all three in one pass (DecodeBatch). Every
    // logit row must be the same, bit for bit.
    const std::size_t vocab = model->config().n_vocab;
    const std::size_t lens[3] = {prompt.size(), prompt.size() * 6 / 10,
                                 prompt.size() * 3 / 10};
    const std::size_t widths[3] = {1, 3, 1};
    std::vector<std::int32_t> toks[3];
    for (int k = 0; k < 3; ++k) {
      auto g = model->CreateSession(ctx, &error);
      if (!g || !g->Prompt(std::span(prompt.data(), lens[k]), &error))
        return 1;
      for (std::uint32_t i = 0; i < batchcheck * widths[k]; ++i) {
        const auto& l = g->LastLogits();
        toks[k].push_back(static_cast<std::int32_t>(
            std::max_element(l.begin(), l.end()) - l.begin()));
        if (!g->Step(std::span(&toks[k].back(), 1), &error))
          return 1;
      }
    }
    double decode_s[2] = {0, 0};
    auto run = [&](bool batched, std::vector<float>* out) -> bool {
      std::unique_ptr<hy4::Session> se[3];
      for (int k = 0; k < 3; ++k) {
        se[k] = model->CreateSession(ctx, &error);
        if (!se[k] || !se[k]->Prompt(std::span(prompt.data(), lens[k]), &error))
          return false;
      }
      const auto d0 = std::chrono::steady_clock::now();
      for (std::uint32_t r = 0; r < batchcheck; ++r) {
        std::span<const std::int32_t> t[3];
        for (int k = 0; k < 3; ++k)
          t[k] = std::span(toks[k].data() + r * widths[k], widths[k]);
        if (batched) {
          hy4::Session* all[3] = {se[0].get(), se[1].get(), se[2].get()};
          if (!hy4::Session::DecodeBatch(all, t, &error))
            return false;
        } else {
          for (int k = 0; k < 3; ++k) {
            hy4::Session* one[1] = {se[k].get()};
            if (!hy4::Session::DecodeBatch(one, std::span(&t[k], 1), &error))
              return false;
          }
        }
        for (int k = 0; k < 3; ++k) {
          for (std::size_t i = 0; i + 1 < widths[k]; ++i) {
            const auto row = se[k]->PassLogits(static_cast<std::uint32_t>(i));
            out->insert(out->end(), row.begin(), row.end());
          }
          const auto& last = se[k]->LastLogits();
          out->insert(out->end(), last.begin(), last.end());
        }
      }
      decode_s[batched] = Seconds(d0, std::chrono::steady_clock::now());
      return true;
    };
    std::vector<float> alone, together;
    if (!run(false, &alone)) {
      std::fprintf(stderr, "batchcheck failed: %s\n", error.c_str());
      return 1;
    }
    if (!run(true, &together)) {
      std::fprintf(stderr, "batchcheck failed: %s\n", error.c_str());
      return 1;
    }
    std::size_t differ = 0;
    for (std::size_t r = 0; r < alone.size() / vocab; ++r)
      differ +=
          std::memcmp(alone.data() + r * vocab, together.data() + r * vocab,
                      vocab * sizeof(float)) != 0;
    std::printf(
        "batchcheck %u rounds: %zu of %zu logit rows differ; decoding alone "
        "%.3f s, together %.3f s\n",
        batchcheck, differ, alone.size() / vocab, decode_s[0], decode_s[1]);
    return differ == 0 ? 0 : 3;
  }
  if (passcheck) {
    // Greedy tokens one per pass, then the same tokens `passcheck` per pass on
    // a fresh session: how far a multi-token (verify) pass moves the logits.
    const std::size_t vocab = model->config().n_vocab;
    const int steps = gen > 0 ? gen : 64;
    std::vector<std::int32_t> toks;
    std::vector<float> single;
    if (!session->Evaluate(prompt, &logits, false, &error)) return 1;
    for (int i = 0; i < steps; ++i) {
      const std::int32_t t = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      toks.push_back(t);
      if (!session->Evaluate(std::span(&toks.back(), 1), &logits, false, &error)) return 1;
      single.insert(single.end(), logits.begin(), logits.end());
    }
    // Row 0 of the first pass, layer by layer, against the one-token step.
    struct Dump {
      std::vector<std::vector<float>> layers;
      std::size_t width;
    };
    const std::size_t width = std::size_t{model->config().hc} * model->config().n_embd;
    auto record = [](void* user, int, const float* h, std::uint32_t) {
      auto* d = static_cast<Dump*>(user);
      d->layers.emplace_back(h, h + d->width);
    };
    Dump one{{}, width}, many{{}, width};
    {
      auto a = model->CreateSession(ctx, &error);
      if (!a || !a->Evaluate(prompt, &logits, false, &error)) return 1;
      a->SetLayerProbe(record, &one);
      if (!a->Evaluate(std::span(toks.data(), 1), &logits, false, &error)) return 1;
      auto b = model->CreateSession(ctx, &error);
      if (!b || !b->Evaluate(prompt, &logits, false, &error)) return 1;
      b->SetLayerProbe(record, &many);
      if (!b->Evaluate(std::span(toks.data(), std::min<std::size_t>(passcheck, toks.size())), &logits, false, &error)) {
        return 1;
      }
      for (std::size_t l = 0; l < one.layers.size() && l < many.layers.size(); ++l) {
        double d = 0.0;
        for (std::size_t i = 0; i < width; ++i) d = std::max(d, double(std::fabs(one.layers[l][i] - many.layers[l][i])));
        std::printf("layer %zu row0 max diff %.3g\n", l, d);
        if (d > 0) break;
      }
    }
    auto again = model->CreateSession(ctx, &error);
    if (!again || !again->Evaluate(prompt, &logits, false, &error)) return 1;
    std::vector<float> multi;
    for (std::size_t i = 0; i < toks.size(); i += passcheck) {
      const std::size_t n = std::min<std::size_t>(passcheck, toks.size() - i);
      if (!again->Evaluate(std::span(toks.data() + i, n), &logits, true, &error)) return 1;
      multi.insert(multi.end(), logits.begin(), logits.end());
    }
    double max_diff = 0.0, sum_diff = 0.0, sum_kl = 0.0;
    int same = 0;
    for (int i = 0; i < steps; ++i) {
      const float* a = single.data() + i * vocab;
      const float* b = multi.data() + i * vocab;
      same += std::max_element(a, a + vocab) - a == std::max_element(b, b + vocab) - b;
      double step_max = 0.0;
      for (std::size_t v = 0; v < vocab; ++v) {
        const double d = std::fabs(double(a[v]) - b[v]);
        step_max = std::max(step_max, d);
        sum_diff += d;
      }
      max_diff = std::max(max_diff, step_max);
      {
        const float ma = *std::max_element(a, a + vocab), mb = *std::max_element(b, b + vocab);
        double za = 0.0, zb = 0.0;
        for (std::size_t v = 0; v < vocab; ++v) {
          za += std::exp(double(a[v]) - ma);
          zb += std::exp(double(b[v]) - mb);
        }
        double kl = 0.0;
        for (std::size_t v = 0; v < vocab; ++v) {
          const double la = a[v] - ma - std::log(za), lb = b[v] - mb - std::log(zb);
          kl += std::exp(la) * (la - lb);
        }
        sum_kl += kl;
      }
      std::printf("%.3f%c", step_max, i % 16 == 15 ? '\n' : ' ');
    }
    std::printf("passcheck %u: %d/%d same top, max |dlogit| %.4f, mean %.6f, mean KL %.5f\n", passcheck, same, steps,
                max_diff, sum_diff / (double(steps) * vocab), sum_kl / steps);
    return 0;
  }
  if (!kl_path.empty()) {
    std::ifstream in(kl_path, std::ios::binary);
    char magic[8] = {};
    std::uint32_t n_ctx = 0;
    std::int32_t n_vocab = 0;
    std::int32_t n_chunk = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&n_ctx), 4);
    in.read(reinterpret_cast<char*>(&n_vocab), 4);
    in.read(reinterpret_cast<char*>(&n_chunk), 4);
    if (!in || std::string(magic, 8) != "_logits_" || n_vocab != static_cast<std::int32_t>(model->config().n_vocab)) {
      std::fprintf(stderr, "bad KL base file\n");
      return 1;
    }
    std::vector<std::int32_t> toks(std::size_t{n_ctx} * n_chunk);
    in.read(reinterpret_cast<char*>(toks.data()), static_cast<std::streamsize>(toks.size() * 4));
    const std::size_t vocab = static_cast<std::size_t>(n_vocab);
    const std::size_t nv = 2 * ((vocab + 1) / 2) + 4;
    std::vector<std::uint16_t> rec(nv);
    double sum_kl = 0.0, sum_kl2 = 0.0, nll = 0.0, nll_base = 0.0,
           nll_clamped = 0.0;
    std::size_t count = 0, same_top = 0;
    std::vector<double> logp(vocab);
    for (std::int32_t ch = 0; ch < n_chunk; ++ch) {
      auto s = model->CreateSession(n_ctx, &error);
      if (!s) {
        std::fprintf(stderr, "session failed: %s\n", error.c_str());
        return 1;
      }
      const std::int32_t* ct = toks.data() + std::size_t(ch) * n_ctx;
      const std::size_t first = n_ctx / 2;
      double chunk_kl = 0.0;
      std::size_t chunk_n = 0;
      for (std::size_t i = 0, n = 0; i < n_ctx; i += n) {
        // Prompt passes, as serving prefills text; with --kl-decode, one
        // token per decoding pass from the scored half on.
        const bool decode = kl_decode && i >= first;
        n = decode      ? 1
            : kl_decode ? std::min<std::size_t>(model->MaxChunk(), first - i)
                        : std::min<std::size_t>(model->MaxChunk(), n_ctx - i);
        const bool need = i + n > first;
        if (!s->Evaluate(std::span<const std::int32_t>(ct + i, n),
                         need ? &logits : nullptr, true, &error, !decode)) {
          std::fprintf(stderr, "kl failed: %s\n", error.c_str());
          return 1;
        }
        if (!need) continue;
        for (std::size_t j = 0; j < n; ++j) {
          const std::size_t at = i + j;
          if (at < first || at + 1 >= n_ctx) continue;
          in.read(reinterpret_cast<char*>(rec.data()), static_cast<std::streamsize>(nv * 2));
          if (!in) {
            std::fprintf(stderr, "KL base file ended early\n");
            return 1;
          }
          float scale = 0.0f, min_lp = 0.0f;
          std::memcpy(&scale, rec.data(), 4);
          std::memcpy(&min_lp, rec.data() + 2, 4);
          const std::uint16_t* q = rec.data() + 4;
          const float* row = logits.data() + j * vocab;
          const float mx = *std::max_element(row, row + vocab);
          double den = 0.0;
          for (std::size_t v = 0; v < vocab; ++v) den += std::exp(static_cast<double>(row[v] - mx));
          const double lse = mx + std::log(den);
          double kl = 0.0;
          std::size_t top_base = 0, top = 0;
          float best_base = -1e30f;
          for (std::size_t v = 0; v < vocab; ++v) {
            const float lb = scale * q[v] + min_lp;
            if (lb > best_base) {
              best_base = lb;
              top_base = v;
            }
            if (row[v] > row[top]) top = v;
            if (lb > -16.0f) kl += std::exp(static_cast<double>(lb)) * (lb - (row[v] - lse));
          }
          const std::int32_t next = ct[at + 1];
          nll += lse - row[next];
          // As the base file records it: logits below max - 16 read as max
          // - 16.
          nll_clamped += lse - std::max(row[next], mx - 16.0f);
          nll_base -= scale * q[next] + min_lp;
          sum_kl += kl;
          sum_kl2 += kl * kl;
          chunk_kl += kl;
          same_top += top == top_base;
          ++count;
          ++chunk_n;
        }
      }
      std::printf("chunk %d: mean KL %.5f\n", ch, chunk_kl / static_cast<double>(chunk_n));
      std::fflush(stdout);
    }
    const double mean = sum_kl / static_cast<double>(count);
    const double err = std::sqrt((sum_kl2 / static_cast<double>(count) - mean * mean) / static_cast<double>(count));
    std::printf(
        "KL %.5f +/- %.5f, same top %.2f%%, PPL %.4f (%.4f clamped as the "
        "base, base %.4f) over %zu tokens\n",
        mean, err,
        100.0 * static_cast<double>(same_top) / static_cast<double>(count),
        std::exp(nll / static_cast<double>(count)),
        std::exp(nll_clamped / static_cast<double>(count)),
        std::exp(nll_base / static_cast<double>(count)), count);
    return 0;
  }
  if (ppl > 0) {
    const std::size_t vocab = model->config().n_vocab;
    double nll = 0.0;
    std::size_t count = 0;
    for (std::size_t c0 = 0; c0 + ppl <= prompt.size(); c0 += ppl) {
      auto s = model->CreateSession(ppl, &error);
      if (!s) {
        std::fprintf(stderr, "session failed: %s\n", error.c_str());
        return 1;
      }
      double chunk_nll = 0.0;
      for (std::size_t i = 0; i < ppl; i += model->MaxChunk()) {
        const std::size_t n = std::min<std::size_t>(model->MaxChunk(), ppl - i);
        const std::span<const std::int32_t> part(prompt.data() + c0 + i, n);
        const bool need = i + n > ppl / 2;
        if (!s->Evaluate(part, need ? &logits : nullptr, true, &error, true)) {
          std::fprintf(stderr, "ppl failed: %s\n", error.c_str());
          return 1;
        }
        if (!need) continue;
        for (std::size_t j = 0; j < n; ++j) {
          const std::size_t at = i + j;  // logits predict at + 1
          if (at < ppl / 2 || at + 1 >= ppl) continue;
          const float* row = logits.data() + j * vocab;
          const float mx = *std::max_element(row, row + vocab);
          double den = 0.0;
          for (std::size_t v = 0; v < vocab; ++v) den += std::exp(static_cast<double>(row[v] - mx));
          const double lp = row[prompt[c0 + at + 1]] - mx - std::log(den);
          chunk_nll -= lp;
          nll -= lp;
          ++count;
        }
      }
      std::printf("chunk %zu: ppl %.4f\n", c0 / ppl, std::exp(chunk_nll / (ppl / 2 - 1)));
      std::fflush(stdout);
    }
    std::printf("ppl %.4f over %zu tokens\n", std::exp(nll / static_cast<double>(count)), count);
    return 0;
  }
  for (const auto& p : extra) {
    auto s = model->CreateSession(ctx, &error);
    if (!s || !s->Evaluate(p, &logits, false, &error)) {
      std::fprintf(stderr, "extra prompt failed: %s\n", error.c_str());
      return 1;
    }
    PrintTop(logits, model->config().n_vocab, p.size());
  }
  for (int r = 0; r < repeat; ++r) {
    auto fresh = r + 1 < repeat ? model->CreateSession(ctx, &error) : nullptr;
    auto* s = fresh ? fresh.get() : session.get();
    if (!s) {
      std::fprintf(stderr, "session failed: %s\n", error.c_str());
      return 1;
    }
    const auto p0 = std::chrono::steady_clock::now();
    if (!s->Evaluate(prompt, &logits, false, &error, true)) {
      std::fprintf(stderr, "prompt failed: %s\n", error.c_str());
      return 1;
    }
    const auto p1 = std::chrono::steady_clock::now();
    std::printf(
        "prompt %zu tokens in %.3f s (%.1f tok/s), Engram gather %.3f s\n",
        prompt.size(), Seconds(p0, p1), prompt.size() / Seconds(p0, p1),
        s->EngramSeconds());
  }
  const std::size_t vocab = model->config().n_vocab;
  if (!logits_path.empty()) {
    std::ofstream f(logits_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(vocab * sizeof(float)));
  }
  std::vector<std::int32_t> order(vocab);
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                    [&](std::int32_t a, std::int32_t b) { return logits[a] > logits[b]; });
  std::printf("top:");
  for (int i = 0; i < 10; ++i) std::printf(" %d:%.3f", order[i], logits[order[i]]);
  std::printf("\n");
  PrintTop(logits, vocab, prompt.size());

  std::vector<std::int32_t> out;
  std::int32_t next = Argmax(logits.data(), vocab);
  const auto g0 = std::chrono::steady_clock::now();
  for (int i = 0; i < gen; ++i) {
    out.push_back(next);
    const std::int32_t tok[1] = {next};
    if (!session->Evaluate(tok, &logits, false, &error)) {
      std::fprintf(stderr, "decode failed: %s\n", error.c_str());
      return 1;
    }
    next = Argmax(logits.data(), vocab);
  }
  const auto g1 = std::chrono::steady_clock::now();
  std::printf("gen:");
  for (const auto t : out) std::printf(" %d", t);
  std::printf("\n");
  if (gen > 0) std::printf("decode %d tokens in %.3f s (%.2f tok/s)\n", gen, Seconds(g0, g1), gen / Seconds(g0, g1));
  if (screen_gen > 0) {
    std::vector<std::int32_t> sout;
    const auto s0 = std::chrono::steady_clock::now();
    for (int i = 0; i < screen_gen; ++i) {
      sout.push_back(next);
      const std::int32_t tok[1] = {next};
      if (!session->Step(tok, &error)) {
        std::fprintf(stderr, "screen-decode failed: %s\n", error.c_str());
        return 1;
      }
      const auto am = session->LastArgmax();
      next = am ? *am : Argmax(session->LastLogits().data(), vocab);
    }
    const auto s1 = std::chrono::steady_clock::now();
    std::printf("screen-decode %d tokens in %.3f s (%.2f tok/s)\n", screen_gen,
                Seconds(s0, s1), screen_gen / Seconds(s0, s1));
  }
  return 0;
}
