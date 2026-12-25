// Hy4 Flash HaloTQ zero-repack checkpoint loader:
//   - Reads halotq.json manifest (canonical GGUF tensor names)
//   - Reads model config from config_gguf (header-only metadata)
//   - Opens disk-backed FP8 Engram table from engram_gguf (zero resident RAM)
//   - Uploads pre-packed run-group-contiguous .htq shards in parallel with zero repacking
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "halotq/format.hpp"
#include "kernels/rocm/hy4_kernels.h"
#include "runtime/hy4_config.hpp"
#include "runtime/hy4_engram.hpp"
#include "runtime/hy4_internal.hpp"
#include "runtime/hy4_runtime.hpp"

namespace gufo::models::hy4_flash {
namespace {

constexpr std::string_view kEngramTable = "per_layer_token_embd.weight";

bool Fail(std::string* error, const std::string& what) {
  if (error) *error = what;
  return false;
}

bool PreadAll(int fd, void* dst, std::size_t bytes, std::uint64_t offset) {
  auto* p = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0;
  while (done < bytes) {
    const std::size_t chunk = std::min<std::size_t>(bytes - done, 64ULL << 20);
    const ssize_t n = ::pread(fd, p + done, chunk, static_cast<off_t>(offset + done));
    if (n <= 0) return false;
    done += static_cast<std::size_t>(n);
  }
  return true;
}

struct TensorEntry {
  std::string name;
  std::string shard;
  bool is_halotq = false;
  // For halotq
  int v = 0;
  int step_bits = 0;
  std::uint32_t experts = 1;
  std::uint32_t out = 0;
  std::uint32_t in = 0;
  std::uint64_t codes_offset = 0;
  std::uint64_t codes_bytes = 0;
  std::uint64_t scales_offset = 0;
  std::uint64_t scales_bytes = 0;
  // For raw ggml
  int ggml_type = 0;
  std::vector<std::uint64_t> dims;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
};

struct UploadJob {
  std::string shard_path;
  std::uint64_t file_offset = 0;
  std::size_t bytes = 0;
  void* dev_dst = nullptr;
};

}  // namespace

std::unique_ptr<Model> Model::LoadHaloTq(const std::string& dir_path,
                                         std::string* error,
                                         std::uint32_t max_context) {
  const std::filesystem::path dir(dir_path);
  const std::filesystem::path manifest_path = dir / "halotq.json";
  std::ifstream mf(manifest_path);
  if (!mf) {
    Fail(error, "hy4 halotq: cannot open " + manifest_path.string());
    return nullptr;
  }
  std::stringstream ss;
  ss << mf.rdbuf();
  json::Value manifest;
  try {
    manifest = json::parse(ss.str());
  } catch (const std::exception& e) {
    Fail(error, std::string("hy4 halotq: invalid halotq.json: ") + e.what());
    return nullptr;
  }

  const std::string config_gguf = manifest.member_str("config_gguf");
  const std::string engram_gguf = manifest.member_str("engram_gguf");
  const json::Value* tensors_val = manifest.find("tensors");
  if (config_gguf.empty() || !tensors_val || !tensors_val->is_object()) {
    Fail(error, "hy4 halotq: halotq.json missing config_gguf or tensors");
    return nullptr;
  }

  std::unique_ptr<Model> m(new Model());
  m->max_chunk_ =
      max_context != 0 && max_context <= kWideContext ? kMaxChunk : 4096;
  m->shards_ = std::make_unique<Shards>();

  // Open config_gguf for canonical Config + optional Engram shard.
  core::GgufOpenOptions opts;
  opts.allow_unsized_tensors = true;
  m->shards_->trunk = core::GgufReader::OpenFile(config_gguf, error, opts);
  if (!m->shards_->trunk) return nullptr;
  const core::GgufReader& r = *m->shards_->trunk;
  if (!ReadConfig(r, &m->config_, error)) return nullptr;
  const Config& c = m->config_;

  // Open disk-backed FP8 Engram table (prefer explicit engram_gguf, else from config_gguf split).
  if (!c.engram_layers.empty()) {
    const core::GgufReader* er = &r;
    std::unique_ptr<core::GgufReader> extra_engram;
    const auto* t = r.FindTensor(kEngramTable);
    if (!t && !engram_gguf.empty()) {
      extra_engram = core::GgufReader::OpenFile(engram_gguf, error, opts);
      if (!extra_engram) return nullptr;
      er = extra_engram.get();
      t = er->FindTensor(kEngramTable);
    }
    if (!t || t->dimensions.size() != 2 || t->dimensions[0] != c.engram_dim ||
        !t->data) {
      Fail(error, "hy4 halotq: missing per_layer_token_embd.weight");
      return nullptr;
    }
    const int etype = static_cast<int>(t->type);
    std::uint32_t row_bytes = 0;
    if (etype == HY4_TYPE_F8_E4M3) {
      row_bytes = c.engram_dim;
    } else if (etype == HY4_TYPE_Q5_0 && c.engram_dim % 32 == 0) {
      row_bytes = (c.engram_dim / 32) * 22;
    } else {
      Fail(error, "hy4 halotq: unsupported Engram type " + std::to_string(etype));
      return nullptr;
    }
    const auto* data = static_cast<const std::uint8_t*>(t->data);
    const core::GgufMappedRegion* shard = nullptr;
    for (const auto& region : er->GetMappedRegions()) {
      const auto* first = static_cast<const std::uint8_t*>(region.data);
      if (first && data >= first &&
          data + t->dimensions[1] * row_bytes <= first + region.size) {
        shard = &region;
      }
    }
    if (!shard || !platform::FileValid(shard->file_descriptor)) {
      Fail(error, "hy4 halotq: Engram shard has no valid file descriptor");
      return nullptr;
    }
    m->engram_type_ = etype;
    m->engram_row_bytes_ = row_bytes;
    m->engram_reader_ = EngramReader::Open(
        shard->file_descriptor,
        static_cast<std::uint64_t>(
            data - static_cast<const std::uint8_t*>(shard->data)),
        t->dimensions[1], row_bytes, error);
    if (!m->engram_reader_) return nullptr;
    m->engram_prime_inv_.resize(c.engram_primes.size(), 0);
    for (std::size_t i = 0; i < c.engram_primes.size(); ++i) {
      if (c.engram_primes[i] >= 2) {
        m->engram_prime_inv_[i] = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(1) << 64) / c.engram_primes[i]);
      }
    }
  }

  if (hipStreamCreateWithFlags(&m->stream_, hipStreamNonBlocking) != hipSuccess) {
    Fail(error, "hy4 halotq: hipStreamCreate failed");
    return nullptr;
  }

  // Parse manifest tensor table & compute exact resident bytes.
  std::unordered_map<std::string, TensorEntry> table;
  std::uint64_t total_bytes = 0;
  for (const auto& [name, val] : tensors_val->members()) {
    TensorEntry e;
    e.name = name;
    e.shard = val.member_str("shard");
    const std::string kind = val.member_str("kind");
    if (kind == "halotq") {
      e.is_halotq = true;
      e.v = static_cast<int>(val.find("v")->as_size());
      e.step_bits = static_cast<int>(val.find("step_bits")->as_size());
      e.experts = static_cast<std::uint32_t>(val.find("experts")->as_size());
      e.out = static_cast<std::uint32_t>(val.find("out")->as_size());
      e.in = static_cast<std::uint32_t>(val.find("in")->as_size());
      e.codes_offset = val.find("codes_offset")->as_size();
      e.codes_bytes = val.find("codes_bytes")->as_size();
      e.scales_offset = val.find("scales_offset")->as_size();
      e.scales_bytes = val.find("scales_bytes")->as_size();
      total_bytes += e.codes_bytes + e.scales_bytes;
    } else {
      e.is_halotq = false;
      e.ggml_type = static_cast<int>(val.find("ggml_type")->as_size());
      for (const auto& d : val.find("dims")->items())
        e.dims.push_back(d.as_size());
      e.offset = val.find("offset")->as_size();
      e.bytes = val.find("bytes")->as_size();
      total_bytes += e.bytes;
    }
    table.emplace(name, std::move(e));
  }

  gufo::hip::WeightAllocator alloc(total_bytes);
  std::fprintf(stderr, "hy4 halotq: loading %.2f GiB from %s (%s)\n",
               total_bytes / 1073741824.0, dir_path.c_str(),
               alloc.placement() == gufo::hip::Placement::kMalloc
                   ? "device heap"
                   : "managed");

  std::vector<UploadJob> jobs;
  jobs.reserve(table.size() * 2);

  auto alloc_dev = [&](void** out, std::size_t bytes) -> bool {
    if (alloc.Allocate(out, std::max<std::size_t>(bytes, 64)) != hipSuccess)
      return Fail(error, "hy4 halotq: device out of memory");
    m->allocations_.push_back(*out);
    m->resident_bytes_ += bytes;
    return true;
  };

  auto get = [&](const std::string& name, bool required, Tensor* out) -> bool {
    const auto it = table.find(name);
    if (it == table.end()) {
      if (required) Fail(error, "hy4 halotq: missing tensor " + name);
      return !required;
    }
    const TensorEntry& e = it->second;
    const std::string spath = (dir / e.shard).string();
    if (e.is_halotq) {
      if (!halotq::ValidMode(e.v, e.step_bits))
        return Fail(error, "hy4 halotq: invalid mode on " + name);
      void* d_codes = nullptr;
      void* d_scales = nullptr;
      if (!alloc_dev(&d_codes, e.codes_bytes) ||
          !alloc_dev(&d_scales, e.scales_bytes))
        return false;
      jobs.push_back({spath, e.codes_offset, e.codes_bytes, d_codes});
      jobs.push_back({spath, e.scales_offset, e.scales_bytes, d_scales});
      out->type = kTypeHaloTq;
      out->data = nullptr;
      if (e.experts > 1) {
        out->dims = {e.in, e.out, e.experts};
      } else {
        out->dims = {e.in, e.out};
      }
      out->halotq = {static_cast<const std::uint32_t*>(d_codes),
                     static_cast<const float*>(d_scales),
                     e.in,
                     e.out,
                     e.experts,
                     e.v,
                     e.step_bits};
      return true;
    }
    void* dev = nullptr;
    if (!alloc_dev(&dev, e.bytes)) return false;
    jobs.push_back({spath, e.offset, e.bytes, dev});
    out->data = dev;
    out->type = e.ggml_type;
    out->dims = e.dims;
    return true;
  };

  auto blk = [](std::uint32_t i, const char* name) {
    return "blk." + std::to_string(i) + "." + name;
  };

  Weights& w = m->weights_;
  bool ok = get("token_embd.weight", true, &w.tok_embd) &&
            get("output.weight", true, &w.output) &&
            get("output_norm.weight", true, &w.output_norm) &&
            get("output_hc_fn.weight", true, &w.hc_head_fn) &&
            get("output_hc_base.weight", true, &w.hc_head_base) &&
            get("output_hc_scale.weight", true, &w.hc_head_scale);
  w.layers.resize(c.n_layer);
  for (std::uint32_t i = 0; ok && i < c.n_layer; ++i) {
    Layer& l = w.layers[i];
    ok = get(blk(i, "attn_norm.weight"), true, &l.attn_norm) &&
         get(blk(i, "attn_sinks.weight"), true, &l.attn_sinks) &&
         get(blk(i, "attn_q_a.weight"), true, &l.wq_a) &&
         get(blk(i, "attn_q_a_norm.weight"), true, &l.q_a_norm) &&
         get(blk(i, "attn_q_b.weight"), true, &l.wq_b) &&
         get(blk(i, "attn_kv_a_mqa.weight"), true, &l.wkv_a) &&
         get(blk(i, "attn_kv_a_norm.weight"), true, &l.kv_a_norm) &&
         get(blk(i, "attn_k_b.weight"), true, &l.wk_b) &&
         get(blk(i, "attn_v_b.weight"), true, &l.wv_b) &&
         get(blk(i, "attn_output.weight"), true, &l.wo) &&
         get(blk(i, "attn_gate.weight"), true, &l.attn_gate) &&
         get(blk(i, "post_attention_norm.weight"), true, &l.attn_post_norm) &&
         get(blk(i, "hc_attn_fn.weight"), true, &l.hc_attn_fn) &&
         get(blk(i, "hc_attn_base.weight"), true, &l.hc_attn_base) &&
         get(blk(i, "hc_attn_scale.weight"), true, &l.hc_attn_scale) &&
         get(blk(i, "hc_ffn_fn.weight"), true, &l.hc_ffn_fn) &&
         get(blk(i, "hc_ffn_base.weight"), true, &l.hc_ffn_base) &&
         get(blk(i, "hc_ffn_scale.weight"), true, &l.hc_ffn_scale) &&
         get(blk(i, "ffn_norm.weight"), true, &l.ffn_norm) &&
         get(blk(i, "post_ffw_norm.weight"), true, &l.ffn_post_norm);
    if (!ok) break;
    if (i < c.n_dense_lead) {
      ok = get(blk(i, "ffn_gate.weight"), true, &l.ffn_gate) &&
           get(blk(i, "ffn_up.weight"), true, &l.ffn_up) &&
           get(blk(i, "ffn_down.weight"), true, &l.ffn_down);
    } else {
      ok = get(blk(i, "ffn_gate_inp.weight"), true, &l.gate_inp) &&
           get(blk(i, "exp_probs_b.bias"), false, &l.exp_bias) &&
           get(blk(i, "ffn_routed_down.weight"), true, &l.routed_down) &&
           get(blk(i, "ffn_routed_up.weight"), true, &l.routed_up) &&
           get(blk(i, "ffn_gate_exps.weight"), true, &l.gate_exps) &&
           get(blk(i, "ffn_up_exps.weight"), true, &l.up_exps) &&
           get(blk(i, "ffn_down_exps.weight"), true, &l.down_exps) &&
           get(blk(i, "ffn_gate_shexp.weight"), true, &l.gate_shexp) &&
           get(blk(i, "ffn_up_shexp.weight"), true, &l.up_shexp) &&
           get(blk(i, "ffn_down_shexp.weight"), true, &l.down_shexp);
    }
    if (ok && c.has_indexer[i]) {
      ok = get(blk(i, "indexer.attn_k.weight"), true, &l.idx_k) &&
           get(blk(i, "indexer.k_norm.weight"), true, &l.idx_k_norm) &&
           get(blk(i, "indexer_compressor_value.weight"), true, &l.idx_value) &&
           get(blk(i, "indexer_compressor_gate.weight"), true, &l.idx_gate) &&
           get(blk(i, "indexer_compressor_ape.weight"), true, &l.idx_ape) &&
           get(blk(i, "indexer_compressor_norm.weight"), true, &l.idx_comp_norm) &&
           get(blk(i, "indexer.attn_q_b.weight"), true, &l.idx_q_b) &&
           get(blk(i, "indexer.proj.weight"), true, &l.idx_proj);
    }
    if (ok && c.EngramIndex(i) >= 0) {
      ok = get(blk(i, "engram_kv.weight"), true, &l.engram_kv) &&
           get(blk(i, "engram_kv_b.weight"), true, &l.engram_kv_b) &&
           get(blk(i, "engram_gate.weight"), true, &l.engram_gate) &&
           get(blk(i, "engram_lookup_norm.weight"), true, &l.engram_lookup_norm) &&
           get(blk(i, "engram_pre_gamma.weight"), true, &l.engram_pre_gamma) &&
           get(blk(i, "engram_hc_scale.weight"), true, &l.engram_hc_scale);
    }
  }
  if (!ok) return nullptr;

  // Group jobs by shard file and execute parallel pread -> hipMemcpy across 8 I/O threads!
  std::unordered_map<std::string, std::vector<UploadJob>> by_shard;
  for (auto& j : jobs) by_shard[j.shard_path].push_back(std::move(j));
  std::vector<std::string> shard_keys;
  shard_keys.reserve(by_shard.size());
  for (const auto& [k, _] : by_shard) shard_keys.push_back(k);
  std::sort(shard_keys.begin(), shard_keys.end());

  std::atomic<std::size_t> next_shard{0};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string upload_err;

  const unsigned n_threads =
      std::min<unsigned>(8U, std::max<unsigned>(1U, static_cast<unsigned>(shard_keys.size())));
  const bool direct_host_write =
      (alloc.placement() != gufo::hip::Placement::kMalloc);
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (unsigned t = 0; t < n_threads; ++t) {
    workers.emplace_back([&] {
      std::vector<std::uint8_t> buf;
      while (!failed.load(std::memory_order_relaxed)) {
        const std::size_t idx = next_shard.fetch_add(1);
        if (idx >= shard_keys.size()) break;
        const std::string& spath = shard_keys[idx];
        const int fd = ::open(spath.c_str(), O_RDONLY);
        if (fd < 0) {
          std::lock_guard<std::mutex> lk(err_mu);
          upload_err = "hy4 halotq: failed to open " + spath;
          failed.store(true);
          break;
        }
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        for (const auto& j : by_shard[spath]) {
          if (failed.load(std::memory_order_relaxed)) break;
          if (direct_host_write) {
            if (!PreadAll(fd, j.dev_dst, j.bytes, j.file_offset)) {
              std::lock_guard<std::mutex> lk(err_mu);
              upload_err = "hy4 halotq: pread failed on " + spath;
              failed.store(true);
              break;
            }
          } else {
            constexpr std::size_t kChunk = 32ULL << 20;
            if (buf.size() < kChunk) buf.resize(kChunk);
            std::size_t done = 0;
            while (done < j.bytes) {
              const std::size_t n = std::min(kChunk, j.bytes - done);
              if (!PreadAll(fd, buf.data(), n, j.file_offset + done) ||
                  hipMemcpy(static_cast<std::uint8_t*>(j.dev_dst) + done,
                            buf.data(), n, hipMemcpyHostToDevice) != hipSuccess) {
                std::lock_guard<std::mutex> lk(err_mu);
                upload_err = "hy4 halotq: upload failed on " + spath;
                failed.store(true);
                break;
              }
              done += n;
            }
          }
        }
        ::close(fd);
      }
    });
  }
  for (auto& th : workers) th.join();
  if (failed.load()) {
    Fail(error, upload_err);
    return nullptr;
  }

  if (!m->AllocScratch(error)) return nullptr;
  std::fprintf(stderr, "hy4 halotq: %.2f GiB resident\n",
               m->resident_bytes_ / 1073741824.0);
  return m;
}

}  // namespace gufo::models::hy4_flash
