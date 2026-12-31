// Hy4 Flash HaloTQ zero-repack checkpoint loader:
//   - Reads halotq.json manifest (canonical GGUF tensor names)
//   - Reads the model config from config.json, and the Engram hash tables from
//     engram_index.safetensors
//   - Opens the disk-backed Engram table from engram_gguf, a path relative to
//     the checkpoint directory or absolute (zero resident RAM)
//   - Uploads pre-packed run-group-contiguous .htq shards via Gufo's O_DIRECT
//     pinned async WeightUpload pipeline (zero repacking)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "exl3/pack.hpp"
#include "halotq/format.hpp"
#include "kernels/rocm/hy4_kernels.h"
#include "runtime/hy4_config.hpp"
#include "runtime/hy4_engram.hpp"
#include "runtime/hy4_internal.hpp"
#include "runtime/hy4_runtime.hpp"

namespace gufo::models::hy4_flash {
namespace {

constexpr std::string_view kEngramTable = "per_layer_token_embd.weight";
constexpr std::string_view kEngramIndex = "engram_index.safetensors";

bool Fail(std::string* error, const std::string& what) {
  if (error) *error = what;
  return false;
}

/// Hashes a file's size and its first, middle and last 4 KiB.
void HashSample(crypto::Sha256Hasher& hash, const std::uint8_t* data,
                std::size_t size) {
  constexpr std::size_t kSampleBytes = 4096;
  const std::uint64_t size64 = size;
  hash.Update({reinterpret_cast<const std::uint8_t*>(&size64), sizeof(size64)});
  if (!data || size == 0)
    return;
  hash.Update({data, std::min(kSampleBytes, size)});
  if (size > kSampleBytes * 2)
    hash.Update({data + (size / 2 - kSampleBytes / 2), kSampleBytes});
  if (size > kSampleBytes)
    hash.Update({data + (size - kSampleBytes), kSampleBytes});
}

bool RequireU64(const json::Value& obj, const char* field,
                const std::string& tensor, std::uint64_t* out,
                std::string* error) {
  const json::Value* v = obj.find(field);
  if (!v || !v->is_number()) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' missing numeric field '" + field + "'");
  }
  const double d = v->as_double();
  if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d ||
      d > static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' invalid integer field '" + field + "'");
  }
  *out = static_cast<std::uint64_t>(d);
  return true;
}

bool RequireU32(const json::Value& obj, const char* field,
                const std::string& tensor, std::uint32_t* out,
                std::string* error) {
  std::uint64_t v = 0;
  if (!RequireU64(obj, field, tensor, &v, error)) return false;
  if (v > std::numeric_limits<std::uint32_t>::max()) {
    return Fail(error, "hy4 halotq: tensor '" + tensor + "' field '" + field +
                           "' overflows uint32");
  }
  *out = static_cast<std::uint32_t>(v);
  return true;
}

bool MulU64(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool AddU64(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
  if (a > std::numeric_limits<std::uint64_t>::max() - b) return false;
  *out = a + b;
  return true;
}

bool ExpectedGgmlBytes(int ggml_type, const std::vector<std::uint64_t>& dims,
                       const std::string& tensor, std::uint64_t* out_bytes,
                       std::string* error) {
  if (dims.empty()) {
    return Fail(error, "hy4 halotq: raw tensor '" + tensor + "' has empty dims");
  }
  std::uint64_t block = 0;
  std::uint64_t type_bytes = 0;
  switch (ggml_type) {
    case HY4_TYPE_F32: block = 1; type_bytes = 4; break;
    case HY4_TYPE_F16: block = 1; type_bytes = 2; break;
    case HY4_TYPE_BF16: block = 1; type_bytes = 2; break;
    case HY4_TYPE_F8_E4M3: block = 1; type_bytes = 1; break;
    case HY4_TYPE_Q5_0: block = 32; type_bytes = 22; break;
    case HY4_TYPE_Q8_0: block = 32; type_bytes = 34; break;
    case HY4_TYPE_Q4_K: block = 256; type_bytes = 144; break;
    case HY4_TYPE_Q5_K: block = 256; type_bytes = 176; break;
    case HY4_TYPE_Q6_K: block = 256; type_bytes = 210; break;
    default:
      return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                             "' unsupported ggml_type " +
                             std::to_string(ggml_type));
  }
  for (std::uint64_t d : dims) {
    if (d == 0) {
      return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                             "' has zero dimension");
    }
  }
  if ((dims[0] % block) != 0) {
    return Fail(error, "hy4 halotq: raw tensor '" + tensor + "' dim[0]=" +
                           std::to_string(dims[0]) +
                           " not divisible by block size " +
                           std::to_string(block));
  }
  std::uint64_t total = 0;
  if (!MulU64(dims[0] / block, type_bytes, &total)) {
    return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                           "' byte size overflows uint64");
  }
  for (std::size_t i = 1; i < dims.size(); ++i) {
    if (!MulU64(total, dims[i], &total)) {
      return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                             "' byte size overflows uint64");
    }
  }
  *out_bytes = total;
  return true;
}

bool ExpectedHaloTqBytes(int v, int step_bits, std::uint32_t experts,
                         std::uint32_t out_dim, std::uint32_t in_dim,
                         const std::string& tensor, std::uint64_t* codes_bytes,
                         std::uint64_t* scales_bytes, std::string* error) {
  if (!halotq::ValidMode(v, step_bits)) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' invalid mode (v=" + std::to_string(v) +
                           ", step_bits=" + std::to_string(step_bits) + ")");
  }
  if (experts == 0 || out_dim == 0 || in_dim == 0 ||
      (out_dim % halotq::kRunRows) != 0 ||
      (in_dim % halotq::kHadamardSize) != 0) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' invalid dimensions (experts=" +
                           std::to_string(experts) + ", out=" +
                           std::to_string(out_dim) + ", in=" +
                           std::to_string(in_dim) + ")");
  }
  std::uint64_t expert_words = 0, c_bytes = 0, s_bytes = 0;
  const std::uint64_t b = halotq::BytesPerColTile(v, step_bits);
  if (!MulU64(out_dim / halotq::kRunRows, in_dim, &expert_words) ||
      !MulU64(expert_words, 4U * b, &expert_words) ||
      !MulU64(experts, expert_words, &c_bytes) ||
      !MulU64(c_bytes, 4U, &c_bytes) ||
      !MulU64(experts, out_dim, &s_bytes) ||
      !MulU64(s_bytes, 4U, &s_bytes)) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' byte calculation overflows uint64");
  }
  *codes_bytes = c_bytes;
  *scales_bytes = s_bytes;
  return true;
}

struct ShardRange {
  std::uint64_t start = 0;
  std::uint64_t end = 0;
  std::string label;
};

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
  const std::string manifest_text = ss.str();
  json::Value manifest;
  try {
    manifest = json::parse(manifest_text);
  } catch (const std::exception& e) {
    Fail(error, std::string("hy4 halotq: invalid halotq.json: ") + e.what());
    return nullptr;
  }
  if (!manifest.is_object()) {
    Fail(error, "hy4 halotq: halotq.json root must be an object");
    return nullptr;
  }
  const std::string format = manifest.member_str("format");
  if (format != "halotq-v1") {
    Fail(error, "hy4 halotq: unsupported manifest format '" + format + "'");
    return nullptr;
  }

  const std::string engram_gguf = manifest.member_str("engram_gguf");
  const json::Value* tensors_val = manifest.find("tensors");
  if (!tensors_val || !tensors_val->is_object()) {
    Fail(error, "hy4 halotq: halotq.json missing tensors");
    return nullptr;
  }

  std::unique_ptr<Model> m(new Model());
  m->max_chunk_ =
      max_context != 0 && max_context <= kWideContext ? kMaxChunk : 4096;
  m->shards_ = std::make_unique<Shards>();

  std::string index_error;
  const auto index = exl3::Pack::Open(dir, &index_error, kEngramIndex);
  if (!index) {
    Fail(error, "hy4 halotq: " + index_error);
    return nullptr;
  }
  if (!ReadConfigFromExl3(*index, &m->config_, &index_error)) {
    Fail(error, "hy4 halotq: " + index_error);
    return nullptr;
  }
  const Config& c = m->config_;

  // Open the disk-backed Engram table.
  std::string engram_identity;
  if (!c.engram_layers.empty()) {
    if (engram_gguf.empty()) {
      Fail(error, "hy4 halotq: halotq.json missing engram_gguf");
      return nullptr;
    }
    // operator/ keeps an absolute engram_gguf as it is.
    const std::filesystem::path engram_path = dir / engram_gguf;
    std::error_code ec;
    if (!std::filesystem::exists(engram_path, ec)) {
      Fail(error, "hy4 halotq: no Engram table at " + engram_path.string() +
                      "; put the GGUF shard with " + std::string(kEngramTable) +
                      " there, or set engram_gguf in halotq.json to its path");
      return nullptr;
    }
    // Parsed from the mapping: GgufReader::OpenFile would also want the other
    // shards of a split GGUF, and only this one is needed.
    std::string map_error;
    const auto engram =
        platform::ReadOnlyMappedFile::Open(engram_path, &map_error);
    if (!engram.valid()) {
      Fail(error,
           "hy4 halotq: cannot map " + engram_path.string() + ": " + map_error);
      return nullptr;
    }
    core::GgufOpenOptions opts;
    opts.allow_unsized_tensors = true;
    const auto er =
        core::GgufReader::OpenMemory(engram.data(), engram.size(), error, opts);
    if (!er)
      return nullptr;
    std::uint32_t row_bytes = 0;
    const auto* t = FindEngramTable(*er, c.engram_dim, &row_bytes, error);
    if (!t)
      return nullptr;
    {
      crypto::Sha256Hasher hash;
      HashSample(hash, engram.data(), engram.size());
      engram_identity = hash.FinishHex();
    }
    const auto* data = static_cast<const std::uint8_t*>(t->data);
    const std::uint64_t engram_offset =
        static_cast<std::uint64_t>(data - engram.data());
    if (t->dimensions[1] > (engram.size() - engram_offset) / row_bytes) {
      Fail(error, "hy4 halotq: truncated Engram table " + engram_path.string());
      return nullptr;
    }
    m->engram_type_ = static_cast<int>(t->type);
    m->engram_row_bytes_ = row_bytes;
    m->engram_reader_ =
        EngramReader::Open(engram.PlatformHandle(), engram_offset,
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

  // Parse and strictly validate manifest tensor table BEFORE mapping or
  // allocating any GPU memory.
  std::unordered_map<std::string, TensorEntry> table;
  std::unordered_map<std::string, std::uint32_t> shard_index;
  std::vector<std::string> shard_names;
  std::vector<std::vector<ShardRange>> shard_ranges;
  std::uint64_t total_bytes = 0;

  for (const auto& [name, val] : tensors_val->members()) {
    if (!val.is_object()) {
      Fail(error, "hy4 halotq: tensor '" + name + "' entry must be an object");
      return nullptr;
    }
    TensorEntry e;
    e.name = name;
    e.shard = val.member_str("shard");
    if (e.shard.empty()) {
      Fail(error, "hy4 halotq: tensor '" + name + "' missing shard name");
      return nullptr;
    }
    auto [sit, inserted] =
        shard_index.emplace(e.shard, static_cast<std::uint32_t>(shard_names.size()));
    if (inserted) {
      shard_names.push_back(e.shard);
      shard_ranges.emplace_back();
    }
    const std::uint32_t sidx = sit->second;
    const std::string kind = val.member_str("kind");
    if (kind == "halotq") {
      e.is_halotq = true;
      std::uint32_t v_u32 = 0, sb_u32 = 0;
      if (!RequireU32(val, "v", name, &v_u32, error) ||
          !RequireU32(val, "step_bits", name, &sb_u32, error) ||
          !RequireU32(val, "experts", name, &e.experts, error) ||
          !RequireU32(val, "out", name, &e.out, error) ||
          !RequireU32(val, "in", name, &e.in, error) ||
          !RequireU64(val, "codes_offset", name, &e.codes_offset, error) ||
          !RequireU64(val, "codes_bytes", name, &e.codes_bytes, error) ||
          !RequireU64(val, "scales_offset", name, &e.scales_offset, error) ||
          !RequireU64(val, "scales_bytes", name, &e.scales_bytes, error)) {
        return nullptr;
      }
      e.v = static_cast<int>(v_u32);
      e.step_bits = static_cast<int>(sb_u32);
      std::uint64_t exp_codes = 0, exp_scales = 0;
      if (!ExpectedHaloTqBytes(e.v, e.step_bits, e.experts, e.out, e.in, name,
                               &exp_codes, &exp_scales, error)) {
        return nullptr;
      }
      if (e.codes_bytes != exp_codes) {
        Fail(error, "hy4 halotq: tensor '" + name + "' codes_bytes mismatch: expected " +
                        std::to_string(exp_codes) + ", got " +
                        std::to_string(e.codes_bytes));
        return nullptr;
      }
      if (e.scales_bytes != exp_scales) {
        Fail(error, "hy4 halotq: tensor '" + name + "' scales_bytes mismatch: expected " +
                        std::to_string(exp_scales) + ", got " +
                        std::to_string(e.scales_bytes));
        return nullptr;
      }
      if ((e.codes_offset & 3U) != 0 || (e.scales_offset & 3U) != 0) {
        Fail(error, "hy4 halotq: tensor '" + name + "' offsets must be 4-byte aligned");
        return nullptr;
      }
      if (e.codes_offset > std::numeric_limits<std::uint64_t>::max() - e.codes_bytes ||
          e.scales_offset > std::numeric_limits<std::uint64_t>::max() - e.scales_bytes) {
        Fail(error, "hy4 halotq: tensor '" + name + "' offset+bytes overflow");
        return nullptr;
      }
      shard_ranges[sidx].push_back(
          {e.codes_offset, e.codes_offset + e.codes_bytes, name + ":codes"});
      shard_ranges[sidx].push_back(
          {e.scales_offset, e.scales_offset + e.scales_bytes, name + ":scales"});
      if (!AddU64(total_bytes, e.codes_bytes, &total_bytes) ||
          !AddU64(total_bytes, e.scales_bytes, &total_bytes)) {
        Fail(error, "hy4 halotq: total resident bytes overflow uint64");
        return nullptr;
      }
    } else if (kind == "raw") {
      e.is_halotq = false;
      std::uint32_t gt_u32 = 0;
      if (!RequireU32(val, "ggml_type", name, &gt_u32, error) ||
          !RequireU64(val, "offset", name, &e.offset, error) ||
          !RequireU64(val, "bytes", name, &e.bytes, error)) {
        return nullptr;
      }
      e.ggml_type = static_cast<int>(gt_u32);
      const json::Value* dims_v = val.find("dims");
      if (!dims_v || !dims_v->is_array() || dims_v->items().empty()) {
        Fail(error, "hy4 halotq: raw tensor '" + name + "' missing dims array");
        return nullptr;
      }
      for (const auto& d : dims_v->items()) {
        if (!d.is_number() || d.as_double() <= 0.0 ||
            std::floor(d.as_double()) != d.as_double()) {
          Fail(error, "hy4 halotq: raw tensor '" + name + "' invalid dim value");
          return nullptr;
        }
        e.dims.push_back(static_cast<std::uint64_t>(d.as_double()));
      }
      std::uint64_t exp_bytes = 0;
      if (!ExpectedGgmlBytes(e.ggml_type, e.dims, name, &exp_bytes, error)) {
        return nullptr;
      }
      if (e.bytes != exp_bytes) {
        Fail(error, "hy4 halotq: raw tensor '" + name + "' bytes mismatch: expected " +
                        std::to_string(exp_bytes) + ", got " +
                        std::to_string(e.bytes));
        return nullptr;
      }
      if (e.offset > std::numeric_limits<std::uint64_t>::max() - e.bytes) {
        Fail(error, "hy4 halotq: raw tensor '" + name + "' offset+bytes overflow");
        return nullptr;
      }
      shard_ranges[sidx].push_back({e.offset, e.offset + e.bytes, name});
      if (!AddU64(total_bytes, e.bytes, &total_bytes)) {
        Fail(error, "hy4 halotq: total resident bytes overflow uint64");
        return nullptr;
      }
    } else {
      Fail(error, "hy4 halotq: tensor '" + name + "' unknown kind '" + kind + "'");
      return nullptr;
    }
    if (!table.emplace(name, std::move(e)).second) {
      Fail(error, "hy4 halotq: duplicate tensor '" + name + "'");
      return nullptr;
    }
  }
  if (total_bytes == 0) {
    Fail(error, "hy4 halotq: invalid total resident bytes");
    return nullptr;
  }

  // Open every .htq shard via ReadOnlyMappedFile, validate shard bounds and
  // range non-overlap, and compute a content-bound prompt-cache identity.
  std::vector<platform::ReadOnlyMappedFile> mapped_shards;
  std::vector<core::GgufMappedRegion> regions;
  mapped_shards.reserve(shard_names.size());
  regions.reserve(shard_names.size());
  const json::Value* manifest_shards = manifest.find("shards");

  for (std::size_t sidx = 0; sidx < shard_names.size(); ++sidx) {
    const std::string& sname = shard_names[sidx];
    const std::filesystem::path spath = dir / sname;
    std::string map_err;
    auto mapped = platform::ReadOnlyMappedFile::Open(spath, &map_err);
    if (!mapped.valid()) {
      Fail(error, "hy4 halotq: cannot map " + spath.string() + ": " + map_err);
      return nullptr;
    }
    const std::uint64_t ssize = static_cast<std::uint64_t>(mapped.size());
    if (manifest_shards && manifest_shards->is_object()) {
      if (const json::Value* sm = manifest_shards->find(sname);
          sm && sm->is_object() && sm->find("bytes")) {
        std::uint64_t expected_sz = 0;
        if (!RequireU64(*sm, "bytes", sname, &expected_sz, error)) {
          return nullptr;
        }
        if (expected_sz != ssize) {
          Fail(error, "hy4 halotq: shard '" + sname + "' size mismatch: expected " +
                          std::to_string(expected_sz) + ", got " +
                          std::to_string(ssize));
          return nullptr;
        }
      }
    }
    auto& ranges = shard_ranges[sidx];
    std::sort(ranges.begin(), ranges.end(),
              [](const ShardRange& a, const ShardRange& b) {
                return a.start < b.start;
              });
    for (std::size_t r_i = 0; r_i < ranges.size(); ++r_i) {
      if (ranges[r_i].end > ssize) {
        Fail(error, "hy4 halotq: range '" + ranges[r_i].label +
                        "' exceeds shard '" + sname + "' bounds (" +
                        std::to_string(ranges[r_i].end) + " > " +
                        std::to_string(ssize) + ")");
        return nullptr;
      }
      if (r_i > 0 && ranges[r_i].start < ranges[r_i - 1].end) {
        Fail(error, "hy4 halotq: overlapping ranges in shard '" + sname +
                        "': '" + ranges[r_i - 1].label + "' and '" +
                        ranges[r_i].label + "'");
        return nullptr;
      }
    }
    core::GgufMappedRegion reg;
    reg.data = mapped.data();
    reg.size = mapped.size();
    reg.file_descriptor = mapped.PlatformHandle();
    reg.source_path = spath;
    mapped_shards.push_back(std::move(mapped));
    regions.push_back(std::move(reg));
  }

  // Content-bound identity: hashes manifest text + config.json + Engram index
  // and table + sorted per-shard metadata/samples so changing weights with
  // identical layout always invalidates disk prompt caches without rereading
  // ~75 GiB at startup.
  {
    crypto::Sha256Hasher id_hash;
    auto feed_str = [&](const std::string& s) {
      const std::uint64_t len = s.size();
      id_hash.Update({reinterpret_cast<const std::uint8_t*>(&len), sizeof(len)});
      id_hash.Update({reinterpret_cast<const std::uint8_t*>(s.data()), s.size()});
    };
    feed_str("halotq-identity-v3");
    feed_str(manifest_text);
    feed_str(index->Identity());
    feed_str(engram_identity);
    std::vector<std::size_t> order(shard_names.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return shard_names[a] < shard_names[b];
    });
    for (std::size_t sidx : order) {
      const std::string& sname = shard_names[sidx];
      const auto* base = static_cast<const std::uint8_t*>(regions[sidx].data);
      const std::size_t sz = regions[sidx].size;
      feed_str(sname);
      if (manifest_shards && manifest_shards->is_object()) {
        if (const json::Value* sm = manifest_shards->find(sname);
            sm && sm->is_object()) {
          feed_str(sm->member_str("sha256"));
        }
      }
      HashSample(id_hash, base, sz);
    }
    m->halotq_identity_ = id_hash.FinishHex();
  }

  gufo::hip::WeightAllocator alloc(total_bytes);
  auto upload = gufo::hip::WeightUpload::Create(regions, error);
  if (!upload) return nullptr;
  std::fprintf(stderr, "hy4 halotq: uploading %.2f GiB from %s (%s)\n",
               total_bytes / 1073741824.0, dir_path.c_str(),
               alloc.placement() == gufo::hip::Placement::kMalloc
                   ? "device heap"
                   : "managed");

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
    const std::uint32_t sidx = shard_index.at(e.shard);
    if (e.is_halotq) {
      if (!halotq::ValidMode(e.v, e.step_bits))
        return Fail(error, "hy4 halotq: invalid mode on " + name);
      void* d_codes = nullptr;
      void* d_scales = nullptr;
      if (!alloc_dev(&d_codes, e.codes_bytes) ||
          !alloc_dev(&d_scales, e.scales_bytes))
        return false;
      if (!upload->Copy(sidx, e.codes_offset, e.codes_bytes, d_codes, error) ||
          !upload->Copy(sidx, e.scales_offset, e.scales_bytes, d_scales, error))
        return false;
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
    if (!upload->Copy(sidx, e.offset, e.bytes, dev, error)) return false;
    out->data = dev;
    out->type = e.ggml_type;
    out->dims = e.dims;
    return true;
  };

  auto check_moe_exps = [&](const Tensor& t, const std::string& name) -> bool {
    if (t.type == kTypeHaloTq) {
      if (t.halotq.experts != c.n_expert || t.halotq.in != c.n_ff_exp ||
          t.halotq.out != c.n_ff_exp) {
        return Fail(error, "hy4 halotq: MoE tensor '" + name +
                               "' shape mismatch (got experts=" +
                               std::to_string(t.halotq.experts) + ", out=" +
                               std::to_string(t.halotq.out) + ", in=" +
                               std::to_string(t.halotq.in) + ", expected " +
                               std::to_string(c.n_expert) + "x" +
                               std::to_string(c.n_ff_exp) + "x" +
                               std::to_string(c.n_ff_exp) + ")");
      }
    }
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
           check_moe_exps(l.gate_exps, blk(i, "ffn_gate_exps.weight")) &&
           get(blk(i, "ffn_up_exps.weight"), true, &l.up_exps) &&
           check_moe_exps(l.up_exps, blk(i, "ffn_up_exps.weight")) &&
           get(blk(i, "ffn_down_exps.weight"), true, &l.down_exps) &&
           check_moe_exps(l.down_exps, blk(i, "ffn_down_exps.weight")) &&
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
           get(blk(i, "indexer_compressor_norm.weight"), true,
               &l.idx_comp_norm) &&
           get(blk(i, "indexer.attn_q_b.weight"), true, &l.idx_q_b) &&
           get(blk(i, "indexer.proj.weight"), true, &l.idx_proj);
    }
    if (ok && c.EngramIndex(i) >= 0) {
      ok = get(blk(i, "engram_kv.weight"), true, &l.engram_kv) &&
           get(blk(i, "engram_kv_b.weight"), true, &l.engram_kv_b) &&
           get(blk(i, "engram_gate.weight"), true, &l.engram_gate) &&
           get(blk(i, "engram_lookup_norm.weight"), true,
               &l.engram_lookup_norm) &&
           get(blk(i, "engram_pre_gamma.weight"), true, &l.engram_pre_gamma) &&
           get(blk(i, "engram_hc_scale.weight"), true, &l.engram_hc_scale);
    }
  }

  std::string finish_err;
  const bool finished = upload->Finish(&finish_err);
  upload.reset();
  if (!ok) return nullptr;
  if (!finished) {
    Fail(error, finish_err);
    return nullptr;
  }

  if (!m->AllocScratch(error)) return nullptr;
  std::fprintf(stderr, "hy4 halotq: %.2f GiB resident\n",
               m->resident_bytes_ / 1073741824.0);
  return m;
}

}  // namespace gufo::models::hy4_flash
