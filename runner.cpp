#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "exl3/pack.hpp"
#include "kernels/rocm/hy4_gumbel.h"
#include "prompt_lookup.hpp"
#include "runtime/hy4_dfly.hpp"
#include "runtime/hy4_queued_draw.hpp"
#include "runtime/hy4_runtime.hpp"
#include "runtime/hy4_vision.hpp"
#include "runtime/tokenizer.hpp"
#include "text_contract.hpp"
#include "vision_prompt.hpp"

namespace gufo::models::hy4_flash {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "hy4-flash-gfx1151-state-v3";
// Without --context: the native context needs 7 GiB of latent rows per
// session at 256K, so serving defaults to this.
constexpr std::uint32_t kDefaultContext = 32768;
// Prompt-cache transfer streams besides each session's own.
constexpr std::size_t kBatchTransferStreams = 16;
// DFly2 drafts per step without --dfly-draft-tokens.
constexpr std::int64_t kDefaultDraftTokens = 7;
// Draft while the confidence head's chance that every draft so far is accepted
// stays at least this. The head is too sure of itself on prose, and a verify
// row costs every session of a shared pass its time, so wide ones stop sooner
// (HY4_DFLY_MIN_ACCEPT and, for the first draft, HY4_DFLY_MIN_ACCEPT_FIRST
// override).
struct StopLimits {
  float first, later;
};
constexpr StopLimits kStopFew{0.60f, 0.60f};  // one or two sessions
constexpr StopLimits kStopMany{0.75f, 0.85f};
// Adaptive DFly2 cooldown, for drafters without a confidence head: if a
// session's EWMA accepted tokens per DFly2 round falls below break-even after
// warmup, skip DFly2 for a few steps before probing again. With the limits
// above, skipping costs more than it saves (HY4_DFLY_ADAPTIVE=0 or 1
// overrides).
constexpr float kAdaptiveMinAcceptEwma = 0.22f;
constexpr std::uint32_t kAdaptiveWarmupRounds = 6;
constexpr std::uint32_t kAdaptiveCooldownSteps = 4;
// At six or more concurrent sessions, 16 verify rows leave at most one draft
// token per session and plain AR beats DFly2 on prose; prompt-lookup copies
// still run at any batch width (HY4_DFLY_MAX_CONCURRENCY overrides).
constexpr std::size_t kDefaultDflyMaxConcurrency = 5;

std::size_t CacheCeilingBytes() { return std::max(HostSnapshotCeilingBytes(), HostSnapshotBudgetBytes()); }

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'f');
         });
}

std::vector<std::uint8_t> CompatibilityIdentity(std::string_view artifact_fingerprint, std::uint32_t max_context) {
  if (!IsSha256Hex(artifact_fingerprint)) throw std::invalid_argument("Hy4 disk cache requires an artifact fingerprint");
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=hy4flash\n"
           << "artifact_id=" << ext::kGgufIdentityScheme << ':' << artifact_fingerprint << '\n'
           << "tokenizer=hy-v4-byte-bpe-v1\n"
           << "chat_template=hy4-flash-opensource-v1\n"
           << "state_abi=" << kStateAbi << '\n'
           << "payload_layout=hy4-rocm-v1-f32-latent\n"
           << "numerics=hy4-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "prefill_policy=exact\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

// Without file fingerprints the loaded model is the identity; it is valid only
// inside this process, so it can never match a durable cache.
std::vector<std::uint8_t> ProcessIdentity(const void* model, std::uint32_t max_context) {
  std::ostringstream identity;
  identity << "schema=gufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n';
  const auto canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

// A request's images and their encodings, which a session reads as it
// evaluates their rows.
class ImageSource final : public ImageInputs {
public:
  ImageSource(std::shared_ptr<const ImagePrompt> prompt, VisionEncoder& encoder)
      : prompt_(std::move(prompt)),
        encoder_(&encoder),
        rows_(prompt_->images.size()) {
    for (const auto& image : prompt_->images)
      spans_.push_back(image.span);
  }
  [[nodiscard]] std::span<const ImageSpan> Spans() const override {
    return spans_;
  }
  [[nodiscard]] const float* Embeddings(std::size_t index,
                                        std::string* error) override {
    auto& rows = rows_.at(index);
    if (!rows) {
      const auto& image = prompt_->images[index];
      const core::Image& pixels = image.image->pixels;
      rows = encoder_->Encode(pixels.pixels.data(), pixels.width, pixels.height,
                              error);
      if (!rows)
        return nullptr;
      if (rows->rows() != image.span.Rows()) {
        rows.reset();
        if (error)
          *error = "hy4 vision: encoder rows differ from the prompt's";
        return nullptr;
      }
    }
    return rows->data();
  }
  [[nodiscard]] const ImagePrompt* prompt() const { return prompt_.get(); }

private:
  std::shared_ptr<const ImagePrompt> prompt_;
  VisionEncoder* encoder_;
  std::vector<ImageSpan> spans_;
  std::vector<std::shared_ptr<const DeviceRows>> rows_;
};

// An image's rows are one prefill span: the cache never keeps a frontier
// inside one, so a restore continues from text.
class ImageContext final : public TextPromptContext {
public:
  explicit ImageContext(std::shared_ptr<const ImagePrompt> images)
      : prompt(std::move(images)) {
    // Images extend the cache identity at their first row; a prefix ending
    // at or before an image holds only the earlier images.
    cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.span.first);
      cache_prefixes.push_back(
          {image.span.first, {identity.begin(), identity.end()}});
    }
  }
  const std::shared_ptr<const ImagePrompt> prompt;
  // The prompt's images moved to another tokenization of its text: the cache
  // rewrites a replayed answer to the tokens the model generated for it.
  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    const std::vector<std::int32_t> rewritten(tokens.begin(), tokens.end());
    auto moved = Realign(*prompt, rewritten, common, seam, aligned_seam);
    if (!moved)
      return nullptr;
    return std::make_shared<ImageContext>(
        std::make_shared<const ImagePrompt>(std::move(*moved)));
  }
  [[nodiscard]] std::size_t PrefillStop(std::size_t position,
                                        bool up) const override {
    for (const auto& image : prompt->images) {
      if (position > image.span.first && position < image.span.End())
        return up ? image.span.End() : image.span.first;
    }
    return position;
  }
};

// Boundaries one prefill step captures in place (the cache plans at most
// four grid checkpoints and the prompt targets).
constexpr std::size_t kMaxInPassCheckpoints = 4;
// A lone prompt's pass while another session could still be admitted: an
// arrival waits for one such pass (~2.3 s). With no session free, a prompt
// takes Model::MaxChunk()-token passes.
constexpr std::size_t kSharedPassTokens = 2048;
// Sessions one decode pass serves. They share its Session::kTapRows rows: each
// proposes at most its share, so a batch stays one pass.
constexpr std::size_t kMaxBatchWidth = 8;
// Layer groups a prompt pass may yield between, for other sessions' decode
// rounds (about five layers each).
constexpr std::size_t kMaxPrefillLayerGroups = 8;

// Arms the session's yields from the host's for one prefill step.
class PrefillYieldScope {
public:
  PrefillYieldScope(Session& session, const TextRunnerState& state)
      : session_(session) {
    if (state.prefill_yield_groups() > 1)
      session_.SetPrefillYield(state.prefill_yield_groups(),
                               [&state] { state.YieldPrefill(); });
  }
  ~PrefillYieldScope() { session_.SetPrefillYield(1, {}); }
  PrefillYieldScope(const PrefillYieldScope&) = delete;
  PrefillYieldScope& operator=(const PrefillYieldScope&) = delete;

private:
  Session& session_;
};

class Hy4TextRunnerState final : public TextRunnerState {
public:
  Hy4TextRunnerState(Session& session, cache::Adapter& adapter, cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    lookup_.Clear();
    ClearLineView();
    ResetDflyTracker();
  }

  [[nodiscard]] std::shared_ptr<mem::StateAccount> state_account()
      const override {
    return session_->StateAccount();
  }
  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] cache::Adapter& adapter() const { return *adapter_; }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] const std::shared_ptr<ImageSource>& images() const {
    return images_;
  }
  /// Prompt lookup over the session's committed tokens.
  [[nodiscard]] lookup::PromptLookup<std::int32_t>& lookup() { return lookup_; }
  /// Prompt lookup over line-number-stripped prompt blocks
  /// (StripNumberedLines).
  [[nodiscard]] lookup::PromptLookup<std::int32_t>& view_lookup() {
    return view_lookup_;
  }
  [[nodiscard]] std::vector<std::int32_t>& view_tokens() {
    return view_tokens_;
  }
  [[nodiscard]] std::size_t& view_scanned() { return view_scanned_; }
  [[nodiscard]] std::int32_t& view_last() { return view_last_; }
  void ClearLineView() noexcept {
    view_lookup_.Clear();
    view_tokens_.clear();
    view_scanned_ = 0;
    view_last_ = -1;
  }
  void BeginLookupRequest() noexcept {
    lookup_.BeginRequest();
    view_lookup_.BeginRequest();
  }
  bool ShouldSkipDfly(bool adaptive_enabled) noexcept {
    if (!adaptive_enabled || dfly_cooldown_ == 0)
      return false;
    --dfly_cooldown_;
    return true;
  }
  void ObserveDfly(std::uint32_t accepted, bool adaptive_enabled) noexcept {
    if (!adaptive_enabled)
      return;
    dfly_ewma_acc_ =
        0.75f * dfly_ewma_acc_ + 0.25f * static_cast<float>(accepted);
    ++dfly_rounds_;
    if (dfly_rounds_ >= kAdaptiveWarmupRounds &&
        dfly_ewma_acc_ < kAdaptiveMinAcceptEwma) {
      dfly_cooldown_ = kAdaptiveCooldownSteps;
    }
  }
  [[nodiscard]] std::uint32_t AdaptiveDraftCount(
      std::uint32_t max_draft, bool adaptive_enabled) const noexcept {
    if (!adaptive_enabled || dfly_rounds_ < kAdaptiveWarmupRounds ||
        max_draft <= 2)
      return max_draft;
    const auto want =
        static_cast<std::uint32_t>(std::ceil(dfly_ewma_acc_) + 1.0f);
    return std::clamp<std::uint32_t>(want, 2u, max_draft);
  }
  void ResetDflyTracker() noexcept {
    dfly_ewma_acc_ = 1.0f;
    dfly_rounds_ = 0;
    dfly_cooldown_ = 0;
  }
  void set_images(std::shared_ptr<ImageSource> images) {
    images_ = std::move(images);
    session_->SetImages(images_);
  }

private:
  std::shared_ptr<ImageSource> images_;
  lookup::PromptLookup<std::int32_t> lookup_;
  lookup::PromptLookup<std::int32_t> view_lookup_;
  std::vector<std::int32_t> view_tokens_;
  std::size_t view_scanned_{0};
  std::int32_t view_last_{-1};
  float dfly_ewma_acc_{1.0f};
  std::uint32_t dfly_rounds_{0};
  std::uint32_t dfly_cooldown_{0};
  Session* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::size_t position_{0};
};

Hy4TextRunnerState& RequireState(TextRunnerState& state) {
  auto* hy4 = dynamic_cast<Hy4TextRunnerState*>(&state);
  if (hy4 == nullptr) throw std::logic_error("text runner state is not Hy4");
  return *hy4;
}
const Hy4TextRunnerState& RequireState(const TextRunnerState& state) {
  return RequireState(const_cast<TextRunnerState&>(state));
}

std::vector<TextRunnerToken> RunnerTokens(std::span<const std::int32_t> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const std::int32_t token : tokens) {
    if (token < 0) throw std::invalid_argument("Hy4 token ID must not be negative");
    converted.push_back(static_cast<TextRunnerToken>(token));
  }
  return converted;
}

std::vector<std::int32_t> EngineTokens(std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Hy4 token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

class Hy4TextRunner final : public HipTextModelRunner {
public:
  Hy4TextRunner(std::shared_ptr<Model> model,
                std::unique_ptr<Tokenizer> tokenizer, std::string model_name,
                std::uint32_t max_context, std::string artifact_fingerprint,
                std::size_t sessions, std::shared_ptr<Drafter> drafter,
                std::uint32_t draft_tokens,
                std::shared_ptr<VisionEncoder> vision)
      : model_(std::move(model)),
        drafter_(std::move(drafter)),
        vision_(std::move(vision)),
        draft_tokens_(draft_tokens),
        tokenizer_(std::move(tokenizer)),
        model_name_(std::move(model_name)),
        max_context_(max_context),
        sessions_(sessions) {
    component_identity_ = artifact_fingerprint.empty() ? ProcessIdentity(model_.get(), max_context_)
                                                       : CompatibilityIdentity(artifact_fingerprint, max_context_);
  }

  [[nodiscard]] std::string ToolDialectId() const override { return std::string(kToolDialectId); }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {Hy4Tokens::kThinkOpen, Hy4Tokens::kThinkClose, {Hy4Tokens::kThinkClose}};
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    (void)ram;
    std::vector<std::uint32_t> taps;
    if (drafter_) taps.assign(drafter_->TargetLayers().begin(), drafter_->TargetLayers().end());
    auto adapter = std::make_unique<ContinuationAdapter>(model_, max_context_, component_identity_, std::move(taps));
    return hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[] { return CacheCeilingBytes(); },
         [](std::string_view message) { server::Logger::Warn("cache", message); },
         [](std::string_view message) { server::Logger::Info("cache", message); },
         kBatchTransferStreams + sessions_});
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(cache::Adapter& adapter,
                                                                    cache::Slot& slot) const override {
    auto& hy4 = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<Hy4TextRunnerState>(hy4.GetSession(slot), adapter, slot);
  }
  void ReconcileComponentState(TextRunnerState& state, std::size_t position) const override {
    auto& hy4 = RequireState(state);
    if (hy4.session().Position() != position) throw std::logic_error("Hy4 component state position differs");
    hy4.set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_name_,
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = vision_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = true,
                .batched_multi_token_decode = true,
                .batched_multi_token_decode_max_width = kMaxBatchWidth,
                .prefix_reuse = true,
                .in_pass_checkpoint = true,
                .max_in_pass_checkpoints = kMaxInPassCheckpoints,
            },
        .sampling_defaults = SamplingDefaults(),
        .scheduling = {.pass_tokens = std::min<std::size_t>(model_->MaxChunk(),
                                                            kSharedPassTokens),
                       .max_layer_groups = kMaxPrefillLayerGroups,
                       .max_yield_decode_width = kMaxBatchWidth},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (mem::MemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    const std::size_t demand = model_->DemandMappedBytes(max_context_);
    const std::size_t tap_layers =
        drafter_ ? drafter_->TargetLayers().size() : 0;
    std::optional<std::size_t> session_bytes;
    if (demand != 0)
      session_bytes = model_->SessionStateBytes(max_context_, tap_layers);
    return {
        .resident_weights_bytes = static_cast<std::size_t>(
            model_->ResidentBytes() +
            (drafter_ ? drafter_->ResidentBytes() : 0) +
            (vision_ ? vision_->ResidentBytes() : 0)),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = session_bytes,
        .temporary_scratch_bytes =
            session_bytes ? std::optional<std::size_t>(0) : std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = CacheCeilingBytes(),
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .prompt_admission_available_bytes = {},
        .demand_mapped_state_bytes =
            demand != 0 ? std::optional<std::size_t>(demand) : std::nullopt,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= kMaxBatchWidth; ++width)
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary> BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(model_->config().n_vocab), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{DecodeToken(static_cast<std::int32_t>(id)),
                                                       IsStopToken(static_cast<std::int32_t>(id))};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override { return model_->config().n_vocab; }

  // Raw prompts map control-token spellings to their special tokens, as the
  // chat template's render does and as llama-server's /completion does.
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    return RunnerTokens(tokenizer_->EncodeWithSpecials(text));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (HasImages(request))
      return RunnerTokens(PrepareImages(request, max_context_)->tokens);
    std::vector<ContentSpan> spans;
    const std::string rendered = RenderChat(request, nullptr, &spans);
    auto tokens = RunnerTokens(tokenizer_->EncodeWithSpecials(rendered, spans));
    if (tokens.empty()) return std::nullopt;
    return tokens;
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(const ChatRequest& request) const override {
    return RenderChat(request);
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(const ChatRequest& request) const override {
    if (!request.messages.empty() && request.messages.back().role == ext::ChatRole::kAssistant) {
      return ext::InitialOutputState::kAuto;
    }
    return ReasoningEffortName(request.reasoning) == "no_think" ? ext::InitialOutputState::kContent
                                                                : ext::InitialOutputState::kReasoning;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(const ChatRequest& request) const override {
    if (HasImages(request)) {
      auto prompt = PrepareImages(request, max_context_);
      TextPreparedPrompt prepared{RunnerTokens(prompt->tokens), nullptr};
      prepared.cache_prefix_tokens = prompt->stable_prefix_tokens;
      prepared.shared_prefix_tokens = prompt->shared_prefix_tokens;
      prepared.context = std::make_shared<ImageContext>(std::move(prompt));
      return prepared;
    }
    // One tokenization: the stable frontier (what a following user turn
    // keeps) and the end of the leading system turns (what a new conversation
    // repeats) follow a special token, so their tokens are the prompt's less
    // those of the text after them.
    std::vector<ContentSpan> spans;
    std::size_t stable = 0;
    std::size_t shared = 0;
    const std::string rendered =
        RenderChat(request, nullptr, &spans, &stable, &shared);
    auto tokens = RunnerTokens(tokenizer_->EncodeWithSpecials(rendered, spans));
    if (tokens.empty())
      return std::nullopt;
    TextPreparedPrompt prepared{std::move(tokens), nullptr};
    prepared.cache_prefix_tokens = tokenizer_->TokensBefore(
        rendered, stable, prepared.tokens.size(), spans);
    prepared.shared_prefix_tokens = tokenizer_->TokensBefore(
        rendered, shared, prepared.tokens.size(), spans);
    return prepared;
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    // Without a context limit: clients size prompts that don't fit yet.
    if (HasImages(request))
      return PrepareImages(request, std::numeric_limits<std::uint32_t>::max())
          ->tokens.size();
    return TextModelRunner::CountPromptTokens(request);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& hy4 = RequireState(state);
    if (!context) {
      hy4.set_images(nullptr);
      return;
    }
    const auto* image = dynamic_cast<const ImageContext*>(context.get());
    if (image == nullptr || !vision_)
      throw std::invalid_argument("invalid Hy4 prompt context");
    // The same prompt keeps its encodings.
    if (hy4.images() && hy4.images()->prompt() == image->prompt.get())
      return;
    hy4.set_images(std::make_shared<ImageSource>(image->prompt, *vision_));
  }

  [[nodiscard]] std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const std::int32_t token : EngineTokens(tokens)) text += DecodeToken(token);
    return text;
  }

  void PreparePrefixReuse(TextRunnerState& state, std::span<const TextRunnerToken> prefix) const override {
    if (RequireState(state).position() != prefix.size()) {
      throw std::logic_error("Hy4 reused prefix does not match checkpoint");
    }
    auto& hy4 = RequireState(state);
    hy4.BeginLookupRequest();
    hy4.ResetDflyTracker();
  }

  // The tokens a step from `offset` takes: at most max_input_tokens, never
  // ending inside an image (it stops before the image, or takes the whole
  // image when it starts there).
  [[nodiscard]] static std::size_t StepTokens(
      const Hy4TextRunnerState& hy4, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) {
    std::size_t consumed =
        std::min<std::size_t>(max_input_tokens, prompt.size() - offset);
    if (const auto& images = hy4.images()) {
      for (const auto& span : images->Spans()) {
        const std::size_t end = offset + consumed;
        if (end > span.first && end < span.End())
          consumed = (span.first > offset ? span.first : span.End()) - offset;
      }
    }
    return consumed;
  }

  // The end of a step that can expose in-pass checkpoints: one pass with no
  // image in it (an image moves the rope offset within the pass).
  [[nodiscard]] std::optional<std::size_t> InPassEnd(
      const Hy4TextRunnerState& hy4, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget) const {
    if (offset >= prompt.size() || offset != hy4.position())
      return std::nullopt;
    const std::size_t end = offset + StepTokens(hy4, prompt, offset, budget);
    // One pass: a wide one maps the prompt scratch's wide rows.
    if (end - offset > model_->PassRows(end - offset))
      return std::nullopt;
    if (const auto& images = hy4.images()) {
      for (const auto& span : images->Spans())
        if (span.first < end && span.End() > offset)
          return std::nullopt;
    }
    return end;
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& hy4 = RequireState(state);
    if (offset != hy4.position() || offset != hy4.session().Position()) {
      throw std::logic_error(
          "Hy4 prefill offset does not match retained state");
    }
    if (offset >= prompt.size())
      throw std::logic_error("Hy4 prefill has no remaining input");
    const std::size_t consumed =
        StepTokens(hy4, prompt, offset, max_input_tokens);
    const auto tokens = EngineTokens(prompt.subspan(offset, consumed));
    hy4.BeginLookupRequest();
    hy4.ResetDflyTracker();
    std::string error;
    const PrefillYieldScope yields(hy4.session(), state);
    if (!hy4.session().Prompt(tokens, &error))
      throw std::runtime_error("Hy4 prefill failed: " + error);
    hy4.set_position(offset + consumed);
    return {.consumed_tokens = consumed, .decode_ready = offset + consumed == prompt.size()};
  }

  // A boundary inside the step's pass is captured in place: the slot reads
  // as the state there (ContinuationAdapter::ViewAt), so it needs no memory
  // of its own.
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto end = InPassEnd(RequireState(state), prompt, offset, budget);
    if (!end || boundary <= offset || boundary >= *end)
      return std::nullopt;
    return 0;
  }

  // One pass to the step's end, which also keeps the logits at each
  // boundary; the cache then reads each boundary's state in turn. Every
  // capture equals what a pass ending at its boundary leaves (E45).
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    auto& hy4 = RequireState(state);
    if (offset != hy4.session().Position())
      throw std::logic_error(
          "Hy4 prefill offset does not match retained state");
    const auto end = InPassEnd(hy4, prompt, offset, budget);
    if (!consume || !end || boundaries.empty() ||
        boundaries.size() > kMaxInPassCheckpoints ||
        boundaries.front() <= offset || boundaries.back() >= *end ||
        std::ranges::adjacent_find(boundaries, std::ranges::greater_equal{}) !=
            boundaries.end())
      throw std::logic_error("invalid Hy4 in-pass checkpoint request");
    std::vector<std::uint32_t> rows;
    for (const auto b : boundaries)
      rows.push_back(static_cast<std::uint32_t>(b - offset - 1));
    std::vector<std::vector<float>> logits;
    const auto tokens = EngineTokens(prompt.subspan(offset, *end - offset));
    hy4.BeginLookupRequest();
    hy4.ResetDflyTracker();
    std::string error;
    const PrefillYieldScope yields(hy4.session(), state);
    if (!hy4.session().PromptThrough(tokens, rows, &logits, &error))
      throw std::runtime_error("Hy4 prefill failed: " + error);
    hy4.set_position(*end);
    auto& adapter = dynamic_cast<ContinuationAdapter&>(hy4.adapter());
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      adapter.ViewAt(hy4.slot(), boundaries[i], &logits[i]);
      struct End {
        ContinuationAdapter& adapter;
        cache::Slot& slot;
        ~End() { adapter.EndView(slot); }
      } end_view{adapter, hy4.slot()};
      consume(i);
    }
    const double capture_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
    return {.consumed_tokens = *end - offset,
            .decode_ready = *end == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(TextRunnerState& state,
                                               sampling::SamplerState& sampler) const override {
    auto& hy4 = RequireState(state);
    if (hy4.position() >= max_context_) return Stop();
    return Select(hy4, sampler);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(TextRunnerState& state,
                                                                     sampling::SamplerState& sampler) const override {
    auto& hy4 = RequireState(state);
    if (hy4.position() >= max_context_) return Stop();
    return Select(hy4, sampler);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& hy4 = RequireState(state);
    const std::int32_t one[] = {EngineTokens(std::span(&token, 1)).front()};
    std::string error;
    if (!hy4.session().Step(one, &error)) throw std::runtime_error("Hy4 decode failed: " + error);
    hy4.set_position(hy4.position() + 1);
  }

  // Sample the anchor from the frontier, propose tokens after it, verify
  // anchor and proposals in one pass, and keep the proposals the target's own
  // draws agree with. A disagreeing draw is deferred to the next step, which
  // samples it from the same logits, so sampling stays exact. Proposals are
  // a prompt-lookup copy of the session's own tokens when the context
  // repeats them, else DFly2's drafts; without either the step is a plain
  // one.
  [[nodiscard]] TextDecodeStep DecodeStep(TextRunnerState& state, std::size_t max_tokens,
                                          sampling::SamplerState& sampler) const override {
    DecodePlan plan =
        PrepareDecode(state, max_tokens, sampler, Session::kTapRows, true);
    DecodePlan* drafting = &plan;
    DraftPlans(std::span(&drafting, 1));
    if (!plan.tokens.empty()) {
      std::string error;
      Session* session = &plan.hy4->session();
      const std::span<const std::int32_t> tokens(plan.tokens);
      if (!Session::DecodeBatch(std::span(&session, 1), std::span(&tokens, 1),
                                &error, EagerVerifyLogits(plan.work)))
        throw std::runtime_error("Hy4 decode failed: " + error);
      plan.t2 = std::chrono::steady_clock::now();
    }
    return FinishDecode(plan);
  }

  // Several sessions' steps: each samples and proposes as DecodeStep does,
  // their passes share one pass of up to Session::kTapRows rows (packed in
  // order), and each keeps what its own draws agree with. Every session gets
  // the tokens it would get alone.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<std::optional<DecodePlan>> plans(decodes.size());
    const bool allow_dfly = decodes.size() <= dfly_max_concurrency_;
    // Allow each session's prompt-lookup copy its fair share so copies never
    // starve other sessions, while DFly2 shares the remaining verify rows
    // dynamically inside Session::kTapRows across all drafting sessions.
    const std::size_t copy_rows =
        std::max<std::size_t>(1, Session::kTapRows / decodes.size());
    const std::size_t dfly_max_rows =
        Session::kTapRows > decodes.size()
            ? Session::kTapRows - decodes.size() + 1
            : 1;
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        plans[i] = PrepareDecode(decodes[i].state.get(), decodes[i].max_tokens,
                                 decodes[i].sampler.get(), copy_rows,
                                 allow_dfly, dfly_max_rows);
      } catch (...) {
        steps[i].failure = std::current_exception();
      }
    }
    {
      std::vector<DecodePlan*> drafting;
      std::size_t used_rows = 0;
      for (auto& plan : plans) {
        if (!plan)
          continue;
        used_rows += plan->tokens.size();
        drafting.push_back(&*plan);
      }
      if (used_rows < Session::kTapRows) {
        try {
          DraftPlans(drafting,
                     static_cast<std::uint32_t>(Session::kTapRows - used_rows));
        } catch (...) {
          for (std::size_t i = 0; i < decodes.size(); ++i) {
            if (plans[i] && plans[i]->draft_count != 0) {
              steps[i].failure = std::current_exception();
              plans[i].reset();
            }
          }
        }
      } else {
        // No verify rows left to draft into: these plans make no DFly2
        // attempt, so they must not count as a rejected round. Keep any
        // grammar-forced proposals in `tokens`; empty plans become plain steps.
        const auto now = std::chrono::steady_clock::now();
        for (DecodePlan* plan : drafting) {
          if (plan->draft_count != 0) {
            plan->draft_count = 0;
            if (plan->proposals.empty())
              plan->plain = true;
            else
              plan->tokens.insert(plan->tokens.end(), plan->proposals.begin(),
                                  plan->proposals.end());
          }
          plan->t0 = now;
          plan->t1 = now;
        }
      }
    }
    std::size_t next = 0;
    while (next < decodes.size()) {
      std::vector<std::size_t> group;
      std::size_t rows = 0;
      for (; next < decodes.size(); ++next) {
        if (!plans[next] || plans[next]->tokens.empty())
          continue;
        const std::size_t n = plans[next]->tokens.size();
        if (!group.empty() && rows + n > Session::kTapRows)
          break;
        group.push_back(next);
        rows += n;
      }
      if (group.empty())
        break;
      std::vector<Session*> sessions;
      std::vector<std::span<const std::int32_t>> tokens;
      for (const std::size_t i : group) {
        sessions.push_back(&plans[i]->hy4->session());
        tokens.emplace_back(plans[i]->tokens);
      }
      std::string error;
      const bool host_logits =
          group.size() == 1 && EagerVerifyLogits(plans[group.front()]->work);
      const bool ok =
          Session::DecodeBatch(sessions, tokens, &error, host_logits);
      const auto t2 = std::chrono::steady_clock::now();
      for (const std::size_t i : group) {
        if (!ok) {
          steps[i].failure = std::make_exception_ptr(
              std::runtime_error("Hy4 decode failed: " + error));
          plans[i].reset();
          continue;
        }
        plans[i]->t2 = t2;
        plans[i]->width = group.size();
      }
    }
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      if (!plans[i])
        continue;
      try {
        steps[i] = FinishDecode(*plans[i]);
      } catch (...) {
        steps[i] = {};
        steps[i].failure = std::current_exception();
      }
    }
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireState(state).position();
  }

private:
  [[nodiscard]] static bool HasImages(const ChatRequest& request) {
    return std::ranges::any_of(request.messages,
                               [](const auto& m) { return !m.images.empty(); });
  }
  [[nodiscard]] std::shared_ptr<const ImagePrompt> PrepareImages(
      const ChatRequest& request, std::uint32_t max_context) const {
    if (!vision_)
      throw std::invalid_argument(
          "image input requires the Hy4 Flash --mmproj BF16 sidecar");
    return std::make_shared<const ImagePrompt>(PrepareImagePrompt(
        *tokenizer_, request, vision_->Identity(), max_context, &image_cache_));
  }

  // A decode step between choosing its tokens and evaluating them: the
  // sampled anchor and its proposals (tokens empty when no pass is needed).
  struct DecodePlan {
    Hy4TextRunnerState* hy4 = nullptr;
    sampling::SamplerState* sampler = nullptr;
    sampling::SamplerState work;
    TextDecodeStep step;
    std::vector<std::int32_t> tokens;
    std::vector<std::int32_t> proposals;
    lookup::PromptLookup<std::int32_t>::Match copy{};
    bool copy_from_view = false;
    bool sampled = false;  // the anchor was drawn
    std::uint32_t draft_count = 0;  // DFly2 drafts to ask for (DraftPlans)
    bool plain = false;    // the anchor alone: a one-token step
    std::size_t width = 1;
    // The proposals are tokens the grammar forces; DFly2 may add to them.
    bool forced = false;
    std::chrono::steady_clock::time_point t0, t1, t2;
  };

  // Sample the anchor from the frontier and propose tokens after it: those the
  // request's grammar forces (a call's framing, schema keys), a prompt-lookup
  // copy of the session's own tokens when the context repeats them, else
  // DFly2's drafts; without any the step is a plain one.
  // At most `max_rows` tokens in all: a session sharing a pass with others
  // proposes at most its share of the pass's rows.
  DecodePlan PrepareDecode(TextRunnerState& state, std::size_t max_tokens,
                           sampling::SamplerState& sampler,
                           std::size_t max_rows, bool allow_dfly,
                           std::size_t dfly_max_rows = 0) const {
    DecodePlan plan{
        .hy4 = &RequireState(state), .sampler = &sampler, .work = sampler};
    auto& hy4 = *plan.hy4;
    Session& session = hy4.session();
    if (max_tokens == 0)
      return plan;
    if (hy4.position() >= max_context_) {
      plan.step.stop = true;
      return plan;
    }
    sampling::SamplerState& work = plan.work;
    TextDecodeSelection anchor = Select(hy4, work);
    plan.sampled = true;
    const std::size_t base_room = std::min<std::size_t>(
        max_tokens - 1, max_context_ - hy4.position() - 1);
    const std::size_t copy_room =
        std::min<std::size_t>(base_room, max_rows - 1);
    const std::size_t draft_room = std::min<std::size_t>(
        base_room, (dfly_max_rows ? dfly_max_rows : max_rows) - 1);
    if (!anchor.stop && copy_room > 0) {
      plan.copy = Copy(hy4, static_cast<std::int32_t>(anchor.token), work,
                       copy_room, &plan.proposals, &plan.copy_from_view);
      // Forced tokens replace a copy that leaves them or is no longer.
      auto forced = ForcedTokens(work, anchor.token, copy_room);
      if (!forced.empty() &&
          (plan.proposals.size() <= forced.size() ||
           !std::ranges::equal(
               forced, std::span(plan.proposals).first(forced.size())))) {
        plan.proposals = std::move(forced);
        plan.copy = {};
        plan.copy_from_view = false;
        plan.forced = true;
      }
    }
    // DFly2 drafts on after forced tokens that leave room in its block.
    std::uint32_t draft_count = 0;
    if (allow_dfly && !anchor.stop && drafter_ && session.TapsReady() &&
        draft_room > 0 && !hy4.ShouldSkipDfly(dfly_adaptive_)) {
      const auto cap = static_cast<std::uint32_t>(
          std::min<std::size_t>(draft_tokens_, draft_room));
      const std::uint32_t want =
          drafter_->HasConfidenceHead()
              ? cap
              : hy4.AdaptiveDraftCount(cap, dfly_adaptive_);
      if (plan.proposals.empty() ||
          (plan.forced && plan.proposals.size() < want))
        draft_count = want;
    }
    if (anchor.stop || (plan.proposals.empty() && draft_count == 0)) {
      plan.step.stop = anchor.stop;
      if (anchor.stop) {
        plan.step.terminal_logprobs = std::move(anchor.logprobs);
      } else {
        const TextRunnerToken token = anchor.token;
        plan.step.selections.push_back(std::move(anchor));
        plan.tokens = {EngineTokens(std::span(&token, 1)).front()};
        plan.plain = true;
      }
      return plan;
    }
    const auto anchor_token = static_cast<std::int32_t>(anchor.token);
    work.Accept(anchor.token);
    plan.step.selections.push_back(std::move(anchor));

    plan.draft_count = draft_count;
    plan.tokens = {anchor_token};
    if (plan.draft_count != 0)
      return plan;  // DraftPlans adds the proposals
    plan.tokens.insert(plan.tokens.end(), plan.proposals.begin(),
                       plan.proposals.end());
    return plan;
  }

  // The tokens the grammar forces after `anchor`, at most `room`. Gufo splits
  // forced text at JSON punctuation, so never into Hy4's tags, whose names
  // hold a colon: split it as the model writes it, after the anchor, and end
  // with its last tag, as text past it may still join a longer token.
  std::vector<std::int32_t> ForcedTokens(const sampling::SamplerState& work,
                                         TextRunnerToken anchor,
                                         std::size_t room) const {
    constexpr std::size_t kForcedPieces = 64;
    if (!work.HasConstraint())
      return {};
    sampling::SamplerState next = work;
    next.Accept(anchor);
    const auto pieces = next.DraftGrammarTokens(kForcedPieces);
    if (pieces.empty())
      return {};
    std::string text;
    for (const auto piece : pieces)
      text += DecodeToken(static_cast<std::int32_t>(piece));
    const auto first = static_cast<std::int32_t>(anchor);
    auto tokens = tokenizer_->EncodeWithSpecials(DecodeToken(first) + text);
    if (!tokens.empty() && tokens.front() == first)
      tokens.erase(tokens.begin());
    else
      tokens = tokenizer_->EncodeWithSpecials(text);
    while (!tokens.empty() && !tokenizer_->IsSpecial(tokens.back()))
      tokens.pop_back();
    if (tokens.size() > room)
      tokens.resize(room);
    const auto stop = std::ranges::find_if(
        tokens, [this](std::int32_t token) { return IsStopToken(token); });
    tokens.erase(stop, tokens.end());
    return tokens;
  }

  // DFly2's drafts for the plans that draft, in one drafter pass for all of
  // them, appended to their tokens.
  static StopLimits StopLimitsFor(std::size_t sessions) {
    static const auto env = [](const char* name) -> std::optional<float> {
      const char* value = std::getenv(name);
      return value ? std::optional(std::strtof(value, nullptr)) : std::nullopt;
    };
    static const auto all = env("HY4_DFLY_MIN_ACCEPT");
    static const auto first = env("HY4_DFLY_MIN_ACCEPT_FIRST");
    StopLimits stop = sessions <= 2 ? kStopFew : kStopMany;
    if (all)
      stop = {*all, *all};
    if (first)
      stop.first = *first;
    return stop;
  }

  // Whether TryDeviceSample draws with hy4_head_select's Gumbel-max noise.
  static bool DrawsWithGumbel(const sampling::SamplerState& sampler) {
    const auto& cfg = sampler.config();
    return cfg.temperature > 0.0f && !cfg.penalties_enabled();
  }

  // Reporting logprobs must not switch a seeded draw from the screened
  // device candidates to the full host vocabulary. Download after the draw.
  static bool EagerVerifyLogits(const sampling::SamplerState& sampler) {
    return sampler.config().logprobs.has_value() && !DrawsWithGumbel(sampler);
  }

  // The uniforms the plan's sampler will draw after its anchor, one per draft.
  static Drafter::Noise TargetNoise(const DecodePlan& plan) {
    // top_k 1 takes the best token whatever the noise.
    if (!DrawsWithGumbel(plan.work) ||
        !plan.work.config().uses_random_sampling())
      return {};
    Drafter::Noise noise{.temperature = plan.work.config().temperature,
                         .draws = {}};
    sampling::SamplerState next = plan.work;
    for (std::uint32_t i = 0; i < plan.draft_count; ++i)
      noise.draws.push_back(next.Uniform());
    return noise;
  }

  void DraftPlans(std::span<DecodePlan* const> plans,
                  std::uint32_t total_budget = 0) const {
    std::vector<const Session*> sessions;
    std::vector<std::int32_t> anchors;
    std::vector<std::uint32_t> counts;
    std::vector<std::vector<std::int32_t>*> drafts;
    std::vector<std::vector<std::int32_t>> forced;
    std::vector<Drafter::Noise> noise;
    for (DecodePlan* plan : plans) {
      if (plan->draft_count == 0)
        continue;
      sessions.push_back(&plan->hy4->session());
      anchors.push_back(plan->tokens.front());
      counts.push_back(plan->draft_count);
      forced.push_back(plan->proposals);
      noise.push_back(TargetNoise(*plan));
      drafts.push_back(&plan->proposals);
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!sessions.empty()) {
      std::string error;
      const StopLimits stop = StopLimitsFor(sessions.size());
      if (!drafter_->DraftBatch(sessions, anchors, counts, stop.later, drafts,
                                &error, total_budget, stop.first, forced,
                                noise))
        throw std::runtime_error("Hy4 draft failed: " + error);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (DecodePlan* plan : plans) {
      plan->t0 = t0;
      plan->t1 = t1;
      if (plan->draft_count != 0)
        plan->tokens.insert(plan->tokens.end(), plan->proposals.begin(),
                            plan->proposals.end());
    }
  }

  // Keep the proposals the target's own draws agree with. A disagreeing
  // draw is deferred to the next step, which samples it from the same
  // logits, so sampling stays exact.
  TextDecodeStep FinishDecode(DecodePlan& plan) const {
    auto& hy4 = *plan.hy4;
    Session& session = hy4.session();
    TextDecodeStep& step = plan.step;
    sampling::SamplerState& work = plan.work;
    sampling::SamplerState& sampler = *plan.sampler;
    if (plan.width > 1)
      step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                             .physical_width = plan.width};
    if (plan.tokens.empty()) {
      if (plan.sampled)
        sampler.CopyDrawStateFrom(work);
      return std::move(step);
    }
    if (plan.plain) {
      sampler.CopyDrawStateFrom(work);
      hy4.set_position(hy4.position() + 1);
      return std::move(step);
    }
    const auto& proposals = plan.proposals;
    std::uint32_t kept = 1;
    for (std::uint32_t i = 0; i < proposals.size(); ++i) {
      std::int32_t token = 0;
      std::optional<sampling::TokenLogprobs> logprobs;
      if (!TryDeviceSample(session, i, work, &token))
        token = static_cast<std::int32_t>(work.Sample(session.PassLogits(i)));
      if (const auto count = sampler.config().logprobs)
        logprobs = sampling::CollectLogprobs(
            session.PassLogits(i), static_cast<TextRunnerToken>(token), count);
      if (token != proposals[i]) {
        work.DeferSample(static_cast<sampling::TokenId>(token));
        break;
      }
      if (hy4.stop_at_eos() && IsStopToken(token)) {
        step.stop = true;
        step.terminal_logprobs = std::move(logprobs);
        break;
      }
      work.Accept(static_cast<sampling::TokenId>(token));
      ++kept;
      step.selections.push_back({.stop = false,
                                 .token = static_cast<TextRunnerToken>(token),
                                 .piece = DecodeToken(token),
                                 .logprobs = std::move(logprobs)});
    }
    if (plan.tokens.size() > 1)
      session.Keep(kept);
    hy4.set_position(session.Position());
    if (plan.copy.length != 0)
      (plan.copy_from_view ? hy4.view_lookup() : hy4.lookup())
          .Observe(plan.copy.start, proposals.size(), kept - 1);
    if (plan.draft_count != 0)
      hy4.ObserveDfly(kept - 1, dfly_adaptive_);
    if (profile_) {
      Profile& p = *profile_;
      p.rounds += 1;
      if (plan.copy.length != 0) {
        p.copy_rounds += 1;
        p.copied += proposals.size();
        p.copy_accepted += kept - 1;
      } else if (plan.draft_count != 0) {
        p.draft_rounds += 1;
        p.drafted += proposals.size();
        p.accepted += kept - 1;
        p.draft_s += std::chrono::duration<double>(plan.t1 - plan.t0).count();
      }
      p.verify_s += std::chrono::duration<double>(plan.t2 - plan.t1).count();
      if (p.rounds % 64 == 0) {
        const double draft_rounds = std::max<double>(1, p.draft_rounds);
        server::Logger::Info(
            "dfly",
            "event=hy4_dfly_profile rounds=" + std::to_string(p.rounds) +
                " draft_ms=" + std::to_string(1e3 * p.draft_s / draft_rounds) +
                " verify_ms=" + std::to_string(1e3 * p.verify_s / p.rounds) +
                " drafted=" + std::to_string(double(p.drafted) / draft_rounds) +
                " accepted=" +
                std::to_string(double(p.accepted) / draft_rounds) +
                " copy_rounds=" + std::to_string(p.copy_rounds) +
                " copied=" + std::to_string(p.copied) +
                " copy_accepted=" + std::to_string(p.copy_accepted));
      }
    }
    sampler.CopyDrawStateFrom(work);
    step.draft_rounds = 1;
    step.draft_tokens = proposals.size();
    step.draft_accepted_tokens = kept - 1;
    return std::move(step);
  }

  [[nodiscard]] std::string DecodeToken(std::int32_t token) const { return tokenizer_->Decode(token); }
  [[nodiscard]] bool IsStopToken(std::int32_t token) const { return token == tokenizer_->eos(); }

  static TextDecodeSelection Stop() {
    TextDecodeSelection selection;
    selection.stop = true;
    return selection;
  }

  // Incrementally scan the prompt prefix of `committed` for numbered-line
  // blocks (`cat -n`, read tools) and index their stripped token sequences
  // separated by `-1` sentinels so answers that copy them without line numbers
  // can use prompt lookup (adapted from Gufo #2140).
  void ExtendLineView(Hy4TextRunnerState& hy4,
                      const std::vector<std::int32_t>& committed) const {
    using Lookup = lookup::PromptLookup<std::int32_t>;
    const auto request_start = hy4.lookup().Save().request_start;
    const std::size_t end =
        request_start == Lookup::kNoState
            ? committed.size()
            : std::min<std::size_t>(request_start, committed.size());
    std::size_t& scanned = hy4.view_scanned();
    std::int32_t& last = hy4.view_last();
    if (scanned > committed.size() ||
        (scanned != 0 && committed[scanned - 1] != last))
      hy4.ClearLineView();
    if (end <= scanned)
      return;
    std::string text;
    for (std::size_t i = scanned; i < end; ++i)
      text += DecodeToken(committed[i]);
    const auto blocks = lookup::StripNumberedLines(text);
    auto& view_tokens = hy4.view_tokens();
    for (const auto& block : blocks) {
      for (const std::int32_t token : tokenizer_->Encode(block))
        view_tokens.push_back(token);
      view_tokens.push_back(-1);
    }
    scanned = end;
    last = committed[end - 1];
    if (!blocks.empty())
      hy4.view_lookup().Extend(view_tokens);
  }

  // Prompt lookup (PromptLookup): up to `cap` of the session's committed
  // tokens that followed an earlier occurrence of the context ending in
  // `anchor`, as far as every competing occurrence agrees. When the raw
  // history misses, falls back to line-number-stripped prompt blocks. Greedy
  // requests need 12 matching tokens and copy up to 15, filling a 16-token
  // verify pass; sampled ones need 24, copy only from their prompt and at most
  // 7, since their draws leave a long copy more often (E34). A request's first
  // step copies nothing. Returns the source, or a zero-length match.
  lookup::PromptLookup<std::int32_t>::Match Copy(
      Hy4TextRunnerState& hy4, std::int32_t anchor,
      const sampling::SamplerState& sampler, std::size_t cap,
      std::vector<std::int32_t>* copies, bool* from_view) const {
    using Lookup = lookup::PromptLookup<std::int32_t>;
    *from_view = false;
    Lookup& lk = hy4.lookup();
    Lookup& view_lk = hy4.view_lookup();
    const std::vector<std::int32_t>& committed = hy4.session().History();
    const bool stepped = lk.Step(committed.size());
    (void)view_lk.Step(committed.size());
    if (!stepped)
      return {};
    const bool sampled = !sampler.config().can_use_unmodified_argmax();
    cap = std::min<std::size_t>(cap, sampled ? 7 : Session::kTapRows - 1);
    const std::size_t minimum =
        sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch;
    lk.Extend(committed, sampled);
    std::size_t agreed = 0;
    const auto match =
        lk.Find(committed, std::span<const std::int32_t>(&anchor, 1), minimum,
                false, &agreed);
    if (match.length != 0) {
      while (copies->size() < std::min(cap, agreed)) {
        const std::int32_t token = committed[match.start + copies->size()];
        copies->push_back(token);
        if (IsStopToken(token))
          break;
      }
      return copies->empty() ? Lookup::Match{} : match;
    }
    ExtendLineView(hy4, committed);
    const auto& view_tokens = hy4.view_tokens();
    if (view_tokens.empty())
      return {};
    agreed = 0;
    const auto view_match = view_lk.FindIn(
        view_tokens, committed, std::span<const std::int32_t>(&anchor, 1),
        minimum, false, &agreed);
    if (view_match.length == 0)
      return {};
    while (copies->size() < std::min(cap, agreed)) {
      const std::int32_t token = view_tokens[view_match.start + copies->size()];
      if (token < 0)
        break;
      copies->push_back(token);
      if (IsStopToken(token))
        break;
    }
    if (copies->empty())
      return {};
    *from_view = true;
    return view_match;
  }

  // Host equivalent of hy4_head_select / hy4_head_sample_filtered /
  // hy4_sample_row_filtered: applies top_k -> top_p -> min_p in Gufo's order
  // and draws via Gumbel-max for `seed`; `mask` (nullable) admits tokens.
  static std::optional<std::int32_t> GumbelFilteredDraw(
      std::span<const float> logits, const std::uint32_t* mask,
      float temperature, std::int32_t top_k, float top_p, float min_p,
      std::int32_t min_keep, std::uint64_t seed) {
    const bool filtered = top_k > 0 || top_p < 1.0f || min_p > 0.0f;
    if (!filtered) {
      std::optional<std::int32_t> best;
      float best_score = 0.0f;
      for (std::uint32_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i]) ||
            (mask && ((mask[i >> 5] >> (i & 31)) & 1u) == 0))
          continue;
        const float score = logits[i] + temperature * Hy4Gumbel(seed, i);
        if (std::isfinite(score) && (!best || score > best_score)) {
          best = static_cast<std::int32_t>(i);
          best_score = score;
        }
      }
      return best;
    }
    struct Entry {
      float score;
      std::int32_t id;
    };
    std::vector<Entry> cand;
    cand.reserve(logits.size());
    for (std::uint32_t i = 0; i < logits.size(); ++i) {
      if (!std::isfinite(logits[i]) ||
          (mask && ((mask[i >> 5] >> (i & 31)) & 1u) == 0))
        continue;
      cand.push_back({logits[i], static_cast<std::int32_t>(i)});
    }
    if (cand.empty())
      return std::nullopt;
    // Orders the best `n` candidates, at least doubling the ordered prefix: the
    // filters keep few of the vocabulary's rows, and sorting it all takes
    // milliseconds.
    std::size_t sorted = 0;
    const auto order = [&](std::size_t n) {
      if (n <= sorted)
        return;
      const auto better = [](const Entry& a, const Entry& b) {
        return a.score != b.score ? a.score > b.score : a.id < b.id;
      };
      n = std::min(cand.size(), std::max({n, 2 * sorted, std::size_t{64}}));
      const auto first = cand.begin() + static_cast<std::ptrdiff_t>(sorted);
      const auto last = cand.begin() + static_cast<std::ptrdiff_t>(n);
      if (last != cand.end())
        std::nth_element(first, last, cand.end(), better);
      std::sort(first, last, better);
      sorted = n;
    };
    const std::size_t min_k =
        min_keep > 1 ? static_cast<std::size_t>(min_keep) : 1u;
    std::size_t keep = cand.size();
    const std::size_t floor_k = std::min(min_k, keep);
    if (top_k > 0)
      keep = std::min(keep, std::max(static_cast<std::size_t>(top_k), floor_k));
    order(top_k > 0 ? keep : 1);
    const double mx = static_cast<double>(cand[0].score);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    if (top_p < 1.0f && keep > 1) {
      double sum = 0.0;
      for (std::size_t i = 0; i < keep; ++i)
        sum += std::exp((static_cast<double>(cand[i].score) - mx) * inv_t);
      if (!(sum > 0.0) || !std::isfinite(sum))
        return std::nullopt;
      const double target = static_cast<double>(top_p) * sum;
      double cum = 0.0;
      std::size_t tp_keep = 0;
      while (tp_keep < keep) {
        order(tp_keep + 1);
        cum +=
            std::exp((static_cast<double>(cand[tp_keep].score) - mx) * inv_t);
        ++tp_keep;
        if (tp_keep >= floor_k && cum >= target)
          break;
      }
      keep = tp_keep;
    }
    if (min_p > 0.0f && keep > 1) {
      const double thr = static_cast<double>(temperature) *
                         std::log(static_cast<double>(min_p));
      std::size_t mp_keep = 0;
      while (mp_keep < keep) {
        order(mp_keep + 1);
        if (static_cast<double>(cand[mp_keep].score) - mx < thr)
          break;
        ++mp_keep;
      }
      keep = std::max(mp_keep, std::min(min_k, keep));
    }
    order(keep);
    std::optional<std::int32_t> best;
    float best_score = 0.0f;
    for (std::size_t i = 0; i < keep; ++i) {
      const float sc =
          cand[i].score +
          temperature * Hy4Gumbel(seed, static_cast<std::uint32_t>(cand[i].id));
      if (std::isfinite(sc) && (!best || sc > best_score ||
                                (sc == best_score && cand[i].id < *best))) {
        best = cand[i].id;
        best_score = sc;
      }
    }
    return best;
  }

  // Device-side sampling without downloading logits: handles deferred draws,
  // forced tokens, unmodified/grammar-compatible argmax, cached-mask greedy
  // and plain or filtered (top_k, top_p, min_p) Gumbel-max draws. Returns false
  // when host logits are required (penalties, uncached grammar state or
  // degenerate softmax). Logprobs don't change the draw: callers read them from
  // the host logits afterwards.
  static bool TryDeviceSample(Session& session,
                              std::optional<std::uint32_t> row,
                              sampling::SamplerState& sampler,
                              std::int32_t* out_token) {
    const auto& cfg = sampler.config();
    switch (TakeQueuedDraw(sampler, out_token)) {
      case QueuedDraw::kToken:
        return true;
      case QueuedDraw::kHost:
        return false;
      case QueuedDraw::kNone:
        break;
    }
    const auto saved = sampler.SaveDrawState();
    const auto argmax = row ? session.Argmax(*row) : session.LastArgmax();
    if (argmax &&
        sampler.CanSelectArgmax(static_cast<sampling::TokenId>(*argmax))) {
      *out_token = *argmax;
      return true;
    }
    if (cfg.can_use_unmodified_argmax() && !cfg.penalties_enabled() &&
        sampler.NeedsConstraintMask()) {
      const auto mask = sampler.CachedConstraintBitmask();
      if (!mask || !mask->restricts)
        return false;
      const auto nwords = static_cast<std::uint32_t>(mask->words.size());
      return row ? session.DeviceSample(*row, mask->words.data(), nwords, 0.0f,
                                        0.0, out_token)
                 : session.DeviceSampleLast(mask->words.data(), nwords, 0.0f,
                                            0.0, out_token);
    }
    if (!DrawsWithGumbel(sampler))
      return false;
    const bool plain = cfg.top_k == 0 && cfg.top_p == 1.0f && cfg.min_p <= 0.0f;
    const bool dev_top_k =
        cfg.top_k > 0 && cfg.top_k <= 256 && cfg.min_keep <= 256;
    const bool dev_min_p = cfg.top_k == 0 && cfg.min_p > 0.0f &&
                           cfg.min_p < 1.0f && cfg.top_p >= 1.0f &&
                           cfg.min_keep <= 1;
    const bool dev_top_p = cfg.top_k == 0 && cfg.top_p > 0.0f &&
                           cfg.top_p < 1.0f && cfg.min_keep <= 256;
    std::shared_ptr<const sampling::TokenBitmask> mask;
    if (sampler.NeedsConstraintMask()) {
      mask = sampler.CachedConstraintBitmask();
      if (!mask || !mask->restricts)
        return false;
    }
    const double u = sampler.Uniform();
    const std::uint32_t* words = mask ? mask->words.data() : nullptr;
    const std::uint32_t nwords =
        mask ? static_cast<std::uint32_t>(mask->words.size()) : 0;
    const bool try_dev = plain || dev_top_k || dev_min_p || dev_top_p;
    const bool ok =
        try_dev &&
        (row ? session.DeviceSample(*row, words, nwords, cfg.temperature, u,
                                    out_token, cfg.top_k, cfg.top_p, cfg.min_p,
                                    cfg.min_keep)
             : session.DeviceSampleLast(words, nwords, cfg.temperature, u,
                                        out_token, cfg.top_k, cfg.top_p,
                                        cfg.min_p, cfg.min_keep));
    if (ok)
      return true;
    // Device rows unavailable or filter fallback: draw with the exact same
    // Gumbel-max rule on the host copy so replies stay seed-identical and match
    // the drafter's shared noise.
    const std::span<const float> logits =
        row ? session.PassLogits(*row)
            : std::span<const float>(session.LastLogits());
    if (const auto drawn = GumbelFilteredDraw(
            logits, words, cfg.temperature, cfg.top_k, cfg.top_p, cfg.min_p,
            cfg.min_keep, std::bit_cast<std::uint64_t>(u))) {
      *out_token = *drawn;
      return true;
    }
    sampler.RestoreDrawState(saved);
    return false;
  }

  TextDecodeSelection Select(Hy4TextRunnerState& hy4, sampling::SamplerState& sampler) const {
    std::int32_t token = 0;
    std::optional<sampling::TokenLogprobs> logprobs;
    const auto logprob_count = sampler.config().logprobs;
    const bool drawn =
        TryDeviceSample(hy4.session(), std::nullopt, sampler, &token);
    if (!drawn || logprob_count) {
      const auto& logits = hy4.session().LastLogits();
      if (logits.size() != model_->config().n_vocab)
        throw std::runtime_error("Hy4 token selection has no logits");
      if (!drawn)
        token = static_cast<std::int32_t>(sampler.Sample(logits));
      logprobs = sampling::CollectLogprobs(
          logits, static_cast<TextRunnerToken>(token), logprob_count);
    }
    const bool stop = hy4.stop_at_eos() && IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : DecodeToken(token),
            .logprobs = std::move(logprobs)};
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<Drafter> drafter_;
  std::shared_ptr<VisionEncoder> vision_;
  // Earlier turns' images, prepared once (image_cache.hpp).
  mutable ImageCache image_cache_;
  std::uint32_t draft_tokens_{0};
  bool dfly_adaptive_{
      std::getenv("HY4_DFLY_ADAPTIVE")
          ? std::strtol(std::getenv("HY4_DFLY_ADAPTIVE"), nullptr, 10) != 0
          : drafter_ && !drafter_->HasConfidenceHead()};
  std::size_t dfly_max_concurrency_{
      std::getenv("HY4_DFLY_MAX_CONCURRENCY")
          ? static_cast<std::size_t>(std::max<long>(
                0, std::strtol(std::getenv("HY4_DFLY_MAX_CONCURRENCY"), nullptr,
                               10)))
          : kDefaultDflyMaxConcurrency};
  // HY4_DFLY_PROFILE=1: mean draft and verify times, logged every 64 steps.
  struct Profile {
    std::uint64_t rounds{0}, draft_rounds{0}, accepted{0}, drafted{0};
    std::uint64_t copy_rounds{0}, copied{0}, copy_accepted{0};
    double draft_s{0}, verify_s{0};
  };
  std::unique_ptr<Profile> profile_{std::getenv("HY4_DFLY_PROFILE") ? std::make_unique<Profile>() : nullptr};
  std::unique_ptr<Tokenizer> tokenizer_;
  std::string model_name_;
  std::uint32_t max_context_;
  std::size_t sessions_;
  cache::Identity component_identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateHy4TextRunner(const ext::TextRunnerOptions& options,
                                                          std::string* error) {
  const auto set_error = [&](std::string message) {
    if (error != nullptr) *error = std::move(message);
  };
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled) {
    set_error("Hy4 Flash drafts with DFly2: pass --dfly-model <checkpoint> instead of --speculative");
    return nullptr;
  }
  const std::string* dfly_option = ext::FindOption<std::string>(options.provider_options, "--dfly-model");
  const bool use_dfly = dfly_option != nullptr && !dfly_option->empty();
  std::string draft_path = use_dfly ? *dfly_option : std::string{};
  std::int64_t draft_tokens_option = kDefaultDraftTokens;
  if (const auto* value = ext::FindOption<std::int64_t>(options.provider_options, "--dfly-draft-tokens")) {
    draft_tokens_option = *value;
  }
  if (draft_tokens_option < 1 || draft_tokens_option >= Drafter::kBlock) {
    set_error("--dfly-draft-tokens must be 1 to 7");
    return nullptr;
  }
  if (use_dfly) {
    // A checkpoint directory holds the drafter in its one safetensors file.
    std::error_code ec;
    if (std::filesystem::is_directory(draft_path, ec)) {
      std::vector<std::filesystem::path> files;
      for (const auto& entry : std::filesystem::directory_iterator(draft_path, ec)) {
        if (entry.path().extension() == ".safetensors") files.push_back(entry.path());
      }
      if (files.size() != 1) {
        set_error("Hy4 DFly2: expected one .safetensors file in " + draft_path);
        return nullptr;
      }
      draft_path = files.front().string();
    }
  }
  if (options.session_count == 0) {
    set_error("HTTP session count must be at least one");
    return nullptr;
  }
  std::error_code htq_ec;
  const bool is_halotq = std::filesystem::is_directory(options.model_path, htq_ec) &&
                         std::filesystem::exists(
                             std::filesystem::path(options.model_path) / "halotq.json",
                             htq_ec);
  const bool is_exl3 = !is_halotq && exl3::IsHy4FlashExl3Pack(options.model_path);
  const bool is_dir_pack = is_halotq || is_exl3;
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  std::string load_error;
  std::unique_ptr<Tokenizer> tokenizer;
  std::uint32_t max_context = options.max_context;
  if (is_dir_pack) {
    tokenizer = Tokenizer::LoadFromDirectory(options.model_path, &load_error);
    if (!tokenizer) {
      set_error("Hy4 pack tokenizer: " + load_error);
      return nullptr;
    }
    if (max_context == 0) {
      const std::uint64_t native =
          is_exl3 ? exl3::PackContextLength(options.model_path) : 0;
      max_context = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          native ? native : kDefaultContext, kDefaultContext));
    }
  } else {
    if (!reader) {
      auto owner = core::GgufReader::OpenFile(options.model_path, &load_error,
                                              {.allow_unsized_tensors = true});
      if (!owner) {
        set_error("Failed to open GGUF: " + load_error);
        return nullptr;
      }
      reader = std::shared_ptr<const core::GgufReader>(std::move(owner));
    }
    tokenizer = Tokenizer::Load(*reader, &load_error);
    if (!tokenizer) {
      set_error("Hy4 tokenizer: " + load_error);
      return nullptr;
    }
    if (max_context == 0) {
      const std::uint64_t native =
          reader->GetMetadataUint64("hy_v4_flash.context_length").value_or(0);
      max_context = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          native ? native : kDefaultContext, kDefaultContext));
    }
  }
  if (max_context < 2) {
    set_error("Hy4 context must hold at least two tokens");
    return nullptr;
  }
  std::unique_ptr<Model> loaded =
      Model::Load(options.model_path, &load_error, max_context);
  if (!loaded) {
    set_error("Failed to load Hy4 Flash: " + load_error);
    return nullptr;
  }
  std::shared_ptr<Model> model(std::move(loaded));
  max_context = model->SessionContext(max_context);
  std::shared_ptr<Drafter> drafter;
  std::uint32_t draft_tokens = static_cast<std::uint32_t>(draft_tokens_option);
  if (use_dfly) {
    std::unique_ptr<Drafter> loaded_drafter = Drafter::Load(draft_path, *model, &load_error);
    if (!loaded_drafter) {
      set_error("Failed to load the DFly2 drafter: " + load_error);
      return nullptr;
    }
    drafter = std::move(loaded_drafter);
    if (draft_tokens > drafter->MaxDraftTokens()) {
      draft_tokens = drafter->MaxDraftTokens();
    }
    server::Logger::Info("loader", "event=hy4_dfly_loaded resident_bytes=" + std::to_string(drafter->ResidentBytes()) +
                                       " draft_tokens=" + std::to_string(draft_tokens));
  }
  // The vision sidecar: --mmproj, else the one mmproj*.gguf beside the model.
  std::string vision_path = options.vision_model_path;
  if (vision_path.empty()) {
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    const auto directory =
        is_dir_pack ? std::filesystem::path(options.model_path)
                    : std::filesystem::path(options.model_path).parent_path();
    for (const auto& entry : std::filesystem::directory_iterator(
             directory.empty() ? "." : directory, ec)) {
      const auto name = entry.path().filename().string();
      if (name.starts_with("mmproj") && entry.path().extension() == ".gguf")
        found.push_back(entry.path());
    }
    if (found.size() == 1)
      vision_path = found.front().string();
  }
  std::shared_ptr<VisionEncoder> vision;
  if (!vision_path.empty()) {
    std::unique_ptr<VisionEncoder> loaded_vision = VisionEncoder::Load(
        vision_path, model->config().n_embd, model->stream(), &load_error);
    if (!loaded_vision) {
      set_error("Failed to load the Hy4 Flash vision sidecar: " + load_error);
      return nullptr;
    }
    vision = std::move(loaded_vision);
    const std::int32_t image_pad = tokenizer->Find(Hy4Tokens::kImagePad);
    if (!tokenizer->IsSpecial(image_pad)) {
      set_error("Hy4 vision: GGUF vocabulary lacks " +
                std::string(Hy4Tokens::kImagePad));
      return nullptr;
    }
    model->SetImageToken(image_pad);
    server::Logger::Info(
        "loader",
        "event=hy4_vision_loaded resident_bytes=" +
            std::to_string(vision->ResidentBytes()));
  }
  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  try {
    if (!options.disk_cache.directory.empty() && model_fingerprint.empty()) {
      if (is_halotq) {
        model_fingerprint = model->HaloTqIdentity();
        if (model_fingerprint.empty()) {
          set_error("Hy4 HaloTQ load failed: missing validated content identity");
          return nullptr;
        }
      } else {
        model_fingerprint = is_exl3 ? model->Exl3Identity()
                                    : core::GgufIdentityHex(*reader);
      }
    }
    const std::string name(
        is_halotq ? std::string("Hy4 Flash HaloTQ")
                  : (is_exl3 ? std::string("Hy4 Flash EXL3")
                             : std::string(reader->GetMetadataString("general.name")
                                               .value_or("Hy4 Flash"))));
    server::Logger::Info("loader", "event=hy4_loaded resident_bytes=" + std::to_string(model->ResidentBytes()) +
                                       " context=" + std::to_string(max_context));
    return std::make_shared<Hy4TextRunner>(
        std::move(model), std::move(tokenizer), name, max_context,
        std::move(model_fingerprint), options.session_count, std::move(drafter),
        draft_tokens, std::move(vision));
  } catch (const std::exception& e) {
    set_error(std::string("Hy4 load failed: ") + e.what());
    return nullptr;
  }
}

}  // namespace gufo::models::hy4_flash
