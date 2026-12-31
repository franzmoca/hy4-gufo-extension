# Changelog

## Unreleased

- **More GGUF quants:** the kernels for `IQ4_XS` experts and `IQ4_NL` Engram tables, which the Xylolabs Hy4.1 Flash GGUFs
  use ([#16](https://github.com/franzmoca/hy4-gufo-extension/issues/16)).
- **Loading errors:** a GGUF with a weight type the engine cannot run is refused before its weights are uploaded, naming the
  tensor and its type. An Engram table of an unexpected shape or type is no longer reported as missing, and shapes padded
  to four dimensions load on Gufo versions before 0.46 too.

## 0.7.0 (2026-12-30)

- **HaloTQ:** a new [weight format](https://github.com/franzmoca/HaloTQ) made for Strix Halo. `gufo serve llm` loads a HaloTQ directory with its Engram GGUF,
  tested on Hy4.1 Flash with chat, reasoning, images, the prompt cache and DFly2.1. The 4.0 bpw build takes 75.4 GiB and
  decodes at 25.5 tok/s without a drafter, against 20.8 for `Q4_K_M` (E105 to E110, E116).
- **HaloTQ loading:** settings come from `config.json` and a 0.5 MB `engram_index.safetensors`, so no GGUF of the model is
  needed (E121).
- **HaloTQ drafting:** verify passes give exactly the logits of one-token decoding, so greedy replies are the same with and
  without a drafter (E120).
- **HaloTQ decoding:** 1.6 to 1.8% faster with DFly2.1 and 0.8% without a drafter, from fused attention gate and expert
  kernels (E127).
- **Drafting on every format:** 5 to 11% faster on HaloTQ and `Q4_K_M` at temperature 0.9 and 2 to 10% on EXL3, with the same replies.
  The drafter now guesses with the target's own sampling noise and stops sooner when unsure, more so from three
  users on. The pause after rejected drafts is off for drafters with a confidence head (E122).
- **Sampling without a screened head (EXL3):** draws with the same noise as BF16 heads, so the drafter can share it: 5% faster for one
  user on prose, on top of the above. The odds don't change, but a seed gives another reply than in 0.6.0 (E123).
- **Seeded replies with several users:** a request without `top_k`, `top_p` or `min_p` on a BF16 head could change its reply when
  another prompt arrived, as its next token was then drawn by another method. Both draw alike now (E122).
- **EXL3 with a drafter:** rounds take 5 to 9% less time on Hy4.1 4 bpw. Two dense kernels no longer spill registers and are 3
  to 4 times faster in passes of 4 to 16 tokens (E111). With 4 users writing different texts on Hy4.1 the drafter
  does not slow EXL3 down (51.9 tok/s, 50.8 without it); Hy4 with `DFly2-B6` was not measured again.
- **EXL3 prefill:** faster, mostly on short prompts (E111 to E113).
- **Sampling with `top_k` or `min_p`:** BF16 heads no longer fall back to the full LM head on most tokens: 5.6% faster on
  HaloTQ at `top_k` 40 without a drafter (E115).
- **Sampling with `top_p` and other filters:** `top_p` alone or with `min_p` usually avoids the full LM head now: 5 to 6% faster on
  HaloTQ without a drafter. The drafter shares the sampling noise with filters too: 5 to 9% faster with DFly2.1 at temperature
  0.7. EXL3 filters on the GPU (E128).
- **Seeds with filters:** a request with `top_k`, `top_p` or `min_p` and a fixed seed gives another reply than in 0.6.0. The odds
  don't change (E128).
- **Logprobs:** asking for them no longer changes the reply of a sampled request with a fixed seed (E128).
- **Counting tokens:** `/v1/messages/count_tokens` sizes prompts with images that exceed the context instead of refusing them.
- **Prefill on every format:** faster hyper-connection kernels, `pp2048` 1.5% faster on HaloTQ (E117).
- **HaloTQ prefill:** 8 to 10% faster at every prompt length, 1,074 tok/s at `pp2048` instead of 985. `Q4_K_M` gains 4 to 6% and
  EXL3 1 to 2%. Some values round differently, so a greedy reply can differ from earlier builds; perplexity does not change (E129).
- **HaloTQ after a prompt-cache restore:** a prompt whose last pass had 16 tokens or fewer could get slightly different logits than when
  served cold. They are identical now (E129).
- **Reading weights ahead:** a lighter kernel takes 1.3% less time per token on HaloTQ without a drafter, 1.5% on EXL3 and 0.6% on
  `Q4_K_M` (E124). Passes of up to eight tokens now read ahead too: with DFly2.1, HaloTQ decodes about 2% faster (E125).
- **Images:** encode 1.6 to 1.9 times faster from 352×320 up (2048² in 1.2 s instead of 2.0 s), and slightly closer to the
  FP64 reference. The vision sidecar also loads faster (E126).
- **Tools:** `hy4_eval_probe` can write KL per token.
- **Gufo:** pinned to `0b11fe10`, 122 commits after v0.45.0.

## 0.6.0 (2026-12-25)

Built on Gufo v0.45.0; needs extension API 0.3.93 or later.

- **Hy4.1 Flash:** loads and serves (tested with the AngelSlim `Q4_K_M`: chat,
  reasoning, tool calls and images), with its DFly2.1 drafter through
  `--dfly-model`: 21.1 tok/s alone, 21 to 40 with the drafter on prose and code
  and 37 to 67 on tool calls, with identical greedy replies (E82, E87).
- **Tool calls:** the tokens a call's grammar forces are drafted; four requests
  on EXL3 4 bpw with `DFly2-B6` decode 18 to 63% faster (E81, E82).
- **New conversations** reuse a checkpoint after the system prompt: the second
  one's first token arrives in 0.51 s instead of 1.59 s (E80).
- **Drafting:** attention within the drafted block is causal, as in vLLM, and
  slightly more drafts are accepted (E82).
- **Decoding:** one-token passes read weights ahead while memory is idle: 3%
  less time per token on Hy4.1 `Q4_K_M`, 1 to 2% on EXL3 4 bpw (E86).
- **Screened LM head** for BF16 heads (the AngelSlim GGUFs): greedy and sampled
  decoding is about 5% faster without a drafter and 2 to 5% with DFly2.1, for
  116 MB more memory, also with `top_k`, `top_p` and `min_p` (E88). Greedy
  replies are unchanged; a fixed seed stays repeatable but gives another reply
  than before. `HY4_HEAD_SCREEN=0` restores the full head and its seeded
  replies (E87).
- **DFly2.1 drafting:** drafts take 27% less time (6.75 to 4.93 ms), from one
  pass over the LM head's frequent rows per round, `Q4_K` gate and output
  projections (121 MiB less memory) and faster `Q8_0` products; decoding is
  2.5% faster over tool calls, code and long contexts (E99, E101, E102).
- **Copying numbered files:** prompt lookup ignores the line numbers of
  `cat -n` and file-read tools: 5% faster on an edit of a numbered file (E104).
- **Prefill:** `pp2048` and `pp4096` are 1.5% faster on GGUF models (E95), and
  the dense products of 33- to 64-token tails run 3 to 4 times faster (E83).
- **Tokenizer:** non-ASCII symbols, digits and marks split as in Tencent's
  `tokenizer.json`.
- **Fixed:** tokens a grammar forces are kept when drafting is skipped or
  capped.
- **Fixed:** the first image in a conversation no longer prefills earlier
  replies again when their text tokenizes differently from the tokens the model
  generated. A 38,763-token coding session had prefilled 34,202 tokens (42 s)
  at its first screenshot.
- **Known limitation:** on EXL3 with `DFly2-B6`, 3 or more simultaneous users can
  be slower than without a drafter (4 users on prose: 33.5 instead of 61.4
  tok/s), because passes longer than 8 tokens are slow. Earlier releases have
  the same limit; one and two users are not affected.
- **Documentation:** one benchmark card per model, with the settings Gufo's
  registry asks for; the README lists the tested builds and drafters.

## 0.5.0 (2026-12-10)

Built on upstream Gufo `4d83997a` (API 0.3.84); needs extension API 0.3.43 or
later. No extension code changes: the upstream changes since `616aafff` reach
Hy4 through a rebuild.

- **Serving:** the shortest remaining prompt prefills first, with aging, so
  prompts arriving together no longer share one late first token. `/health`
  answers while every connection is busy, CORS preflights pass, and requests
  with a missing or empty `model` go to Hy4.
- **Tool calls and reasoning:** call markup split across stream pieces is held
  until complete, and closed thinking blocks no longer count against the
  reasoning budget.
- **Prompt cache and memory:** image cache identity matches at a live
  frontier's reused length, state page reclaim waits for evicted pages to be
  read back, and `--cache-ram-reserve-bytes` leaves a fixed RAM reserve. The
  text cache identity now includes the GPU architecture, so existing disk
  prefix caches are not reused after the update.
- **Toolchain:** development builds need Rust 1.89 or later.

## 0.4.0 (2026-12-06)

Built on upstream Gufo `616aafff`; needs extension API 0.3.43 or later.

- **EXL3 safetensors checkpoints:** native `K=2..8` trellis loader and `gfx1151`
  GEMV/WMMA-GEMM kernels with disk-backed EXL3 Engram rows, fused decode SwiGLU,
  verify-pass expert deduplication, overlapped shared-expert prefill, and FP32
  GEMM prompt passes for binary16 routers and projections. On `sc_4.00bpw`
  (76.12 GiB resident), AR decode reaches 20.4 tok/s and `pp2048` 842 tok/s.
- **AngelSlim `DFly2-B6` drafter:** auto-detected 3-layer MoE drafter with
  attentive correction, quantized on GPU to 2.0 GiB resident, with adaptive
  draft length up to 5 tokens.
- **bartowski imatrix GGUFs (`Q4_K_M`, `Q4_K_L`, etc.):** native `Q5_K` GEMV,
  FP16 WMMA and MMQ kernels, fused mixed-type routed experts (`Q4_K` gate +
  `Q6_K` up) for decode, verify and prefill, and `Q5_0` disk-backed Engram and
  single-launch `grid.z` indexer compressor kernels. On `Q4_K_L` (98.68 GiB
  resident), `--passcheck 4/8` is bit-exact (0.0000 max logit diff), AR decode
  reaches 18.81 tok/s, and `pp2048` 911.0 tok/s.
- **Shared FP8 Engram workflow:** added standalone `tools/engram_split.py`
  (adapted from `ds41-gufo-extension`) to re-label a reflink copy of the full
  FP8 Engram shard (`--shard 2 --of 5`) for bartowski builds, lowering
  perplexity across all four tested corpora (WikiText-2 48.47 → 47.29, Gufo
  docs 15.63 → 14.50).

## 0.3.1 (2026-11-25)

Built on upstream Gufo `abebd1c0`; needs extension API 0.3.43 or later.

- The vendored MMQ layer keeps only what the engine calls:
  `hy4_mmq_dense_typed` and the `hy4_mmq_moe_vec*_typed` matvecs, for Q8_0,
  Q4_K and Q6_K, the only quantized types in the Xylolabs and AngelSlim GGUFs.
  DS4.1's other entry points, its routed-expert tiling, the `mmid` grouping,
  the fused DS4 prefill path with its D2R stubs, and the tiles for the V4.1
  weight types are removed (about 1,970 lines). Logits are unchanged:
  `--kl-decode` gives KL `0.05142 ± 0.00649`, 94.46% same top, clamped PPL
  `14.6885` as in 0.3.0, and `--passcheck 8`, `--batchcheck 6` and
  `--chunkcheck 800` stay bit-exact. A GGUF with other quantized types (Q5_K,
  IQ types) was not served before and is now refused at the MMQ layer too.

## 0.3.0 (2026-11-25)

Built on upstream Gufo `abebd1c0`; needs extension API 0.3.43 or later.

- Decode, speculative decoding, prefill and vision optimizations on `gfx1151`
  ([E63](docs/EXPERIMENTS.md#e63-shape-aware-gemv-slices-and-16-mib-split-scratch-2026-11-25)
  to
  [E79](docs/EXPERIMENTS.md#e79-slot-aware-dfly2-stopping-and-adaptive-cooldown-2026-11-25)):
  - **DFly2 drafting & verify:** quantized DFly2's LM head copy and FFN/fusion/correction
    weights to Q4_K (load-time GPU quantization, 849 MiB resident), fused drafter attention
    (`hy4_dfly_attention`), added narrow-N FP16 WMMA for multi-session draft batches,
    compacted active rows in `DraftBatch`'s slot head loop, shared the 16-row verify
    budget dynamically across concurrent sessions, and optimized grouped routed-expert
    GEMV with on-device plans, SGPR base offsets and task-major dispatch. Draft latency
    drops 28–33% (single-user 7.51 → 5.38 ms on short prompts, 12.06 → 8.63 ms on 3.7K;
    four-user 14.91 → 9.85 ms). Slot-aware stopping (`HY4_DFLY_MIN_ACCEPT_FIRST`, default
    `0.30` at 1–2 users, `0.45` on later slots and wider batches) and per-session adaptive
    cooldown (`HY4_DFLY_ADAPTIVE`) cut wasted zero-draft trunk passes; end-to-end DFly2
    throughput rises +8.7% to +11.7% single-user (26.5 tok/s at 400 tokens, 32.8 tok/s at
    3.7K) and +16.3% to +34.7% at four concurrent users (70.2 tok/s). DFly2 automatically
    yields to plain AR above five concurrent sessions (`HY4_DFLY_MAX_CONCURRENCY`),
    keeping prompt-lookup copies active at all widths.
  - **GPU sampling & decode fusions:** batched device argmax (`hy4_argmax_rows`) and
    device softmax/masked-greedy sampling (`hy4_sample_row`) keep decode logits on the GPU
    unless host access is required, with cached grammar bitmasks; five fused decode/drafter
    kernels and pinned per-pass host metadata cut launch and H2D overhead; decode attention
    partial splits and scratch are halved.
  - **Prefill:** fused hyper-connection apply with binary16 RMS norm in registers
    (`hy4_hc_post_pre_norm`), switched `shexp_down`/`ffn_down`/`routed_up` to FP16
    activations via `hy4_swiglu_half`/`hy4_sum_slots_half` and fused `hy4_add_rms_norm`,
    added 64-query `MlaPrefill64`, moved routed-expert planning onto the GPU (removing 41
    per-layer syncs), coalesced routed down-projection stores, and added cross-chunk
    Engram lookahead. Warm `pp3712` rises from ~920 to 944–950 tok/s (3.91–3.93 s),
    bit-exact.
  - **Serving & vision:** bumped Gufo pin to `abebd1c0` for SDMA copy-engine prompt-cache
    restores beside decode and demand-mapped `mem::SessionState` KV/pool regions; vision
    attention shares K/V tiles in LDS (4× fewer global K/V reads) and folds zero-padding
    into `AttnPack` (removing 81 `hipMemsetAsync` calls per image).
  - **Correctness unchanged:** `--passcheck 8`, `--chunkcheck`, and `--batchcheck 6` stay
    bit-exact (`0.0000` max logit diff), and `--kl-decode` matches baseline identically
    (KL `0.05142 ± 0.00649`, 94.46% same top, clamped PPL `14.6885`).
- The AngelSlim Q4_K_M trunk now serves chat, reasoning, tool calls and vision
  correctly. Its 24 suffixed special tokens share the same token IDs as
  Xylolabs and Tencent's public checkpoint (`120000`–`120124`) but carry the
  internal `:6124c78e` suffix instead of `:opensource`; `Tokenizer::Load` now
  detects the checkpoint's suffix from `<｜hy_start…｜>`, canonicalizes those
  24 special tokens to `:opensource`, and rejects vocabularies missing required
  framing, reasoning or tool control tokens. `hy4_tokenize_probe` loads with
  raw spellings so it stays byte-identical to `llama-tokenize`.

## 0.2.1 (2026-11-23)

Built on upstream Gufo `0a473ebf`; needs extension API 0.3.29 or later.

- The AngelSlim Q4_K_M trunk loads. Its `block_count` counts a `nextn` draft
  layer after the 42 backbone layers, and its per-layer arrays describe the
  backbone alone or the draft layer too; the engine ran `block_count` layers
  and refused the file with "per-layer metadata does not match block_count".
  It now loads the 42 layers it runs and leaves the draft layer's 6.97 GiB of
  BF16 weights on disk, since DFly2 comes from Tencent's own checkpoint. The
  trunk's LM head is BF16 where the Xylolabs trunk holds it F16: the drafts
  quantize either to Q8_0, so speculative decoding keeps its halved head and
  its rare-token row table. The Xylolabs trunk is unchanged, 42 blocks and no
  draft layer, and loads as before. A `swiglu_clamp_exp` array of the wrong
  length is refused instead of silently disabling the clamp on the layers it
  missed.
- Control-token spellings in request text stay text. Message content,
  reasoning, tool definitions, call names and arguments, and tool results
  used to turn `</think:opensource>`, `<｜hy_end:opensource｜>` and the other
  control spellings into control tokens, so a reply that leaked a tag, or a
  file or page a tool returned, could close a turn or a reasoning block in
  the next prompt. Prompts without such spellings tokenize as before, so
  cached prompts stay valid.
- Each request tokenizes its prompt once, not twice: the renderer reports the
  prefix a following user turn keeps, as Gufo's Qwen renderer does, instead of
  tokenizing that turn's prompt too. Preparing a 72K-token conversation takes
  15.7 ms instead of 31.5 ms (848K tokens: 144 instead of 288 ms), with the
  same tokens and cache prefix, and an image request decodes its images once.
- Images encode 1.8 to 2.7 times faster: the vision tower's GEMMs run on
  hipBLASLt (28 to 39 TFLOPS instead of 6) with the bias and residual adds
  fused into them. A 2048² image's first token takes 7.5 s instead of 9.6 s,
  a 1080p one 3.3 s instead of 4.9 s. Vision is now checked against Tencent's
  Transformers implementation (`tools/oracle/vision_reference.py`).
- A conversation's earlier images are prepared once: decoded, resized and
  hashed images stay in a 256 MiB cache keyed on their bytes, so each later
  turn no longer decodes them again (20 to 170 ms per image per turn). With
  ten images in the history (eight 1080p, two 12 MP photos) a follow-up turn
  takes 0.33 s instead of 0.94 s. Prompts with images get a new cache
  identity once, so their saved prompt caches are not reused.

## 0.2.0 (2026-11-21)

Built on upstream Gufo `0a473ebf`; needs extension API 0.3.29 or later.

- Decode 15% faster: one user 16.4 → 18.8 tok/s at every depth up to 32K,
  24 to 28 tok/s with DFly2 on mixed text, and eight users 68 → 85 tok/s in
  all. Prefill is unchanged, and verify passes still compute what one-token
  decoding does, so DFly2 and concurrent replies are identical to plain
  decoding
  ([E52](docs/EXPERIMENTS.md#e52-bf16-router-weights-2026-11-21) to
  [E59](docs/EXPERIMENTS.md#e59-grouped-q8_0-decode-rows-read-as-whole-blocks-2026-11-21)):
  - the routers are read as BF16, which holds their values exactly;
  - the decode projections and routed experts read FP32 activations instead
    of quantizing their inputs, the experts in two launches per layer, and a
    verify pass reads each routed expert once;
  - the hyper-connection boundaries, norms, ropes, the attention gate and
    the residual adds take fewer launches (2,480 → 1,458 per token).
- Greedy replies differ from 0.1.0 after a few dozen tokens: the decode sums
  run in another order. Against an exact FP32 reference on the same weights,
  the decoding passes score KL 0.051 (llama.cpp 0.083); see
  [QUALITY.md](docs/QUALITY.md#text-kl-against-exact-arithmetic-2026-11-21).
- `tools/oracle/reference.py` runs Tencent's Transformers implementation in
  FP32 over the GGUF's weights and writes a KL base file; `hy4_eval_probe`
  gains `--kl-decode` and `--hidden`.

## 0.1.0 (2026-11-20)

First release. Built on upstream Gufo `0a473ebf` (0.35.0 and later commits);
needs extension API 0.3.29 or later.

- Serve Tencent's Hy4 Flash (`hy_v4_flash`) from the Xylolabs Q4_K_M GGUF:
  chat, reasoning effort, tool calls and the prompt cache (RAM and disk). The
  prompt matches the GGUF's chat template, which leaves out tools marked
  `defer_loading`.
- Draft with Tencent's DFly2 (`--dfly-model`), with the draft length chosen
  by its confidence head ([E2](docs/EXPERIMENTS.md#e2-draft-length-from-the-confidence-head-2026-11-19));
  replies are identical to plain decoding ([E3](docs/EXPERIMENTS.md#e3-exact-verify-passes-2026-11-19)).
- Accept image input through the `mmproj` vision tower (`--mmproj`, or a
  single `mmproj*.gguf` beside the model), with M-RoPE image positions
  ([E4](docs/EXPERIMENTS.md#e4-fused-binary16-attention-in-the-vision-tower-2026-11-19),
  [E5](docs/EXPERIMENTS.md#e5-binary16-gemm-operands-in-the-vision-tower-2026-11-19)).
- Prefill 23% faster (206 → 253 tok/s on 3,712 tokens) with fused
  matrix-core attention, and closer to llama.cpp (KL 0.096 → 0.081)
  ([E7](docs/EXPERIMENTS.md#e7-fused-matrix-core-prefill-attention-2026-11-19)).
- Prefill in 2,048-token passes: 360 tok/s on 3,712 tokens, and the first
  token of a 2048² image in 17.6 s instead of 25.3 s. Prompt-cache snapshots
  keep only the ring rows a continuation reads (about 35 MB instead of 56 MB);
  older disk caches are not reused
  ([E8](docs/EXPERIMENTS.md#e8-wider-prefill-passes-snapshots-of-live-ring-rows-2026-11-19)).
- Prefill 44% faster again (360 → 517 tok/s on 3,712 tokens). The prefill
  attention stages each key tile once for 32 heads, from keys converted to
  binary16 once per pass, and runs its softmax on every thread; the query
  absorption runs on the matrix cores with exact weights; the
  hyper-connection mix reads its weights once per 8 tokens; paired
  projections quantize their input once; and each routed expert gets a tile
  width for its bucket
  ([E10](docs/EXPERIMENTS.md#e10-prefill-attention-32-heads-per-block-2026-11-19),
  [E11](docs/EXPERIMENTS.md#e11-matrix-core-query-absorption-2026-11-19),
  [E12](docs/EXPERIMENTS.md#e12-hyper-connection-mixing-8-tokens-per-block-2026-11-19),
  [E13](docs/EXPERIMENTS.md#e13-one-input-quantization-for-paired-projections-2026-11-19),
  [E14](docs/EXPERIMENTS.md#e14-prefill-attention-softmax-on-every-thread-2026-11-19),
  [E15](docs/EXPERIMENTS.md#e15-prefill-attention-keys-as-binary16-once-per-pass-2026-11-20),
  [E16](docs/EXPERIMENTS.md#e16-routed-expert-tile-width-per-expert-2026-11-20)).
- Prefill 29% faster again (517 → 665 tok/s on 3,712 tokens): the quantized
  projections and routed experts run on FP16 matrix-core kernels instead of
  the vendored MMQ, and a prompt prefilled in different passes now gives the
  same results, except for passes of 8 or fewer tokens
  ([E17](docs/EXPERIMENTS.md#e17-fp16-matrix-core-projections-and-routed-experts-instead-of-mmq-2026-11-20)).
- A prompt gives the same results however it is cut into passes, so a reply
  after a prompt-cache restore matches the reply to the same prompt served
  cold; short prompt passes are faster
  ([E18](docs/EXPERIMENTS.md#e18-prompt-passes-on-the-batched-kernels-at-any-size-2026-11-20)).
- Prefill about 800 tok/s on 3,712 tokens: the attention's output and its
  gated values pass between kernels in binary16, and the router runs on its
  own FP32 GEMM
  ([E19](docs/EXPERIMENTS.md#e19-prefill-attention-output-in-binary16-2026-11-20),
  [E20](docs/EXPERIMENTS.md#e20-fp32-gemm-for-the-router-instead-of-hipblas-2026-11-20),
  [E21](docs/EXPERIMENTS.md#e21-attention-gate-applied-in-the-value-projections-stores-binary16-input-to-wo-2026-11-20)),
  each hyper-connection post-mix runs inside the next pre-mix
  ([E23](docs/EXPERIMENTS.md#e23-hyper-connection-post-mix-folded-into-the-next-pre-mix-2026-11-20)),
  the projections read their normed inputs and the expert latent in
  binary16
  ([E24](docs/EXPERIMENTS.md#e24-binary16-activations-for-the-fp16-projections-normed-inputs-and-the-expert-latent-2026-11-20)),
  and the sparse attention's indexer scores take a thread per group
  ([E25](docs/EXPERIMENTS.md#e25-indexer-scores-with-a-thread-per-group-2026-11-20)).
- Decode no longer slows with the context in the sparse layers' top-k
  selection: 13.75 → 15.18 tok/s after a 3,712-token prompt, about 33 ms per
  token less at 32K
  ([E26](docs/EXPERIMENTS.md#e26-kpool-selection-by-radix-select-and-sort-2026-11-20)).
- DFly2 decoding 6-15% faster: a verify pass runs its routed experts in one
  launch with the tokens that share an expert back to back, with the same
  results as one-token decoding
  ([E27](docs/EXPERIMENTS.md#e27-verify-passes-routed-experts-in-one-launch-slots-ordered-by-expert-2026-11-20)).
- DFly2 decoding a further 3-6% faster: a verify pass's float and grouped
  GEMVs compute four rows per warp, with the same results as one-token
  decoding
  ([E28](docs/EXPERIMENTS.md#e28-verify-passes-four-rows-per-warp-in-the-float-and-grouped-gemvs-2026-11-20)).
- Decode no longer slows with the context in the sparse and sliding-window
  layers: attention reads only each token's own keys in one fused kernel,
  15.3 → 16.2 tok/s after a 3,712-token prompt and 13.2 → 16.1 after 14,849
  tokens; with DFly2, 15% faster after a 4,192-token prompt
  ([E29](docs/EXPERIMENTS.md#e29-fused-decode-attention-over-each-tokens-own-keys-2026-11-20)).
- The KV cache is binary16: about half the session memory per token, so the
  model's full 1,048,576-token context fits beside DFly2 and vision. Prefill
  results are unchanged; prompt-cache entries from earlier builds are not
  reused
  ([E30](docs/EXPERIMENTS.md#e30-binary16-kv-cache-2026-11-20)).
- DFly2 drafts through a Q8_0 copy of the LM head and stops before scoring
  a slot its confidence head rejects: decoding with DFly2 7% faster, greedy
  and sampled (24.3 → 26.0 and 23.6 → 25.3 tok/s), with the same replies
  ([E31](docs/EXPERIMENTS.md#e31-dfly2-drafts-through-a-q8_0-copy-of-the-lm-head-2026-11-20)).
- Copy repeated context into the verify pass (prompt lookup), with or
  without DFly2: rewriting a file decodes 16% faster with DFly2 and 2.5
  times faster without it, with the same replies
  ([E33](docs/EXPERIMENTS.md#e33-prompt-lookup-2026-11-20)); greedy requests
  verify up to 15 copied tokens per pass
  ([E34](docs/EXPERIMENTS.md#e34-16-token-verify-passes-for-copies-2026-11-20)).
- Prompt-cache checkpoints are captured inside a prefill pass instead of
  ending it, and Engram rows are read directly from the drive while the
  layers run: served prefill of new prompts 32-37% faster (653-694 → 890-910
  tok/s)
  ([E45](docs/EXPERIMENTS.md#e45-cache-checkpoints-inside-a-prefill-pass-2026-11-20),
  [E46](docs/EXPERIMENTS.md#e46-engram-rows-read-directly-beside-the-layers-2026-11-20)).
- The server holds 5.6 GiB less device memory outside long prefills: the
  prompt scratch's wide rows are mapped only while a prompt needs them
  ([E51](docs/EXPERIMENTS.md#e51-wide-prompt-scratch-rows-mapped-only-for-wide-passes-2026-11-20)).
- The server holds 3.7 GiB less device memory: the prompt scratch keeps
  logits for 16 rows instead of 8,192
  ([E50](docs/EXPERIMENTS.md#e50-prompt-scratch-logits-for-16-rows-2026-11-20)).
- DFly2 drafts for concurrent requests in one drafter pass: four coding-agent
  sessions finish in 420 s instead of 465 s, with the same replies
  ([E49](docs/EXPERIMENTS.md#e49-several-sessions-drafts-in-one-drafter-pass-2026-11-20)).
- Concurrent requests decode together in one pass: four requests generate
  39 tokens per second in all (16.5 before), 35 with DFly2 (17.6), with the
  same replies; a single request is unchanged
  ([E48](docs/EXPERIMENTS.md#e48-several-sessions-decoding-in-one-pass-2026-11-20)).
- Other sessions keep decoding while a prompt prefills, between its layer
  groups
  ([E47](docs/EXPERIMENTS.md#e47-decode-rounds-between-a-prompt-passs-layer-groups-2026-11-20)).
- Prefill evaluates 8,192 tokens per pass when the context is at most 256K
  tokens: 3% faster on prompts over 4,096 tokens
  ([E43](docs/EXPERIMENTS.md#e43-8192-token-prefill-passes-for-contexts-up-to-256k-2026-11-20)).
- Faster prefill attention: 3-4% faster prefill (919 tok/s on 3,712 tokens)
  ([E41](docs/EXPERIMENTS.md#e41-prefill-attention-staging-loads-in-flight-together-paired-value-reads-2026-11-20)).
- Prefill evaluates 4,096 tokens per pass: 7% faster on 3.7K to 16K-token
  prompts (827 → 888 tok/s on 3,712 tokens)
  ([E37](docs/EXPERIMENTS.md#e37-4096-token-prefill-passes-2026-11-20)).
- A prompt longer than 2,048 tokens gives the same reply after a
  prompt-cache restore as served cold, wherever the restore splits it
  ([E36](docs/EXPERIMENTS.md#e36-prefill-attention-below-position-2048-independent-of-the-pass-2026-11-20)).
- DFly2 drafts score the LM head's 65,536 most frequent rows and the rows of
  the request's own tokens: decoding with DFly2 1.3% faster on chat prompts
  and 1.6% on an agent session, with the same replies
  ([E35](docs/EXPERIMENTS.md#e35-a-smaller-draft-head-the-frequent-rows-and-the-requests-own-2026-11-20)).
