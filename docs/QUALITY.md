# Quality

Evidence that the engine computes what the reference computes, on the
Xylolabs Q4_K_M GGUF. How each gate was chosen is in
[PLAN.md](PLAN.md#correctness-oracle).

## Text: KL against llama.cpp (2026-11-19)

Reference: llama.cpp PR #32517 (`cf70454a6`) on the same GGUF,
`llama-perplexity -c 4096 --chunks 2 --kl-divergence-base`. Two 4,096-token
chunks of Gufo documentation, scored on their second halves (positions 2,048
to 4,095, where the sparse layers' indexer selects pools).

| run | mean KL | same top token | PPL |
| --- | --- | --- | --- |
| llama.cpp, F32 cache against its F16 cache (noise floor) | 0.070 | 92.0% | 14.930 |
| this engine (`hy4_eval_probe --kl`), first build | 0.096 ± 0.010 | 91.4% | 15.031 |
| this engine after E17 (FP16 matrix-core projections) | 0.083 ± 0.008 | 92.1% | 15.388 |
| this engine after E19 (binary16 attention output) | 0.083 ± 0.009 | 91.6% | 14.978 |

llama.cpp's own PPL on the base run is 14.466. The model is chaotic under
rounding past 2,048 tokens (near-tied pool and expert choices), so single
positions and greedy identity are not gates there. Short prompts match
llama.cpp greedy token for token.

## Text: KL against exact arithmetic (2026-11-21)

`tools/oracle/reference.py` runs Tencent's Transformers implementation
(huggingface/transformers PR #50903 at `b865850d`) in FP32 on the CPU over
the same GGUF's dequantized weights, and writes a KL base file over the same
two chunks. Against it the differences are the arithmetic alone:
quantization is common to all rows. `--kl` scores the prompt passes,
`--kl-decode` the scored half as one-token decoding passes.

| run | mean KL | same top token | PPL |
| --- | --- | --- | --- |
| exact reference | — | — | 14.491 |
| llama.cpp, F16 cache | 0.083 ± 0.008 | 91.7% | 14.466 |
| this engine, prompt passes | 0.054 ± 0.006 | 94.2% | 14.682 |
| this engine, decoding passes | 0.051 ± 0.006 | 94.6% | 14.676 |

All PPLs here count a token below the row's maximum minus 16 as that bound,
as the base files record it. The probe prints its PPL both ways: unclamped,
the engine's rows read 15.12 and 15.07. That gap is how the engine rows above
came to read about 4% above llama.cpp. On a 3,072-token prefix scored with
full logits on both sides, the engine's next-token NLL is within 0.004 ±
0.013 of the reference's in every 1,024-token range, and its entropy matches.
Per-layer hyper-connection states (`hy4_eval_probe --hidden`, `reference.py
--hidden`) drift smoothly with depth, to about 10% relative at the last
layer, with no step at the sparse layers' selection past 2,048 tokens.

## Speculative decoding: exact

With DFly2 (decision 17), a verify pass computes the logits one-token
decoding would: `hy4_eval_probe --passcheck N` gives 0 difference at N = 2 to
8, on short and 2,700-token contexts. Greedy replies with and without the
drafter are identical (three prompts, ABBA arms), and draft counts match
between drafter arms.

## EXL3 checkpoints (2026-11-28)

No reference runs EXL3 weights, so the checks cover what the format adds.
`hy4flash.exl3_ops` checks each EXL3 kernel against the host decoder
(`exl3/reference.cpp`); everything after the matrix products is the code the
rows above check. On `sc_4.00bpw`:

| check | result |
| --- | --- |
| verify passes (`--passcheck N`), N = 2 to 8, 400- to 3,712-token contexts | 0 difference, with the expert deduplication of verify passes |
| KL against the llama.cpp `Q4_K_M` base above | 0.144 ± 0.011, same top 88.3% (this engine on `Q4_K_M`: 0.084) |

The KL row measures how far apart two 4-bit quantizations of the same model
are, not an error: a misread tensor shows up as a large KL and a broken reply,
not a few hundredths. Quality itself is the perplexity in
[BENCHMARKS.md](BENCHMARKS.md#exl3-sc_400bpw-and-dfly2-b6): 18.74 against
`Q4_K_M`'s 19.20. The DFly2-B6 drafter changes only how many drafts are
accepted, never the reply: on the same prompts it accepts 76% of drafts on
code and 100% on copying, as on `Q4_K_M`.

## bartowski imatrix GGUF (`Q4_K_L`, 2026-12-06)

[bartowski/Hy4-flash-GGUF](https://huggingface.co/bartowski/Hy4-flash-GGUF)
`Q4_K_L` (98.68 GiB resident, 5 shards) mixes `Q4_K` gate with `Q6_K` up on 20
of 41 MoE layers, uses `Q5_K` on `blk.11..13.ffn_down_exps`, `Q8_0` on all
attention projections and the LM head, and `Q5_0` on the 24 `128×128` indexer
compressor matrices and the disk-backed Engram table (`per_layer_token_embd`).

| check | result |
| --- | --- |
| `hy4flash.kernels` double-precision GPU reference (`Q5_0` Engram & indexer, `Q5_K` GEMV/WMMA, fused mixed `Q4_K`+`Q6_K` decode & prefill) | passed |
| verify passes (`--passcheck 4` and `--passcheck 8`, 400-token context) | 0.0000 max logit diff across all 42 layers |
| KL against the llama.cpp Xylolabs `Q4_K_M` base (`base_f16.kld`) | 0.1105 ± 0.0079, same top 88.91% (`Q5_0` Engram); 0.1135 ± 0.0092, same top 89.99% (FP8 Engram) |

### Three-way perplexity comparison (`hy4_eval_probe`, 36,846 scored tokens)

Measured on the same build across four corpora (all scored with `--ppl 4096` on
the second half of each 4,096-token chunk, or `--kl` on `base_f16.kld`; lower is
better). The rightmost column swaps only bartowski's `Q5_0` Engram shard (40.6
GiB) for the native `FP8` Engram shard from Xylolabs (63.4 GiB, zero extra RAM;
see `tools/engram_split.py`):

| Corpus | Scored tokens | EXL3 `sc_4.00bpw` (76.1 GiB) | Xylolabs `Q4_K_M` (91.1 GiB) | bartowski `Q4_K_L` (`Q5_0` Engram, 98.7 GiB) | bartowski `Q4_K_L` (FP8 Engram, 98.7 GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText-2 test (`8 × 4096`) | 16,376 | 47.677 | 48.159 | 48.466 | **47.293** |
| Gufo docs (`base_f16.kld`, unclamped / clamped) | 4,094 | 15.971 / 15.439 | 15.117 / 14.682 | 15.631 / 15.119 | **14.502 / 14.060** |
| Engineering notes (`docs/EXPERIMENTS.md`, `4 × 4096`) | 8,188 | **35.248** | 38.416 | 36.260 | 35.803 |
| C++/HIP code (`runtime/hy4_forward.cpp`, `4 × 4096`) | 8,188 | **3.142** | 3.219 | 3.315 | 3.222 |

Quantizing the 63B-parameter Engram table to `Q5_0` costs 1.3–7.2% perplexity
across all four corpora. Restoring the full `FP8` Engram shard makes bartowski
`Q4_K_L` beat Xylolabs `Q4_K_M` on every prose/documentation corpus (and match
it on code) and beat EXL3 `sc_4.00bpw` on WikiText-2 and Gufo docs, while EXL3
remains best on engineering notes and C++ code at 22.6 GiB less resident RAM.

## Vision

The reference is Tencent's Transformers implementation (PR #50903, the
branch `tools/oracle/reference.py` runs): `HYV4VLImageProcessorPil`, which
resizes with PIL's bicubic as Tencent's original code does, and
`HYV4VLVisionModel`, which `HYV4Flash` builds its tower from, run in float64
on the CPU with the mmproj GGUF's weights and the checkpoint's
`processor_config.json` (mean and std 0.5, 4,096 to 4,194,304 pixels).
`tools/oracle/vision_reference.py` writes its rows and the processed image;
`hy4_vision_probe` encodes that image, or any image file preprocessed as
prompts are.

| check | result |
| --- | --- |
| tower, same pixels: 128×96 (48 patches), 352×320 (440) | relative RMS 1.2e-3, 1.5e-3 |
| tower, same pixels: 12 images of 48 to 160 patches | geometric mean 6.5e-4 |
| resize: 1080p and 12 MP JPEG, 1024² PNG, 1000×700, 50×40 (upscaled) | same sizes; 99.7 to 100% of pixels equal, the rest off by 1 |
| image file to rows: 1000×700 (2,816 patches), 50×40 | 2.4e-3, 6.2e-4 (min cosine 0.99994) |

The float64 transcription that was the gate before agrees with Transformers
to 1e-7. Above a few thousand patches the float64 tower is too large to run,
so the 2048² owl logo is compared with the FP32 GPU tower of E4: 1.2e-3, min
cosine 0.99998. The weights come from the GGUF, so this checks the engine,
not the conversion.

End to end, the 2048² owl logo is described correctly at full size and at
`detail: low`, two shapes are placed in the right quadrants, and llama.cpp's
matmul diagram (2875×1500) was transcribed exactly, axis labels included. The
image positions (M-RoPE) and Engram treatment follow decision 19; their only
check is these answers.

## Reproducibility

Greedy replies are reproducible for the same request history, and the release
(`nix build`) and development builds give byte-identical replies. They are
not invariant to the history: a prompt-cache restore moves the prefill pass
boundaries. Since
[E18](EXPERIMENTS.md#e18-prompt-passes-on-the-batched-kernels-at-any-size-2026-11-20)
a prompt gives identical logits however it is split into passes
(`--chunkcheck` at tails of 800 down to 1 token, and since
[E36](EXPERIMENTS.md#e36-prefill-attention-below-position-2048-independent-of-the-pass-2026-11-20)
at splits below 2,048 in longer prompts), so a reply after a restore matches
the same request served cold. Before E17 every split changed results
from the first layer on (KL 0.006, 2% of greedy tokens flipped;
[E6](EXPERIMENTS.md#e6-prefill-results-against-the-pass-split-2026-11-19)).

## Functional suites

Gufo's suites at the pin (`0a473ebf`) against `gufo serve` of this build,
with DFly2 and the vision sidecar:

| suite | result |
| --- | --- |
| `conversation`, `long-context`, `reasoning-budget` | passed |
| `cache` | passed (since E18; before it, `legacy-tool-cancel-disk` `content-preserve1-sampled0` failed: a greedy near tie after a restore re-prefilled in other pass shapes) |
| `tools` | passed but the 12-token `auto-tools` limit (Hy4's tags are single tokens) |
| `image-inputs` | passed |
| `batch`, `prefill-scheduling` | passed (2026-11-20, after E48-E51) |
| `tool-images` | passed but `tool_images_two_calls`: the model answers `red, blue` to "separated by a comma and no spaces" |

Release 0.3.0 (2026-11-25), installed as a module with
`gufo extension install` into Gufo `abebd1c0`'s SDK build, DFly2, the vision
sidecar and `--context 32768`: `conversation`, `long-context`, `cache` (disk
restart included), `reasoning-budget`, `image-inputs`, `batch`,
`prefill-scheduling` and `tool-images` passed. In `tools`, `native-tools`
passed and `auto-tools` stopped at the 12-token limit case above, which ends
its run. 0.3.1 removes only code the engine never calls and gives the same
logits, so these results hold for it.

Release 0.1.0 (2026-11-20), the `nix build` of this extension at Gufo
`0a473ebf`, `--context 32768`: `conversation`, `long-context`, `cache`,
`reasoning-budget`, `image-inputs`, `batch` and `prefill-scheduling` passed;
`tools` and `tool-images` passed but the two cases above.

After the prefill kernel work (E10-E16, 2026-11-20) and again after E17,
`conversation`, `long-context` and `cache` gave the same results: all passed
but the same `legacy-tool-cancel-disk` case. After E18 and E19 every case of
the three suites passes.

The harness marks drafter runs failed in its measurements ("AR request
executed speculative drafts"): it knows only Gufo's own speculative backends.
