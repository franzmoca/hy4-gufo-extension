# Benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Xylolabs `Q4_K_M` GGUF
target, Tencent DFly2 drafter. HTTP, greedy, thinking off. Gufo `0a473ebf`
with this extension at `22d0e06` (November 21, 2026); llama.cpp PR #32517
(`cf70454a6`), which has no DFly2, so its DFly2 columns are its plain
decoding. Positive gain favors Gufo.

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.
llama.cpp was measured at depths 0, 8,192 and 32,768 only.

<!-- bench:single-ar -->
| Hy4 Flash Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 872.20 | 295.76 | +194.9% | 18.83 | 15.05 | +25.1% |
| 4,096 | 825.72 | — | — | 18.86 | — | — |
| 8,192 | 816.56 | 225.91 | +261.5% | 18.81 | 15.11 | +24.5% |
| 16,384 | 796.51 | — | — | 18.75 | — | — |
| 32,768 | 761.97 | 134.15 | +468.0% | 18.60 | 14.16 | +31.4% |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DFly2

The repetitive column asks the model to copy the new turn's passage verbatim
(the harness's `copy` task). The earlier "repeat the passage above" prompt is
ambiguous behind a cached turn: at depth 4,096 the model stopped at EOS before
128 tokens. The multi-user table below keeps that prompt, which completes.

<!-- bench:single-dfly -->
| Hy4 Flash Q4 DFly2<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 870.17 | 24.19 | 15.05 | +60.7% | 67.86 | 15.05 | +350.9% |
| 4,096 | 829.06 | 28.00 | — | — | 61.59 | — | — |
| 8,192 | 821.18 | 24.59 | 15.11 | +62.7% | 67.46 | 15.11 | +346.5% |
| 16,384 | 798.23 | 23.90 | — | — | 68.08 | — | — |
| 32,768 | 761.78 | 24.22 | 14.16 | +71.0% | 65.33 | 14.16 | +361.4% |
<!-- /bench -->

![Single user, DFly2](artifacts/charts/single-dfly.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
All sessions prefilled before timed decoding; throughput sums the requests'
decode rates. Gufo decodes the sessions together in one pass
([E48](EXPERIMENTS.md#e48-several-sessions-decoding-in-one-pass-2026-11-20)),
with every reply identical to the single-user one.

<!-- bench:multi-ar -->
| Hy4 Flash Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 18.84 | 15.70 | +20.0% |
| 2 | 33.89 | 27.53 | +23.1% |
| 4 | 56.81 | 42.76 | +32.9% |
| 8 | 85.39 | 65.22 | +30.9% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DFly2

As above, mixed and repetitive prompts. The sessions share one drafter pass
([E49](EXPERIMENTS.md#e49-several-sessions-drafts-in-one-drafter-pass-2026-11-20))
and one verify pass of at most 16 rows, so each of n sessions proposes at most
16/n − 1 drafts: from eight users on, plain decoding is faster on prose.
llama.cpp has no DFly2; compare with its AR row above.

<!-- bench:multi-dfly -->
| Hy4 Flash Q4 DFly2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23.87 | — | — | 62.85 | — | — |
| 2 | 39.73 | — | — | 78.11 | — | — |
| 4 | 59.19 | — | — | 92.83 | — | — |
| 8 | 77.03 | — | — | 101.26 | — | — |
<!-- /bench -->

![Multiple users, DFly2](artifacts/charts/multi-dfly.svg)

## Loading time

<!-- bench:loading -->
| Hy4 Flash Q4<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4_K_M | 21.61 | 20.02 | -7.4% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

Measured at `22d0e06`. Peak device memory in use during the
request. Gufo's figure includes its vision tower (1.05 GiB) and RAM prompt
cache pages (2.1 GiB), which the llama.cpp run does without; the 16K row's
4,096-token prompt maps the 5.6 GiB of wide prefill rows for its passes.

<!-- bench:memory -->
| Hy4 Flash Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 102.54 | 95.88 | -6.5% |
| 16K prefix, pp4096 + tg128 | 108.66 | 95.94 | -11.7% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## EXL3 (`sc_4.00bpw`) and `DFly2-B6`

Measured on AMD Strix Halo `gfx1151` comparing
[turboderp/Hy4-flash-exl3](https://huggingface.co/turboderp/Hy4-flash-exl3)
(`sc_4.00bpw`, native `K=4/6/8` trellis kernels) against Xylolabs `Q4_K_M`
GGUF, with both [AngelSlim/Hy4-flash-DFly2-B6](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6)
(3 MoE layers + attentive correction, quantized to 2.0 GiB resident) and
`tencent-dfly2` (5 dense layers, 0.85 GiB resident).

### Autoregressive & quality (`hy4_eval_probe`, warm)

| Metric | EXL3 `sc_4.00bpw` | GGUF `Q4_K_M` | Delta |
| --- | ---: | ---: | ---: |
| Resident GPU weights | 76.12 GiB | 91.09 GiB | -14.97 GiB |
| Prefill `pp2048` | 802.6 tok/s | 906.4 tok/s | -11.5% |
| Prefill `pp4096` | 825.2 tok/s | 944.2 tok/s | -12.6% |
| Decode `tg128` (d=2048) | 20.37 tok/s | 18.68 tok/s | +9.0% |
| Perplexity (`--ppl 4096`, 2 chunks of `EXPERIMENTS.md`) | 18.7371 | 19.2026 | -0.4655 |

### Speculative decoding (`gufo serve llm`, 250 tok max, thinking off)

| Prompt | EXL3 4bpw + `DFly2-B6` | EXL3 4bpw + `tencent-dfly2` | GGUF `Q4_K_M` + `DFly2-B6` | GGUF `Q4_K_M` + `tencent-dfly2` |
| --- | ---: | ---: | ---: | ---: |
| Python code (`T=0`) | **46.7 tok/s** (76.0% acc) | 40.0 tok/s (70.9% acc) | 44.1 tok/s (77.9% acc) | 38.3 tok/s (70.0% acc) |
| Repetitive copy (`T=0`) | 60.9 tok/s (100.0% acc) | **62.6 tok/s** (84.6% acc) | 57.0 tok/s (100.0% acc) | 62.5 tok/s (92.9% acc) |
| Math word problem (`T=0`) | **40.4 tok/s** (63.5% acc) | 38.5 tok/s (66.4% acc) | 36.9 tok/s (61.0% acc) | 36.2 tok/s (72.9% acc) |
| Creative story (`T=0.7`) | **26.7 tok/s** (39.4% acc) | 23.5 tok/s (60.4% acc) | 23.3 tok/s (33.8% acc) | 21.1 tok/s (55.7% acc) |
| Total GPU resident | 78.1 GiB | 77.0 GiB | 93.1 GiB | 91.9 GiB |

## bartowski imatrix `Q4_K_L` (2026-12-06)

Measured on AMD Strix Halo `gfx1151` on the same build (`hy4_eval_probe`, warm
second pass of `--repeat 2 --gen 128` on `docs/EXPERIMENTS.md`) against
Xylolabs `Q4_K_M` and EXL3 `sc_4.00bpw`:

| Metric | EXL3 `sc_4.00bpw` | Xylolabs `Q4_K_M` | bartowski `Q4_K_L` |
| --- | ---: | ---: | ---: |
| Resident GPU weights | **76.12 GiB** | 91.09 GiB | 98.68 GiB |
| Load time | 37–41 s | 16–20 s | **17.1 s** |
| Warm `pp2048` | 841.8 tok/s | 909.2 tok/s | **911.0 tok/s** |
| Warm `pp4096` | 865.6 tok/s | **929.0 tok/s** | 882.4 tok/s |
| Cold `pp2048` Engram gather | 0.338 s | 0.377 s | **0.298 s** (`Q5_0` 66 B/row) |
| Decode `tg128` (d=2048) | **20.45 tok/s** | 18.66 tok/s | **18.81 tok/s** |
| Decode `tg128` (d=4096) | **20.41 tok/s** | 18.65 tok/s | **18.80 tok/s** |

`bartowski Q4_K_L` edges out Xylolabs `Q4_K_M` in single-user AR decode despite
being 7.6 GiB larger resident because its LM head is `Q8_0` (~1.72 ms/tok)
rather than `F16` (~3.3 ms/tok), more than offsetting the 20 `Q6_K` MoE layers
and 3 `Q5_K` layers with fused mixed `Q4_K`+`Q6_K` kernels. With `gufo serve llm`
and `DFly2-B6` (100.7 GiB resident together, 21.5 s load), `bartowski Q4_K_L`
decodes at **36.5 tok/s** on Python code (62.4% acc), **41.1 tok/s** on math
(69.0% acc), and **80.5 tok/s** on verbatim copy (98.0% acc). See
[QUALITY.md](QUALITY.md#bartowski-imatrix-gguf-q4_k_l-2026-12-06) for the
four-corpus perplexity comparison with `Q5_0` vs `FP8` Engram tables.
