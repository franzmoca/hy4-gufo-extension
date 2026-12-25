# Hy4.1 Flash and Hy4 Flash for Gufo

An experimental Gufo source extension for Tencent's
[Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) and
[Hy4 Flash](https://huggingface.co/tencent/Hy4-flash) (`hy_v4_flash`) on
Linux x86-64 / Strix Halo `gfx1151`.

**Status:** experimental. `gufo serve llm` serves chat, tool calls, reasoning,
image input and the prompt cache (RAM and disk), and drafts with DFly2 and
DFly2.1. Hy4.1 Flash decodes at 21 tok/s for one user, 21 to 40 with DFly2.1 on
prose and code and 37 to 67 on tool calls, with identical greedy replies.
Concurrent requests decode together.

Documentation: [benchmarks](docs/BENCHMARKS.md), [quality](docs/QUALITY.md),
[experiments](docs/EXPERIMENTS.md), [design](docs/PLAN.md) and the
[changelog](CHANGELOG.md).

Maintainer: Francesco Moca ([@franzmoca](https://github.com/franzmoca)).

## Model files

Hy4.1 Flash has Hy4 Flash's architecture with retrained weights. Use each
drafter and vision sidecar with the model version it was made for.

| Model | Build | Resident | Notes |
| --- | --- | ---: | --- |
| Hy4.1 Flash | [AngelSlim `Q4_K_M`](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) | 90.8 GiB | GGUF, FP8 Engram |
| Hy4 Flash | [turboderp EXL3 `sc_4.00bpw`](https://huggingface.co/turboderp/Hy4-flash-exl3) | 76.1 GiB | safetensors directory, 8-bit EXL3 Engram |

| Drafter (`--dfly-model`) | For | Resident |
| --- | --- | ---: |
| DFly2.1, `model-00132-of-00132.safetensors` of [Tencent's checkpoint](https://huggingface.co/tencent/Hy4.1-flash) | Hy4.1 Flash | about 0.7 GiB |
| [AngelSlim `DFly2-B6`](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6) | Hy4 Flash | 2.0 GiB |
| DFly2, `model-00148-of-00148.safetensors` of [Tencent's checkpoint](https://huggingface.co/tencent/Hy4-flash) | Hy4 Flash | 0.85 GiB |

Images need the BF16 vision sidecar of the same model version, from the
Xylolabs GGUF repositories (`mmproj-Hy4.1-flash-BF16.gguf`,
`mmproj-Hy4-flash-BF16.gguf`).

The Engram table (33 to 65 GB, depending on the build) is read from disk while
serving, so keep it on a fast SSD. It must sit beside the first GGUF shard, or
be the `ngram_embedding.safetensors` of an EXL3 directory. EXL3 loads with
trellis widths of 2 to 8 bits.

### Earlier tested builds

These Hy4 Flash GGUFs were tested with earlier releases and are still
supported, but were not tested again for 0.6.0. Their speeds are from the
0.4.0 comparison, for one user without a drafter.

| Build | Resident | Prefill `pp2048` | Decode | Notes |
| --- | ---: | ---: | ---: | --- |
| [Xylolabs `Q4_K_M`](https://huggingface.co/Xylolabs/Hy4-flash-GGUF) | 91.1 GiB | 909 tok/s | 18.7 tok/s | the first target build; FP8 Engram |
| [AngelSlim `Q4_K_M`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) | 90.8 GiB | not measured | not measured | BF16 LM head; its extra draft layer stays on disk |
| [bartowski `Q4_K_L`](https://huggingface.co/bartowski/Hy4-flash-GGUF) | 98.7 GiB | 911 tok/s | 18.8 tok/s | imatrix, `Q5_0` Engram |

Comparisons between them, EXL3 and the drafters are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md), and their perplexity in
[docs/QUALITY.md](docs/QUALITY.md).

bartowski's builds quantize the Engram table to `Q5_0`, which costs 1 to 7%
perplexity ([docs/QUALITY.md](docs/QUALITY.md)). To use Xylolabs' FP8 table
instead, for no extra memory:

```sh
python3 tools/engram_split.py Hy4-flash-Q4_K_M-00002-of-00002.gguf \
  Hy4-flash-Q4_K_L-00002-of-00005.gguf --shard 2 --of 5
```

## Build with Gufo

```sh
nix build                    # Gufo with this extension: ./result/bin/gufo
./result/bin/gufo diagnose --section extensions
```

Without Nix, from a Gufo checkout at the revision pinned in `flake.lock`:

```sh
cmake --preset release -DGUFO_EXTENSION_DIRS=/path/to/hy4-gufo-extension
cmake --build --preset release --parallel 4
```

## Install as a module

```sh
gufo extension install hy4flash        # the newest release in Gufo's registry
gufo extension install https://github.com/franzmoca/hy4-gufo-extension@v0.6.0 --yes
```

This builds the extension against the Gufo you run, which must offer extension
API 0.3.93 or a later 0.3 revision; Gufo v0.44.0 (0.3.122) and v0.45.0 do. A
module loads only into the exact build it was compiled for: after a Gufo or
container update, run `gufo extension update`.

In a container, mount a volume at `/home/gufo/.local/share/gufo/extensions` so
installed modules survive restarts.

## Serve

```sh
# Hy4.1 Flash with its DFly2.1 drafter
gufo serve llm -m Hy4.1-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj mmproj-Hy4.1-flash-BF16.gguf \
  --dfly-model /path/to/hy4.1-flash-dfly21

# Hy4 Flash, from an EXL3 directory
gufo serve llm -m /path/to/hy4-flash-exl3-4bpw \
  --mmproj mmproj-Hy4-flash-BF16.gguf \
  --dfly-model /path/to/dfly2-b6
```

- **Context:** 32,768 tokens per session unless `--context` says otherwise. The
  model's full 1,048,576 tokens fit on a 128 GB Strix Halo beside the drafter
  and vision.
- **Drafter:** `--dfly-model` takes the safetensors file or its directory.
  DFly2 and DFly2.1 draft up to 7 tokens and stop when their confidence head
  expects a rejection; `DFly2-B6` adapts its length, up to 5, to recent
  acceptance. `--dfly-draft-tokens` lowers the limit. On EXL3 with 3 or more
  simultaneous users, leave the drafter out: it can be
  [slower than decoding without it](docs/hy4-flash/BENCHMARKS.md#multiple-users-dfly2-b6).
- **Images:** without `--mmproj`, a single `mmproj*.gguf` beside the model is
  used. An image takes (h/32)·(w/32 + 1) tokens after resizing to 4K to 4M
  pixels (`detail: low`: at most 512²), so a 2048² image takes 4,160.
- **Seeds:** with a BF16 LM head (the AngelSlim GGUFs), decoding computes only
  the head rows that can win. A fixed `seed` is repeatable but gives another
  reply than the full head; `HY4_HEAD_SCREEN=0` restores that one, about 2 to
  5% slower.
