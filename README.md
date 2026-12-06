# Hy4 Flash for Gufo

An experimental Gufo source extension for Tencent's
[Hy4 Flash](https://huggingface.co/tencent/Hy4-flash) (`hy_v4_flash`) on
Linux x86-64 / Strix Halo `gfx1151`.

**Status:** experimental. `gufo serve llm` serves chat, tool calls, reasoning,
image input and the prompt cache (RAM and disk), and drafts with Tencent's
DFly2. One user decodes at 18.8 tok/s, 24 to 28 tok/s with DFly2 on mixed text
and 62 to 68 on repetitive text, with identical replies; prompts prefill at 740
to 870 tok/s. Concurrent requests decode together: eight users get 85 tok/s in
all. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md),
[docs/QUALITY.md](docs/QUALITY.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
and the design in [docs/PLAN.md](docs/PLAN.md).

Maintainer: Francesco Moca ([@franzmoca](https://github.com/franzmoca)).

## Model files

The target build is the
[Xylolabs Q4_K_M](https://huggingface.co/Xylolabs/Hy4-flash-GGUF): a 97.8 GB
trunk kept resident, plus the 63.4 GB FP8 Engram shard read from disk. The [AngelSlim Q4_K_M](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) loads
too: its `block_count` counts a `nextn` draft layer after the 42 backbone
layers, which stays on disk (DFly2 has its own checkpoint), its LM head is BF16
instead of F16, and its 24 suffixed special tokens use `:6124c78e` instead of
`:opensource` (canonicalized to `:opensource` at tokenizer load so chat,
reasoning, tool calls and vision work identically on both trunks). The DFly2
drafter comes from Tencent's checkpoint (`model-00148-of-00148.safetensors`),
or the stronger [AngelSlim Hy4-flash-DFly2-B6](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6)
(3 MoE layers + attentive correction, block size 6, auto-detected at load and
quantized on GPU to 2.0 GiB resident). The vision tower is the Xylolabs
repository's `mmproj-Hy4-flash-BF16.gguf`.

EXL3 safetensors checkpoints (such as
[turboderp/Hy4-flash-exl3](https://huggingface.co/turboderp/Hy4-flash-exl3)
`sc_4.00bpw` or integer-bit-width `sc_3.00bpw`, with native `K=2..8` trellis
kernels and disk-backed EXL3 Engram rows) also load directly by passing the
checkpoint directory to `-m`. On `sc_4.00bpw`, the trunk takes 76.1 GiB
resident (15 GiB less than `Q4_K_M`), decodes at 20.4 tok/s AR and 40 to 61
tok/s with `DFly2-B6`, and prefills at 800 to 825 tok/s.

[bartowski/Hy4-flash-GGUF](https://huggingface.co/bartowski/Hy4-flash-GGUF)
imatrix builds (`Q4_K_M`, `Q4_K_L`, etc.) also load natively with fused mixed
`Q4_K`/`Q6_K` experts, `Q5_K` experts, and `Q5_0` indexer/Engram kernels. On
`Q4_K_L` (98.7 GiB resident), AR decode reaches 18.8 tok/s and `pp2048` 911
tok/s. Because bartowski quantizes the disk-backed Engram shard (`shard 2 of 5`)
to `Q5_0`, you can optionally swap in the full native `FP8` Engram shard from
Xylolabs (`Hy4-flash-Q4_K_M-00002-of-00002.gguf`, 0 extra RAM, free via reflink
on Btrfs/XFS) with `tools/engram_split.py` for lower perplexity
([docs/QUALITY.md](docs/QUALITY.md)):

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

`gufo extension install` builds the extension against the Gufo you run, so it
needs the extension API of the pinned revision (0.3.43, Gufo `main` `616aafff`)
or later in the same 0.3 series. The v0.35.0 release, and the `latest`
container built from it, report API 0.3.20 and are rejected. Use the `edge`
container, which follows `main`:

```sh
podman pull ghcr.io/gufo-org/toolboxes/gufo-runtime:edge
gufo extension install https://github.com/franzmoca/hy4-gufo-extension@v0.4.0 --yes
```

Mount the extensions volume at `/home/gufo/.local/share/gufo/extensions` so
installed modules survive restarts.

A module loads only into the exact build it was compiled for: after a container
or Gufo update, run `gufo extension update`. Building with Nix, above, pins the
revision tested here.

## Serve

```sh
gufo serve llm -m Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj mmproj-Hy4-flash-BF16.gguf \
  --dfly-model /path/to/dfly2-b6         # optional: DFly2-B6 or tencent-dfly2

# Or with an EXL3 safetensors checkpoint directory:
gufo serve llm -m /path/to/hy4-flash-exl3-4bpw \
  --mmproj mmproj-Hy4-flash-BF16.gguf \
  --dfly-model /path/to/dfly2-b6
```

The second GGUF shard (the Engram table) must sit beside the first (or
`ngram_embedding.safetensors` inside an EXL3 directory). Without
`--context` a session holds 32,768 tokens; the model's full 1,048,576 tokens
fit on a 128 GB Strix Halo beside DFly2 and vision. `--dfly-model` takes the drafter's
safetensors file or the directory holding it. With `tencent-dfly2`, it drafts until its
confidence head predicts acceptance below 0.45, up to 7 tokens; with `DFly2-B6`
(no confidence head), it adapts the draft length up to 5 tokens from recent
acceptance. `--dfly-draft-tokens` (clamped to the drafter's block size minus 1)
caps the count. Without `--mmproj`, a single
`mmproj*.gguf` beside the model enables image input. An image takes
(h/32)·(w/32 + 1) tokens after resizing to 4K to 4M pixels (`detail: low`: at
most 512²), so a 2048² image takes 4,160.
