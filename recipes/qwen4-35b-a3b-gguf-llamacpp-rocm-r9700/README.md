# llama.cpp (ROCm 10.2) + Qwen4-35B-A3B GGUF on the Radeon AI PRO R9700

Serve `unsloth/Qwen4-35B-A3B-GGUF` in Docker on a single **AMD Radeon AI PRO R9700**
(Navi 48 / RDNA4, **gfx1201**, 32 GB VRAM) with **30 GiB system RAM** and NVMe storage.

## Why this layout

`Qwen/Qwen4-35B-A3B` has ~57B total parameters split across three distinct pieces:

- **35B MoE backbone** (~3B active per token, hybrid Gated DeltaNet + Qwen Sparse Attention, native 1M context)
- **20B per-layer n-gram table ("engram")** queried sparsely at layer 2
- **2B built-in MTP head** for native speculative decoding

At `UD-Q4_K_XL`, Unsloth splits the checkpoint into two files:

- Shard 1 (`23.02 GiB`): MoE backbone + built-in MTP → stays **100% in VRAM**, leaving ~8.9 GiB for the KV cache (`q8_0`, Flash Attention) and optional vision projector.
- Shard 2 (`10.73 GiB`): engram lookup table (`IQ4_NL`) → pinned off VRAM with `-ot per_layer_token_embd=CPU` and lazy-mapped (`--load-mode mmap --lazy-mode on`) from NVMe/RAM.

The container compiles upstream `ggml-org/llama.cpp` (pinned commit) directly against
`amdrocm-core-dev10.2-gfx1201` on Ubuntu 26.04 to match the host ROCm 10.2 userland,
and exposes an OpenAI-compatible API on port `8000` (compatible with `tools/`).

## Requirements

- Radeon AI PRO R9700 (`gfx1201`), ROCm 10.2 / amdgpu driver on Ubuntu 26.04
- Docker (user in `docker` group)
- ~36 GB disk for `UD-Q4_K_XL` (+ 0.9 GB if vision enabled)
- `amdgpu.gpg` in the recipe directory (from `/etc/apt/keyrings/amdgpu.gpg`)

## Quick start

```bash
cp .env.example .env
./scripts/build.sh               # builds llama.cpp HIP (gfx1201) image
./scripts/download_model.sh      # pulls UD-Q4_K_XL (~34 GiB) into cache/models/
./scripts/start.sh -d            # starts OpenAI server on :8000
./scripts/smoke.sh               # waits for /health + runs warmup & timed decode
./scripts/start.sh --stop        # stops container and frees VRAM
```

Run `./scripts/start.sh` without `-d` for foreground logs (`Ctrl-C` stops and releases VRAM).

## Quants & engram overrides

Set `QUANT` in `.env` (from `unsloth/Qwen4-35B-A3B-GGUF`):

| `QUANT` | Backbone (VRAM) | Bundled engram (CPU/NVMe) | Total download | Notes |
|---|---:|---:|---:|---|
| `UD-IQ4_XS` | 19.11 GiB | 10.73 GiB (`IQ4_NL`) | 29.84 GiB | max KV cache headroom |
| `UD-Q4_K_M` | 22.04 GiB | 10.73 GiB (`IQ4_NL`) | 32.77 GiB | |
| `UD-Q4_K_XL` | 23.02 GiB | 10.73 GiB (`IQ4_NL`) | 33.75 GiB | **default** — quality/headroom balance |
| `UD-Q5_K_XL` | 25.93 GiB | 14.31 GiB (`Q5_1`) | 40.24 GiB | tighter KV headroom (~5.9 GiB left) |

You can also swap only the engram table via `ENGRAM_PREC` (`Q5_1` 14.31 GiB, `Q8_0` 20.27 GiB, `BF16` 38.15 GiB) using `llama.cpp`'s `--ple` flag without re-downloading the backbone. Set `ENABLE_VISION=1` to pull and load `mmproj-BF16.gguf` (~861 MiB VRAM).

## Measured performance (smoke test, 2026-12-19)

`./scripts/smoke.sh`, `UD-Q4_K_XL`, `ctx=65536`, `q8_0` KV cache, built-in MTP (`--spec-type draft-mtp --spec-draft-n-max 2`), bundled `IQ4_NL` engram via lazy `mmap`, single R9700:

| Metric | Value |
|---|---|
| Cold / warm load | 15 s / 7 s |
| Prefill (~4.8k tokens) | **3 230 tok/s** (1.64 s total) |
| Solo decode — code (512 tok, MTP `n_max=3`) | **141.9 tok/s** (87% draft acceptance) |
| Solo decode — smoke (384 tok, MTP `n_max=2`, `q8_0` KV) | **120.0 tok/s** (81.4% draft acceptance, mean len 2.62) |
| Tool call (`get_weather`, OpenAI `tool_calls`) | **145.1 tok/s** (100% draft acceptance, 0.52 s wall) |
| VRAM used | **24.8–25.4 / 31.9 GiB** (~6.5–7.1 GiB headroom) |
| Host RAM used | **3.0 / 30 GiB** (27 GiB available, 0 swap) |

## Files

```
.
├── Dockerfile                  # Ubuntu 26.04 + ROCm 10.2 + llama.cpp (GGML_HIP, gfx1201)
├── .env.example
├── amdgpu.gpg                  # repo.radeon.com signing key (build context input)
├── cache/models/               # GGUF weights (gitignored)
└── scripts/
    ├── build.sh                # docker build
    ├── download_model.sh       # downloads quant + optional engram/mmproj via container
    ├── start.sh                # GPU guard + docker run llama-server (foreground / -d / --stop)
    └── smoke.sh                # /health wait + warmup/timed decode + VRAM report
```
