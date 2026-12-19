# Radiance + Qwen4-35B-A3B IQR-V4 (DFlash2, 1M context) on the Radeon AI PRO R9700

Serve [`StillDeadcode/qwen4-35b-a3b-iqr-v4`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4)
using the official `stilldeadcode/radiance` Docker image (C++20 + hand-written RDNA4 `libr4d` HIP kernels)
on a single **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB VRAM) with **30 GiB RAM** and NVMe storage.

## Why this setup

- **Official Radiance `.rad` container** by StillDeadcode, calibrated against 12.32M tokens of true-BF16 Hessians (including 1M-length agentic traces), with **full BF16 vision tower** and **`incoai/Qwen4-35B-A3B-DFlash2`** bundled inside one file.
- **~21.5 GiB VRAM** for `iq4r-v4-df2` (`PPL delta +0.035%`, `top-1 95.12%`) while the 19.07 GiB PLE n-gram table streams directly from NVMe (`ngram-placement: disk`, zero VRAM / low RAM).
- **`max-model-len: 524288` (512k context, ~968k KV pool)** with `kv-cache-dtype: i8` and **100% of routed experts resident in VRAM** on a single 32 GB card (`10.70 KiB/token`).
- Zero compilation required: pulls `stilldeadcode/radiance` directly from Docker Hub.

## Measured performance (2026-12-19, single R9700)

`./scripts/smoke.sh`, `qwen4-35b-a3b-iq4r-v4-df2-1215.rad`, `max-model-len: 524288`, `kv-cache-dtype: i8`, `ngram-placement: disk`, `embedding-placement: vram`, DFlash2 (`num-speculative-tokens: 7`, `draft-window: fixed`), compared against `spec=3` and [`qwen4-35b-a3b-gguf-llamacpp-rocm-r9700`](../qwen4-35b-a3b-gguf-llamacpp-rocm-r9700/) on identical prompts:

| Metric | Radiance (`spec=7`, `embd=vram`) | Radiance (`spec=3`, `embd=ram`) | llama.cpp (`UD-Q4_K_XL` + MTP) |
|---|---:|---:|---:|
| Load time | **10 s** | **10 s** | 7–15 s |
| Code decode (512 tok) | **454.8 tok/s** (1.17 s, TTFT 40 ms) | 292.6 tok/s (1.78 s) | 141.9 tok/s (3.79 s) |
| Prefill (~4.8k tok) | **11 322 tok/s** (TTFT 0.42 s) | 10 639 tok/s (TTFT 0.45 s) | 3 230 tok/s (1.64 s) |
| Tool call (`get_weather`) | **225.0 tok/s** (0.30 s) | 203.5 tok/s (0.33 s) | 145.1 tok/s (0.52 s) |
| Context / KV pool (VRAM) | **512k** (`875 368` tok pool in `9.19 GiB` `i8`) | **512k** (`968 544` tok pool) | 65k (`q8_0`/`f16` KV) |
| VRAM split | `20.21 GiB` weights (100% experts + embd) + `9.19 GiB` KV | `19.26 GiB` + `10.14 GiB` KV | `24.8–25.4 GiB` total |
| Host RAM used | **3.9 / 30 GiB** (`26 GiB` available) | 3.9 / 30 GiB | 3.0 / 30 GiB |

## Quick start

```bash
cp .env.example .env
docker pull stilldeadcode/radiance
./scripts/download_model.sh      # pulls qwen4-35b-a3b-iq4r-v4-df2-1215.rad (40.52 GiB)
./scripts/start.sh -d            # generates cache/config/radiance.yaml and starts on :8000
./scripts/smoke.sh               # runs warmup, code-512, prefill-4.8k, tool-call + VRAM report
./scripts/start.sh --stop        # stops container and frees VRAM
```

## Available rungs (all include BF16 vision + DFlash2 + 19.07 GiB NVMe PLE)

| `RAD_FILE` | Disk (GiB) | Est. VRAM (GiB) | Top-1 | PPL delta |
|---|---:|---:|---:|---:|
| `qwen4-35b-a3b-iq4r-v4-df2-1215.rad` | 40.52 | ~21.5 | 95.12% | +0.035% |
| `qwen4-35b-a3b-iq4r-l-v4-df2-1215.rad` | 41.77 | ~22.7 | 95.43% | +0.036% |
| `qwen4-35b-a3b-iq5r-v4-df2-1215.rad` | 44.26 | ~25.2 | 95.94% | +0.008% |

## Files

```
.
├── .env.example
├── cache/
│   ├── config/                  # generated radiance.yaml (gitignored)
│   └── models/                  # .rad container (gitignored)
└── scripts/
    ├── download_model.sh        # downloads .rad via container curl (resume-safe)
    ├── start.sh                 # GPU guard + docker run radiance (foreground / -d / --stop)
    └── smoke.sh                 # /v1/models wait + code/prefill/tool-call bench + VRAM/RAM
```
