# llama.cpp (ROCm 10.2) + Meta Muse-Glimmer-1.5-30B (QAD INT4 + DFlash-2) on the Radeon AI PRO R9700

Serve Meta's official quantization-aware-distilled [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
with its official **DFlash-2** drafter and **vision projector** in Docker on a single
**AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB VRAM).

## Why this layout

- **100% official Meta QAD INT4 checkpoint**:
  - `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: **14.61 GiB** (dense 29.6B, 52 layers: 39 SWA-2048 + 13 global, GQA 16:1 with 2 KV heads)
  - `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: **1.75 GiB** (official DFlash-2 drafter, ~2.8B, 5 layers, QAT W4A16)
  - `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`: **1.55 GiB** (ViT-G/14 vision projector)
- **~14 GiB of VRAM headroom** left on 32 GB: **512k context in pure `f16` KV cache** fits cleanly (`26.7 / 31.9 GiB` VRAM with Vision + DFlash-2).
- Reuses `llamacpp-rocm-r9700:local` built by [`qwen4-35b-a3b-gguf-llamacpp-rocm-r9700`](../qwen4-35b-a3b-gguf-llamacpp-rocm-r9700/) (pinned `ggml-org/llama.cpp` with PR `#35153` Muse Glimmer 1.5 vision support and native `draft-dflash` / `draft-dflash2`).

## Measured performance (2026-12-19, single R9700)

`./scripts/smoke.sh`, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash` (`draft-dflash2`, `n_max=15`, `block_size=16`) + `mmproj` vision, `ctx=524288` (`f16` KV cache):

| Metric | Value |
|---|---|
| Load time | **8 s** |
| Code decode (512 tok) | **156.2 tok/s** (3.40 s, mean len 7.97, 46.5% accept) |
| Prefill (~4.7k tok) | **1 319 tok/s** (decode 98.7 tok/s, mean len 5.08) |
| Tool call (`get_weather`) | **108.6 tok/s** (2.35 s, valid OpenAI `tool_calls`) |
| VRAM used (`512k` `f16` + vision + DFlash-2) | **26.7 / 31.9 GiB** (`23.2 GiB` @ 262k) |
| Host RAM used | **3.9 / 30 GiB** (`26 GiB` available) |

## Quick start

```bash
cp .env.example .env
# Build image once if not already built:
#   ../qwen4-35b-a3b-gguf-llamacpp-rocm-r9700/scripts/build.sh
./scripts/download_model.sh      # pulls official Meta GGUF + DFlash-2 + mmproj (~17.9 GiB)
./scripts/start.sh -d            # starts OpenAI server on :8000
./scripts/smoke.sh               # runs warmup, code-512, prefill-4.8k, tool-call + VRAM report
./scripts/start.sh --stop        # stops container and frees VRAM
```
