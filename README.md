# LLM inference recipes

Tested, reproducible setups for serving self-hosted models. Each recipe ships a container launcher, tuned configs, and measured performance.

## Recipes

| Recipe | Checkpoint | Engine | Solo decode | 7-8 concurrent | Context |
|---|---|---|---|---|---|
| [nemochonk-nano-95b-vllm-dual-5090](recipes/nemochonk-nano-95b-vllm-dual-5090/) | NemoChonk-Nano-95B-A7B-Preview MXFP4 (official) | vLLM 0.35 + Mistral fork + MTP | 140-145 tok/s (~120 code) | 611-673 tok/s | 262k (297k KV pool) |
| [qwen3.8-27b-nvfp4-slang-dflash2-dual-5090](recipes/qwen3.8-27b-nvfp4-slang-dflash2-dual-5090/) | Qwen3.8-27B-NVFP4 (Inferact) | SGLang main + DFlash2 | 178-187 tok/s | 624 tok/s | 250k (KV pool) |
| [qwen3.8-27b-nvfp4-slang-dual-5090](recipes/qwen3.8-27b-nvfp4-slang-dual-5090/) | Qwen3.8-27B-NVFP4 (RadixArk) | SGLang + DSpark | 120-190 tok/s | 434 tok/s | 262k (native) |
| [qwen3.8-27b-nvfp4-vllm-dflash2-dual-5090](recipes/qwen3.8-27b-nvfp4-vllm-dflash2-dual-5090/) | Qwen3.8-27B-NVFP4 (unsloth) | vLLM 0.28.0 + DFlash2 (NVFP4 draft) | 115-152 tok/s | 258 tok/s | 512k (YaRN) |
| [qwen3.8-27b-fp8-vllm-dual-5090](recipes/qwen3.8-27b-fp8-vllm-dual-5090/) | Qwen3.8-27B-FP8 (official) | vLLM 0.27.1 + MTP | 95 tok/s | 194 tok/s | 512k (YaRN) |
| [qwen3.8-27b-nvfp4-vllm-dual-5090](recipes/qwen3.8-27b-nvfp4-vllm-dual-5090/) | Qwen3.8-27B-NVFP4 (unsloth) | vLLM 0.27.1 | 96 tok/s | 368 tok/s | 512k (YaRN) |
| [qwen3.8-flash-next-exl3-tabby-dual-5090](recipes/qwen3.8-flash-next-exl3-tabby-dual-5090/) | Qwen3.8-Flash-Next EXL3 3.05/4.05bpw (turboderp) | TabbyAPI + ExLlamaV3 1.4.8, MTP | 119 tok/s @262k, 84 @400k | 186 tok/s | 500k (no rope scaling) |

Both DFlash2 recipes need a patched engine: the drafter shipped 2026-08-18, and
neither vLLM nor SGLang has it in a release. Their default profiles favour
latency, so the concurrent column is not their ceiling — see each README.

The EXL3 recipe is the odd one out: 180B parameters, ~5.8B active per token,
plus a 51B-parameter n-gram table read from disk instead of VRAM. Too large to
hold at any useful precision, so part of every MoE layer is computed on the CPU.
Its decode rate depends heavily on what is being generated — ~48 tok/s on prose
against ~78 on code at 4.05bpw — and the table above quotes the shared suite,
which runs a repetitive prompt.

Hardware for all of them: 2× NVIDIA RTX 5090 (32 GB, sm_120), KVM VM, Docker + nvidia-container-toolkit.

## Usage

Each recipe is self-contained: copy its directory to the target machine and follow its README. Bench and evaluation clients are shared in `tools/` and work against any OpenAI-compatible server, so every recipe is measured with the same protocol.
