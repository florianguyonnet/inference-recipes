# vLLM — Mistral 5 Nano (NemoChonk-95B-A7B-Preview) on dual RTX 5090, 256k context

Serve the official `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 checkpoint
(95.2B total, 6.7B active, hybrid 32 GDP linear-attention + 8 sparse MQA layers)
at 262k context with its built-in MTP drafter, on two RTX 5090 in Docker.

Solo decode 140–145 tok/s on the shared suite (~120 tok/s on real code), TPOT
6–7 ms, 611–673 tok/s at 8 concurrent, KV pool 296,930 tokens (1.13× at 262k).
Reasoning parser, tool calling, and 195k needle retrieval verified with zero
decode slowdown at long context.

## Requirements

- 2× NVIDIA RTX 5090 (32 GB, sm_120)
- Docker + nvidia-container-toolkit, CUDA 13.x driver
- ~59 GiB disk for the official checkpoint, ~35 GB for the Docker image

## Quick start

```bash
cp .env.example .env
./scripts/build.sh               # commit-pinned vLLM base + Mistral fork + 2 patches, ~20 s
./scripts/download_model.sh      # optional: pre-stage checkpoint (~59 GiB)
./scripts/start.sh               # default profile: nano-256k-mtp1, :8000
./scripts/bench.sh nano-256k     # shared speed suite -> results/nano-256k/
```

OpenAI-compatible API on `http://<host>:8000/v1`, model id
`NemoChonk-Nano-95B-A7B-Preview`. `./scripts/stop.sh` to stop.

`start.sh` refuses to start while another process holds the GPUs (`FORCE=1`
overrides), resolves the local HF snapshot path (downloading it first if absent),
waits for `/health`, and warms up the Triton sparse-MQA kernels with a >2k
batched request before exiting.

Recommended Mistral sampling parameters: `temperature=1.0`, `top_p=1.0`,
`min_p=0.005`, and `reasoning_effort` in `low` / `high` / `max`.

## Profiles

| Profile | Shape |
|---|---|
| `nano-256k-mtp1` (default) | 262k context, TP=2, text-only (`--language-model-only`), online FP8 GDP trunk + `lm_head`, MTP=1, util 0.965, `max-num-seqs 8`, :8000, restarts |

## Why the patches are needed

Mistral's reference fork (`mistral/Mistral5-NemoChonk-Preview`) targets Hopper
(`sm_90`) and datacenter Blackwell (`sm_100`/`sm_103`) on 80 GB+ GPUs. Fitting
the official 58.94 GiB checkpoint + MTP + 256k KV cache into 63.7 GiB across
two `sm_120` cards requires two small, self-contained patches applied in
[Dockerfile](Dockerfile) (no CUDA compilation):

1. **[patches/pr7-sm120.patch](patches/pr7-sm120.patch)** (upstream PR #7):
   routes `sm_120` through the Hopper kernels — `HummingIndexedExperts` (W4A16)
   for the packed MXFP4 routed experts and Triton for `MISTRAL_SPARSE_MQA`
   (FP8 KV cache). Native MXFP8 trunk layers already run on
   `FlashInferCutlassMxfp8LinearKernel`.
2. **[patches/dual5090-fp8-mtp.patch](patches/dual5090-fp8-mtp.patch)**:
   - **Online FP8 trunk & `lm_head`** (`NEMO_ONLINE_FP8_TRUNK=1`,
     `NEMO_ONLINE_FP8_HEAD=1`): the 32 GDP attention layers (`wqkv_gate`,
     `o_proj`), 28 MoE latent projections (`routed_expert_down_proj`,
     `routed_expert_up_proj`), and the 262k-vocab `lm_head` ship without FP8
     scales and default to BF16. Quantizing them online with vLLM's
     `Fp8PtpcOnlineLinearMethod` (`CutlassFp8LinearKernel`, keeping FP32 output
     logits) frees ~1.6 GiB/GPU and cuts decode memory traffic while leaving the
     official MXFP4 routed experts, native MXFP8 layers, embeddings, routers,
     and indexers untouched.
   - **MTP placeholder fix** (`mtp.py`): `MistralLarge5MTP.__init__` previously
     allocated ~1.5 GiB/GPU of throwaway `embed_tokens` + `lm_head` tensors
     before `load_eagle_model` replaced them with the target's shared weights,
     causing OOM during draft load on 32 GB cards.
   - **Prompt logprobs chunk cap** (`prompt_logprob.py`): lowers `CHUNK_SIZE`
     from `1024` to `128` so warmup does not materialize a 1 GiB
     `1024 × 262k × FP32` logits buffer.

Three serving flags complete the fit:
- `--language-model-only` drops the 3.11 GiB Pixtral vision tower.
- `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` disables the symmetric-memory MNNVL
  all-reduce (unavailable on PCIe/KVM without P2P) and falls back cleanly to
  NCCL + Triton wide-residual.
- `--no-enable-extensible-kv-cache` + compact CUDA graph capture sizes
  `[1,2,4,8,12,16]` (`0.24 GiB` vs `0.57 GiB`) avoid the 1 GiB hardcoded floor
  in vLLM 0.35's extensible KV cache sizing.

## Measured performance

### Shared suite (`tools/benchmark_agent.py`)

`nano-256k-mtp1`, TP=2, `max-num-seqs 8`, `max-num-batched-tokens 1024`,
`MTP=1`, 256 output tokens (64 for `prefill-32k-cold`). Warm prefix cache for
repeat runs; acceptance length measured from `/metrics`.

| Scenario | Throughput | Median TTFT | Median TPOT | Acceptance |
|---|---|---|---|---|
| `prefill-32k-cold` (1 req, 32k in, 64 out) | ~8,075 tok/s prefill | 3.96 s | 7 ms | 2.00 |
| `solo-2k` (3×1, 2k in) | **143–145 tok/s** | 79–106 ms | 6–7 ms | 1.97 |
| `solo-8k` (3×1, 8k in) | **140 tok/s** (116 cold-1st) | 150 ms | 7 ms | 1.91 |
| `par2-8k` (2 par, 8k in) | **273 tok/s** | 100 ms | 7 ms | 1.97 |
| `par4-8k` (4 par, 8k in) | **420 tok/s** | 244 ms | 8 ms | 1.91 |
| `par8-8k` (8 par, 8k in) | **611–673 tok/s** | 323–398 ms | 10 ms | 1.90 |
| `par16-8k` (16 par, 8k in) | **615 tok/s** (queued at 8) | 1.72 s | 11 ms | 1.86 |

### Realistic workloads & long-context retrieval

Because `benchmark_agent.py` uses a repetitive prompt (inflating MTP acceptance
to ~1.9 on `MTP=1`), diverse chat/code prompts and needle-in-a-haystack tests
were measured separately via `/v1/chat/completions` (`temperature=1.0`,
`top_p=1.0`, `min_p=0.005`):

| Workload | Result | Notes |
|---|---|---|
| Solo code generation (512 tok, `effort=low`) | **119.5 tok/s** | TTFT 360 ms |
| Solo math reasoning (`effort=high`) | **140.4 tok/s** | Clean `reasoning` + `content` split |
| 4× diverse prompts (4 × 512 tok) | **321.4 tok/s** | 80.3 tok/s/req |
| 8× diverse prompts (8 × 512 tok) | **528.0 tok/s** | 66.0 tok/s/req |
| 60k needle recall (60,065 tok) | **6,672 tok/s prefill · 145.1 tok/s decode** | TTFT 9.00 s, exact recall |
| 195k needle recall (195,065 tok) | **6,173 tok/s prefill · 144.5 tok/s decode** | TTFT 31.60 s, exact recall |
| Native tool calling | Pass (1.08 s) | `mistral` tool-call parser |

Overall MTP=1 acceptance across the diverse chat/code/needle workloads was
**53.3%** (1.53 tokens/step).

## Memory budget (per GPU, TP=2)

| Component | Per RTX 5090 |
|---|---|
| Weights (main model + MTP, `--language-model-only`, FP8 GDP/head) | 27.37 GiB |
| CUDA graphs (`[1,2,4,8,12,16]`) | 0.24 GiB |
| GPU KV cache (`fp8_ds_mla`, 8 sparse MQA layers) | **1.69 GiB** (296,930 tokens) |
| Transient activation + driver headroom | ~2.1 GiB |

Because NemoChonk Nano has only 8 sparse attention layers with 1 KV head in FP8
(the other 32 layers are fixed-state GDP linear attention), KV cache costs
~5.9 KiB/token per GPU, allowing 262k context to fit inside 1.49 GiB and
keeping decode throughput flat from 1k to 195k tokens.
