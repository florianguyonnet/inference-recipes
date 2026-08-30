# vLLM + DFlash2 — Qwen3.8-27B-NVFP4 on dual RTX 5090, 512k context

Serve `unsloth/Qwen3.8-27B-NVFP4` at 512k (YaRN 2.0 on the native 262k
checkpoint) with an NVFP4 DFlash2 drafter, on two RTX 5090 in Docker. DFlash2
landed in vLLM v0.28.0, so the two patches this recipe used to carry are gone;
the image is the release plus one fallback that lets a *quantized* drafter load.

Solo decode 152 tok/s against 83 without the drafter, TPOT 5 ms, KV pool 702k
tokens at 512k. Tool calling, vision and 276k retrieval verified.

## Requirements

- 2× NVIDIA RTX 5090 (32 GB, sm_120)
- Docker + nvidia-container-toolkit
- ~22 GiB target + ~1.4 GiB drafter, ~31 GB for the image

## Quick start

```bash
cp .env.example .env
./scripts/build.sh               # v0.28.0 + the fused-KV fallback, ~3 s
./scripts/download_model.sh      # optional: pre-stage target + drafter
./scripts/start.sh               # default profile: dflash2-512k, :8000
./scripts/bench.sh dflash2-512k  # speed suite -> results/dflash2-512k/
```

OpenAI-compatible API on `http://<host>:8000/v1`, model id `Qwen3.8-27B-NVFP4`.
`./scripts/stop.sh` to stop. Both overlays are (re)built on every start, so a
fresh clone reproduces the config from the two upstream repo ids.

To skip the build entirely, run `profiles/dflash2-bf16draft-512k.env`: the
upstream bf16 drafter needs no patch and runs on stock `vllm/vllm-openai:v0.28.0`,
for 53k fewer KV tokens and a few percent less decode.

`start.sh` refuses to start while another process holds the GPUs (`FORCE=1`
overrides) and defaults to no restart policy; the serving profile turns the
policy on. With several recipes on one box, that combination is what keeps a
failed experiment from looping against whatever is serving.

## Profiles

| Profile | Shape |
|---|---|
| `dflash2-512k` (default) | 512k YaRN, NVFP4 drafter, util 0.92, `max-num-seqs 4`, :8000, restarts |
| `dflash2-bf16draft-512k` | same, bf16 drafter, stock image, no build |
| `dflash2-latency` | 262k native, util 0.92, `max-num-seqs 4`, :8000 |
| `dflash2-tp2` | 262k native, util 0.88, `max-num-seqs 16`, :8100 |
| `nospec-tp2` | no drafter, util 0.94, :8100 — the baseline below |

## Running it as a service

The serving profile sets `--restart unless-stopped` and the container carries a
`/health` healthcheck. Docker never acts on an unhealthy container, so two cron
entries cover the rest:

```cron
# Nightly restart at 04:00 — rebuilds both overlays, waits for /health, warms up.
0 4 * * * { date; cd <recipe> && ./scripts/stop.sh && ./scripts/start.sh; } >> ~/vllm.log 2>&1
# Restart a wedged engine that keeps the port open (unhealthy after ~90 s).
*/5 * * * * [ "$(docker inspect -f '{{.State.Health.Status}}' vllm-dflash2 2>/dev/null)" = unhealthy ] && { date; cd <recipe> && ./scripts/stop.sh && ./scripts/start.sh; } >> ~/vllm.log 2>&1
```

Startup is ~3 min, during which the port refuses connections.

## The two drafters

`incoai/Qwen3.8-27B-DFlash2` is 3.53 GB of bf16.
`maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal` is the same drafter in NVFP4
(1.37 GB), with the activation scales calibrated on the target's own outputs.
Same 512k profile, same target, vLLM v0.28.0, TP=2, fp8 KV, 256 output tokens.
Acceptance in parentheses; concurrent requests share the prompt, so they hit
the prefix cache.

| Scenario | bf16 drafter | NVFP4 drafter |
|---|---|---|
| 1 req, 2k prompt | 139 tok/s (3.24) | **152** (3.59) |
| 1 req, 8k prompt | 115 (3.62) | 115 (3.48) |
| 2 par, 8k prompt | 192 (3.29) | 195 (3.28) |
| 4 par, 8k prompt | 253 (3.23) | **268** (3.58) |
| 8 par, 8k prompt | 257 (3.24) | 258 (3.25) |
| 16 par, 8k prompt | 255 (3.21) | 264 (3.43) |
| 32k cold prefill, TTFT | 6.55 s | 6.53 s |
| KV pool @512k | 648,991 | **702,218** (+8.2%) |

Same prompt at 276,095 tokens (fact planted at 93% depth, retrieved by both):

| | bf16 drafter | NVFP4 drafter |
|---|---|---|
| cold prefill | 111.3 s, 2,480 tok/s | 108.8 s, 2,538 tok/s |
| decode on the cached prefix | 111 tok/s | 113 tok/s |
| acceptance | 4.15 | 4.22 |

The NVFP4 drafter is never slower and its acceptance never drops, which is what
its model card claims and what the KV pool then pays for. The pool gain is
+53k tokens, not the +44% the card reports on a single card: 2.16 GB freed
matter much less against a 649k-token pool spread over two GPUs than against a
90k one. Differences under ~0.2 in acceptance and ~5% in throughput are inside
run-to-run noise here; the KV pool is the reason to prefer it.

## Measured performance

Against no drafter at all (`nospec-tp2`, 262k, `max-num-seqs 16`, util 0.94),
`tools/benchmark_agent.py`, everything on v0.28.0:

| Scenario | no drafter | DFlash2 NVFP4, 512k (default) |
|---|---|---|
| 1 req, 2k prompt | 83 tok/s | **152** |
| 1 req, 8k prompt | 74 tok/s | 115 |
| 4 par, 8k prompt | 232 | 268 |
| 16 par, 8k prompt | 511 | 264 (queued) |
| KV pool | 958,181 @262k | 702,218 @512k |

`max-num-seqs 4` trades aggregate throughput above 4 concurrent for a TPOT that
does not move under load; the drafter loses to plain decoding once the batch is
large, so spec decode here buys latency, not peak throughput.

## Accuracy

Shared suite (`../../tools/run_eval.sh`), card sampling, v0.28.0:

| Check | NVFP4 drafter, 512k | No drafter, 262k |
|---|---|---|
| perplexity canary (5.7k tokens) | ppl 19.5931 | 20.3965 |
| gsm8k_cot_lite (200) | 0.9650 | 0.9550 |

Run: `../../tools/run_eval.sh http://localhost:8000 Qwen3.8-27B-NVFP4`

Quantizing the drafter costs nothing measurable, as expected — the target
verifies every drafted token, so a worse drafter shows up as acceptance, not as
output quality. The canary cannot see the drafter at all (it reads the target's
own prefill logprobs), and it reads 19.5931 here against 19.59 for the bf16
drafter on the previous build: the 512k serving shape is stable across the
version bump. The 262k no-drafter shape is not the same config and is not a
quality comparison — it moved from 19.50 on the previous image to 20.40 here.
gsm8k moved between 0.940 and 0.970 across runs of identical configs, so treat
differences under ~3 points at n=200 as sampling noise and read the canary
instead.

## Configuration notes

| Setting | Value | Why |
|---|---|---|
| `HF_REPO_ID` | `unsloth/Qwen3.8-27B-NVFP4` | quantized `lm_head`, which v0.28.0 accepts |
| `DRAFT_REPO_ID` | `maurienne-ai/…-NVFP4-RTNcal` | 1.37 GB instead of 3.53, +53k KV tokens |
| `GPU_MEMORY_UTILIZATION` | 0.92 | 0.94 serves fine but dies on a `prompt_logprobs` request |
| `MAX_NUM_SEQS` | 4 | verify batch 4×8: flat TPOT, more KV pool |
| `NUM_SPECULATIVE_TOKENS` | 7 | the drafter's block size is 8 |
| `MAX_MODEL_LEN` | 524288 | YaRN 2.0 on the 262k checkpoint |
| `DRAFTER_OVERLAY` | 1 | mandatory past 262k, and for the NVFP4 drafter |

- **v0.28.0 dropped both patches this recipe carried.** PR #52816 merged on
  2026-08-21 and shipped in the 2026-08-26 release, and the merged candidate
  selector no longer refuses a quantized target `lm_head` — the top-K goes
  through `quant_method.apply()` like any other head. vllm-project/vllm#52883 is
  still open upstream but moot on the release.
- **An NVFP4 drafter needs one patch.** After weight loading, the draft head
  precomputes context K/V with a single GEMM fused over every layer's raw
  `qkv_proj.weight` (`qwen3_dflash.py:_build_context_kv_buffers`). For a packed
  NVFP4 weight that tensor is uint8 `[out, in/2]`, and the first profile run dies
  on `mat1 and mat2 shapes cannot be multiplied (8192x5120 and 2560x5120)`. The
  Dockerfile adds a fallback that projects layer by layer through each layer's
  own quantized kernel — same columns, same layout, 5 GEMMs instead of 1, no
  measurable cost at this size — and fails the build loudly if either line moves
  upstream.
- **The drafter overlay does two things.** The drafter ships
  `max_position_embeddings=262144`; a 357k prompt indexes its cos/sin cache out of
  bounds and the run dies on `CUDA error: device-side assert triggered` while
  building attention metadata. `make_drafter_overlay.sh` raises the table to
  524288 and touches nothing else — the drafter attends in a 2048-token sliding
  window, so relative geometry, and acceptance, are unchanged (4.22 measured at
  276k). On the NVFP4 drafter it also rewrites the SGLang-shaped
  `quantization_config`: `producer` is a string there (vLLM reads it as a dict and
  raises `AttributeError`) and `quant_method` says `modelopt`, which would route
  an NVFP4 checkpoint to the FP8 config; the overlay drops `producer` and sets
  `modelopt_fp4`.
- **Utilization is bounded by `prompt_logprobs`, not by serving.** 0.94 passes
  warmup, a 276k prefill and a 16-request burst, and then the perplexity canary
  (5.7k tokens with prompt logprobs, ~0.6 MB of fp32 logits per token) OOMs the
  engine. 0.92 survives the whole toolchain for 30k tokens less pool.
- **The W4A16 drafter still does not load.**
  `syvai/Qwen3.8-27B-DFlash2-W4A16` is compressed-tensors pack-quantized, so its
  layers expose `weight_packed` and no `.weight` at all; the fused-KV fallback
  keys off `.weight` being uint8 and never gets a chance. Fails at load with
  `AttributeError`.
- **LMCache and any KV-connector offload are incompatible with this model.**
  Both integrations turn the hybrid KV cache manager off, and the engine then
  refuses to start: `ValueError: Failed to promote local KV cache specs to one
  unified type.` The model's GDN recurrent state cannot be unified with
  attention KV. Not a tuning problem — there is no flag that avoids it today.
- **A draft-length schedule does not help.**
  `num_speculative_tokens_per_batch_size` `[[1,4,7],[5,8,3],[9,256,1]]` is
  honoured (acceptance falls to 1.9 at 16 concurrent) and buys 2%.
- **Losslessness cannot be checked by comparing text here.** Without any
  drafter, 8 identical greedy requests sent together return 3 different
  completions: this engine is not batch-invariant to begin with.
- Give every experiment its own HF cache. Anything that resolves a repo id
  against the Hub in a shared cache moves `refs/main` to a revision whose weights
  are absent, and an overlay built from it has no `*.safetensors`; both overlay
  scripts refuse to build in that state.

## Files

```
.
├── Dockerfile                    # vLLM v0.28.0 + the fused-KV fallback
├── .env.example                  # defaults (copy to .env); profiles override it
├── cache/huggingface/            # checkpoints + both overlays, mounted (gitignored)
├── models/
│   └── Qwen3.8-27B-NVFP4-yarn512k/config.json   # patched YaRN config (tracked)
├── profiles/
│   ├── dflash2-512k.env          # default: 512k, NVFP4 drafter, restarts, :8000
│   ├── dflash2-bf16draft-512k.env # same on the stock image, bf16 drafter
│   ├── dflash2-latency.env       # 262k native
│   ├── dflash2-tp2.env           # throughput shape, :8100
│   └── nospec-tp2.env            # baseline, no drafter
├── scripts/
│   ├── build.sh
│   ├── start.sh                  # overlays + GPU guard + docker run + warmup
│   ├── stop.sh
│   ├── download_model.sh
│   ├── make_yarn_overlay.sh      # target: 262k -> 512k YaRN
│   ├── make_drafter_overlay.sh   # drafter: position table + quant config
│   └── bench.sh                  # speed suite + acceptance per scenario
├── results/                      # raw bench outputs (gitignored)
└── README.md
```
