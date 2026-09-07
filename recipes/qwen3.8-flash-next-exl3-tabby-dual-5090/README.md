# TabbyAPI + ExLlamaV3 — Qwen3.8-Flash-Next (EXL3) on dual RTX 5090, up to 500k context

Serve `turboderp/Qwen3.8-Flash-Next-exl3` on two RTX 5090 and 49 GB of system
RAM, in Docker.

The checkpoint is 180B parameters, of which ~51B are a hashed n-gram embedding
table that never touches the GPU and ~121B are the 512 experts per layer. About
5.8B are active per token: 2.7B of routed experts (10 of 512 per layer,
intermediate size 640), 2.1B of gated delta net across 36 of the 48 layers, 0.4B
of sparse full attention across the other 12, and the 0.6B `lm_head`.

The premise came from a post running this checkpoint on 2× RTX 3090 at 4.05bpw
with 28 of 48 MoE layers offloaded to the CPU, for ~33 tok/s and 200k of
context. On 64 GB of VRAM the shape is different: 3.05bpw runs entirely on the
GPUs at 262k, and 4.05bpw reaches **500k of context at ~48 tok/s on prose and
~78 tok/s on code**, with the fact planted at 99% depth still retrieved.

## Requirements

- 2× NVIDIA RTX 5090 (32 GB, sm_120)
- Docker + nvidia-container-toolkit
- 85 GB of disk for 3.05bpw, 108 GB for 4.05bpw
- ~49 GB of system RAM (the n-gram table is read through the page cache)

## Quick start

```bash
cp .env.example .env
./scripts/build.sh                      # tabbyAPI + exllamav3 1.4.8 cu13, ~10 min
./scripts/download_model.sh             # 85 GB for the default profile
./scripts/start.sh                      # default: 3.05bpw at 400k, :8100
./scripts/bench.sh 3.05bpw-400k         # speed suite -> results/3.05bpw-400k/
```

OpenAI-compatible API on `http://<host>:8100/v1`, model id
`Qwen3.8-Flash-Next-3.05bpw`. `./scripts/stop.sh` to stop.

`start.sh` refuses to start while another process holds the GPUs (`FORCE=1`
overrides) and defaults to no restart policy, so a failed experiment cannot loop
against whatever else is serving on the box.

Auth is off by default (`DISABLE_AUTH=true`) because every client here is local.
Turn it back on before the port is reachable by anything else.

## The number that decides everything: weights vs n-gram table

The checkpoint carries a hashed n-gram embedding table of ~51.2B parameters (16
hash heads, ~20M rows each, 160 values per row). ExLlamaV3 never loads it into
VRAM — it reads 16 rows per token straight off the file. So the size that
matters for a VRAM budget is not the branch size:

| Branch | Model weights | n-gram table | On disk |
|---|---|---|---|
| `2.05bpw_h4_ng4` | 36.4 GB | 26.2 GB | 62.8 GB |
| `3.05bpw_h5_ng5` | **52.2 GB** | 32.6 GB | 85.1 GB |
| `4.05bpw_h6_ng6` | **67.7 GB** | 39.0 GB | 107.5 GB |
| `5.05bpw_h6_ng6` | ~79 GB | ~44 GB | 123.3 GB |
| `6.05bpw_h6_ng6` | ~90 GB | ~49 GB | 139.0 GB |

Against ~62 GB of usable VRAM, 3.05bpw fits with room for a large cache and
4.05bpw does not: about 15 GB of experts have to live in system RAM. 5.05bpw and
up are out of reach on this box and were not downloaded. 2.05bpw was not tested
either — 3.05bpw was the floor for this run.

## Profiles

| Profile | Shape |
|---|---|
| `3.05bpw-400k` (default) | 400k, Q8 cache, MTP, 24 experts/layer on CPU |
| `3.05bpw-262k` | native 262k, Q8 cache, MTP, everything on the GPUs — the fast one |
| `3.05bpw-nomtp` | 262k without self-drafting, the MTP baseline |
| `4.05bpw-500k` | 500k, Q8 cache, MTP, 160 experts/layer on CPU, vision tower in RAM |

Every knob is a command-line flag: TabbyAPI derives one argument per config
field, so there is no `config.yml` to keep in sync with the profiles.

## Measured performance

`tools/benchmark_agent.py`, 256 output tokens, warm prefix cache, MTP on.
`solo` is one request, `8 par` is eight concurrent sharing a prompt.

| Config | solo 2k | solo 8k | 8 par | TPOT | Load |
|---|---|---|---|---|---|
| 3.05bpw, 262k, nothing on CPU | **119** | 99.7 | **186** | 7-8 ms | 48 s |
| 3.05bpw, 400k, 24 experts on CPU | 83.6 | 72.1 | 128 | 10 ms | 55 s |
| 3.05bpw, 400k, 64 experts on CPU | 70.0 | 61.3 | 122 | 12 ms | 57 s |

Moving experts to the CPU is the whole cost of the extra context: 262k with
everything resident is 42% faster than 400k with 24 of 512 experts per layer in
system RAM. There is no middle ground — 400k with nothing offloaded loads, and
then dies on the first real prefill (see the notes).

4.05bpw is measured differently because the shared suite reuses one prompt and
the interesting axis on this checkpoint is what kind of text is being generated
(below). Its numbers are in that table.

## Long context

`scripts/probe_longctx.py` builds a prompt that has never been seen (seeded
random word stream), plants one fact at a given depth, and reports the cold
prefill rate, the decode rate on the now-cached prefix, and whether the fact
comes back.

| Config | Prompt | Cold prefill | Decode at depth | Retrieval |
|---|---|---|---|---|
| 3.05bpw, 400k, 24 experts CPU | 34,744 | 2,558 tok/s | 95 tok/s | — |
| 3.05bpw, 400k, 24 experts CPU | 217,470 | 2,690 tok/s | 93 tok/s | OK @93% |
| 3.05bpw, 400k, 24 experts CPU | 404,634 | 3,145 tok/s | 85 tok/s | OK @93% |
| 4.05bpw, 500k, 160 experts CPU | 504,179 | 2,176 tok/s | 49 tok/s | OK @93% |
| 4.05bpw, 500k, 160 experts CPU | 504,179 | 2,201 tok/s | 36 tok/s | **OK @99%** |

The prefill rate does not fall as the prompt grows — the QSA indexer keeps the
12 full-attention layers sparse, and the other 36 are linear. A 404k prefill
takes 129 s, a 504k prefill 232 s.

**No rope scaling is involved.** The checkpoint is native 262k and both
400k and 500k are plain extrapolation: `rope_theta` is 10,000,000, only 25% of
each 256-wide head is rotated, and three quarters of the layers do not use
position embeddings at all. The fact planted at 99% of a 504k prompt — token
position ~499k, 1.9× past the trained window — comes back correctly. A YaRN or
`rope_scale` profile was therefore not added: nothing needed fixing below 512k.

## Prose is slower than code, by a lot

This is the most visible property of the checkpoint in practice. Same server,
same sampling (card defaults), 512 forced output tokens:

| | prose | code |
|---|---|---|
| 3.05bpw 262k, MTP | 93-104 tok/s | 149-169 tok/s |
| 3.05bpw 262k, no MTP | 75.5 tok/s | 96.4 tok/s |
| 4.05bpw 500k, MTP (median of 3) | 48.1 tok/s | 77.7 tok/s |

The MTP head is most of it: acceptance runs 28-35% on prose and 63-92% on code.
Predictable text drafts well, and speculative decoding converts that directly
into tokens per second. But the gap does not vanish with the drafter turned off
— 75.5 against 96.4, still 28% — so part of it is the model itself, not the
speculation.

It is **not** the n-gram table being read from disk, which was the obvious
suspect. Setting `ngram_ram: true` pins all 32.6 GB of it in system RAM and
changes nothing measurable (prose 88-101, code 154). With 34 GB of page cache
available the table was already resident; the flag only matters on a box that
cannot spare the RAM for the page cache to hold it.

Treat any single decode number from this model as a sample, not a measurement.
Three runs of the same prose prompt on the same server spanned 38.8 to 55.1
tok/s.

## Accuracy

`tools/run_eval.sh`, card sampling, 200 questions:

| Check | 3.05bpw | 4.05bpw |
|---|---|---|
| gsm8k_cot_lite (200) | 0.9800 ±0.0099 | 0.9600 ±0.0139 |

Read that as a tie, not as 3.05bpw winning. Two points at n=200 is inside the
combined error bars, and the same task moved by three points between runs of
identical configs on the other recipes in this repo. What it does rule out is
3.05bpw being visibly damaged relative to 4.05bpw on this kind of task.

The shared perplexity canary does not run against this engine: it needs prompt
logprobs (`echo=true, logprobs=1`), which TabbyAPI does not implement. That
removes the cheap, deterministic quality signal the other recipes rely on — the
one measurement that would actually separate two quantizations of the same
checkpoint. Until something replaces it, prefer the KLD curves on the quant's
own model card over anything measured here.

Vision and tool calling both verified (`tools/test_vision.py`,
`tools/test_tool_call.py`).

## Configuration notes

| Setting | Value | Why |
|---|---|---|
| `CACHE_MODE` | `8,8` | Q8 floor; the cache is cheap on this architecture anyway |
| `AUTOSPLIT_RESERVE` | `1024 1024` | without it the autosplit leaves 79 MB free and prefill OOMs |
| `CHUNK_SIZE` | 2048 | 512 costs 42% of the prefill rate |
| `CPU_MOE_SPLIT_EXPERTS` | 24 (3.05bpw) / 160 (4.05bpw) | the minimum that loads; every extra expert costs decode |
| `CPU_MOE_THREADS` | 16 | 18 (every vCPU) is 30% slower |
| `DRAFT_MODE` | `mtp` | +31% on prose, +66% on code |
| `TOOL_FORMAT` | `qwen3_coder` | without it tool calls come back as plain content |

- **The KV cache is not the constraint here, the weights are.** Twelve of the 48
  layers do full attention with 2 KV heads of 256 dims; the other 36 are gated
  delta net with a fixed-size state. That is ~24 KB per token in fp16, ~12 KB at
  Q8 — 500k of context costs about 7.5 GB. On a dense model of this class the
  cache alone would not fit on the box.
- **Fitting the cache is not the same as being able to prefill.** 3.05bpw at
  400k with nothing offloaded loads fine and reports healthy: autosplit packs it
  to within 79 MB of both cards. The first 32k prompt then dies on
  `torch.OutOfMemoryError: Tried to allocate 80.00 MiB` inside the
  hyper-connection mixer. `AUTOSPLIT_RESERVE` is what makes the failure happen at
  load time instead, and once it is set the same config refuses to load at all —
  which is the correct answer. Some weights have to leave the GPU.
- **`CPU_MOE_SPLIT_EXPERTS` is bisected downward, not guessed.** At 4.05bpw and
  500k: 128 and 144 fail to load, 160 loads with 60.6 GB of VRAM in use. At
  3.05bpw and 400k, 24 is enough and 64 costs another 16% of decode for nothing.
  Lower it until the load fails, then step back up.
- **`cpu_moe_threads` has a ceiling below the core count.** 18 threads on 18
  vCPUs drops prose from ~48 to 30 tok/s: the CPU expert workers starve the
  process doing everything else. 10 and 16 measure the same, well inside the
  run-to-run spread.
- **`ngram_ram` buys nothing when the page cache can hold the table.** 32.6 GB of
  RSS for a result inside the noise. The default (stream from disk) is right on
  any box with the RAM free.
- **The first request after a load is not slow, it is catastrophic.** 0.7 tok/s
  against 209 tok/s warm, because nothing of the n-gram table is in the page
  cache yet. `start.sh` fires one request before returning; that is enough for a
  smoke test but not to warm 32 GB of table. Benchmark on the second pass.
- **`vision_offload` is nearly free here.** The tower is small and moving it to
  pinned host memory frees enough VRAM to matter when the expert split is being
  bisected. Vision still answers correctly with it on.
- **TabbyAPI separates SSE events with `\r\n\r\n`.** vLLM and SGLang use `\n\n`.
  The shared benchmark client split on `\n\n` only and saw zero tokens on every
  request while the server logs showed them being generated normally; it now
  normalizes CRLF. Same pass added `min_tokens`, because `ignore_eos` maps to
  `ban_eos_token` on this backend, which bans the primary EOS only — the Qwen
  checkpoint stops on `<|im_end|>` after one token regardless.
- **`--reasoning` and `--tool-format` are off by default.** Without them the
  `<think>` block and the `<tool_call><function=…>` payload are both returned as
  plain assistant content, and `tools/test_tool_call.py` fails with no
  `tool_calls` in the response.
- **The 2.05bpw branch was not measured.** 36.4 GB of weights would leave ~25 GB
  for the cache with nothing offloaded, which is the only shape on this box that
  reaches 400k+ *and* keeps every expert on the GPU. It is the obvious next test.

## Files

```
.
├── Dockerfile                      # tabbyAPI at a pinned commit + exllamav3 1.4.8 cu13
├── .env.example                    # defaults (copy to .env); profiles override it
├── cache/models/                   # quant branches, mounted at /app/models (gitignored)
├── profiles/
│   ├── 3.05bpw-400k.env            # default
│   ├── 3.05bpw-262k.env            # nothing on the CPU, the fast shape
│   ├── 3.05bpw-nomtp.env           # MTP baseline
│   └── 4.05bpw-500k.env            # 500k, 160 experts per layer in RAM
├── scripts/
│   ├── build.sh
│   ├── download_model.sh           # one branch per call, --revision
│   ├── start.sh                    # GPU guard + docker run + warmup
│   ├── stop.sh
│   ├── bench.sh                    # shared speed suite
│   └── probe_longctx.py            # cold prefill, retrieval at depth, decode on the prefix
├── results/                        # raw bench outputs (gitignored)
└── README.md
```
