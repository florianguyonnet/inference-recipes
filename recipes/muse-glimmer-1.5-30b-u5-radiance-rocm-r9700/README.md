# Radiance + Muse-Glimmer-1.5-30B (u5 + DFlash2) on the Radeon AI PRO R9700

Serve [`Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance`](https://huggingface.co/Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance)
(`muse15-u5.rad`, 5-bit `u5` trunk + rotated-int8 DFlash2 drafter + adapted `muse15.jinja`, converted from Meta's full-precision `meta-models/Muse-Glimmer-1.5-30B` + `-assistant`)
via `stilldeadcode/radiance` on a single **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB VRAM).

## Measured performance (2026-12-19, single R9700)

`./scripts/smoke.sh`, `muse15-u5.rad`, `max-model-len: 524288`, `kv-cache-dtype: i8`, `mm-max-patches: 0`:

| Metric | Radiance (`spec=15`, `fixed`, `embd=vram`) | Radiance (`spec=7`, `adaptive`, `embd=ram`) | llama.cpp (Meta QAD INT4, `n=15`) |
|---|---:|---:|---:|
| Load time | 39 s | 47 s | **8 s** |
| Prefill (~4.7k tok) | **2 536 tok/s** (TTFT 1.84 s) | **2 544 tok/s** (1.83 s) | 1 319 tok/s (3.41 s) |
| Code decode (512 tok) | **145.6 tok/s** (3.65 s) | 122.8 tok/s (4.30 s) | **156.2 tok/s** (3.40 s) |
| Tool call (`get_weather`) | **118.3 tok/s** (1.84 s) | 69.2 tok/s (4.00 s) | 108.6 tok/s (2.35 s) |
| KV cache pool (VRAM) | **996 736 tok** (`6.75 GiB` `i8`) | **1 582 576 tok** (`10.32 GiB` `i8`) | 524 288 tok (`f16`) |
| VRAM split | `22.34 GiB` weights + `6.75 GiB` KV | `19.83 GiB` weights + `10.32 GiB` KV | `26.7 GiB` total (incl. vision) |
| Host RAM used | **5.1 / 30 GiB** (`25 GiB` available) | 7.6 / 30 GiB | 3.9 / 30 GiB |

## Quick start

```bash
cp .env.example .env
docker pull stilldeadcode/radiance
./scripts/download_model.sh      # pulls muse15-u5.rad (25.73 GiB) + muse15.jinja
./scripts/start.sh -d            # generates cache/config/radiance.yaml and starts on :8000
./scripts/smoke.sh               # runs warmup, code-512, prefill-4.8k, tool-call + VRAM report
./scripts/start.sh --stop        # stops container and frees VRAM
```

Optional kernel auto-tuning (writes `cache/tune/*.tune`, mounted automatically by `start.sh`; on a single R9700 the stock `libr4d` kernels are already at the ~640 GB/s GDDR6 bandwidth ceiling):

```bash
./scripts/tune.sh
```

## Files

```
.
├── .env.example
├── cache/
│   ├── config/                  # generated radiance.yaml (gitignored)
│   ├── models/                  # muse15-u5.rad + muse15.jinja (gitignored)
│   └── tune/                    # optional rad-tune cache (gitignored)
└── scripts/
    ├── download_model.sh        # downloads .rad + .jinja via container curl (resume-safe)
    ├── start.sh                 # GPU guard + docker run radiance (foreground / -d / --stop)
    ├── smoke.sh                 # /v1/models wait + code/prefill/tool-call bench + VRAM/RAM
    └── tune.sh                  # optional rad-tune sweep for local GPU
```
