# MiniMax-H3 on Mac Studio: when weight loading dominates

Six 22-frame shots took 240.01 seconds instead of 336.41 seconds. A separate
107-frame shot took only 2.92% less time. Preparing weights once saved more
on short shots because loading accounts for a larger share of their runtime.
The experiment record covers both workloads.

The [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) engine builds
on Salvatore Sanfilippo's [h3.c](https://github.com/antirez/h3.c) (MIT).
Both versions ran on an M5 Ultra with 80 GPU cores and 96 GB of unified memory.

- **Engine source**: [`enginetailor/models/minimax_h3/`](../../enginetailor/models/minimax_h3/) (vendored `h3.c` in `vendor/h3c/`)
- **Target configuration**: [`targets/minimax-h3-native-m5ultra-v1/`](../../targets/minimax-h3-native-m5ultra-v1/)
- **Trusted judge**: [`orchestrate/minimax_h3_judge.py`](../../orchestrate/minimax_h3_judge.py)

## Setup & Acceptance Contract

- **Workload**: 6-shot drama video + audio suite (`s1-establish` through `s6-night`, 22-frame judged cells) plus a production-length milestone (`m4-water-107`, 1344×768×107 frames).
- **Baseline**: Upstream `antirez/h3.c` at `8974cc05` plus a single determinism bugfix (D1: missing `threadgroup_barrier` in `h3_gqa_causal_bf16`, verified zero speed impact and eliminating cross-run drift).
- **Correctness bar (Layer E)**: **Bit-exact** frames and PCM audio on every judged run of every cell against frozen baseline captures.
- **Measurement**: Independent trusted judge (`minimax_h3_judge.py`), paired AB/BA trials against the pinned baseline binary, with twice-repeated deterministic `prepare` verification and tree guards.

## Verified Progression (Trusted Judge, Paired AB/BA)

| Milestone | Judge Trial | Candidate / Baseline (s) | Change | Bit-Exact |
|---|---:|---:|---:|:-:|
| A/A calibration (baseline vs itself) | 1 | 343.64 / 344.03 | −0.11% | ✓ |
| DiT core load behind encoders | 4 | 314.57 / 340.55 | −7.63% | ✓ |
| + Offline AdaLN schedule tables (`--enginetailor-prepare`) | 7 | 284.96 / 341.11 | −16.46% | ✓ |
| + Offline int8 DiT weight preparation | 9 | 264.93 / 338.11 | −21.64% | ✓ |
| + Background 8 MiB `pread` residency warm-up | 12 | 257.84 / 335.83 | −23.22% | ✓ |
| + `fl2va` condition VAE encode overlapped with vision → text | 14 | 247.86 / 336.60 | −26.36% | ✓ |
| + Recycled Qwen text-encoder weight buffers (integrated tip) | 20 | 242.15 / 336.99 | −28.14% | ✓ |
| **Final qualification (read-only rerun on exact tip)** | **23** | **240.01 / 336.41** | **−28.66% (1.40×)** | **✓** |
| Production milestone `m4-water-107` (1344×768×107) | 24 | 538.19 / 554.35 | −2.92% | ✓ |

Per-cell final qualification (trial 23): `s1` −34.68%, `s2` −32.03%, `s3` −32.32%, `s4` −18.92%, `s5` −31.45%, `s6` −32.11%. Peak physical footprint: 20.26 GB (0.0 GB swap growth).

## What Changed (All Byte-Preserving, Inside `vendor/h3c/`)

1. **Background DiT core load**: Runs text-independent int8 weight preparation and AdaLN schedule setup on a background thread behind the VAE, vision, and text encoders.
2. **Deterministic offline preparation (`h3 --enginetailor-prepare`)**: Materializes AdaLN schedule tables (1.55 GB) and int8 DiT weights (20.8 GB) once per build; runtime verifies fingerprint match and falls back to in-process computation otherwise.
3. **Background 8 MiB `pread` walk**: Brings prepared weight files into page cache before denoising starts.
4. **Overlapped `fl2va` VAE encoding**: Executes condition VAE encoding concurrently with the dependent vision → text encoder chain.
5. **Recycled text-encoder weight buffers**: Reuses one weight-buffer set per prefetch slot instead of allocating ~47 GiB of fresh buffers per process.

## Key Lessons & Curated Recipes

- **Fixed I/O cost dominated 22-frame latency**: Each process previously read ~119 GiB on a 96 GB host. Removing 24 GiB of redundant weight reads eliminated both I/O latency and cross-process page-cache order bias.
- **Byte-exact ceiling at production length**: On 107-frame production video, denoise (73.7% int8 NAX GEMM, 23.7% MPSGraph SDPA) and video VAE decode (95.8% MPSGraph) dominate; further gains require an oracle-referenced numeric gate rather than bit-exact Layer E.
- **5 new recipes** distilled into [`recipes/INDEX.md`](../../recipes/INDEX.md):
  - [`checkpoint-derived-tables-prepared-offline`](../../recipes/checkpoint-derived-tables-prepared-offline.md)
  - [`concurrent-gpu-work-during-diffusion-determinism-risk`](../../recipes/concurrent-gpu-work-during-diffusion-determinism-risk.md)
  - [`local-paired-setup-gains-do-not-transfer-to-judge`](../../recipes/local-paired-setup-gains-do-not-transfer-to-judge.md)
  - [`mapped-prepared-weights-first-touch-in-consumer`](../../recipes/mapped-prepared-weights-first-touch-in-consumer.md)
  - [`streaming-loader-recycle-layer-buffers`](../../recipes/streaming-loader-recycle-layer-buffers.md)

See the [native build instructions](../TARGET-LIFECYCLE.md#check-an-operator-from-metalinfer). The original campaign records are private.
