# Inkling-2-Mini on Mac Studio: six requests up to 100K tokens

The final run took 305.30 seconds for six requests, down from 703.78 seconds on oMLX 0.8.2.
The [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
engine runs locally with MLX and Metal on an M5 Ultra with 80 GPU cores and
96 GB of unified memory. Its [oMLX-derived code](../../enginetailor/models/inkling2/vendor/VENDOR.md)
does not require a running oMLX server.

- **Engine source**: [`enginetailor/models/inkling2/`](../../enginetailor/models/inkling2/) (Stage-4 qualified native engine in `native.py` and `vendor/`)
- **Target configuration**: [`targets/inkling2-native-m5ultra-v1/`](../../targets/inkling2-native-m5ultra-v1/)
- **Trusted judge**: [`orchestrate/inkling2_native_judge.py`](../../orchestrate/inkling2_native_judge.py)

For the output layer change in trial 61, [follow the implementation into ApxInf](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/docs/PORT-AN-OPTIMIZATION.md).

## Setup & Acceptance Contract

- **Workload**: 6-cell long-context commentary suite (*Wealth of Nations*, chat-templated to **1,024 / 10,240 / 102,400 prompt tokens** × **1,024 / 8,192 output tokens**, batch 1, greedy, fresh KV cache per request).
- **Baseline**: Clean oMLX 0.8.2 server with stock settings (`suite_request_latency_s` = **703.78 s** MTP-off; **718.53 s** MTP-on).
- **Correctness bar**: Independent `native_semantic` verification, 0 garbled outputs, no cell TTFT regression > 2%, and **token-identical greedy outputs** (MTP-on == MTP-off) across all six cells throughout Stage 4.
- **Multi-agent orchestration**: Exercised EngineTailor's heterogeneous agent pool (`codex`, `claude`, and `agy` workers coordinated via `--agent-profile` and Humanize `hmz` task packages).

## Verified Progression (Trusted Judge, Full 6-Cell Suite)

| Stage / Milestone | Judge Trial | Suite Latency (s) | vs oMLX MTP-off (703.78 s) | Speedup |
|---|---:|---:|---:|---:|
| Baseline: oMLX 0.8.2 (MTP-off) | — | 703.78 | — | 1.00× |
| Stage 1–3 qualified tip (native Metal/MLX + MTP) | 58 / 59 | 320.42 | −54.47% | 2.20× |
| Stage 4: Certified q8 `lm_head` screen + exact argmax recheck (`RUNTIME_V_HEAD_SCREEN`) | 61 | 318.12 | −54.80% | 2.21× |
| Stage 4: Verify attention pass-1 `TK=8` + exact `simd_sum` transpose-reduce (`RUNTIME_V_XATTN_STAGE`) | 64 | 310.83 | −55.83% | 2.26× |
| Stage 4: Tiny-kernel latency (permuted loop-mix lanes, register `attn_res`, BF16-transport router) | 66 | 305.91 | −56.53% | 2.30× |
| Stage 4: Prefill glue r2 (vectorized MoE SwiGLU, fused loop-mix tail + RMS, dedup mix head; authored by an `agy` worker) | 69 | 304.46 | −56.74% | 2.31× |
| **Stage 4 final qualification (read-only rerun, GATE + CONTROL PASS)** | **71** | **305.30** | **−56.62%** | **2.31×** |

Three independent full-suite runs on the exact qualified tree measured **304.05 s / 304.46 s / 305.30 s** (0.41% spread).

## Roofline Position

Independent attainable-roofline accounting on the qualified Stage-4 tip shows:

- **1K verify cycle**: 15.78 ms measured vs **13.82 ms attainable** (**87.6%** of attainable roofline; GPU-busy ratio 1.071×).
- **Full 6-cell suite**: 304.05 s measured vs **268.74 s attainable** (**88.4%** of decode-attainable + measured-TTFT floor).
- **Routed MoE experts**: 0.97–1.00× of their parallelism-limited bound; `lm_head` screen at 0.97×.
- Remaining gap is dominated by harness-level MLX command-buffer commit idle (+0.98 ms/cycle at 1K) and sequential online-softmax dependencies under bit-exact MTP acceptance (+0.84 ms/cycle at 100K).

## Curated Recipes

This campaign distilled **29 new transferable recipes** (covering Metal NAX/simdgroup tiling, exact certified quantized argmax screening, M5 Ultra dual-die cross-die coherency, launch-graph dispatch boundary pricing, MLX commit/cache semantics, and MTP depth economics) into [`recipes/INDEX.md`](../../recipes/INDEX.md). Highlights include:

- [`certified-quantized-screen-for-exact-argmax`](../../recipes/certified-quantized-screen-for-exact-argmax.md)
- [`exact-simd-sum-transpose-reduce`](../../recipes/exact-simd-sum-transpose-reduce.md)
- [`exact-latency-fixes-for-tiny-gemv-kernels`](../../recipes/exact-latency-fixes-for-tiny-gemv-kernels.md)
- [`prefill-elementwise-glue-one-pass-exact`](../../recipes/prefill-elementwise-glue-one-pass-exact.md)
- [`g17d-cross-die-handoff-needs-coherent-device`](../../recipes/g17d-cross-die-handoff-needs-coherent-device.md)
- [`dependent-dispatch-boundary-grows-with-grid`](../../recipes/dependent-dispatch-boundary-grows-with-grid.md)
- [`mtp-depth-priced-by-marginal-verify-row`](../../recipes/mtp-depth-priced-by-marginal-verify-row.md)

## Separate serving experiments in ApxInf

The [ApxInf port](../../skills/enginetailor2apxinf/SKILL.md) used different
[serving workloads](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/skills/enginetailor-e2e-pipeline/references/post-migration-serving-stage.md).
The numbers below compare versions of that runtime. They do not contribute
to the 2.31× result above.

| Serving Axis | Before (Post-Port) | After Serving-Stage Optimization | Verification |
|---|---|---|---|
| **Multi-turn prefix reuse** | KV-only `trim_to` stranded 192 `ShortConv` states → greedy drift at char 101 | Atomic `48×4 ShortConv` + `SwaKvSnapshot` checkpoints (`3.83 MB/cp`) → **99.5% hit**, 26K warm TTFT `2.43s → 0.28s` (**8.79×**) | Warm == Cold 100% bit-exact |
| **OpenCode 4-prompt suite (7.3K–15.4K)** | `180.5 tok/s` lossless BF16 (`192.1` Dense Q8) | Fused SIMD `route_topk_slot_m4` (`MIN_ROWS=5`) + contiguous `XATTN` → **194.0 tok/s** BF16 / **202.6 tok/s** Dense Q8 (peak **353.4 tok/s**) | 4/4 FNV-1a bit-exact |
| **128K long context** | `49.42 GB` RAM, `46.59 ms` cycle | 40-visit SWA Ring-KV (`cap=8192`) + ping-pong `uint4` TG-staged `XATTN` → **28.50 GB** (`-20.9 GB`), **34.57 ms** (**−25.8%**, **266.4 tok/s**) | 100% bit-exact |
| **320K memory wall** | `87 GB + 4.4 GB swap` → **1.0 tok/s**, `547s` TTFT | SWA Ring-KV BF16: **35.72 GB (0 swap)**, `125.5s` TTFT (**4.4×**), **126.6 tok/s**; Opt-in `KV_QUANT=q8`: **31.89 GB**, **151.1 tok/s** (`>3.5M` ctx) | 100% token-exact |
| **Non-greedy sampling & tree verify** | Fallback to 1-token sync (`~80 tok/s`) | Deterministic `SplitMix64` Gumbel-Max (**152–160 tok/s** @ 7.3K) + opt-in Top-2 Tree Verify across 192 `ShortConv` + 48 attn visits | `3/3 exact=true`, 4/4 FNV-1a exact |
| **Ragged continuous batching (`B=1..8`)** | Batch-1 only (`80.5 tok/s` MTP-off) | Single-launch `BATCH_IND` ShortConv + shared Dense/LM-Head + deduplicated MoE → **261.1 tok/s** BF16 (**3.24×**) / **276.0 tok/s** Dense Q8 | All slots `bit_exact=true` |

See the [native engine and replay requirements](../TARGET-LIFECYCLE.md#check-an-operator-from-metalinfer). The historical measurements predate the shared-source migration.
