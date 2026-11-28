# Case Study: Inkling-2-Mini 100K-Context Native Engine on Apple M5 Ultra

This case study documents a four-stage EngineTailor campaign optimizing
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
on an Apple M5 Ultra (80 GPU cores, 96 GB unified memory, Metal 4), running a
standalone MLX/Metal native engine derived from Apache-2.0 oMLX 0.8.2 with zero
external server dependency at runtime.

- **Engine source**: [`enginetailor/models/inkling2/`](../../enginetailor/models/inkling2/) (Stage-4 qualified native engine in `native.py` and `vendor/`)
- **Target configuration**: [`targets/inkling2-native-m5ultra-v1/`](../../targets/inkling2-native-m5ultra-v1/)
- **Trusted judge**: [`orchestrate/inkling2_native_judge.py`](../../orchestrate/inkling2_native_judge.py)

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
