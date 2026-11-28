---
id: geglu-frontend-fusion-sm87-compute-floor
op: gemm.projection
technique: fused-geglu-gate-up-epilogue
bottleneck: compute-bound
hardware: sm_87 (Jetson Orin), torch 2.11+cu130, Triton 3.6
regime: frozen HF-transformer prefill (large-M=968), Gemma-2B L-stage MLP, bf16
verdict: ANTI
effect: fused gate+up GeGLU (gelu_tanh*mul epilogue) tops out at 1.02x the inductor two-GEMM+pointwise path on the (968,2048,16384)x2 shape — BELOW the 1.2x microbench filter; wired under STAGES=LA it regresses e2e to 1300 ms (0.264x). Tip unchanged at 342.7 ms.
evidence: microbench median-25 warm on the leased sm_87 box 2026-07-24; gate_pi05 default (down) relerr 5.859e-3 PASS @ bar 8e-3, unchanged; kill-switch (off) 385.6 ms. Numbers in runs/pi05-enginetailor-orin-bf16-swiglu/RESULT.md
source: task/pi05-enginetailor-orin-bf16-swiglu 2026-07-24
date: 2026-07-24
model-scope: any gated-MLP front-half (SwiGLU/GeGLU) whose two projection GEMMs already run near the hardware bf16 compute peak; the failure is bandwidth-vs-compute ratio specific, not model specific
preconditions: measure the two projection GEMMs' achieved TFLOP/s AND the standalone gelu/silu*mul pointwise share FIRST — the epilogue-fusion ceiling is (gemm+pointwise)/gemm; on sm_87 the gate/up GEMMs are already ~95% peak (27.8/27.3 TFLOP/s) and inductor already fuses the pointwise to 0.62 ms = 11.6% of the 5.30 ms front-half, so the ceiling is only 1.111x — a *free* epilogue cannot clear a 1.2x fuse filter. This inverts the SM100 gemm-swiglu-epilogue-fusion WIN (-9.6%), where the GEMM was far faster (higher TFLOP/s) so the pointwise was a larger removable fraction.
failure-modes: (1) a two-accumulator fused kernel doubles register pressure and sinks the GEMM below cuBLAS (0.980x); (2) the interleaved single-accumulator kernel keeps register pressure normal (GEMM ~matches cuBLAS) but the strided split-store eats the epilogue saving (1.018x); (3) swapping the whole nn `mlp` module (not just a leaf proj) breaks the STAGES=LA inductor L-prefix compile — graph-break/recompile pathology regresses e2e to 0.264x; a tanh.approx epilogue lowering (epilogue-transcendental-lowering) cannot help because the limiter is the GEMM/store, not the epilogue instruction count
transfer:
---

**On a bandwidth-starved compute-bound box (Orin sm_87, ~110 GB/s effective /
~28 TFLOP/s bf16), fusing a gated-MLP front-half's activation into the GEMM
epilogue cannot beat inductor — the two projection GEMMs are already at the
compute peak and the only removable work (the pointwise round-trip) is too small
a fraction to clear the ≥1.2× fuse filter.**

This is the negative image of the SM100 SwiGLU-epilogue WIN
([gemm-swiglu-epilogue-fusion](gemm-swiglu-epilogue-fusion.md), −9.6%). The
mechanism is identical — delete the standalone `act(gate)*up` kernel by computing
it from the GEMM accumulators and storing only the `[M, I]` product. What flips
the sign is the **GEMM-to-pointwise time ratio**, which is a property of the
hardware's compute:bandwidth balance, not the model:

| | SM100 (WIN) | Orin sm_87 (STOP) |
|---|---|---|
| gate/up GEMM achieved | high TFLOP/s, GEMM ≈ 0.82 ms | 27.8/27.3 TFLOP/s ≈ 95% peak, GEMM = 4.70 ms |
| standalone pointwise | ~0.11 ms/layer, ~12% of two-kernel | 0.62 ms/layer (inductor), 11.6% of front-half |
| epilogue-fusion ceiling | ~1.20× | **1.111×** |
| measured fused kernel | 1.20× → default-ON | 1.018× → **STOP** |

The discipline that turns this into a fast STOP instead of a wasted wiring cycle:
**measure the ceiling before writing the kernel.** The ceiling is
`(t_gemm + t_pointwise) / t_gemm`. If it is below the fuse filter (here 1.2×,
the bar the [down_proj WIN](bf16-gemm-nt-largek-sm87-cublas-fallback.md) set),
no epilogue — however cheaply lowered — can pass, because the epilogue's best
case is *free* (it only removes `t_pointwise`). Confirm the two projection GEMMs
are near peak first (`achieved TFLOP/s` vs a `--calibrate` peak); if they are,
the front-half is at the bf16 compute floor and the lever is dead until a
GEMM that beats cuBLAS on that shape appears, or quant/fp8 is permitted.

Reopens if: a bf16 GEMM beats cuBLAS on the `(968,2048,16384)` shape (unlike the
large-K `down_proj`, this small-K shape has no cuBLAS deficit to exploit), or the
accept precision moves to fp8/int8 (out of scope for this bf16 task).
