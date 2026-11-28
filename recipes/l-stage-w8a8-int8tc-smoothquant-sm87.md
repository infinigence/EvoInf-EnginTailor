---
id:          l-stage-w8a8-int8tc-smoothquant-sm87
op:          gemm.projection
technique:   w8a8-int8-tensorcore-smoothquant
bottleneck:  compute-bound
hardware:    jetson_orin (sm_87, Ampere; INT8 TC yes, NO FP8 TC; torch._int_mm CUBLAS_STATUS_NOT_SUPPORTED)
regime:      pi05 VLA L-prefill (Gemma-2B prefix), B=1, dense M=968, 18 layers, gate/up/down MLP GEMMs
verdict:     CONDITIONAL
effect:      L-prefill INT8-TC W8A8 cuts compute hard (all-layer gate/up/down e2e 305.1->251.2 ms, -53.9 ms/-17.7%) but full-depth is UNFAITHFUL (e2e action relerr 2.54e-2 > both the 8e-3 stock gate AND the 2e-2 owner bar); SmoothQuant + a selective role/layer mask recovers faithfulness to the 2e-2 owner bar (recommended gate,up,down skip2 = 260.8 ms / -44.4 ms / -14.5% @ 1.37e-2) but NO config reaches the un-editable 8e-3 stock gate (best gate,up = 1.07e-2) -> ENABLE default-OFF, cannot flip default-ON
evidence:    microbench INT8-TC beats bf16 on real M=968 L GEMMs (gate 1.34x/up 1.29x/down 3.78x gemm-only); SmoothQuant α=0.5 recovers per-GEMM relerr <=1.6e-2; enginetailor.models.pi05.gate quant-OFF byte-identical 3.906e-3 PASS + negative-control convicts; quant-ON e2e action relerr is the razor (non-monotonic, error can cancel)
source:      runs/pi05-enginetailor-orin-l-w8a8
date:        2026-07-26
model-scope: PaliGemma-2B language prefix, gelu_pytorch_tanh MLP, hidden 2048 / intermediate 16384
preconditions: the L GEMMs are COMPUTE-bound at the sm_87 bf16 ceiling (nsys: L = 54% of GPU-busy at ~24-27 TFLOP/s), so weight-only quant CANNOT help (byte-cut does not cut compute) — only running the GEMM on the Ampere INT8 tensor cores with BOTH operands int8 (W8A8, int32 accumulate) cuts compute; the only INT8-TC route on this box is a self-written Triton tl.dot(out_dtype=int32) (torch._int_mm = CUBLAS_STATUS_NOT_SUPPORTED); a dequant-FUSED epilogue (per-token act scale x per-out-channel weight scale) — no naive _int_mm; the e2e model gate is the accept authority
failure-modes: naive per-token W8A8 is UNFAITHFUL on the net-positive roles (gate 9.2e-2 / up 9.0e-2 / down 3.6e-2, all >> 2e-2) because the error is ALL in the activation (weight-only int8 floor is <1e-2) — Gemma hidden states have large per-channel activation outliers that crush per-token int8 resolution; the fix is SmoothQuant (migrate outliers to the weight, folded into the norm so gate/up share one scale + one act-quant); dynamic per-token act-quant done in torch (multi-kernel) ERASES the GEMM win (int8_full > bf16) — must be a fused single-pass kernel; the razor is the composed e2e action relerr (L feeds all 10 denoise steps), NOT the per-GEMM relerr; the STOCK gate bar is hardcoded 8e-3 (the owner 2e-2 quant-ON bar cannot be dialed into the gate)
---

## Mechanism

The π₀.₅ Orin tip (~304 ms) is fully GPU-bound; nsys attributed **~54 % of
GPU-busy to the L-prefill (Gemma-2B) GEMMs**, which run at the **sm_87 bf16
compute ceiling** (~24–27 TFLOP/s, ~40 % of theoretical — Ampere embedded tensor
cores don't reach peak). Unlike the A-stage (HBM-weight-reload bound → weight-only
int8 won), the L GEMMs are **compute-bound**, so a weight byte-cut does nothing.
To cut L compute you must run the GEMM on the **Ampere INT8 tensor cores**, which
requires BOTH operands int8: **W8A8** (int8 weight + int8 activation, int32
accumulate), then dequant by the per-token activation scale × per-output-channel
weight scale in the epilogue.

`torch._int_mm` is `CUBLAS_STATUS_NOT_SUPPORTED` on this Orin cuBLASLt build, so
the INT8-TC path is a **self-written Triton** `tl.dot(a_i8, w_i8.T,
out_dtype=tl.int32)` (mma.m16n8k32.s8) with the dequant folded into the fp32
epilogue.

## The razor: activation outliers, and SmoothQuant recovery

Microbench on the REAL M=968 L shapes (per-GEMM max-relerr vs bf16 F.linear):
naive per-token W8A8 is net-positive (gate 1.34× / up 1.29× / down 3.78×
gemm-only) but **UNFAITHFUL** — gate 9.2e-2, up 9.0e-2, down 3.6e-2 (all ≫ the
2e-2 bar). Decomposition shows the error is ENTIRELY in the activation
(weight-only int8 floor is <1e-2); Gemma hidden states carry large per-channel
outliers that crush per-token int8 resolution.

**SmoothQuant (α=0.5)** migrates the activation outliers into the weight via a
per-input-channel scale `s` (`x' = x/s`, `W' = W*s`; `x'@W'.T == x@W.T` exactly),
folded into the preceding norm so gate & up (shared input) use ONE `s` and ONE
act-quant. That recovers per-GEMM relerr to gate ≤1.6e-2 / up ≤1.5e-2 /
down ≤1.1e-2 across layers, net-positive with a FUSED act-quant.

## §4 e2e verdict: ENABLE (default-OFF)

Same-session paired A/B (candidate e2e, median-of-15), tip = 305.1 ms:

| config | e2e relerr | 8e-3 gate | 2e-2 owner | e2e ms | Δ |
|---|---|---|---|---|---|
| gate,up,down all | 2.54e-2 | FAIL | FAIL | 251.2 | −53.9 (−17.7%) |
| gate,up,down skip2 | 1.37e-2 | FAIL | PASS | 260.8 | −44.4 (−14.5%) |
| gate,up all | 1.07e-2 | FAIL | PASS | 264.3 | −40.8 (−13.4%) |

Every masked config is well past the ≥5%/≥20 ms speed bar, but the **stock
`enginetailor.models.pi05.gate` hardcodes 8e-3** and does not read `ENGINETAILOR_PI05_QUANT_RELERR_BAR`, so
no quant-ON config can flip default-ON without a tip gate regression. Ships
env-gated **default-OFF**; the default (bf16) path is byte-identical and gate-green.
The razor is non-monotonic and error can cancel (a fragile 7.81e-3 appeared only
when the *less*-faithful cuBLAS down cancelled the quant error — not robust). To
reach the 8e-3 stock gate for a default-ON WIN: per-group (g=128) weight int8
(probe: SQ.7+g128 per-GEMM ≤1.24e-2) or a per-layer faithful-subset search.

## §5 Rung C role subsets (cold-200 #11) — STILL STOP for the WIN

Rungs A (g128) and B (hot-layer) STOPped; Rung C splits by **role**. Two walls now
close the 8e-3 box for **every** subset:

1. **The tip moved to the gate edge.** A-quant int8 is now **default-ON** in the
   tip (it was bf16-A ≈3.9e-3 at #8), so the tip candidate-vs-oracle is **7.812e-3**
   — <0.19e-3 of headroom under the un-loosened 8e-3 gate. Any compute-cutting
   L-quant overshoots by construction.
2. **`down` is the razor but carries little speed.** down-only = 2.5–3.7e-2 (≫8e-3)
   yet only −8…−11 ms; the wide-N `gate/up` carry −24…−36 ms but floor at
   0.98–1.56e-2. Non-additive: `gate,down` (1.758e-2) < `down` (2.539e-2) < `up,down`
   (3.320e-2); layer-drop is non-monotonic (`gate,up` skip6 1.172e-2 > skip2 9.766e-3).

Frontier (compile-ON same-session paired A/B, tip ≈300–303 ms):

| role | layers | α | e2e relerr | 8e-3 | 2e-2 | Δ e2e |
|---|---|---|---|---|---|---|
| down (C1) | skip2/all | 0.5 | 2.539e-2 / 3.711e-2 | ✗ | ✗ | −8…−11 ms |
| gate,up (C2) | skip2 | 0.5 | 1.172e-2 | ✗ | ✓ | −24…−26 ms |
| gate,up (C2) | all | 0.5 | 1.562e-2 | ✗ | ✓ | −35.8 ms |
| **gate,up (C2)** | **skip2** | **0.6** | **9.766e-3** | ✗ | ✓ | **−25.7 ms / −8.5%** |
| up,down (C3a) | skip2 | 0.5 | 3.320e-2 | ✗ | ✗ | −27.4 ms |
| gate,down (C3b) | skip2 | 0.5 | 1.758e-2 | ✗ | ✓ | −28.4 ms |
| gate,up,down | skip2/all | 0.5 | 2.539e-2 / 5.078e-2 | ✗ | ✗ | −38…−49 ms |

**No cell is (≤8e-3 AND ≥20 ms) → STOP for the WIN.** Rung C's deliverable: the
**down-free `gate,up`** subset is the faithful-and-fast split the layer mask (Rung
B) could not isolate — α0.6 skip2 = 9.766e-3 ≤2e-2 at −25.7 ms/−8.5%, the **only**
subset still ≤2e-2 at the current A-quant-ON tip (the #8 full set now breaks 2e-2).
Recommended ENABLE opt-in `ENGINETAILOR_PI05_QUANT_L=gate,up` (α0.6). Verified under the real
gate: that config stage-2 FAILs at 9.766e-3, so it correctly cannot flip default-ON.
Reopen if the gate relaxes to 2e-2 (then `gate,up` α0.6 is the down-free WIN) or the
tip baseline drops below 7.8e-3. Source: `runs/pi05-enginetailor-orin-l-w8a8-rolesubset`.
