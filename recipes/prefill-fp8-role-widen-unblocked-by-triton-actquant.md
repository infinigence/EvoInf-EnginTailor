---
id: prefill-fp8-role-widen-unblocked-by-triton-actquant
op: gemm.projection
technique: kernel-substitution
bottleneck: compute-bound
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: prefill B=1 T=4096, declared prefill-fp8 board, graph capture
verdict: CONDITIONAL
effect: C3/C4 "rowwise _scaled_mm fp8 is 0.72-0.88x bf16 on skinny o/down/gdn @M=4096 -> STOP role-widening" was measured with the torch amax/divide/cast act-quant; the C6 Triton per-token act-quant (already on tip) FLIPS it -> all 4 skinny roles 1.73-1.96x bf16 @M=4096 (microbench). Razor-safe widened opt-in board mlp_gate_up(skip L15)+gdn_out+gdn_qkv gates 127/128=99.2% (== bf16) and delivers PP@4k +18.9-31.9% vs tip bf16 same-session (2 orderings) and +30.1% over the gate_up-only board; decode 85.3 vs 84.7 tok/s (no gen regression). No NEW vendored GEMM was needed: rowwise torch._scaled_mm (cuBLASLt fp8, sm_120-legal) + in-repo Triton act-quant IS the fast sm_120 fp8 GEMM
evidence: runs/prefill-fp8-gemm-vendor-sm120/ (microbench_roles_M4096.log, pp_bf16_*/pp_fp8board_*, pp_fp8_gateup_only.log, gate_final_board.log 127/128, gate_final_negctrl.log 111/128); enginetailor.tools.fp8_role_microbench
source: task/prefill-fp8-gemm-vendor-sm120 RESULT.md (cell 7, C7)
date: 2026-07-25
model-scope: hybrid decoder (Gated-DeltaNet linear-attn + periodic full-attn), full_attention_interval=4
preconditions: declared prefill-fp8 board (opt-in, default stays bf16), C6 Triton act-quant present (ENGINETAILOR_FP8_ACT_QUANT auto->triton when sgl_kernel absent), ENGINETAILOR_FP8_GEMM=rowwise pinned (deepgemm/sgl_kernel absent), sm_120, per-role layer-mask env wired, teacher-forced gate is the acceptance authority
failure-modes: (1) benchmarking fp8 skinny roles with the torch act-quant fallback -> reproduces C3's 0.74/0.79/0.88x SLOWER and wrongly STOPs role-widening; (2) razor budget is only ~1 extra flip vs bf16's 127/128, and role flips are NON-MONOTONIC — gdn_out is free (127), gdn_qkv alone 126, gate_up(skipL15) 126, but gate_up(skipL15)+gdn_out+gdn_qkv composes back to 127 while gdn_out+gdn_qkv (no gate_up)=125 and clean4=125; must gate the exact composed board, never assume additivity; (3) mlp_down hot layer is in 0-11 (not 12-23), full_o/gate_up hot layer is L15 — masks are tip/model-specific, re-bisect per tip; (4) 8GB PP has huge run-to-run spread (bf16 7825-8637, fp8 6783-11831) — trust same-session ratios, not absolutes
---

## Mechanism

The C7 precondition to reopen prefill-fp8 role-widening on Qwen3.5-2B/sm_120 was
stated (C3/C4) as "need a faster fp8 GEMM that beats bf16 on skinny q/o/down/GDN
shapes; rowwise `_scaled_mm` is 0.72-0.88x bf16 (SLOWER) so widening is a STOP".

Re-measuring on the **post-C6 tip** falsifies that STOP. The C3 microbench
implicitly charged the **torch amax/divide/cast act-quant** to every skinny fp8
GEMM. C6 (`prefill-fp8-triton-fused-act-quant`) replaced that with a one-pass
Triton per-token e4m3 quant (39.7x op-level). With it, the fp8 GEMM roles at
M=4096 flip from slower to faster:

| role (M=4096) | ACT_QUANT=torch (C3) | ACT_QUANT=triton (C6 tip) |
|---|---|---|
| full.o (K2048 N2048)        | 0.74x | **1.76x** |
| mlp.down (K6144 N2048)      | 0.79x | **1.93x** |
| gdn.in_proj_qkv (K2048 N6144)| 1.19x | **1.96x** |
| gdn.out_proj (K2048 N2048)  | 0.88x | **1.73x** |

All 4 skinny roles clear the >=1.3x bar. **No new vendored kernel is needed** —
the "sm_120-legal fast fp8 GEMM" the campaign was blocked on already exists as
rowwise `torch._scaled_mm` (cuBLASLt fp8, sm_120-legal) fed by the in-repo Triton
act-quant. deep_gemm/sgl_kernel remain absent; pin `ENGINETAILOR_FP8_GEMM=rowwise`.

## The razor is non-monotonic; gate the composed board

Widening consumes a tiny numerics budget: bf16 gates 127/128, and each fp8 role
tends to add ~1 argmax flip. Per-role, all-layer: gdn_out 127 (free), gdn_qkv
126, mlp_gate_up 125, full_o 125, mlp_down 125. Layer-masking the hot layer
recovers mlp_gate_up/full_o (skip L15 -> 126) but NOT mlp_down (its hot layer is
in 0-11). Crucially the composition is **not additive**: `clean4` and
`gdn_out+gdn_qkv` both drop to 125, yet **mlp_gate_up(skip L15)+gdn_out+gdn_qkv
composes back to 127/128**. Always gate the exact board; never infer it from
single-role numbers.

## Widened opt-in board (measured, same-session)

`ENGINETAILOR_QWEN35_PREFILL_GEMM=fp8 ENGINETAILOR_FP8_GEMM=rowwise
ENGINETAILOR_QWEN35_PREFILL_FP8_ROLES=mlp_gate_up,gdn_out,gdn_qkv
ENGINETAILOR_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS=0-14,16-23`

- Gate 127/128 = 99.2% PASS (== bf16), Paris PASS, negative control 111/128 REJECT.
- PP@4k vs tip bf16: +31.9% (fp8 first order 11024 vs 8360) / +18.9% (reversed
  9648 vs 8114); +30.1% over the gate_up-only board (7141 vs 5489, same session).
- Decode 85.3 vs 84.7 tok/s (fp8 marginally faster; decode is bf16-identical
  code because prefill fp8 only fires at T>=min_t).

## Where it won't go

Does NOT close Board B vs SGLang fp8 (~0.60-0.68x SGL's ~16k prompt_tps): SGL
runs all projections in one fp8 CUTLASS `GemmUniversal`; enginetailor is still
rowwise-`_scaled_mm`-bound. The SLA stretch (>= SGL fp8 x0.95) is unmet. Keep
bf16 default (mask is tip-specific, re-bisect per tip).
