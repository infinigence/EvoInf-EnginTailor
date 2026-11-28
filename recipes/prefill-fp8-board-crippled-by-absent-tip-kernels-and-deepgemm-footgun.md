---
id: prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun
op: gemm.projection
technique: kernel-substitution
bottleneck: compute-bound
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: prefill B=1 4k, declared prefill-fp8 board, graph capture
verdict: CONDITIONAL
effect: declared fp8 env craters PP to 416 prompt_tps (0.05x bf16) when ENGINETAILOR_FP8_GEMM defaults to deepgemm on an 8GB box with deep_gemm absent (+4GB block-scaled weight-prep OOM); pin ENGINETAILOR_FP8_GEMM=rowwise -> 8427 (1.077x bf16). Residual vs SGL fp8 still 1.91x (8427 vs 16134); ~40% of the gap is still-bf16 projections, ~13% the missing fused act-quant (torch fallback +30ms), because sgl_kernel + deep_gemm are absent from the enginetailor env
evidence: gate_qwen35 128 PASS 127/128, control 111/128; runs/qwen35-2b-rtx5070-sglang-pp-gap-rootcause-plan/ (A1b/A2c/A3 boards, kineto_enginetailor_*, nsys_sgl_fp8, blocked_unlocks.txt)
source: task/sglang-pp-gap-rootcause-plan RESULT.md (cell 7, C4)
date: 2026-07-25
model-scope: hybrid decoder (Gated-DeltaNet linear-attn + periodic full-attn), full_attention_interval=4
preconditions: declared prefill-fp8 board (opt-in), 8GB VRAM, enginetailor env WITHOUT sgl_kernel/deep_gemm, sm_120; SGLang anchor in enginetailor-anchors with full fp8 stack
failure-modes: (1) leaving ENGINETAILOR_FP8_GEMM at its deepgemm default on 8GB with deep_gemm absent -> +4GB block-scaled weight-prep VRAM thrash -> 20x PP collapse; (2) assuming rowwise _scaled_mm fp8 helps all roles -> it is 0.72-0.88x bf16 on skinny q/o/down/GDN, only >1x on the square gate_up; (3) trusting a prior fp8-board PP number measured in an env that HAD sgl_kernel (fused act-quant) -> without it the win shrinks 1.136x -> 1.077x
---

## Mechanism

The declared Board-B prefill-fp8 config for Qwen3.5-2B on sm_120 is throttled by
two *absent* tip kernels in the `enginetailor` env, and booby-trapped by a default:

1. **DeepGEMM-default footgun.** `ENGINETAILOR_QWEN35_PREFILL_GEMM=fp8` leaves
   `ENGINETAILOR_FP8_GEMM` at its default `deepgemm`. `_dg_requested()` is true, so the
   `Qwen35.__init__` block-scaled fp8 **weight-prep (+4 GB)** runs *before* the
   `import deep_gemm` fallback. On an 8 GB card with `deep_gemm`
   ModuleNotFound this OOM-thrashes: measured **416 prompt_tps** (0.05× bf16,
   PP 9.8 s/4k, median-of-3). Pinning `ENGINETAILOR_FP8_GEMM=rowwise` skips the copy and
   the accepted rowwise `_scaled_mm` path restores **8427 prompt_tps (1.077×)**.

2. **Missing fused act-quant.** `quantize_act` uses
   `sgl_kernel.sgl_per_token_quant_fp8` only when `_HAS_SGL`; `sgl_kernel` is
   ModuleNotFound here, so it takes the **torch amax/divide/cast** fallback.
   Kineto @4k: act-quant rises **51.7 → 82.4 ms (+30 ms, ~6 % of the 486 ms fp8
   wall)** when gate_up goes fp8 — the tax that shrinks the fused-kernel 1.136×
   to 1.077×. SGL pays only 4.7 % for a dedicated `per_token_quant_fp8_kernel`.

3. **Rowwise wins only the square GEMM.** C3 microbench @M=4096: rowwise
   `_scaled_mm` fp8 is 1.54× bf16 on the large gate_up but **0.72-0.88× (slower)**
   on the skinny full.o / mlp.down / gdn projections. So masking gate_up-only is
   the *ceiling* of the rowwise path, not a starting point — widening rowwise to
   other roles is negative.

## Residual attribution (1.91× vs SGL fp8, 232 ms of 486 ms prefill)

Kineto (enginetailor) + nsys (SGL) side-by-side @4k:

| class | enginetailor fp8-mask | SGL fp8 |
|---|---|---|
| projection GEMM | 53.4 % — **bf16 38.8 % + fp8 14.2 %** (gate_up only) | **57.7 % one fp8 CUTLASS GemmUniversal** (all roles) |
| act-quant | ~+30 ms torch fallback (no fused kernel) | 4.7 % fused `per_token_quant_fp8_kernel` |
| attn | flash_fwd + FullyFusedDeltaRule ~6.6 % | flashinfer BatchPrefill 4.6 % + GDN chunk kernels |
| norm/swiglu/glue | ~14 % | fused rmsnorm/act_and_mul ~11 % |

~40 % of the residual is enginetailor's **still-bf16 projections**, ~13 % the **missing
fused act-quant**, ~10 % the **rowwise fp8 MFU gap**, ~10 % non-GEMM/graph glue.
Topology is NOT the driver — SGL runs prefill **eager** (prefill CUDA graph
disabled) and still wins 1.91×.

## What would flip it (dispatchable)

- C5 `prefill-fp8-board-pin-rowwise-guard`: force rowwise / skip the +4 GB
  weight-prep when `deep_gemm` is absent → the declared board stops cratering.
- C6 `prefill-fp8-triton-fused-act-quant`: a Triton per-token fp8 quant (enginetailor
  already ships Triton) recovers the ~6 % act-quant tax without sgl-kernel.
- C7 `prefill-fp8-gemm-vendor-sm120`: a vendored sm_120-legal fp8 GEMM that beats
  bf16 on skinny shapes → unlocks razor-safe role-widening (the ~40 % residual).

## Blocked unlocks (exact errors, one reopen each)

- `deep_gemm`: `ModuleNotFoundError` in `enginetailor` (and historically "Unsupported
  architecture" on sm_120). Reopen: an sm_120 DeepGEMM build or a vendored
  block-scaled kernel under `vendor/`.
- `sgl_kernel`: `ModuleNotFoundError` in `enginetailor`. Reopen: install in `enginetailor` (env
  escalation) or vendor the per-token quant (→ C6 does this in Triton).
- `libnvrtc.so.12`: missing (only unversioned `libnvrtc.so`). Blocks sgl-kernel
  NVRTC JIT. Reopen: provide the versioned lib.
