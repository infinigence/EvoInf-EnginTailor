---
id:          blockscaled-fp8-scope-by-M
op:          gemm.projection
technique:   kernel-substitution
bottleneck:  numerics-acceptance
hardware:    sm_100 (SM100)
regime:      prefill, both B=1 and batched B16; sensitivity scales inversely with M
verdict:     CONDITIONAL
effect:      DeepGEMM block-scaled fp8 GEMM-only 0.810x _scaled_mm @M=8192; e2e fp8 B16x512 38.94->33.68 ms (-13.5%); but all-paths (incl. B=1) fails gate stage-1 96.9%
evidence:    GATE PASS when scoped to batched (stage-1 99.2% rowwise, stage-4 98.0% DeepGEMM); GATE FAIL when applied to B=1 (stage-1 124/128=96.9%)
source:      runs/qwen3-4b-sm100-deepgemm-fp8-prefill
date:        2026-07-21
model-scope: dense-transformer
preconditions: SM100 block-scaled fp8 (tcgen05) forces UE8M0 scales; K,N multiples of 128; a fused group-128 quant that emits the GEMM's required scale layout in one graph-capturable kernel
failure-modes: short-sequence teacher-forced top-1 drops below 98% at small M (UE8M0 scale coarseness); host-sync if act-scale needs a post-quant transform_sf
---

## Mechanism

On Blackwell the block-scaled fp8 tensor-core MMA (tcgen05) takes **UE8M0**
(power-of-2, E8M0) scale factors — there is no fp32-scale block-scaled path. So
DeepGEMM's dense fp8 (`fp8_gemm_nt`, 1×128 act / 128×128 weight) is **finer in K
granularity** than rowwise `_scaled_mm` (which uses one exact fp32 scale per act
row and per weight out-channel over the whole K) but **coarser in the scale
mantissa** (UE8M0 rounds each block scale up to the next power of two, losing up
to ~½ bit of range).

Net quantization quality is therefore **shape-dependent**, and the deciding axis
is the GEMM's M (tokens):

- **Large M (batched prefill, M≈8192):** the GEMM is the dominant cost and the
  ~19% kernel speedup converts to a large wall win (−13.5% e2e); the UE8M0
  coarseness does **not** move teacher-forced top-1 (stage-4 502/512 = 98.0%,
  one step *better* than the rowwise path on the same prompts).
- **Small M (B=1 prefill, M≈15–128):** the same UE8M0 coarseness perturbs the
  short KV/logit trajectory enough to flip ~3 extra argmaxes → stage-1
  124/128 = 96.9%, below the 98% bar. The rowwise fp32-scale path keeps 99.2%
  here.

The two paths have **opposite edge sensitivities** (rowwise: stage-1 99.2% but
stage-4 97.9% FAIL; block-scaled: stage-1 96.9% FAIL but stage-4 98.0%). So the
correct move is not "pick one" but **scope block-scaled fp8 to the large-M path
and keep rowwise on the small-M path** — which passes a gate neither backend
passes alone.

## Steps / gotchas

1. Microbench GEMM-only first (`deep_gemm.fp8_gemm_nt` vs `torch._scaled_mm`) on
   the exact projection shapes — if the kernel isn't faster at your M, stop.
2. Use a **fused** activation quant that emits the GEMM's required scale layout
   directly (`sglang_per_token_group_quant_fp8(..., column_major_scales=True,
   scale_tma_aligned=True, scale_ue8m0=True)`, `fuse_silu_and_mul=True` for a
   gated-MLP down prelude). A separate `transform_sf_into_required_layout` at act
   time reintroduces a kernel and can block graph capture.
3. Weights: `per_block_cast_to_fp8` + `transform_sf_into_required_layout(is_sfa=False)`
   once at init. Costs one extra fp8 weight copy — build it only for the scoped
   (large-M) path.
4. JIT-compile the kernel during the eager graph-warmup (before capture); replay
   is then a pure kernel launch.
5. Judge on the **standard teacher-forced gate per path/stage**, not a single
   aggregate — the small-M and large-M stages fail/pass independently.

Related: [header-jit-source-fusion](header-jit-source-fusion.md) (same DeepGEMM
family, editability), [gemm-swiglu-epilogue-fusion](gemm-swiglu-epilogue-fusion.md).

## Transfer update — Qwen3.5 TP2 backend selection (2026-08-11)

P19 requalified the dense/shared FP8 backend at service level for the pinned
Qwen3.5-122B-A10B checkpoint. FlashInfer TRT-LLM and Triton both preserved the
frozen B1 output and then produced distinct wrong B8 hashes. FlashInfer CUTLASS
could not implement one checkpoint GEMM, while the direct CUTLASS selection is
rejected upstream on SM100. DeepGEMM remains the only full-matrix-qualified
backend.

The small-M warning therefore extends beyond one quantizer: backend selection
itself is part of the numerical contract and must be rechecked at every
registered batch shape. A B1 pass is not permission to promote a backend across
the service. Evidence:
`runs/qwen35-tp2-p19-dense-fp8-backends/RESULT.md`.
