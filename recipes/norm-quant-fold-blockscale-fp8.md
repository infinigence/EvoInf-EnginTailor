---
id:          norm-quant-fold-blockscale-fp8
op:          rmsnorm
technique:   op-fusion
bottleneck:  memory-bandwidth
hardware:    sm_100 (SM100)
regime:      prefill, batched (B>=16), long context (T>=128)
verdict:     CONDITIONAL
effect:      B16x512 fp8 prefill -0.68 ms robust (~2.0%); all cells improve (B16x128 -1.6%, B64x128 -2.2%); self-time 34.106->33.418 ms; MISSED the 0.8 ms bar
evidence:    fp8 gate stage-4 503/512=98.2% (+1 vs tip 502), bf16 509/512 unchanged, control convicts; op-level byte-identical x3 (scratch/check_fused_norm_quant.py); runs/qwen3-4b-sm100-fp8-quant-fuse
source:      runs/qwen3-4b-sm100-fp8-quant-fuse
date:        2026-07-21
model-scope: dense-transformer, gqa
preconditions: quant reads a norm output consumed by nothing else (shared-input fp8 k/v, split-QKV); a JIT-header quant kernel to copy the scale/cast from (DeepGEMM group-128 UE8M0 via SGL v2); a graph-capturable scale packer if the layout is separable
failure-modes: hand-matching the norm reduction across a DIFFERENT thread layout drifts >=1 ULP and tips a razor-edge fp8 gate; adding a per-fold scale packer eager (~12us) instead of under-graph (~1.6us) erases the saving; at B=1 the fold exposes ~0 ms even at a 72-fold ceiling (paired -0.356 ms) — the batched-only regime is load-bearing, not incidental (task qwen3-4b-sm100-b1-norm-quant-fold-gate-up-dg)
---

## Mechanism

On a quantized (fp8/DeepGEMM) prefill, each projection GEMM is fed by a standalone
per-token(-group) act-quant that READS the bf16 output of a producer norm
(`fused_add_rmsnorm`). Folding the quant into the norm epilogue eliminates the
bf16 normed-x **write + reread** (~82 MB/fold at N=8192, hidden=2560) and one
kernel boundary. On SM100 this is ~0.7 ms across 71 folds — real but modest,
because the norm's own reduction dominates and the quant compute just moves.

The fold only exists where the normed x is consumed by **nothing but the quant**
(here: qkv-input and gate_up-input under shared-input fp8 k/v; the o_proj-input
quant reads attention output — no norm producer — and cannot fold).

## Why it passes a razor-edge quantized gate (the load-bearing trick)

A quantized top-1 gate can sit at exactly the floor (this target: fp8 stage-4
502/512 = 98.0%, one flip from FAIL). A fused kernel that changes the norm
arithmetic by even 1 ULP can tip it. Make the fusion **bit-exact by construction**:

1. Copy the vendored norm kernel's reduction **verbatim** (same fp32
   accumulation, same bf16 rounding of the normed output) → normed x is
   byte-identical to the two-kernel path.
2. The group **amax is a MAX** — order-independent, so it is identical regardless
   of your reduction layout.
3. Copy the quant kernel's scale (`fast_log2_ceil`/`fast_pow2` UE8M0) and fp8
   cast verbatim → xq identical given the same normed x.

Then op-level `torch.equal` on residual/xq/scale proves it, and the fused path
inherits the two-kernel path's accepted gate number exactly.

**Probe before building:** at a razor-edge quantized gate, first force the mature
vendored norm *twin* (the best case a hand kernel can match) into the quant's
producer and re-gate. If that tips below the floor, no fused kernel can pass →
STOP. Here the SGL `fused_add_rmsnorm` twin gave 503/512 (+1), refuting the
"fp8 needs FlashInfer norms" folklore and greenlighting the build.

## Scale-layout gotcha (block-scaled fp8)

DeepGEMM's A operand wants a column-major TMA-aligned packed-UE8M0 int32 scale.
Do NOT hand-pack inside the fused kernel (fiddly, correctness risk). Emit the
**raw fp32 UE8M0 scale** and pack with `deep_gemm.get_mn_major_tma_aligned_
packed_ue8m0_tensor` — 1.58 us GPU-time **under CUDA graph** (12.7 us eager, all
launch overhead the prefill graph hides). raw+pack reproduces the fused kernel's
packed scale bit-for-bit.

## Transfer

CONDITIONAL because the payoff is a bandwidth saving that scales with the folded
tensor size and the fraction of quants that read a norm; it MISSED the 0.8 ms bar
here. Expect it to help more where (a) more quants read norms, (b) hidden is
larger, or (c) the standalone quant is a bigger wall share. Re-verify the gate on
each target — the bit-exactness is what makes it safe, not the mechanism.
