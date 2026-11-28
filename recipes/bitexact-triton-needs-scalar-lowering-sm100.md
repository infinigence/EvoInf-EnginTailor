---
id: bitexact-triton-needs-scalar-lowering-sm100
op: rope
technique: op-fusion
bottleneck: numerics-acceptance
hardware: sm_100 (SM100)
regime: bit-exact pointwise fusion under an acceptance bar that a 1-ULP drift would fail (autoregressive rollout, teacher-forced razor, negative-control gate)
verdict: WIN
effect: fused rotary 83.4 -> 16.0 us and fused adaLN-modulate 37.5 -> 13.7 us at the Oasis saturated shapes, BIT-IDENTICAL (torch.equal); the same kernels with Triton's default lowering differ on 563 / 4,718,592 and 636 / 4,718,592 elements
evidence: enginetailor.models.oasis.gate GATE PASS rel-L2 0.000e+00 on the fused default path, CONTROL PASS convicts at 6.700e-01; PTX/SASS instruction counts in runs/oasis-pointwise-kernel-count-floor/RESULT.md; re-verified from scratch in runs/oasis-pointwise-guard-clean-redelivery/evidence/{gate.log,kernels.json} (rope_kernel 64/fwd @ 8.000 ms/frame, modulate_kernel 65/fwd @ 10.388 ms/frame, still rel-L2 0.000e+00)
source: task/oasis-pointwise-kernel-count-floor
date: 2026-08-01
model-scope: any
preconditions: triton 3.6 with its BUNDLED ptxas (12.8) on sm_100; the reference computes a*b then adds, i.e. rounds the product; the fused kernel must reproduce that rounding rather than merely approximate it
failure-modes: `enable_fp_fusion=False` alone is NOT sufficient — it cleans the PTX but ptxas 12.8 re-fuses packed `.f32x2` mul+add into FFMA anyway; a value-level check that runs on only one tensor can pass by luck, so check the emitted PTX too; a future ptxas may change this, so keep the check, not the conclusion
transfer: gives autoregressive-rollout-compounds-fusion-drift a way OUT — that recipe rejects fusion because per-op rounding compounds under feedback; a fusion that provably does not change rounding is admissible under the same unwidened bar | CORRECTION 2026-08-02 (sm_100/Oasis-500M, task/oasis-residual-launch-config-and-copy-elision): the `BLK == 32*num_warps` rule is NOT uniform across kernels and reading it as a blanket house rule cost 0.753 ms/frame (2.68% e2e) that sat unexamined for the whole campaign. What ptxas 12.8 contracts is a PAIR — a packed `mul.rn.f32x2` immediately followed by `add.rn.f32x2`. So the rule binds only kernels whose fp32 arithmetic contains an UNROUNDED mul->add pair. `residual_kernel` computes `gy = (g*y).to(fp16).to(fp32); out = (x + gy).to(fp16)`: a MANDATORY fp16 rounding sits between the mul and the add, no pair exists, and BLK=512/warps=4 (4 elem/thread) is `torch.equal` on both outputs at both body shapes with a clean PTX scan — 2.194x faster at T=32, 1.088x at T=1, delivering 103% of its projected ceiling. `modulate_scale_kernel` computes `(x*ops + sh).to(fp16)`: a bare fp32 mul->add, and the same widening is PTX-dirty and differs at 666/4,718,592 elements. Test the expression tree, not the shape: widen, then run the existing `_FusedOp.verify` (torch.equal + `_PACKED_OR_FUSED_PTX` scan) per kernel per shape. NOTE the silent-fallback trap — `_FusedOp.verify` KEEPS the fused path only if exact and otherwise falls back quietly, so an inexact widening reads as "no speedup", not as a gate failure; dump the cached verdicts and prove the fused path is ACTIVE before believing a timing null. Time the sweep under CUDA-graph replay, not eagerly: an eager probe reported ~20 us at both shapes despite a 32x size difference (host dispatch + two `torch.empty`s) and would have killed the lever at 1.103x
---

# On Blackwell, "bit-exact fusion" means a SCALAR lowering

## The problem this solves

`recipes/autoregressive-rollout-compounds-fusion-drift.md` (ANTI) says fusion is
disqualified when a model eats its own output: TorchInductor's per-op rounding
difference is a perturbation that runs for another ~1,690 forwards, and the
worst frame is the last frame. That is correct — but it rejects *drifting*
fusion, not *fusion*. A kernel that rounds exactly where ATen rounds is
admissible under the same, unwidened bar, and it is where the device time is.

The obstacle is that the reference expression

    out = (t * cos) + (rotate_half(t) * sin)          # two rounded fp32 products
    out = x * (1 + scale) + shift                     # one rounded fp32 product

is *not* what a compiler emits. Both nvcc and LLVM contract `a * b + c` into a
single FMA, which keeps the product at full width and rounds once. That is a
different number — and at the Oasis shapes it is a different number for 563 and
636 of 4,718,592 elements respectively, which is exactly the size of defect that
compounds.

## The three-layer procedure

**1. Turn the flag off.** Triton exposes `enable_fp_fusion=False` on the launch.
It costs nothing measurable (16.00 vs 15.53 us) and it cleans the PTX:

    fp_fusion=True    fma.rn.f32 = 2   mul.rn.f32 = 0   sub/add = 0/0
    fp_fusion=False   fma.rn.f32 = 0   mul.rn.f32 = 4   sub/add = 1/1

**2. Do not believe the flag.** On sm_100 the flag is not sufficient. When a
block gives each thread two or more contiguous fp32 elements, Triton emits
Blackwell's PACKED ops — `mul.rn.f32x2` / `add.rn.f32x2` — and the ptxas that
Triton *bundles* (12.8; the toolkit's own was 13.2) contracts that pair into
FFMA even though Triton passed `--fmad=false`. Feeding the identical PTX to
13.2's ptxas emits FMUL+FADD, so this is a version gap, not the flag being
ignored wholesale. The cubin is the only thing that tells the truth:

    PTX  : mul.rn.f32x2 x4 , add.rn.f32x2 x4 , fma = 0
    SASS : FFMA x4 , FMUL 0 , FADD 0            <- ptxas 12.8 re-fused

The signature is mechanical and complete: **`'.f32x2' in ptx` <=> not
bit-exact**, across every block/warp configuration measured.

    BLK=1024 warps=4    13.98 us  exact=False  f32x2=8
    BLK=256  warps=4    13.43 us  exact=False  f32x2=2
    BLK=256  warps=8    13.68 us  exact=True   f32x2=0     <- shipped
    BLK=512  warps=16   13.90 us  exact=True   f32x2=0
    BLK=1024 warps=32   16.74 us  exact=True   f32x2=0

**3. Lower one element per thread** — `BLK == 32 * num_warps`. That keeps the
arithmetic scalar and is, on this shape, also the fastest EXACT configuration.
The packed variants buy 0.25 us and cost correctness.

## Verify at runtime, per shape

A compiler flag is a compiler flag. Wrap the fused op so the first call at each
shape runs BOTH paths, `torch.equal`s them, caches the verdict, and falls back
to the torch path permanently if they disagree — and additionally reject any
compiled kernel whose PTX contains a packed or fused float op. The value check
catches what the structural check cannot and vice versa; the structural one
matters because a value check on one tensor could in principle get lucky.

Skip the check (and take the torch path) while a CUDA graph is capturing:
`torch.equal` synchronizes. In practice the ramp has already run the check
hundreds of times before capture happens.

This is not belt-and-braces theatre. The check is what caught the ptxas leak:
the fused modulate shipped disabled-by-self-verification on its first run, the
profile showed the torch kernels still present, and that is what pointed at the
SASS.

## Gotchas

- `tl.split`/`tl.join` on a contiguous row measured the same speed as two
  strided loads and LOST bit-exactness (2 of 4 `mul.rn.f32` vanished from its
  PTX). Prefer the dumb formulation when exactness is the point.
- `torch.addcmul` is the obvious ATen "fusion" and is NOT exact for the same
  FMA reason: 12.7 vs 23.5 us for modulate, 71.2 vs 76.3 us for rotary. It is a
  trap dressed as a free win.
- Fold the output downcast into the kernel only after checking every consumer.
  Emitting fp16 from the modulate kernel is exact ONLY because every consumer in
  dit.py is an autocast Linear that would have cast it back anyway, and
  fp16->fp32->fp16 is lossless.
- Writing the fp32->fp16 downcast via `torch.add(a, b, out=half_tensor)` is
  exact but SLOWER than the separate cast (81.3 vs 76.3 us) — TensorIterator's
  dynamic-cast store path is not the same thing as a dedicated copy kernel.
