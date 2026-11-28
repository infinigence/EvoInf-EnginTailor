---
id: walloss-sm100-pointwise-portfolio
op: rmsnorm
technique: op-fusion
bottleneck: launch-bound
hardware: sm_100 (SM100)
regime: fixed-contract B=1 iterative action generation under a CUDA graph
verdict: WIN
effect: paired e2e 69.480323 -> 58.562442 ms (-15.713630%); graph children 14,624 -> 10,448
evidence: faithful gate PASS at rel-L2 2.235043e-03; runs/walloss05-sm100-pointwise-portfolio-p3/paired-pointwise-ab.json
source: runs/walloss05-sm100-pointwise-portfolio-p3
date: 2026-07-29
preconditions: residual add is immediately consumed by ordinary RMSNorm, fixed expert slices and widths, BF16 rounded residual semantics, FP32 variance and weight, graph-static nonaliasing buffers
model-scope: fixed-routed unequal-width transformer action heads
failure-modes: gated residual, externally visible pre-norm tensor, adaptive norm, dynamic routing, a consumer that needs the deleted full-width materialization
transfer: Qwen3-0.6B / Apple M4 / synchronized BF16 B1 P512 O128 (2026-10-02), runs/m4-residual-norm-fusion: BF16-rounded residual plus FP32 norm arithmetic transferred to a direct TG256 Metal prototype and retained 220/222, but this dense width-1024 seam lacks the expert scatter/convert/copy round trips that supplied the SM100 gain. A 20.382% non-view primitive reduction yielded median paired gain -1.047063% with only 1/5 positive blocks. Performance DID_NOT_HOLD; restored runtime independently verified and STOP archived. Do not equate primitive counts with exact launches or infer a hardware impossibility.
---

# Fuse the dependency-closed residual-to-next-norm seam

## Mechanism

Under graph replay, replacing an isolated pointwise kernel often saves only its
GPU busy time. The profitable boundary is the dependency-closed source chain.
On this target, each compact expert projection was scattered into a full-width
zero buffer, added to a full-width residual, converted to FP32, RMS-normalized,
converted back to BF16, and copied into another full-width expert buffer.

Carry normalized state explicitly between fixed decoder layers. A single
expert-aware kernel can read the active delta and residual slice, perform and
write the BF16-rounded residual add, retain those rounded values across an FP32
sum-of-squares reduction, apply the FP32 norm weight, and overwrite the private
delta buffer with normalized BF16 output. Inactive residual lanes remain
unchanged and inactive normalized lanes stay zero from the producer buffer.

This turns six kernels into one per expert seam and cuts approximate global
traffic from 1,114,816 to 266,240 bytes for the 32x1024 postfix shape. It is
the deleted full-width round trips, not merely five fewer captured launches,
that make the result transfer-worthy.

## Admission pattern

Map the exact source sequence first and exclude producer or consumer work that
the candidate retains. Here 648 postfix seams exposed 8.948730 ms of removable
child busy. An exact-shape captured probe cost 1.412192 ms for 648 replacement
launches, giving a conservative 7.536538 ms projection before product edits.

The final candidate also covered the two expert slices in step 0. It emitted
792 fused launches, reduced graph-child busy 53.111365 -> 43.204845 ms and
kept outside-graph work flat. Order-balanced same-process e2e improved
69.480323 -> 58.562442 ms, and the faithful continuous-action gate passed.

## Gotchas

- Preserve the reference's rounding seam: write BF16 `residual + delta`, then
  reduce the FP32 upcast of that rounded residual.
- Keep the norm weight FP32. Casting it to BF16 is a different candidate.
- Prove buffer ownership and alias lifetime before mutating in place.
- Build or load custom code before CUDA capture; replay must not allocate,
  compile, synchronize, or inspect device metadata.
- Audit final SASS and launch resources. Reject local-memory traffic or spills;
  this implementation used 32 registers/thread, 1,152 B shared, and no
  stack/local memory.
- Retain a faithful generic path for dynamic routing, adaptive/gated norms, and
  any shape outside the fixed contract.
