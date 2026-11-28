---
id:          feedback-rollout-gate-length-must-match-production
op:          e2e.pipeline
technique:   measurement-discipline
bottleneck:  numerics-acceptance
hardware:    sm_100 (SM100)
regime:      autoregressive / diffusion-forcing rollout where each output is the next step's input; any candidate that changes kernel SHAPE rather than kernel identity
verdict:     CONDITIONAL
effect:      Oasis-500M temporal K/V candidate scored rel-L2 0.000e+00 with 0/24,883,200 decoded bytes differing on the 36-frame default gate, and 1.637e-01 with worst single frame 3.969e-01 at frame 142 and 43.55% of 138,240,000 decoded bytes differing on the 200-frame production rollout. Same code, same box, same seed — only the gate length changed
evidence:    enginetailor.models.oasis.gate GATE PASS at 36 frames and GATE FAIL at 200 frames for the identical candidate; after the single-op fix both print GATE PASS at 0.000e+00; runs/oasis-context-frame-redundant-recompute/{gate.log,mechanism-and-longgate.log,gate-final.log,ulp-origin.json}
source:      task/oasis-context-frame-redundant-recompute
date:        2026-08-01
model-scope: any engine whose own output is its next input — diffusion rollouts, world models, autoregressive video, iterative solvers
preconditions: the acceptance gate's default length is SHORTER than the declared benchmark workload; the candidate changes tensor SHAPES (batch/sequence retiling, incremental vs full body, bucketing) rather than replaying identical kernels; the gate metric is a norm over the whole trajectory
failure-modes: passing a short gate and shipping — the short gate can be not merely optimistic but categorically blind, scoring EXACTLY zero while the production rollout is visibly wrong; assuming "bit-identical on the gate" means "bit-identical by construction"; trusting a worst-single-frame stage that only ranges over frames the divergence had not reached yet
transfer:
---

**A gate shorter than the production workload does not merely understate the
defect on a feedback rollout — it can miss it entirely.**
`autoregressive-rollout-compounds-fusion-drift` (ANTI, same target) already
established that a whole-trajectory norm divides late drift by the frames that
had not yet diverged, understating it ~5x. This is the sharper corollary: on a
36-frame gate the Oasis temporal K/V candidate did not score *small* error, it
scored **exactly 0.000e+00 with zero decoded bytes differing** — and the same
binary at the contract's own 200 frames scored 1.637e-01 with 43.55% of decoded
bytes differing and the worst frame at 142. There was no signal to
under-weight. The divergence had simply not started yet.

**Why a shape change is the dangerous class.** A candidate that replays
*identical kernels* (graph capture, constant hoisting) is bit-identical for all
inputs and gate length is irrelevant. A candidate that changes tensor SHAPES
gets *different kernels* from cuBLAS/cuDNN — and two kernels computing the same
mathematical product can round a reduction differently depending on the input.
So the property is **input-dependent**: for the first N frames every retiled op
happens to agree to the bit, and then on some frame one does not. In a feedback
rollout that single 1e-6 is an initial-condition perturbation with the whole
remaining rollout to grow in.

**The mechanism is findable, and it is usually ONE op.** Hook every submodule,
run the full-shape body and the changed-shape body on the same input, slice both
down to the positions that are supposed to agree, and report the FIRST module in
execution order whose output differs. On this target that was decisive: with
`x_embedder` and `t_embedder` still at exactly 0, `DiT.external_cond` — an
`nn.Linear(25, 1024)` run at M=32 in the full body and M=1 in the incremental
one — differed by 9.537e-07 over its K=25 reduction, and every downstream module
inherited it. Caching that one row from the full-shape pass (it is invariant
across the inner loop, so this is memoization, not approximation) took all
synthetic probe windows from 7/10 to **10/10 bit-identical** and the 200-frame
gate from 1.637e-01 to 0.000e+00.

**What to actually do.**

1. Run the acceptance gate at the **declared benchmark length**, not its
   default, before claiming any shape-changing candidate. Here that is
   `python -m enginetailor.models.oasis.gate 200` against `--num-frames 200`. It cost ~7
   minutes and was the difference between a merge and a broken tip.
2. Probe **out of distribution** as a cheap early warning. Synthetic windows
   (i.i.d. latents, dense random conditioning vectors) surfaced the same defect
   in seconds, at 3 of 10 steps, when the real workload was still showing zero —
   real conditioning vectors are sparse, so their reductions are insensitive to
   accumulation order and hide the problem.
3. Treat "bit-identical on the gate" and "bit-identical **by construction**" as
   different claims and say which one you have. The first is a measurement over
   the inputs you happened to run; only the second is an argument. Every op on a
   changed-shape path should be either provably per-position or explicitly
   reused from the full-shape pass.
4. `0.000e+00` on a short gate is **not** reassurance for this candidate class.
   It is the exact reading a blind instrument gives.
