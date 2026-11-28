---
id: autoregressive-rollout-compounds-fusion-drift
op: e2e.pipeline
technique: op-fusion
bottleneck: numerics-acceptance
hardware: sm_100 (SM100)
regime: autoregressive rollout that feeds its own output back (diffusion world model, 200 frames x 10 DDIM steps), batch=1
verdict: ANTI
effect: TorchInductor lowering of the Oasis DiT under graph replay FAILED enginetailor.models.oasis.gate — whole-trajectory rel-L2 8.573e-03 vs an 8.000e-03 bar, and worst SINGLE-frame rel-L2 4.215e-02 at the final frame. The bit-identical graph-only candidate scored 0.000e+00 on the same run.
evidence: enginetailor.models.oasis.gate --variant=compile GATE FAIL (stages 1 and 2); the shipped graph variant GATE PASS on the identical harness
source: task/oasis500m-sm100-bringup
date: 2026-07-31
model-scope: any model whose output is re-consumed as its own next input
preconditions: the acceptance metric is a relative error over the WHOLE trajectory; the candidate changes per-op rounding (fusion, fp32-intermediate retention, reassociation) rather than replaying identical kernels
failure-modes: a whole-trajectory norm averages the drift down and can pass while late frames are visibly wrong — always also bound the WORST single step; raising the bar to admit the candidate converts an acceptance gate into a rubber stamp
supersedes:
transfer: qualifies torch-compile-fusion-reopens-graph-replay-stop — that recipe's "replay recovers launch, fusion recovers compute, they compose" mechanism is not disputed, but its Pi05/Wall-OSS evidence is from SINGLE-shot heads whose output is not fed back. Under feedback the same drift compounds and the acceptance bar, not the speedup, decides.
---

`torch-compile-fusion-reopens-graph-replay-stop` is a WIN, and its logic is
sound: CUDA graph replay recovers *launch* time, Inductor fusion recovers
*execution* time, so once replay has closed the host gap, fusion is the correct
next lever. On this target the profile said exactly that — after capture, wall
was 223.47 ms/frame against 222.15 ms/frame of GPU busy (99.4% busy, host gap
1.32 ms), and 81% of that device time was elementwise + copy across ~2200 tiny
kernels per forward. Textbook conditions for fusion.

It still failed, and the reason is the workload's *shape in time*, not its
kernels.

## The mechanism

A denoise rollout consumes its own previous output. Frame `i`'s latent is the
initial condition for frame `i+1`, ten DDIM steps later. Any per-op rounding
difference — and Inductor's is real, because it keeps intermediates in fp32
where eager rounds at each op boundary — is not a fixed error, it is a
perturbation to a dynamical system that then runs for another 1,690 forwards.

The signature is unmistakable in the per-frame breakdown:

| metric | compiled candidate |
|---|---|
| whole-trajectory rel-L2 | 8.573e-03 (bar 8.000e-03) |
| worst SINGLE-frame rel-L2 | 4.215e-02, at the LAST frame |
| decoded uint8 bytes differing | 1.11% |

The worst frame is the last frame. That is compounding, not noise. And note how
close the trajectory-wide number is to the bar: a whole-trajectory norm divides
the late divergence by all the early frames that had not yet diverged, so it
*understates* the defect by roughly 5x here. **Bound the worst single step as a
separate gate stage** — on a 36-frame gate the two numbers differ by 5x, and on
the 200-frame production rollout the gap would be far wider.

## What to do instead

Prefer candidates that are bit-identical by construction. On this target,
hoisting per-call constants and replaying captured kernels together delivered a
large win at rel-L2 exactly 0.000e+00, because replay re-issues *the same
kernels in the same order* — there is no drift to defend. Spend the numerics
budget only where a bit-identical option does not exist.

If you do want fusion under feedback, the reopening evidence is: a per-frame
error bound that stays flat rather than rising with frame index, measured on a
rollout at least as long as production. A short gate that passes is not
evidence; the defect grows with the thing you shortened.

**Timing, honestly:** the compiled arm measured 522.57 ms/frame against the
graph arm's 444.15 ms/frame in the gate's own timing stage, but those were
separate processes, and cross-process drift of ~20% was observed on this box.
That comparison is too coarse to call a regression, and no round-blocked A/B was
spent on it — once the acceptance gate rejects a candidate, its speed stops
being the question.
