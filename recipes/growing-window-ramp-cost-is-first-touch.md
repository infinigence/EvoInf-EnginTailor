---
id: growing-window-ramp-cost-is-first-touch
op: e2e.pipeline
technique: measurement-discipline
bottleneck: first-touch-per-shape
hardware: sm_100 (SM100)
regime: sliding-window rollout whose window GROWS to a cap (diffusion-forcing, streaming decode), batch=1
verdict: CONDITIONAL
effect: Oasis-500M ramp frames looked 2.8x slower than saturated frames (2301.75 vs 832.08 ms/frame) on a cold process; after ONE warm pass over the same shapes the identical ramp frames ran at 724.29 vs 727.44 ms/frame — ratio 2.77x -> 1.00x. The window size explained none of it.
evidence: runs/oasis500m-sm100-bringup/ramp-cold.json (warmup=0, repeat 0 vs repeat 1); contract-median5.json
source: task/oasis500m-sm100-bringup
date: 2026-07-31
model-scope: any workload that walks a ladder of distinct shapes before settling
preconditions: the ramp and the steady state run the SAME code on DIFFERENT shapes; the shape ladder is bounded and repeats across runs; you can afford one untimed pass to prewarm it
failure-modes: reporting a ramp/steady ratio from a cold process attributes an allocator/autotune artifact to the algorithm; conversely, prewarming and then quoting the ramp as production cost hides a real first-request latency the user actually pays; a paired A/B whose first arm is session-cold charges that entire ladder to whichever arm ran first
---

A sliding-window rollout that grows to a cap (`start_frame = max(0, i + 1 -
max_frames)`) runs a *different shape every frame* until it saturates. Oasis-500M
walks T = 2, 3, ... 32 and then holds at 32 forever. The naive expectation is
that the ramp is cheaper, because the windows are smaller. The observed ramp was
**2.8x more expensive per frame** — and that inversion is a well-known trap
worth naming, because it looks exactly like an algorithmic finding.

It is not one. Measured on SM100 with `--warmup 0`:

| | ramp (i < 31) | saturated (i >= 31) | ratio |
|---|---|---|---|
| repeat 0 (cold process) | 2301.75 ms/frame | 832.08 ms/frame | 2.77x |
| repeat 1 (same process) | 724.29 ms/frame | 727.44 ms/frame | 1.00x |

Same shapes, same code, same order — the second pass erases the entire effect.
The cost is **first-touch per distinct shape**: cuDNN/cuBLAS heuristic and plan
selection, caching-allocator blocks that do not yet exist at those sizes, and
(in this stack) a rotary freq cache that misses on every new sequence length.
Thirty distinct shapes each pay it once, and a 39-frame reference run charges
all thirty to the ramp because it never revisits them.

## What to do with it

1. **Report the two regions separately, and say which one is warm.** Averaging a
   cold ramp into a steady-state metric is how "154 ms per forward" gets
   published for a step that actually costs 59 ms warm. Both numbers are true;
   only one of them is the optimization target.
2. **Prewarm every arm before a paired A/B.** This is the sharp edge. A ladder
   this expensive, charged entirely to whichever arm the session happened to
   start with, will swamp the effect you are trying to measure — and it will do
   so in a direction that looks like a win.
3. **Do not "optimize" the ramp before checking it is warm.** The obvious
   candidates (bucket the shapes, pad to the cap, capture per-shape graphs) all
   target a cost that one untimed pass already removes for free.
4. **Then decide whether the cold cost is real for your product.** For a
   long-running server it is amortized to nothing. For a cold-start batch job
   that renders 40 frames and exits, it is most of the wall clock — and the fix
   is a warmup pass over the shape ladder, not a kernel.
