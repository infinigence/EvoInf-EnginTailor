---
id:          captured-body-hoist-armed-slot-value-keyed
op:          e2e.pipeline
technique:   precompute-hoist
bottleneck:  capture-incompatibility
hardware:    sm_100 (SM100)
regime:      iterative denoise / decode whose inner body is ONE captured CUDA graph replayed N times per outer step, B=1
verdict:     WIN
effect:      Oasis-500M adaLN step table hoisted out of the captured T=1 body: in-graph incremental body 2.057 -> 1.965 ms/run and 533 -> 522 launches/forward (-0.830 ms/frame), e2e ms_per_frame_saturated 28.63 -> 28.09 (+1.87%, median-of-5 round-blocked, 5/5 same sign). Host tax measured separately: the hoist ADDS ~22 eager launches/frame at ~8.6 us each, so 0.29 of the 0.83 ms never lands
evidence:    enginetailor.models.oasis.gate 200 frames GATE PASS, rel-L2 0.000e+00 all six stages, worst single frame 0.000e+00, 0/138,240,000 decoded bytes differ, negative control convicts (rel-L2 7.354e-01); schedule-poisoning falsification bit-identical at M=9 and M=5; runs/oasis-adaln-mstack-frame-hoist/evidence/{hoist-exactness,fallback-probe,paired-ab-c2,kernel-profile-graph_nomstack-graph}.json
source:      task/oasis-adaln-mstack-frame-hoist
date:        2026-08-01
model-scope: any engine with a fixed-shape captured inner body whose per-iteration conditioning is determined before the first iteration
preconditions: the inner body is captured ONCE and replayed (so Python in the body runs only at capture time and the address of every buffer it reads is frozen); the quantity to hoist is determined before the capture point, or a warmup regime (a ramp, a prefill) exposes it earlier; the hoisted value can be selected by an observable the body already receives
failure-modes: allocating the slot lazily inside the capture puts it in the graph's private pool; capturing warmups against a ZEROED slot silently degrades any downstream per-shape torch.equal verdict into a trivially-true one (scale=shift=0), permanently demoting a fused kernel — fill the slot with a real row before the capture's warmups; keying the selector on a step COUNTER rather than an observed value makes a desync a wrong answer instead of a slow one; the eager rebuild lands AFTER the reuse key's device->host drain, so it is exposed latency, not overlapped work — count added eager launches against deleted in-graph ones before believing the in-graph delta
transfer:
---

A captured inner body is a wall with two properties: **Python inside it runs
only at capture time**, and **every buffer address it reads is frozen at capture
time**. So the usual hoist — "compute this once outside the loop, index it
inside" — is not expressible: the thing to hoist does not exist yet when the
body is captured, and if it did, it could not be re-pointed afterwards.

The pattern that works has three parts.

## 1. Arm a fixed-address slot BEFORE the capture, unconditionally

Allocate the destination buffer the body will read — one row, the exact shape of
one iteration's worth of the hoisted quantity — and let the capture bake a
pointer to it. Then fill it from the host before each replay.

The important word is **unconditionally**. It is tempting to arm only once the
hoisted value is known, which drags the whole "is the schedule learnable before
the capture point?" problem into the capture seam. It is not needed: the body
always reads the slot, and *how the slot gets filled* is a host-side decision
made fresh on every iteration. So arming can happen on the first captured frame
with nothing learned at all, and the fast path can switch on later. No
re-capture, so nothing lands in the measured region.

Two allocation gotchas, both silent:

- Allocate outside the capture, or the buffer goes into the graph's private
  memory pool where the *other* captured body may not read it. Assert
  `not torch.cuda.is_current_stream_capturing()`.
- **Fill the slot with a real row before the capture's warmups run.** On Oasis
  the warmups are where a fused pointwise kernel establishes its per-shape
  `torch.equal` verdict against the reference path. A zeroed slot means
  `scale = shift = 0`, both paths agree trivially, and the verdict is recorded
  as true on a degenerate comparison — or, with an uninitialized slot holding a
  NaN, recorded as *false* and the kernel permanently demoted. Either way the
  bug is a silent performance cliff, not a wrong answer, which is worse.

## 2. Key the selector on an OBSERVED value, not on a step counter

The hoisted table has one row per iteration, so something has to say which row.
The obvious choice — a host-side counter incremented per iteration — makes the
schedule **load-bearing**: if the counter ever desyncs, the body silently reads
the wrong row and the answer is wrong.

Instead, index the table by a value the body already receives (here the
diffusion timestep `t`), read that value on the host, and look it up in a dict.
A value the table does not carry takes a fallback that recomputes the row the
per-iteration way — bit-identical to the pre-hoist path by construction, because
it is literally the same ops on the same operands, merely eager. Now a
mis-learned schedule costs **time and never bits**, and the schedule can be
learned from whatever earlier regime happens to expose it (on Oasis, the
window-growth ramp: 10 calls per frame for 30 frames before saturation).

Assert this rather than argue it. The falsification test is to force every
lookup to miss (`row_for -> -1`) and re-run the acceptance comparison: on Oasis
that drove all 153 incremental steps through the fallback and stayed
`torch.equal` to the baseline, at two different step counts (M=9 and M=5).

## 3. Read the selector in a drain you are ALREADY paying

Reading `t` on the host is a device->host sync, and a sync per iteration would
cost more than the row it selects. But an engine like this usually already
syncs once per iteration — here a cache-reuse key `bool(same)`. Fold the two
into one drain with a sentinel:

```python
probe = int(torch.where(same, t[:, -1], minus_one).item())
matched, t_value = probe >= 0, probe
```

`-1` is unreachable for a diffusion index, so one `.item()` carries both the
reuse verdict and the selector. Host scalar reads per frame were unchanged at 30
before and after.

## The accounting that decides whether it is worth doing at all

**Hoisting out of a captured body moves work from in-graph to eager, and eager
is not free — it is EXPOSED.** Everything the host launches between the sync and
the replay is serialized latency, not overlapped work. Measured here: 22 added
eager launches per frame cost ~8.6 us each, so of a 0.830 ms/frame in-graph
saving only 0.54 ms landed (+1.87% instead of +2.9%).

That ratio is the whole design constraint, and it has a direct consequence:
**hoist the schedule-only part across the OUTER loop too.** On Oasis the
conditioning is `c = t_embedder(t) + external_cond(actions)`; the second term
slides every frame but the first is nine fixed vectors for the life of the run.
Memoizing it cut the per-frame rebuild from ~12 eager launches to three
(`+ cond`, `silu`, the GEMM) and took the delivered gain from +1.59% to +1.87% —
a third of the total win, from deleting nine host launches per frame.

Corollary: this pattern also deletes whatever the hoisted quantity was the *only*
consumer of. Once the 33 projection sites read a slice of the armed slot, `c`
itself is dead inside the captured body, so `t_embedder` and its whole
`cos`/`sin`/`cat`/2-GEMM/`silu` chain can be shadowed away — 11 of the 533
in-graph launches per forward, about a quarter of the total saving. Returning an
uninitialized tensor of the right shape and dtype is the cheapest way to do it
(0 launches, the allocation comes from the graph's own pool), and it is sound
exactly when the deadness is structural. It is not a place to be clever: if the
value is ever read, an autoregressive gate convicts at once
(`autoregressive-rollout-compounds-fusion-drift`).
