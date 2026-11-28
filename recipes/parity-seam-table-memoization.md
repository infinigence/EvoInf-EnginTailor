---
id:          parity-seam-table-memoization
op:          rope
technique:   host-sync-elimination
bottleneck:  launch-bound
hardware:    applegpu_g13s (Apple M1 Pro, 14-core GPU, Metal 4)
regime:      decode, B=1, prompt=512 output=128, max-context=2048
verdict:     WIN
effect:      synchronized decode 16.438178 -> 15.400977 ms/token (-6.310%) inside the gate; independent bench A/B agreed at 16.428271 -> 15.443172 (-5.996%); RoPE tables alone -5.714%, RMSNorm weight cast alone -0.253%
evidence:    GATE PASS, teacher-forced 126/128 = 98.438% and sequential B=4 63/64 = 98.438% both unchanged from the accepted default; negative control convicted 0/128 and 0/64; numbers in runs/qwen3-06b-m1pro-mlx-relaxed-exploratory/
source:      runs/qwen3-06b-m1pro-mlx-relaxed-exploratory
date:        2026-07-24
transfer:    Qwen3-0.6B / Apple M4 / BF16 (2026-10-02), runs/m4-compile-parity-seams: existing per-instance table/weight memoization retained under compiled-seam reuse with unchanged 220/222 gate and 16 frozen answers; memoization was already in the dispatch baseline, so no additional memoization speedup is claimed | MiniCPM5-2B / Apple M4 / BF16 / agent-v1 B1 ctx4096 o256 (2026-10-04), runs/minicpm-local-parity-compile; combined ordered local compilation plus instance-owned position tables HELD, worker2.498540% and fresh manager3.494724% request gains in separate40-arm v2 sets, upper95%0.979815/0.972367;430/433 EN262/262 ZH168/171, corrupt0/433, all16 complete frozen answers identical; independent quality green, integration b2b69a71, peak+47201228bytes; no separate seam/table gain attribution, no larger-graph or public-delivery qualification claim
model-scope: dense-transformer, gqa
preconditions: a cross-backend parity seam replaced a fused vendor kernel with explicit ops, the decode step is host-dispatch bound (measure the schedule/build share first), and the recomputed quantity depends only on position and weights
failure-modes: memoizing a quantity that depends on activations; growing the table per step instead of per bucket, which trades recompute for reallocation; claiming the win on a product path that never installs the seam
---

## Mechanism

Numerical-parity work replaces a backend's *fused* op with an explicit
operation sequence that matches a reference's cast and ordering seams. That is
the right move for correctness — on this target it is what repaired sequential
B=4 from 62/64 FAIL to 63/64 PASS (`cross-backend-norm-rope-cast-parity`).

But it silently converts one kernel launch into a dozen, **and it re-derives
position-only constants on every call**. The explicit NeoX RoPE here rebuilt
`arange`, `inv_freq`, the outer product, a concat, `cos`, and `sin` on all 56
rope calls per model call — 7,168 rebuilds per 128-token request — even though
every value depends only on the position index and the layer's frozen `base`
and `scale`.

When the decode step is host-dispatch bound, that recompute is nearly pure
overhead. The profile named it before any code was written: of 16.44 ms/token,
`async_schedule` was 12.19 ms (61.3%) and `lazy_graph_build` 3.68 ms (18.5%),
against only 4.02 ms (20.2%) of actual sync wait — 79.8% host/control. Fewer
primitives per step is therefore a direct wall reduction, and it needs no
kernel and no new dependency.

Memoizing the tables is **algebraically identical**, not an approximation:
row `p` of a table built over `arange(0, rows)` is the same FP32
`p * scale * inv_freq` the per-call version computes for `arange(offset,
offset + L)`, so slicing `[offset:offset+L]` reproduces it bit for bit. That is
what makes this safe to apply to a seam whose entire purpose is parity — the
gate counts came back *identical* (126/128, 63/64, 2/2, Paris), not merely
above threshold.

## Steps

1. Profile first and confirm the step is dispatch/graph-build bound, not
   GPU bound. If sync wait dominates, this recipe recovers little.
2. Find parity seams that recompute position-only or weight-only constants
   per call. Activation-dependent values are not candidates.
3. Memoize on the *instance*, not the class, so two runners in one process
   stay independent.
4. Grow tables to a coarse row granularity (1024 here) so a decode stream
   rebuilds at most once per bucket rather than once per token.
5. Prove bit-identity against the original on a synthetic offset sweep that
   **crosses the growth boundary**, before spending a gate.
6. Isolate each sub-lever. Here the RoPE tables carried -5.714% and the
   RMSNorm FP32 weight cast only -0.253% against 0.100% session drift — one
   cheap op next to the norm's own FP32 reduction is not worth reporting as a
   lever.

## Gotchas

- The payoff scales with *how many* explicit ops the seam added and with how
  dispatch-bound the step is. On a graph-captured or GPU-bound path, expect
  much less; re-verify, do not assume.
- Peak memory rose 1.601 -> 1.774 GiB for the composition. On a 16 GiB unified
  target that is affordable; on a tighter budget, weigh it.
- Scope the claim to the path that actually installs the seam. On this target
  the stock `generate_step` product benchmark installs no variant at all, so
  this win is measured and stated on the synchronized runner path only.
