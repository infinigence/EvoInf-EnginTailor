---
id: fixed-contract-vla-megagraph-ladder
op: e2e.pipeline
technique: graph-boundary-ladder
bottleneck: launch-bound
hardware: sm_100 (SM100)
regime: VLA flow-matching action generation, batch=1, fixed two-camera input, fixed 10-step Euler schedule
verdict: WIN
effect: Wall-OSS representative verified states 684.920 -> 80.212 ms (8.54x trajectory anchor, not one paired ablation); paired wins were RMSNorm -8.75%, suffix graph -71.705%, flat action graph -31.320%, vision graph -32.421%, and prepared boundary -5.877%; one whole-call graph regressed +2.266% and STOPped
evidence: docs/WALLOSS-SM100-ENGINETAILOR-TRAJECTORY.md; paper/manifests/walloss05-sm100-optimization-trajectory-20260728.json; task-local R6--R12 RESULT.md files and paired JSON receipts
source: tasks/walloss05-sm100-rotpos-graph-r6 through walloss05-sm100-whole-call-graph-r12
date: 2026-07-28
model-scope: fixed-shape VLA / diffusion / flow-matching pipelines with expensive host orchestration around repeated device work
preconditions: exact model and shape contract; stable tensor addresses; no hot-path host scalar reads; capture-safe indexing; immutable graph ownership; paired opposite-order A/B; output oracle plus a negative control
failure-modes: local graph timing can hide a cross-process kernel race; micro-oracle exactness can fail at the first real layer; a prepared-input bridge can move rather than remove synchronization; fewer graph launches can regress when one graph has tens of thousands of nodes; cross-epoch medians are not additive
transfer: use the ladder as a decision procedure, not as a fixed implementation — repair capture prerequisites, capture the repeated suffix, flatten only when the boundary is measured, capture fixed upstream towers, certify the smallest host/device boundary, and stop coarsening when paired wall time no longer improves; Apple M4/MiniCPM5-2B BF16 2026-10-04 ADAPTED decoder-block boundary (worker2.059548% and independent manager2.004731%; separate counterbalanced40-arm sets; no CUDA replay or kernel-count claim)
---

A fixed-shape VLA pipeline should be optimized as a sequence of measured
execution boundaries, not by jumping directly to one whole-model graph or one
arithmetic kernel.

On Wall-OSS-0.5/SM100, the initial profile was dominated by wall-minus-GPU-busy
time and about 25,886 launches. The successful sequence was:

1. fuse the repeated small RMSNorm sites;
2. repair a real `rot_pos` shared-memory race before trusting graph replay;
3. make indexing and buffers capture-safe, then capture the repeated action
   suffix;
4. flatten the complete 10-step action body only after the suffix graph proves
   launch headroom;
5. capture the fixed-shape vision tower as a sibling graph;
6. replace the remaining scalar/D2H synchronization with a certified prepared
   boundary;
7. test, then reject, the final two-graphs-to-one-graph coarsening when it is
   slower.

The paired effects were:

| stage | baseline | candidate | effect |
|---|---:|---:|---:|
| fused RMSNorm | 595.250 ms | 543.195 ms | -8.75% |
| suffix graph | 669.384 ms | 189.405 ms | -71.705% |
| flat action graph | 176.533 ms | 121.243 ms | -31.320% |
| vision + action graphs | 125.135 ms | 84.565 ms | -32.421% |
| prepared boundary | 85.221 ms | 80.212 ms | -5.877% |
| whole-call graph | 80.051 ms | 81.865 ms | +2.266%, STOP |

Do not add the millisecond deltas across rows: every stage has its own
same-process baseline and environment epoch. Use the rows for causal
attribution and use a separately labelled representative-state ladder for
trajectory visualization.

The decisive discriminator is wall time versus GPU busy. R7 gained 55.3 ms
while GPU busy fell only 1.75 ms; R9 gained 40.6 ms while GPU busy fell only
0.55 ms; R11 gained 5.0 ms while GPU busy was essentially unchanged. Those are
host-orchestration wins. By R11, about 72.09 ms of an 80.21 ms call was GPU busy,
so another launch-only optimization had a small ceiling.

That ceiling predicted the R12 result. Combining a 1,071-child vision graph and
an 18,719-child action graph into one 19,839-child graph removed one host graph
boundary, but the child timeline improved only about 0.176 ms and end-to-end
latency regressed 1.814 ms. “One launch” is therefore a topology descriptor,
not an optimization objective.

Keep every accepted stage as a rollback. Stop graph-boundary coarsening when the
paired result misses the bar, then re-profile device arithmetic. Only pursue an
arithmetic megakernel when kernel-level evidence identifies a recoverable
device-time ceiling large enough to move the end-to-end metric.


## Transfer: MiniCPM5-2B on Apple M4, 2026-10-04

The boundary ladder transfers as a decision procedure: local compilation/table
composition was independently admitted first; the next complete explicit-array
block body preserves native BF16 projections, attention and SwiGLU while driving
moving KV/index state. Worker1655.756135->1621.655049ms and fresh manager
1637.895668->1605.060261ms both satisfy their prospective confidence/case rules.
These are separate complete40-arm sets, not a combined estimate. Gate432/433,
corrupt0/433 and all16 complete frozen-answer pairs pass (14 identical/two
equivalent). Native allocation/growth and Python state publication remain
outside the pure body; full-step and prefill graph scopes remain unresolved.
Actual compiled graph retains separate residual Add/cast/square/reduction nodes;
one compiler boundary does not prove that fusion or fewer physical GPU launches.

Archived result (`../runs/minicpm-decoder-block-compile/RESULT.md`, not distributed) and
manager admission (`../campaigns/minicpm5-m4-agent-18h/measurement-review/BLOCK-ADMISSION-REVIEW.md`, not distributed)
bind source, ownership probes, all answers and both raw timing receipts.
