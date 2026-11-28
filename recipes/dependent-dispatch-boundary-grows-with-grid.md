---
id: dependent-dispatch-boundary-grows-with-grid
op: e2e.pipeline
technique: op-fusion
bottleneck: launch-bound
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, two dies, 96 GB), MLX 0.32.4
regime: decode and exact MTP verify, batch 1, chains of dependent dispatches inside one command buffer
verdict: CONDITIONAL
effect: model-free probe, cost of one dependent boundary vs grid size: 16-256 threadgroups 0.67-1.04 us, 1,024 1.72 us, 4,096 2.44 us, 13,824 7.60 us; in the engine the gap after an expert kernel (6,912 threadgroups) is 4.6 us vs about 1.2 us after small kernels, so 9.2 of the 12.8 us of boundaries per MoE visit sit after the two expert kernels
evidence: campaigns/inkling2-native-m5ultra/evidence/fusion-analysis-20261127/data/boundary_vs_grid.json and data/visit-chain.json (xctrace shader table, 137 e1k verify cycles, 4,375 complete NVFP4 visit chains); report moe-fusion.html Figures 2 and 4; read-only, no judge trial
source: campaigns/inkling2-native-m5ultra/evidence/fusion-analysis-20261127/boundary_vs_grid.py and moe_attr.py
date: 2026-11-27
model-scope: any
preconditions: the chain is GPU-bound with dependent dispatches back to back (no host gap); the boundary is measured as dependent chain minus independent dispatches of the same kernel, with the GPU clock kept up
failure-modes: pricing every boundary at one constant (1.5 us) overstates fusions next to small kernels and understates those after large grids; a single-threadgroup chain reads 4.6 us for latency reasons unrelated to grid drain; removing a boundary that is off the critical path saves nothing
---

## Mechanism

Between two dependent dispatches the GPU has to drain the last threadgroups of the first kernel and fill the
machine with the second. That cost is not a fixed launch price. It grows with how many threadgroups the producer
had in flight: a kernel with thousands of threadgroups leaves a long tail of finishing groups, and on a two-die
part both dies must finish before the consumer starts.

Measured on the M5 Ultra with a synthetic kernel (each threadgroup 256 threads, 8 FMAs per thread), boundary =
(time of 256 dependent dispatches − time of 256 independent dispatches) / 256:

| threadgroups | 1 | 4 | 16 | 64 | 256 | 1,024 | 4,096 | 13,824 |
|---|---|---|---|---|---|---|---|---|
| µs per boundary | 4.61 | 1.85 | 0.91 | 1.04 | 0.67 | 1.72 | 2.44 | 7.60 |

In the engine the same shape shows up: the weighted median gap after kernels ≥ 20 µs is 4.84 µs (144 per cycle),
after kernels < 5 µs 2.48 µs (722 per cycle). In one NVFP4 MoE visit (118 µs) the boundaries are 1.2 / 1.3 / 1.2 µs around the
router and top-k, and 4.6 / 4.6 µs after the two expert kernels.

## What to do

- Price a fusion by the boundary it removes, using the producer's grid size, not a single per-launch constant.
- Fusions between small kernels save about 1 µs per boundary on this chip; the expensive boundaries are after
  large-grid kernels, and those are the hardest to fuse (the consumer needs all of the producer's output).
- Before fusing, check the boundary is on the critical path (see the dispatch-removal recipe in this library).

## Where it does not hold

- Single-die GPUs: the curve is likely lower and flatter; re-run the probe.
- A boundary that already overlaps a host gap or a command-buffer commit costs less than the probe says.
