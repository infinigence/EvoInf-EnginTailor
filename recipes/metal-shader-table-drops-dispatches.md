---
id: metal-shader-table-drops-dispatches
op: e2e.pipeline
technique: profiling
bottleneck: attribution-gap
hardware: applegpu_g17d (Apple M5 Ultra), macOS 27.2.1, xctrace 27.2, MLX 0.32.4
regime: Metal System Trace with the shader profiler, decode/verify and long prefill of a native MLX engine
verdict: CONDITIONAL
effect: e1k verify: the loop-mix chain was recorded 24 times per cycle against 48 dispatched, attention-side rms_fused 0 of 64; the "stall" windows (30.5 / 11 / 4.2 us medians) matched the untraced price of the missing kernels (38.4-39.0 us), so the stall hypothesis was falsified; e100k prefill: shader rows cover 20.40 s of GPU time while the engine's command-buffer GPU intervals are busy 23.92 s, so idle computed from shader rows (5.5 s) overstated the real GPU idle (1.8 s) threefold
evidence: runs/native-verify-inproj-stall-a/RESULT.md (task STOP, falsified, 2026-11-26); e100k prefill comparison on capture native-s4-attainable-roofline-a-e100k-1 (manager, 2026-11-27, recorded in campaigns/inkling2-native-m5ultra/evidence/fusion-analysis-20261127/moe-fusion.html evaluation table); local draft runs/native-verify-inproj-stall-a/evidence/r0/recipes/metal-shader-timeline-coverage-check.md (local run archive, untracked)
source: runs/native-verify-inproj-stall-a; capture native-s4-attainable-roofline-a-e100k-1 (tip dd4cfdf3)
date: 2026-11-26
model-scope: any
preconditions: an xctrace Metal System Trace export with both the shader-profiler intervals table and the GPU (command buffer) intervals table
failure-modes: treating a shader-free window inside an encoder as GPU stall; computing GPU idle from the union of shader rows; trusting per-class totals from the shader table without checking per-kernel counts against the code
---

## Mechanism

The shader-profiler table of a Metal System Trace can miss dispatches that did execute. A window with no shader row
then looks like idle or a stall, but the GPU was running the unrecorded kernels and their barriers. The GPU-interval
(command buffer execution) table does not have this gap: it records when the GPU was busy for the process, without
naming kernels.

Two instances on the same engine:

- **Verify cycle.** Every GEMV family appeared at its code count, but the loop-mix chain appeared 24 times per cycle
  against 48 dispatched, and the attention-side RMS norm 0 of 64. The dropped dispatches were the attention-side
  instances, each launched right after an `attn_res` / FP32 copy. The "stall" windows sat exactly where they run and
  matched their untraced price.
- **Long prefill.** Over one e100k prefill the shader rows cover 20.40 s while the GPU intervals are busy 23.92 s.
  Idle from shader rows was 5.5 s; real GPU idle was 1.8 s.

## What to do

1. For attribution, count shader rows per kernel name per cycle and compare with the dispatches the code issues
   (grep the call sites and the visit schedule).
2. If counts fall short, price the missing chain untraced at production shapes and assign it to its own class.
3. For idle and occupancy, use the GPU-interval table of your own process (top-level events), not the union of
   shader rows.
4. Only a window that survives both checks is a stall candidate.

## Unknown

Why the profiler drops these dispatches. They share pipeline names with recorded instances.
