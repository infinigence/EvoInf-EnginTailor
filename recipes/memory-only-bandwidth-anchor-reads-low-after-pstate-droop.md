---
id: memory-only-bandwidth-anchor-reads-low-after-pstate-droop
op: e2e.pipeline
technique: profiling
bottleneck: memory-bandwidth
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: roofline anchors (sum / rowsum / copy over 4 GiB BF16) measured between host synchronizations
verdict: CONDITIONAL
effect: isolated memory-only anchor dispatches without preceding GPU compute read 350-550 GB/s in unheated runs and 700.7 GB/s in one capture, against 1088.7 GB/s median (1110.0 max) for `sum` once a 4096x4096 BF16 matmul keep-warm precedes each anchor; 10 interleaved rounds stable with the keep-warm
evidence: campaigns/inkling2-native-m5ultra/evidence/attainable-roofline-20261126/RESULT.md (Executive Summary 1, anchor table R2.1) and attainable.json anchors; runs/native-s4-attainable-roofline-a/RESULT.md; read-only calibration unit (owner-ordered), no engine change
source: runs/native-s4-attainable-roofline-a (agy / gemini-4-neon worker, 2026-11-26)
date: 2026-11-26
model-scope: any
preconditions: an Apple GPU whose clock (AGX P-state) can drop between short host-synchronized dispatches; the anchor is a short, memory-only kernel
failure-modes: a byte floor computed from a drooped anchor is too low a bandwidth and makes the engine look closer to the roof than it is (or a later anchor makes it look further); comparing anchors from different captures without a keep-warm mixes clock states
---

## Mechanism

A memory-only dispatch of a few milliseconds, issued after a host synchronization with no GPU compute before it,
can run at a reduced GPU performance state. Bandwidth then reads far below what the same kernel reaches when the GPU
is busy. Production decode never sees this, because the GPU is kept busy; a calibration script that times one
anchor at a time does.

## What to do

- Run a short compute kernel (here two 4096×4096 BF16 matmuls) immediately before each anchor measurement, inside
  the same synchronization window.
- Interleave anchors and repeat (≥ 10 rounds); report min / median / max, and pick the anchor statistic you use for
  the floor explicitly.
- Prefer an anchor measured in the same process and session as the workload; cross-check with a production-shape
  dependent chain (here a 925 MB BF16 GEMV ladder reached 1090.3 GB/s).
- Apply the same keep-warm to any model-free micro-probe (dispatch boundaries, streaming bandwidth).

## Where it does not hold

- Long anchors (hundreds of ms) or anchors preceded by compute are not affected.
- Other chips may have different clock policies; the keep-warm costs little, so keep it.
