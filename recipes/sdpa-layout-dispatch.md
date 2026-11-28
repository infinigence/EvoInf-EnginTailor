---
id: sdpa-layout-dispatch
op: attention.prefill
technique: layout-change
bottleneck: dispatch-fallback
hardware: sm_100 (SM100)
regime: prefill (large seq)
verdict: WIN
effect: op-level 0.87x (LOSING to cuBLAS reference) -> 3.10x, from a layout change alone
evidence: ops/attention.py harness measurement, README "Fused kernels are picky"
source: README.md (ops/attention.py lesson 1), commit c5c9573
date: 2026-07-11
model-scope: any
preconditions: any fused kernel with backend dispatch (sdpa, flash-attn, flashinfer JIT)
failure-modes: the fallback is SILENT - wrong layout/dtype and sdpa quietly takes its MATH backend; you see a slowdown, not an error
---

Fused attention kernels dispatch by tensor layout: 3D `(heads, seq, dim)`
inputs silently fell back to sdpa's MATH backend and LOST to plain cuBLAS
(0.87x); reshaping to the 4D `(batch, heads, seq, dim)` layout the
flash/efficient backends require flipped the same call to 3.10x.

**Mechanism:** library kernels are portfolios with a dispatcher in front;
the dispatcher's happy path is narrow (layout, dtype, head_dim, mask form)
and its fallback is silent. **Layout decides dispatch. Measure, never
assume** — and when a "fast" library call underperforms, suspect dispatch
before suspecting the kernel. Diagnose by forcing backends explicitly
(sdpa_kernel context / backend env toggles) and comparing.

Generalizes to every dispatching library in the stack (flashinfer JIT paths
included) and to dtype choices as much as layout.
