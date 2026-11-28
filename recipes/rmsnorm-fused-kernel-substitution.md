---
id: rmsnorm-fused-kernel-substitution
op: rmsnorm
technique: kernel-substitution
bottleneck: launch-bound
hardware: sm_100 (SM100), sm_103 (SM103)
regime: decode, batch=1
verdict: WIN
effect: e2e 18.14 -> 13.65 ms/tok (1.33x) on sm_100; 5.18 -> 3.31 ms/tok (1.56x) on sm_103
evidence: gate top-1 127/128 = 99.2% PASS, negative control convicts; runs/qwen3-4b-sm100-latency-v2
source: runs/qwen3-4b-sm100-latency-v2
date: 2026-07-12
model-scope: any (norm is model-family-agnostic)
preconditions: flashinfer importable, launch-bound decode path, engine path only (oracle untouched)
failure-modes: FAILS the op-level filter at atol/rtol=1e-4 (1-ULP reduction-reorder class — expected, not a bug; the e2e gate is the authority), REJECTED under the retired bit-exact bar
transfer: sm_103/Qwen3-4B 2026-07-12 HELD (1.56x via ENGINETAILOR_NORM_BACKEND=flashinfer)
---

Replace the multi-kernel eager RMSNorm (pow/mean/rsqrt/mul chain, ~7
pointwise+reduction launches) with a single fused kernel
(`flashinfer.norm.rmsnorm`) on the graph decode path.

**Mechanism:** on a launch-bound path the win is super-linear in kernel-count
reduction — each removed launch also removes an inter-kernel scheduling gap
under the CUDA graph. The kernel's fp32-internal reduction reorders vs the
reference's op sequence (≤1-ULP class), so it can NEVER pass a bit-exact bar
and will typically FAIL a tight op-level allclose — judge it end-to-end.

**History worth knowing:** this exact kernel was REJECTED under the old
free-running bit-exact gate and re-qualified when the gate moved to
teacher-forced top-1 — the canonical proof that acceptance criteria evolve
and rejects must stay executable.
