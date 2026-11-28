---
id: residual-add-norm-fusion
op: rmsnorm
technique: op-fusion
bottleneck: launch-bound
hardware: sm_100 (SM100)
regime: decode, batch=1
verdict: CONDITIONAL
effect: kernels/tok 1059 -> 987 (-72, deterministic); ms/tok 13.60 -> 13.22 (~1.03x, PROVISIONAL - contended box); top-1 IMPROVED 99.2% -> 100%
evidence: gate top-1 128/128 = 100%, -72 re-confirmed via count_launches; runs/qwen3-4b-sm100-launch-count
source: runs/qwen3-4b-sm100-launch-count
date: 2026-07-12
transfer: qwen3-0.6b/apple-m1-pro/mlx-b1 (2026-07-29) — a packed-embedding-aware route repair made the fixed TG128 residual/non-QK-norm fusion fully live and cut the exact graph 626->399 dispatches; diagnostic stage GPU duration fell 6.628333->5.859876 ms, but the sole paired product draw regressed B/A to 1.048771 with 4/6 negative blocks and 8.238% CV. This reinforces that an exact launch cut and local GPU-duration drop do not authorize an e2e WIN; preserve the product A/B and stability gates. Qwen3-0.6B / Apple M4 / synchronized BF16 B1 P512 O128 (2026-10-02), runs/m4-residual-norm-fusion: narrow compiled, wider unchanged-MLP composition and direct TG256 Metal trials gave median paired gains 0.338159%, -0.601949%, -1.047063% with 3/5,1/5,1/5 positive blocks; all 30 bilingual gate arms stayed 220/222. Direct Metal cut 1099->875 non-view primitives (not exact launch counts) but failed E2E admission. Supervisor verified the restored runtime and archived STOP; no prototype entered the campaign tip. This tests the warning, not hardware impossibility.
model-scope: dense-transformer (pre-norm residual architecture)
preconditions: flashinfer fused_add_rmsnorm available, residual-add feeding a norm (pre-norm blocks), worthwhile ONLY where launch gaps are not already hidden
failure-modes: SUB-LINEAR under a CUDA graph — the graph already hides inter-kernel gaps, so -72 launches bought only ~0.16 ms; do not expect the 2026-07-11 super-linear hypothesis to hold post-graph
---

Fold the residual add into the next RMSNorm via
`flashinfer.norm.fused_add_rmsnorm`, restructuring the engine path to carry
(residual, delta) pairs. Oracle untouched.

**Mechanism and the boundary:** launch-count reduction pays super-linearly
only while inter-kernel gaps are exposed (eager, or badly-scheduled paths).
Once a CUDA graph hides the gaps, the same reduction pays only the kernels'
own duration — near-zero for tiny adds. Check which side of that boundary
your path is on BEFORE dispatching this class of work (profile_ops for the
busy split; the wall ledger for gap exposure).

**Numerics bonus:** the fused kernel's fp32-internal reduction *removed* the
baseline's single 1-ULP argmax flip — top-1 went to 100%. Fusion can improve
agreement, not just speed.
