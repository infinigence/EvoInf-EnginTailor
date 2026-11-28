---
id: decode-m1-gemv-vs-e2e-hbm
op: gemm.projection
technique: kernel-substitution
bottleneck: memory-bandwidth
hardware: sm_120 (RTX 5070 Laptop)
regime: decode, batch=1, CUDA-graph static body GEMVs
verdict: ANTI
effect: Triton/FlashInfer M=1 locals up to ~2–3.5x on mlp.gate/up/down; packed gate_up ≤1.07x; e2e wall only 1.005–1.012x or flat/regress
evidence: gate_qwen35 PASS; runs/qwen35-2b-rtx5070-decode-persistent-gemv/ + runs/qwen35-2b-rtx5070-decode-megakernel-custom-gemv/
source: task/qwen35-2b-rtx5070-decode-megakernel-custom-gemv RESULT.md
date: 2026-07-19
model-scope: hybrid decoder, bf16 body weights already near HBM floor under graph
preconditions: B=1 decode already CUDA-graphed; corrected profile shows body gemvx/fp8 ≳80% GPU-busy; many body GEMVs per token
failure-modes: treating isolated CUDA-graph M=1 role benches as e2e evidence; optimizing compute path without reducing weight bytes/token
---

Isolated M=1 GEMV speedups do **not** compose into end-to-end decode wins
when the graph path is already streaming most of the model weights from HBM
each token.

## Mechanism

1. **Empty-machine vs full step.** A role scoreboard times one GEMV alone
   (hot cache, idle HBM, exclusive SMs). Real decode issues ~O(100) body
   GEMVs per token (MLP + GDN + attn). The same Triton/FlashInfer kernel
   that looked 2–3× in isolation is pressed back toward the **bandwidth
   floor** in the full replay.

2. **Amdahl.** Even large local wins on `mlp.down` / separate `gate`/`up`
   only touch a slice of the ~80%+ `gemm/fp8` bucket. GDN/attn projections
   stay on the default backend.

3. **Bytes, not tiling theater.** Packed `mlp.gate_up` (the big byte role)
   barely moves (~1.07×). Separate gate+up can look 3×+ each while still
   reading roughly the **same weight bytes** as the packed matmul — so the
   HBM invoice does not shrink.

4. **Repeated failure class.** FlashInfer role maps (`mlp.down` ~2.5× → e2e
   ~1.005×) and custom Triton MLP (`triton-mlp` → e2e **1.012×**) are the
   same lesson twice.

## What to do instead

- Do **not** dispatch another bf16 GEMV backend/megakernel arm expecting
  ≥1.03× e2e from role microbenches alone.
- Prefer levers that **cut bytes/token** (selective body bitwidth / quant
  with gate) or attack a profiled bucket that is still above noise after
  HBM is accounted for.
- Keep M=1 scoreboards as **filters**, not acceptance: require same-session
  e2e before claiming a wall win.
