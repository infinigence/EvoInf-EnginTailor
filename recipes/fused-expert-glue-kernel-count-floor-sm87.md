---
id:          fused-expert-glue-kernel-count-floor-sm87
op:          e2e.pipeline
technique:   op-fusion
bottleneck:  launch-bound
hardware:    sm_87 (Jetson Orin)
regime:      flow-matching / diffusion denoise, batch=1, tiny M (action-token) expert layers under a CUDA graph
verdict:     WIN
effect:      Pi05 A-stage glue: single-kernel AdaRMSNorm affine + RoPE reclaim -31.55 ms on the #3 stack (347.55 -> 316.00, -9.1%); cumulative adarms+orch+fused 365.95 -> 316.00 (-13.7%); gate relerr IMPROVES 5.859e-3 -> 3.906e-3; enginetailor 316.0 BEATS PhyAI fair 332.5 by 16.5 ms
evidence:    gate_pi05 candidate-vs-oracle PASS @8e-3 (relerr 3.906e-3); §0 in-graph microbench ranks glue, per-fusion microbench net-positive; PhyAI live anchor 332.54 ms; runs/pi05-enginetailor-orin-fused-a-expert-runner
source:      task/pi05-enginetailor-orin-fused-a-expert-runner
date:        2026-07-25
model-scope: any iterative-denoise expert with a per-layer pointwise chain (norm-affine, RoPE, gated-residual, act*mul) replayed many times inside a CUDA graph
preconditions: the per-op data is memory-TINY (M<=~64 tokens) so each eager pointwise op is dominated by a fixed per-kernel in-graph floor (~3.5 us on sm_87), NOT HBM bandwidth; the loop is captured/replayed as a CUDA graph (launch overhead already collapsed, so the win is EXEC = per-kernel fixed cost x kernel-count); a candidate-only module-swap / function-patch seam exists to install fused kernels during CAPTURE without touching the frozen oracle; fp32-accumulate where the oracle reduces in fp32
failure-modes: a fused op that is MORE accurate than the eager bf16 reference (e.g. fp32-accumulate RoPE) drifts AWAY from the bf16 oracle and can breach the relerr bar in isolation — check the e2e gate, not just per-op max|Δ|; forcing intermediate bf16 rounding to "match eager" can DOUBLE-ROUND and drift further; act*mul / GEMM-epilogue fusion buys ~0 at M=50 (the gemm-swiglu-epilogue WIN is large-M only); first triton-kernel JIT must happen in the capture WARMUP (side stream) or capture fails
transfer:
---

**Mechanism.** An iterative-denoise expert (Pi05 Gemma-300M: 18 layers × 10 flow
steps) replays a per-layer *pointwise chain* — AdaRMSNorm (fp32 variance +
normalize + `(1+scale)+shift` affine), RoPE, gated-residual, `act(gate)*up` — many
times inside a manual CUDA graph. Under the graph, **launch overhead is already
collapsed**, so what remains is pure GPU *execution*. The suffix is only M=50
action tokens, so each of these ops moves ~100 KB — at HBM peak that is ~1 µs, yet
a §0 CUPTI-free in-graph microbench measures each 50×1024 eager AdaRMSNorm at
**~35 µs** (it is ~9 tiny eager kernels). The cost is therefore a **fixed
per-kernel in-graph floor (~3.5 µs on sm_87), not bandwidth** — the glue is
*kernel-count-bound*.

So the lever is **collapse each pointwise chain to ONE Triton kernel**. Fewer
kernels → fewer fixed-cost floors × (18 layers × 10 steps). This is the same
"remove tiny in-graph kernels" mechanism as `adarms-modulation-table-precompute`
(which removed 370 tiny dense GEMMs for +16 ms), applied to the remaining
elementwise/norm glue rather than the modulation GEMM.

**Ranking first (do not blind-fuse).** The §0 microbench ranked the glue:
RMSNorm-affine 12.9 ms (370 sites) ≫ RoPE 8.0 ms ≫ gated-residual 3.6 ≈ KV-cat 3.5
≫ `act*mul` 2.0. Fuse the biggest first; `act*mul` and QKV/gate_up merges are ~0 at
M=50 (the `gemm-swiglu-epilogue-fusion` WIN needs large M — DID_NOT_HOLD here).

**Faithfulness is the surprise.** The fused AdaRMSNorm is fp32-accumulate (matches
the oracle's fp32 `_norm` + affine, rounds to bf16 once) and actually **lowers** the
candidate-vs-oracle relerr (5.859e-3 → 3.906e-3) — it is *more* faithful than the
eager path. A fused RoPE, however, is subtle: an fp32-accumulate rope is *more*
accurate than the oracle's **bf16** `q*cos + rotate_half(q)*sin`, so it drifts AWAY
from the oracle and breaches the bar *in isolation* (9.8e-3); trying to "match eager"
by rounding each product back to bf16 double-rounds and drifts *further*. The
shipped stack (norm+rope together) is 3.906e-3 because the fused norm's improvement
dominates the error budget. **Lesson: judge fused-op faithfulness by the e2e gate,
never by per-op max|Δ| on random inputs** (which is inflated by 1-bf16-ULP at the
element magnitude).

**Install seam.** Swap the expert norm modules + patch `apply_rotary_pos_emb` for
the duration of A-graph CAPTURE only (nested inside the adarms-table swap so the
fused norm reads the table gather), restore in `finally`. The captured graph
re-issues the fused kernels; the frozen oracle and the default path stay
byte-identical. Env-gated `ENGINETAILOR_PI05_FUSED_A`, kill-switch OFF.
