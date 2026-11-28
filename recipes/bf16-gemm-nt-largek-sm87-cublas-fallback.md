---
id: bf16-gemm-nt-largek-sm87-cublas-fallback
op: gemm.projection
technique: triton-bf16-gemm-direct-nt-layout
bottleneck: kernel-selection
hardware: sm_87 (Jetson Orin), torch 2.11+cu130, Triton 3.6
regime: frozen HF-transformer prefill (large-M), single fixed shape, bf16, F.linear (transposed weight)
verdict: WIN
effect: Pi05 Gemma-2B down_proj (968,16384,2048) 6.44 ms cuBLAS -> 2.59 ms Triton (2.49x, up to 2.75x); e2e 383.9 -> 340.9 ms (+11.3%)
evidence: microbench median-25 warm; gate_pi05 relerr 5.859e-3 PASS @ bar 8e-3; kill-switch restores 384.4 ms / 7.812e-3
source: task/pi05-enginetailor-orin-bf16-custom-ops 2026-07-24
date: 2026-07-24
model-scope: any bf16 nn.Linear with LARGE contraction K on sm_87 run as F.linear (weight (N,K), so x@w.T is an NT GEMM); the pathology is layout+K specific, not model specific
preconditions: measure cuBLAS achieved TFLOP/s vs the box bf16 peak PER SHAPE first — the win exists ONLY where cuBLAS is far below peak (down_proj ~35%); shapes already near peak (gate/up ~95%, K=2048) and small-M (M<=64) or small-K shapes LOSE to cuBLAS, so swap exactly the offending op, nothing else; the accept bar must be a relerr tolerance (faithful fp32-accumulate bf16 adds ~2.5e-3 vs fp32, not 0 vs the oracle's own lossy cuBLAS output)
failure-modes: cuBLAS's slow NT fallback is ALSO lossy (9.5e-3 vs fp32) so a faithful fp32-accum Triton kernel DIFFERS from the oracle by ~the oracle's own error (isolated |triton-cuBLAS| ~9.8e-3) — that e2e drift STACKS with any other fusion drift; here it pushed STAGES=LA+down to 1.17e-2 > 8e-3, fixed by dropping the A-stage inductor fusion (bit-identical manual A-graph, STAGES=L) to free relerr budget (combined 5.86e-3); register the kernel as a torch.library custom_op with a fixed (non-autotuned) launch config so it composes with the inductor compile and does not recompile per call; sm_87 shared-mem caps large tiles (BM128/BN256/BK128 OOMs) — keep a cuBLAS fallback
transfer:
---

**cuBLAS bf16 has no good large-K transposed-weight (NT) kernel on sm_87 and
falls back to a slow, lossy path — a direct-layout Triton kernel wins big on
exactly that shape, and nowhere else.**

`nn.Linear` stores its weight `(N_out, K_in)` and computes `x @ w.t()`. For a
K-heavy projection (Gemma-2B `down_proj`: M=968, **K=16384**, N=2048) this NT
GEMM runs at only **~35 % of the sm_87 bf16 peak** (6.44 ms, 10 TFLOP/s) under
both eager cuBLAS *and* inductor (`torch.compile` emits the same `aten.mm`). The
sibling shapes with small K (gate/up, K=2048) hit ~95 % — so the failure is
**cuBLAS kernel selection for the large-K NT layout on sm_87**, not a general
GEMM ceiling. A hand-written Triton kernel that reads the `(N,K)` weight directly
(contraction over the *contiguous* K axis = the tensor-core-preferred layout) with
fp32 accumulation reaches **2.49–2.75×**.

The discipline that makes this a WIN and not a regression: **microbench achieved
TFLOP/s per shape before wiring** — swap only the op cuBLAS mishandles (a single
`down_proj`), leave the near-peak and small-M/small-K shapes on cuBLAS. And treat
the razor honestly: the faithful kernel is *more* accurate than cuBLAS but the
oracle *is* cuBLAS, so it adds real e2e drift that stacks with other fusions —
budget for it by dropping a competing fusion, never by raising the bar.
