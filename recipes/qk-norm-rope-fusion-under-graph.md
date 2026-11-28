---
id: qk-norm-rope-fusion-under-graph
op: rope
technique: op-fusion
bottleneck: launch-bound
hardware: sm_100 (SM100)
regime: decode, batch=1, short context, CUDA graph
verdict: CONDITIONAL
effect: kernels/tok 1137 -> 769 (-368) but gate only 2.80 -> 2.76 ms/tok (~1.01x); misses layer-megakernel win bar
evidence: ENGINETAILOR_QK_BACKEND=sgl-fused gate top-1 127/128 = 99.2% PASS; count_launches -368 kernels/tok; RESULT.md for task/qwen3-4b-sm100-layer-megakernel
source: task/qwen3-4b-sm100-layer-megakernel
date: 2026-07-15
transfer: qwen3-4b/sm100/fair-distinct-decode-v2 (2026-07-16) — the SAME fusion, extended to the batched decode path (forward_static_batched, ENGINETAILOR_QK_BACKEND=sgl-fused), recovers ~0.28 ms/step at B=64: distinct B=64 short 3.636->3.360, long 6.365->6.077 (ms/step). The B=1 "marginal under graph" verdict FLIPS with batch — see body; qwen3-4b/sm100/serve-two-graph-r2 (2026-07-28) HELD — after whole-admit graph capture, the entire remaining replay was only 3.430 ms/admit (<5% served-wall ceiling), so a separate qk-norm/RoPE deepening candidate was correctly rejected; Qwen3-0.6B/M4/BF16 synchronized B1 P512 O128 (2026-10-02) worker latency DID_NOT_HOLD — Metal, compiled join and lean Metal medians -0.234241%, -0.098438%, -0.733444%, each2/5 positive and worker numerical220/222; independent verifier rejected canonical semantic receipt, no source integrated; runs/m4-joint-qk-norm-rope/RESULT.md
model-scope: qwen3/gqa with q/k head RMSNorm before NeoX RoPE
preconditions: SGL fused_qk_norm_rope available, QKV packed as q/k/v, graph path already using fused norm and fused q+k RoPE
failure-modes: graph replay hides much of the launch gap; replacement kernel can increase GPU-busy time even while launch count falls
---

Fuse Q/K head RMSNorm and RoPE only after checking the graph-path launch gap.
On Qwen3-4B/SM100, `sgl_kernel.fused_qk_norm_rope` replaced two FlashInfer
RMSNorm launches plus one FlashInfer q+k RoPE launch per layer with one SGL
kernel, dropping device kernel launches by 368/token. Correctness stayed in the
accepted faithful-fusion class, but the e2e metric improved only about 1% and
missed the task's 1.10x win bar.

Mechanism: this fusion attacks launch count, not the dominant GEMM work. Once
the whole decode step is already inside a CUDA graph, fewer device kernels only
pay if the removed kernels' own durations exceed the replacement kernel's cost.
Here the SGL fused kernel was correct but not cheap enough to move wall latency
materially; the top profile target remained `mlp.gate_up`, not q/k norm or RoPE.

Use this as a cheap opt-in probe, not a default assumption. Re-score if q/k norm
and RoPE regain a large GPU-busy share, if the replacement kernel gets faster,
or if the path is not already graph-captured.

## Transfer: batch flips the verdict (task qwen3-4b-sm100-fair-distinct-decode-v2, B=64)

The B=1 result above is CONDITIONAL because at batch=1 the q/k-norm + RoPE
kernels are a tiny GPU-busy share, so collapsing 3 launches -> 1 barely moves
wall time under a graph that already hides launch gaps. **That share is
batch-dependent.** At B=64 distinct-prompt decode the norm/RoPE kernels process
64x the data and become a real fraction of GPU-BUSY time (a flashinfer-norm
cutlass kernel + a BatchQKApplyRotary kernel showed up meaningfully in the
per-kernel profile). Fusing them then recovers *execution* time, not just launch
count — the graph never hid it. Measured (distinct static batched decode, seeded
prompts, identical fast path inactive):

| B | short 64:256 | long 2048:64 |
|---|---|---|
| default (separate norm+rope) | 3.636 | 6.365 |
| `ENGINETAILOR_QK_BACKEND=sgl-fused` | 3.360 | 6.077 |

~0.28 ms/step recovered at both contexts — the single largest lever in that
task, and enough (stacked with `flashinfer-swiglu` + exact-length decode
buckets) to clear the SGLang fair anchors (3.152 / 5.832 ms/step). This is the
same mechanism the qwen3.5 campaign found for flashinfer `gemma_rmsnorm`
(EXPERIENCE 2026-07-16): under a CUDA graph, kernel-collapse fusions pay off in
proportion to the fused kernels' GPU-BUSY share, which grows with batch — so a
"marginal at B=1" norm/rope fusion is worth re-scoring at every larger batch.
Correctness held: op-level q rel-err 5.8e-3 / v exact; gate 127/128=99.2% PASS;
batched free-running stays token-identical to the default path (0/8 immediate
divergences, one late 1-ULP cascade).

## Transfer: M4 BF16 synchronized consumer (2026-10-02)

The matching B1/L1, Q16/K8, head_dim128 BF16 consumer was tested using an existing
fixed Metal kernel, an installed-MLX compiled join, and lean routing around the
same Metal kernel. Worker raw paired evidence records220/222 in all thirty
numerical arms, but median paired gains -0.234241%, -0.098438%, -0.733444%, each
with only2/5 positive blocks. No trial met the all-positive >=1% prospective
admission rule. The Metal graph fell26->5 primitive nodes; these are not exact
launch counts. Local exact consumer probes did not predict stable E2E recovery.

Independent verification was RED: the worker left a failed canonical semantic
receipt while its completed review bundle remained nested under final/. The
archive preserves both. Do not label this source independently qualified or
repair the immutable archive after rejection. Accepted runtime was restored
and no QK source entered integration. These latency observations reinforce the
need to measure the complete selected path, without isolating GPU-busy cost or
proving hardware impossibility. Reopen only with changed measured consumer or
implementation evidence. See runs/m4-joint-qk-norm-rope/ and campaign after-qk/
paired-audit.json for the distinction between worker measurements and rejection.
