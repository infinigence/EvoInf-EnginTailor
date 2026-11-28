---
id: selective-lm-head-fp8-decode
op: gemm.projection
technique: kernel-substitution
bottleneck: memory-bandwidth
hardware: sm_120 (RTX 5070 Laptop)
regime: decode, batch=1, large-vocab lm_head
verdict: CONDITIONAL
effect: graph bench gen@4k/8k 75.8/71.9 -> 84.2/81.3 tok/s with fp8+top4 repair; later dot repair beat matched 8k linear fallback 79.2 -> 82.8/83.5 tok/s; pure fp8 gate failed 125/128
evidence: gate_qwen35 128 PASS 127/128=99.2%, gate_qwen35 256 PASS 254/256=99.2%, negative-control convicts 111/128; RESULT.md qwen35-2b-rtx5070-decode-lmhead-fp8; RESULT.md qwen35-2b-rtx5070-fp8-fair-decode
source: task/qwen35-2b-rtx5070-decode-lmhead-fp8 RESULT.md
date: 2026-07-17
model-scope: large-vocab dense/hybrid decoder with untied lm_head
preconditions: M=1 decode, lm_head dominates remaining bytes/token, fp8 scaled_mm available, graph argmax can tolerate/correct close fp8 flips, teacher-forced gate passes
failure-modes: rowwise fp8 is lossy; pure fp8 fell below the 98% gate on current main, so recompute a tiny dynamic top-k candidate set in bf16 before argmax; do not widen to MLP/GDN quant without e2e gate
---

Use rowwise fp8 only for the graph decode `lm_head` when the vocabulary
projection is large enough to be bandwidth-bound at M=1. Keep attention, GDN,
MLP, prefill, and the eager oracle in bf16.

**Mechanism:** the Qwen3.5-2B `lm_head` streams roughly one GiB of bf16 weights
per decode token, while the activation vector is only 2048 elements. Rowwise
fp8 halves the dominant weight traffic and measured 1.65x faster than bf16 in
the local M=1 microbench.

**Numerics boundary:** pure fp8 was fast but failed the current-main gate at
125/128. The mismatches were close argmax flips: recomputing only the top 4 fp8
candidates with the bf16 weight and scattering those exact logits restored the
baseline graph agreement (127/128) while keeping the 4k/8k gen speedup above
1.05x. Make the correction size a knob and record pure-fp8 failures separately;
do not hide a lossy candidate behind an op-level win.

**Repair implementation:** for tiny K, do not assume a small GEMM is free under
the graph. On RTX 5070 / Qwen3.5-2B, the fair SGLang board exposed an 8k lag and
the K=4 repair/tail bucket was 18.8% of 4k GPU-busy. K=2 still passed the gate
but did not improve the 4k/8k board; K=1 failed the gate. Replacing the K-row
repair GEMM with rowwise fp32 dot products kept top-1 at 127/128 and beat the
matched 8k seven-repeat linear fallback 79.2 -> 82.8/83.5 tok/s (1.04-1.05x;
absolute rows were noisy). Keep both repair variants runnable (`linear` and
`dot`) because the better choice is backend- and shape-dependent.
