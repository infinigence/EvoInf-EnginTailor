---
id: prefill-elementwise-glue-one-pass-exact
op: elementwise.glue
technique: op-fusion
bottleneck: memory-bandwidth
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: eager (uncompiled) prefill, B = 1, 2048-token chunks, GPU-paced (one-command-buffer GPU sum equals the production chunk wall); short causal convs, MoE swiglu, loop-message mixing, norms, clips and residuals
verdict: WIN
effect: Local (paired, in-process): one exact pass per short conv cut chunk GPU 482.4 -> 441.9 ms (S = 10k) and 681.3 -> 641.9 ms (S = 98k), paired e100k TTFT 29.343 -> 27.273 s (+7.04%, 5/5); three glue rungs together removed about 90 of about 125 ms of priced glue per chunk. Independent: native judge trial 34 ADMITTED 464.96 -> 453.10 s, every cell TTFT -15.4..-19.8%. A second round that deleted remaining FP32/BF16 intermediates (vectorized swiglu with post-scale, mix tail + RMSNorm, stack view + float4 mix head) gave same-session e100k TTFT 25.109 -> 24.562 s (-2.18%, about 82% of its 0.67 s price) and judge trial 69 ADMITTED 305.91 -> 304.46 s. An attention-residual register-caching rung was exact but 3/5 pairs (+0.03%) and was rejected
evidence: runs/native-prefill-glue-b/RESULT.md (R0 glue 26.6% / 18.7% of chunk GPU at S = 10k / 98k; R1 1536/1536 real conv calls array_equal; trial 34); runs/native-prefill-glue-r2-d/RESULT.md (per-call 1104/1104 array_equal, 769 whole-prefill arrays x 3 prompts hash-identical to the base tree, A B B A A B process A/B, carried per-rung pairs and the rejected R3, trial 69); campaigns/inkling2-native-m5ultra/evidence/prefill-glue-r2-c-salvage/ (tracked salvage of the r2-c rungs, results and drafts); local draft runs/native-prefill-glue-a/evidence/r1/recipes/eager-prefill-glue-one-pass-exact.md (local run archive, untracked)
source: runs/native-prefill-glue-a (R1 short convs, commit 416e1632; archived evidence-only after the reviewer stopped early) integrated through runs/native-prefill-glue-b (candidate 9adf985b, lane integration af5b9d2a on campaign/inkling2-native-m5ultra-stage2); runs/native-prefill-glue-r2-c (rungs written by an agy/gemini-4-neon worker, commits bd098fa7 / 4c0a96ca / 07231829; worker stopped by a gateway outage, rungs salvaged) integrated through runs/native-prefill-glue-r2-d (lane integration dd4cfdf3 on campaign/inkling2-native-m5ultra-stage4)
date: 2026-11-26
model-scope: any model whose prefill glue runs eagerly (short depthwise convs, gating, mixing, residual chains); measured on a hybrid MoE
preconditions: the prefill chunk graph is eager, so each elementwise op materializes a full [T, C] tensor; the chain's consumers need only its final output (plus small state slices); the chunk is GPU-paced; decode and verify are kept off the fused path by a row-count / not-verify predicate
failure-modes: FP contraction in the fused kernel breaks bit-exactness (contract(off) for eager-op chains, default mode for copied reductions); a strided input addressed with 64-bit elem_to_loc costs more than it saves; a whole-chunk single command buffer keeps every eager intermediate alive and can OOM (sum per-visit buffers, one process per arm); a decode-side register-reuse win does not transfer to a 2048-row grid that already saturates the GPU; a single-run baseline spike in R0 pricing overstated one lever by about 0.08 s
---

## Mechanism

In an eager MLX prefill chunk every elementwise op writes a full tensor. A
short causal conv written as concat + K shifted multiplies + K-1 adds +
rounding casts costs about 14 full passes: 566 MB for a [2048, 2304] input,
for an output that needs one read and one write (19 MB). At T = 2048 the launch
count does not matter; bytes are the lever.

One kernel per output element can read its K window rows and do the same FP32
ops in the same order: each product and partial sum rounded separately, the
weight-dtype round before the residual add, the scale, the output cast. That is
array_equal to stock and removes the traffic. The same holds for norms, clips
and gating tails (exactness rules in `exact-fusion-copies-the-stock-reduction-order`).

After one pass per chain, the fused kernels still read and write each tensor
once. The next gain comes from deleting the tensors *between* chains: the
`y * s13` BF16 round trip before the MoE swiglu (75.5 MB per call), the FP32
intermediate between the loop-mix tail and its RMSNorm (56.6 MB for N = 3), and
a [3, B, L, H] FP32 `mx.stack` copy that a strided view replaces.

## What to do

1. Price glue per chunk with one-command-buffer GPU time (`MLX_MAX_OPS_PER_BUFFER`
   / `MLX_MAX_MB_PER_BUFFER` huge; `async_eval` = encode, wait = GPU), summed per
   visit. Check that the chunk wall equals the GPU sum.
2. Fuse the largest chains first, one kill switch each; route only prefill rows.
3. Verify stock vs fused per call on real chunk tensors (return stock), then
   whole-prefill logits, KV and state, then tokens.
4. A/B the chunk GPU time, then paired TTFT; then the judge.
5. Next, look for intermediates that pass between fused kernels.

## Where it does not hold

- Register caching of `attn_res` sources at L = 2048 (18-45 FP32 values per thread
  across a barrier) was exact but gained nothing: 2048 threadgroups already fill
  the 80 cores, and the extra registers cut occupancy. The decode version of the
  same idea won +1.46% TPOT at L <= 8. Prefer levers that delete whole tensors.
- Decode and the MTP verify (<= 8 rows) were dispatch-bound on this engine, not
  bandwidth-bound; there the lever is launches
  (`exact-row-local-producer-consumer-fusion`).

## Evidence

- R0 glue classes per chunk: loop-message 50.2 ms, short convs 43.1 ms,
  norm + cast + residual 17.0 ms, clip + tau 8.6 ms, gate_out 5.8 ms (S = 10k).
- First round: e100k TTFT 29.35 -> 24.62 s; prefill 3489 -> 4160 tok/s.
- Second round per-rung paired e100k TTFT: +0.96%, +0.75%, +0.54% (5/5 each).
- Every rung made 0 calls on decode and exact verify.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py prefill_static_conv, prefill_dynamic_conv, prefill_moe_swiglu_v4, prefill_mix_tail_rms, prefill_mix_head_opt (campaign lane; add code: after promotion to main).
