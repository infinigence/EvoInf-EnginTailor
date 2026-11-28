---
id: attention-decode-kernel-swap
op: attention.decode
technique: kernel-substitution
bottleneck: capture-incompatibility
hardware: sm_100 (SM100)
regime: decode, batch=1, short context (~384 tok)
verdict: ANTI
effect: no e2e change possible - attention is ~0.29 ms/tok = ~2% of the 13.63 ms/tok metric at this workload
evidence: op-level 1.2-1.8x faster BUT not graph-capturable; ~34 min / 3 candidates / 2 gate runs; runs/qwen3-4b-sm100-attention
source: runs/qwen3-4b-sm100-attention
date: 2026-07-12
model-scope: any
preconditions: REVISIT only if - non-graph decode path, OR paged KV lands, OR long context / large batch moves attention onto the critical path (KV bytes scale with batch x context)
failure-modes: flashinfer single_decode and length-aware sdpa both need kv_len as a host value; under CUDA-graph capture kv_len is a runtime GPU tensor, so a static graph either attends over zero-padding (wrong cost model) or needs an illegal host sync mid-graph
transfer: sm_100 (SM100)/FlashInfer paged batch decode 2026-08-07 HELD only after the preconditions flipped: B32-B128, kv1024-8192, graph-compatible paged path; source opaque-bf16 conversion -11.7% to -13.7%, mixed-length DecodePlan oversubscription -14.1%, combined -28.1%; named-barrier and phase-fusion edits FAILED-TO-HOLD because the occupancy and synchronization shape changed
---

Do NOT dispatch decode-attention kernel swaps on a short-context, batch=1,
CUDA-graph path — two independent walls:

1. **Criticality:** at this workload attention is ~2% of decode time (weights
   traffic dominates: ~8.8 GB/tok vs ~57 MB KV at 384 ctx). Even a zero-cost
   attention kernel caps the win at ~2%. Do the KV-vs-weights arithmetic for
   YOUR workload before believing an attention swap will pay: KV bytes/step ≈
   batch × context × layers × 2 × kv_heads × head_dim × dtype.
2. **Capturability:** the fast community decode kernels are shape-dynamic
   (kv_len-dependent); a static CUDA graph cannot feed them without padding
   or a host sync. Faster-in-isolation ≠ usable-in-situ.

The kept variants (`ops/attention.py` decode_selftest) remain runnable for
the day the preconditions flip — e.g. paged KV, batch=64, or 32k context,
where the same kernels become the right answer.

## Transfer update: paged batch decode

SubCUDA Day5 exercised exactly the flipped regime: FlashInfer
`BatchDecodeWithPagedKVCacheKernel`, B32--B128, KV 1k--8k, including a B64
mixed-length cell.  The short-B1 ANTI remains valid, but two mechanisms held:

- A source-level opaque bf16 conversion redistributed work from the saturated
  ALU pipe toward spare IMAD/FMA capacity and improved every cell by
  11.7--13.7% without changing the reference error.
- Allowing roughly 2x wave oversubscription in `DecodePlan` improved the
  mixed-length cell by 14.1%; the stock objective filled one wave but packed
  long and short requests poorly.  Combined with the source patch it reached
  28.1% for that cell.

The literal synchronization edits did **not** transfer.  A named barrier was
structurally unavailable in the four-warp batch kernel, and phase fusion
regressed 2.9--4.5% because waiting for K+V delayed work that formerly began as
soon as K arrived.  The reusable unit is therefore mechanism plus execution
shape, never a PTX diff.

Before applying this transfer in EngineTailor, prove that the selected backend reaches
the CUDA-core paged symbol.  `use_tensor_cores=True`, trtllm-gen, or cuDNN SDPA
select different kernels and invalidate the evidence.  Keep this recipe ANTI
for its registered short-context B1 regime; treat the transfer as a candidate
only after paged KV, critical attention share, graph capture, and exact symbol
reachability are all established.

## Qwen3.5 TP2 phase-selector boundary

Phase-specific selectors do not make the alternative decode kernels safe for
Qwen3.5-122B TP2 on SM100. With prefill left on Triton, both FlashInfer and
TRT-LLM MHA changed the frozen B8 output during warmup. Their actual hashes
were distinct from each other and from the expected hash, ruling out a shared
one-off service deviation. Decode-only FA4 could not start because its SM100
path rejects `head_dim=256` with `seqused_q/seqused_k`.

Therefore the transfer precondition is stronger than phase isolation: the
candidate must first pass exact B1/B8/B32/B108 guards on the target model.
Backend timing is inadmissible until that happens. See
`runs/qwen35-tp2-p8-phase-specific-attention/`.

## Qwen3.5 TP2 reduction-shape boundary

The same exact-first rule applies inside a selected decode backend. Changing
Triton's maximum KV split count from the default 8 to either 4 or 16 produced
two distinct wrong B8 hashes during warmup. An unchanged three-round service
matrix passed all seven cells first, so neither candidate has timing authority.

A split count is not just a launch-occupancy knob: it changes the partial
reduction partition and therefore the rounding path. Do not infer correctness
from using the same Triton source or from passing B1. Re-run exact guards at
each intended batch/context bucket before comparing speed, and retain the
default reduction shape when any bucket changes. See
`runs/qwen35-tp2-p12-cache-kvsplit/`.

Evidence: SubCUDA Day5 (`../../SubCUDA/experiments/day5-batch-decode/REPORT.md`, not distributed).
