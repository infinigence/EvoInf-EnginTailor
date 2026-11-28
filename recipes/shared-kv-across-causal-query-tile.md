---
id: shared-kv-across-causal-query-tile
op: attention.prefill
technique: scheduling
bottleneck: repeated-memory-read
hardware: sm_89 (RTX 4090 24GB)
regime: B=1, M8 causal full-attention prefill, GQA 24:4, head_dim 256, 8K/32K/64K E4M3 KV
verdict: WIN
effect: grouping four adjacent queries per split CTA was bitwise exact and 1.473x/1.504x/1.396x at 8K/32K/64K operator scope; selected-only runtime reduced 32K TTFT 177.821196->155.901630 s (-12.3267%), all three 64K cases by 21.97--22.06%, and 128K middle 1345.876991->929.711860 s (-30.9215%), with exact output IDs and unchanged 21,861 MiB peak memory
evidence: exact-source route correction at runs/apxinf-qwen38-27b-rtx4090-fp8-kv-128k-exact-baseline/evidence/EXTERNAL-PROFILE-ARTIFACTS.json; Q2/Q4 screen at runs/apxinf-qwen38-27b-rtx4090-fp8-kv-shared-m8-screen/evidence/EXTERNAL-ARTIFACTS.json; 32K same-lease service WIN at runs/apxinf-qwen38-27b-rtx4090-fp8-kv-shared-q4-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json; 64K/128K final qualification at runs/apxinf-qwen38-27b-rtx4090-fp8-kv-shared-q4-qualification/evidence/EXTERNAL-QUALIFICATION-ARTIFACTS.json
source: APXInf screen mechanism 40e59395/result f2c9235c; selected runtime b30fbcc3/result b6fd9c13; qualification aa6f7ada; integrated campaign 2d23903f
date: 2026-08-24
model-scope: GQA decoder with full-context causal query tiles and a row-scaled low-byte KV representation
preconditions: adjacent queries have the same split span and begin; each query's causal end is known at launch; K/V is read-only during the consumer; accepted arithmetic is per-query FP32 online softmax with caller-owned partials; query-group size fits registers and shared memory without spills; the measured runtime route actually reaches the tiled entry
failure-modes: grouping queries whose split begins differ changes token-to-warp ownership and reduction order; pre-scaling K/V can change multiplication rounding; a larger group can spill or cross the static shared-memory limit; an operator win does not prove model TTFT; L2-resident short caches may benefit less than HBM-resident long caches; changing FA2/tensor-core arithmetic is a different candidate with a separate numerical gate
transfer: Qwen3.8-27B/RTX4090 2026-08-24 HELD at full model scope (32K TTFT -12.3267%; 64K early/middle/late -22.0343%/-21.9665%/-22.0614%; 128K middle -30.9215%; exact 128 output IDs in every case; 21,861 MiB peak unchanged)
supersedes:
---

## Mechanism

An independent-query split-CTA consumer rereads the same K/V interval once per
query. For an M8 tile aligned to eight tokens with split count 16, all eight
consecutive queries have the same `ceil(valid_len / 16)` span and therefore the
same split begin. Only the final causal end can differ.

A grouped CTA can loop over the union of those intervals, load each raw E4M3 K
and V element once, and update two or four per-query states behind an active
mask. Exactness requires more than algebraic equivalence:

1. retain each query's original begin/end and token-to-warp assignment;
2. keep raw K/V plus row scale separate until the original multiply expression
   so rounding is unchanged;
3. preserve each query's FP32 dot, maximum, sum, accumulator, warp merge,
   cross-CTA merge, and BF16 write order;
4. store partials in the incumbent `(query, head, split)` slots so the existing
   reduce kernel remains unchanged.

On SM89, Q2 compiled at REG74 / 18,576 B shared and Q4 at REG114 / 37,152 B
shared; both had STACK0/SPILL0. Q4 won every measured length and made Q2
unnecessary as a runtime portfolio entry.

## Procedure on a new target

1. Trace the production route first. A tiled kernel in source is irrelevant if
   later prompt chunks still loop over single-query calls.
2. Prove the grouping invariant from launch-known positions and split policy.
   If begins differ, retain the independent path or group only compatible rows.
3. Compile Q2 before Q4; reject any stack/local-memory path before GPU timing.
4. Compare attention output, complete consumer output, every FP32 partial, and
   cache bytes bitwise before and after timing.
5. Build a short/medium/long length table with paired ordering. Select one group
   size only when it wins all admitted buckets with an explainable dispatch key.
6. Use the operator delta only to admit a model-level task. The runtime gate,
   not the projection, decides promotion.

## Transfer boundary

The Qwen3.8/RTX4090 runtime passes from 32K through 128K. Same-lease 32K TTFT
improved 12.3267%; 64K early/middle/late improved 22.0343%/21.9665%/22.0614%;
128K middle improved 30.9215% (1,345.876991 -> 929.711860 seconds). Every case
returned 128 output IDs identical to its archived accepted baseline, and peak
memory stayed 21,861 MiB at long context. The selected five-file Q4 closure
entered campaign `2d23903f`; Q2, probe snapshots, and temporary build policy did
not. New models, split policies, or query alignments must re-prove equal split
begins and bitwise partials. The independent-query implementation remains the
rollback.
