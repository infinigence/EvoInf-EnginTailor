---
id: hybrid-gdn-speculative-rollback-rerun-dominates
op: e2e.pipeline
technique: profiling
bottleneck: redundant-recompute
hardware: Apple M4 16 GiB, MLX 0.31.2
regime: Qwen3.5-4B (24 GDN + 8 attention layers) + DLite draft, B1 greedy, 7 proposals / 8-row verify, documents-2K and agent-8K decode
verdict: CONDITIONAL
effect: median decode round 205.86 / 213.03 ms - 8-row verify 49.50 / 50.45 %, rollback 38.26 / 38.47 %, draft block 5.6 / 5.4 %, sequential head 6.0 / 5.8 %, host gap <= 0.65 %; rollback is 99.9 % kept-rows re-run (77.78 / 81.50 ms) and only 0.072 / 0.090 ms restore+trim; re-run fires on 95 / 85 % of rounds
evidence: runs/dlite-profile/RESULT.md (measurement-only, sections sum to 99.35 / 100.11 % of the round wall, 40 / 27 rounds; registered gate_final GATE PASS on the unchanged checkout; independent verify ALL GREEN)
source: task dlite-profile on 3d57cb30 (campaign qwen35-dlite-m4-20261030b)
date: 2026-10-30
model-scope: speculative decoding over a target with recurrent (GDN, Mamba-like, conv) layers whose stock cache keeps only the final row's state
preconditions: partial acceptance is the common case; the verify forward computes per-row recurrent state and discards all but the last row
failure-modes: treating the sectioned shares as admitted savings (the eval boundaries perturb the round); assuming KV growth matters at 2K-8K (round wall grew only 3.5 % from 2K to 8K); attributing the whole 8-row verify to projections (it includes GDN recurrence and attention)
transfer: the counterfactual that removing the re-run moves the round 205.9 -> 132.0 ms (-35.9 %) and 213.0 -> 143.6 ms (-32.6 %) is local arithmetic, not a measured change; candidate directions dlite-gdn-state-rollback (keep per-row GDN/conv state, ~50 MB for 8 rows), dlite-batched-verify-projections (see mlx-padded-batch-retains-m1-projection-reduction) and a quantized or fused 248320-row sequential head
code: enginetailor/models/qwen35_dlite/engine.py
---

# On a hybrid GDN target, speculative rollback is a second partial forward

**Mechanism.** A GDN or conv layer's stock cache stores only the final row's
recurrent state. The 8-row verify forward computes the state after every row and
then keeps only the last. When the target accepts fewer than all proposals, the
engine must restore its snapshot, trim KV, and re-run the kept rows through all
32 layers to rebuild states the verify pass already computed.

On Qwen3.5-4B + DLite on the M4 that re-run is the second-largest cost in a
decode round. It is nearly as expensive as the verify itself:

| section | documents-2K | agent-8K |
|---|---:|---:|
| 8-row verify | 101.90 ms (49.50 %) | 107.49 ms (50.45 %) |
| rollback | 78.76 ms (38.26 %) | 81.96 ms (38.47 %) |
| of which kept-rows re-run | 77.78 ms | 81.50 ms |
| of which restore + KV trim | 0.072 ms | 0.090 ms |
| sequential head (7 serial steps) | 12.25 ms (5.95 %) | 12.37 ms (5.80 %) |
| draft block (5 layers) | 11.60 ms (5.63 %) | 11.45 ms (5.37 %) |
| round wall (median) | 205.86 ms | 213.03 ms |

Partial acceptance is the common case: the re-run fired on 38/40 and 23/27
rounds. Mean acceptance was 2.05 and 3.63 tokens per round.

**What does not matter here.** The round grew only 3.5 % from 2K to 8K context,
so KV reads are not the term at this block size. Restore and trim are noise. Host
gaps are at most 0.65 %, so the engine is GPU-bound and there is no launch or sync
term worth chasing first.

**How to apply.**

1. Before optimizing a speculative engine over a recurrent target, split the
   rollback into restore/trim and kept-rows re-run. If the re-run dominates, keep
   the per-row recurrent state from the verify forward instead. For 24 GDN layers
   with 32 heads x 128 x 128 FP32 state that is about 50 MB for 8 rows.
2. Treat the verify share as projections plus recurrence plus attention. A
   projections-only change recovers only the GEMM part; measure that split first.
3. The shares come from `mx.eval`-bounded sections. They locate terms but are not
   admitted savings. A candidate still needs the registered paired benchmark and
   the DSpark-style gate.
