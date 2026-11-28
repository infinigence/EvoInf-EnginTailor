---
id: mlx-split-submit-speculative-verify
op: e2e.pipeline
technique: scheduling
bottleneck: queue-submission
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode, B=1, MTP draft -> exact verify cycle (48 layer visits, L = 3 rows), verify graph built lazily in Python, default command-buffer packing; e1k and e100k
verdict: WIN
effect: mx.async_eval of the running hidden state every N = 4 layer visits during the verify build took the e1k cycle 18.70 -> 17.30 ms (reorder-oracle perfect-overlap price 1.31 ms); paired TPOT +7.56 % e1k/256 (5/5) and +5.75 % e100k/128, e1k TTFT -0.24 %; outputs array_equal (26 cycles x 4 values of N x 677 arrays), tokens identical; judge suite 351.90 -> 332.59 s
evidence: native judge full trial 50 ADMITTED 332.59 s on 418a7856 (-5.49 % vs R trial 47 351.90 s), every cell TPOT -5.5..-7.4 %, TTFT sums 0.993-0.999 x R, judge texts identical, GATE PASS + CONTROL PASS; local R0 oracle and paired sweep in runs/native-verify-build-pipeline-a/RESULT.md (r0/price.json, r1/sweep.json, r1/check.json); split off re-measured +1.876 ms per e1k cycle slower at the Stage-4 tip (EXPERIENCE.md native-verify-inproj-stall-a; campaigns/inkling2-native-m5ultra/PLAN.md)
source: runs/native-verify-build-pipeline-a; integrated as 107012cb on campaign/inkling2-native-m5ultra-stage3 (candidate 418a7856)
date: 2026-11-25
model-scope: any
preconditions: the forward is built lazily and is not wrapped in one top-level mx.compile (split points sit between compiled regions); an earlier GPU job (the draft) is already submitted when the build starts; the next step needs a host read, so the pipeline cannot run across cycles; the build is on the critical path (an injected host delay lengthens the cycle)
failure-modes: pricing the overlap with a sync probe (draft-done vs build-end read 0.63 ms) instead of a reorder oracle (1.31 ms); confusing this with one command buffer per eval, which made the cycle slower; splitting inside an mx.compile region; expecting more once the build is hidden (cutting Python build then saves nothing); too coarse a split (N = 24 +5.44 % vs N = 4 +7.56 %)
---

## Mechanism

MLX builds a graph lazily and submits it at `mx.async_eval` or `mx.eval`.
Constructing nodes is not submitting them
(`mlx-lazy-node-construction-is-not-submission`). In a draft -> verify cycle
the draft is submitted first. Then the host builds the whole verify graph in
Python and submits it at the end. The GPU finishes the draft and then idles
until the verify's first command buffer arrives.

Calling `mx.async_eval(h)` on the running hidden state every N layer visits
during the build queues the verify's first layers right behind the draft.
Graph and kernels are unchanged, so outputs are bit-identical. Only
command-buffer boundaries move.

A sign that the final submit is GPU-paced: its time grows with context
(13.1 ms e1k vs 18.5 ms e100k) while the tail wait stays about 2.0 ms. The
host is being throttled by work already in flight.

## What to do

1. Price it first with a reorder oracle: build the verify graph before
   submitting the draft (same graph, same tokens). The recoverable GPU idle is
   X = verify build time - (cycle_oracle - cycle_production). Here X = 1.31 ms
   per e1k cycle. A sync probe alone read 0.63 ms because it cannot see the
   idle inside the encode window, which also disappears.
2. Check the build is on the critical path: a 1 ms injected host delay here
   added 0.89 ms to the cycle.
3. Add submission points between layer calls, never inside a compiled region.
   Gate them to the path that needs them (here: exact verify, one batch row,
   1 < L <= 8). This target had 11 split points per verify at N = 4.
4. Sweep N under a pre-registered paired rule. Here N = 4 / 8 / 12 / 24 gave
   +7.56 / +7.37 / +7.07 / +5.44 % e1k TPOT.
5. Check array_equal on all outputs and state, and token identity.
6. Stop when the cycle reaches the oracle price (17.30 vs 17.29 ms here). The
   Python build is then hidden behind GPU work; making it cheaper cannot help.

## Where it does not hold

- A forward wrapped in one top-level `mx.compile`: there is no place to submit
  between layers.
- Loops that can overlap across steps without a host read: a true lookahead is
  simpler (`decode-retirement-overlap-device-feedback`).
- A GPU that is already busy through the build: no idle to hide.
- This is not one command buffer per eval, which serializes host and GPU and
  was slower here (OBSERVER-NOTE-20261125T0721Z). Split submission keeps MLX's
  own packing and only adds submission points. For the buffer limits
  themselves see `mlx-commit-policy-helps-only-long-context`.

## Evidence

Local (oracle pairs 1.29 / 1.28 / 1.34 / 1.34 ms; paired sweep; exactness
over 26 verify cycles and 36 decode steps) and independent (judge trial 50)
results are in the frontmatter. At the later tip, N = 3 and N = 1 moved the
cycle by only +0.009 / +0.050 ms, and the host now waits inside these submits
(`mtp-depth-priced-by-marginal-verify-row`). Worker draft:
runs/native-verify-build-pipeline-a/evidence/r1/recipes/ (local run archive,
untracked).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/model_impl.py RUNTIME_V_SPLIT_SUBMIT, _V_SPLIT_VISITS, set_verify_split, Inkling2TextModel.__call__ (campaign lane; add code: after promotion to main).
