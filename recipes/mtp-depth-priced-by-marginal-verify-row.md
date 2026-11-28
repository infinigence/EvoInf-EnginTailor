---
id: mtp-depth-priced-by-marginal-verify-row
op: decode.speculative-verification
technique: speculative-decoding
bottleneck: acceptance-rate
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode, B=1, greedy, DSpark MTP with an exact verify, depths 1-4 (L = 2-5 rows), contexts 1k/10k/100k at full length o1024 plus an e1k/o8192 check; sparse MoE, 128 experts top-8
verdict: CONDITIONAL
effect: at tip dd4cfdf3 depth 2 -> 3 adds +1.92 / +2.09 / +2.58 ms per cycle (e1k / e10k / e100k) for +7.7 / +4.1 / +6.8 % tokens per cycle, against break-evens of 1.20 / 0.66 / 1.38 ms; TPOT depth 3 +4.2 / +8.6 / +5.4 % and depth 4 +21.8 / +28.7 / +27.4 % slower, tokens identical. The verify's host graph is flat in L (1642 primitives at L = 2/3/4); the marginal e1k row is GPU work (busy +1.75 ms, experts 62 % of it)
evidence: local measurements only; both deciding units stopped at a pre-registered R0 with no judge trial: runs/native-mtp-depth-resweep-a/RESULT.md (r0/price.json; texts byte-equal to judge trial 69), runs/native-verify-marginal-row-a/RESULT.md (r0/price.json, Metal System Trace d2/d3); earlier tips in runs/native-mtp-verify-bytes-b/RESULT.md (R2 sweep) and runs/native-mtp-verify-envelope-a/RESULT.md (R2 sweep). The judge never measured a depth change; depth 2 is the shipped default (trial 71, 305.30 s, dd4cfdf3)
source: runs/native-mtp-depth-resweep-a; runs/native-verify-marginal-row-a; runs/native-mtp-verify-bytes-b (R2); runs/native-mtp-verify-envelope-a (R2); RUNTIME_MTP_DEPTH = 2 on the campaign lane at dd4cfdf3
date: 2026-11-26
model-scope: speculative decoding whose verify cost per row is not flat in L; strongest on sparse MoE, where each added row routes to new experts
preconditions: the verify cycle is GPU-bound; the third draft row adds little acceptance (+2.8 to +10.6 % tokens per cycle across the measured tips and contexts); per-row cost is measured on the current tip, at full output length, in the production submission mode
failure-modes: forecasting the row from GPU-side bytes only (+0.8 ms forecast vs +1.92 ms measured at e1k); reading host-timer build growth as host work while the host waits inside mx.async_eval; comparing L = 1 (a different kernel set) with L >= 2; sweeping depth on 128/256-token windows; an offset-only depth rule that is a disguised per-cell switch; an exact expert-dedup kernel that loses memory-level parallelism (6.36 -> 9.21 ms per cycle)
---

## Mechanism

One more draft row adds one verify row and one draft step per cycle. With
TPOT = cycle / tokens-per-cycle it pays only if
`delta_cycle < cycle x relative gain in tokens per cycle`. Both sides were
measured here.

**Acceptance saturates.** At the final tip, depth 2 gave 1.76-1.80 tokens per
cycle at full length; depth 3 added only +4.1 to +7.7 %.

**The marginal row is GPU work.** The exact verify's host graph does not depend
on L: 1642 primitives with identical labels at L = 2, 3, 4, and a flat Python
build (2.14 / 2.18 / 2.14 ms at e1k). In the e1k capture, d2 -> d3 added GPU
busy +1.75 ms: experts +1.02 ms (each row routes to 8 of 128 experts, about
4.3 new distinct experts per visit), in_proj wide gemv +0.23, attention +0.17
(each row's own arithmetic over shared K/V), the extra draft Markov step +0.11,
dense gemv +0.06. The only added dispatches (+8.4 per cycle) were that draft
step.

**A host-timer trap.** In the production cycle d2 -> d3, Python build changed
-0.09 ms while the 11 split-submit `mx.async_eval` calls grew +1.53 ms: the
host waited on a GPU ~91 % busy during build. An earlier reading of the same
timers ("each row adds a whole row's dispatches") was wrong.

## What to do

1. Price a depth change as measured delta_cycle per added row against
   cycle x relative gain in tokens per cycle. Measure at full output length on
   every prompt length; short windows overstate early acceptance.
2. If the drafter's first s proposals do not depend on the requested depth
   (true here), read depth d-1's tokens per cycle off depth d's accept
   histogram. That gives a CPU-only screen before any timing.
3. Before planning a "merge the per-row work" lever, take two numbers: the
   primitive census at L and L+1, and `mx.eval` of a prebuilt graph from an
   idle GPU (+1.65 / +1.77 ms per row at e1k, +2.25 / +2.65 ms at e100k). A
   flat census with growing idle-GPU eval leaves only GPU bytes per row.
   Time `mx.async_eval` apart from Python graph construction. Do not compare
   L = 1 with L >= 2: the 1-row step is a different kernel set (idle-GPU eval
   12.10 / 17.04 ms vs 12.73 / 16.63 ms for the 2-row verify).
4. Avoid offset-only depth rules unless the row cost itself depends on offset.
   On an earlier tip k = 3 beat k = 2 only at e1k (+2.8 % TPOT, from
   acceptance); a context threshold capturing it was a disguised cell switch
   worth at most 0.7 % of the suite, under the judge's 1 % A/A. A causal
   acceptance predictor (running accept rate) is the mechanism to try instead.

## Where it does not hold

- Dense models, or verify kernels whose GPU time stays flat in L. There a
  deeper draft can pay (`speculative-acceptance-beats-the-bandwidth-wall`).
- Reopen if the marginal row falls below break-even (ideal ceiling of an exact
  per-distinct-expert kernel here <= 0.41 ms per L = 3 cycle; the one built
  lost, see `tile-major-dispatch-dedups-repeated-expert-reads`), or if depth-3
  acceptance rises by about 12 % or more.
- Depth 1 was a CPU-only forecast here, not a measurement: TPOT gain vs
  depth 2 of -1.4 / +0.07 / -1.6 % (e1k / e10k / e100k), i.e. null to slower.

## Evidence

Tip dd4cfdf3: one process, 2 repeats, depth order reversed, tokens identical
across depths; predicted suite vs depth 2 -5.0 % (d3), -21.7 % (d4). Earlier,
non-exact envelope, one block per k: k = 2/3/4/7 TPOT +1.64/+4.12/+1.48/-8.84 %
(e1k) and +15.15/+15.17/+7.48/-5.35 % (e100k). Expert-dedup tip: k 2 -> 3
cycle +7.5/+8.2/+14.4 %, tokens +10.6/+2.8/+3.3 % (1k/10k/100k). Worker drafts
in runs/{native-mtp-verify-bytes-b/evidence/r2,native-mtp-depth-resweep-a/evidence,
native-verify-marginal-row-a/evidence}/recipes/ (local run archive, untracked);
the last corrects the second.

Implementation: dd4cfdf3:enginetailor/models/inkling2/native.py RUNTIME_MTP_DEPTH; dd4cfdf3:enginetailor/models/inkling2/vendor/mtp_draft.py DSparkDraft.propose; dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py gather_qmv_dedup (variant "owner" REJECTED) (campaign lane; add code: after promotion to main).
