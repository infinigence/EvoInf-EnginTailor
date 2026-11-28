---
id: dispatch-removal-pays-only-on-the-critical-path
op: e2e.pipeline
technique: op-fusion
bottleneck: launch-bound
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: B = 1 decode and exact MTP verify (L = 3 rows), small kernels in dependent chains; priced while the cycle was host-encode-bound or dispatch-bound, and again after split submission made it GPU-bound
verdict: CONDITIONAL
effect: Local (paired, in-process), one engine within two days: exactly removed dispatches saved 0.56 us each (three copies beside an unremoved KV publish, measured with a gate fold; e100k TPOT 0.83% slower), 4.63 us each (one gate kernel on the attention -> o_proj chain), and ~1.05 us each (swiglu folded into the expert qmv on the GPU-bound cycle, against an R0 price of 2.5 us per dispatch plus the 3.1 us absorbed kernel). A 24-label stack removal saved 3.1 us each but only 0.074 ms per cycle and failed a 5/5-pairs rule. Independent: the folds that passed reached judge trials 47 (351.90 s) and 54 (320.57 s, -0.46%, inside the 1% A/A band); the rejected ones stayed default OFF
evidence: runs/native-verify-glue-fusion-exact-b/RESULT.md (R1 RUNTIME_G_XSTRIDE REJECTED, R1a RUNTIME_G_XGATE PASS, R3 RUNTIME_G_XSTACK REJECTED, raw pairs); runs/native-verify-gpu-residual-a/RESULT.md (R0 price vs measured M1, ambiguity 1; trial 54); runs/native-verify-glue-fusion-exact-a/RESULT.md (R0 identity-kernel injection price 2.41/2.56 us production packing, 1.77 us one command buffer); runs/native-decode-primitive-cut-a/RESULT.md (~1.13 us per removed primitive on the host-encode-bound decode); campaigns/inkling2-native-m5ultra/PLAN.md (T7 note: the 2.5 us price was measured while the cycle was host-bound; the >= 1.5 us per removed dispatch bar); VERDICT comments of RUNTIME_G_XSTRIDE, RUNTIME_G_XSTACK, RUNTIME_R2_SWIGLU_EPI at dd4cfdf3; local drafts runs/native-verify-gpu-residual-a/evidence/r2/recipes/expert-epilogue-launch-price.md, runs/native-verify-glue-fusion-exact-b/evidence/r1/recipes/sibling-copy-removal-is-not-critical-path.md, runs/native-verify-glue-fusion-exact-b/evidence/r3/recipes/stack-view-into-strided-consumer.md (local run archive, untracked)
source: runs/native-verify-glue-fusion-exact-b (candidate f5538fb0, lane integration e66f4336; XSTRIDE/XSTACK code default OFF); runs/native-verify-gpu-residual-a (candidate 1f3a5d9a, lane integration 74875921); campaign/inkling2-native-m5ultra-stage3
date: 2026-11-25
model-scope: any
preconditions: an exact removal candidate exists; the cycle has been classified (host build, encode, GPU busy, idle) in the current tip; a per-dispatch price measured in that regime by injecting dependent trivial kernels into the real cycle; the candidate's dependency neighbours are known (from the trace or the code)
failure-modes: removing a copy that runs concurrently with an unremoved sibling feeding the same consumer saves nothing, and strided reads that replace it can cost more on long contexts; reusing a per-dispatch price after the bottleneck moved (host-bound 2.5 us vs GPU-bound ~1 us); pricing a fold at launch price plus the absorbed kernel's captured duration; pricing from dependent-chain microbenchmarks that are host-paced (they overpriced GPU time 3-9x here); a real but sub-noise saving (0.07 ms per cycle vs ~0.15% pair noise) cannot pass a per-pair rule alone
---

## Mechanism

A removed dispatch shortens the cycle only by what it added to the longest
dependent chain. Three things set that, and all three changed on this engine.

- **The regime.** While `mx.async_eval` encode was the critical path, each
  cheap primitive cost about 1.1 us of host encode. In the dispatch-bound
  verify, injected identity kernels cost 2.4-2.6 us of cycle time each in
  production packing (1.77 us of GPU in one command buffer). After split
  submission made the cycle GPU-bound, a removed short launch saved only about
  its own kernel and boundary time: ~1.05 us.
- **Siblings.** MLX encodes into a concurrent compute encoder with barriers
  only where data flows. Three `mx.contiguous` copies before attention pass 1
  ran beside the two KV-publish SliceUpdates that also precede pass 1. Removing
  the copies left the SliceUpdates on the path, so the chain did not shorten.
  The strided reads that replaced the copies cost time on 100k-token KV.
- **What the launch waited for.** A boundary after a large-grid kernel costs
  more than one between small kernels (`dependent-dispatch-boundary-grows-with-grid`).
  A fold that also deletes a full-tensor pass saves more than its launch.

## What to do

1. Classify the cycle first. Use one-command-buffer timing to split host
   encode from GPU time.
2. Price a dispatch inside the real cycle: inject N trivial dependent kernels
   per visit, paired. Do not use a census count or a step average.
3. For each candidate, check that no unremoved sibling feeds the same consumer.
   Prefer single-consumer epilogue folds.
4. Pre-register a bar per rung. This campaign used: saving >= 1.5 us x N removed
   dispatches, every e1k pair positive.
5. Bundle removals whose expected saving is below the pair noise.
6. Re-price after any change that moves the bottleneck.

## Where it does not hold

- A host-encode-bound step pays per encoded primitive, sibling or not.
- A removal that also deletes bytes can beat the launch price; price the bytes.

## Evidence

- `RUNTIME_G_XSTRIDE` (REJECTED, OFF): strided q/rel/sink reads plus the gate
  fold, -192 primitives, saved 0.109 ms per e1k cycle (0.56 us each), less than
  the gate fold alone; e100k TPOT 0.83% slower. Reopen only with a KV publish
  that no longer precedes pass 1 as separate dispatches.
- `RUNTIME_G_XGATE` (ON): -48, 0.222 ms per cycle, 4.63 us each.
- `RUNTIME_G_XSTACK` (REJECTED, OFF): -24; pairs +0.53 / +0.31 / +0.45 /
  -0.14 / +0.38%. Reopen only bundled with another removal on the same edge.
- `RUNTIME_R2_SWIGLU_EPI` (ON): -48 launches, 0.046 ms per e1k cycle. R0 had
  priced 0.23 ms; dispatch-only it would have been 0.10 ms.
- The M3 prologue fold, priced by the same R0 method at 0.198 ms per cycle,
  measured -0.147% in the model (`exact-row-local-producer-consumer-fusion`).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/model_impl.py RUNTIME_G_XSTRIDE, RUNTIME_G_XSTACK, RUNTIME_R2_SWIGLU_EPI (VERDICT comments; campaign lane; add code: after promotion to main).
