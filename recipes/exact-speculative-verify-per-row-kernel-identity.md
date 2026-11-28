---
id: exact-speculative-verify-per-row-kernel-identity
op: decode.speculative-verification
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode, B=1, greedy, DSpark MTP depth 2 (L = 3 verify rows; exactness probed at L = 2/3/4), contexts 1k/10k/100k, outputs 1024/8192 with ignore_eos
verdict: WIN
effect: verify logits (full vocab), every visit input, KV rows, conv states and partial rollback array_equal to L sequential 1-row steps at e1k/e10k/e100k x L = 2/3/4 (non-exact envelope control 0 rows equal, max abs 0.35-3.84); MTP-on token-identical to MTP-off on 9/9 full-length cases; local paired TPOT +17.96 % e1k/256 and +16.87 % e100k/128 (5/5 pairs each); judge suite 598.72 -> 503.12 s
evidence: native judge full trial 26 ADMITTED 503.12 s on 55981b4b (-15.97 % vs trial 24 598.72 s, the MTP-off parent; -28.51 % vs oMLX MTP-off 703.78 s), semantic PASS, 0 garbled, every cell TTFT within +0.27 %, GATE PASS + CONTROL PASS; local numbers in runs/native-mtp-exact-verify-a/RESULT.md (bitexact-ops.json, r0/dense-probe.json, r1b/exactness-xattn.json, r2/identity-all.json, r3/paired-ab.json)
source: runs/native-mtp-exact-verify-a; integrated as 3614e26a on campaign/inkling2-native-m5ultra-stage2 (candidate 55981b4b)
date: 2026-11-24
model-scope: any greedy speculative decoder whose verify must match 1-row decode token for token; measured on a sparse MoE (128 experts top-8) with hybrid sliding/full attention and looped layers
preconditions: greedy (argmax) acceptance; the 1-row decode step is the reference; the framework picks kernels from shape (MLX gemv vs gemm folding, SDPA 1-pass vs 2-pass and block count); the vendor kernel source and its template choice can be copied into a custom kernel; per-row state (KV rows, conv windows) can be rolled back
failure-modes: trusting a batched [L,1,K] matmul to stay a gemv (MLX 0.32.4 folded every probed batched M=1 form into one M=L GEMM); folding verify rows into attention heads, which changes the 2-pass block count at long context; copying the math without the dispatcher's template choice; an exact per-row form that re-reads the KV per row (e100k k=2 TPOT -0.75 % before the shared-KV kernel); another MLX build or device class moving gemv or SDPA thresholds; 128/256-token identity tables missing divergences that appear at 8192 tokens
---

## Mechanism

A greedy verify keeps a draft token only if the target's own argmax agrees.
That makes speculation token-identical to plain decode only if the L-row
verify computes the same numbers as L one-row steps. Usually it does not. The
framework picks a different kernel for L rows, the reduction order changes,
near-ties flip, and the greedy path drifts.

On this target the row-local ops were already bit-equal across row counts:
unsorted expert `gather_qmm`, compiled elementwise, `rms_norm`, router top-k,
the K = 16 rel matmul. Only reductions differed:
- Dense BF16 projections, lm_head and the FP32 router. MLX folded every probed
  batched M = 1 form (contiguous `[L,1,K]`, a padded batch stride, a stride-1
  `as_strided` view) into one M = L GEMM.
- The looped q/k/v stack, which decode already runs as an M = 3 GEMM. Only the
  same M = 3 call per row matched.
- Attention. Folding rows into heads changes the 2-pass SDPA block count.

The fix gives each verify row the kernel instance the 1-row step uses, while
the rows share one launch:
- a multi-row copy of MLX's `GEMVKernel` with MLX's own template choice
  (BM = 8 if N >= 4096 else 4, BN = 1, SM = 1, SN = 32, TM = TN = 4;
  K >= 16N -> BM = 1, BN = 8), each row keeping its accumulation order;
- a multi-row copy of MLX's 2-pass decode SDPA with each row's own key range,
  sinks and mask, at the decode's block count (128 blocks from 1024 keys on
  this host, 1-pass below);
- the decode's own M = 3 call per row for the looped stack.

Exactness is cheap: lm_head at L = 3 took 0.88 ms in the custom kernel, vs
6.85 ms for 3 separate gemv calls and 0.82 ms for the non-exact M = 3 GEMM.
One launch does not mean one read. In this first form the attention rows still
streamed K/V once per row (2.99x the read floor at e100k), and the expert GEMVs
re-read repeated experts; the two follow-up recipes below fixed that by placing
the rows in one threadgroup and by tile-major ordering, both still exact.
Later exact multi-row kernels on this verify built on the same rule
(`multirow-split-k-decode-attention-rows-share-one-threadgroup`,
`tile-major-dispatch-dedups-repeated-expert-reads`).

## What to do

1. Record the 1-row step's op inputs eagerly. Diff every op class at L rows vs
   1 row with `array_equal`, not a tolerance.
2. Leave row-local ops batched. For each reduction, reproduce the dispatcher's
   choice, not only the math.
3. Probe dispatcher thresholds with random data over a sweep of N. Gate the
   custom path on the measured range; use per-row stock calls outside it.
4. Measure the read traffic, not only the launch count. Per-row stock attention
   was exact but lost at e100k until the multi-row kernel brought k = 2 to
   +16.87 %; that kernel still re-streamed K/V per row until the rows moved into
   one threadgroup.
5. Check token identity at full production length on every cell before
   flipping the default.

## Where it does not hold

- Builds where the batched form already keeps the 1-row kernel. On Apple M4 /
  MLX 0.31.2, `speculative-acceptance-beats-the-bandwidth-wall` found widths
  <= 4 exact, and `mlx-padded-batch-retains-m1-projection-reduction` kept GEMV
  with a K+1-pitch view. Here the target disagreed with itself at width 2; the
  K+1 pitch itself was not probed.
- Sampling-based verification, where argmax equality is not the criterion.
- A new MLX build or device class. Re-run the dense and attention-block probes.
- Exactness does not buy acceptance: the p16384 x128 gate prompt (1.38 tokens
  per cycle) got slower with MTP on, 18.41 -> 19.87 ms TPOT, tokens identical.

## Evidence

Local (worker, one process, paired AB BA AB BA AB) and independent (judge
trial 26) results are in the frontmatter. The earlier non-exact verify was
REJECTED by trial 22 for garbled output; see
`text-change-on-greedy-ignore-eos-mtp-suite-pays-in-decode`.
Worker drafts: runs/native-mtp-exact-verify-a/evidence/r1/recipes/ and
evidence/r0/recipes/ (local run archive, untracked).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py multirow_gemv, verify_attention_exact; dd4cfdf3:enginetailor/models/inkling2/vendor/model_impl.py Inkling2Layer._verify_step_exact (campaign lane; add code: after promotion to main).
