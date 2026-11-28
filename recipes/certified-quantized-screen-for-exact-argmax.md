---
id: certified-quantized-screen-for-exact-argmax
op: gemm.projection
technique: certified-screening
bottleneck: memory-bandwidth
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode, B=1, greedy; the exact MTP verify's lm_head (V 201,024 x H 2304, BF16 926 MB) whose only consumer is argmax, 2-3 verify rows per call; e1k/e10k/e100k
verdict: CONDITIONAL
effect: head chain (BF16 gemv + softcap epilogue + argmax) 1092.5 -> 510.5 us per verify, q8 pass alone 466 us (about 1.09 TB/s on 506.6 MB); q8 g64 bound median 2.36 logits, candidate set median 1 / max 25 on 1,709 real rows, 0 certificate failures; selected token array_equal on 45,290 real and 3,418 near-tie rows; paired e1k TPOT +2.27 % (5/5), e100k +1.64 %; q4 g64 bound about 27 logits failed 58-63 % at K = 4096; judge suite 320.42 -> 318.12 s
evidence: native judge full trial 61 ADMITTED 318.12 s on fa92518e (-0.72 % vs R trial 59 320.42 s), TPOT -0.16..-1.66 % in every cell, texts identical 18/18, GATE PASS; STOP on the e1k TTFT sum (1.0227 x R, bar 1.02), then integrated by a pre-registered same-host reference R' = trial 62 (321.93 s): TTFT sums 1.0036 / 1.0070 / 1.0050, TPOT -0.75..-2.14 % -> INTEGRATE (runs/native-verify-lmhead-screen-confirm/RESULT.md); local numbers in runs/native-verify-lmhead-screen-a/RESULT.md (r0/census.json, r0/price2b.json, r2/paired-ab-rungc.json, r4/identity-*.json)
source: runs/native-verify-lmhead-screen-a; runs/native-verify-lmhead-screen-confirm; integrated as a1c8e7af on campaign/inkling2-native-m5ultra-stage4 (candidate fa92518e)
date: 2026-11-26
model-scope: any decoder with a large unquantized output projection whose result feeds only an argmax (greedy decode, greedy speculative verify)
preconditions: argmax is the only consumer of the logits; the head is unquantized and already at its read roof, so bytes are the only lever; memory for a q8 copy plus a per-group error table (+0.51 GB here); the post-projection map (cast, softcap, bias) can be tabulated per BF16 pattern; the recheck can reuse the production kernel's per-row reduction; hidden size divisible by 256 (this kernel)
failure-modes: q4 is too loose to certify (bound about 27 logits on real rows with ||x||_1 about 7.7e3); assuming tanh(x/30)*30 is monotone over BF16 (8 decreasing steps at |x| >= 236 in MLX 0.32.4); assuming argmax NaN and tie rules instead of probing them (mx.argmax 0.32.4: NaN is the maximum, first NaN wins, ties go to the smallest index); rechecking survivors with a different kernel; no full-pass fallback when the certificate fails
---

## Mechanism

When an output projection feeds only an argmax, you do not need every logit.
You need to know which row wins. A cheap pass can rule most rows out, and only
the survivors need exact values.

1. Read a q8 g64 affine copy of the head (about half the bytes). For each
   vocab row emit an estimate and a rigorous bound: per-group max
   |W - dequant(W)| times that group's ||x||_1, plus allowances for FP32
   accumulation in both kernels. The error table is built once at load and
   rounded up.
2. Exclude every row whose upper bound cannot reach the best lower bound. Map
   bounds through the production epilogue with a per-BF16-pattern threshold
   table, because the softcap is not monotone over BF16.
3. Recompute the survivors with the production kernel's own per-row reduction
   (gathered weight rows, same template), so their values are array_equal to
   the full pass.
4. Take the first maximum under the framework's NaN and tie rules. If the
   certificate fails (no survivor, too many, a non-finite bound), use the full
   pass.

The result is token-identical by construction, not by a tolerance. Bytes per
verify fell from 926 MB to about 507 MB.

## What decided it here

- The bound scales with ||x||_1. Real final-norm rows had ||x||_1 median 7,722
  (3,713 to 9,916). q4 g64 gave about 27 logits: median 26,937 candidates and
  63 % certificate failures at K = 4,096. q8 g64 gave 2.36 logits: median 1
  candidate, max 25, 0 failures at K = 64.
- End to end the saving was about 0.38 ms per e1k cycle, against 0.58 ms in the
  isolated dependent-chain price.

## What to do

1. Census real rows first: ||x||_1, the top-1/top-2 gap, and the candidate-set
   size per bit width. Stop if the cheap copy cannot certify nearly all rows
   with a small K.
2. Probe the epilogue for monotonicity over every BF16 pattern. Probe argmax's
   NaN and tie rules.
3. Test on constructed near-ties (move x along W_a - W_b of the top-2 rows),
   not only natural rows.
4. Count fallbacks in production, with no host sync on the fast path.

## Where it does not hold

- Sampling, top-k/top-p or logprob outputs: they need the full distribution.
- Heads that are already quantized or not at their read roof.
- Inputs whose ||x||_1 is large relative to the logit gaps: the bound widens
  and certificates fail.
- Related lossy form: `selective-lm-head-fp8-decode` (fp8 head plus BF16
  repair of the top few candidates) passed its gate but is not exact. A
  certificate is how to make that idea exact.

## Evidence

Local (worker R0 census, prices, paired AB BA AB BA AB, identity) and
independent (judge trials 61 and 62) results are in the frontmatter. The STOP
came from a TTFT sum against a non-adjacent reference; the screen touches no
prefill code, and the pre-registered same-host re-measure decided integration.
Worker draft: runs/native-verify-lmhead-screen-a/evidence/r2/recipes/ (local
run archive, untracked).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py screen_argmax; dd4cfdf3:enginetailor/models/inkling2/vendor/model_impl.py Model.prepare_verify_head, _threshold_table, RUNTIME_V_HEAD_SCREEN (campaign lane; add code: after promotion to main).
