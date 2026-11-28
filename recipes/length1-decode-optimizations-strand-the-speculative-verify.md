---
id: length1-decode-optimizations-strand-the-speculative-verify
op: decode.speculative-verification
technique: speculative-decoding
bottleneck: dispatch-fallback
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode, B=1, greedy, DSpark MTP; first port at depth 7 (8-row verify), envelope sweep at L = 2/4/8, depths 2/3/4/7; contexts 1k and 100k
verdict: CONDITIONAL
effect: as ported (generic L>1 path) MTP-on was slower in 10/10 pairs, TPOT e1k 17.70 -> 20.38 ms (-15.15 %), e100k 22.39 -> 27.24 ms (-21.54 %); the 8-row verify's mx.async_eval took 32.3 / 50.1 ms vs 15.1 / 19.7 ms for one step. An L-row copy of the decode envelope cut verify primitives 5371 -> 3744 (step 3197) but async_eval only 32.3 -> 31.4 ms (e1k) and 50.1 -> 43.3 ms (e100k); one command buffer per eval split L = 8 into host encode 9.2 ms vs GPU 33.6 ms (step 6.8 / 16.8 ms)
evidence: local measurements only (worker, one process; TPOT pairs AB BA AB BA AB): runs/native-mtp-port-a/RESULT.md (m1/paired-ab.json, m1/split.json, width-probe.json) and runs/native-mtp-verify-envelope-a/RESULT.md (census-verify.json, t1/lsweep.json, t1/lsweep-onebuffer.json, r2/sweep.json). No judge trial of the first port (judge service stopped, gate FAIL). The envelope was integrated default OFF on judge trial 24 ADMITTED 598.72 s, an MTP-off measurement
source: runs/native-mtp-port-a (e2ccbbdf, not integrated); runs/native-mtp-verify-envelope-a (integrated default OFF as f9d088a4 on campaign/inkling2-native-m5ultra-stage2)
date: 2026-11-24
model-scope: any engine that adds speculative verification on top of a tuned single-token decode path
preconditions: the incumbent decode's optimizations (compiled step envelopes, primitive cuts, specialized decode attention, M-scoped lanes) are gated on length == 1 or M == 1; the verify runs L > 1 rows through another code path; lazy submission where the mx.async_eval wall mixes host encode with GPU wait
failure-modes: pricing a verify cycle as one step's encode for ~2 tokens without timing the L-row forward; reading mx.async_eval wall under default packing as host encode (it includes GPU wait); assuming the L-row forward matches the 1-row step bit for bit; cutting host primitives after the verify has become GPU-bound; leaving the one-command-buffer diagnostic mode on in production
---

## Mechanism

A speculative cycle is priced as "draft + one verify forward for about two
tokens". That price assumes the verify is about as cheap as one decode step.
But decode optimizations are often gated on one row: compiled step envelopes,
primitive cuts, a specialized decode attention, M = 1 quantized lanes. The
L-row verify misses all of them and falls back to a generic prefill-shaped
path.

Here the 8-row verify took the generic compiled pre/post blocks, a masked
attention whose additive mask cost ~10 primitives per visit, the sorted-MoE
gather, and a zero-row concatenation onto the whole KV in each of the 8
full-attention visits (~0.4 GB copied per visit at e100k). Its `async_eval`
took 2.1-2.5x a step. At the measured 1.98 / 2.26 tokens per cycle, break-even
needed a cycle under 35.0 ms (e1k) / 50.6 ms (e100k). It cost 40.4 / 59.7 ms.

Moving the verify onto an L-row copy of the decode envelope (compiled L-row
blocks, row-tuple conv windows, per-row sinks through SDPA, no zero-row KV
concat) cut primitives 30 % but `async_eval` only 3 % at e1k. With one command
buffer per eval the reason showed: host encode 9.2 ms vs GPU 33.6 ms at L = 8.
The verify was GPU-bound, and its GPU time grows with L (see
`mtp-depth-priced-by-marginal-verify-row`). Under MLX's default buffer limits,
GPU time hides inside `async_eval` and looks like host encode.

The path split also breaks exactness. With no draft in the loop, widths 2/4/8
flipped 5-7 of 253 e1k rows, all top-2 swaps at gaps 0.0-0.58. See
`exact-speculative-verify-per-row-kernel-identity`.

## What to do

1. Before porting a drafter, list every decode optimization and its gate
   (length, M, compiled shape). Assume the verify gets none of them.
2. Time the L = k + 1 forward next to the 1-row step, on real state, in the
   production submission mode. Break-even cycle = tokens per cycle x step time.
3. Split host encode from GPU time with one command buffer per eval (raise
   `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER`; see
   `mlx-commit-policy-helps-only-long-context` for when MLX reads them). Repeat
   after every verify change.
4. Host part dominant: build a length-L decode envelope first. GPU part
   dominant: work on bytes per row (expert streaming, KV re-reads) and depth.
5. Here the envelope plus a small depth turned MTP faster. One block per k
   with the envelope: k = 7 -8.84 / -5.35 % TPOT (e1k / e100k), k = 2
   +1.64 / +15.15 %. Paired at depth 2: +4.35 / +17.93 %, 5/5 pairs.

## Where it does not hold

- Shape-generic decode paths with no length gate, or graph-capture engines that
  capture the verify shapes with the same fused kernels.
- Bandwidth-bound dense decode where a multi-row verify reads weights once and
  is close to free (`speculative-acceptance-beats-the-bandwidth-wall`).
- The one-buffer mode is a diagnostic only. It serializes host and GPU; on this
  engine it made the production cycle slower (OBSERVER-NOTE-20261125T0721Z).

## Evidence

All numbers are local worker measurements; see frontmatter. The judge later
admitted MTP-on only after the verify was made exact (trial 26, 503.12 s).
Worker drafts: runs/native-mtp-port-a/evidence/t2/recipes/ and
runs/native-mtp-verify-envelope-a/evidence/t1/recipes/ (local run archive,
untracked).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/model_impl.py Inkling2Layer._verify_step, RUNTIME_V_VERIFY_ENVELOPE; dd4cfdf3:enginetailor/models/inkling2/native.py _generate_mtp, RUNTIME_MTP_ENVELOPE (campaign lane; add code: after promotion to main).
