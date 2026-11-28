---
id: nax-banded-sliding-window-prefill-attention
op: attention.prefill
technique: kernel-substitution
bottleneck: compute-bound
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4, NAX tensor units
regime: prefill, batch 1, 2048-query chunks, sliding-window layers with window 1024 = relative-bias extent, HQ 24 / HKV 8, D 128, BF16, per-query sinks; suite decodes with MTP on and an exact verify, fixed greedy prompts with ignore_eos
verdict: CONDITIONAL
effect: Local only: 2.39-2.54x vs the simdgroup-MMA flash kernel at L 2047/2048 (~550 vs ~1388 us; ~47 vs ~18.6 TFLOP/s useful), fp32-reference max-abs error 1.00x and mean-abs <= 0.99x of the incumbent's; paired TTFT e100k 24.62 -> 22.97 s (-6.7%), e10k -7.9%, e1k -4.1%. Blocked: all three greedy texts changed, MTP tokens/cycle -5.4 / -10.2 / -4.2%, paired e1k TPOT +1.07% (guard 0.5%), one garbled cell; projected suite +12.1 s. No judge trial
evidence: runs/native-prefill-sliding-attention-a/RESULT.md (STOP without a trial); local run archive, untracked: runs/native-prefill-sliding-attention-a/evidence/r2/sweep.json, evidence/r2/route_check.json, evidence/r3/paired-ab-all.json, evidence/r3/control.json, evidence/rungB-e3488149.patch
source: runs/native-prefill-sliding-attention-a (rung B committed as e3488149, then withdrawn; HEAD == base 8b5661da); not integrated
date: 2026-11-26
model-scope: banded or sliding-window attention with sinks and a per-(query, head, distance) bias on NAX-capable Apple GPUs
preconditions: NAX host; MLX attention_nax body JIT-compiled as in nax-attention-jit-with-in-kernel-bias; rel and sink in the query dtype; no left padding; an acceptance class that admits a faithful (non-bit-exact) prefill change, with a calibrated allowance for changed greedy texts, or a workload where TTFT dominates or MTP is off
failure-modes: BK 64 tiles (1.19-1.35x only); BQ 128 (1.87x); rounding P to half before PV (about 20% slower, no accuracy gain); a faithful change replaces greedy texts, and on an MTP-on suite the new texts can accept fewer draft tokens; a post-answer ignore_eos self-repeat can trip a garble rule; judging against base texts that earlier selection already favoured
---

# Restricting NAX attention to the window's key blocks gives a 2.4x sliding-window prefill kernel, but only a faithful one

## Mechanism

This uses the same JIT of MLX's `attention_nax` body as `nax-attention-jit-with-in-kernel-bias`,
for the sliding layers (window W = 1024 = bias extent). Each 64-query block visits only the key
blocks that intersect its window; the first is `(q_first - W + 1) // BK`. One test per element
replaces the causal and band passes: `0 <= d < W` adds `log2e * rel[i, h, d]`, and everything
else (future keys, keys outside the window, padded rows) is removed. The sink starts each row's
online softmax.

The keys and bias values are the same as in the incumbent simdgroup-MMA flash kernel. The products
now run on the tensor units, so grouping and rounding differ: at most one bf16 ulp on every row of
11 real visits. The op is 2.39-2.54x faster at production shapes, because the tensor units run at
about 47 TFLOP/s useful where the simdgroup MMAs run at about 18.6.

## Why it was blocked here

The kernel is fine; the workload's acceptance rule blocked it. The suite decodes with MTP on, an
exact verify, fixed greedy prompts and ignore_eos. Any faithful prefill change replaces the greedy
texts (all three diverged within 7-18 tokens), and the new texts accepted fewer draft tokens
(-5.4 / -10.2 / -4.2% tokens per cycle). The paired e1k TPOT guard failed (+1.07% vs 0.5%), one
o8192 text tripped the garble rule, and the projected suite was about 322.96 s, +12.1 s against
R = 310.83 s. No judge trial was spent. The general lesson is curated separately in
`text-change-on-greedy-ignore-eos-mtp-suite-pays-in-decode`; this recipe keeps the kernel.

## What to do

1. Decide the acceptance class before building. If only bit-exact changes are allowed, stop: no
   exact route onto the tensor units is known (`simdgroup-flash-retile-is-mma-bound`).
2. Use it where it can win: TTFT-dominated workloads, MTP off, or an owner-calibrated allowance
   built from a null distribution of at least 5 independent faithful perturbations.
3. Use BQ 64, BK 32, fp32 P. Keep the shape-scoped route (window > 0, rel extent == window, no left
   padding, BF16, D 128, >= 32 queries, GPU, NAX) and a kill switch.

## Where it does not hold

- Bigger tiles lose: BK 64 gives 1.19-1.35x, BQ 128 1.87x. Half-precision P costs about 20%.
- The stake is small here: sliding prefill attention was about 1.1% of the suite (about 2.77 s
  per e100k request, 50 chunks x 40 visits).
- No NAX: the route does not exist.
- Nothing in this kernel depends on the two-die layout; the blocking effect is content, not speed.

## Evidence

- Local (worker): sweep over 5 tile variants; route check `array_equal` with the kill switch on
  all 11 dumps; paired AB BA AB BA AB e100k TTFT, every pair +6.63..+6.74%. All local; no judge
  trial.
- Reopen trigger and the full patch (kernel, route, kill switch) are in the run archive.

Implementation: not on the campaign lane (withdrawn). Archived patch runs/native-prefill-sliding-attention-a/evidence/rungB-e3488149.patch (local run archive, untracked): prefill_attention.py nax_sliding_attention, kernels.py _use_sliding_nax, env switch ENGINETAILOR_INKLING2_SLIDING_NAX.
