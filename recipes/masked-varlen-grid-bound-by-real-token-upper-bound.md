---
id:          masked-varlen-grid-bound-by-real-token-upper-bound
op:          moe.activation
technique:   scheduling
bottleneck:  launch-bound
hardware:    sm_100 (SM100)
regime:      decode, variable-length masked activation/quantization, small real batch inside a fixed CUDA-graph slab
verdict:     CONDITIONAL
effect:      measured B128 kernel 7.15 us with an 8192-CTA worst-case grid and 87.5% idle CTAs; linear decomposition estimates 7.15 -> 1.98 us (-72%) and -2.5% for the local MoE chain; no patched end-to-end result yet
evidence:    NCU grid/wave census plus B32/B128 timing decomposition; implemented register/toolchain variants were all within +/-0.31%; SubCUDA experiments/day8-moe-pipeline/REPORT.md
source:      SubCUDA@41890a1 experiments/day8-moe-pipeline
date:        2026-08-07
model-scope: moe
preconditions: slab is much larger than real routed rows, every CTA scans metadata before rejecting invalid work, the host or graph bucket already knows a safe upper bound num_real_tokens, sum(masked_m) <= num_real_tokens*topk
failure-modes: the projected speedup is not a measured candidate win; large-batch/prefill makes the grid nearly full; reading masked_m back to the host breaks capture and can cost more than the kernel; a persistent rewrite is unnecessary before testing the one-line bound
---

## Mechanism

A CUDA-graph-compatible masked kernel often launches for the allocation
envelope rather than the real work.  The observed GLM-5.2 activation kernel
used:

```text
grid = slab_tokens * topk = 1024 * 8 = 8192 CTAs
```

At B128 only `128*8 = 1024` CTAs produce rows.  The other 7168 CTAs still scan
the 32-expert `masked_m` prefix before returning.  The kernel therefore spends
about 5.9 us, or 82.6% of its B128 time, in launch/scan/empty-work overhead.
It is insensitive to uniform versus skewed routing because the envelope, not
the useful arithmetic, sets the cost.

If the scheduler already knows `num_real_tokens` as a host-side graph-bucket
constant, preserve masked semantics but tighten only the safe upper bound:

```text
grid = min(slab_tokens, num_real_tokens) * topk
```

This does not require copying `masked_m` to the host.  It only uses the routing
invariant that the number of valid expert rows cannot exceed
`num_real_tokens*topk`.

## Admission procedure

1. Count launched, valid, and early-return CTAs at the production shape.
2. Sweep real-token count while holding the slab fixed.  A large non-zero
   intercept and weak scaling with valid rows identify CTA churn.
3. Prove the upper-bound invariant for every routing mode, including padding,
   dropped tokens, and graph buckets.
4. Implement the bounded grid behind a rollback switch and validate outputs
   bitwise against the original masked kernel.
5. Time the real chain and end-to-end target.  Until those steps run, retain
   `CONDITIONAL`; `-72%` kernel and `-2.5%` chain are estimates, not wins.

Primary evidence: SubCUDA Day8 (`../../SubCUDA/experiments/day8-moe-pipeline/REPORT.md`, not distributed).
