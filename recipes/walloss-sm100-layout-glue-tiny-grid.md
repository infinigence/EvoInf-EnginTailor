---
id: walloss-sm100-layout-glue-tiny-grid
op: e2e.pipeline
technique: layout-change
bottleneck: launch-bound
hardware: sm_100 (SM100)
regime: fixed-contract B=1 iterative action generation
verdict: WIN
effect: paired e2e 64.867984 -> 60.992968 ms (-5.973696%); graph children 17,234 -> 14,624
evidence: gate PASS and bitwise-equal paired A/B; runs/walloss05-sm100-layout-glue-delete-fuse-p2/paired-layout-glue-ab.json
source: runs/walloss05-sm100-layout-glue-delete-fuse-p2
date: 2026-07-29
preconditions: cold-certified identity permutation, one active expert owns the full token interval, producer output remains alive through all consumer views, fixed-address CUDA graph capture
model-scope: fixed-routed transformer action heads
failure-modes: nonidentity routing, partial expert intervals, consumer requiring a different contiguous layout, alias lifetime shorter than graph replay
---

# Delete identity routing glue before tuning its copy kernels

## Mechanism

A fixed routed path can retain generic eager structure even when cold admission
proves that routing is the identity. In the Wall-OSS postfix action graph,
expert 0 is empty, expert 1 owns all 32 tokens, and both cached permutation
maps are `arange(32)`. The generic implementation nevertheless allocated
zero-filled Q/K/V buffers, copied three projection slices into them, and
gathered them back into original order on every layer and flow step.

Keep the combined QKV projection result alive and pass its Q/K/V split views
directly to the existing consumers. Return aliases from permute/unpermute only
under the same cold-certified identity metadata. This deletes dependency-
ordered tiny grids rather than trying to make one grid use more of a SM100.

## Evidence pattern

First attribute exact graph children to source boundaries. On this target the
dependency-closed conservative projection was 972 BF16 fills / 1.178128 ms
plus 1,305 long-index gathers / 2.257921 ms = 3.436049 ms, above the registered
3.284921 ms admission bar. Do not credit direct-copy time if a downstream
`.contiguous()` merely replaces the deleted slice copy.

The accepted candidate removed 2,610 graph children. BF16 fill count fell
2,539 -> 1,567 and indexed gather count fell 1,472 -> 158; cat count remained
648, so work was deleted rather than moved to a concatenation kernel. The
same-process five-sample medians improved 64.867984 -> 60.992968 ms, outputs
were bitwise equal, and the end-to-end gate passed.

## SM100 diagnostic

NCU before/after for the same surviving PyTorch BF16 direct-copy binary is
structurally unchanged: 64 blocks x 128 threads on 148 SMs, 0.027 waves/SM,
20 registers/thread, no local spills, about 1.6% peak memory throughput, and
about 60% long-scoreboard issue cycles. That pattern predicts deletion or
aggregation, not vector-width or isolated instruction tuning.

## Gotchas

- Certify identity during cold setup; do not inspect CUDA index contents in
  the captured hot path.
- Preserve a generic fallback and a kill switch for any routing/layout that
  does not satisfy the complete identity contract.
- Check alias lifetime, stride, and contiguity at every consumer. A materialized
  replacement elsewhere invalidates the claimed saving.
- Judge with paired end-to-end latency and graph-child deltas. An isolated
  copy microbenchmark cannot price thousands of graph-ordered dependencies.
