---
id: scheduler-poll-skipping-and-page-major-kv
op: e2e.scheduler
technique: runtime-configuration
bottleneck: host-orchestration
hardware: sm_100 (SM100), TP2
regime: decode continuous batch B1-B108 and prefill 1K-32K
verdict: ANTI
effect: scheduler receive intervals 2/4/8 showed an apparent B32 trend up to +0.83%, but interval 8 was -0.54% at B32 and -0.24% at B108 under seven-round bracketed controls; page-major KV was -1.32% to -40.12% with unchanged capacity
evidence: runs/qwen35-tp2-p9-scheduler-layout/RESULT.md and sealed exact service matrices
source: SGLang 2a51dee179cb3ebde8cf54185017eba65217203a
date: 2026-08-11
model-scope: Qwen3.5-122B-A10B-FP8, SGLang TP2
preconditions: reopen receive skipping only when host receive polling is measured on the critical path; reopen page-major only when the selected attention provider consumes it differently or it increases usable KV capacity
failure-modes: sub-percent single-baseline trends can be temporal drift; page-major layout can preserve output while slowing every service cell; a few MiB of reported memory variance is not a capacity change
transfer:
---

Scheduler polling knobs and KV layout switches are cheap to try, but cheap is
not the same as cumulative. They need a mechanism and a confirmation protocol.

## Receive polling: bracket every sub-percent candidate

On Qwen3.5-122B TP2/SM100, receive intervals 2, 4, and 8 initially produced a
monotonic-looking B32 series of `+0.54%`, `+0.66%`, and `+0.83%`. Low-batch
results were flat or worse. A seven-round control-before / candidate /
control-after replay of interval 8 reversed the conclusion: `-0.54%` at B32
and `-0.24%` at B108 versus pooled controls.

For changes below a few percent, require both adjacent controls and compare the
candidate with each control separately plus their pooled rounds. Do not bank a
small scheduler win merely because a one-pass sweep is monotonic.

## Page-major KV: capacity or provider-path proof first

The page-major arm remained exact but regressed every tested cell: `-10.64%`
at decode B1, roughly `-2%` at B8-B108, and `-40.12%` at prefill 1K. Reported
available memory moved from 28.40 to 28.42 GiB while usable KV capacity stayed
exactly 3,819,548 tokens.

Before timing this layout again, prove that the active attention provider
selects a different kernel/path or that an allocation census increases usable
KV tokens. Without one of those mechanism changes, the layout switch is closed
for this provider.

## Cache disablement still needs an exact service guard

Disabling radix caching is not semantically invisible on a hybrid model merely
because every request is explicitly flushed. On the pinned Qwen3.5 TP2 service,
the unchanged seven-cell matrix passed exactly, while `--disable-radix-cache`
changed the frozen B8 output during warmup. The harness had already flushed the
cache immediately before the request.

Treat cache enablement as a state-layout and execution-path choice, not only as
a reuse policy. Require uncached exact-output guards at representative batch
sizes before admitting timing; a flush cannot substitute for that authority.
See `runs/qwen35-tp2-p12-cache-kvsplit/`.
