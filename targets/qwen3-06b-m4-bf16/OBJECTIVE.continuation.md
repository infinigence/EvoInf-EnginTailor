# Continue the qualified M4 BF16 engine with a new measured frontier

## Owner request and immutable scope

The owner asked on 2026-10-03 to continue optimization and determine whether
more headroom exists. This is a new bounded campaign, not a budget reset or
reopening of completed `qwen3-m4-bf16-opt`. Start from the launcher's exact
trusted-main pin containing the accepted compiled parity seams. The published
target `417a2cac17e5e2b706be63e36c4279384a43ebf9` is the prior qualified delivery,
not an experiment base. Keep target id `qwen3-06b-m4-bf16-p512-o128`.

Fixed target: Qwen/Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`, official BF16, Apple M4/16 GiB,
B1 P512 O128, context 2048, greedy nonthinking. Use only existing local weights
and the pinned environment. No quantization, package upgrade, workload change,
asynchronous timing substitution, download, or oracle/gate modification.

The metric remains synchronized post-prefill decode ms/token: 127 calls,
two warmups and five repeats, lower is better. Prefill is diagnostic only.
The registered gate and benchmark command is
`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`;
negative control adds `--negative-control`. Do not invent unsupported flags.
Managers and workers run Codex Goal mode with the launch-recorded model and
effort (gpt-6.1-sol, xhigh). The supervisor independently verifies each task.

## First establish new evidence; do not replay the previous search

Read the previous campaign's SATURATION-AUDIT.md, FINAL-AUDIT.md,
after-qualification/RESULT.md, after-head/consumer-audit.json, all seven source
task RESULT.md files, EXPERIENCE.md, BACKLOG.md, CAMPAIGNS.md and recipes/INDEX.md.
The first campaign achieved 6.126347% median paired original-public-to-final
latency reduction; all five pairs were positive, all numerical arms 220/222,
and all 16 complete semantic records identical. Its peak memory increased
230.2556 MiB. That gain is inherited and must not be counted as new progress.
The accepted candidate file SHA256 is
`d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`.

Six subsequent source directions missed admission: residual norm, projection
fusion, joint QK norm/RoPE, wider attention consumers, ordered cache store, and
custom BF16 tied-head GEMV. The QK independent delivery was also rejected for
missing semantic evidence. Read exact prototypes and failure mechanisms before
proposing related work. A fresh campaign, different task name or additional
timing draw is not a changed precondition. Never lower the previous 1% anchor
to relabel the near-threshold attention trial.

Spend at most the first 45 minutes after manager startup on read-only
baseline/profile and frontier discovery. Run the unchanged gate/control and
`python -m enginetailor.models.mlx.profile --candidate-variant=fusion --output campaigns/<name>/bootstrap/profile.json`
under the Metal lock. Record source and environment provenance. Distinguish
Python graph construction, actual synchronization, and device execution;
57.38% diagnostic host/control upper share is NOT measured recoverable gain.
Do not infer physical DRAM bandwidth from logical weight bytes or copy traffic.

Investigate whether a larger state-explicit decoder-block boundary or repeated
per-layer graph construction exposes a genuinely different mechanism from
the prior attention-prefix, MLP and cache-store trials. Review installed MLX
compile behavior, changing cache shapes/offsets, masks and graph-buffer lifetime
before choosing a boundary. These are hypotheses, not measured backlog entries.
Alternatively pursue another source-distinct mechanism only with new measured
consumer evidence and an explicit explanation of why previous rejects do not
apply. Graph/primitive count cuts and isolated microbenchmarks are filters,
not acceptance or additive E2E headroom.

Register the existing OPEN cell honestly: its previous closure is a dated
proposal, not permission to erase history. Do not reuse stale bootstrap
headroom as new evidence. A source task requires a current measured ELIGIBLE
backlog item, exact registered direction, recipe dispositions and intake.
Read-only bootstrap measurements may precede source dispatch. If no new
recoverable consumer is supported within the discovery budget, record the
negative finding and use the canonical evidence-backed stop path; do not
invent work to consume the budget or claim an absolute hardware ceiling.

## Source and acceptance contracts

Allowed implementation surface is `enginetailor/models/mlx/candidate_fusion.py`
and narrowly predeclared candidate helper paths. Source edits occur only in
compiled task worktrees. Keep runner.py, runtime.py, variants.py, loader,
oracle, tests/fixtures, gates, benchmarks and control-plane source fixed.
Use per-instance installation and cleanup; preserve cache ownership, current
offset/mask inputs, BF16 cast order, prefill fallback and all regression paths.
No answer/prompt/token-specific dispatch or correctness-test detection.

Each task measures against its exact accepted dispatch-base **fusion** engine,
not public. Require at least five alternating AB/BA paired blocks, two warmups
and five timing repeats per arm, positive gain in every block and median paired
gain >=1% for ENABLE; >=5% additionally qualifies WIN. Pin this rule before
measurement. Record raw timings, order, source hashes, memory and preparation
cost. Repeating a failed draw without a source-distinct mechanism is forbidden.
The original public engine remains the numerical and semantic reference.

The launcher freezes this campaign's original answers exactly once under
`campaigns/<name>/original-output/`, from its own pinned source and the same
16-question bilingual suite. Never overwrite that corpus or silently reuse the
previous campaign's receipts. Every candidate uses the trusted comparator with
`--reference "$ENGINETAILOR_SEMANTIC_REFERENCE"`; save complete answers, token
IDs, stopping records, hashes and per-case agent review. Equivalent wording and
unchanged original factual mistakes are acceptable. Meaning regression,
nonsense, omissions, damaging truncation or uncertainty block acceptance.
Bind reviews to the committed candidate. Independent guard, smoke, semantic
binding, numerical gate and corrupt-output control must all pass.

## Budget, completion and delivery

Budget: at most 4 wall hours, 6 dispatched tasks and 1 worker at once. Each
source task has at most 45 minutes and 2 distinct candidate trials, bounded by
remaining campaign time. Reserve one task and sufficient time for final
read-only exact-tip qualification if any source is integrated. Three STOPs
require an evidence-backed replan, not an automatic fourth repeat. Report
budget exhaustion as incomplete, not scientific completion.

Use the fixed venv and shared lock from launch environment. For manual model
commands use `python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- <command>`.
The semantic comparator and verifier manage their own lock; do not nest it.
Do not keep an idle model server. The launcher must use loop_start.sh so the
manager, deterministic supervisor and bounded workers remain distinct.

Archive every result and retain the old qualified target until a newly
integrated tip has independent final qualification. If improved, follow
TARGET-LIFECYCLE.md and TARGET-DELIVERY.md for promotion, publication and exact
hardware delivery qualification. Publish only a genuinely new qualified
implementation; no-change discovery does not need a replacement target.
Report both incremental gain over this campaign's accepted seed and cumulative
gain over public, using separately identified paired comparisons.
