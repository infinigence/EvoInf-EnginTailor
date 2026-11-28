# Prepare an optimization workload and test method

[Back to quick start](../../README.md) · [简体中文](PREPARE-WORKLOAD.zh-CN.md)

The launch command executes a prepared experiment. A model name alone does not
specify your business inputs, performance objective or correctness standard.
Fix the following inputs before starting optimization.

## 1. Describe the actual requirement

Write a testable objective, for example:

> Optimize a pinned BF16 model on Apple M4 for a single-request interactive assistant.
> Inputs cover tool calls, code, summaries with source material and conversation history.
> Context is at most 4096 tokens; output is at most 256. Each request starts with fresh
> KV, using the native chat template and greedy generation until checkpoint EOS or
> the token budget. Full-request latency is primary; first-token and subsequent-token
> latency are also recorded. Optimization must introduce no semantic regression
> relative to the original answers.

This is an illustrative requirement, not the supported envelope of the Qwen3/M4 quick start.
Turn it into fixed facts:

| Area | Specify |
|---|---|
| Model and device | Weight revision, precision, tokenizer/processor, device and memory; whether precision changes are in scope |
| Request shape | Standalone or concurrent service, batch, input-length distribution and bound, output budget and context limit |
| State and generation | Fresh KV or prefix reuse, template, thinking, sampling and stopping policy |
| Objective | One primary metric, other regression limits, time and task budgets |
| Inputs | Real questions, history/material/images and aggregation weights across categories |

Choose a compatible model path and adapter from the [source map](../../enginetailor/models/README.md).

## 2. Prepare real inputs

Use representative complete requests. Include material for summaries, tool descriptions
and parameter requirements for tool tasks, history for conversations and fixed assets
for multimodal inputs. Random tokens or repeated text cannot replace behavioral tests.

Give every case a stable ID, complete input, language/category and review criteria.
This is an illustrative case, **not a complete replacement for the pinned Qwen3 suite**:

```json
{
  "id": "cache-explanation",
  "language": "en",
  "category": "explanation",
  "question": "Explain inference key/value caching in three sentences, including whether it removes all computation.",
  "rubric": "Compare full original and candidate answers for cache behavior, limitations, omissions and contradictions.",
  "sources": []
}
```

The schema belongs to the trusted execution path. The [Qwen3 suite](../../targets/qwen3-06b-m4-bf16/optimization-qa.json)
uses schema 1, `max_new_tokens=160`, `max_context=2048` and 16 bilingual cases.
The MiniCPM suite (`../../targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json`, not distributed)
binds a separate assistant-input protocol. Neither is a universal format or case-count rule.

Rubrics provide review context; they are not exact strings the model must emit.
You supply questions. Before source optimization, the launcher runs the original engine
and saves complete answers, tokens, finish reasons and provenance hashes. These are
regression references and may contain pre-existing model errors. Every round reuses the
same originals; an agent reads complete pairs for new errors, omissions, contradictions,
refusals or damaging truncation. Keyword overlap alone cannot pass review.

## 3. Define an executable test protocol

Record the protocol in the objective; the manager compiles it into each task contract.

| Test | Fix before measurement |
|---|---|
| Numerical correctness | Independent reference, exact gate/control commands, trajectories, thresholds and subgroup coverage |
| Semantic regression | Suite and frozen originals, generation policy and full-answer review; uncertainty or missing review blocks admission |
| Performance | Primary metric/unit, exact benchmark, timing/synchronization boundaries, warmups, repetitions, pairing and aggregation |
| Admission | Paired gain and noise/stability rule, independent confirmation, case/other-metric limits and resource-release checks |

Specify the primary metric's boundaries:

- **Time to first token:** the declared request start to the first output token; state whether template handling, queueing and prefill count.
- **Subsequent time per token:** the interval after the first token and its actual token count; do not mix prefill into the denominator.
- **Full-request latency:** the same request start to the declared completion; distinguish natural EOS from fixed-trajectory replay.
- **Throughput:** fixed concurrency, request set and measurement window; specify requests or output tokens per unit time.

State whether loading, preparation, cache reuse and service queueing are timed.
Pin category weights and aggregation before measuring. Do not choose the most favorable
aggregation after observing different-length cases. Preserve raw samples, measure paired
baseline/candidate draws with identical hardware, environment, inputs and order policy,
and independently confirm the result. A new contract can admit any positive gain that
satisfies its prospective stability rule, without a universal minimum percentage.
Existing experiments retain their original contracts; do not change rules retrospectively.

Numerical checks generally use teacher-forced top-1 agreement on shared reference
trajectories, with a corrupt-output control. Semantic review separately reads natural
complete answers. Synthetic performance shapes are useful diagnostics but cannot establish
real-request gains. Reporting real-question first-token, per-token and full-request latency
requires a benchmark covering those requests and boundaries.

## 4. Connect the three inputs to configuration

For the prepared preset, read these existing files:

| File | Current Qwen3/M4 content |
|---|---|
| [optimization-v2.json](../../targets/qwen3-06b-m4-bf16/optimization-v2.json) | `workload` is batch 1, input 512, output 128, context 2048; `objective` and `experiment.semantic.suite` reference the other files |
| [optimization-qa.json](../../targets/qwen3-06b-m4-bf16/optimization-qa.json) | 16 real inputs for numerical and semantic checks; at most 160 generated tokens |
| [OBJECTIVE.md](../../targets/qwen3-06b-m4-bf16/OBJECTIVE.md) | Synchronized decode latency excluding prefill, two warmups, five repeats, registered gate/control and per-round paired admission rules |

The timing shape emits 128 tokens: prefill produces the first, then 127 decode calls are
timed. This is not the complete request latency of the 16 questions. The numerical judge
also pins the original suite's hash.

For a custom experiment, save new configuration, suite and objective under
`targets/<new-target-id>/`, preserving old files. Bind a pinned environment and reviewed
ecosystem intake as well; see the [configuration guide](PORTABLE-EXPERIMENTS.md).
Changed model, hardware, precision or workload needs a new target identity; changed suites
or generation also need separately identified experiments. Bind configuration, objective,
suite, adapter and dependencies to source. Never overwrite live experiments or frozen answers.

**The current `mlx_qwen3` adapter admits only the quick start's fixed shape, and its
numerical judge pins the suite.** Custom shapes, questions, metrics or sampling first need
matching trusted reference, gate, benchmark and adapter support through the controlled
infrastructure workflow. Ordinary optimization workers cannot edit their judges.
A path or natural-language objective does not automatically create missing execution support.

## 5. Preflight, then launch

Review and commit prepared files; run the quick start's `--check` on the target machine.
It checks configuration, adapter scope, environment, device and weights. It does not run
the complete numerical gate or prove that custom questions are wired into that gate.
Full launch freezes originals; the manager then establishes reference/control checks,
baseline measurements and bottleneck evidence before dispatching source optimization.

You do not need to author every `TASK.md`. The manager compiles bounded contracts fixing
commands, metrics, repeats, frozen corpora, admission rules and budgets; the supervisor
independently verifies them. Changed test methods require separately identified experiments.
Resuming an existing run does not replace its inputs or reset its deadline.
