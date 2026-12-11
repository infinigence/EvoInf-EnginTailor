# Workload coverage for optimization claims

A target's declared workload determines its performance claim. A faster result
at one input length supports that case. It does not establish a gain across
other lengths, output lengths, batches, concurrency levels or cache states.
New work declares the supported cases before optimization and preserves them
through source admission and final qualification.

## Declare the support range

For text generation, review these exact tokenized input lengths after the chat
template has been applied: 1024, 2048, 4096, 8192, 16384 and 32768. These are the
1k, 2k, 4k, 8k, 16k and 32k review grid. Add lengths and request regimes from the
actual production distribution. The grid is a review requirement, not a claim
that every model or device supports all six lengths.

Each grid length has a supported case or an exclusion with a reason and evidence.
An exclusion can follow from model limits, hardware capacity or an explicitly
bounded intended workload. A narrow target is valid when its objective and
claim name that scope. A broad objective must not silently shrink to the best
case after measurement.

Each supported case fixes the input and output token counts, batch, concurrency
and cache state. Input tokens plus output tokens must fit `max_context_tokens`.
This capacity field describes a limit. Allocating a 32k buffer does not prove
that a 32k input was evaluated. Include boundaries where graph capture, kernel
selection, cache behavior or memory pressure changes.

For non-text workloads, declare why the token grid does not apply and use actual
axes such as resolution, frame count, duration or action horizon. Do not invent
token cases for image or other non-text engines.

## Fix the measurement and correctness protocols

Primary cases have positive weights derived from a cited production distribution.
Their weights sum to 1. Guard cases have weight 0 and protect supported regimes
outside the scored distribution. Keep the longest supported input as a guard
when it is not scored. Declare the aggregation rule, such as the sum of weighted
request latencies, and the paired stability protocol before measuring candidates.
For throughput or another headline metric, explain how the same production
request distribution defines the aggregate.

Every case has a predeclared regression rule. Calibrate its statistical test,
noise margin, sample budget and decision direction before optimization. A
positive aggregate does not override a failed per-case guard. Every length need
not accelerate, and there is no universal minimum positive gain for source
integration. The task's registered acceptance rule still applies.

Declare a measurement protocol for each of these metrics, or a concrete reason
why it does not apply:

| Metric | Required boundary |
|---|---|
| `prefill` | Prefill work and its included preparation and synchronization |
| `ttft` | Request start to first output token, including the declared phase handoff |
| `tpot` | Decode time per output token, with the counted tokens and cache state |
| `request_latency` | Full request wall time to the declared completed output |
| `peak_memory` | Peak memory, with the accounting method and included allocations |

Freeze real inputs and original outputs at the relevant lengths before source
edits, following [the real-question protocol](../AGENTS.md#real-question-correctness-protocol-every-optimization-experiment).
Pin the tokenizer, chat template, generation settings, stopping rules, corpus
and output evidence. Synthetic shapes can diagnose performance, but random
inputs or repeated padding alone cannot establish long-context semantic parity.
Keep numerical checks against the registered oracle and review the complete
original/candidate output pairs. Missing, uncertain or regressed cases block
the applicable claim. Coverage does not change numerical thresholds or let
semantic review override a failed gate.

## Compile the declaration

Newly authored optimization tasks use task-contract version 2 or 3 and include
both fields in their front matter:

```yaml
workload_coverage_policy_version: 1
workload_coverage: '<single-line JSON object using the schema below>'
```

Validate new work before dispatch:

```bash
python -m orchestrate.task_contract tasks/<slug>.md --strict --require-workload-coverage
```

The `workload_coverage` object has these fields. Unknown fields fail validation.

| Field | Value |
|---|---|
| `kind` | `text` or `non_text` |
| `scope` | A concrete, nonempty statement of the supported workload |
| `production_source` | The evidence used to derive the production cases and weights |
| `metrics` | Exactly `prefill`, `ttft`, `tpot`, `request_latency` and `peak_memory`; each is either `{"protocol":"..."}` or `{"not_applicable":"reason"}` |
| `cases` | A nonempty list of cases with unique `id` values |
| `supported_input_lengths` | Text only. The distinct input lengths in `cases` |
| `excluded_lengths` | Text only. Objects with `input_tokens`, `reason` and `evidence` for excluded review-grid lengths |
| `non_text_reason`, `axes` | Non-text only. The reason the token grid does not apply, and a nonempty mapping of axis names to descriptions |
| `evaluation_case_ids` | Optional subset for this task. Defaults to all cases |
| `aggregation` | Optional. `{"kind": "per_case_only", "reason": "...", "evidence": "..."}` when no production distribution is known. Every case is then a zero-weight `guard`, each case is reported on its own, and no weighted aggregate may be emitted. Without this field the weighted rules above apply unchanged |

Every case has `id`, `role`, `weight`, `input_suite`, `correctness_protocol`,
`regression_rule`, `batch`, `concurrency` and `cache_state`. The role is `primary`
or `guard`. `batch` and `concurrency` are positive integers. The suite,
correctness, regression and cache fields are nonempty strings naming the
reviewed protocols and evidence. A text case also has positive integer
`input_tokens` and `max_context_tokens`, plus nonnegative integer `output_tokens`.
A non-text case has a nonempty `shape` mapping with exactly the declared axis
keys. Its values are nonempty strings or positive integers.

This JSON illustrates coverage of all six review-grid lengths. It assumes a
model and device that support the longest input plus its output. The weights
and protocol references are examples to replace with reviewed, pinned evidence
before use. Store the object on one line in the TASK front matter. A narrow
target instead records each omitted grid length in `excluded_lengths` as
`{"input_tokens": 32768, "reason": "...", "evidence": "..."}` and limits its
objective and performance claim accordingly.

```json
{
  "kind": "text",
  "scope": "Document questions across the six declared 1k through 32k input lengths, batch 1, concurrency 1, 128 output tokens",
  "production_source": "Reviewed request corpus and tokenization manifest for this experiment",
  "metrics": {
    "prefill": {
      "protocol": "Synchronized prefill wall time, excluding model load"
    },
    "ttft": {
      "protocol": "Request start to first materialized token, including prefill/decode handoff"
    },
    "tpot": {
      "protocol": "Decode wall time divided by 127 subsequent output tokens"
    },
    "request_latency": {
      "protocol": "Request start to all 128 materialized output tokens"
    },
    "peak_memory": {
      "protocol": "Reset and read the backend peak-allocation counter for each request"
    }
  },
  "supported_input_lengths": [
    1024,
    2048,
    4096,
    8192,
    16384,
    32768
  ],
  "excluded_lengths": [],
  "cases": [
    {
      "id": "document-1k", "role": "primary", "weight": 0.2,
      "input_tokens": 1024, "output_tokens": 128, "max_context_tokens": 65536,
      "batch": 1, "concurrency": 1, "cache_state": "Cold request KV cache; weights already resident",
      "input_suite": "Frozen 1024-token document questions, original outputs and provenance",
      "correctness_protocol": "Registered numerical gate and complete frozen-output semantic review",
      "regression_rule": "Calibrated per-case latency and memory limits; samples, confidence and margins fixed in the reviewed task"
    },
    {
      "id": "document-2k", "role": "primary", "weight": 0.2,
      "input_tokens": 2048, "output_tokens": 128, "max_context_tokens": 65536,
      "batch": 1, "concurrency": 1, "cache_state": "Cold request KV cache; weights already resident",
      "input_suite": "Frozen 2048-token document questions, original outputs and provenance",
      "correctness_protocol": "Registered numerical gate and complete frozen-output semantic review",
      "regression_rule": "Calibrated per-case latency and memory limits; samples, confidence and margins fixed in the reviewed task"
    },
    {
      "id": "document-4k", "role": "primary", "weight": 0.2,
      "input_tokens": 4096, "output_tokens": 128, "max_context_tokens": 65536,
      "batch": 1, "concurrency": 1, "cache_state": "Cold request KV cache; weights already resident",
      "input_suite": "Frozen 4096-token document questions, original outputs and provenance",
      "correctness_protocol": "Registered numerical gate and complete frozen-output semantic review",
      "regression_rule": "Calibrated per-case latency and memory limits; samples, confidence and margins fixed in the reviewed task"
    },
    {
      "id": "document-8k", "role": "primary", "weight": 0.2,
      "input_tokens": 8192, "output_tokens": 128, "max_context_tokens": 65536,
      "batch": 1, "concurrency": 1, "cache_state": "Cold request KV cache; weights already resident",
      "input_suite": "Frozen 8192-token document questions, original outputs and provenance",
      "correctness_protocol": "Registered numerical gate and complete frozen-output semantic review",
      "regression_rule": "Calibrated per-case latency and memory limits; samples, confidence and margins fixed in the reviewed task"
    },
    {
      "id": "document-16k", "role": "primary", "weight": 0.2,
      "input_tokens": 16384, "output_tokens": 128, "max_context_tokens": 65536,
      "batch": 1, "concurrency": 1, "cache_state": "Cold request KV cache; weights already resident",
      "input_suite": "Frozen 16384-token document questions, original outputs and provenance",
      "correctness_protocol": "Registered numerical gate and complete frozen-output semantic review",
      "regression_rule": "Calibrated per-case latency and memory limits; samples, confidence and margins fixed in the reviewed task"
    },
    {
      "id": "document-32k", "role": "guard", "weight": 0,
      "input_tokens": 32768, "output_tokens": 128, "max_context_tokens": 65536,
      "batch": 1, "concurrency": 1, "cache_state": "Cold request KV cache; weights already resident",
      "input_suite": "Frozen 32768-token document questions, original outputs and provenance",
      "correctness_protocol": "Registered numerical gate and complete frozen-output semantic review",
      "regression_rule": "Calibrated per-case latency and memory limits; samples, confidence and margins fixed in the reviewed task"
    }
  ]
}
```

This declaration is structural preparation. The compiler does not execute the
protocols, validate their scientific adequacy or prove that the cases ran.
A target missing a reviewed matrix-capable evaluator needs preparation or an
adaptation before claiming performance across its declared range. Keep the
registered numerical gate, frozen-output review and independent supervisor
verification. No generic cross-model matrix runner is implied by this schema.

## Separate screening from qualification

A screening task may select `evaluation_case_ids` with
`integration_policy: archive_only`. Its result is a bounded observation. It
cannot admit source or qualify the full target. Source admission keeps the
declared primary cases and regression guards. Final qualification runs every
declared supported case on one exact candidate, including cases omitted during
screening. The normalized contract derives `qualification_case_ids` from the
complete case list.

For policy-1 campaigns, promotion reads the pinned dispatch snapshot and rejects
a screening subset as final qualification. This checks the declared scope;
independent verification still has to establish that every required case ran.

Different lengths can favor different implementations. A measured conditional
selection rule and its rollback must pass the relevant cases as one complete
selected engine. Evidence from separate candidate commits cannot qualify a
combined selection that has not itself run.

## Report the complete matrix

`RESULT.md` records every required case, including explicit unmeasured rows.
For each baseline/candidate pair, record absolute metric values, units, sample
counts, statistical uncertainty, production weight, regression decision,
numerical and semantic verdicts, resource verdicts and raw artifact paths.
Use the declared non-applicability reason for metrics that do not apply.
The aggregate result accompanies the per-case rows and never conceals a failed
guard or an out-of-memory case.

Bind the evidence to the immutable dispatch baseline, exact candidate commit,
input suites, frozen originals and protocols. A later candidate requires fresh
evidence. State which cases the experiment measured and which claim they
support. Missing, uncertain or failing required evidence blocks that admission
or qualification claim. A worker-written PASS or a successful structural
compile cannot replace independent verification or an exact-commit target
qualification receipt.

## Preserve historical contracts

New campaigns initialize coverage policy 1 and require it at dispatch. Newly
authored tasks use policy 1 even when prepared outside that path. Historical
campaigns retain policy 0, and contracts without this policy keep their original
compiled form. Do not retrofit frozen TASK files, relabel old results or extend
an old receipt's scope. A broader objective needs a separately identified,
reviewed task and fresh source-bound evidence. See
[the task contract](TASK-CONTRACT.md) and [target delivery](TARGET-DELIVERY.md).
