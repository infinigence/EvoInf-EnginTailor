# Generic ecosystem intake for optimization tasks

Every new optimization campaign starts from the same discovery and review
boundary, independent of its runtime. SGLang, a native CUDA engine, MLX/Metal,
vLLM, TensorRT-LLM, or a future adapter all consume the same intake contract.
No runtime adapter owns internet-search policy.

```text
exact (model, hardware, workload) target
                  |
                  v
       broad online retrieval
                  |
                  v
       EcosystemSnapshot (facts only)
                  |
        stock baseline + profile
                  |
                  v
      optional focused retrieval
                  |
                  v
       EcosystemSnapshot (facts only)
                  |
                  v
     explicit review of every candidate
                  |
                  v
       OptimizationIntake (admission)
                  |
          +-------+---------+
          |                 |
   campaign/TASK       runtime adapter
          |          (SGLang/native/MLX/...)
          +------- measured trial --------> gate + E2E verdict
```

Discovery is mandatory as a recorded step for new campaigns, but a successful
network response is not. If the network is unavailable, write a broad snapshot
with `coverage=offline`; if the exact search has no candidates, use
`coverage=no_match`. This makes “searched and found nothing” different from
silently skipping retrieval. Existing campaigns without these fields continue
under ecosystem policy v0; newly initialized campaigns default to policy v1
and cannot dispatch until an intake is registered.

## Two search passes

Normalize the complete target before searching. The broad pass searches official
runtime/extension, compiler, scheduler, memory/graph, kernel-library,
kernel-DSL, communication, quantization, model/conversion, and benchmark
repositories. It prevents needless reinvention. After profiling the
stock path, an optional focused pass includes the measured phase, operator,
shapes, dtype/layout, topology, and reachable E2E share. It prevents an
impressive but irrelevant leaf-kernel result from consuming the campaign.

Each immutable `enginetailor.ecosystem-snapshot` records:

- the exact discovery target (including accelerator count, generic hardware
  features, and software stack), queries, generation/expiry window, and coverage;
- canonical repository and primary-source URLs;
- one immutable 40-hex Git revision and SPDX license;
- mechanisms, support claims, unresolved risks, and a preliminary fit status.

A snapshot never contains an admission decision. The separate
`enginetailor.optimization-intake` pins one broad snapshot and zero or more focused
snapshots, verifies that all target tuples agree, and records exactly one
decision for every candidate: `admitted_for_trial`, `rejected`, or `deferred`.
Admission requires compatible/plausible fit, upstream evidence, a reason, and
pinned local review evidence. It grants permission for a bounded trial; it is
not a performance win or a default selection.

## Campaign and task binding

Store the canonical snapshot, review note, and intake under a stable
repository path such as `targets/<target-id>/ecosystem/`. Then register it:

```bash
python -m orchestrate.ecosystem_snapshot ecosystem.draft.json \
  --canonical-output targets/<target-id>/ecosystem/broad.json

python -m orchestrate.optimization_intake intake.draft.json \
  --canonical-output targets/<target-id>/ecosystem/intake.json

python -m enginetailor campaign register-intake \
  --name <campaign> \
  --path targets/<target-id>/ecosystem/intake.json \
  --sha256 <intake-sha256>
```

The task front matter binds the same material and names only candidates it
actually plans to trial:

```yaml
ecosystem_policy_version: 1
optimization_intake_path: targets/<target-id>/ecosystem/intake.json
optimization_intake_sha256: <64 lowercase hex>
ecosystem_candidate_ids: deepgemm,sgl-kernel  # or: none
```

Task compilation embeds the immutable target and admitted candidate metadata.
Campaign dispatch revalidates every nested hash and requires the task path/hash
to equal the campaign registration. Candidate selection may be `none` after an
offline/no-match/rejected search or for a measurement-only baseline task; the
retrieval step is still present and auditable.

Use `--ecosystem-policy optional` only to initialize an intentional legacy or
bootstrap campaign. Registering an intake upgrades it to policy v1. Replacing
an intake requires `register-intake --replace` and is forbidden while any task
is active.

## Ranking and retention

Rank candidates by reachable E2E share, exact shape/hardware support,
correctness evidence, integration cost, reproducible source/build closure,
license, maintenance, and fallback behavior. Stars and isolated peak-TFLOPS
claims are not admission criteria.

The search record is durable control-plane evidence. Trial outcomes still go
to `runs/`/`RESULT.md`; general mechanisms go to `recipes/`; target chronology
goes to `EXPERIENCE.md`. Refresh an expired search for a new admission instead
of rewriting historical snapshots or intakes.
