# Portable optimization experiments

Run `bash scripts/optimize.sh --config targets/<target>/experiment.json` on the
machine that owns the accelerator. Add `--check` for preparation checks only,
`--status` for a saved campaign, `--snapshot` for local weights, and `--name`
for an independent ablation. Agent model, effort, executable and budgets remain
CLI options; inference model identity belongs to the reviewed configuration.

## Prepare a target

1. Pin model revision and precision, hardware name and exact usable memory,
   workload, stopping/sampling rules, objective, gain/SLA rule and budget.
2. Prepare an isolated Python environment and a repository-local exact package
   lock (`name==version`, comments allowed). Select it with
   `ENGINETAILOR_PYTHON=/path/to/env/bin/python`. Conda environments work too.
   Alternatively the launcher uses `uv` with the configured Python version and
   lock in a content-addressed environment. Vendor wheel indexes, drivers,
   compilers and SDK selection are host preparation, not auto-detected policy.
3. Provide a complete pinned HF `snapshots/<revision>` directory, including
   weights and tokenizer. `--snapshot` selects it; otherwise the adapter uses
   the standard Hugging Face cache, including `HF_HOME`. The entry stays offline
   for weights. It does not search a particular user's Downloads directory.
   Schema2 may additionally pin `model.manifest_sha256`. In that case the
   supplied directory can have any name; every consumed checkpoint asset must
   match the reviewed content identity.
4. Supply real Chinese/English questions, a reviewed ecosystem intake, a working
   original path, protected numerical gate and negative control, benchmark and
   profiler. The OBJECTIVE pins their commands and acceptance rules; TASK
   compilation and independent verification remain the acceptance authority.
5. Commit the reviewed files on `main`, run `--check`, then launch without it.
   The check does not execute a full-model gate or establish agent-model access.
   Original answers are generated once per campaign, never supplied in `base`.

## Schema 2

The [Mac config](../../targets/qwen3-06b-m4-bf16/optimization-v2.json) is a complete
example. Top-level model, hardware, workload, objective, environment lock and
budgets describe the fixed experiment. `workload` is adapter-owned: the generic
loader does not impose batch one or text-generation dimensions on every model.

| `experiment` field | Meaning |
|---|---|
| `adapter` | Reviewed module name under `orchestrate.experiment_adapters` |
| `python` | Python version for provisioning and preflight |
| `source.kind`, `source.ref` | `base` uses the substrate lifecycle; `existing` pins a trusted source ref. Both resolve to an immutable commit before init |
| `resources.mode` | `lock` for a serialized local accelerator; `broker` for broker-owned allocation |
| `resources.queue_timeout`, `run_timeout` | Bounded admission and execution for launch-time device work; worker budgets remain in TASK |
| `semantic.suite` | Experiment input file; changed bytes invalidate resume |
| `semantic.baseline_variant`, `candidate_variant` | Adapter-supported original and optimized execution selections |
| `intake` | Reviewed generic ecosystem intake registered at initialization |
| `require_vendor_closure` | Explicit target dependency-closure requirement |

The configuration, objective, dependency lock, suite, intake and adapter source
are hashed in `reproduction-source.json`. Resume rejects changed facts. Use a
new campaign for changed model, workload, suite, adapter or agent settings;
never overwrite a frozen original corpus. Source ref selection must obey the
existing lifecycle; choosing `base` does not insert excluded target code into it.

Budgets may also declare positive finite `worker_timeout_hours`, forwarded to
the Supervisor. `--continue-from <terminal-parent>` starts a new named round
from that parent's qualified promoted main commit when its reproduction facts
match. It cannot resume an unpromoted candidate. See the complete
[Qwen SM103 path](QWEN3-SM103.md).

## NVIDIA hosts

Copy [qwen3-cuda.example.json](qwen3-cuda.example.json) into your target folder.
It deliberately has unfilled hardware and target-file fields: review them on
the destination host before launch. Prepare the host's CUDA environment and
exact lock rather than copying the Mac lock. Use an admitted device probe to
record `torch.cuda.get_device_properties(0).name` and `.total_memory` exactly.

Configure the existing broker connection on that host:

```bash
export ENGINETAILOR_GPU_RUN=/absolute/path/to/gpu-run
export ENGINETAILOR_BROKER_SOCKET=/absolute/path/to/broker.sock
export ENGINETAILOR_BROKER_OWNER=your-owner-id
export ENGINETAILOR_PYTHON=/absolute/path/to/cuda-env/bin/python
bash scripts/optimize.sh --config targets/my-cuda-target/experiment.json \
  --check --snapshot /absolute/path/to/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
```

Remove `--check` to launch after preparation. Device probes and original-answer
generation run inside bounded exclusive `gpu-run` jobs. Missing broker
configuration, a missing terminal receipt, or mismatched admitted hardware
fails preparation. Physical GPU selection belongs to the broker; config index
zero is a logical slot, not physical GPU zero. Worker/supervisor execution
continues through the repository's existing broker path.

The supplied `cuda_qwen3` adapter covers the existing Qwen3-4B BF16 `public`
semantic path at its pinned revision, one accelerator per worker. The CUDA
semantic suite currently requires max_new_tokens=160 and max_context=2048.
This change tests orchestration contracts on CPU; it does not claim a new
NVIDIA numerical gate pass or speedup. A complete target OBJECTIVE must select
the appropriate registered numerical gate using real-question trajectories.
Multi-GPU admission and other model/precision paths require their own reviewed
adaptation before use; the launcher rejects unsupported combinations.

## Add another architecture or model

Add a small reviewed module under `orchestrate/experiment_adapters/`, then point
the config at its module name. No edit to the generic launcher is needed for
adapter discovery. Implement `validate`, `preflight`, `resolve_model`, and
`semantic_runtime`; use `experiment_target.device_run` for launch-time device
work. Imports of device libraries should occur only in that adapter's selected
subprocess, so installing an unrelated platform is never required to read a config.

The adapter validates its actual support envelope. It must be paired with a
trusted semantic execution path in `orchestrate/semantic_compare.py`, numerical
gate registration, negative control and model loader. These remain separate
trusted infrastructure, not arbitrary shell commands in JSON. A new allocation
policy also requires explicit resource admission implementation; do not fall
back to an unmanaged device. This is a control-plane extension, not an engine
superclass or operator wrapper in the inference hot path.

Shared launch code is projected into `base`; target presets, question suites,
answers, device runtime implementations and hardware-specific adapters stay on
`main`. Bring up a new target through the existing campaign lifecycle when its
original path is not yet runnable. Only after that baseline exists can the
optimization loop freeze trustworthy originals and compare candidates.


## Source kind

Use `"source": {"kind": "existing", "ref": "main"}` for a new target: review
and commit the new family on `main`, and the campaign starts from it. Both
shipped targets do this. `"kind": "base"` together with
`--bootstrap-receipt` is an owner workflow for admitting a reviewed bring-up
into a campaign that was initialized from the substrate by hand. It has no
test coverage in this release and is not a supported starting point.
