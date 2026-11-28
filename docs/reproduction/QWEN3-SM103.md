# Qwen3-4B on SM103: optimization through independent delivery

The prepared configuration is
`targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json`: one NVIDIA SM103
SXM6 AC, BF16, B1, PP4096/8192 and TG128, warmup2/repeats5. Real-answer
regression uses twelve Chinese/English questions, greedy non-thinking generation,
checkpoint EOS, 160 output tokens and context2048. These questions establish
regression coverage, not factual gold accuracy or long-context quality.

## Prepare once

Use Python3.12 and the preset's exact `requirements.lock`. CUDA drivers and
compiler installation are host preparation. Native SM103 SwiGLU uses the
delivered `native/swiglu/build.sh`; the SM103 research artifact was built with
CUDA13.3. Prepare compatible vendor packages and expose the CUDA tools in PATH.
Workers do not upgrade packages. The launcher may provision a fresh uv
environment, or you can select an already prepared interpreter.

The file pins direct requirements, including SGLang's measured
`flash-attn-4==4.0.0b15` prerequisite. Automatic preparation resolves and installs
their transitive dependencies; it is not a complete transitive package lock.
Hardware qualification records the resulting environment. An explicitly supplied
`ENGINETAILOR_PYTHON` is checked without reprovisioning it.

Set `ENGINETAILOR_PYTHON`, `ENGINETAILOR_GPU_RUN`,
`ENGINETAILOR_BROKER_SOCKET` and `ENGINETAILOR_BROKER_OWNER` for that host.
Codex must be authenticated and support the selected agent model/effort.
Set the host's proxy where required. Every CUDA stage uses the existing broker;
the launcher and CPU preparation do not own a physical device.

Weights stay offline. The preset pins both the HF revision and checkpoint
content manifest, so `--snapshot` can name an ordinary local directory.
Changed checkpoint bytes fail preparation regardless of the directory name.
Review/update the ecosystem intake when its source or fit review changes.

## Launch and continue

From a clean, reviewed main checkout:

```bash
bash scripts/optimize.sh --config targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json \
  --check --snapshot /path/to/Qwen3-4B
bash scripts/optimize.sh --config targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json \
  --name qwen-sm103-first --snapshot /path/to/Qwen3-4B \
  --model gpt-6.1-sol --effort xhigh
```

The default is twelve hours, twelve tasks and one worker, with a one-hour
Supervisor hard timeout per worker. `--worker-timeout-hours` overrides that
bound prospectively. `--status` reads saved state. Repeating the same command
resumes a live matching campaign; it does not reset its budget or originals.

A new round can start from a terminal parent's independently qualified,
promoted main source:

```bash
bash scripts/optimize.sh --config targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json \
  --name qwen-sm103-next --continue-from qwen-sm103-first \
  --snapshot /path/to/Qwen3-4B --model gpt-6.1-sol --effort xhigh
```

The parent must have a reproduction receipt matching the reviewed config,
model, environment, suite and adapter. Its source must be promoted and reachable
from main. An active parent, unpromoted candidate or orphan target cannot be
used by this command. New target facts require a separate reviewed experiment.
The new round freezes its own source-bound original answers.

## Deliver the qualified version

Reserve time for an exact-tip read-only final qualification. The manager authors
a schema3 spec with the reviewed Qwen runtime closure, native CUDA sources,
LICENSE/NOTICE and exact dependency lock. The CUDA delivery tools are
`orchestrate/target_qwen3.py` and `orchestrate/campaign/broker.py`; package
initializers must also be included. Declare `prepare`, `check` and `infer`
commands using the adapter. Gate/control/bench commands use the adapter with
`--variant=public`, which invokes the unchanged Qwen judges and full benchmark.
Pin `scope.required_native_swiglu=true` when the accepted source requires it.
The spec binds the actual checkpoint manifest and this experiment's frozen
original receipt; do not ship original answers in the target.

The prepared declaration is
`targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/target-spec.json`. It pins the
closure exercised by the independent SM103 rehearsal and excludes the unused
root dependency list. The publisher fills source and delivery provenance from
the actual promotion. The declaration requires the accepted source-bound native
SwiGLU implementation; stock main without that qualified source promotion does
not satisfy it. It does not certify a target or override final qualification.

Once that final task is independently green and archived:

```bash
python -m orchestrate.campaign.cli deliver-target --name qwen-sm103-first \
  --qualification-task final-check \
  --spec targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/target-spec.json \
  --snapshot /path/to/Qwen3-4B
```

This composes existing promote, publish and public-entry qualification tools.
Each failed stage leaves its evidence and blocks hardware qualification. Use
`qualify-target` to retry the same published commit after diagnosing a failed
hardware check. Changed answers require a complete hash-bound semantic review.
Source promotion requires a terminal campaign and exact archived qualification;
a budget-stopped campaign keeps `stopped_incomplete` and unresolved directions.
Delivering this version does not claim that optimization search is exhausted.

## Use the independent target

The generated target README owns its installation and support scope. In that
checkout, with pinned dependencies and local weights:

```bash
python run.py prepare
python run.py check --snapshot /path/to/Qwen3-4B
python run.py infer --snapshot /path/to/Qwen3-4B --prompt 'Explain the KV cache.'
python run.py bench --snapshot /path/to/Qwen3-4B
python run.py status
```

`prepare` is CPU-only. It builds required source-bound accelerators in the user
cache, never inside the immutable source. `check` rejects missing required
native acceleration; inference records actual native prepare calls when decode
executes. Experimental environment switches cannot change this published path.
No Codex login, campaign manager, tmux session or original source checkout is
needed for inference. The broker connection remains required on broker hosts.
Fetch the qualification note when cloning to see exact hardware status.
