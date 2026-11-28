# Exporting one verified target engine

See [the target engine architecture](ARCHITECTURE.md) for source ownership
and [the current source map](../enginetailor/models/README.md) for actual model scope.
Target-local source is an organization goal, not proof of export support.
The profiles implemented in `orchestrate/exporter/profiles.py` and qualification
of their complete dependency closure remain authoritative.

EngineTailor is allowed to grow: runs, recipes, rejected variants, campaigns, profilers,
and the reference oracle are the learning substrate. A deployment artifact is
not that substrate. The release exporter compiles one owner-selected
`(model, hardware, declared workload)` target into a hash-inventoried runtime
directory.

It never deletes files from the repository and never lets the Manager choose an
optimization direction by rule.

## Target compilation boundary

The intended release path is one-way:

```text
TargetSpec -> CapabilitySnapshot -> ExecutionPlan -> Exported Engine
```

- `TargetSpec` is the requested model, hardware, precision, workload identity,
  and service shape. Numeric SLA thresholds remain in the task/benchmark
  contract until they gain a typed target field.
- `CapabilitySnapshot` is the observed device and backend availability used
  during qualification. Runtime startup always probes the actual host; a
  supplied snapshot can assert equality but cannot replace that observation.
- `ExecutionPlan` is the deterministic, versioned runtime selection: model
  path, scheduler, memory/KV layout, kernels, precision policy, and service
  shape.
- `Exported Engine` is the plan-bound runtime/dependency closure plus model
  contract and qualification receipt.

This is distinct from an Agent's mutable `OptimizationPlan`. Candidate order,
unverified hypotheses, rejected directions, knowledge-retrieval policy, and
Manager state help produce a verified selection, but none belongs in the
deployment runtime.

The exporter has three strict, separately verified schemas:

- **Export schema V3** is the current Qwen3 plan-bound Capsule lane. It binds a
  versioned Runtime ABI across the spec, receipt, portable contract, engine
  config, manifest, runtime source closure, and generated launcher. Startup
  fails closed unless the host has the same ABI major and at least the required
  minor version. It also requires canonical `ExecutionPlan` JSON and all V2
  bindings below.
- **Export schema V2** is the historical Qwen3 plan-bound lane. It requires canonical
  `ExecutionPlan` JSON, binds both its semantic plan hash and complete-file
  SHA-256 into the specification, qualification receipt, portable contract,
  manifest, bundle identity, and generated launcher, and starts the server
  through `Engine.from_plan`. It remains readable and reproducible, but new
  CLI-created plan-bound exports use V3.
- **Export schema V1** remains the compatibility lane for existing artifacts
  and Llama export. It freezes the historical environment contract and keeps
  the effective source closure resolved for the pinned commit. Current runtime
  sources enter
  `Engine.from_runtime_environment`; source commits that predate that named
  constructor fall back to their historical `Engine(...)` call. V2 fields are
  not accepted as optional V1 additions.

All schemas retain a strict reader. A V1/V2 artifact is never silently
reinterpreted as V3, and a V2/V3 artifact without its exact plan sidecar is
invalid. Typed plan objects also reject unknown fields, so an Agent API caller
cannot silently lose a misspelled or newer policy before hashing. The runtime
source closure includes `enginetailor/engine_plan.py` plus only the selected family
policy (`plan_qwen3.py` or `plan_llama.py`). For schema V1 only, a pinned source
commit that predates those three files retains its historical closure; the
profile resolver may omit only those known-absent plan files. Every other
missing source remains an error, and schemas V2/V3 never perform this downgrade.
V3 additionally includes the public `enginetailor.runtime` ABI/contract modules in its
qualified source closure.

## Trust model

An archived `RESULT.md` is a report from a worker. It is useful history, but it
does not prove that a later `main` commit still has the same code. Export uses
two related records:

1. `export.toml` fixes the final source commit, strict task contract, runtime
   profile, exact GPU/CUDA identity, service shape, weights policy, and runtime
   selection. In V2/V3 that selection is the bound plan; in V1 it is the frozen
   compatibility environment.
2. `receipt.json` records one qualification of that exact commit, task,
   environment, model-file inventory, and dependency closure. Qualification
   runs contract verification, the oracle guard, source smoke, faithful gate,
   negative control, the task's exact benchmark command and repeats, OpenAI
   engine startup/API smoke, and hardware checks.

The authoritative release operation is `build --model-dir ...`. It creates a
private receipt, consumes it in the same temporary transaction, builds and
import-verifies the bundle, then atomically publishes the output. It does
**not** consume the long-lived receipt produced by the standalone `qualify`
command. That standalone command is only a preflight for inspecting failures
and logs before paying the full build cost.

Receipts and `MANIFEST.sha256` are currently unsigned. They provide binding and
tamper detection inside this local build workflow, not third-party
cryptographic provenance. Signing is future work.

V2/V3 qualification rejects disagreement among the `TargetSpec`, observed
capabilities, task contract, runtime profile, source closure, and
`ExecutionPlan`. Plan validation compares normalized hardware identity with a
recorded device name and, when the target explicitly names an `sm_*`, compares
that with recorded compute capability. Plan-bound export additionally binds device
name, compute capability, and CUDA runtime exactly to the export target. The
faithful gate, negative control, and benchmark run under the plan's exact,
checked compatibility projection; the API smoke reparses the canonical
sidecar, asserts the receipt-bound expected plan hash, constructs
`Engine.from_plan`, and performs a real one-token generation before checking
the OpenAI routes. This explicitly tests the typed engine path while the older
gate/benchmark entrypoints are migrated.

The current exporter boundary is intentionally conservative:

- source commit must be reachable from local `main`;
- source task must use the current strict `task_contract_version: 2` contract
  (historical strict v1 archives remain readable) and retain its archived
  `.task-base`;
- GPU name, compute capability, and the CUDA version used by the PyTorch build
  must match the explicit target;
- weights are external; config/tokenizer/shards must be regular non-symlink
  files and every byte is hashed;
- selected runtime source is read from Git objects, never from the current
  dirty worktree;
- existing output directories are never overwritten;
- failures publish no partial artifact.

## 1. Create the target contract

Choose the archived strict task that defines the target. `--from-run` provides
the target and gate contract; it is not treated as release verification.

```bash
python -m orchestrate.export_engine init \
  --name qwen3-4b-sm100-c16 \
  --from-run runs/<strict-versioned-run> \
  --source-ref main \
  --profile qwen3-bf16-c16 \
  --execution-plan deploy/qwen3-4b-sm100-c16.plan.json \
  --gpu-name "NVIDIA SM100" \
  --compute-capability 10.0 \
  --cuda-version 13.0 \
  --capacity 16 \
  --max-len 2048 \
  --output deploy/qwen3-4b-sm100-c16.toml
```

The canonical plan is produced by the target compiler
(`compile_execution_plan(TargetSpec, CapabilitySnapshot, ...)`) after the
owner-selected choices pass their gates. `init --execution-plan` emits export
schema V3 and makes the plan's legacy-option projection authoritative;
conflicting `--env` values are rejected. Omitting it emits strict V1.

For Llama use `--profile llama` with a canonical Llama `--execution-plan`. Model,
hardware, workload, and precision come from the strict archived task and cannot
be relabelled at export time. The three hardware flags are deliberately
explicit: use the exact values reported by the target PyTorch/CUDA environment,
not a marketing-family approximation. V3 additionally requires the plan's
captured device name, compute capability, and CUDA runtime attributes to match
those values exactly.

`qwen3-bf16-c16` is deliberately a fixed target, not a generic Qwen switch.
Initialization accepts only Qwen3-4B, NVIDIA SM100/sm_100, CUDA 13.x, BF16,
capacity 16, and max length 2048. It freezes the accepted batched-prefill,
bounded-ratio pad-bucket (2.0), distinct-row, and BF16 source-fused settings.
Use the generic `qwen3` profile when retaining the broader SGLang dependency
closure is intentional.

Review the exact file plan without writing an artifact:

```bash
python -m orchestrate.export_engine plan \
  --spec deploy/qwen3-4b-sm100-c16.toml
```

## 2. Optional preflight qualification

Qualification must run in the target environment, with the real weights and
target GPU. The exporter first requires its own control-plane files to be
committed and clean.

```bash
python -m orchestrate.export_engine qualify \
  --spec deploy/qwen3-4b-sm100-c16.toml \
  --model-dir /models/Qwen3-4B \
  --timeout-seconds 3600
```

This step is optional; `build` will perform the same qualification again. The
command creates the preflight receipt path declared in the spec, normally:

```text
deploy/receipts/qwen3-4b-sm100-c16/
├── receipt.json
├── execution-plan.json         # V2/V3: exact canonical plan qualified below
├── logs/
│   ├── guard.log
│   ├── smoke.log
│   ├── faithful-gate.log
│   ├── negative-control.log
│   ├── benchmark.log
│   ├── api-smoke.log
│   └── hardware.log
└── assets/
    └── vendor/
        ├── deep_gemm_enginetailor/       # when source-fused SwiGLU is enabled
        └── sgl_jit/              # narrow Qwen JIT sources/headers + license
```

If source-fused DeepGEMM SwiGLU is active, qualification must materialize its
derived vendor package in the clean detached worktree. Otherwise qualification
fails instead of silently publishing a runtime that falls back to a slower
path.

The minimal Qwen profile does not install the SGLang serving framework.
Qualification extracts and hashes only the four JIT CUDA sources the engine
calls, the shared `sgl_kernel` headers, and SGLang's Apache license. The local
adapter compiles those unchanged sources through TVM-FFI, preserving the
qualified kernel math while removing SGLang's general scheduler/server
dependency graph from the deployment lock.

API smoke constructs the real `Engine` with the exported model directory,
`capacity`, and `max_len`, then builds the OpenAI-compatible application and
checks its required routes. This proves that the declared shape reaches engine
startup on the target GPU and establishes an OOM floor. It is not an HTTP load
test and does not prove workload latency or throughput.

The benchmark check runs the compiled task contract's exact argv and
environment for its declared repeat count, requiring exit status zero each
time. Both export schemas currently record the raw outputs but do not parse the
primary metric or prove that a numeric SLA was met. Review the benchmark log
separately before making an SLA claim.

## 3. Authoritative build and verification

```bash
python -m orchestrate.export_engine build \
  --spec deploy/qwen3-4b-sm100-c16.toml \
  --model-dir /models/Qwen3-4B \
  --timeout-seconds 3600 \
  --output dist/qwen3-4b-sm100-c16

python -m orchestrate.export_engine verify \
  dist/qwen3-4b-sm100-c16

# In the actual runtime environment, also prove imports resolve only in bundle:
python -m orchestrate.export_engine verify \
  dist/qwen3-4b-sm100-c16 --import-check

python -m orchestrate.export_engine inspect \
  dist/qwen3-4b-sm100-c16
```

There is no requirement to run standalone `qualify` first. `build` always
reruns qualification with the supplied model directory and target GPU, embeds
that transaction's receipt and logs, verifies the pruned runtime imports, and
publishes only after all stages pass.

The output is independent of `runs/`, `recipes/`, `campaigns/`, `orchestrate/`,
tests, profilers, and gates:

```text
dist/<target>/
├── runtime/
│   ├── enginetailor/                   # selected model/runtime/backends/kernels only
│   └── vendor/                 # qualified derived runtime assets, if needed
├── config/
│   ├── engine.json
│   ├── execution-plan.json     # V2/V3 only
│   ├── model-files.json
│   └── profile.json
├── locks/requirements-runtime.txt
├── verification/
│   ├── receipt.json
│   ├── task-contract.json
│   └── logs/
├── engine.py
├── export-contract.json
├── manifest.json
├── MANIFEST.sha256
├── Dockerfile
└── README.md
```

That exclusion also applies to an Experience Database. It is a control-plane
logical index over `runs/`, `EXPERIENCE.md`, `Op.variants`, and `recipes/`;
export consumes only the owner-selected, verified result. It does not ship the
index, rewrite its provenance, or delete any of those learning artifacts.

Every file except the self-referential manifest pair is recorded by relative
path, size, role, and SHA-256 in `manifest.json`. Verification rejects missing,
changed, additional, symlinked, or development-plane files.

The embedded `export-contract.json` is a portable semantic contract. It retains
the selected Git commit, evidence hashes, target, service, runtime, and weights
semantics while omitting local repository, archived-run, and receipt paths.
For V2/V3 it also carries the semantic plan hash and plan-file SHA-256; the local
source path is deliberately omitted. The same values are cross-checked against
the receipt, engine configuration, manifest record, and inventoried sidecar.
The audit-oriented `verification/receipt.json` and raw logs are different:
their recorded argv/output can contain the qualification interpreter,
temporary worktree, model-directory, or repository paths. Review/redact that
evidence before distributing an artifact outside the trusted deployment
boundary if local path disclosure matters.

`config/profile.json` freezes the runtime profile descriptor used by this
artifact: source-file closure, required distributions, profile-specific
import-observed optional roots, source-SwiGLU conditional roots, advertised
capabilities, supported model types, gate modules, and faithful/control
markers. The external verifier reads and validates this embedded descriptor
instead of consulting the current main-repository profile registry. Adding
models, files, capabilities, or gates to that registry later therefore does
not invalidate an already-built artifact.

`requirements-runtime.txt` is an exact-version snapshot of the complete active
Python dependency closure seen during qualification, not just the five direct
runtime packages. Dependency extras are propagated recursively (for example,
the CUDA components selected by `cuda-toolkit[...]`). The manifest also records
optional backend packages that were absent, so startup rejects an environment
that silently gains or loses an import-selected fast path.

Optional roots are profile-specific. For example, the Llama artifact does not
inherit Qwen's `sglang`/`sglang-kernel` Python closure merely because
qualification happened inside an SGLang environment.

The CUDA 13 CuTe overlay
(`nvidia-cutlass-dsl-libs-cu13`) is an explicit observed root for both current
SM100 profiles. If it was active during qualification, the clean deployment
must install the identical overlay instead of silently retaining only the base
wheel.

DeepGEMM/CUDA build roots are added to the active closure only when source
SwiGLU is selected: from the typed model-plan field in V2/V3 and from
`ENGINETAILOR_BP_SRC_SWIGLU` in V1. When selected, all of them must be installed and
pinned.

V2/V3 currently fail closed when a plan selects an unmaterialized native/AOT
shared object, external JIT source root, or native-SwiGLU backend. Those
selectors cannot be made portable merely by preserving a host path; a future
asset lane must copy, inventory, qualify, and relocate the selected bytes
before they can be exported.

This export is not yet a byte-reproducible supply-chain release. The platform
now has canonical wheelhouse hash-lock and signed Capsule/manifest/receipt/OCI
statement contracts, and the Runtime Host can enforce them before engine
construction. The exporter can atomically materialize the verified dependency
lock into a strict wheel-only directory from an explicit credential-free HTTPS
index. The `publish-capsule` lane then builds an offline wheel-backed image from
a digest-pinned base, requests SBOM and maximal provenance, pushes it, reads the
    builder-emitted digest, and binds that digest plus release provenance into the
signed envelope. Push retries are explicit and bounded; after success the lane
queries the registry for the pushed manifest digest and refuses to sign if it
is unavailable, malformed, or differs from build metadata. A controlled-
registry live gate now covers authenticated TLS publication, a confirmed
transient transport failure, bounded retry, post-push Registry digest lookup,
and signed-statement verification. This qualifies the release transport
mechanism; each real model image still requires its own target qualification.

## Runtime commands

Inside the artifact:

```bash
python engine.py doctor --model-dir /models/Qwen3-4B
python engine.py doctor --quick --model-dir /models/Qwen3-4B
python engine.py serve --model-dir /models/Qwen3-4B --host 0.0.0.0 --port 8000
python engine.py generate "Hello" --model-dir /models/Qwen3-4B
python engine.py inspect-manifest
```

`doctor` hashes every model file by default. `doctor --quick` checks the exact
file inventory and sizes only. `serve` and `generate` always perform the full
SHA-256 check before loading the model. Mount the external model directory
read-only in deployment so its bytes cannot change between verification and
model loading.

Every full runtime startup verifies:

- bundle inventory, manifest hashes, and frozen configuration;
- Python version, implementation, cache tag/SOABI, OS, machine architecture,
  and libc identity;
- the recorded dependency closure, including both required presence/version
  and recorded optional absence;
- GPU name, compute capability, CUDA availability, and the PyTorch CUDA build
  version;
- the exact `config.json`, `tokenizer.json`, and `*.safetensors` inventory,
  sizes, and SHA-256 digests.

The V3 launcher first verifies its Runtime ABI, parses
`config/execution-plan.json`, clears
all allow-listed `ENGINETAILOR_*` and `ENGINETAILOR_*` runtime selectors, projects exactly the
plan's residual compatibility options, and calls `Engine.from_plan`. Startup
then binds the remaining cached backend flags and qualified JIT source root,
and preflights the selected shape-specific JIT modules; request entrypoints
consume immutable plan/bound state and do not rescan the environment. The V1
launcher retains its historical behavior: it clears
ambient `ENGINETAILOR_*` selectors, reapplies the frozen environment from
`config/engine.json`, and uses the named legacy constructor when the selected
source commit provides it, otherwise its historical direct constructor.

Offline bundle verification also binds `engine.py` itself to one reviewed
schema launcher. Replacing the launcher and recomputing the outer file hashes
is rejected. Qualification `-c` scripts are parsed as the exact generated
top-level program, so a comment or dead `if False` branch cannot impersonate
the plan-bound lane. For plan-aware exports, executable runtime selector literals
must also belong to the plan allowlist or the explicit deployment-input
allowlist.

Host, port, and external model mount remain deployment inputs. Writable
compiler/JIT caches for Torch, Triton, CUDA, FlashInfer, TVM-FFI, and SGLang are
rooted outside the immutable bundle under `ENGINETAILOR_CACHE_DIR` (default
`/tmp/enginetailor-cache`).

The residual environment in V2/V3 is only a compatibility projection for
backend-local seams that do not yet accept typed bindings. It is not a second
planner. Plan-on optional backends fail closed when their concrete wrapper or
model shape is unavailable. DeepGEMM FP8 and source-SwiGLU have independent
feature markers; the FP8 marker covers the exact quantizer, weight converter,
GEMM, and scale-packer closure required by the selected fused path.
Source-SwiGLU's minimum token count and allowed shape fallback are serialized
as portfolio policy. Once a backend accepts typed plan data directly, its
projection can disappear without changing plan or target semantics.

The shipped HTTP protocol is the actual current enginetailor subset:

- `GET /health`
- `GET /v1/models`
- `POST /v1/completions`
- `POST /v1/chat/completions`
- SSE streaming
- greedy decoding (`temperature=0`)

It is not yet the complete OpenAI Responses/Tools API. Authentication, rate
limits, bounded queues, cancellation, Prometheus metrics, and graceful draining
remain service-hardening work rather than claims made by this artifact.

## Seal and verify an Engine Capsule

Export V3 is the verified payload format. Seal it once to create the immutable
deployment unit consumed by the Runtime Host:

```bash
python -m orchestrate.export_engine seal-capsule \
  --bundle dist/qwen3-4b-sm100-c16 \
  --output dist/capsules/qwen3-4b-sm100-c16

python -m orchestrate.export_engine verify-capsule \
  dist/capsules/qwen3-4b-sm100-c16
```

The sealed directory has only a canonical `capsule.json` descriptor and the
complete verified bundle under `payload/`. Verification rechecks the payload's
manifest, receipt, Runtime ABI, target, and plan, then derives the expected
descriptor again. Editing the descriptor or payload and merely recomputing an
outer hash is therefore insufficient to relabel a Capsule.

Materialize the exact release wheelhouse from the verified dependency lock. The
operation uses isolated pip configuration, disables dependency re-resolution,
accepts only binary wheels, and publishes the directory atomically:

```bash
python -m orchestrate.export_engine materialize-wheelhouse \
  dist/capsules/qwen3-4b-sm100-c16 \
  --index-url https://packages.example/simple \
  --output dist/wheelhouse
```

Build, push, and sign in one operation so a caller cannot substitute a digest.
The base image must be digest-pinned; the destination image remains the push
reference whose emitted digest is captured from build metadata:

```bash
python -m orchestrate.export_engine publish-capsule \
  dist/capsules/qwen3-4b-sm100-c16 \
  --wheelhouse dist/wheelhouse \
  --index-url https://packages.example/simple \
  --base-image registry.example/cuda@sha256:<64-hex-digest> \
  --image registry.example/enginetailor/qwen3-4b:release \
  --builder-executable /usr/bin/docker \
  --max-push-attempts 2 \
  --key-id release-2026 \
  --private-key keys/release-private.pem \
  --output dist/qwen3-4b-sm100-c16.supply-chain.json
```

The lower-level manual signing command remains available for an independently
managed OCI builder. Its OCI argument must be the digest from that builder,
never a tag:

```bash
python -m orchestrate.export_engine sign-capsule \
  dist/capsules/qwen3-4b-sm100-c16 \
  --wheelhouse dist/wheelhouse \
  --oci-digest sha256:<64-hex-digest> \
  --key-id release-2026 \
  --private-key keys/release-private.pem \
  --output dist/qwen3-4b-sm100-c16.supply-chain.json

python -m orchestrate.export_engine verify-capsule-supply-chain \
  dist/capsules/qwen3-4b-sm100-c16 \
  --statement dist/qwen3-4b-sm100-c16.supply-chain.json \
  --wheelhouse dist/wheelhouse \
  --trusted-key release-2026=keys/release-public.pem
```

The V2 signed statement transitively binds the verified manifest and
qualification receipt through `CapsuleDescriptor`, every wheel
filename/size/SHA-256, the reviewed package index, digest-pinned base image,
destination image reference, OCI platform, and the digest emitted by the push.
Verification rejects an untrusted key, altered Capsule,
non-canonical statement, changed wheel set, or changed wheel bytes.

An external plugin remains a separate signed release input. Its canonical
`PluginPackageManifest` binds the complete wheelhouse dependency lock and
identifies its own wheel inside that lock. After producing the manifest through
the public SDK, sign it atomically and explicitly discover its entrypoints:

```bash
python -m orchestrate.export_engine sign-plugin-package \
  dist/my-plugin.manifest.json \
  --key-id plugin-publisher-2026 \
  --private-key keys/plugin-private.pem \
  --output dist/my-plugin.signed.json

python -m orchestrate.export_engine discover-plugin-package \
  --statement dist/my-plugin.signed.json \
  --wheelhouse dist/wheelhouse \
  --trusted-key plugin-publisher-2026=keys/plugin-public.pem
```

The discovery command intentionally imports trusted plugin code. Run it only
during single-threaded Host startup, then apply the SDK conformance helper and
explicit registration for each returned identity. It never scans ambient
Python entry points and rejects untrusted signatures, SDK/ABI mismatch,
distribution/version drift, dependency-lock drift, startup `.pth` execution,
installed-code drift, and bootstrap modules owned by another distribution.
This command establishes plugin identity before conformance; the signed
Capsule/OCI image remains authoritative for the installed dependency closure.

## Why export does not delete core functions

Current model files still contain oracle and variant portfolios, and runtime
primitives still import the op harness. Dynamic imports, optional packages, JIT
CUDA sources, and derived DeepGEMM assets make AST-only deletion unsafe.

All schemas therefore minimize at the module/asset level and preserve the
exact qualified bits. A later specialization pass can split runtime primitives
from the harness and generate one backend-only model implementation; that pass
must still produce and pass a new receipt. Export never deletes the reference
oracle, variants, gates, recipes, runs, or experience ledger from the learning
substrate.

## Future release hardening

Llama construction is now plan-aware; the next target-coverage boundary is its
plan-bound V3 export profile and qualification lane. The next asset boundary is
materialization and relocation of selected
native/AOT shared objects and external JIT sources. Neither should weaken the
strict V1/V2 readers or make plan-bound selectors optional.

Deterministic fault gates cover bounded retry exhaustion, authentication-style
push failure, malformed build metadata, failed/malformed registry inspection,
digest disagreement, and the invariant that no statement is published on any
of those paths. `tests/test_registry_live.py`, enabled explicitly with
`ENGINETAILOR_RUN_REGISTRY_LIVE=1`, adds an ephemeral Registry 3, self-signed TLS,
bcrypt authentication, isolated credentials/builder/network, a confirmed
temporary connection failure, bounded recovery, authenticated Registry HEAD,
and final signature verification. The test uses a synthetic transport Capsule
and therefore does not make a model SLA or runtime-image claim. Benchmark
result parsing can next promote the current exact-command/exit-zero evidence
into an explicit machine-checked SLA assertion.
