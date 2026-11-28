# SGLang-style end-to-end optimization

This document defines the owner-reviewed path for optimizing a model through
an external serving runtime such as SGLang. The adapter infrastructure is a control
plane and evidence boundary. It does **not** claim that a particular model is
already optimized, and it does not make a discovered library a default.

The implementation lives in:

- `orchestrate/ecosystem_snapshot.py`: canonical, advisory discovery records;
- `orchestrate/optimization_intake.py`: runtime-neutral review and admission;
- `orchestrate/sglang_e2e_contract.py`: target, repository, import, DSO, command,
  and workload contracts plus a read-only preflight; and
- `orchestrate/sglang_e2e_runner.py`: baseline/candidate server lifecycle,
  correctness gate, negative control, repeated E2E benchmark, and receipt.

## Lifecycle

```text
pin model + hardware + workload
              |
              v
broad ecosystem discovery --------> immutable EcosystemSnapshot
              |                     (advisory candidates only)
              v
stock SGLang baseline + profiling
              |
              v
hotspot-specific discovery --------> new immutable snapshot
              |
              v
generic compatibility/license/source review -> OptimizationIntake
              |
              v
isolated Git worktrees for SGLang + N dependency repositories
              |
              v
source/import/DSO preflight -> baseline server -> candidate server
              |                    |                 |
              |                    +-- trusted gate -+
              |                    +-- E2E samples --+
              |                                      +-- negative control
              v
canonical receipt -> WIN / STOP -> run evidence and reusable experience
```

The target is always the tuple `(model revision, weight identity, hardware,
precision, workload, service metric)`. A library name alone is not a target.
Model/runtime revisions are immutable Git commits; weights use a Git, SHA-256,
or manifest-SHA-256 identity; and the workload is `<id>@sha256:<digest>` so its
human label cannot silently outlive changed request-shape bytes.

## Retrieval is a generic pre-campaign policy

The complete runtime-neutral policy is defined in
[Generic ecosystem intake](ECOSYSTEM-INTAKE.md). SGLang uses that same policy;
it does not have a private search or admission flow. Searching begins only
after the target tuple is exact, because a generic project list cannot answer
whether a kernel is reachable for this model's operator, shape, dtype, CUDA
ABI, and request mix.

Use two immutable searches:

1. **Broad search before planning.** Search official runtime, kernel-library,
   kernel-DSL, communication, quantization, and model repositories. This avoids
   reimplementing a capability already present upstream.
2. **Focused search after the stock profile.** Search using the observed
   bottleneck, exact phase and shapes: for example, `SM100 FP8 grouped GEMM
   MoE M=... N=... K=...`, `MLA decode page size ...`, or `TP4 all-to-all small
   message`. This prevents a fast but irrelevant leaf kernel from consuming a
   campaign.

Do not block all work when the network is unavailable. Record
`coverage=offline`, continue with the pinned local baseline, and refresh the
snapshot before admitting a new third-party candidate. Never silently omit the
search.

Each snapshot records discovery facts:

- the complete discovery target and the exact queries;
- canonical repository and primary-evidence URLs;
- an immutable 40-hex source revision and SPDX license;
- claimed mechanisms/support, unresolved risks, and fit status.

The separate generic intake records the review timestamp and one disposition
for every candidate. Its timestamp must fall inside every included snapshot's
validity window. Historical manifests remain replayable, while a new trial
cannot pretend that an old search was current at admission time.

Discovery output stays in the knowledge/control plane. The E2E manifest may
pin only a validated optimization intake and reference candidates it admits;
the referenced role and revision must match. This is permission to measure,
not evidence of a win.

## What to search for

The search key should include all dimensions that can change reachability:

| dimension | examples |
|---|---|
| model mechanism | MHA, MLA, DSA, GDN, dense FFN, routed MoE, MTP |
| serving phase | prefill, first token, steady decode, mixed batch, PD/EP communication |
| exact shape | batch/active rows, sequence/page size, heads, head dimension, GEMM M/N/K, top-k |
| representation | BF16, FP8 scaling layout, MXFP8, NVFP4, KV-cache dtype/layout |
| hardware/toolchain | SM100 `sm100`, GPU count/topology, CUDA, compiler, PyTorch ABI |
| runtime | SGLang commit, `sgl-kernel`/FlashInfer versions, selected attention/MoE backend |
| service load | prompt/output lengths, concurrency, arrival rate, request count, SLA metric |

Rank a candidate by reachable share of E2E time, exact shape/hardware support,
correctness evidence, integration cost, source/build reproducibility, license,
maintenance, and fallback behavior. GitHub popularity and a project's own peak
TFLOPS number are not admission criteria.

## Current ecosystem map (refresh before each campaign)

This map is a search seed, not a static selection table:

| project | likely lane | mandatory local question |
|---|---|---|
| [SGLang / sgl-kernel](https://github.com/sgl-project/sglang) | scheduler, model path, AOT kernels, runtime-integrated JIT kernels | Which source tree and wheel/DSO did the server actually import, and which backend was selected? |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | FP8/FP4 dense and grouped GEMM/MoE on SM90/SM100 | Do the target M/N/K, scaling layout, epilogue, CUDA and CUTLASS revisions match? |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | attention, MLA, GEMM, MoE, sampling, communication and low precision | Is the exact feature implemented on the target compute capability, not merely the architecture family? |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA) | dense/sparse MLA and selected MHA kernels | Does its support-matrix mode, head dimension, KV format and prefill/decode phase match? |
| [ThunderKittens](https://github.com/HazyResearch/ThunderKittens) | bespoke fused kernels and megakernel research on Hopper/Blackwell | Is there a maintained kernel for this shape, or is a new per-kernel build/package and SGLang binding required? |
| [CUTLASS/CuTe](https://github.com/NVIDIA/cutlass) | low-level SM100 GEMM/attention building blocks and profilers | Is an existing higher-level backend already correct and faster at lower integration cost? |
| [Triton](https://github.com/triton-lang/triton) | rapid custom-op prototypes and shape specialization | Does generated code and launch overhead meet the E2E bar on the exact Blackwell shape? |

SGLang's current documentation says attention backend choice varies by model,
hardware, and use case and may be automatic. Its benchmark guide distinguishes
real online serving (`bench_serving`) from scheduler-free `bench_one_batch` and
recommends `bench_serving` by default. Therefore the final authority in this
workflow is a running server under the target load, not an operator microbench.

## Contract and repository topology

One manifest supports any number of repositories. Each repository pin declares:

- role and applicability (`baseline`, `candidate`, or `shared`);
- canonical Git worktree root;
- exact base and tested commits;
- exact committed files allowed to differ; and
- optional link to a candidate admitted by the generic optimization intake.

There must be exactly one baseline SGLang runtime worktree and one candidate
runtime worktree. If their commits differ, they must be separate worktrees.
The baseline must equal the target runtime revision, and the candidate's diff
base must be that same commit; this prevents an apparent A/B test between two
unrelated runtime histories.
Dependency repositories such as DeepGEMM, FlashMLA, or a custom kernel project
are additional pins, not unrecorded environment state.

Every runtime also pins:

- an absolute Python executable;
- direct server argv, working directory, non-secret environment, loopback
  health URL, and lifecycle timeouts;
- an assertion that `import sglang` resolves under the intended source root;
- optional version assertions and hashes for wheels, DSOs, build manifests, or
  generated kernel bundles.

This catches a common false experiment: editing one SGLang checkout while the
server imports another installed package. The preflight also requires every
Git worktree to be clean, HEAD to equal the pinned commit, and all committed
changes from base to candidate to stay inside the exact allowlist.

Commands never pass through a shell. Secrets are inherited by variable name,
not serialized. At runtime the runner injects `ENGINETAILOR_RUNTIME_VARIANT`,
`ENGINETAILOR_RUNTIME_BASE_URL`, and `ENGINETAILOR_RUNTIME_HEALTH_URL` for thin benchmark/gate
wrappers.

## E2E protocol

The benchmark command must print one JSON object as its final non-empty line.
The manifest names a numeric metric key and a Boolean correctness key, for
example:

```json
{"correct": true, "metrics": {"request_throughput": 41.7}}
```

The wrapper may invoke SGLang's official `bench_serving`, but it must pin the
dataset, prompt/output lengths, concurrency, arrival rate, number of prompts,
warmup policy, tokenizer, API, and chosen metric. For steady state, follow the
upstream guidance that the number of prompts be at least five times maximum
concurrency unless the target contract explicitly studies transients.

The runner performs:

1. content/source/import preflight;
2. baseline server readiness, trusted gate, and repeated E2E samples;
3. candidate server readiness, the same gate and samples;
4. a trusted negative control that must emit `CONTROL PASS`; and
5. a second source/import preflight, median comparison, win-bar verdict, and
   canonical receipt.

Server and command outputs are represented by hashes in the receipt. Diagnostic
tails are used only for an immediate failure and are not persisted in a
successful receipt.

```bash
# Canonicalize human-authored drafts to new immutable inputs first.
python -m orchestrate.ecosystem_snapshot ecosystem.draft.json \
  --canonical-output ecosystem.json
python -m orchestrate.optimization_intake intake.draft.json \
  --canonical-output optimization-intake.json
python -m orchestrate.sglang_e2e_runner validate target.draft.json \
  --canonical-output target.json

# Validate only (no server or GPU work).
python -m orchestrate.ecosystem_snapshot path/to/ecosystem.json \
  --sha256 <snapshot-sha256>
python -m orchestrate.optimization_intake path/to/optimization-intake.json \
  --sha256 <intake-sha256>
python -m orchestrate.sglang_e2e_runner validate path/to/target.json \
  --manifest-sha256 <manifest-sha256>

# Verify repositories, import roots and artifact hashes without launching.
python -m orchestrate.sglang_e2e_runner preflight path/to/target.json

# Run the owner-reviewed baseline/candidate E2E trial.
python -m orchestrate.sglang_e2e_runner run path/to/target.json \
  --receipt runs/<slug>/sglang-e2e-receipt.json
```

Run GPU commands under the repository's accelerator lease. A v1 receipt is one
paired trial; promotion still requires the target's normal repeat/noise policy,
raw evidence, and independent repository gate.

## Where the optimization usually belongs

Profile before choosing the repository to edit:

- scheduler, batching, prefix cache, CUDA graphs, overlap, model wiring, or
  backend routing: SGLang runtime worktree;
- a reusable SGLang AOT primitive: `sgl-kernel`;
- fast iteration on a runtime-local fused primitive: SGLang JIT kernel path;
- a library's existing attention/GEMM/MoE primitive: that pinned library;
- a missing reusable hardware primitive: CUTLASS/CuTe, Triton, or
  ThunderKittens candidate worktree plus a thin SGLang binding; and
- TP/DP/EP/PD communication dominance: communication/topology work, not another
  leaf GEMM rewrite.

An operator improvement whose maximum reachable E2E share is below the win bar
should be recorded as `skip_ceiling_below_bar`. A leaf win that fails the
serving metric is a useful STOP and may still yield a reusable recipe; it is
not an engine win.
