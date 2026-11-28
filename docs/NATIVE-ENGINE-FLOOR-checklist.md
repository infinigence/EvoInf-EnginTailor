# Native Engine Floor — Qwen3-4B / SM100

This is the mandatory campaign order for turning one verified enginetailor target into
a native, AOT-compiled deployment engine.  It complements the optimization
floor: performance still matters, but dependency removal is accepted only when
the exact Qwen gate and target workload remain green.

The development substrate may keep Python, PyTorch, recipes, profilers, and
third-party source trees.  The produced runtime must converge toward a fixed
Qwen3-4B/SM100 artifact whose hot path depends only on the NVIDIA driver and
its own AOT-compiled kernels.

## Global invariants

- The reference oracle, gate, harness, and benchmark semantics are sacred.
- Source reuse comes before reimplementation.  Open-source kernels may be
  extracted or adapted only with commit/hash provenance and license retention.
- Build-time dependencies and deployment-time dependencies are separate
  inventories.  Removing a package from the lock without proving isolated
  execution is not progress.
- Every removal has a rollback seam and must pass `python -m enginetailor.models.qwen3.gate 128`
  plus its negative control.
- A performance regression greater than 1% on the fixed c16/BF16 target blocks
  default-on adoption unless the owner has explicitly traded speed for size.
- Do not replace several verified kernels at once.  Migrate one operator
  family, measure, gate, then continue.
- Preserve rejected variants and record transferable mechanisms in recipes.

## Phase 0 — Correctness baseline and executable closure

State name: `correctness_baseline`.

Exit criteria:

1. Pin Qwen3-4B, SM100/sm_100, CUDA 13, BF16, capacity 16, max length 2048.
2. Record gate/control and exact c16 benchmark baselines.
3. Produce a machine-readable reachability inventory:
   Python modules, distributions, shared libraries, JIT sources, generated
   cubins, kernels launched, weight layouts, writable caches, and licenses.
4. Separate the inventory into build-only, startup-only, and steady-state
   runtime dependencies.
5. Name the first removable dependency with measured bytes and an executable
   replacement seam.

The first task should be measurement/tooling, not a speculative rewrite.

## Phase 1 — AOT path bring-up

State name: `path_bringup`.

Move the four current SGL JIT operations to build-time compilation:
fused add-RMSNorm, q/k norm, RoPE+KV store, and KV store.  Bundle sm_100
cubin/shared objects with source hashes and licenses.

Exit criteria:

- no TVM-FFI, Ninja, NVCC, or CUDA Toolkit is needed at deployment startup;
- a clean runtime with JIT/compiler tools blocked starts and serves;
- tensor-level comparison is byte-identical to the accepted JIT kernels;
- gate/control and c16 performance guardrails pass.

## Phase 2 — Native decode closure

State name: `tpot`.

Create the smallest native decode operator table for the fixed model:
embedding, merged projections, RMSNorm/add-RMSNorm, q/k norm+RoPE+KV write,
decode attention, SwiGLU, residuals, LM head, and greedy sampling.

Prefer compiling the exact accepted open-source implementation for sm_100.
Remove general dispatch, unused dtypes, unused architectures, and unused
operator families only after a kernel-by-kernel oracle comparison.

Exit criteria:

- one native decode step can run without importing PyTorch, FlashInfer Python,
  SGLang, or Triton;
- teacher-forced top-1 remains at least 98%;
- B=1 and B=16 decode performance stay within the fixed guardrail;
- dependency bytes before and after are measured from an isolated rootfs.

## Phase 3 — Native prefill closure

State name: `ttft`.

Migrate the fixed BF16 prefill path: packed/merged GEMMs, causal attention,
source-fused SwiGLU, fused residual norms, QK/RoPE/KV store, and last-token
logits.  Keep fixed-shape specializations explicit.

Exit criteria:

- B=1 and padded B=16 prefill run through the native operator table;
- real-token KV values and first-token decisions pass the existing oracle;
- PP@4k/8k and B16 target regress no more than 1%;
- runtime compilation is absent.

## Phase 4 — Native c16 serving runtime

State name: `batched`.

Implement a small C++ runtime with a preallocated memory arena, KV cache,
capacity-16 slot scheduler, CUDA Graph replay, FIFO bounded-ratio pad bucket,
streaming token output, and explicit health counters.

Keep HTTP out of the execution core.  The core exposes a narrow C ABI or local
library interface; an API shell consumes it.

Exit criteria:

- exact VibeSys/OpenAI c16 workload and accuracy checker pass;
- no per-request GPU allocation on the hot path;
- throughput is at least 99% of the accepted enginetailor target;
- process RSS, startup time, and artifact bytes are recorded.

## Phase 5 — Native weight and tokenizer format

State name: `quant`.

This phase is about representation, not an authorization to change precision.
Pack the already accepted BF16 weights into execution layout at export time:
merged QKV, merged gate/up, transposes, alignment, metadata, tokenizer, and
integrity hashes.  Any lower precision remains a separate gated experiment.

Exit criteria:

- runtime performs no Hugging Face/safetensors graph construction;
- model files can be mmap/read directly into the native layout;
- tokenizer behavior matches the accepted Qwen chat template;
- weight conversion is reproducible and independently hash-verifiable.

## Phase 6 — Driver-only artifact and OpenAI shell

State name: `saturation`.

Produce the final boundary:

```text
engine/
  bin/enginetailor-qwen3-sm100
  bin/enginetailor-openai-server
  lib/libenginetailor_qwen3_sm100.so
  model/model.pack
  model/tokenizer.bin
  manifest.json
  licenses/
```

Exit criteria:

- deployment environment has no Python packages;
- runtime requires only glibc/system libraries and a compatible NVIDIA driver
  (`libcuda`), with all target kernels AOT compiled for sm_100;
- OpenAI-compatible health, models, completions, chat completions, and SSE
  streaming pass;
- full gate/control and c16 SLA pass;
- final engine bytes are reported separately from model-weight bytes;
- remaining external libraries are individually justified or the campaign
  records a measured stop.

## Campaign stop rules

- Stop after three consecutive correctly tested migrations miss their stated
  dependency/SLA bar.
- Stop a phase when its remaining removable footprint is below 5% of the
  current non-weight artifact or no verified replacement seam exists.
- A report or design document alone is not a native-engine WIN.  Tooling can be
  an `ENABLE` only when it makes the next removal executable and is gate-safe.
- Never claim “driver-only” from a package lock.  Prove it in an isolated
  environment with imports, JIT tools, and undeclared shared libraries blocked.
