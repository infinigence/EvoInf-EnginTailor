---
id:          closure-inventory-reachability-probe
op:          e2e.pipeline
technique:   dependency-closure-inventory
bottleneck:  deploy-footprint
hardware:    sm_100 (SM100)
regime:      any fixed (model,hardware,workload) native-engine target; deployment-
             closure measurement, not a hot-path kernel
verdict:     WIN
effect:      turns a packaging closure into a build/startup/steady split and names
             one executable removal seam with measured recoverable bytes; the
             qwen3-bf16-c16 instance = runtime-JIT toolchain 373.2 MiB installed +
             1.9 MiB c16 cache out of 8.77 GiB non-weight (4.16%)
evidence:    gate 128 PASS unchanged (additive tool); runs/qwen3-sm100-ne-p0-closure-inventory
             (closure-inventory.json + RESULT.md)
source:      runs/qwen3-sm100-ne-p0-closure-inventory 2026-07-24 (Phase-0 floor)
date:        2026-07-24
model-scope: any
preconditions: a release exporter with a closure resolver to reuse (numbers must
               match receipt.json); the hot path exercisable programmatically
               (boot+serve+decode+prefill); a POSIX /proc/self/maps; a CUDA
               profiler for kernel names
failure-modes: attributing a per-token cubin to build-only because it is loaded via
               the driver (cuModuleLoad), not dlopen — flashinfer-cubin shows as
               startup-only though its cubins run per token; classifying by import
               alone (miss the .so-mapped signal); profiling a CUDA-graph replay
               (shows one cudaGraphLaunch — profile the eager section for kernels)
---

## Mechanism — why it transfers

A native-engine phase must separate *what is installed* from *what actually runs*,
then name the first removable dependency with an executable next step. Three moves
make that reproducible and gate-safe on any fixed target:

1. **Reuse the exporter's closure, don't re-derive it.** Call the release
   qualifier's distribution resolver (`orchestrate/exporter/qualification.py:
   _distribution_versions` over `profile.required ∪ observed ∪ source_swiglu`) so
   the distribution SET is byte-for-byte the one `receipt.json` certifies. Add only
   new columns — installed bytes (sum of `distribution.files` stats), license
   (dist-info metadata), and class. Re-deriving the closure invites a number that
   disagrees with the release evidence.

2. **Trace reachability in a *clean child interpreter*, evidence over guess.** Spawn
   `python -m <tool> --probe-child`; a fresh process gives an uncontaminated
   `sys.modules` and `/proc/self/maps`. Snapshot modules at each phase
   (boot → `import serve` → one decode step → one padded-B16 prefill); read
   `/proc/self/maps` for the actually-mapped `.so`; capture kernels with the torch
   CUDA profiler over the **eager** section (a captured graph replay is opaque —
   one `cudaGraphLaunch`). This yields the import-phase, the mapped-`.so`, and the
   launched-kernel evidence that *place* each dependency.

3. **Classify by a deterministic evidence rule, then name the seam.**
   compile-toolchain-and-not-mapped → **build-only**; JIT loader → **startup-only**;
   `.so` mapped in the decode process → **steady-state**; imported at boot/serve
   only → **startup-only**; never touched → **unreached** (dead-weight candidate,
   flagged not claimed). The first removable seam is the group whose members are
   build-only/startup-only *and* have an already-scoped executable consumer.

## The canonical instance (qwen3-bf16-c16 → Phase 1)

The runtime-JIT toolchain (`apache-tvm-ffi` + `ninja` + CUDA `nvcc`/`nvvm`/
`tileiras`) is pulled into the deployment closure **only** to compile the four SGL
JIT ops at first decode via `sgl_jit_runtime.load_jit → tvm_ffi.cpp.load_inline`.
The probe proves their `.so` are not mapped at steady state (build-only), while
`libnvrtc`/`libnvjitlink` ARE mapped (torch/cuBLAS dlopen them) and are honestly
kept steady-state. Executable seam = Phase-1 AOT: compile the four ops for sm_100,
bundle cubin + source hash, load prebuilt by hash instead of `load_inline`; accept
when a runtime with `ninja`/`nvcc`/`tvm-ffi` blocked starts, serves, is
byte-identical, and holds the gate + 1% decode guardrail.

## Gotchas

- Driver-loaded cubins (`cuModuleLoad`) never appear in `/proc/self/maps` as `.so`;
  a data package of cubins (flashinfer-cubin) looks startup-only by the maps
  signal even though its kernels run per token. State the evidence, don't overclaim.
- "Removing from the lock without proving isolated execution is not progress"
  (floor invariant): the inventory *names* the seam; the removal + isolated-rootfs
  proof is the next phase's WIN, not this one.
- Keep it additive: no default-path edit means the gate/decode guardrail is
  before==after by construction — an ENABLE, not a latency claim.
