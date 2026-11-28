---
id:          isolated-block-harness-reveals-jit-subprocess-deps
op:          e2e.pipeline
technique:   isolation-harness
bottleneck:  deploy-footprint
hardware:    sm_100 (SM100)
regime:      both (decode + prefill), any batch — a startup/packaging proof, not a kernel change
verdict:     CONDITIONAL
effect:      an import+PATH+subprocess+dlopen block harness FALSIFIED a reachability-probe "373.2 MiB runtime-JIT toolchain removable after AOT" claim: the c16 runtime still shells nvcc/ninja and imports tvm_ffi at startup via flashinfer + a 5th un-AOT'd fused op; 0 bytes actually removable as-is
evidence:    four AOT ops run under full block (PASS); serve under full/build-only block FAILS at tvm_ffi/nvcc; gate PASS OFF+ON; runs/qwen3-sm100-ne-p1-isolated-removal
source:      runs/qwen3-sm100-ne-p1-isolated-removal
date:        2026-07-24
model-scope: any
preconditions: a deploy-footprint removal justified by a sys.modules + /proc/self/maps reachability probe; a co-resident header-JIT library (flashinfer / DeepGEMM / tvm-ffi) that MAY compile-or-load ops at runtime
failure-modes: reachability probe says "build-only" for nvcc/ninja/nvvm/tileiras because their .so are never MAPPED — but a JIT op invokes them as SUBPROCESSES (nvcc --version, ninja build) every startup; probe says apache-tvm-ffi "startup-only, bypassable after AOT" but the module is imported at boot and libtvm_ffi.so is MAPPED because the JIT lib's loader is tvm_ffi.load_module (used even for AOT modules); AOT-compiling YOUR ops does not remove a toolchain a DIFFERENT resident lib still needs
supersedes:
---

## Mechanism

A deploy-footprint removal that leans on a reachability probe (`sys.modules` +
`/proc/self/maps` snapshots, as in `closure-inventory-reachability-probe`) can
**over-count removable bytes**. The probe classifies a distribution by whether its
`.so` is *mapped* into the serving process. That misses two runtime-JIT patterns:

1. **Subprocess build tools.** A header-JIT op (flashinfer's non-AOT `JitSpec`,
   tvm-ffi `load_inline`) compiles at runtime by *shelling out*:
   `subprocess([nvcc, "--version"])` for cflags, then `ninja` for the build. `nvcc`,
   `ninja`, `nvvm`, `tileiras` are never mapped into the Python address space, so the
   probe calls them "build-only, removable" — but they are **invoked at every
   startup** (warm cache included: flashinfer's `build_and_load` re-runs
   `write_ninja()` unconditionally for non-AOT specs).
2. **tvm-ffi as the module loader.** flashinfer loads *every* compiled module
   (AOT or JIT) via `tvm_ffi.load_module` — so `import flashinfer` maps
   `libtvm_ffi.so`. The probe may still tag `apache-tvm-ffi` "startup-only,
   bypassable after AOT," but the mapped `.so` proves it is a hard runtime dep.

The only way to know the *true* startup dependency set is to **block it and boot**:
a `sitecustomize` `meta_path` finder (raise `ImportError` on `ninja`/`tvm_ffi`) +
PATH shadow of `nvcc`/`ninja` with failing stubs + a `subprocess.Popen`/
`ctypes.dlopen` **audit hook** (catches the absolute-path `nvcc` and `libtvm_ffi`
dlopen the PATH shadow misses). If the runtime serves, the bytes are genuinely
removable; if it fails *loudly*, you have named the real consumer.

## What it found here (Qwen3-4B / SM100 / c16)

- The four SGL JIT ops, AOT-compiled by T1, **do** run with the whole toolchain
  blocked (`tvm-ffi`+`ninja`+`nvcc`+`nvvm`+`tileiras`) — the AOT `.so` is torch-only.
- But the c16 runtime **does not start** under the block. Blockers, in order:
  flashinfer `silu_and_mul` (decode MLP) → `nvcc`; enginetailor's own **un-AOT'd**
  `fused_qknorm_rope_store` (batched prefill, a 5th SGL JIT op T1 didn't cover) →
  `tvm_ffi.cpp.load_inline`; flashinfer `rope` → `nvcc`; and fatally, `import
  flashinfer` (c16 attention) → `libtvm_ffi.so`. Attention has no fast
  non-flashinfer path (torch SDPA blows decode≤1%).
- Net: **0 of the "373.2 MiB removable" is actually removable** for this runtime
  until *every* resident JIT consumer is AOT'd — not just the target ops.

## Steps

1. Write the removal-justifying reachability inventory as usual (it names the seam).
2. **Before believing the byte number, block the seam and boot the real serving
   path**, not just the target ops in isolation. Cover imports, PATH, *subprocess*
   exec, and dlopen.
3. If it serves → removable. If it fails → the traceback names the next consumer to
   AOT/prebake. Repeat until the serve is clean, then the bytes are real.

## Gotchas

- **`.so`-not-mapped ≠ not-needed.** Reachability by mapped `.so`/imported-module
  under-counts JIT toolchains. Always corroborate a footprint claim with a block
  harness.
- **A co-resident JIT lib is the real owner.** AOT-compiling *your* ops
  (`aot-header-jit-ops-tvm-ffi-free-load`) is necessary but not sufficient if
  flashinfer/DeepGEMM still JIT at startup and load via `tvm_ffi`.
- **flashinfer's loader hard-depends on tvm-ffi.** `JitSpec.load ==
  tvm_ffi.load_module` even for AOT modules; a tvm-ffi-free flashinfer loader (or
  `FLASHINFER_DISABLE_JIT` + a bundled AOT cache) is the prerequisite for any
  tvm-ffi removal on a flashinfer-based runtime.
- **Non-destructive by construction.** `meta_path` finder + PATH shadow (never
  delete a dir — the pip `ninja` shares the conda `bin` with `python`) + temp
  cache redirect; touches only the process, not the shared env.
