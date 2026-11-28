---
id:          aot-header-jit-ops-tvm-ffi-free-load
op:          e2e.pipeline
technique:   aot-precompile
bottleneck:  deploy-footprint
hardware:    sm_100 (SM100)
regime:      both (decode + prefill), any batch — build/load mechanism, not a kernel change
verdict:     CONDITIONAL
effect:      moves 4 header-JIT ops off the runtime-JIT toolchain byte-identically; removes ninja/nvcc/nvvm/tileiras (365 MiB build-only) + the 4 ops' tvm-ffi startup import; 0 ms decode delta (2.677/2.819 ms/tok @4k/8k unchanged)
evidence:    GATE PASS flag ON and OFF (top-1 98.4%, Paris, control PASS); per-op torch.equal; runs/qwen3-sm100-ne-p1-aot-four-ops
source:      runs/qwen3-sm100-ne-p1-aot-four-ops
date:        2026-07-24
model-scope: any
preconditions: header-JIT library whose op .cuh are vendorable; the compiled .so imports NO strong runtime symbol from the JIT runtime except a small hot-path set you can re-implement (here only `TVMFFIEnvGetStream`); the (op, template-combo) set is finite + discoverable for the fixed (model, hw, workload); a tvm-ffi-free binding is possible (torch.ops custom op)
failure-modes: symbol clash when the JIT runtime is co-resident (fix -Wl,-Bsymbolic + RTLD_LOCAL); assuming the header-JIT lib is the SOLE importer of the runtime (a co-installed DSL — e.g. CUTLASS — may import it at boot, in_closure:False); non-byte-identity if build flags/arch drift from the JIT build
---

## Mechanism

A header-JIT library (SGL JIT / tvm-ffi, DeepGEMM, …) compiles its ops at
**runtime** from `.cuh` sources, dragging the whole build toolchain
(`ninja` + `nvcc`/`nvvm`/`tileiras`) and the JIT runtime (`apache-tvm-ffi`) into
the *deployment* closure — used only to PRODUCE and LOAD the per-op `.so`. For a
fixed `(model, hardware, workload)` the set of ops and their template combos is
tiny and known, so you can compile them **once at build time** and load them at
runtime through a binding that imports none of the toolchain.

The crux is not "precompile" — a plain prebuilt `.so` still gets loaded through the
JIT runtime's own loader (`tvm_ffi.load_module`), which re-imports it. You must
replace the *loader* too:

1. **Own binding, not the JIT export macro.** Wrap each `Kernel<...>::run` in a
   `torch.ops` custom op (`TORCH_LIBRARY` + `TORCH_LIBRARY_IMPL(CUDA)`), converting
   `at::Tensor` → the kernel's arg type (here `tvm::ffi::TensorView` built from a
   stack `DLTensor`). Loaded with `torch.ops.load_library` — imports only torch.
2. **Make the `.so` self-contained.** The kernel host code references a few JIT-runtime
   C symbols. Check which are on the *success* path: usually just the stream getter
   (`host::LaunchKernel` → `TVMFFIEnvGetStream`). Define it yourself to return
   `at::cuda::getCurrentCUDAStream()` — identical to what the JIT path uses, so the
   kernels land in the same CUDA graph and outputs are bitwise-identical. Stub the
   error/print symbols (they never fire on valid inputs). Link torch + cudart only,
   NOT `-ltvm_ffi`; `objdump -p` must show no JIT-runtime `DT_NEEDED`.
3. **Bind local.** `-Wl,-Bsymbolic` forces intra-`.so` references to your own stream
   getter even if the JIT runtime is co-resident (it is, during the byte-identity test).
4. **Env-gate default-OFF** with byte-for-byte JIT fallback (flag off / `.so` absent /
   uncompiled combo → JIT path). Compile with the JIT build's exact flags+arch or you
   lose bit-identity.

## Proof it worked (this run)

- Byte-identity: JIT vs AOT `torch.equal` on all 4 ops × c16 shapes, incl. in-place
  residual/KV side effects (`tests/test_sgl_jit_aot.py`).
- Startup-import (isolated four-ops seam): JIT path maps `libtvm_ffi.so` + the 4
  `sgl_kernel_jit_*.so` and imports `tvm_ffi`; AOT path maps only
  `libenginetailor_sgl_jit_aot.so` + torch — none of tvm_ffi/ninja/nvcc/nvvm/tileiras.
- No default-path regression: gate PASS + decode within noise flag ON and OFF.

## Gotchas

- **Not the sole importer.** The footprint win is only fully realized when nothing
  ELSE imports the JIT runtime. Here the CUTLASS DSL (`nvidia_cutlass_dsl`,
  `in_closure:False`) still imports `apache-tvm-ffi` at model boot, so the full
  toolchain-BLOCKED proof needs an isolated runtime (the named consumer task) — AOT
  of the four ops is the *enabler*, measured by the isolated-seam probe, not a
  model-level "tvm_ffi absent" claim on the shared dev env.
- **One TU per op.** The four `.cuh` define clashing anonymous-namespace globals;
  compile each in its own `.cu` (mirrors the JIT one-TU-per-op build) and link.
- **`in_closure` vs reachable.** A dep can be reachable at boot in the dev env yet
  out of the release closure; classify with `enginetailor/tools/closure_inventory.py`.
