# native/qknorm — standalone fused in-place q/k RMSNorm (2nd native operator)

The **second** self-developed standalone native-engine operator for the
Qwen3-4B / SM100 (sm_100) `(model, hardware, workload)`, built with the proven
guard-clean C-ABI-seam pattern that landed `fused_add_rmsnorm` A/B.

## What it is

An in-place, **per-head** RMSNorm of the query and key projections, applied over
`head_dim=128` with **separate** `q_weight` / `k_weight` (`eps=1e-6`):

```
for each (token, head) row of q (32 heads) and k (8 kv heads):
    inv = rsqrt(mean(row^2) + eps)          # fp32 reduction over the bf16 row
    row = (row * inv) * weight              # rounded to bf16
```

This matches the enginetailor reference oracle `enginetailor/ops/rmsnorm.py:reference` applied
per head, and the SGL `jit_kernel/csrc/elementwise/qknorm.cuh` contract — but the
runtime `.so` shares nothing with either: it is our own CUDA source.

## The dependency boundary (the point of the campaign)

The runtime `.so` links only `libcudart` + `libc`/`libstdc++`/`libgcc_s` + the
NVIDIA driver — **no** `libtorch*` / `libc10*` / `libtvm_ffi*` / `libflashinfer*`
/ `sgl*`. A stable C ABI (`include/enginetailor_qknorm.h`) carries only raw device
pointers + shape/stride + a dtype enum + a `cudaStream_t` (as `void*`). torch
appears ONLY in the test adapter (`enginetailor/backends/native_qknorm.py`) and the
reference oracle — as *dispatch-time* use in the calling process, never a link
dep. Prove with `objdump -p`, `nm -D -u`, and a fresh-process `/proc/self/maps`
probe (`tests/test_native_qknorm.py`).

## Layout

```
native/qknorm/
  include/enginetailor_qknorm.h              # frozen C ABI (ABI version 1)
  src/qknorm.cu                      # our own warp-per-head-row CUDA kernel
  build.sh                           # nvcc -> cubin-only sm_100 torch-free .so
  prebuilt/sm_100/libenginetailor_qknorm.so  # committed artifact (SASS cubin embedded)
  prebuilt/sm_100/provenance.txt     # nvcc/ptxas versions, flags, sha256, objdump/nm
```

## Build

```
bash native/qknorm/build.sh          # needs nvcc/ptxas (build-time only)
```

The cubin is embedded (`-gencode arch=compute_100,code=sm_100`) so the runtime
never invokes the toolchain.

## Runtime wiring

Env-gated `ENGINETAILOR_QKNORM_NATIVE` (default **OFF**). When ON, the loader dlopen's
the `.so` with ctypes and the seam `enginetailor/backends/sgl_jit_ops.fused_inplace_qknorm`
dispatches it at the top (before the AOT/JIT branch); any shape/dtype/launch
mismatch raises `NativeUnavailable` and falls through to the existing AOT/JIT
qknorm. `enginetailor/model.py` is byte-identical (guard PASS). Override the artifact
path with `ENGINETAILOR_QKNORM_NATIVE_SO`.

Exercised on the `ENGINETAILOR_QK_BACKEND=separate` q/k-norm path (gate stage `[1e]`/`[5]`).
The default `sgl-fused` decode path is untouched.

## Correctness / acceptance

Oracle-judged (per-head `rmsnorm.reference`, fp32 reduction), **not** bitwise vs
the SGL kernel. Measured worst per-op error ≤ 2 bf16 ULP (3.125e-2) over the c16
decode/prefill token counts. Accepted only when
`ENGINETAILOR_QK_BACKEND=separate ENGINETAILOR_QKNORM_NATIVE=1 python -m enginetailor.models.qwen3.gate 128` prints
GATE PASS (top-1 ≥ 98%) + negative control PASS + decode within 1% of flag-OFF.
