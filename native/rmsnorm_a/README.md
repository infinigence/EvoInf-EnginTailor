# `native/rmsnorm_a` — standalone fused add-RMSNorm operator (candidate A)

A **self-developed, torch-free** CUDA/C++ operator for the qwen3-4b-sm100
native-engine campaign. Candidate **A** of a two-candidate portfolio: A establishes
the *native surface + stable C ABI + a correctness-first baseline kernel*; candidate
B (separate slug) is an independent optimized implementation that reuses this ABI.

## What it is

In-place fused **residual-add + RMSNorm** (Qwen3 / Llama semantics), for BF16 on
SM100 (sm_100), hidden = 2560, any token count:

```
residual[i,:] += input[i,:]                       # bf16 round-to-nearest-even
input[i,:]     = (residual[i,:] * inv_rms) * weight
inv_rms        = rsqrt( mean(residual[i,:]^2) + eps )   # fp32 reduction
```

The reduction is fp32 over the bf16-rounded residual, matching the enginetailor reference
oracle (`enginetailor/ops/rmsnorm.py:add_reference`, which is `reference(residual+delta)`).
So the **residual stream is bit-exact** to the reference add and the normed output
stays inside the bf16-ULP faithful class the teacher-forced gate accepts
(measured worst max-abs ~1.56e-2 = 1 bf16 ULP vs the oracle, ~4× tighter than the
accepted FlashInfer path's ~6.25e-2).

## Layout

```
native/rmsnorm_a/
  include/enginetailor_rmsnorm_a.h        # frozen C ABI (raw dev ptr + shape/stride + dtype enum + cudaStream_t)
  src/rmsnorm_a.cu                # our own CUDA kernel + C ABI impl (one block/row, fp32 tree reduce)
  build.sh                        # nvcc -> torch-free .so with an embedded sm_100 cubin
  prebuilt/sm_100/
    libenginetailor_rmsnorm_a.so          # the shipped artifact (loaded by ctypes at runtime)
    provenance.txt                # nvcc/ptxas versions, flags, sha256, objdump/nm, cubin arch
  README.md                       # this file
```

Runtime dispatch lives in `enginetailor/backends/native_rmsnorm_a.py` (ctypes loader +
torch adapter) and is wired into the T1 backend seam
`enginetailor/backends/sgl_jit_ops.py:fused_add_rmsnorm` — env-gated `ENGINETAILOR_RMSNORM_NATIVE_A`
(default OFF), `enginetailor/model.py` untouched.

## The dependency boundary (the point of candidate A)

The runtime `.so` links **only** `libcudart` (+ `libc`/`libstdc++`/`libgcc_s`) and
the NVIDIA driver — **no** torch / c10 / tvm-ffi / flashinfer / sgl / cuBLAS / cuDNN.
Verified in `provenance.txt` and by `tests/test_native_rmsnorm_a.py`:

```
objdump -p prebuilt/sm_100/libenginetailor_rmsnorm_a.so | grep NEEDED
  NEEDED  libcudart.so.13   libstdc++.so.6   libgcc_s.so.1   libc.so.6
nm -D -u prebuilt/sm_100/libenginetailor_rmsnorm_a.so
  # only __cuda*/cudaGetLastError @libcudart.so.13 + glibc/libstdc++/libgcc symbols
```

The embedded cubin is **sm_100 SASS** (no PTX), so the runtime never invokes
`ptxas`/JIT — compatible with the campaign's build-toolchain removal at serve time.
The ctypes adapter reads `tensor.data_ptr()` + `torch.cuda.current_stream().cuda_stream`
to feed the ABI; that is *test/dispatch-time* torch use in the calling process, not
a link dependency of the operator. "Standalone" is about what the `.so` **links**.

## Build

```
bash native/rmsnorm_a/build.sh          # ENGINETAILOR_RMSNORM_A_ARCH=sm_100 by default
```
Build-time tools (nvcc / ptxas / CUDA headers) are allowed but not shipped; the
prebuilt `.so` + cubin are the shipped native surface.

## Enable / rollback

```
ENGINETAILOR_RMSNORM_NATIVE_A=1 python -m enginetailor.models.qwen3.gate 128     # route the batched-prefill add-RMSNorm through native
```
Flag OFF (default), or the `.so` absent, or a non-bf16 / non-contiguous / arch
mismatch → the seam falls back byte-for-byte to the existing SGL AOT/JIT / FlashInfer
path. The operator is a pure accelerator, never a correctness dependency.

## Provenance / license

Our own source. Algorithm = standard RMSNorm (Zhang & Sennrich 2019) with the
residual-add fold, matching the enginetailor reference. OSS consulted for the in-place
contract + dtype-cast placement only (algorithm + license), per
`docs/library-source-fusion.md`: FlashInfer `norm.fused_add_rmsnorm` and sglang
`jit_kernel/csrc/elementwise/fused_add_rmsnorm.cuh`. No third-party kernel source
was copied.

## VERDICT

**ENABLE** — durable substrate: a genuinely self-developed, torch-free,
oracle-correct standalone operator + stable C ABI, env-gated default-OFF (no
default-path regression). Named consumer = candidate B / the full native decode
table. Not a latency win on its own (one operator; wired on the gate-exercised
batched-prefill add-RMSNorm, decode within 1% of default).
