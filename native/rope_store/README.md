# native/rope_store — standalone fused NeoX RoPE + KV-store (3rd native operator)

The **third** self-developed standalone native-engine operator for the
Qwen3-4B / SM100 (sm_100) `(model, hardware, workload)`, built with the proven
guard-clean C-ABI-seam pattern that landed the standalone RMSNorm A/B and the
per-head q/k-RMSNorm operator.

## What it is

Fused NeoX RoPE (rotate_half, `interleave=False`) applied in place to the query
and key projections, plus the KV-cache scatter, for one batched-prefill call:

```
for each token t  (position p = positions[t], slot l = out_loc[t]):
    rotate q[t, 0:32, :]  in place by NeoX RoPE off cos_sin_cache[p]
    rotate k[t, 0:8,  :]  in place, AND write the rotated k into k_cache[l]
    write v[t, 0:8, :] (unrotated) into v_cache[l]
```

`rope_dim = head_dim = 128`, θ = 1e6 (baked into the caller's `cos_sin_cache`),
32 q heads / 8 kv heads, BF16. This matches the enginetailor reference oracle
`enginetailor/ops/rope.py:qk_reference` and the SGL `jit_kernel/elementwise/rope.cuh`
`fused_rope_store_kernel` contract — but the runtime `.so` shares nothing with
either: it is our own CUDA source.

## Two correctness parts

1. **RoPE rotation** — oracle-judged vs `rope.py:qk_reference` (fp32 rotate off
   the shared float32 cos/sin cache) within a **stated bf16 tolerance** (≤ 2 bf16
   ULP; measured worst ~1.0 ULP = 1.56e-2 across N∈{1,16,64,2048,8192}). NOT
   bit-equal to the SGL/FlashInfer kernel — a different fp32 rounding order.
2. **KV-cache write** — **bitwise-exact**: `k_cache[l]` is a byte copy of the
   rotated k this kernel produced, `v_cache[l]` is a byte copy of v, and no other
   cache row is touched (verified across nonzero / high / distinct `out_loc`).

## The dependency boundary (the point of the campaign)

The runtime `.so` links only `libcudart` + `libc`/`libstdc++`/`libgcc_s` + the
NVIDIA driver — **no** `libtorch*` / `libc10*` / `libtvm_ffi*` / `libflashinfer*`
/ `sgl*`. A stable C ABI (`include/enginetailor_rope_store.h`) carries only raw device
pointers + shape/stride + dtype/idtype enums + a `cudaStream_t` (as `void*`).
torch appears ONLY in the test adapter (`enginetailor/backends/native_rope_store.py`) and
the reference oracle — *dispatch-time* use in the calling process, never a link
dep. Proven three ways: `objdump -p`, `nm -D -u`, and a fresh-process
`/proc/self/maps` probe (`tests/test_native_rope_store.py`).

## Layout

```
native/rope_store/
  include/enginetailor_rope_store.h              # frozen C ABI (ABI version 1)
  src/rope_store.cu                      # our own warp-per-head-row CUDA kernels
  build.sh                               # nvcc -> cubin-only sm_100 torch-free .so
  prebuilt/sm_100/libenginetailor_rope_store.so  # committed artifact (SASS cubin embedded)
  prebuilt/sm_100/provenance.txt         # nvcc/ptxas versions, flags, sha256, objdump/nm
```

## Build

```
bash native/rope_store/build.sh          # needs nvcc/ptxas (build-time only)
```

The cubin is embedded (`-gencode arch=compute_100,code=sm_100`) so the runtime
never invokes the toolchain.

## Runtime wiring

Env-gated `ENGINETAILOR_ROPE_STORE_NATIVE` (default **OFF**). When ON, the loader dlopen's
the `.so` with ctypes and the seam
`enginetailor/backends/sgl_jit_ops.apply_rope_inplace_with_kvcache` dispatches it at the
top (before the AOT/JIT branch); any shape/dtype/launch mismatch raises
`NativeUnavailable` and falls through to the existing AOT/JIT `run_rope_store`.
`enginetailor/model.py` is byte-identical (guard PASS). Override the artifact path with
`ENGINETAILOR_ROPE_STORE_NATIVE_SO`.

The seam is the **batched-prefill** rope_store path. The default bf16 decode/
prefill uses the fused `qknorm_rope_store` megakernel, which does not call this
seam; to exercise the native kernel via the gate, set `ENGINETAILOR_BP_SGL_QK_FUSE=0`
(disables the megakernel → the prelude calls `apply_rope_inplace_with_kvcache`
separately). The graph-decode path never touches this seam, so the decode metric
is byte-unchanged whether the flag is ON or OFF.

## Correctness / acceptance

Oracle-judged RoPE (≤ 2 bf16 ULP) + bitwise-exact KV write. Accepted only when
`ENGINETAILOR_BP_SGL_QK_FUSE=0 ENGINETAILOR_ROPE_STORE_NATIVE=1 python -m enginetailor.models.qwen3.gate 128` prints
GATE PASS (top-1 ≥ 98%) + negative control PASS + decode within 1% of flag-OFF,
with the native `CALL_COUNT` proving the kernel was really exercised.
