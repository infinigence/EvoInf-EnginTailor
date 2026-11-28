# native/kvstore — standalone KV store_cache scatter (4th / last native operator)

The **fourth and last** self-developed standalone native-engine operator for the
Qwen3-4B / SM100 (sm_100) `(model, hardware, workload)`, built with the proven
guard-clean C-ABI-seam pattern that landed the standalone RMSNorm A/B, the
per-head q/k-RMSNorm operator, and the fused NeoX RoPE + KV-store operator.
Landing it gives **standalone coverage of the four floor seam ops**.

## What it is

A **pure scatter** (no math) of the key/value projections into the paged KV
cache, for one batched-prefill `store_cache` call:

```
for each row t  (slot l = indices[t]):
    k_cache[l] = k[t]      # byte-for-byte copy
    v_cache[l] = v[t]      # byte-for-byte copy
```

Fixed Qwen3-4B c16 shapes: `k`/`v` are `(N, kv_size)` with
`kv_size = num_kv_heads · head_dim = 8 · 128 = 1024` bf16 (`row_bytes = 2048`);
`k_cache`/`v_cache` are `(num_slots, kv_size)`; `N` is the batched count (decode
B∈{1,16,64}; batched-prefill N=B·T). This matches the enginetailor seam
`sgl_jit_ops.store_cache` and the SGL `jit_kernel/elementwise/kvcache.cuh`
`StoreKVCacheKernel` — but the runtime `.so` shares nothing with either: it is
our own CUDA source.

## One correctness class: bitwise-exact

Because `store_cache` does no arithmetic, there is exactly **one** correctness
class and it is **bitwise-exact** (`torch.equal`), never a tolerance:
`k_cache[indices]` is a byte copy of `k`, `v_cache[indices]` is a byte copy of
`v`, and **no other cache row is touched** (verified across contiguous /
scattered / high / reused-slot indices). This is the simplest acceptance shape of
the four seam operators — contrast the RoPE op, which needed an oracle-judged
bf16-ULP class for its rotate.

## The dependency boundary (the point of the campaign)

The runtime `.so` links only `libcudart` + `libc`/`libstdc++`/`libgcc_s` + the
NVIDIA driver — **no** `libtorch*` / `libc10*` / `libtvm_ffi*` / `libflashinfer*`
/ `sgl*`. A stable C ABI (`include/enginetailor_kvstore.h`) carries only raw device
pointers + **byte** shapes/strides + an index-dtype enum + a `cudaStream_t` (as
`void*`). torch appears ONLY in the test adapter
(`enginetailor/backends/native_kvstore.py`) — *dispatch-time* use in the calling process,
never a link dep. Proven three ways: `objdump -p`, `nm -D -u`, and the
`tests/test_native_kvstore.py` linkage assertions.

## Layout

```
native/kvstore/
  include/enginetailor_kvstore.h                 # frozen C ABI (ABI version 1)
  src/kvstore.cu                         # our own warp-per-row(-split) scatter
  build.sh                               # nvcc -> cubin-only sm_100 torch-free .so
  prebuilt/sm_100/libenginetailor_kvstore.so     # committed artifact (SASS cubin embedded)
  prebuilt/sm_100/provenance.txt         # nvcc/ptxas versions, flags, sha256, objdump/nm
```

## Build

```
bash native/kvstore/build.sh             # needs nvcc/ptxas (build-time only)
```

The cubin is embedded (`-gencode arch=compute_100,code=sm_100`) so the runtime
never invokes the toolchain.

## Runtime wiring

Env-gated `ENGINETAILOR_KVSTORE_NATIVE` (default **OFF**). When ON, the loader dlopen's
the `.so` with ctypes and the seam `enginetailor/backends/sgl_jit_ops.store_cache`
dispatches it at the top (before the AOT/JIT branch); any shape/dtype/launch
mismatch raises `NativeUnavailable` and falls through to the existing AOT/JIT
`store_cache`. `enginetailor/model.py` is byte-identical (guard PASS). Override the
artifact path with `ENGINETAILOR_KVSTORE_NATIVE_SO`.

The seam is the **batched-prefill** store path. The default bf16 path fuses the
store into the `qknorm_rope_store` megakernel (or the separate rope+store) and
never calls the bare store seam; to exercise the native kernel via the gate, set
`ENGINETAILOR_BP_SGL_MODE=store` (the prelude then runs the store piece separately →
`sgl_jit_ops.store_cache`). The graph-decode path writes KV with `index_copy_`
and never touches this seam, so the decode metric is byte-unchanged whether the
flag is ON or OFF.

## Correctness / acceptance

Bitwise-exact KV write (`torch.equal`) across index patterns. Accepted only when
`ENGINETAILOR_BP_SGL_MODE=store ENGINETAILOR_KVSTORE_NATIVE=1 python -m enginetailor.models.qwen3.gate 128` prints GATE
PASS (top-1 ≥ 98%) + negative control PASS + decode within 1% of flag-OFF, with
the native `CALL_COUNT` proving the kernel was really exercised.
