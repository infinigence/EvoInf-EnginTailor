---
id:          rope-kvstore-standalone-c-abi
op:          rope
technique:   kernel-substitution
bottleneck:  deploy-footprint
hardware:    sm_100 (SM100), CUDA 13.2 nvcc/ptxas, driver 13.x
regime:      batched-prefill (per-token independent; N=B*T up to 8192); decode seam untouched
verdict:     CONDITIONAL
effect:      Δ≈0 latency (env-gated OFF default; decode metric byte-unchanged — the seam is prefill-only; flag-ON batched-prefill gate within noise of the flag-OFF baseline); durable THIRD torch-free operator + stable C ABI; RoPE per-op <=2 bf16 ULP vs qk_reference (worst ~1.0 ULP = 1.56e-2 @ N>=2048; 0.0 at position 0) AND the KV-cache write bitwise-exact
evidence:    ENGINETAILOR_BP_SGL_QK_FUSE=0 ENGINETAILOR_ROPE_STORE_NATIVE=1 enginetailor.models.qwen3.gate 128 PASS + neg-control PASS + guard PASS + native CALL_COUNT>0; runs/qwen3-sm100-ne-rope-store-standalone
source:      runs/qwen3-sm100-ne-rope-store-standalone (task/qwen3-sm100-ne-rope-store-standalone)
date:        2026-07-24
preconditions: an env-gated backend seam that already intercepts the op WITHOUT editing the guard-frozen enginetailor/model.py (here sgl_jit_ops.apply_rope_inplace_with_kvcache); a fixed head_dim/rope_dim/dtype + a shared float32 cos/sin cache so a cubin-only .so needs no runtime JIT; the op is per-token independent so one warp-per-head-row kernel is correct at any token count; distinct out_loc rows (duplicate out_loc is a data race in the OSS kernel too)
model-scope: gqa
transfer: extends standalone-native-operator-c-abi-seam + qknorm-per-head-standalone-c-abi to a fused elementwise-rotate + scatter-store op (two correctness classes in one operator)
---

# NeoX RoPE + KV-store as a standalone native operator behind a C ABI

**The transferable move.** Third application of
[standalone-native-operator-c-abi-seam](standalone-native-operator-c-abi-seam.md)
(after [qknorm-per-head-standalone-c-abi](qknorm-per-head-standalone-c-abi.md)):
take one more hot op *genuinely torch-free* (own kernel, own `.so`, no
libtorch/tvm-ffi/flashinfer at runtime) without touching the frozen model/oracle,
by dispatching a self-developed CUDA kernel from an **existing backend seam**
env-gated default-OFF with graceful fallback. The new lesson beyond the norm
operators: the pattern extends to an op with **two distinct correctness classes
in one call** — an approximate elementwise **rotate** (oracle-judged, bf16-ULP)
and an exact **scatter store** (bitwise) — with no new seam machinery.

## Why it works (mechanism)

1. **The seam already existed.** `sgl_jit_ops.apply_rope_inplace_with_kvcache`
   dispatched `sgl_jit_aot.rope_store → JIT run_rope_store`; the native branch is
   one more `if native.enabled(): try native; except NativeUnavailable: fall
   through` at the *top*. Flag OFF ⇒ short-circuits before any dlopen ⇒
   `enginetailor/model.py` byte-unchanged (guard PASS). `model.py` is never edited.

2. **Two correctness classes, one kernel.** RoPE is an *approximate* op: the fp32
   rotate off the shared float32 cos/sin cache, rounded to bf16, is judged against
   `enginetailor/ops/rope.py:qk_reference` (NeoX rotate_half) within a stated bf16
   tolerance — NOT bit-equal to the SGL/FlashInfer kernel (different fp32 rounding
   order). The KV write is *exact*: the kernel scatters the **same rounded bf16
   bytes** it wrote in place for k, and copies v verbatim, so `k_cache[out_loc]`/
   `v_cache[out_loc]` are bitwise-equal to the rotated k / v. Splitting the claim
   this way (tolerance for the rotate, `torch.equal` for the scatter) is the
   correct acceptance shape for any rotate-then-store op.

3. **cos/sin cache layout is the whole indexing contract.** The shared cache is
   `(pos, rope_dim)` float32: first `rope_dim/2` are cos, next are sin (the
   reference cos/sin are `cat(f,f)` with identical halves, so only half is
   stored). The kernel reads `cache[pos][j]`=cos, `cache[pos][half+j]`=sin for
   j∈[0,half); NeoX pairs element `j` with `j+half`: `out[j]=x·cos−y·sin`,
   `out[j+half]=x·sin+y·cos`. Reproducing this indexing verbatim is what makes the
   flag-ON path numerically track the flag-OFF SGL kernel.

4. **Per-token independent ⇒ warp-per-row.** One warp per `(token, head)` covers
   the `rope_dim/2` NeoX pairs (2 pairs/lane at head_dim=128); a k-head warp also
   writes the rotated row into `k_cache[out_loc]` at `kv_head·rope_dim`. A second
   tiny kernel copies v→`v_cache`. The C ABI is a single descriptor of raw device
   pointers + element strides + dims + dtype/idtype enums + stream, so views
   sliced out of a packed QKV buffer work without a copy (last dim unit-stride).

5. **Cubin-only `.so` + ctypes** — identical boundary to the prior operators
   (objdump NEEDED = libcudart + libc/libstdc++/libgcc_s; nm -D -u resolves to
   libcudart + glibc; fresh-process /proc/self/maps shows no torch mapped).

## Steps

Same 5 steps as the parent. Deltas for a rotate+store op:
1. Descriptor carries q/k/v (3-D), k_cache/v_cache (2-D `(slots, num_kv·head_dim)`),
   the float32 cos_sin_cache, and positions/out_loc (int32 or int64).
2. Judge the rotate against `qk_reference` (reconstruct full cos/sin as `cat(h,h)`
   from the half-cache); assert the KV write with `torch.equal` (bitwise) and that
   non-written slots keep their prior content.
3. Reach the seam on the right path: the default bf16 path uses the fused
   `qknorm_rope_store` megakernel and never calls this seam — set
   `ENGINETAILOR_BP_SGL_QK_FUSE=0` so the prelude calls `apply_rope_inplace_with_kvcache`
   separately, and confirm with `native_rope_store.CALL_COUNT`.

## Gotchas

- Inherit every gotcha from the parent recipes (no root `.py`/`.so`; never
  `torch.ops.load_library`; first launch during eager warmup; no alloc/sync in the
  C entry point).
- **The decode metric is byte-unchanged by construction.** The graph-decode path
  (`forward_static`/`forward_static_batched`) writes KV with `index_copy_` and
  rotates via `apply_rope`; it never calls this seam. So a decode WIN from this
  single op is impossible — the class is ENABLE substrate, and the perf guardrail
  is "flag-ON == flag-OFF within 1%", not a speedup.
- **Duplicate out_loc is undefined.** Two tokens writing the same slot in one call
  race in this kernel and in the OSS kernel; real decode/prefill out_loc rows are
  distinct, so do not build a "last writer wins" test.
- **cos_sin_cache is float32, not bf16.** The rotate reads fp32 cos/sin even though
  q/k are bf16 — matching the shared cache the model already builds; a bf16 cache
  would drift past the ULP class.
