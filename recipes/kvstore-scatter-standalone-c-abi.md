---
id:          kvstore-scatter-standalone-c-abi
op:          kv-cache
technique:   kernel-substitution
bottleneck:  deploy-footprint
hardware:    sm_100 (SM100), CUDA 13.2 nvcc/ptxas, driver 13.x
regime:      batched-prefill store seam (per-row independent; N=B*T up to a few thousand); decode seam untouched
verdict:     CONDITIONAL
effect:      Δ≈0 latency (env-gated OFF default; decode metric byte-unchanged — the seam is prefill-only; flag-ON gate within noise of the flag-OFF baseline); durable FOURTH/LAST torch-free operator + stable C ABI; KV write BITWISE-exact (torch.equal) — a single correctness class, no tolerance. Completes standalone coverage of the four floor seam ops.
evidence:    ENGINETAILOR_BP_SGL_MODE=store ENGINETAILOR_KVSTORE_NATIVE=1 enginetailor.models.qwen3.gate 128 PASS + neg-control PASS + guard PASS + native CALL_COUNT>0 (144 hits/prefill stage); runs/qwen3-sm100-ne-kvstore-standalone
source:      runs/qwen3-sm100-ne-kvstore-standalone (task/qwen3-sm100-ne-kvstore-standalone)
date:        2026-07-25
preconditions: an env-gated backend seam that already intercepts the op WITHOUT editing the guard-frozen enginetailor/model.py (here sgl_jit_ops.store_cache); the op is a pure scatter (no math) so correctness is entirely bitwise; a fixed row width (num_kv*head_dim) so a cubin-only .so needs no runtime JIT; per-row independent so one warp-per-row(-split) byte copy is correct at any batch count; distinct slot ids (duplicate index is a data race in the OSS kernel too)
model-scope: gqa
transfer: fourth application of standalone-native-operator-c-abi-seam (after qknorm + rope-store); the FIRST purely-bitwise seam op (no oracle-judged component) — the acceptance is torch.equal only
---

# KV store_cache (scatter) as a standalone native operator behind a C ABI

**The transferable move.** Fourth and last application of
[standalone-native-operator-c-abi-seam](standalone-native-operator-c-abi-seam.md)
(after [qknorm-per-head-standalone-c-abi](qknorm-per-head-standalone-c-abi.md)
and [rope-kvstore-standalone-c-abi](rope-kvstore-standalone-c-abi.md)): take the
last floor seam op *genuinely torch-free* (own kernel, own `.so`, no
libtorch/tvm-ffi/flashinfer at runtime) without touching the frozen model/oracle,
by dispatching a self-developed CUDA kernel from an **existing backend seam**
env-gated default-OFF with graceful fallback. This one completes standalone
coverage of the four floor seam ops (rmsnorm A/B, per-head q/k-norm, fused
RoPE+KV-store, and this bare KV store_cache).

The new lesson beyond the prior three operators: this is the **first purely
bitwise** seam op — a pure **scatter** with *no math at all* (no rotate, no
reduction). So there is exactly one correctness class and it is `torch.equal`,
never a tolerance. The acceptance shape is the simplest of the four: written rows
equal the source k/v byte-for-byte, and every non-addressed cache row is
untouched.

## Why it works (mechanism)

1. **The seam already existed.** `sgl_jit_ops.store_cache` dispatched
   `sgl_jit_aot.store_cache → JIT StoreKVCacheKernel`; the native branch is one
   more `if native.enabled(): try native; except NativeUnavailable: fall through`
   inserted after the `row_bytes/num_split/size_limit` defaults are resolved. Flag
   OFF ⇒ short-circuits before any dlopen ⇒ `enginetailor/model.py` byte-unchanged (guard
   PASS). `model.py` is never edited.

2. **Pure scatter ⇒ one bitwise class.** For each source row t,
   `k_cache[indices[t]] = k[t]` and `v_cache[indices[t]] = v[t]` as a **byte
   copy**. Nothing is rounded or reduced, so the destination is bit-identical to
   the source and `torch.equal(k_cache[indices], k)` holds exactly. The element
   dtype is therefore irrelevant to correctness — only the row width in bytes
   matters — so the ABI carries **byte** strides/width and an index-dtype enum,
   nothing else. (Contrast the rope-store op, whose rotate needed an oracle-judged
   ULP class; here there is no such component.)

3. **num_split is a perf knob, not a correctness knob.** The SGL kernel splits
   each row across `num_split` warps for bandwidth; the bytes written are
   identical for any positive split. The native kernel honors the seam-provided
   `num_split` when it evenly divides `row_bytes`, else falls back to 1 — a launch
   detail, never a bit effect. `size_limit` drives only the always-on OOB-slot
   assert (mirrors the OSS kernel, which compiles without NDEBUG).

4. **Per-row independent ⇒ warp-per-(row×split), coalesced vector copy.** Warp
   `w` handles `(item = w/num_split, split = w%num_split)` and copies its
   contiguous byte chunk; the 32 lanes copy in the widest aligned vector the
   pointers/residual allow (16B uint4 → 4B uint → 1B). For the fixed
   `row_bytes=2048` (num_kv=8 · head_dim=128 · 2B), num_split=4 gives each warp a
   512-byte chunk = one uint4 per lane, fully coalesced.

5. **Cubin-only `.so` + ctypes** — identical boundary to the prior operators
   (objdump NEEDED = libcudart + libc/libstdc++/libgcc_s; nm -D -u resolves to
   libcudart + glibc; no torch/tvm-ffi/flashinfer/sgl mapped).

## Steps

Same 5 steps as the parent. Deltas for a pure-scatter op:
1. Descriptor carries k/v (2-D `(batch, D)`), k_cache/v_cache (2-D `(slots, D)`),
   indices (int32 or int64), **byte** row width + row/cache strides, indices
   stride, size_limit, and a num_split perf hint. No dtype-of-elements field is
   needed — the copy is bytes.
2. Assert the whole thing with `torch.equal` (bitwise): written rows == source
   k/v, non-written slots keep prior content, across contiguous / scattered /
   high / reused-slot indices and c16 token counts. There is no tolerance to
   state.
3. Reach the seam on the right path: the default bf16 path fuses store into the
   `qknorm_rope_store` megakernel (or the separate rope+store) and never calls
   the bare store seam — set `ENGINETAILOR_BP_SGL_MODE=store` so the prelude runs the store
   piece separately, and confirm with `native_kvstore.CALL_COUNT`.

## Gotchas

- Inherit every gotcha from the parent recipes (no root `.py`/`.so`; never
  `torch.ops.load_library`; first launch during eager warmup; no alloc/sync in the
  C entry point).
- **The decode metric is byte-unchanged by construction.** The graph-decode path
  writes KV with `index_copy_`; it never calls this seam. A decode WIN from this
  single op is impossible — the class is ENABLE substrate, and the perf guardrail
  is "flag-ON == flag-OFF within 1%", not a speedup.
- **Duplicate index is undefined.** Two rows writing the same slot in one call
  race in this kernel and in the OSS kernel; real decode/prefill `out_loc` rows
  are distinct, so do not build a "last writer wins" test.
- **k_cache and v_cache share one row stride.** The SGL `TensorMatcher` verifies
  both caches against a single `{-1, D}` stride, so the ABI carries one
  `cache_row_stride`; the adapter falls back (`NativeUnavailable`) if the two
  caches disagree rather than silently mis-scattering v.
- **Assert-on-OOB is fail-fast, not silent-skip.** An out-of-range slot id aborts
  the kernel (matching OSS) instead of clamping; the adapter validates lengths but
  trusts the caller's slot ids, exactly as the reference does.
