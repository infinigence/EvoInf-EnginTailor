---
id:          qknorm-per-head-standalone-c-abi
op:          rmsnorm
technique:   kernel-substitution
bottleneck:  deploy-footprint
hardware:    sm_100 (SM100), CUDA 13.2 nvcc/ptxas, driver 13.x
regime:      both (per-(token,head) independent; decode N=1..64 + batched-prefill N<=8192)
verdict:     CONDITIONAL
effect:      Δ≈0 latency (env-gated OFF default; flag-ON separate-path decode within noise of the 2.79 ms/tok flag-OFF gate baseline); durable second torch-free operator + stable C ABI; per-op <=2 bf16 ULP vs the per-head oracle (worst 3.125e-2 @ N=8192; 0.0 at N<=16)
evidence:    ENGINETAILOR_QK_BACKEND=separate ENGINETAILOR_QKNORM_NATIVE=1 enginetailor.models.qwen3.gate 128 PASS (8/8 stages >=99.2%), neg-control PASS, guard PASS; runs/qwen3-sm100-ne-qknorm-standalone
source:      runs/qwen3-sm100-ne-qknorm-standalone (task/qwen3-sm100-ne-qknorm-standalone)
date:        2026-07-24
preconditions: an env-gated backend seam that already intercepts the op WITHOUT editing the guard-frozen enginetailor/model.py (here sgl_jit_ops.fused_inplace_qknorm, exercised on ENGINETAILOR_QK_BACKEND=separate); a fixed head_dim/dtype so a cubin-only .so needs no runtime JIT; the op is per-(token,head) independent so one warp-per-head-row kernel is correct at any token count
model-scope: gqa
transfer: extends standalone-native-operator-c-abi-seam (fused_add_rmsnorm A/B) to a 3-D per-head norm with separate q/k weights
---

# Per-head q/k RMSNorm as a standalone native operator behind a C ABI

**The transferable move.** This is the *second* application of
[standalone-native-operator-c-abi-seam](standalone-native-operator-c-abi-seam.md):
take one more hot op *genuinely torch-free* (own kernel, own `.so`, no
libtorch/tvm-ffi/flashinfer at runtime) without touching the frozen model/oracle,
by dispatching a self-developed CUDA kernel from an **existing backend seam** that
the model already calls, env-gated default-OFF with graceful fallback. The lesson
that transfers beyond the first operator: the pattern generalizes to a **3-D
per-head** norm with **two separate weight streams** with no new machinery — the
same ctypes loader, arch/ABI guard, `NativeUnavailable` fall-through, cubin-only
build, and objdump/nm boundary proof all carry over unchanged.

## Why it works (mechanism)

1. **The seam already existed.** `enginetailor/backends/sgl_jit_ops.fused_inplace_qknorm`
   dispatched `sgl_jit_aot.qknorm → JIT`; the native branch is one more
   `if native.enabled(): try native; except NativeUnavailable: fall through` at
   the *top*. Flag OFF ⇒ the `enabled()` check short-circuits before any dlopen ⇒
   `enginetailor/model.py` is byte-unchanged (guard PASS) and a flag-OFF gate reproduces
   the baseline. `model.py` is never edited.

2. **Per-head is per-row.** Q (32 heads × 128) and K (8 kv heads × 128) are just
   `num_tokens × num_heads` independent length-`head_dim` RMSNorm rows. One warp
   per row (32 lanes, `head_dim=128 = 4 bf16/lane`) with a `__shfl_down` fp32
   reduction is obviously correct and needs no shared memory. Two launches (q
   weight, then k weight) keep the two weight streams cleanly separated — simpler
   and just as correct as the SGL single persistent kernel (which offsets k to
   share one grid). The C ABI carries a 3-D descriptor `{tokens, heads, head_dim}`
   with element strides, so a `(T, H, D)` view sliced out of a packed QKV buffer
   works without a copy (only the last dim must be unit-stride).

3. **Cubin-only `.so` ⇒ no runtime toolchain** and **ctypes keeps torch out of the
   library** — identical to the first operator; the boundary proof (objdump NEEDED
   = libcudart + libc/libstdc++/libgcc_s only; nm -D -u resolves to libcudart +
   glibc; fresh-process maps) is byte-for-byte the same shape.

4. **Correctness is oracle-judged per head.** The oracle is
   `enginetailor/ops/rmsnorm.py:reference` applied to every length-`head_dim` row (flatten
   `(T,H,D)→(T*H,D)`, reference, reshape). An independent fp32 reduction order is
   NOT bit-equal to the SGL warp/CTA kernel; here the worst per-op error is 2 bf16
   ULP (3.125e-2 @ N=8192, 0.0 @ N≤16). The gate's teacher-forced top-1 is the
   authority: `ENGINETAILOR_QK_BACKEND=separate` stage-[5] toggle + all 8 stages ≥99.2%.

## Steps

Same 5 steps as the parent recipe. Deltas for a per-head norm:
1. Descriptor is 3-D `{tokens, heads, head_dim}` + a 1-D weight per stream; the
   kernel is warp-per-`(token,head)`-row; launch once per weight stream.
2. Judge against the *per-head* reference (flatten to `(T*H, head_dim)` rows).
3. Exercise on the path the seam is actually reached from — here
   `ENGINETAILOR_QK_BACKEND=separate` (the default `sgl-fused` decode path never calls
   `fused_inplace_qknorm`, so flag-ON default decode is unchanged by construction;
   the win-class is ENABLE substrate, never a decode WIN from this single op).

## Gotchas

- Inherit every gotcha from the parent recipe (no root `.py`/`.so`; never
  `torch.ops.load_library`; first launch during eager warmup; no alloc/sync in
  the C entry point).
- **Reach the seam on the right path.** `fused_inplace_qknorm` is only on the
  `ENGINETAILOR_QK_BACKEND=separate` q/k-norm path; a plain `enginetailor.models.qwen3.gate 128` (default
  `sgl-fused`) will not exercise the native branch. Set the env explicitly, and
  verify with stage-[5]'s `separate` sub-result and `native_qknorm.availability()`.
