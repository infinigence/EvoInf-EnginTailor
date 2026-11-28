---
id:          swiglu-activation-standalone-c-abi
op:          mlp.activation
technique:   kernel-substitution
bottleneck:  memory-bandwidth
hardware:    sm_100 (SM100), CUDA 13.x nvcc/ptxas, driver 13.x
regime:      decode + static-batched (per-token independent; N tokens, gate_up (N, 2*inter) bf16); ON the decode metric path
verdict:     CONDITIONAL
effect:      Δ≈0 latency ON the decode metric path (flag-ON within the 1% guardrail: bench_pp_tg TG@4k 2.6907->2.6677 ms/tok -0.85%, TG@8k 2.8308->2.8077 ms/tok -0.81%); durable FIFTH torch-free operator + stable C ABI; oracle-judged silu(gate)*up measured 0.0 error vs the fp32 reference (rtol 2^-7 / atol 2^-6). Fifth/final campaign op; first one wired on the timed decode path.
evidence:    ENGINETAILOR_MLP_BACKEND=native-swiglu enginetailor.models.qwen3.gate 128 PASS (8/8 stages, top-1 126/128=98.4%) + neg-control PASS + flag-ON decode within 1% (bench_pp_tg) + guard PASS + native CALL_COUNT>0 (probe delta=3 for B in {1,16,64}); runs/qwen3-sm100-ne-swiglu-standalone
source:      runs/qwen3-sm100-ne-swiglu-standalone (task/qwen3-sm100-ne-swiglu-standalone)
date:        2026-07-25
preconditions: an env-selectable backend REGISTRY the model already reads generically (here enginetailor/backends/mlp.py:get, read by model.py:313 self._swiglu = mlp_backends.get(self.mlp_backend)) so registering a new name needs NO model.py edit; a fixed dtype/shape surface (bf16, inter % 8 == 0) so a cubin-only .so needs no runtime JIT; the op is memory-bound so an own vectorized kernel can stay within the 1% flag-ON decode guardrail; correctness is oracle-judged (fp32-accumulated silu(gate)*up), not bitwise vs FlashInfer
model-scope: dense-transformer (any SwiGLU/GeGLU MLP with a concat [gate|up] layout)
transfer: fifth application of standalone-native-operator-c-abi-seam (after qknorm, rope-store, kvstore); the FIRST one wired ON the decode metric path (the four floor ops were prefill-only, so their decode was byte-unchanged by construction) — so the 1% flag-ON decode guardrail is a REAL acceptance bar here, not a formality
---

# SwiGLU activation as a standalone native operator behind a C ABI

**The transferable move.** Fifth application of
[standalone-native-operator-c-abi-seam](standalone-native-operator-c-abi-seam.md)
(after [qknorm-per-head-standalone-c-abi](qknorm-per-head-standalone-c-abi.md),
[rope-kvstore-standalone-c-abi](rope-kvstore-standalone-c-abi.md), and
[kvstore-scatter-standalone-c-abi](kvstore-scatter-standalone-c-abi.md)): take one
more hot op *genuinely torch-free* (own kernel, own `.so`, no
libtorch/tvm-ffi/flashinfer at runtime) without touching the frozen model/oracle,
by dispatching a self-developed CUDA kernel from an **existing backend seam**.
Here the op is the decode-MLP activation `silu(gate) * up` over the half-split
`gate_up`, and the seam is not a call-site `if` but a **backend registry**:
`enginetailor/backends/mlp.py:get` maps a name → activation fn, and `model.py:313` reads
`mlp_backends.get(self.mlp_backend)` generically, so adding `native-swiglu` to the
registry (plus the `MLP_BACKENDS` whitelist that gates `ENGINETAILOR_MLP_BACKEND`) is
guard-clean and `model.py` stays byte-identical.

**Two lessons beyond the four floor ops:**

1. **First op ON the decode metric path.** The four floor ops were prefill-wired,
   so flag-ON decode was byte-unchanged *by construction* and the "within 1%"
   guardrail was a formality. SwiGLU's decode graph calls `self._swiglu(gate_up)`
   directly (`model.py:1797`, `:1934`), so the native kernel actually runs during
   the timed decode. The 1% flag-ON decode guardrail is therefore a **real** bar:
   a slow kernel (e.g. scalar loads, or one CTA/token at B=1 with poor occupancy)
   is a STOP, not a merge. It is met because SwiGLU is memory-bound and the kernel
   emits 128-bit vector memory ops (`LDG.E.128` / `STG.E.128`, one 8-bf16 vector
   per thread) — the same DRAM-bytes-in-minimal-requests budget as FlashInfer's
   `silu_and_mul`.

2. **fp32-accumulate + single-round ⇒ bit-identical to the fp32 reference.**
   Computing sigmoid/silu in fp32 and doing exactly ONE final round to bf16
   reproduces the fp32-accumulated reference `(F.silu(g.float())*u.float()).to(bf16)`
   *exactly* — measured max abs / rel error **0.0** across contiguous and
   row-strided shapes. This is even tighter than the ~1–2 bf16-ULP class of the
   prior ops (which had reductions/rotations), and comfortably inside the stated
   `rtol=2⁻⁷ / atol=2⁻⁶` tolerance. Correctness is still *oracle-judged*, not
   bitwise-vs-FlashInfer (independent transcendental path).

## Why it works (mechanism)

1. **The registry is the seam.** No new call-site `if` is needed: the model
   already selects the activation via `mlp_backends.get(name)`. Register
   `native_swiglu` in `get()` and add `native-swiglu` to `MLP_BACKENDS` (the
   `ENGINETAILOR_MLP_BACKEND` whitelist in `enginetailor/backends/__init__.py`, else the env value
   silently falls back to the default and the kernel is never hit). Both edits are
   in `enginetailor/backends/*` — not guard-protected — so `model.py` is byte-identical
   (guard PASS). Selecting the backend IS the opt-in; default stays
   `flashinfer-swiglu`.

2. **Memory-bound ⇒ 128-bit vectorized elementwise.** Per
   [native-elementwise-256bit-vectorization](native-elementwise-256bit-vectorization.md)
   the game is L1 request count. Each thread moves one `uint4` (8 bf16) from the
   gate region, one from the up region, and stores one to `out`; `inter % 8 == 0`
   (9728 = 1216·8) so there is no ragged tail. A 2-D grid (`blockIdx.y == row`)
   avoids a per-thread divide. gate at column `j`, up at column `inter + j` in the
   same row (concat `[gate|up]` layout) — both 16-byte aligned because the row
   base is 32-byte aligned and `inter·2` is a multiple of 16.

3. **fp32 silu, single round.** `siluf(x) = x / (1 + expf(-x))` in fp32,
   `out = __float22bfloat162_rn(silu(g)*u)`. `expf` (not `__expf`) keeps
   reference-faithful precision; the transcendental cost is hidden behind the
   loads. One round to bf16 ⇒ bit-identical to the fp32 reference.

4. **Cubin-only `.so` + ctypes** — identical boundary to the prior operators
   (objdump NEEDED = libcudart + libc/libstdc++/libgcc_s; nm -D -u resolves to
   `@libcudart.so.13` + glibc; a clean-child `/proc/self/maps` probe loads + calls
   the ABI with no torch/c10/tvm-ffi/flashinfer/sgl mapped). The ABI carries raw
   device ptrs + **element** shapes/strides + a dtype enum + `cudaStream_t`.

## Steps

Same 5 steps as the parent. Deltas for a decode-path activation:
1. Descriptor carries `gate_up` (raw ptr), `out` (raw ptr), `n_rows`, `inter`,
   `in_row_stride`, `out_row_stride` (elements), and a dtype enum. The adapter
   collapses leading dims into rows but **preserves the original leading shape**
   for the returned tensor (`out.shape == gate_up.shape[:-1] + (inter,)`), and
   falls back (`NativeUnavailable`) on non-bf16 / odd last dim / `inter % 8 != 0`
   / non-unit last-dim stride / row stride not a multiple of 8.
2. Judge against the fp32-accumulated reference within a stated bf16 tolerance —
   here the error is 0.0, but STATE the tolerance (`rtol=2⁻⁷, atol=2⁻⁶`), do not
   claim bitwise-vs-OSS.
3. Reach the seam by selecting `ENGINETAILOR_MLP_BACKEND=native-swiglu`; confirm the kernel
   is genuinely hit with `native_swiglu.CALL_COUNT` (bumps only on a real native
   dispatch, never on fallback). Verify flag-ON decode is within 1% of the default
   with the contract benchmark, not just the gate's own timing line.

## Gotchas

- Inherit every gotcha from the parent recipes (no root `.py`/`.so`; never
  `torch.ops.load_library`; first launch during eager warmup; no alloc/sync in the
  C entry point).
- **The whitelist is a second, easy-to-miss edit.** `ENGINETAILOR_MLP_BACKEND` is validated
  against `MLP_BACKENDS`; register the name in `get()` AND the tuple, or the env
  var silently resolves to the default and your kernel is never dispatched (the
  gate would still PASS — on the *default* kernel — masking the miss). `CALL_COUNT`
  is the guard against this false pass.
- **This op is timed.** Unlike the prefill-only floor ops, a decode WIN is
  *possible in principle* but not claimed (one memory-bound op ≈ FlashInfer); the
  class is ENABLE substrate and the bar is "flag-ON decode within 1% of default".
  Report the contract benchmark (bench_pp_tg TG@4k/8k), not only the gate line.
- **Preserve the leading shape.** Reshaping `gate_up` to `(-1, last)` before
  allocating `out` collapses a 3-D `(B,T,·)` input to 2-D output; allocate `out`
  from the *original* `shape[:-1] + (inter,)` and use a 2-D *view* only for the
  kernel dispatch.
- **expf vs __expf.** The fast intrinsic `__expf` would drift from the reference
  and can nudge a bf16 result off by a ULP; use `expf` — it is free here (memory-
  bound).

## Transfer: APXInf Qwen3.8/RTX4090 row-aware M64

An independent implementation over `[64, 2*17408]` was bitwise equal, reduced
64 launches to one at 41.792x, and previously recovered 0.0987391 s TTFT. After
later engine wins lowered accepted TTFT to 1.272697054 s, node-level nsys still
measured 0.068116412 s activation over 69,632 launches. The 41.792x ratio
projects 0.066486 s recovery, narrowly above the new 0.063634853 s floor. The
candidate is therefore re-qualified, but deferred behind the new single-GPU
128K context campaign; do not confuse eligibility with promotion.
