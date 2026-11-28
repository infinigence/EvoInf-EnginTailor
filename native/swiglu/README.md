# native/swiglu — standalone SwiGLU activation (5th / final campaign native op)

The **fifth and final** self-developed standalone native-engine operator,
originally qualified for Qwen3-4B / SM100 (sm_100) and source-rebuilt for
Wall-OSS-0.5 / Jetson AGX Thor (sm_110), built with the proven
guard-clean C-ABI-seam pattern that landed the standalone RMSNorm A/B, the
per-head q/k-RMSNorm operator, the fused NeoX RoPE + KV-store operator, and the
bare KV store_cache scatter. Owner-directed final slot (2026-07-25): one more op
beyond the four floor seam ops — SwiGLU, chosen over a GEMM because it is
memory-bound (plausibly within the 1% flag-ON decode guardrail) and oracle-clean.

## What it is

The decode-MLP **activation** `silu(gate) * up` over the half-split `gate_up`
tensor (the pointwise stage after the `gate_up` GEMM, before the `down` GEMM):

```
inter = gate_up.shape[-1] // 2                 # intermediate_size
gate  = gate_up[:, :inter]                     # concat [gate | up] layout
up    = gate_up[:, inter:]
out[r, j] = bf16( (g * sigmoid(g)) * u )       # g = fp32(gate[r,j]), u = fp32(up[r,j])
```

Fixed Qwen3-4B shapes: `gate_up` is `(N, 2·9728)` bf16, `out` is `(N, 9728)` bf16
(`intermediate_size = 9728`); `N` is the token count (decode B∈{1,16,64};
static-batched N up to a few thousand). This matches
`enginetailor/backends/mlp.py:torch_swiglu` and the `model.py` oracle `F.silu(gate)*up` —
but the runtime `.so` shares nothing with FlashInfer/SGL: it is our own CUDA
source.

## One correctness class: oracle-judged bf16 tolerance

silu is a transcendental, so correctness is **oracle-judged** against an
fp32-accumulated reference `(F.silu(gate.float()) * up.float()).to(bf16)` within a
stated bf16 tolerance (`rtol = 2⁻⁷`, `atol = 2⁻⁶`), **not** bitwise vs FlashInfer
(an independent kernel has its own transcendental/rounding path). Because the
kernel accumulates sigmoid/silu in **fp32** and does a **single final round** to
bf16 — exactly the reference formula — the measured error is **0.0** (bit-
identical to the fp32 reference) across the real contiguous and row-strided shapes
(`tests/test_native_swiglu.py`).

## On the decode metric path (unlike the four floor ops)

The four prior ops were prefill-wired, so flag-ON decode was byte-unchanged by
construction. **This op is different**: the graph-decode path calls
`self._swiglu(gate_up)` directly (`enginetailor/model.py:1797`, `:1934`), so the native
kernel runs *on the decode metric path*. Acceptance therefore requires flag-ON
decode **within 1%** of the default backend — a slow kernel that blows the
guardrail is a STOP, not a merge. The kernel is memory-bound; it uses 128-bit
vectorized loads/stores (`LDG.E.128` / `STG.E.128`, one 8-bf16 vector per thread)
so it moves the same DRAM bytes as FlashInfer's `silu_and_mul` in the same L1
request budget.

## The dependency boundary (the point of the campaign)

The runtime `.so` links only `libcudart` + `libc`/`libstdc++`/`libgcc_s` + the
NVIDIA driver — **no** `libtorch*` / `libc10*` / `libtvm_ffi*` / `libflashinfer*`
/ `sgl*`. A stable C ABI (`include/enginetailor_swiglu.h`) carries only raw device
pointers + **element** shapes/strides + a dtype enum + a `cudaStream_t` (as
`void*`). torch appears ONLY in the ctypes adapter
(`enginetailor/backends/native_swiglu.py`) — *dispatch-time* use in the calling process,
never a link dep. Proven four ways: `objdump -p`, `nm -D -u`, a clean-child
`/proc/self/maps` probe (a torch-free process loads + calls the ABI), and the
`tests/test_native_swiglu.py` linkage assertions.

## Layout

```
native/swiglu/
  include/enginetailor_swiglu.h                  # frozen C ABI (ABI version 1)
  src/swiglu.cu                          # our own 128-bit-vectorized fp32-silu kernel
  build.sh                               # nvcc -> target-specific cubin-only .so
  prebuilt/sm_100/libenginetailor_swiglu.so      # committed artifact (SASS cubin embedded)
  prebuilt/sm_100/provenance.txt         # nvcc/ptxas versions, flags, sha256, objdump/nm, SASS
  prebuilt/sm_110/libenginetailor_swiglu.so      # Thor artifact, source-built with CUDA 13.0
  prebuilt/sm_110/provenance.txt         # SM110 resources, deps, arch, and SASS receipts
```

## Build

```
bash native/swiglu/build.sh                    # default SM100 sm_100
ENGINETAILOR_SWIGLU_ARCH=sm_110 bash native/swiglu/build.sh  # Jetson AGX Thor
```

Each cubin is embedded with matching compute/code architecture, so the runtime
never invokes the toolchain. The adapter selects only the artifact matching the
live CUDA compute capability; unsupported devices fail closed.

## Runtime wiring

Selected by `ENGINETAILOR_MLP_BACKEND=native-swiglu` — `enginetailor/backends/mlp.py` registers
`native_swiglu` in `get()`, and `model.py:313` reads
`mlp_backends.get(self.mlp_backend)` **generically**, so `enginetailor/model.py` is
byte-identical (guard PASS). Selecting the backend IS the opt-in; the default
stays `flashinfer-swiglu`. The loader dlopen's the `.so` with ctypes; any
missing-artifact / arch-mismatch / unsupported-shape case raises
`NativeUnavailable` and the backend falls back to the default `silu_and_mul` — a
pure accelerator, never a correctness dependency. Override the artifact path with
`ENGINETAILOR_SWIGLU_NATIVE_SO`. A monotonic `CALL_COUNT` proves the native kernel was
really exercised (not silently fallen back).

For the qualified Wall-OSS/Thor composition, the absent-`ENGINETAILOR_WALLOSS_VARIANT`
default is `fixed_index_capture_native_gqa_swiglu`. Set
`ENGINETAILOR_WALLOSS_VARIANT=fixed_index_capture_native_gqa` to restore the accepted
native-GQA path without native SwiGLU dispatch.

## Correctness / acceptance

Oracle-judged bf16 tolerance (measured 0.0 error vs the fp32 reference). Accepted
only when `ENGINETAILOR_MLP_BACKEND=native-swiglu python -m enginetailor.models.qwen3.gate 128` prints GATE PASS
(top-1 ≥ 98%) + negative control PASS + flag-ON decode within 1% of the default,
with the native `CALL_COUNT` proving the kernel was really exercised, and
`orchestrate.guard` PASS (`enginetailor/model.py` byte-identical).
