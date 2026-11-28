"""The narrow SGL JIT operation surface used by the Qwen3 runtime.

Each op is dispatched to the env-gated AOT path (``ENGINETAILOR_SGL_JIT_AOT``, default OFF;
see ``sgl_jit_aot``) when it is enabled and the requested (op, combo) was compiled
ahead of time; otherwise it falls back byte-for-byte to the runtime-JIT path below.
The AOT kernels are the same ``.cuh`` compiled with the same flags, so the outputs are
bitwise-identical (``tests/test_sgl_jit_aot.py``).
"""

from __future__ import annotations

import torch

from . import (
    native_kvstore,
    native_qknorm,
    native_rmsnorm_a,
    native_rope_store,
    rmsnorm_native_b,
    sgl_jit_aot,
)
from .sgl_jit_runtime import (
    bind_kernel_path_for_plan,
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


def bind_plan_compatibility(*, require_jit_assets: bool) -> None:
    """Freeze every environment-gated fallback before plan-aware execution.

    Plan-aware Qwen currently rejects these candidate-native/AOT arms, so all
    of them must bind OFF. Their flag readers are process-cached; priming them
    here makes later kernel dispatch independent of ambient environment
    mutations. Resolve the qualified JIT source root at startup whenever the
    plan will use a JIT-backed operation.
    """
    unexpected = [
        name
        for name, backend in (
            ("ENGINETAILOR_RMSNORM_NATIVE_A", native_rmsnorm_a),
            ("ENGINETAILOR_RMSNORM_NATIVE_B", rmsnorm_native_b),
            ("ENGINETAILOR_QKNORM_NATIVE", native_qknorm),
            ("ENGINETAILOR_ROPE_STORE_NATIVE", native_rope_store),
            ("ENGINETAILOR_KVSTORE_NATIVE", native_kvstore),
            ("ENGINETAILOR_SGL_JIT_AOT", sgl_jit_aot),
        )
        if backend._flag_on()
    ]
    if unexpected:
        raise RuntimeError(
            "plan-aware Qwen encountered an already-bound legacy backend: "
            + ", ".join(unexpected)
        )
    if require_jit_assets:
        bind_kernel_path_for_plan()


def is_supported_jit_fused_add_rmsnorm_hidden_size(hidden_size: int) -> bool:
    return hidden_size > 0 and hidden_size % 16 == 0 and hidden_size <= 8192


def preflight_fused_add_rmsnorm(dtype: torch.dtype) -> bool:
    """Compile/load the exact add-norm module before plan startup succeeds."""
    try:
        _fused_add_module(dtype, False)
        return True
    except Exception:
        return False


def preflight_qk_rope_store(
    mode: str,
    *,
    head_dim: int,
    kv_row_bytes: int,
    dtype: torch.dtype,
) -> bool:
    """Compile/load every SGL JIT module reachable under a fixed mode policy."""
    modes = (
        {"full", "rope_store"}
        if mode == "auto"
        else {mode}
    )
    try:
        if modes & {"full", "qknorm"}:
            _qknorm_module(head_dim, dtype)
        if modes & {"full", "rope", "rope_store"}:
            _rope_module(True, head_dim, dtype)
        if "store" in modes:
            _kvcache_module(kv_row_bytes)
        return True
    except Exception:
        return False


@cache_once
def _fused_add_module(dtype: torch.dtype, cast_before_mul: bool):
    arguments = make_cpp_args(cast_before_mul, dtype)
    return load_jit(
        "fused_add_rmsnorm",
        *arguments,
        cuda_files=["elementwise/fused_add_rmsnorm.cuh"],
        cuda_wrappers=[
            (
                "fused_add_rmsnorm",
                f"FusedAddRMSNormKernel<{arguments}>::run",
            )
        ],
    )


def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    cast_x_before_out_mul: bool = False,
) -> None:
    # Env-gated standalone native operator (candidate A), highest priority when
    # ENGINETAILOR_RMSNORM_NATIVE_A=1 and its torch-free .so loads. Default OFF => this
    # branch is skipped before any dlopen and the path below is byte-unchanged.
    # Any shape/dtype/launch mismatch raises NativeUnavailable => fall through.
    if native_rmsnorm_a.enabled():
        try:
            native_rmsnorm_a.fused_add_rmsnorm(
                input, residual, weight, eps, cast_x_before_out_mul
            )
            return
        except native_rmsnorm_a.NativeUnavailable:
            pass
    # Candidate B: env-gated (ENGINETAILOR_RMSNORM_NATIVE_B, default OFF) standalone
    # torch-free native kernel. PRIORITY when BOTH flags are set: A before B — A
    # is the incumbent (already merged) and also serves the
    # cast_x_before_out_mul=True case, so with both ON A wins and this branch is
    # only reached when A is OFF/unavailable. B serves only
    # cast_x_before_out_mul=False; any NativeUnavailable (flag off, wrong
    # arch/dtype/shape, .so absent) falls through to the AOT/JIT path so the
    # default path is byte-unchanged. The native math is oracle-judged, not the
    # SGL twin's; it is only reached with the flag ON.
    if not cast_x_before_out_mul and rmsnorm_native_b.enabled():
        try:
            rmsnorm_native_b.fused_add_rmsnorm(input, residual, weight, eps)
            return
        except rmsnorm_native_b.NativeUnavailable:
            pass
    if sgl_jit_aot.enabled():
        try:
            sgl_jit_aot.fused_add_rmsnorm(
                input, residual, weight, eps, cast_x_before_out_mul
            )
            return
        except sgl_jit_aot.AOTUnavailable:
            pass
    module = _fused_add_module(input.dtype, cast_x_before_out_mul)
    module.fused_add_rmsnorm(input, residual, weight, eps)


@cache_once
def _qknorm_module(head_dim: int, dtype: torch.dtype):
    arguments = make_cpp_args(head_dim, is_arch_support_pdl(), dtype)
    return load_jit(
        "qknorm",
        *arguments,
        cuda_files=["elementwise/qknorm.cuh"],
        cuda_wrappers=[("qknorm", f"QKNormKernel<{arguments}>::run")],
    )


def fused_inplace_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    head_dim: int = 0,
) -> None:
    hd = head_dim or q.size(-1)
    # Env-gated standalone native operator (ENGINETAILOR_QKNORM_NATIVE, default OFF),
    # highest priority when its torch-free .so loads. Default OFF => this branch
    # is skipped before any dlopen and the path below is byte-unchanged. Any
    # shape/dtype/launch mismatch raises NativeUnavailable => fall through to the
    # existing AOT/JIT qknorm. The native math is oracle-judged (per-head
    # rmsnorm.reference), not the SGL kernel's; only reached with the flag ON.
    if native_qknorm.enabled():
        try:
            native_qknorm.fused_inplace_qknorm(
                q, k, q_weight, k_weight, eps, head_dim=hd
            )
            return
        except native_qknorm.NativeUnavailable:
            pass
    if sgl_jit_aot.enabled():
        try:
            sgl_jit_aot.qknorm(q, k, q_weight, k_weight, eps, hd)
            return
        except sgl_jit_aot.AOTUnavailable:
            pass
    module = _qknorm_module(hd, q.dtype)
    module.qknorm(q, k, q_weight, k_weight, eps)


@cache_once
def _rope_module(is_neox: bool, rope_dim: int, dtype: torch.dtype):
    arguments = make_cpp_args(is_neox, rope_dim, is_arch_support_pdl(), dtype)
    return load_jit(
        "fused_rope",
        *arguments,
        cuda_files=["elementwise/rope.cuh"],
        cuda_wrappers=[
            ("run_rope", f"FusedRopeKernel<{arguments}>::run"),
            ("run_rope_store", f"FusedRopeKernel<{arguments}>::run_fused"),
        ],
    )


def apply_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    rope_dim: int = 0,
) -> None:
    rope_dim = rope_dim or cos_sin_cache.size(-1)
    if sgl_jit_aot.enabled():
        try:
            sgl_jit_aot.rope(q, k, cos_sin_cache, positions, is_neox, rope_dim)
            return
        except sgl_jit_aot.AOTUnavailable:
            pass
    _rope_module(is_neox, rope_dim, q.dtype).run_rope(
        q, k, cos_sin_cache, positions
    )


def apply_rope_inplace_with_kvcache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    *,
    is_neox: bool,
    rope_dim: int = 0,
) -> None:
    rope_dim = rope_dim or cos_sin_cache.size(-1)
    # Env-gated standalone native operator (ENGINETAILOR_ROPE_STORE_NATIVE, default OFF),
    # highest priority when its torch-free .so loads. Default OFF => this branch
    # is skipped before any dlopen and the path below is byte-unchanged. Any
    # shape/dtype/launch mismatch raises NativeUnavailable => fall through to the
    # existing AOT/JIT run_rope_store. The native RoPE is oracle-judged
    # (rope.qk_reference), the KV-store bitwise-exact; only reached with the flag
    # ON (batched-prefill rope_store seam; exercised by the gate under
    # ENGINETAILOR_BP_SGL_QK_FUSE=0 which disables the fused megakernel).
    if native_rope_store.enabled():
        try:
            native_rope_store.apply_rope_inplace_with_kvcache(
                q, k, v, k_cache, v_cache, cos_sin_cache, positions, out_loc,
                is_neox=is_neox, rope_dim=rope_dim,
            )
            return
        except native_rope_store.NativeUnavailable:
            pass
    if sgl_jit_aot.enabled():
        try:
            sgl_jit_aot.rope_store(
                q, k, v, k_cache, v_cache, cos_sin_cache, positions, out_loc,
                is_neox, rope_dim,
            )
            return
        except sgl_jit_aot.AOTUnavailable:
            pass
    _rope_module(is_neox, rope_dim, q.dtype).run_rope_store(
        q,
        k,
        v.view_as(k),
        k_cache,
        v_cache,
        cos_sin_cache,
        positions,
        out_loc,
    )


@cache_once
def _kvcache_module(row_bytes: int):
    arguments = make_cpp_args(row_bytes, is_arch_support_pdl())
    return load_jit(
        "kvcache",
        *arguments,
        cuda_files=["elementwise/kvcache.cuh"],
        cuda_wrappers=[
            ("store_cache", f"StoreKVCacheKernel<{arguments}>::run")
        ],
    )


def store_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    row_bytes: int = 0,
    num_split: int = 0,
    size_limit: int = 0,
) -> None:
    row_bytes = row_bytes or k.shape[-1] * k.element_size()
    if num_split <= 0:
        num_split = 4 if row_bytes % 2048 == 0 else (
            2 if row_bytes % 1024 == 0 else 1
        )
    if size_limit <= 0:
        size_limit = k_cache.shape[0]
    # Env-gated standalone native operator (ENGINETAILOR_KVSTORE_NATIVE, default OFF),
    # highest priority when its torch-free .so loads. Default OFF => this branch
    # is skipped before any dlopen and the path below is byte-unchanged. Any
    # shape/dtype/launch mismatch raises NativeUnavailable => fall through to the
    # existing AOT/JIT store_cache. store_cache is a pure scatter, so the native
    # KV write is BITWISE-EXACT (k_cache[indices]==k, v_cache[indices]==v, no
    # other row touched); only reached with the flag ON (batched-prefill store
    # seam, exercised by the gate under ENGINETAILOR_BP_SGL_MODE=store).
    if native_kvstore.enabled():
        try:
            native_kvstore.store_cache(
                k, v, k_cache, v_cache, indices,
                row_bytes=row_bytes, num_split=num_split, size_limit=size_limit,
            )
            return
        except native_kvstore.NativeUnavailable:
            pass
    if sgl_jit_aot.enabled():
        try:
            sgl_jit_aot.store_cache(
                k, v, k_cache, v_cache, indices, row_bytes, num_split, size_limit
            )
            return
        except sgl_jit_aot.AOTUnavailable:
            pass
    _kvcache_module(row_bytes).store_cache(
        k, v, k_cache, v_cache, indices, num_split, size_limit
    )
