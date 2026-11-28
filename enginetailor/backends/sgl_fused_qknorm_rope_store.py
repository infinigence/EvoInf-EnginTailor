"""enginetailor JIT wrapper for the fused QK-RMSNorm + RoPE + KV-store batched-prefill
kernel (TASK qwen3-4b-sm100-bf16-qknorm-rope-store-fuse).

Materialize/vendor pattern: the CUDA source lives in the repo
(enginetailor/kernels/qknorm_rope_store/fused_qknorm_rope_store.cuh) but is compiled with
SGLang's own `load_jit` so it reuses the vendored sgl_kernel/* headers and the
tvm-ffi build cache. `load_jit` joins each cuda_files entry under KERNEL_PATH/csrc;
because we pass an ABSOLUTE path, pathlib discards the prefix and uses our file
directly, while `<sgl_kernel/...>` angle includes still resolve from the SGLang
include dir. The source-content hash tracks our .cuh so an edit rebuilds cleanly.

Contract mirrors sgl_jit_rope.apply_rope_inplace_with_kvcache plus the qknorm
weights: one kernel does inplace q/k RMSNorm -> NeoX RoPE (shared float32 cos/sin
cache, byte-exact) -> store rotated K and raw V into the flattened cache slots.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

import torch

_CUH = pathlib.Path(__file__).resolve().parents[1] / "kernels" / "qknorm_rope_store" / "fused_qknorm_rope_store.cuh"

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Module-level cache keyed on (is_neox, rope_dim, dtype). MUST live at import
# scope: load_jit re-loads the prebuilt .so from disk on every call (~2.4 ms),
# so a per-call cache would defeat the whole fusion. Compile/load once, reuse.
_MODULE_CACHE: dict = {}


def _module(is_neox: bool, rope_dim: int, dtype: torch.dtype):
    key = (bool(is_neox), int(rope_dim), dtype)
    mod = _MODULE_CACHE.get(key)
    if mod is None:
        from .sgl_jit_runtime import is_arch_support_pdl, load_jit, make_cpp_args

        args = make_cpp_args(is_neox, rope_dim, is_arch_support_pdl(), dtype)
        mod = load_jit(
            "fused_qknorm_rope_store",
            *args,
            cuda_files=[str(_CUH)],
            cuda_wrappers=[
                ("run_qknorm_rope_store", f"FusedQKNormRopeStoreKernel<{args}>::run"),
            ],
        )
        _MODULE_CACHE[key] = mod
    return mod


def can_use(is_neox: bool, rope_dim: int, dtype: torch.dtype) -> bool:
    """True if the fused kernel compiles for this (style, head_dim, dtype)."""
    try:
        _module(is_neox, rope_dim, dtype)
        return True
    except Exception:
        return False


def apply_qknorm_rope_store(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    eps: float,
    *,
    is_neox: bool = True,
    rope_dim: int = 0,
) -> None:
    """Fused inplace q/k RMSNorm + RoPE + KV-cache store.

    Args mirror sgl_jit_rope.apply_rope_inplace_with_kvcache, with q_weight /
    k_weight ([rope_dim] bf16) the RMSNorm weights applied to q and k heads
    BEFORE the rotation. q/k are mutated in place; the rotated K and the raw V are
    written into k_cache/v_cache at the out_loc rows.
    """
    rope_dim = rope_dim or cos_sin_cache.size(-1)
    v = v.view_as(k)
    module = _module(is_neox, rope_dim, q.dtype)
    module.run_qknorm_rope_store(
        q, k, v, k_cache, v_cache, q_weight, k_weight,
        cos_sin_cache, positions, out_loc, float(eps),
    )
