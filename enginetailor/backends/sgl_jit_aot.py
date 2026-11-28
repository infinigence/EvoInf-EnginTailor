"""tvm-ffi-free runtime loader for the AOT-compiled SGL JIT ops.

This module is the **runtime** half of the Phase-1 AOT bring-up. It loads the
prebuilt shared object produced by ``vendor/sgl_jit_aot/build_aot.py`` with
``torch.ops.load_library`` and dispatches the four ops through the resulting
``torch.ops.enginetailor_sgl_jit_aot`` namespace.

Crucially it imports **only torch** — never ``tvm_ffi``, ``ninja``, or ``nvcc`` — so
that with ``ENGINETAILOR_SGL_JIT_AOT=1`` and the prebuilt ``.so`` present, the runtime-JIT
toolchain (apache-tvm-ffi / ninja / CUDA nvcc·nvvm·tileiras) is not needed at
startup. The kernels are the *same* ``.cuh`` compiled with the *same* flags, so their
outputs are bitwise-identical to the JIT path (proven by ``tests/test_sgl_jit_aot.py``).

Env kill switch ``ENGINETAILOR_SGL_JIT_AOT`` (default OFF). When OFF, or when the prebuilt
``.so`` is absent / the requested (op, combo) is not one of the compiled ones, callers
fall back to the byte-for-byte current JIT path. Override the artifact location with
``ENGINETAILOR_SGL_JIT_AOT_SO``.

VERDICT (ENABLE): durable substrate. Adds an env-gated, default-OFF AOT path with a
graceful JIT fallback; changes packaging/load mechanism only, not kernel math.
"""

from __future__ import annotations

import functools
import os
import pathlib

import torch

_ARTIFACT_REL = pathlib.Path("prebuilt") / "sm_100" / "libenginetailor_sgl_jit_aot.so"
_VENDOR_ROOT = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "sgl_jit_aot"

# The exact template instantiations compiled into the artifact (see build_aot.py
# COMBOS / the JIT cache keys). A requested call is served by AOT only when it matches
# one of these; anything else falls back to the JIT path.
_RMSNORM_CAST = False
_QK_HEAD_DIM = 128
_ROPE_DIM = 128
_ROPE_NEOX = True
_KV_ROW_BYTES = 2048


class AOTUnavailable(RuntimeError):
    """The AOT path cannot serve this call; caller should fall back to JIT."""


def _artifact_path() -> pathlib.Path:
    override = os.environ.get("ENGINETAILOR_SGL_JIT_AOT_SO")
    if override:
        return pathlib.Path(override).expanduser()
    return _VENDOR_ROOT / _ARTIFACT_REL


@functools.lru_cache(maxsize=1)
def _load() -> bool:
    """Load the prebuilt library exactly once. Returns True on success.

    Imports only torch (torch.ops.load_library -> ctypes dlopen of a torch custom-op
    library). Never imports tvm_ffi / ninja / nvcc.
    """
    so = _artifact_path()
    if not so.is_file():
        return False
    # sm_100 artifact only — refuse to load on a different arch rather than run
    # a mismatched cubin.
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        if major != 10:
            return False
    torch.ops.load_library(str(so))
    return hasattr(torch.ops, "enginetailor_sgl_jit_aot")


@functools.lru_cache(maxsize=1)
def _flag_on() -> bool:
    return os.environ.get("ENGINETAILOR_SGL_JIT_AOT", "0").lower() in {"1", "true", "yes", "on"}


def enabled() -> bool:
    """True iff the kill switch is ON and the prebuilt library loaded successfully."""
    if not _flag_on():
        return False
    try:
        return _load()
    except Exception:  # noqa: BLE001 — any load failure => graceful JIT fallback
        return False


def availability() -> dict:
    """Diagnostic snapshot for RESULT / the startup-import proof (no side effects)."""
    so = _artifact_path()
    info = {
        "flag_on": _flag_on(),
        "artifact": str(so),
        "artifact_present": so.is_file(),
    }
    try:
        info["loaded"] = _load()
    except Exception as exc:  # noqa: BLE001
        info["loaded"] = False
        info["error"] = repr(exc)
    info["enabled"] = enabled()
    return info


# --- op dispatch (each raises AOTUnavailable when the combo is not compiled) --------

def fused_add_rmsnorm(input, residual, weight, eps, cast_x_before_out_mul):  # noqa: A002
    if cast_x_before_out_mul != _RMSNORM_CAST or input.dtype is not torch.bfloat16:
        raise AOTUnavailable("fused_add_rmsnorm combo not compiled")
    torch.ops.enginetailor_sgl_jit_aot.fused_add_rmsnorm(input, residual, weight, eps)


def qknorm(q, k, q_weight, k_weight, eps, head_dim):
    if head_dim != _QK_HEAD_DIM or q.dtype is not torch.bfloat16:
        raise AOTUnavailable("qknorm combo not compiled")
    torch.ops.enginetailor_sgl_jit_aot.qknorm(q, k, q_weight, k_weight, eps)


def rope(q, k, cos_sin_cache, positions, is_neox, rope_dim):
    if is_neox != _ROPE_NEOX or rope_dim != _ROPE_DIM or q.dtype is not torch.bfloat16:
        raise AOTUnavailable("rope combo not compiled")
    torch.ops.enginetailor_sgl_jit_aot.rope(q, k, cos_sin_cache, positions)


def rope_store(q, k, v, k_cache, v_cache, cos_sin_cache, positions, out_loc,
               is_neox, rope_dim):
    if is_neox != _ROPE_NEOX or rope_dim != _ROPE_DIM or q.dtype is not torch.bfloat16:
        raise AOTUnavailable("rope_store combo not compiled")
    # Mirror the JIT wrapper's v.view_as(k) contract.
    torch.ops.enginetailor_sgl_jit_aot.rope_store(
        q, k, v.view_as(k), k_cache, v_cache, cos_sin_cache, positions, out_loc
    )


def store_cache(k, v, k_cache, v_cache, indices, row_bytes, num_split, size_limit):
    if row_bytes != _KV_ROW_BYTES:
        raise AOTUnavailable("store_cache combo not compiled")
    torch.ops.enginetailor_sgl_jit_aot.store_cache(
        k, v, k_cache, v_cache, indices, num_split, size_limit
    )
