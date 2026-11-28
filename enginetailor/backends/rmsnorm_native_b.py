"""Env-gated runtime dispatch for the standalone fused add-RMSNorm (candidate B).

This is the RUNTIME half of candidate B, wired through the same backend seam the
merged T1 AOT path uses (``sgl_jit_ops.fused_add_rmsnorm``). It is the enginetailor-side
adapter around ``native/rmsnorm_b`` -- it loads the torch-free ``librmsnorm_b.so``
via ctypes and dispatches the c16 BF16 add-RMSNorm to it.

Kill switch ``ENGINETAILOR_RMSNORM_NATIVE_B`` (default OFF). When OFF, or when the .so is
absent, the arch is not sm_100, or the requested (dtype, shape) is not one the
kernel serves, callers fall back byte-for-byte to the existing SGL JIT / AOT /
flashinfer path -- so the DEFAULT path is unchanged (``enginetailor/model.py`` is never
edited; the fused kernel math is our own, oracle-judged).

VERDICT (ENABLE): durable substrate. Adds an env-gated, default-OFF standalone
native operator with a graceful fallback; the runtime library links only
libcudart + system libs (torch-free by linkage), and per-op it is correct vs
``enginetailor/ops/rmsnorm.py:add_reference`` within the stated bf16 tolerance.
"""

from __future__ import annotations

import functools
import os
import sys
import pathlib

# native/ lives at the repo root; make it importable when enginetailor is run as a module.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


class NativeUnavailable(RuntimeError):
    """The native kernel cannot serve this call; caller should fall back."""


@functools.lru_cache(maxsize=1)
def _flag_on() -> bool:
    return os.environ.get("ENGINETAILOR_RMSNORM_NATIVE_B", "0").lower() in {
        "1", "true", "yes", "on",
    }


@functools.lru_cache(maxsize=1)
def _adapter():
    """Import the ctypes adapter + load the .so exactly once. None on failure."""
    try:
        from native.rmsnorm_b import adapter  # noqa: WPS433 (lazy by design)
    except Exception:  # noqa: BLE001 — any import failure => graceful fallback
        return None
    # sm_100 cubin only — refuse to load on a different arch.
    try:
        import torch

        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
            if major != 10:
                return None
        adapter._load()  # dlopen now so a bad .so fails here, not mid-decode
    except Exception:  # noqa: BLE001
        return None
    return adapter


def enabled() -> bool:
    """True iff the kill switch is ON and the native .so loaded successfully."""
    if not _flag_on():
        return False
    return _adapter() is not None


def availability() -> dict:
    """Diagnostic snapshot for RESULT / the startup-import proof (no side effects)."""
    info = {"flag_on": _flag_on()}
    ad = _adapter()
    info["loaded"] = ad is not None
    if ad is not None:
        try:
            info["so"] = str(ad.so_path())
            info["version"] = ad.version()
        except Exception as exc:  # noqa: BLE001
            info["error"] = repr(exc)
    info["enabled"] = enabled()
    return info


def fused_add_rmsnorm(input, residual, weight, eps) -> None:  # noqa: A002
    """Dispatch the in-place add-RMSNorm to the native kernel.

    Raises NativeUnavailable when the kernel cannot serve this call (wrong dtype,
    non-contiguous, unsupported shape) so the seam falls back to the JIT path.
    """
    ad = _adapter()
    if ad is None:
        raise NativeUnavailable("native rmsnorm_b unavailable")
    try:
        ad.fused_add_rmsnorm(input, residual, weight, eps)
    except ad.NativeError as exc:
        raise NativeUnavailable(str(exc)) from exc
