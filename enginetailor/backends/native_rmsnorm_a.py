"""ctypes runtime loader + torch adapter for the standalone native fused
add-RMSNorm operator (candidate A).

This module is the **runtime** half of the native-engine candidate A. It dlopen's
the prebuilt, torch-free ``native/rmsnorm_a/prebuilt/sm_100/libenginetailor_rmsnorm_a.so``
with :mod:`ctypes` (NOT ``torch.ops.load_library`` — that pulls a torch custom-op
registration) and dispatches ``fused_add_rmsnorm`` across the frozen C ABI
(``native/rmsnorm_a/include/enginetailor_rmsnorm_a.h``): raw device pointers + shape/stride
+ a dtype enum + a ``cudaStream_t`` (as ``void*``). No torch/tvm-ffi type crosses
the boundary; the library itself links only libcudart + libc/libstdc++/libgcc_s +
the driver (proven by ``objdump -p`` / ``nm -D -u`` in the build provenance and by
``tests/test_native_rmsnorm_a.py``).

The adapter reads ``tensor.data_ptr()`` and ``torch.cuda.current_stream().cuda_stream``
to feed the ABI — that is a *test/dispatch-time* use of torch in the calling
process, explicitly allowed; "standalone" is about what the .so LINKS.

Env kill switch ``ENGINETAILOR_RMSNORM_NATIVE_A`` (default OFF). When OFF, :func:`enabled`
short-circuits before any dlopen, so the default add-RMSNorm path (SGL AOT/JIT /
FlashInfer) is byte-unchanged. Override the artifact location with
``ENGINETAILOR_RMSNORM_NATIVE_A_SO``. Any load/shape/dtype/launch problem raises
:class:`NativeUnavailable`, and the seam falls back to the existing path — the
operator is a pure accelerator, never a correctness dependency.

VERDICT (ENABLE): durable substrate. A self-developed, torch-free standalone
operator + stable C ABI, env-gated default-OFF with a graceful fallback. Named
consumer = candidate B / the full native decode table. Not a latency win on its
own (one op, wired on the gate-exercised batched-prefill add-RMSNorm).
"""

from __future__ import annotations

import ctypes
import functools
import os
import pathlib

import torch

# --- ABI mirror (must match native/rmsnorm_a/include/enginetailor_rmsnorm_a.h) ----------

_ABI_VERSION = 1
_DT_BF16 = 0  # enginetailor_dtype_t

_ARTIFACT_REL = pathlib.Path("prebuilt") / "sm_100" / "libenginetailor_rmsnorm_a.so"
_NATIVE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "native" / "rmsnorm_a"


class _EngineTailorTensor(ctypes.Structure):
    """Binary-compatible with ``enginetailor_tensor_t`` (48 bytes, natural alignment)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.c_int64 * 2),
        ("stride", ctypes.c_int64 * 2),
        ("ndim", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
    ]


class NativeUnavailable(RuntimeError):
    """The native path cannot serve this call; the caller must fall back."""


def _artifact_path() -> pathlib.Path:
    override = os.environ.get("ENGINETAILOR_RMSNORM_NATIVE_A_SO")
    if override:
        return pathlib.Path(override).expanduser()
    return _NATIVE_ROOT / _ARTIFACT_REL


@functools.lru_cache(maxsize=1)
def _flag_on() -> bool:
    return os.environ.get("ENGINETAILOR_RMSNORM_NATIVE_A", "0").lower() in {
        "1", "true", "yes", "on",
    }


@functools.lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    """dlopen the prebuilt .so exactly once and bind the two exported symbols.

    Raises NativeUnavailable on a missing artifact, an arch mismatch, or an ABI
    version mismatch. Only ever called from :func:`enabled` (i.e. behind the flag).
    """
    so = _artifact_path()
    if not so.is_file():
        raise NativeUnavailable(f"artifact missing: {so}")
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        if major != 10:  # sm_100 cubin only — refuse a mismatched arch
            raise NativeUnavailable(f"arch sm_{major}x != sm_100")
    lib = ctypes.CDLL(str(so))
    lib.enginetailor_rmsnorm_a_fused_add.restype = ctypes.c_int
    lib.enginetailor_rmsnorm_a_fused_add.argtypes = [
        ctypes.POINTER(_EngineTailorTensor),
        ctypes.POINTER(_EngineTailorTensor),
        ctypes.POINTER(_EngineTailorTensor),
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.enginetailor_rmsnorm_a_abi_version.restype = ctypes.c_int
    lib.enginetailor_rmsnorm_a_abi_version.argtypes = []
    got = lib.enginetailor_rmsnorm_a_abi_version()
    if got != _ABI_VERSION:
        raise NativeUnavailable(f"ABI version {got} != {_ABI_VERSION}")
    return lib


def enabled() -> bool:
    """True iff the kill switch is ON and the prebuilt library loaded."""
    if not _flag_on():
        return False
    try:
        _lib()
        return True
    except Exception:  # noqa: BLE001 — any load failure => graceful fallback
        return False


def availability() -> dict:
    """Diagnostic snapshot for RESULT / the startup-import proof (no launch)."""
    so = _artifact_path()
    info = {
        "flag_on": _flag_on(),
        "artifact": str(so),
        "artifact_present": so.is_file(),
    }
    try:
        lib = _lib()
        info["loaded"] = True
        info["abi_version"] = lib.enginetailor_rmsnorm_a_abi_version()
    except Exception as exc:  # noqa: BLE001
        info["loaded"] = False
        info["error"] = repr(exc)
    info["enabled"] = enabled()
    return info


def _desc(t: torch.Tensor, rows: int, cols: int) -> _EngineTailorTensor:
    ts = _EngineTailorTensor()
    ts.data = ctypes.c_void_p(t.data_ptr())
    ts.shape[0], ts.shape[1] = rows, cols
    ts.stride[0], ts.stride[1] = cols, 1  # contiguous (validated by caller)
    ts.ndim = 2
    ts.dtype = _DT_BF16
    return ts


def _desc_weight(w: torch.Tensor, cols: int) -> _EngineTailorTensor:
    ts = _EngineTailorTensor()
    ts.data = ctypes.c_void_p(w.data_ptr())
    ts.shape[0], ts.shape[1] = cols, 0
    ts.stride[0], ts.stride[1] = 1, 0
    ts.ndim = 1
    ts.dtype = _DT_BF16
    return ts


def fused_add_rmsnorm(
    input: torch.Tensor,        # noqa: A002 — mirrors the SGL/torch op name
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    cast_x_before_out_mul: bool = False,
) -> None:
    """In-place ``residual += input`` then ``input = rmsnorm(residual) * weight``
    via the native kernel. Same contract as ``sgl_jit_ops.fused_add_rmsnorm``.

    Raises :class:`NativeUnavailable` (=> caller falls back) when the request is
    outside candidate A's fixed surface: non-bf16, non-contiguous, mismatched
    shapes, ``cast_x_before_out_mul`` (not implemented), or a nonzero C status.
    """
    if cast_x_before_out_mul:
        raise NativeUnavailable("cast_x_before_out_mul not implemented")
    if (input.dtype is not torch.bfloat16 or residual.dtype is not torch.bfloat16
            or weight.dtype is not torch.bfloat16):
        raise NativeUnavailable("bf16-only")
    if not (input.is_contiguous() and residual.is_contiguous()
            and weight.is_contiguous()):
        raise NativeUnavailable("contiguous-only")
    if input.shape != residual.shape:
        raise NativeUnavailable("input/residual shape mismatch")
    if weight.dim() != 1 or weight.shape[0] != input.shape[-1]:
        raise NativeUnavailable("weight shape mismatch")

    cols = int(input.shape[-1])
    rows = int(input.numel() // cols)
    in_desc = _desc(input, rows, cols)
    res_desc = _desc(residual, rows, cols)
    w_desc = _desc_weight(weight, cols)
    stream = torch.cuda.current_stream().cuda_stream

    rc = _lib().enginetailor_rmsnorm_a_fused_add(
        ctypes.byref(in_desc),
        ctypes.byref(res_desc),
        ctypes.byref(w_desc),
        ctypes.c_float(eps),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise NativeUnavailable(f"native status {rc}")
