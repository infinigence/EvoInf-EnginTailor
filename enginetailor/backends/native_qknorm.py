"""ctypes runtime loader + torch adapter for the standalone native fused
in-place q/k RMSNorm operator (second native-engine standalone operator).

This module is the **runtime** half of the native q/k-norm operator. It dlopen's
the prebuilt, torch-free ``native/qknorm/prebuilt/sm_100/libenginetailor_qknorm.so`` with
:mod:`ctypes` (NOT ``torch.ops.load_library`` — that pulls a torch custom-op
registration) and dispatches ``fused_inplace_qknorm`` across the frozen C ABI
(``native/qknorm/include/enginetailor_qknorm.h``): raw device pointers + shape/stride + a
dtype enum + a ``cudaStream_t`` (as ``void*``). No torch/tvm-ffi type crosses the
boundary; the library itself links only libcudart + libc/libstdc++/libgcc_s + the
driver (proven by ``objdump -p`` / ``nm -D -u`` in the build provenance and by
``tests/test_native_qknorm.py``).

The adapter reads ``tensor.data_ptr()`` and
``torch.cuda.current_stream().cuda_stream`` to feed the ABI — that is a
*test/dispatch-time* use of torch in the calling process, explicitly allowed;
"standalone" is about what the .so LINKS.

Env kill switch ``ENGINETAILOR_QKNORM_NATIVE`` (default OFF). When OFF, :func:`enabled`
short-circuits before any dlopen, so the default q/k-norm path (SGL AOT/JIT) is
byte-unchanged. Override the artifact location with ``ENGINETAILOR_QKNORM_NATIVE_SO``.
Any load/shape/dtype/launch problem raises :class:`NativeUnavailable`, and the
seam falls back to the existing AOT/JIT qknorm — the operator is a pure
accelerator, never a correctness dependency.

VERDICT (ENABLE): durable substrate. A second self-developed, torch-free
standalone operator + stable C ABI, env-gated default-OFF with a graceful
fallback, wired through the guard-clean ``sgl_jit_ops.fused_inplace_qknorm`` seam
(``enginetailor/model.py`` byte-identical). Named consumer = the next seam op / the
native decode table. Not a latency win on its own (one op, env-gated OFF; it only
intercepts the ENGINETAILOR_QK_BACKEND=separate q/k-norm path the gate stage-[1e]/[5]
exercises). Correctness is oracle-judged (per-head ``rmsnorm.reference``), not
bitwise vs the SGL warp/CTA kernel.
"""

from __future__ import annotations

import ctypes
import functools
import os
import pathlib

import torch

# --- ABI mirror (must match native/qknorm/include/enginetailor_qknorm.h) ---------------

_ABI_VERSION = 1
_DT_BF16 = 0  # enginetailor_qknorm_dtype_t

_ARTIFACT_REL = pathlib.Path("prebuilt") / "sm_100" / "libenginetailor_qknorm.so"
_NATIVE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "native" / "qknorm"


class _EngineTailorQKNormTensor(ctypes.Structure):
    """Binary-compatible with ``enginetailor_qknorm_tensor_t`` (natural alignment)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.c_int64 * 3),
        ("stride", ctypes.c_int64 * 3),
        ("ndim", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
    ]


class NativeUnavailable(RuntimeError):
    """The native path cannot serve this call; the caller must fall back."""


def _artifact_path() -> pathlib.Path:
    override = os.environ.get("ENGINETAILOR_QKNORM_NATIVE_SO")
    if override:
        return pathlib.Path(override).expanduser()
    return _NATIVE_ROOT / _ARTIFACT_REL


@functools.lru_cache(maxsize=1)
def _flag_on() -> bool:
    return os.environ.get("ENGINETAILOR_QKNORM_NATIVE", "0").lower() in {
        "1", "true", "yes", "on",
    }


@functools.lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    """dlopen the prebuilt .so exactly once and bind the two exported symbols.

    Raises NativeUnavailable on a missing artifact, an arch mismatch, or an ABI
    version mismatch. Only ever called from :func:`enabled` (i.e. behind the flag)
    or the test harness.
    """
    so = _artifact_path()
    if not so.is_file():
        raise NativeUnavailable(f"artifact missing: {so}")
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        if major != 10:  # sm_100 cubin only — refuse a mismatched arch
            raise NativeUnavailable(f"arch sm_{major}x != sm_100")
    lib = ctypes.CDLL(str(so))
    lib.enginetailor_qknorm_fused_inplace.restype = ctypes.c_int
    lib.enginetailor_qknorm_fused_inplace.argtypes = [
        ctypes.POINTER(_EngineTailorQKNormTensor),
        ctypes.POINTER(_EngineTailorQKNormTensor),
        ctypes.POINTER(_EngineTailorQKNormTensor),
        ctypes.POINTER(_EngineTailorQKNormTensor),
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.enginetailor_qknorm_abi_version.restype = ctypes.c_int
    lib.enginetailor_qknorm_abi_version.argtypes = []
    got = lib.enginetailor_qknorm_abi_version()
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
        info["abi_version"] = lib.enginetailor_qknorm_abi_version()
    except Exception as exc:  # noqa: BLE001
        info["loaded"] = False
        info["error"] = repr(exc)
    info["enabled"] = enabled()
    return info


def _desc_qk(t: torch.Tensor) -> _EngineTailorQKNormTensor:
    """Descriptor for a 3-D (num_tokens, num_heads, head_dim) q/k stream."""
    ts = _EngineTailorQKNormTensor()
    ts.data = ctypes.c_void_p(t.data_ptr())
    ts.shape[0], ts.shape[1], ts.shape[2] = (
        int(t.shape[0]), int(t.shape[1]), int(t.shape[2]),
    )
    ts.stride[0], ts.stride[1], ts.stride[2] = (
        int(t.stride(0)), int(t.stride(1)), int(t.stride(2)),
    )
    ts.ndim = 3
    ts.dtype = _DT_BF16
    return ts


def _desc_weight(w: torch.Tensor, head_dim: int) -> _EngineTailorQKNormTensor:
    ts = _EngineTailorQKNormTensor()
    ts.data = ctypes.c_void_p(w.data_ptr())
    ts.shape[0], ts.shape[1], ts.shape[2] = head_dim, 0, 0
    ts.stride[0], ts.stride[1], ts.stride[2] = 1, 0, 0
    ts.ndim = 1
    ts.dtype = _DT_BF16
    return ts


def fused_inplace_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
    head_dim: int = 0,
) -> None:
    """In-place per-head RMSNorm of ``q`` (num_tokens, num_qo_heads, head_dim) and
    ``k`` (num_tokens, num_kv_heads, head_dim) via the native kernel. Same
    contract as ``sgl_jit_ops.fused_inplace_qknorm`` / the SGL ``qknorm.cuh``.

    Raises :class:`NativeUnavailable` (=> caller falls back) when the request is
    outside the fixed surface: non-bf16, a non-3-D q/k, a non-unit last-dim
    stride, a head_dim / weight-length mismatch, or a nonzero C status.
    """
    hd = head_dim or int(q.size(-1))
    if (q.dtype is not torch.bfloat16 or k.dtype is not torch.bfloat16
            or q_weight.dtype is not torch.bfloat16
            or k_weight.dtype is not torch.bfloat16):
        raise NativeUnavailable("bf16-only")
    if q.dim() != 3 or k.dim() != 3:
        raise NativeUnavailable("q/k must be 3-D (tokens, heads, head_dim)")
    if q.size(-1) != hd or k.size(-1) != hd:
        raise NativeUnavailable("head_dim mismatch")
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        raise NativeUnavailable("head_dim must be unit-stride")
    if q_weight.numel() != hd or k_weight.numel() != hd:
        raise NativeUnavailable("weight length mismatch")
    if q_weight.stride(-1) != 1 or k_weight.stride(-1) != 1:
        raise NativeUnavailable("weight must be unit-stride")

    q_desc = _desc_qk(q)
    k_desc = _desc_qk(k)
    qw_desc = _desc_weight(q_weight, hd)
    kw_desc = _desc_weight(k_weight, hd)
    stream = torch.cuda.current_stream().cuda_stream

    rc = _lib().enginetailor_qknorm_fused_inplace(
        ctypes.byref(q_desc),
        ctypes.byref(k_desc),
        ctypes.byref(qw_desc),
        ctypes.byref(kw_desc),
        ctypes.c_float(eps),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise NativeUnavailable(f"native status {rc}")
