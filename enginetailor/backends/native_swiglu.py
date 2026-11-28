"""ctypes runtime loader + torch adapter for the standalone native SwiGLU
activation operator (FINAL / 12-of-12 native-engine campaign op).

This module is the **runtime** half of the native SwiGLU operator. It selects
the matching source-built artifact under ``native/swiglu/prebuilt/sm_*`` and
dlopen's it with :mod:`ctypes` (NOT ``torch.ops.load_library`` -- that pulls a
torch custom-op registration), then dispatches ``enginetailor_swiglu_forward`` across
the frozen C ABI
(``native/swiglu/include/enginetailor_swiglu.h``): raw device pointers + shapes/strides
(in elements) + a dtype enum + a ``cudaStream_t`` (as ``void*``). No torch /
tvm-ffi type crosses the boundary; the library itself links only libcudart +
libc/libstdc++/libgcc_s + the driver (proven by ``objdump -p`` / ``nm -D -u`` in
the build provenance and by ``tests/test_native_swiglu.py``).

The adapter reads ``tensor.data_ptr()`` and
``torch.cuda.current_stream().cuda_stream`` to feed the ABI -- that is a
*test/dispatch-time* use of torch in the calling process, explicitly allowed;
"standalone" is about what the .so LINKS.

Selection: this op is reached ONLY when the decode/static-batched SwiGLU seam is
set to ``ENGINETAILOR_MLP_BACKEND=native-swiglu`` (``enginetailor/backends/mlp.py`` registers
``native_swiglu`` in ``get()``; the seam call is ``model.py:313
self._swiglu = mlp_backends.get(self.mlp_backend)``, byte-identical). Selecting
the backend IS the opt-in -- there is no separate kill switch. Override the
artifact location with ``ENGINETAILOR_SWIGLU_NATIVE_SO``. Any load/shape/dtype/launch
problem raises :class:`NativeUnavailable`, and the seam falls back to the default
SwiGLU backend -- the operator is a pure accelerator, never a correctness
dependency.

A monotonic :data:`CALL_COUNT` is bumped on every successful native dispatch so a
gate/probe run can confirm the native kernel was actually exercised.

VERDICT (ENABLE): durable substrate. The fifth (and final campaign) self-
developed, torch-free standalone seam operator + stable C ABI, opt-in via
``ENGINETAILOR_MLP_BACKEND=native-swiglu`` with a graceful fallback, wired through the
guard-clean ``enginetailor/backends/mlp.py`` registry (``enginetailor/model.py`` byte-identical).
This op DOES run on the decode metric path (``self._swiglu(gate_up)`` at
model.py:1797/1934), so acceptance requires flag-ON decode within 1% of the
default backend. Correctness is oracle-judged: native ``silu(gate)*up`` (fp32
sigmoid/silu, single final bf16 round) vs an fp32-accumulated reference within a
stated bf16 tolerance -- NOT bitwise vs flashinfer (independent transcendental /
rounding path).
"""

from __future__ import annotations

import ctypes
import functools
import os
import pathlib

import torch

# --- ABI mirror (must match native/swiglu/include/enginetailor_swiglu.h) ---------------

_ABI_VERSION = 1
_DT_BF16 = 0  # enginetailor_swiglu_dtype_t

_ARTIFACT_REL_BY_CAPABILITY = {
    (10, 0): pathlib.Path("prebuilt") / "sm_100" / "libenginetailor_swiglu.so",
    (11, 0): pathlib.Path("prebuilt") / "sm_110" / "libenginetailor_swiglu.so",
}
_NATIVE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "native" / "swiglu"

# Bumped on every successful native dispatch -- lets a gate/probe confirm the
# native kernel was really hit (not silently fallen back to the default backend).
CALL_COUNT = 0


class _EngineTailorSwigluDesc(ctypes.Structure):
    """Binary-compatible with ``enginetailor_swiglu_desc_t`` (natural alignment)."""

    _fields_ = [
        ("gate_up", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("n_rows", ctypes.c_int64),
        ("inter", ctypes.c_int64),
        ("in_row_stride", ctypes.c_int64),
        ("out_row_stride", ctypes.c_int64),
        ("dtype", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class NativeUnavailable(RuntimeError):
    """The native path cannot serve this call; the caller must fall back."""


def _artifact_path() -> pathlib.Path:
    override = os.environ.get("ENGINETAILOR_SWIGLU_NATIVE_SO")
    if override:
        return pathlib.Path(override).expanduser()
    if not torch.cuda.is_available():
        capability = (10, 0)
    else:
        capability = tuple(
            int(value)
            for value in torch.cuda.get_device_capability(
                torch.cuda.current_device()
            )
        )
    try:
        relative = _ARTIFACT_REL_BY_CAPABILITY[capability]
    except KeyError as exc:
        arch = f"sm_{capability[0]}{capability[1]}"
        raise NativeUnavailable(f"no source-built artifact registered for {arch}") from exc
    return _NATIVE_ROOT / relative


@functools.lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    """dlopen the prebuilt .so exactly once and bind the exported symbols.

    Raises NativeUnavailable on a missing artifact, an arch mismatch, or an ABI
    version mismatch. Only ever called from :func:`swiglu` / :func:`availability`
    or the test harness.
    """
    so = _artifact_path()
    if not so.is_file():
        raise NativeUnavailable(f"artifact missing: {so}")
    if torch.cuda.is_available():
        capability = tuple(
            int(value)
            for value in torch.cuda.get_device_capability(
                torch.cuda.current_device()
            )
        )
        if capability not in _ARTIFACT_REL_BY_CAPABILITY:
            arch = f"sm_{capability[0]}{capability[1]}"
            raise NativeUnavailable(f"unsupported device architecture {arch}")
    lib = ctypes.CDLL(str(so))
    lib.enginetailor_swiglu_forward.restype = ctypes.c_int
    lib.enginetailor_swiglu_forward.argtypes = [
        ctypes.POINTER(_EngineTailorSwigluDesc), ctypes.c_void_p,
    ]
    lib.enginetailor_swiglu_abi_version.restype = ctypes.c_int
    lib.enginetailor_swiglu_abi_version.argtypes = []
    got = lib.enginetailor_swiglu_abi_version()
    if got != _ABI_VERSION:
        raise NativeUnavailable(f"ABI version {got} != {_ABI_VERSION}")
    return lib


def available() -> bool:
    """True iff the prebuilt library is present and loads on this arch."""
    try:
        _lib()
        return True
    except Exception:  # noqa: BLE001 -- any load failure => graceful fallback
        return False


def availability() -> dict:
    """Diagnostic snapshot for RESULT / the startup-import proof (no launch)."""
    so = _artifact_path()
    info = {
        "artifact": str(so),
        "artifact_present": so.is_file(),
    }
    try:
        lib = _lib()
        info["loaded"] = True
        info["abi_version"] = lib.enginetailor_swiglu_abi_version()
    except Exception as exc:  # noqa: BLE001
        info["loaded"] = False
        info["error"] = repr(exc)
    info["call_count"] = CALL_COUNT
    return info


def swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Return ``silu(gate) * up`` for the half-split ``gate_up`` via the native
    kernel. Same contract as ``enginetailor/backends/mlp.py:torch_swiglu``:
    ``inter = gate_up.shape[-1] // 2``, ``gate = gate_up[..., :inter]``,
    ``up = gate_up[..., inter:]``, returns a NEW tensor of shape
    ``gate_up.shape[:-1] + (inter,)`` (out-of-place).

    Raises :class:`NativeUnavailable` (=> caller falls back) when the request is
    outside the fixed native surface: a non-CUDA / non-bf16 tensor, an odd last
    dim, an ``inter`` not divisible by 8, a non-unit last-dim stride, or a row
    stride not divisible by 8 (the 128-bit vector path needs 16-byte-aligned
    rows), or a nonzero C status.
    """
    global CALL_COUNT

    if not gate_up.is_cuda:
        raise NativeUnavailable("gate_up must be a CUDA tensor")
    if gate_up.dtype != torch.bfloat16:
        raise NativeUnavailable("gate_up must be bf16")
    if gate_up.dim() < 1 or gate_up.stride(-1) != 1:
        raise NativeUnavailable("gate_up last dim must be contiguous")
    last = gate_up.shape[-1]
    if last % 2 != 0:
        raise NativeUnavailable("gate_up last dim must be even (concat gate|up)")
    inter = last // 2
    if inter % 8 != 0:
        raise NativeUnavailable("intermediate size must be a multiple of 8")

    # Collapse the leading dims into rows for the kernel while preserving the
    # original leading shape for the returned tensor (torch_swiglu contract:
    # out.shape == gate_up.shape[:-1] + (inter,)). Require a regular row layout
    # (a single row stride); otherwise fall back rather than guess.
    n_rows = gate_up.numel() // last
    out_shape = gate_up.shape[:-1] + (inter,)
    if gate_up.dim() == 2:
        gu2d = gate_up                       # keep any (possibly strided) row stride
    else:
        gu2d = gate_up.reshape(n_rows, last)  # view iff leading dims contiguous
        if gu2d.stride(-1) != 1:
            raise NativeUnavailable("gate_up leading dims not row-regular")
    in_row_stride = gu2d.stride(0)
    if in_row_stride % 8 != 0:
        raise NativeUnavailable("gate_up row stride must be a multiple of 8")

    out = torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    out2d = out.reshape(n_rows, inter)        # contiguous view
    out_row_stride = out2d.stride(0)
    if out_row_stride % 8 != 0:
        raise NativeUnavailable("out row stride must be a multiple of 8")

    d = _EngineTailorSwigluDesc()
    d.gate_up = ctypes.c_void_p(gu2d.data_ptr())
    d.out = ctypes.c_void_p(out2d.data_ptr())
    d.n_rows = int(n_rows)
    d.inter = int(inter)
    d.in_row_stride = int(in_row_stride)
    d.out_row_stride = int(out_row_stride)
    d.dtype = _DT_BF16
    d.reserved = 0

    stream = torch.cuda.current_stream().cuda_stream
    rc = _lib().enginetailor_swiglu_forward(ctypes.byref(d), ctypes.c_void_p(stream))
    if rc != 0:
        raise NativeUnavailable(f"native status {rc}")
    CALL_COUNT += 1
    return out
