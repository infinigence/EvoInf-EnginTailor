"""ctypes adapter for the standalone fused add-RMSNorm .so.

This module is deliberately thin. It:
  * locates and dlopen's the torch-free ``librmsnorm_b.so`` (ctypes.CDLL);
  * declares the stable C ABI (``rmsb_fused_add_rmsnorm`` / ``rmsb_version``);
  * offers ``fused_add_rmsnorm(input, residual, weight, eps)`` that hands the
    kernel the tensors' raw device pointers + the *current* CUDA stream.

torch is imported here ONLY to read ``data_ptr()`` / ``stride()`` / the stream
handle -- it never crosses the C ABI, and the loaded .so links no torch. Keeping
this separate from the runtime library is the whole point: the operator is
standalone by *linkage*, exercised here by a torch test harness.
"""

from __future__ import annotations

import ctypes
import os
import pathlib

# ---- C ABI enums (mirror include/rmsnorm_b.h) -------------------------------
RMSB_DTYPE_BF16 = 0

RMSB_OK = 0
_STATUS = {
    0: "RMSB_OK",
    1: "RMSB_ERR_NULLPTR",
    2: "RMSB_ERR_UNSUPPORTED_DTYPE",
    3: "RMSB_ERR_UNSUPPORTED_SHAPE",
    4: "RMSB_ERR_LAUNCH",
}

_HERE = pathlib.Path(__file__).resolve().parent
_DEFAULT_SO = _HERE / "prebuilt" / "sm_100" / "librmsnorm_b.so"


class NativeError(RuntimeError):
    """Non-OK status from the native kernel (caller may fall back)."""


def so_path() -> pathlib.Path:
    override = os.environ.get("ENGINETAILOR_RMSNORM_NATIVE_B_SO")
    return pathlib.Path(override).expanduser() if override else _DEFAULT_SO


_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    so = so_path()
    if not so.is_file():
        raise NativeError(f"native rmsnorm_b .so not found: {so}")
    lib = ctypes.CDLL(str(so), mode=ctypes.RTLD_LOCAL)
    lib.rmsb_fused_add_rmsnorm.restype = ctypes.c_int
    lib.rmsb_fused_add_rmsnorm.argtypes = [
        ctypes.c_void_p,  # input
        ctypes.c_void_p,  # residual
        ctypes.c_void_p,  # weight
        ctypes.c_long,    # n_tokens
        ctypes.c_long,    # hidden
        ctypes.c_long,    # row_stride
        ctypes.c_int,     # dtype
        ctypes.c_float,   # eps
        ctypes.c_void_p,  # stream
    ]
    lib.rmsb_version.restype = ctypes.c_char_p
    lib.rmsb_version.argtypes = []
    _lib = lib
    return lib


def version() -> str:
    return _load().rmsb_version().decode()


def fused_add_rmsnorm(input, residual, weight, eps: float) -> None:
    """In-place fused add-RMSNorm on bf16 CUDA tensors (candidate B contract).

    Mutates ``residual`` := residual + input (bf16) and ``input`` :=
    rmsnorm(new_residual) * weight (bf16). Raises NativeError on any non-OK
    status so callers can fall back to their existing path.
    """
    import torch  # test/dispatch side only; never linked into the .so

    if input.dtype is not torch.bfloat16:
        raise NativeError(f"unsupported dtype {input.dtype}")
    if not (input.is_cuda and residual.is_cuda and weight.is_cuda):
        raise NativeError("tensors must be on CUDA")
    x2d = input.view(-1, input.shape[-1])
    r2d = residual.view(-1, residual.shape[-1])
    n_tokens, hidden = x2d.shape
    # Contiguous rows are required by the vectorized kernel; the seam only ever
    # passes contiguous residual/delta buffers, but assert to be safe.
    if x2d.stride(1) != 1 or r2d.stride(1) != 1 or weight.stride(-1) != 1:
        raise NativeError("last dim must be contiguous")
    row_stride = x2d.stride(0)
    if r2d.stride(0) != row_stride:
        raise NativeError("input/residual row strides differ")

    lib = _load()
    stream = torch.cuda.current_stream(input.device).cuda_stream
    status = lib.rmsb_fused_add_rmsnorm(
        ctypes.c_void_p(x2d.data_ptr()),
        ctypes.c_void_p(r2d.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_long(int(n_tokens)),
        ctypes.c_long(int(hidden)),
        ctypes.c_long(int(row_stride)),
        ctypes.c_int(RMSB_DTYPE_BF16),
        ctypes.c_float(float(eps)),
        ctypes.c_void_p(int(stream)),
    )
    if status != RMSB_OK:
        raise NativeError(_STATUS.get(status, f"status {status}"))
