"""ctypes runtime loader + torch adapter for the standalone native KV
store_cache (scatter) operator (FOURTH / LAST native-engine standalone seam
operator).

This module is the **runtime** half of the native KV store_cache operator. It
dlopen's the prebuilt, torch-free
``native/kvstore/prebuilt/sm_100/libenginetailor_kvstore.so`` with :mod:`ctypes` (NOT
``torch.ops.load_library`` -- that pulls a torch custom-op registration) and
dispatches ``enginetailor_kvstore_store`` across the frozen C ABI
(``native/kvstore/include/enginetailor_kvstore.h``): raw device pointers + byte
shapes/strides + an index-dtype enum + a ``cudaStream_t`` (as ``void*``). No
torch / tvm-ffi type crosses the boundary; the library itself links only
libcudart + libc/libstdc++/libgcc_s + the driver (proven by ``objdump -p`` /
``nm -D -u`` in the build provenance and by ``tests/test_native_kvstore.py``).

The adapter reads ``tensor.data_ptr()`` and
``torch.cuda.current_stream().cuda_stream`` to feed the ABI -- that is a
*test/dispatch-time* use of torch in the calling process, explicitly allowed;
"standalone" is about what the .so LINKS.

Env kill switch ``ENGINETAILOR_KVSTORE_NATIVE`` (default OFF). When OFF, :func:`enabled`
short-circuits before any dlopen, so the default store_cache path (SGL AOT/JIT)
is byte-unchanged. Override the artifact location with ``ENGINETAILOR_KVSTORE_NATIVE_SO``.
Any load/shape/dtype/launch problem raises :class:`NativeUnavailable`, and the
seam falls back to the existing AOT/JIT ``store_cache`` -- the operator is a pure
accelerator, never a correctness dependency.

A monotonic :data:`CALL_COUNT` is bumped on every successful native dispatch so a
gate/probe run can confirm the native kernel was actually exercised.

VERDICT (ENABLE): durable substrate. The fourth / last self-developed, torch-free
standalone seam operator + stable C ABI, env-gated default-OFF with a graceful
fallback, wired through the guard-clean ``sgl_jit_ops.store_cache`` seam
(``enginetailor/model.py`` byte-identical). This completes standalone coverage of the four
floor seam ops (rmsnorm A/B, per-head q/k-norm, fused RoPE+KV-store, and this bare
KV store_cache). Not a latency win on its own (one op, env-gated OFF; it only
intercepts the batched-prefill store_cache seam that the gate exercises under
``ENGINETAILOR_BP_SGL_MODE=store``). The KV-cache write is a pure scatter, so correctness
is BITWISE-EXACT (``torch.equal``): every written row equals its source k/v row and
no other cache row is touched -- NOT a tolerance. The decode metric is byte-
unchanged whether the flag is ON or OFF (the graph-decode path never calls this
seam).
"""

from __future__ import annotations

import ctypes
import functools
import os
import pathlib

import torch

# --- ABI mirror (must match native/kvstore/include/enginetailor_kvstore.h) -------------

_ABI_VERSION = 1
_ID_I32 = 0    # enginetailor_kvstore_idtype_t
_ID_I64 = 1

_ARTIFACT_REL = pathlib.Path("prebuilt") / "sm_100" / "libenginetailor_kvstore.so"
_NATIVE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "native" / "kvstore"

# Bumped on every successful native dispatch -- lets a gate/probe confirm the
# native kernel was really hit (not silently fallen back).
CALL_COUNT = 0


class _EngineTailorKvStoreDesc(ctypes.Structure):
    """Binary-compatible with ``enginetailor_kvstore_desc_t`` (natural alignment)."""

    _fields_ = [
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("k_cache", ctypes.c_void_p),
        ("v_cache", ctypes.c_void_p),
        ("indices", ctypes.c_void_p),
        ("batch_size", ctypes.c_int64),
        ("row_bytes", ctypes.c_int64),
        ("k_row_stride_bytes", ctypes.c_int64),
        ("v_row_stride_bytes", ctypes.c_int64),
        ("cache_row_stride_bytes", ctypes.c_int64),
        ("indices_stride", ctypes.c_int64),
        ("size_limit", ctypes.c_int64),
        ("idtype", ctypes.c_int32),
        ("num_split", ctypes.c_int32),
    ]


class NativeUnavailable(RuntimeError):
    """The native path cannot serve this call; the caller must fall back."""


def _artifact_path() -> pathlib.Path:
    override = os.environ.get("ENGINETAILOR_KVSTORE_NATIVE_SO")
    if override:
        return pathlib.Path(override).expanduser()
    return _NATIVE_ROOT / _ARTIFACT_REL


@functools.lru_cache(maxsize=1)
def _flag_on() -> bool:
    return os.environ.get("ENGINETAILOR_KVSTORE_NATIVE", "0").lower() in {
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
        if major != 10:  # sm_100 cubin only -- refuse a mismatched arch
            raise NativeUnavailable(f"arch sm_{major}x != sm_100")
    lib = ctypes.CDLL(str(so))
    lib.enginetailor_kvstore_store.restype = ctypes.c_int
    lib.enginetailor_kvstore_store.argtypes = [
        ctypes.POINTER(_EngineTailorKvStoreDesc), ctypes.c_void_p,
    ]
    lib.enginetailor_kvstore_abi_version.restype = ctypes.c_int
    lib.enginetailor_kvstore_abi_version.argtypes = []
    got = lib.enginetailor_kvstore_abi_version()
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
    except Exception:  # noqa: BLE001 -- any load failure => graceful fallback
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
        info["abi_version"] = lib.enginetailor_kvstore_abi_version()
    except Exception as exc:  # noqa: BLE001
        info["loaded"] = False
        info["error"] = repr(exc)
    info["enabled"] = enabled()
    info["call_count"] = CALL_COUNT
    return info


def _idtype(t: torch.Tensor) -> int:
    if t.dtype == torch.int32:
        return _ID_I32
    if t.dtype == torch.int64:
        return _ID_I64
    raise NativeUnavailable("indices must be int32 or int64")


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
    """Pure scatter of ``k``/``v`` rows into ``k_cache``/``v_cache`` at rows
    ``indices``, via the native kernel. Same contract as
    ``sgl_jit_ops.store_cache`` / the SGL ``StoreKVCacheKernel``:
    ``k_cache[indices[t]] = k[t]``, ``v_cache[indices[t]] = v[t]`` (byte copy),
    no other cache row touched.

    Raises :class:`NativeUnavailable` (=> caller falls back) when the request is
    outside the fixed surface: a non-2-D k/v/cache, mismatched shapes/dtypes, a
    non-unit last-dim stride, mismatched k/v cache row strides, an indices count
    that does not match the batch, a bad index dtype, or a nonzero C status.
    """
    global CALL_COUNT

    if k.dim() != 2 or v.dim() != 2:
        raise NativeUnavailable("k/v must be 2-D (batch, row_width)")
    if k_cache.dim() != 2 or v_cache.dim() != 2:
        raise NativeUnavailable("k/v cache must be 2-D (slots, row_width)")
    if k.shape != v.shape:
        raise NativeUnavailable("k and v must have the same shape")
    batch, width = k.shape[0], k.shape[1]
    if k_cache.shape[1] != width or v_cache.shape[1] != width:
        raise NativeUnavailable("cache row width mismatch")
    # Pure byte copy: all four buffers must share an element size so that
    # `width` elements == the same row_bytes on both sides.
    if not (k.dtype == v.dtype == k_cache.dtype == v_cache.dtype):
        raise NativeUnavailable("k/v/cache dtype mismatch")
    for t in (k, v, k_cache, v_cache):
        if t.stride(-1) != 1:
            raise NativeUnavailable("k/v/cache last dim must be unit-stride")
    if k_cache.stride(0) != v_cache.stride(0):
        raise NativeUnavailable("k_cache/v_cache row stride mismatch")
    if indices.numel() != batch:
        raise NativeUnavailable("indices length mismatch")
    if indices.dim() != 1:
        raise NativeUnavailable("indices must be 1-D")
    idt = _idtype(indices)

    elem = k.element_size()
    rb = int(row_bytes) or width * elem
    if rb != width * elem:
        raise NativeUnavailable("row_bytes mismatch")
    if rb % 4 != 0:
        raise NativeUnavailable("row_bytes must be a multiple of 4")
    if num_split <= 0:
        num_split = 4 if rb % 2048 == 0 else (2 if rb % 1024 == 0 else 1)
    sl = int(size_limit) if size_limit > 0 else int(k_cache.shape[0])

    d = _EngineTailorKvStoreDesc()
    d.k = ctypes.c_void_p(k.data_ptr())
    d.v = ctypes.c_void_p(v.data_ptr())
    d.k_cache = ctypes.c_void_p(k_cache.data_ptr())
    d.v_cache = ctypes.c_void_p(v_cache.data_ptr())
    d.indices = ctypes.c_void_p(indices.data_ptr())
    d.batch_size = int(batch)
    d.row_bytes = int(rb)
    d.k_row_stride_bytes = int(k.stride(0) * elem)
    d.v_row_stride_bytes = int(v.stride(0) * elem)
    d.cache_row_stride_bytes = int(k_cache.stride(0) * elem)
    d.indices_stride = int(indices.stride(0))
    d.size_limit = int(sl)
    d.idtype = idt
    d.num_split = int(num_split)

    stream = torch.cuda.current_stream().cuda_stream
    rc = _lib().enginetailor_kvstore_store(ctypes.byref(d), ctypes.c_void_p(stream))
    if rc != 0:
        raise NativeUnavailable(f"native status {rc}")
    CALL_COUNT += 1
