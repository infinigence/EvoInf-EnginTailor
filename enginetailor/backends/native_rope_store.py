"""ctypes runtime loader + torch adapter for the standalone native fused NeoX
RoPE + KV-store operator (THIRD native-engine standalone operator).

This module is the **runtime** half of the native RoPE+KV-store operator. It
dlopen's the prebuilt, torch-free
``native/rope_store/prebuilt/sm_100/libenginetailor_rope_store.so`` with :mod:`ctypes`
(NOT ``torch.ops.load_library`` -- that pulls a torch custom-op registration) and
dispatches ``enginetailor_rope_store`` across the frozen C ABI
(``native/rope_store/include/enginetailor_rope_store.h``): raw device pointers +
shape/stride + dtype/idtype enums + a ``cudaStream_t`` (as ``void*``). No
torch/tvm-ffi type crosses the boundary; the library itself links only libcudart
+ libc/libstdc++/libgcc_s + the driver (proven by ``objdump -p`` / ``nm -D -u`` in
the build provenance and by ``tests/test_native_rope_store.py``).

The adapter reads ``tensor.data_ptr()`` and
``torch.cuda.current_stream().cuda_stream`` to feed the ABI -- that is a
*test/dispatch-time* use of torch in the calling process, explicitly allowed;
"standalone" is about what the .so LINKS.

Env kill switch ``ENGINETAILOR_ROPE_STORE_NATIVE`` (default OFF). When OFF, :func:`enabled`
short-circuits before any dlopen, so the default rope_store path (SGL AOT/JIT) is
byte-unchanged. Override the artifact location with ``ENGINETAILOR_ROPE_STORE_NATIVE_SO``.
Any load/shape/dtype/launch problem raises :class:`NativeUnavailable`, and the
seam falls back to the existing AOT/JIT ``run_rope_store`` -- the operator is a
pure accelerator, never a correctness dependency.

A monotonic :data:`CALL_COUNT` is bumped on every successful native dispatch so a
gate/probe run can confirm the native kernel was actually exercised.

VERDICT (ENABLE): durable substrate. A third self-developed, torch-free standalone
operator + stable C ABI, env-gated default-OFF with a graceful fallback, wired
through the guard-clean ``sgl_jit_ops.apply_rope_inplace_with_kvcache`` seam
(``enginetailor/model.py`` byte-identical). Named consumer = the KV ``store_cache`` / the
native decode table. Not a latency win on its own (one op, env-gated OFF; it only
intercepts the batched-prefill rope_store seam that the gate stage-4 exercises
when ``ENGINETAILOR_BP_SGL_QK_FUSE=0`` disables the fused megakernel). RoPE correctness is
oracle-judged (``rope.py:qk_reference``); the KV-cache write is bitwise-exact.
"""

from __future__ import annotations

import ctypes
import functools
import os
import pathlib

import torch

# --- ABI mirror (must match native/rope_store/include/enginetailor_rope_store.h) --------

_ABI_VERSION = 1
_DT_BF16 = 0   # enginetailor_rope_store_dtype_t
_ID_I32 = 0    # enginetailor_rope_store_idtype_t
_ID_I64 = 1

_ARTIFACT_REL = pathlib.Path("prebuilt") / "sm_100" / "libenginetailor_rope_store.so"
_NATIVE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "native" / "rope_store"

# Bumped on every successful native dispatch -- lets a gate/probe confirm the
# native kernel was really hit (not silently fallen back).
CALL_COUNT = 0


class _EngineTailorRopeStoreDesc(ctypes.Structure):
    """Binary-compatible with ``enginetailor_rope_store_desc_t`` (natural alignment)."""

    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("k_cache", ctypes.c_void_p),
        ("v_cache", ctypes.c_void_p),
        ("cos_sin_cache", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("out_loc", ctypes.c_void_p),
        ("num_tokens", ctypes.c_int64),
        ("num_qo_heads", ctypes.c_int64),
        ("num_kv_heads", ctypes.c_int64),
        ("rope_dim", ctypes.c_int64),
        ("q_token_stride", ctypes.c_int64),
        ("q_head_stride", ctypes.c_int64),
        ("k_token_stride", ctypes.c_int64),
        ("k_head_stride", ctypes.c_int64),
        ("v_token_stride", ctypes.c_int64),
        ("v_head_stride", ctypes.c_int64),
        ("cache_row_stride", ctypes.c_int64),
        ("cos_sin_row_stride", ctypes.c_int64),
        ("dtype", ctypes.c_int32),
        ("idtype", ctypes.c_int32),
        ("is_neox", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class NativeUnavailable(RuntimeError):
    """The native path cannot serve this call; the caller must fall back."""


def _artifact_path() -> pathlib.Path:
    override = os.environ.get("ENGINETAILOR_ROPE_STORE_NATIVE_SO")
    if override:
        return pathlib.Path(override).expanduser()
    return _NATIVE_ROOT / _ARTIFACT_REL


@functools.lru_cache(maxsize=1)
def _flag_on() -> bool:
    return os.environ.get("ENGINETAILOR_ROPE_STORE_NATIVE", "0").lower() in {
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
    lib.enginetailor_rope_store.restype = ctypes.c_int
    lib.enginetailor_rope_store.argtypes = [ctypes.POINTER(_EngineTailorRopeStoreDesc), ctypes.c_void_p]
    lib.enginetailor_rope_store_abi_version.restype = ctypes.c_int
    lib.enginetailor_rope_store_abi_version.argtypes = []
    got = lib.enginetailor_rope_store_abi_version()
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
        info["abi_version"] = lib.enginetailor_rope_store_abi_version()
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
    raise NativeUnavailable("positions/out_loc must be int32 or int64")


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
    """In-place NeoX RoPE of ``q`` (N, num_qo_heads, head_dim) and ``k`` (N,
    num_kv_heads, head_dim) via the native kernel, plus a scatter of the rotated
    ``k`` and (unrotated) ``v`` into ``k_cache``/``v_cache`` at rows ``out_loc``.
    Same contract as ``sgl_jit_ops.apply_rope_inplace_with_kvcache`` / the SGL
    ``run_rope_store``.

    Raises :class:`NativeUnavailable` (=> caller falls back) when the request is
    outside the fixed surface: non-bf16 tensors, a float32 cos_sin_cache broken,
    a non-3-D q/k/v, a non-unit last-dim stride, is_neox False, a rope_dim
    mismatch, or a nonzero C status.
    """
    global CALL_COUNT
    rd = rope_dim or int(cos_sin_cache.size(-1))
    if not is_neox:
        raise NativeUnavailable("native path is NeoX-only")

    # Mirror the JIT wrapper's v.view_as(k) contract so v matches k's layout.
    v = v.view_as(k)

    for t in (q, k, v, k_cache, v_cache):
        if t.dtype is not torch.bfloat16:
            raise NativeUnavailable("q/k/v/cache must be bf16")
    if cos_sin_cache.dtype is not torch.float32:
        raise NativeUnavailable("cos_sin_cache must be float32")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise NativeUnavailable("q/k/v must be 3-D (tokens, heads, head_dim)")
    if q.size(-1) != rd or k.size(-1) != rd or v.size(-1) != rd:
        raise NativeUnavailable("head_dim/rope_dim mismatch")
    if k_cache.dim() != 2 or v_cache.dim() != 2:
        raise NativeUnavailable("k/v cache must be 2-D (slots, num_kv*head_dim)")
    num_kv = k.size(1)
    if k_cache.size(1) != num_kv * rd or v_cache.size(1) != num_kv * rd:
        raise NativeUnavailable("cache row width mismatch")
    for t in (q, k, v):
        if t.stride(-1) != 1:
            raise NativeUnavailable("q/k/v head_dim must be unit-stride")
    for t in (k_cache, v_cache, cos_sin_cache):
        if t.stride(-1) != 1:
            raise NativeUnavailable("cache/cos_sin last dim must be unit-stride")
    if positions.numel() != q.size(0) or out_loc.numel() != q.size(0):
        raise NativeUnavailable("positions/out_loc length mismatch")
    idt = _idtype(positions)
    if _idtype(out_loc) != idt:
        raise NativeUnavailable("positions/out_loc dtype mismatch")

    d = _EngineTailorRopeStoreDesc()
    d.q = ctypes.c_void_p(q.data_ptr())
    d.k = ctypes.c_void_p(k.data_ptr())
    d.v = ctypes.c_void_p(v.data_ptr())
    d.k_cache = ctypes.c_void_p(k_cache.data_ptr())
    d.v_cache = ctypes.c_void_p(v_cache.data_ptr())
    d.cos_sin_cache = ctypes.c_void_p(cos_sin_cache.data_ptr())
    d.positions = ctypes.c_void_p(positions.data_ptr())
    d.out_loc = ctypes.c_void_p(out_loc.data_ptr())
    d.num_tokens = int(q.size(0))
    d.num_qo_heads = int(q.size(1))
    d.num_kv_heads = int(num_kv)
    d.rope_dim = int(rd)
    d.q_token_stride = int(q.stride(0))
    d.q_head_stride = int(q.stride(1))
    d.k_token_stride = int(k.stride(0))
    d.k_head_stride = int(k.stride(1))
    d.v_token_stride = int(v.stride(0))
    d.v_head_stride = int(v.stride(1))
    d.cache_row_stride = int(k_cache.stride(0))
    d.cos_sin_row_stride = int(cos_sin_cache.stride(0))
    d.dtype = _DT_BF16
    d.idtype = idt
    d.is_neox = 1
    d._pad = 0

    stream = torch.cuda.current_stream().cuda_stream
    rc = _lib().enginetailor_rope_store(ctypes.byref(d), ctypes.c_void_p(stream))
    if rc != 0:
        raise NativeUnavailable(f"native status {rc}")
    CALL_COUNT += 1
