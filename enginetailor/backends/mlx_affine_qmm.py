"""Runtime MLX affine quantized GEMM retile for Qwen-Image 2.1.

This module is the promoted runtime form of the round-6 candidate that lived in
``experiments/qwen-image21-timeline-m4-20261105/qmm_tile_kernel.py``.  It
instantiates MLX's own ``qmm_t_impl`` header template through
``mx.fast.metal_kernel`` with a larger ``BM`` (default ``BM=64, BK=BN=32``) so
each dequantized weight tile is reused across twice as many M rows.  The math
and FP32 K-accumulation order are unchanged; only the compile-time tile and
dispatch grid change.

Round 16 (#214) adds **ragged-M**: since round 15 measured 1328x1328
(M = 27,556 = 430*64 + 36 image tokens) with ``tiled 0/461`` -- the BM64
kernel never fired there -- eligible calls with ``M % BM != 0`` now use the
BM64 kernel too.  MLX's ``qmm_t_impl`` masks the M tail natively
(``num_els = min(BM, M - y_row)``, ``BlockLoader::load_safe`` +
``store_result_safe`` for the boundary threadgroup, grid is already
``ceil(M/BM)`` M-threadgroups), so no tail kernel or BM32 remainder variant is
needed: one launch, same template, bit-identical outputs (per-output FP32
accumulation order depends only on the unchanged BK chunking).  Setting
``QWENIMG_QMM_RAGGED=0`` restores the round-6..15 divisible-only eligibility
(the exact rollback arm for paired A/B measurement).

Round 16 follow-up (#214 comment 6704449095) adds a defensive **min-tail
eligibility**: ragged-M only engages when the M remainder is large enough,
``M % BM >= QWENIMG_QMM_RAGGED_MIN_TAIL`` (default 32).  The e2e evidence
showed every measured tier is unaffected by this rule (512^2 / 1024x576
have remainder 0; 1328^2 has remainder 36 >= 32), so it is a guard for
unmeasured odd shapes, per the Lead's request.  Calls with a smaller
nonzero remainder fall back to the stock op with reason
``M_tail_below_min``.

Integration contract
--------------------
* The backend is **enabled by default** when ``measure.py`` imports it.
* ``QWENIMG_QMM_BM64=0`` (also ``false``/``off``/``no``) restores the stock
  ``mx.quantized_matmul`` rollback path.
* ``QWENIMG_QMM_RAGGED=0`` keeps BM64 but restricts it to ``M % BM == 0``
  calls (round-15 behaviour; default is ragged allowed).
* ``QWENIMG_QMM_RAGGED_MIN_TAIL=<int>`` (default 32) sets the minimum
  nonzero ``M % BM`` remainder for which ragged-M engages.
* Ineligible calls (text-cache, modulation heads, unsupported dtypes/shapes)
  fall through to the saved original op, counted in ``fallback_reasons``.
* MLX is imported lazily so ``python -m enginetailor.smoke`` can import this
  module structurally on hosts without MLX.

The header inlining reads the installed MLX headers read-only and never edits
``site-packages``.  Header inline and the Metal library compile are lazy and
are therefore a real per-process cost of the first retiled call.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Mapping

ENV_VAR = "QWENIMG_QMM_BM64"
RAGGED_ENV_VAR = "QWENIMG_QMM_RAGGED"
MIN_TAIL_ENV_VAR = "QWENIMG_QMM_RAGGED_MIN_TAIL"
DEFAULT_MIN_TAIL = 32
DEFAULT_TILES: tuple[int, int, int] = (64, 32, 32)  # BM, BK, BN
STOCK_TILES: tuple[int, int, int] = (32, 32, 32)

MODE_RE = re.compile(r"^qmm-bm(\d+)-bk(\d+)-bn(\d+)$")
QUOTED_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$')

# Files MLX itself concatenates for the affine qmm (quantized.metal):
# metal::gemm() + metal::quantized_utils() + metal::quantized(); the leading
# metal::utils() is prepended automatically by mx.fast.metal_kernel.
ROOT_HEADERS = (
    "mlx/backend/metal/kernels/steel/gemm/gemm.h",
    "mlx/backend/metal/kernels/quantized_utils.h",
    "mlx/backend/metal/kernels/quantized.h",
)

# Same body as the stock affine_qmm_t entry, parameterised on BM/BK/BN.
# Attribute names must appear literally so metal_kernel appends them to the
# generated kernel signature.
SOURCE = r"""
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  uint3 tid = threadgroup_position_in_grid;
  uint lid = thread_index_in_threadgroup;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
  qmm_t_impl<T, group_size, bits, aligned_N, BM, BK, BN>(
      w, scales, biases, x, y, Xs, Ws,
      kdim, ndim, mdim, kdim,
      tid, lid, simd_gid, simd_lid);
"""

_ORIGINAL: Any = None
_MODE: str | None = None
_TILES: tuple[int, int, int] | None = None
_RAGGED = True
_MIN_TAIL = DEFAULT_MIN_TAIL
_INSTALLED = False
_HEADER: str | None = None
_HEADER_INLINE_MS = 0.0
_KERNELS: dict[tuple[int, int, int, str], object] = {}
_COUNTS: dict[str, int] = {}
_FALLBACK: dict[str, int] = {}
_RAGGED_ROWS: list[int] = []
_FIRST_CALL_BUILD_MS: float | None = None
_COMPILED_SOURCES = 0


def _mlx():
    """Import MLX lazily (keeps CPU smoke structurally green)."""
    import mlx.core as mx

    return mx


def _flag_from_env(var: str, environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    raw = env.get(var)
    if raw is None:
        return True
    value = raw.strip().lower()
    if value in {"", "1", "true", "on", "yes"}:
        return True
    if value in {"0", "false", "off", "no"}:
        return False
    raise ValueError(
        f"{var} must be one of 0/1/false/true/off/on/no/yes, got {raw!r}")


def enabled_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """Default-on switch; ``QWENIMG_QMM_BM64=0`` selects the rollback path."""
    return _flag_from_env(ENV_VAR, environ)


def ragged_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """Default-on ragged-M switch; ``QWENIMG_QMM_RAGGED=0`` restricts BM64 to
    ``M % BM == 0`` calls (the round-6..15 behaviour)."""
    return _flag_from_env(RAGGED_ENV_VAR, environ)


def min_tail_from_env(environ: Mapping[str, str] | None = None) -> int:
    """``QWENIMG_QMM_RAGGED_MIN_TAIL`` (default 32): minimum nonzero
    ``M % BM`` remainder for which ragged-M engages.  Must be in
    ``[0, BM)``; validated against the installed tiles in :func:`install`."""
    env = os.environ if environ is None else environ
    raw = env.get(MIN_TAIL_ENV_VAR)
    if raw is None or raw.strip() == "":
        return DEFAULT_MIN_TAIL
    try:
        return int(raw)
    except ValueError:
        raise ValueError(
            f"{MIN_TAIL_ENV_VAR} must be an integer, got {raw!r}") from None


def parse_mode(mode: str) -> tuple[int, int, int]:
    """``qmm-bm<BM>-bk<BK>-bn<BN>`` -> (BM, BK, BN)."""
    match = MODE_RE.match(mode)
    if not match:
        raise ValueError(
            f"unsupported candidate mode {mode!r}; expected qmm-bm<BM>-bk<BK>-bn<BN>")
    bm, bk, bn = (int(part) for part in match.groups())
    if bm <= 0 or bk <= 0 or bn <= 0:
        raise ValueError(f"tile dimensions must be positive in {mode!r}")
    # qmm_t_impl static asserts (MLX 0.32.3 quantized.h): BK >= SIMD_SIZE
    # (32) and BK % SIMD_SIZE == 0, so BK is 32 or 64 for our group size.
    if bk < 32 or bk % 32:
        raise ValueError(f"BK must be >= 32 and a multiple of 32 in {mode!r}")
    # QuantizedBlockLoader: 2*BN <= group_size (64) -> BN <= 32.
    if bn > 32:
        raise ValueError(f"BN must be <= 32 for group_size=64 in {mode!r}")
    return bm, bk, bn


def mode_for_tiles(tiles: tuple[int, int, int]) -> str:
    """(BM, BK, BN) -> ``qmm-bm<BM>-bk<BK>-bn<BN>``."""
    bm, bk, bn = tiles
    mode = f"qmm-bm{bm}-bk{bk}-bn{bn}"
    if parse_mode(mode) != (bm, bk, bn):
        raise ValueError(f"invalid tile tuple {tiles!r}")
    return mode


def _inline_header(mx) -> str:
    """Recursively inline MLX's installed kernel headers, read-only."""
    include_root = Path(mx.__file__).resolve().parent / "include"
    memo: dict[str, str] = {}
    seen: set[str] = set()

    def inline(rel: str) -> str:
        # The seen guard must precede the memo: a memoized file already in the
        # current include chain must not be appended a second time.
        if rel in seen:
            return ""
        seen.add(rel)
        if rel in memo:
            return memo[rel]
        text = (include_root / rel).read_text(encoding="utf-8")
        out: list[str] = []
        for line in text.splitlines(keepends=False):
            match = QUOTED_INCLUDE.match(line)
            if match:
                child = match.group(1)
                if child.endswith(".h"):
                    out.append(inline(child))
                continue  # quoted includes are expanded, not preserved
            if "#pragma once" in line:
                continue
            out.append(line)  # angle includes (<metal_*>) are preserved
        joined = "\n".join(out)
        memo[rel] = joined
        return joined

    return "\n".join(inline(rel) for rel in ROOT_HEADERS)


def _ensure_header() -> str:
    global _HEADER, _HEADER_INLINE_MS
    if _HEADER is None:
        mx = _mlx()
        started = time.perf_counter()
        _HEADER = _inline_header(mx)
        _HEADER_INLINE_MS = (time.perf_counter() - started) * 1e3
    return _HEADER


def _get_kernel(bm: int, bk: int, bn: int, dtype):
    global _COMPILED_SOURCES
    mx = _mlx()
    key = (bm, bk, bn, str(dtype))
    if key not in _KERNELS:
        _COMPILED_SOURCES += 1
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"affine_qmm_tile_bm{bm}_bk{bk}_bn{bn}",
            input_names=["w", "scales", "biases", "x", "kdim", "ndim", "mdim"],
            output_names=["y"],
            source=SOURCE,
            header=_ensure_header(),
        )
    return _KERNELS[key]


def _eligible(x, w, scales, biases, transpose, group_size, bits, mode,
              tiles: tuple[int, int, int],
              allow_ragged: bool, min_tail: int) -> str | None:
    """Return None when the call may be retiled, else a fallback reason.

    mflux feeds mflux ``nn.QuantizedLinear`` a (batch, tokens, hidden) tensor,
    so ``x.ndim == 3`` in the real model.  MLX's own ``QuantizedMatmul::eval_gpu``
    then computes ``M = x.size() / K`` for a row-contiguous x with a 2-D
    weight (``non_batched`` rule) -- the batch dimension is flattened into M.
    We apply exactly that rule after ``mx.contiguous(x)`` in
    :func:`retiled_matmul`, which is the Python-side equivalent of MLX's
    ``ensure_row_contiguous_matrix`` (last-two-dims contiguous) plus its
    row-contiguity requirement for ``non_batched``.

    ``allow_ragged`` (round 16, issue #214): when True, ``M % BM != 0`` no
    longer disqualifies a call.  MLX's ``qmm_t_impl`` masks the M tail
    natively (``num_els = min(BM, M - y_row)``; ``load_safe`` /
    ``store_result_safe`` on the boundary threadgroup), so the BM64 template
    is launched with ``ceil(M/BM)`` M-threadgroups exactly like the stock
    BM=32 kernel handles any M.  Per-output FP32 accumulation order depends
    only on the unchanged BK chunking, so outputs stay bit-identical to
    stock.  When False, the round-6..15 divisible-only rule applies.

    ``min_tail`` (round 16 follow-up, #214 comment 6704449095): with ragged
    allowed, a nonzero remainder smaller than ``min_tail`` rows still falls
    back to stock (reason ``M_tail_below_min``) so unmeasured odd shapes with
    tiny tails keep the stock BM=32 occupancy profile.  Measured tiers are
    unaffected (512^2 / 1024x576: remainder 0; 1328^2: remainder 36 >= 32).
    """
    mx = _mlx()
    if mode != "affine":
        return "mode_not_affine"
    if not transpose:
        return "not_transpose"
    if scales is None:
        return "no_scales"
    if biases is None:
        return "no_biases"
    if x.ndim < 2 or w.ndim != 2:
        return "not_matrix"
    if w.dtype != mx.uint32:
        return "weight_not_uint32"
    if x.dtype != mx.bfloat16 or scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        return "dtype_not_bf16"
    # Affine mode defaults (MLX ops.cpp quantization_params_from_mode).
    if (64 if group_size is None else group_size) != 64:
        return "not_gs64"
    if (4 if bits is None else bits) != 4:
        return "not_b4"
    k = x.shape[-1]
    m = x.size // k
    n = w.shape[0]
    bm, bk, bn = tiles
    if m < 512 or k < 1024 or n < 1024:
        return "shape_below_image_projection_floor"
    if m % bm:
        if not allow_ragged:
            return "M_not_divisible_by_BM"
        if m % bm < min_tail:
            return "M_tail_below_min"
    if k % bk:
        return "K_not_divisible_by_BK"
    if n % bn:
        return "N_not_divisible_by_BN"
    if n % 8:
        return "N_not_multiple_of_8_for_aligned_N"
    return None


def retiled_matmul(x, w, scales, biases, tiles: tuple[int, int, int] | str,
                   stream=None):
    """Run the retiled kernel for ``tiles=(BM, BK, BN)``; returns the output.

    Public so the op-level probe drives the *same* dispatch the end-to-end
    patch uses (probe and e2e must not be two different implementations).

    ``x`` may have leading batch dims; it is made row-contiguous and treated
    as ``(x.size // K, K)`` rows, matching MLX's ``non_batched`` qmm path
    (grid ``B = out.size / M / N = 1``).  The returned array keeps
    ``x.shape[:-1] + (N,)``.
    """
    mx = _mlx()
    if isinstance(tiles, str):
        tiles = parse_mode(tiles)
    bm, bk, bn = tiles
    x = mx.contiguous(x)  # no-op when already row-contiguous
    m = x.size // x.shape[-1]
    k = x.shape[-1]
    n = w.shape[0]
    tg = (32, 2, 2)  # stock qmm dispatch group_dims(32, wn=2, wm=2)
    grid = (((n + bn - 1) // bn) * tg[0],
            ((m + bm - 1) // bm) * tg[1], 1 * tg[2])
    out = _get_kernel(bm, bk, bn, x.dtype)(
        inputs=[w, scales, biases, x,
                mx.array(k, mx.int32), mx.array(n, mx.int32), mx.array(m, mx.int32)],
        output_shapes=[tuple(x.shape[:-1]) + (n,)], output_dtypes=[x.dtype],
        grid=grid, threadgroup=tg,
        template=[("T", x.dtype), ("group_size", 64), ("bits", 4),
                  ("aligned_N", True), ("BM", bm), ("BK", bk), ("BN", bn)],
        stream=stream,
    )[0]
    return out


def _quantized_matmul(x, w, scales=None, biases=None, transpose=True,
                      group_size=None, bits=None, mode="affine", *, stream=None):
    """Drop-in ``mx.quantized_matmul``; retiles eligible calls, else stock."""
    global _FIRST_CALL_BUILD_MS
    tiles = _TILES
    reason = (_eligible(x, w, scales, biases, transpose, group_size, bits, mode,
                        tiles, _RAGGED, _MIN_TAIL)
              if tiles is not None else "not_installed")
    if reason is not None:
        _FALLBACK[reason] = _FALLBACK.get(reason, 0) + 1
        if _ORIGINAL is None:
            raise RuntimeError("qmm backend fallback requested without an original op")
        return _ORIGINAL(x, w, scales, biases=biases, transpose=transpose,
                         group_size=group_size, bits=bits, mode=mode, stream=stream)

    if x.size // x.shape[-1] % tiles[0]:
        _COUNTS["ragged_calls"] = _COUNTS.get("ragged_calls", 0) + 1
        _RAGGED_ROWS.append(int(x.size // x.shape[-1]))
    started = time.perf_counter()
    out = retiled_matmul(x, w, scales, biases, tiles, stream=stream)
    build_ms = (time.perf_counter() - started) * 1e3
    if _FIRST_CALL_BUILD_MS is None:
        _FIRST_CALL_BUILD_MS = build_ms
    _COUNTS["tiled_calls"] = _COUNTS.get("tiled_calls", 0) + 1
    return out


def install(tiles: tuple[int, int, int] | str = DEFAULT_TILES,
            trace=None, *, ragged: bool = True,
            min_tail: int | None = None) -> dict:
    """Patch ``mlx.core.quantized_matmul`` before model load.

    ``tiles`` may be a ``(BM, BK, BN)`` tuple or a ``qmm-bm..-bk..-bn..`` mode
    string (the latter preserves the round-6 harness ABI).  ``ragged=False``
    restores the round-6..15 divisible-only M eligibility (round-16 rollback
    arm).  ``min_tail`` (default: read ``QWENIMG_QMM_RAGGED_MIN_TAIL``) is the
    minimum nonzero ``M % BM`` remainder for which ragged-M engages; it must
    be in ``[0, BM)``.  Re-installing the same selection is idempotent;
    switching selections in one process raises.
    """
    global _ORIGINAL, _MODE, _TILES, _RAGGED, _MIN_TAIL, _INSTALLED
    if min_tail is None:
        min_tail = min_tail_from_env()
    if isinstance(tiles, str):
        tile_tuple = parse_mode(tiles)
        mode = tiles
    else:
        tile_tuple = tuple(int(v) for v in tiles)
        mode = mode_for_tiles(tile_tuple)  # validates
    if not 0 <= int(min_tail) < tile_tuple[0]:
        raise ValueError(
            f"min_tail must be in [0, BM={tile_tuple[0]}), got {min_tail!r}")
    mx = _mlx()
    if _INSTALLED:
        if _TILES == tile_tuple and _RAGGED == ragged and _MIN_TAIL == int(min_tail):
            return stats()
        raise RuntimeError(
            f"qmm tile backend already installed as {_MODE} ragged={_RAGGED} "
            f"min_tail={_MIN_TAIL}, cannot switch to {mode} ragged={ragged} "
            f"min_tail={min_tail} in one process")
    _ORIGINAL = mx.quantized_matmul
    _MODE = mode
    _TILES = tile_tuple
    _RAGGED = ragged
    _MIN_TAIL = int(min_tail)
    mx.quantized_matmul = _quantized_matmul
    _INSTALLED = True
    _COUNTS["install_calls"] = _COUNTS.get("install_calls", 0) + 1
    return stats()


def uninstall() -> dict:
    """Restore the original op (rollback path; fresh processes usually skip this)."""
    global _INSTALLED, _MODE, _TILES, _RAGGED, _MIN_TAIL
    if _INSTALLED and _ORIGINAL is not None:
        mx = _mlx()
        mx.quantized_matmul = _ORIGINAL
    _INSTALLED = False
    _MODE = None
    _TILES = None
    _RAGGED = True
    _MIN_TAIL = DEFAULT_MIN_TAIL
    return stats()


def install_from_env(environ: Mapping[str, str] | None = None) -> dict:
    """Install the default-on runtime selection, or roll back to stock."""
    env = os.environ if environ is None else environ
    raw = env.get(ENV_VAR)
    enabled = enabled_from_env(env)
    min_tail = min_tail_from_env(env)
    if not enabled:
        if _INSTALLED:
            uninstall()
        receipt = {"env_var": ENV_VAR, "env_value": raw, "enabled": False,
                   "min_tail": min_tail}
        receipt.update(stats())
        return receipt
    ragged = ragged_from_env(env)
    if not _INSTALLED:
        install(DEFAULT_TILES, ragged=ragged, min_tail=min_tail)
    elif (_TILES != DEFAULT_TILES or _RAGGED != ragged
          or _MIN_TAIL != min_tail):
        raise RuntimeError(
            f"qmm backend already installed as {_MODE} ragged={_RAGGED} "
            f"min_tail={_MIN_TAIL}, cannot switch to the default "
            f"{mode_for_tiles(DEFAULT_TILES)} ragged={ragged} "
            f"min_tail={min_tail} in one process")
    receipt = {"env_var": ENV_VAR, "env_value": raw, "enabled": True,
               "ragged_env_var": RAGGED_ENV_VAR,
               "ragged_env_value": env.get(RAGGED_ENV_VAR), "ragged": ragged,
               "min_tail_env_var": MIN_TAIL_ENV_VAR,
               "min_tail_env_value": env.get(MIN_TAIL_ENV_VAR),
               "min_tail": _MIN_TAIL}
    receipt.update(stats())
    return receipt


def stats() -> dict:
    """Receipt record for ``measure.py``; call at end of the process."""
    return {
        "mode": _MODE,
        "tiles": list(_TILES) if _TILES else None,
        "ragged": _RAGGED,
        "min_tail": _MIN_TAIL,
        "installed": _INSTALLED,
        "header_inline_ms": round(_HEADER_INLINE_MS, 3),
        "header_chars": len(_HEADER) if _HEADER is not None else 0,
        "compiled_sources": _COMPILED_SOURCES,
        "kernel_objects": len(_KERNELS),
        "tiled_calls": _COUNTS.get("tiled_calls", 0),
        "ragged_calls": _COUNTS.get("ragged_calls", 0),
        "ragged_m_values": sorted(set(_RAGGED_ROWS)),
        "fallback_calls": sum(_FALLBACK.values()),
        "fallback_reasons": dict(sorted(_FALLBACK.items())),
        "first_call_build_ms": (None if _FIRST_CALL_BUILD_MS is None
                                else round(_FIRST_CALL_BUILD_MS, 3)),
    }
