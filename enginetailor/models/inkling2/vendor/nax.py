# SPDX-License-Identifier: Apache-2.0
"""Lane-local NAX (M5 GPU tensor-unit) probe, vendored from oMLX 0.8.2.

Upstream: omlx/custom_kernels/nax.py re-exports omlx.custom_kernels.quant_matmul.fast.is_nax_available,
which prefers the app's compiled extension and otherwise uses the pure-Python mirror of
``mlx metal::is_nax_available()``. This lane does not import the app's compiled extension
(tasks/inkling2-native-engine.md section 2), so ``is_nax_available`` is the Python mirror
(``_nax_available_fallback``) AND the stock-metallib check (``_stock_mlx_has_nax``), copied verbatim;
the truth table equals upstream's fallback branch.
"""

from __future__ import annotations

import platform
import re
from pathlib import Path

import mlx.core as mx

_NAX_ARCH_RE = re.compile(r"applegpu_g(\d+)([a-z])")
_NAX_KERNEL_NEEDLE = b"affine_qmm_t_nax"

_stock_nax_cache: bool | None = None
_nax_available_cache: bool | None = None


def _nax_available_fallback(
    version: str | None = None, arch: str | None = None
) -> bool:
    """Python mirror of mlx metal::is_nax_available() for pre-NAX extensions."""
    if version is None or arch is None:
        if not mx.metal.is_available():
            return False
        if version is None:
            version = platform.mac_ver()[0]
        if arch is None:
            arch = str(mx.device_info().get("architecture", ""))
    try:
        release = tuple(int(part) for part in version.split(".")[:2])
    except ValueError:
        return False
    if len(release) < 2 or release < (26, 2):
        return False
    match = _NAX_ARCH_RE.fullmatch(arch)
    if match is None:
        return False
    gen = int(match.group(1))
    suffix = match.group(2)
    return gen >= (18 if suffix == "p" else 17)


def _stock_mlx_has_nax(lib_path: Path | None = None) -> bool:
    """True when the installed mlx wheel ships the NAX kernels.

    Wheels built for macOS < 26.2 are compiled with MLX_METAL_NO_NAX (e.g.
    the macosx_15 wheel in the sequoia app bundle): on those installs stock
    stays on the classic kernels even on M5 hardware, so route-to-stock
    decisions must not fire. Unreadable/absent metallibs (JIT builds) fall
    back to True, which reduces to the hardware-only gate.
    """
    global _stock_nax_cache
    if lib_path is None and _stock_nax_cache is not None:
        return _stock_nax_cache
    path = lib_path
    if path is None:
        core_file = getattr(mx, "__file__", None)
        if core_file is None:
            return True
        path = Path(core_file).parent / "lib" / "mlx.metallib"
    found = True
    try:
        if path.is_file():
            overlap = len(_NAX_KERNEL_NEEDLE) - 1
            tail = b""
            found = False
            with open(path, "rb") as f:
                while chunk := f.read(1 << 23):
                    if _NAX_KERNEL_NEEDLE in tail + chunk:
                        found = True
                        break
                    tail = chunk[-overlap:]
    except OSError:
        found = True
    if lib_path is None:
        _stock_nax_cache = found
    return found


def is_nax_available() -> bool:
    """True when stock MLX will dispatch to the M5 tensor-unit (NAX) kernels."""
    global _nax_available_cache
    if _nax_available_cache is None:
        _nax_available_cache = _nax_available_fallback() and _stock_mlx_has_nax()
    return _nax_available_cache


__all__ = ["is_nax_available"]
