# SPDX-License-Identifier: Apache-2.0
"""Vendored Inkling-2 text engine (Stage A) from oMLX 0.8.2.

Upstream: /Applications/oMLX.app/Contents/Resources/omlx/patches/inkling2/ (oMLX 0.8.2, Apache-2.0).
Only import paths were rewritten; see VENDOR.md for the per-file digests. Unlike upstream's package
``__init__``, this module does not register anything into ``mlx_lm``: the lane owns its model class.
"""

INKLING2_MODEL_TYPES = frozenset({"inkling2", "inkling2_loop"})

__all__ = ["INKLING2_MODEL_TYPES"]
