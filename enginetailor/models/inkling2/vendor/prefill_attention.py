# SPDX-License-Identifier: Apache-2.0
"""Full-attention prefill on the M5 tensor units (NAX) with the relative-bias
band, per-query sinks and causality computed in-kernel.

TASK native-prefill-full-attention-b, Rung 2. The kernel body is MLX 0.32.4's
``attention_nax`` (``mlx/backend/metal/kernels/steel/attn/kernels/
steel_attention_nax.h``, MIT, Copyright Apple Inc.) with its function
constants fixed (``do_causal`` on, no mask array, no ``save_lse``) and three
changes, none of which alters the set of keys or their logits:

* the zero-value sink starts each row's online softmax (``max = log2e*sink``,
  ``sum = 1``), as MLX's own ``has_sinks`` path does, but per query row instead
  of per head (the stock path carries it as a zero K/V row plus a mask column);
* key blocks within ``R`` of the query block add ``log2e * rel[i, h, d]`` for
  ``0 <= d < R`` -- the same bf16 value, scaled the same way, that the stock
  path's additive mask adds -- and every other visible key adds nothing (the
  stock mask adds exactly ``+0``);
* future keys are removed by the causal test (stock: ``-inf`` mask entries).

So per row the logits are bit-identical to the stock route's; only the fp32
summation grouping differs (no extra sink column shifting the key tiles), the
faithful class. No mask is materialized, no K/V is concatenated and the visit
is one dispatch, so the cost is the unmasked NAX attention's.

Kill switch: ``ENGINETAILOR_INKLING2_FULL_NAX=0`` (or ``kernels._FULL_NAX =
False``) restores ``_masked_attention``.
"""

from __future__ import annotations

import re
from pathlib import Path

import mlx.core as mx
from metalinfer import read_include

_INCLUDE_ROOT = Path(mx.__file__).resolve().parent / "include"
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')


def _inline(rel: str, seen: set) -> str:
    """Inline MLX's quoted kernel headers (the JIT compiler has no include path)."""
    if rel in seen:
        return ""
    seen.add(rel)
    out = []
    for line in (_INCLUDE_ROOT / rel).read_text().splitlines():
        m = _INCLUDE_RE.match(line)
        if m:
            out.append(_inline(m.group(1), seen))
        elif line.strip() == "#pragma once":
            continue
        else:
            out.append(line)
    return "\n".join(out)


_KERNEL_FN = read_include("nax_kernel.h")

_BODY = read_include("nax_kernel_body.h")

# NAX tile shape of MLX's own bf16 D=128 attention_nax instantiation.
_BQ = 64
_BK = 32
_kernel = None


def _header() -> str:
    seen: set = set()
    parts = [
        _inline("mlx/backend/metal/kernels/steel/attn/nax.h", seen),
        _inline("mlx/backend/metal/kernels/steel/utils.h", seen),
    ]
    return "\n".join([*parts, _KERNEL_FN])


def nax_full_attention(q, k, v, rel, sink, *, scale):
    """Full-attention (window 0) prefill block; same arguments/result as
    ``kernels._masked_attention(q, k, v, rel, sink, scale, 0, None)``.

    q: [B, Hq, L, 128] (the last L of S keys); k, v: [B, Hkv, S, 128];
    rel: [B, L, Hq, R]; sink: [B, L, Hq]. Returns [B, Hq, L, 128] (a transposed
    view of a [B, L, Hq, 128] buffer).
    """
    global _kernel
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="enginetailor_inkling2_full_nax",
            input_names=["q", "k", "v", "rel", "sink", "dims", "scale"],
            output_names=["out"],
            source=_BODY,
            header=_header(),
            ensure_row_contiguous=False,
        )
    dims = mx.array([length, s], dtype=mx.int32)
    out = _kernel(
        inputs=[q, k, v, rel, sink, dims, mx.array([scale], dtype=mx.float32)],
        template=[
            ("T", q.dtype),
            ("BQ", _BQ),
            ("BK", _BK),
            ("HQ", hq),
            ("HKV", hkv),
            ("R", rel.shape[-1]),
        ],
        grid=(((length + _BQ - 1) // _BQ) * 128, hq, b),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, length, hq, d)],
        output_dtypes=[q.dtype],
    )[0]
    return out.transpose(0, 2, 1, 3)
