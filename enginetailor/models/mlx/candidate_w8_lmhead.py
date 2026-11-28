"""External MLX performance candidate: the ``w8-lmhead`` lane.

``CANDIDATE_VARIANT = "w8-lmhead"``.  Registered in
:data:`enginetailor.models.mlx.runner.EXTERNAL_MLX_CANDIDATE_MODULES`.  This lane is the
shipping ``w8-scoped`` default **plus one role**: the tied
``embed_tokens``/``lm_head`` table.

Nothing about the scoped lane is restated or re-tuned here.  ``install`` calls
:func:`enginetailor.mlx_candidate_w8_scoped.install` verbatim -- which itself imports
:data:`QUANT_BITS`, :func:`quant_group_size`, :data:`QUANT_MODE` and
:data:`ATTENTION_PROJECTIONS` from the merged ``w8-transformer`` lane -- so the
bits, the group size, the quantized transformer roles and the ``M`` threshold
cannot drift from the accepted default.  This module adds the table and only the
table.

Why the table, and why it is the risky role
-------------------------------------------
``lm_head`` is the last large BF16 role on the scoped lane: 311.16 MB of a
per-token byte budget the lane has otherwise cut to ~468 MB packed transformer
weight plus ~73 MB KV.  Quantizing it to W8 at the scoped lane's group size
returns ~145.9 MB -- about 17% of that lane's remaining byte traffic -- and
``runs/mlx-decode-roofline-attribution/`` measured W8 realising 85-103% of its
byte reduction on decode-shape GEMVs.

It is also the one role every W8 lane so far deliberately excluded, because it
produces the logits whose top-1 the gate judges.  The measured margin is one
token wide: the unscoped lane gated 127/128, the scoped lane 126/128, against a
>=126/128 bar.

Not a pure output-projection change: the table is tied
-----------------------------------------------------
``mlx_lm.models.qwen3.Model.__call__`` reaches the same array twice --
``self.model.embed_tokens(inputs)`` for the input gather and
``self.model.embed_tokens.as_linear(out)`` for the output projection.  There is
one table, so quantizing it changes **both**.  This lane therefore swaps the
``nn.Embedding`` for the public :class:`mlx.nn.QuantizedEmbedding` built by
``QuantizedEmbedding.from_embedding``, whose ``__call__`` gathers packed rows and
dequantizes them and whose ``as_linear`` is ``mx.quantized_matmul`` -- both are
MLX's own implementations, not transcriptions.

The gather is cheap either way (511 rows once at prefill, one row per decode
step) but it is **not numerically free**: the embedding vectors that enter layer
0 are now W8-rounded, so the perturbation the gate sees is the *composition* of a
rounded input embedding and a rounded output projection, not the output
projection alone.  That is a strictly harder test than "quantize lm_head", and it
is the honest one for a tied table.

Why the table is quantized at every M while the transformer roles stay scoped
-----------------------------------------------------------------------------
The scoped lane keeps both weight sets per transformer role and dispatches on
``M``.  The table cannot do that and still pass this task's bar: the win
condition is that quantizing it *returns* bytes, so the BF16 table must be
released, and once it is released there is no BF16 arm to dispatch to.

This costs nothing on this target's workload, because **the tied projection is
only ever evaluated at M=1**.  Both prefill paths -- ``MlxSession.append_logits``
and the public ``mlx_lm.generate.generate_step`` -- chunk the prompt, evaluate
only ``[c.state for c in cache]`` for every chunk but the last, and take the
final token through a one-token forward.  MLX is lazy, so the ``as_linear``
graph built over a 511-token chunk is dropped without ever being computed.  The
M>1 output projection is therefore not a path this lane makes slower or less
faithful; it is a path that does not execute.  TTFT is measured rather than
argued, and the input gather at M=511 *is* executed and *is* quantized.

Memory
------
Unlike the scoped lane -- which holds two weight sets per transformer role and
STOPped at +115.61 MB against the then-BF16 tip default -- this role holds one.
At the scoped lane's group size the [151936, 1024] BF16 table (311.16 MB) is
replaced by 155.58 MB packed plus 9.72 MB of scales/biases, so the lane returns
~145.86 MB against the default it is measured against.

Group size
----------
:func:`table_group_size` defaults to the scoped lane's :func:`quant_group_size`
so the shipped configuration is "same bits, same group size, one more role".
``ENGINETAILOR_W8_LMHEAD_GROUP_SIZE`` overrides **the table only**, which is the TASK's
single authorized retry knob: a finer group trades byte saving for fidelity
without touching the transformer roles.

VERDICT (mlx-w8-lm-head, 2026-07-25): STOP / UNSTABLE_PRODUCT_AB
----------------------------------------------------------------
Kept as a registered opt-in variant; ``DEFAULT_MLX_VARIANT`` untouched.

The shipping ``w8-scoped`` lane plus weight-only W8 on the tied
``embed_tokens``/``lm_head`` table, through ``mlx.nn.QuantizedEmbedding``, at the
scoped lane's bits (8) and group size (64); the BF16 table is released.

**The quality razor did not cut.**  Gate **127/128** main and **64/64**
sequential B4 -- one token better than the 126/128 and 63/64 of the default it
extends -- with split-prefill 2/2, Paris, and the control convicted 0/128 +
0/64.  The single authorized finer-group retry was not needed.

Returns **145.86 MB** of resident weight (exactly the predicted figure) and
**150.04 MB** of isolated peak, landing at 2457.33 MB against the tip default's
2607.37 MB -- the first W8 lane on this target to return bytes rather than spend
them.  Decode: median block B/A **0.899144** then **0.904520**, five same-sign
negative blocks both times; synchronized isolated **11.324 vs 12.553 ms/token
(-9.79%)**, crossing both Q8 anchors (-19.29% vs 14.030 ms eval-token, -26.07%
vs 15.317 ms wall-token).  TTFT unmoved (-20.311 / -3.133 ms).

**Stopped only on block CV: 5.6409% then 3.1570% against a 3.0% bar**, on a host
at load average ~10 -- the pre-committed ``UNSTABLE_PRODUCT_AB`` clause.  It
reopens on a single quiet-host re-run of ``evidence/product_ab_probe.py``; no
source change is required.  See RESULT.md for the full measurement set and for
the pre-existing ``enginetailor.models.mlx.bench_product_ab`` blocker that forced the probe.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from enginetailor.models.mlx.candidate_w8_transformer import (
    QUANT_BITS,
    QUANT_MODE,
    quant_group_size,
)

CANDIDATE_VARIANT = "w8-lmhead"

# The TASK authorizes exactly ONE finer-group retry, for the table alone.  This
# knob is that retry: it never reaches the transformer roles, which read the
# scoped lane's ``ENGINETAILOR_W8_GROUP_SIZE`` / default 64.
TABLE_GROUP_SIZE_ENV = "ENGINETAILOR_W8_LMHEAD_GROUP_SIZE"

# Rows used by the install-time probes.  Enough to exercise many groups and many
# scale magnitudes; small enough that dequantizing them does not materialize a
# second copy of a 311 MB table while the peak is being measured.
_PROBE_ROWS = 4096


def table_group_size() -> int:
    """Return the tied table's affine group size.

    Defaults to the scoped lane's group size, so the shipped configuration adds
    a role rather than a second quantization recipe.
    """

    raw = os.environ.get(TABLE_GROUP_SIZE_ENV)
    if raw is None or not raw.strip():
        return quant_group_size()
    group_size = int(raw)
    if group_size <= 0 or group_size & (group_size - 1):
        raise ValueError(
            f"{TABLE_GROUP_SIZE_ENV} must be a positive power of two, got {raw!r}"
        )
    return group_size


def _tied_embedding(model: Any) -> Any:
    """Return the one ``nn.Embedding`` that is both input table and ``lm_head``.

    Refuses anything else: on an untied checkpoint ``Model.__call__`` would use a
    separate ``lm_head`` and this lane would quantize the input table while
    leaving the output projection BF16 -- silently measuring a different
    experiment.
    """

    inner = getattr(model, "model", None)
    embedding = getattr(inner, "embed_tokens", None)
    if inner is None or embedding is None:
        raise ValueError(
            "w8-lmhead requires a Qwen3 model exposing model.embed_tokens"
        )
    if not bool(getattr(model.args, "tie_word_embeddings", False)):
        raise RuntimeError(
            "w8-lmhead targets the tied table; this checkpoint is untied and "
            "its lm_head would stay BF16"
        )
    if getattr(model, "lm_head", None) is not None:
        raise RuntimeError(
            "w8-lmhead found a separate lm_head alongside a tied table"
        )
    if not hasattr(embedding, "as_linear"):
        raise RuntimeError(
            "w8-lmhead requires the embedding to expose as_linear (the tied "
            "output projection)"
        )
    return inner, embedding


def _assert_table_quantization_faithful(
    quantized: Any,
    reference_rows: Any,
    group_size: int,
    bits: int,
) -> None:
    """Prove the packed table is faithful *and* actually in the path.

    Two failure modes, both silent.  A ``group_size``/``bits``/``mode`` mismatch
    between :func:`mx.quantize` and :func:`mx.quantized_matmul` does not raise --
    it returns wrong logits at full speed.  And a table that is somehow still
    BF16-exact would mean the quantization never landed, so the whole experiment
    would report a null result as a pass.  ``reference_rows`` is a BF16 copy of
    the first :data:`_PROBE_ROWS` rows captured *before* the table was released.
    """

    import mlx.core as mx

    rows = int(reference_rows.shape[0])
    packed = quantized["weight"][:rows]
    scales = quantized["scales"][:rows]
    biases = quantized["biases"][:rows]
    dequantized = mx.dequantize(
        packed, scales, biases, group_size=group_size, bits=bits, mode=QUANT_MODE
    )

    dims = int(reference_rows.shape[-1])
    x = (
        (mx.arange(dims, dtype=mx.float32) / float(dims) - 0.5)
        .reshape(1, 1, dims)
        .astype(mx.bfloat16)
    )
    dequant_matmul = (x @ dequantized.T).astype(mx.float32)
    gemv = mx.quantized_matmul(
        x,
        packed,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=QUANT_MODE,
    ).astype(mx.float32)
    scale = float(mx.max(mx.abs(dequant_matmul)).item())
    if not scale > 0.0:
        raise RuntimeError("w8-lmhead consistency probe produced a zero row")
    drift = float(mx.max(mx.abs(dequant_matmul - gemv)).item()) / scale
    if drift > 1e-2:
        raise RuntimeError(
            "w8-lmhead quantized_matmul disagrees with dequantize@matmul by "
            f"{drift:.4f} relative -- the group_size/bits used to pack the "
            "table and to project with it have drifted"
        )

    bf16_matmul = (x @ reference_rows.T).astype(mx.float32)
    bf16_scale = float(mx.max(mx.abs(bf16_matmul)).item())
    error = float(mx.max(mx.abs(bf16_matmul - gemv)).item()) / bf16_scale
    if error == 0.0:
        raise RuntimeError(
            "w8-lmhead projection is bit-identical to the BF16 table; the "
            "quantization did not land and the lane would measure nothing"
        )
    if error > 5e-2:
        raise RuntimeError(
            f"w8-lmhead projection deviates from BF16 by {error:.4f} relative, "
            "far beyond weight-only W8 rounding"
        )

    # The tied gather is the second consumer of the same table.  Check it
    # against the same dequantized rows so a layout error in the row gather --
    # which would corrupt every token's input embedding -- cannot hide behind a
    # correct output projection.
    ids = mx.array([[0, 1, rows - 1]], dtype=mx.uint32)
    gathered = quantized(ids).astype(mx.float32)
    expected = dequantized[mx.array([0, 1, rows - 1])].astype(mx.float32)
    gather_scale = float(mx.max(mx.abs(expected)).item())
    gather_error = float(mx.max(mx.abs(gathered[0] - expected)).item())
    if not gather_scale > 0.0 or gather_error / gather_scale > 1e-6:
        raise RuntimeError(
            "w8-lmhead quantized gather disagrees with dequantize of the same "
            "rows; the input embedding path is not reading the packed table "
            "correctly"
        )


def _quantize_tied_table(model: Any, group_size: int, bits: int) -> dict[str, int]:
    """Replace the tied BF16 table with :class:`mlx.nn.QuantizedEmbedding`.

    ``from_embedding`` is MLX's own conversion, so the packed layout, the gather
    and the tied ``as_linear`` are all public-API code paths rather than local
    transcriptions.  The BF16 table is deleted afterwards: keeping it would leave
    the 311.16 MB resident and forfeit the bytes this lane exists to return.
    The rebind is one-way for this runner's lifetime -- ``MlxRunner.close``
    discards the model immediately after ``cleanup()``.
    """

    import mlx.core as mx
    import mlx.nn as nn

    inner, embedding = _tied_embedding(model)
    weight = embedding.weight
    if weight.dtype != mx.bfloat16:
        raise RuntimeError(
            f"w8-lmhead expects a BF16 tied table, got {weight.dtype}"
        )
    if int(weight.shape[-1]) % group_size:
        raise ValueError(
            f"table row width {weight.shape[-1]} is not divisible by group "
            f"size {group_size}"
        )
    released = int(weight.nbytes)
    rows = min(_PROBE_ROWS, int(weight.shape[0]))
    reference_rows = mx.array(weight[:rows])
    mx.eval(reference_rows)

    quantized = nn.QuantizedEmbedding.from_embedding(
        embedding, group_size=group_size, bits=bits, mode=QUANT_MODE
    )
    mx.eval(quantized["weight"], quantized["scales"], quantized["biases"])
    packed_bytes = sum(
        int(quantized[name].nbytes) for name in ("weight", "scales", "biases")
    )

    _assert_table_quantization_faithful(quantized, reference_rows, group_size, bits)
    del reference_rows

    inner.embed_tokens = quantized
    # Drop the BF16 source explicitly rather than relying on the old module
    # becoming unreachable: the bytes must be returned, not merely unread.
    del embedding.weight

    return {
        "released_bf16_bytes": released,
        "resident_packed_bytes": packed_bytes,
        "rows": int(quantized.num_embeddings),
        "dims": int(quantized.dims),
    }


def install(runner) -> Callable[[], None]:
    """Install the shipping scoped lane verbatim, then quantize the tied table."""

    import mlx.core as mx

    from enginetailor.models.mlx.candidate_w8_scoped import install as install_scoped

    scoped_cleanup = install_scoped(runner)

    bits = QUANT_BITS
    group_size = table_group_size()
    try:
        table = _quantize_tied_table(runner.model, group_size, bits)
    except BaseException:
        if scoped_cleanup is not None:
            scoped_cleanup()
        raise

    # Return the BF16 table and the probe transients to the system so the
    # memory claim is measurable rather than merely argued.
    mx.clear_cache()

    quantization = dict(getattr(runner, "w8_quantization", None) or {})
    quantization["lane"] = CANDIDATE_VARIANT
    quantization["quantized_roles"] = list(
        quantization.get("quantized_roles", ())
    ) + ["embed_tokens (tied lm_head)"]
    quantization["bf16_roles"] = ["rmsnorm weights"]
    quantization["tied_table"] = {
        "group_size": group_size,
        "bits": bits,
        "mode": QUANT_MODE,
        "module": "mlx.nn.QuantizedEmbedding",
        "scoped_by_m": False,
        "consumers": ["embed_tokens gather", "tied lm_head as_linear"],
        **table,
    }
    runner.w8_quantization = quantization

    def cleanup() -> None:
        # The tied table is NOT restored: its BF16 source was released at
        # install and ``MlxRunner.close`` discards the model on the next line --
        # the same one-way contract the merged ``w8-transformer`` lane's rebound
        # projections carry.  The scoped lane's own cleanup still runs.
        if scoped_cleanup is not None:
            scoped_cleanup()

    return cleanup
