"""External MLX performance candidate: the ``w8-transformer`` lane.

``CANDIDATE_VARIANT = "w8-transformer"``.  Registered in
:data:`enginetailor.models.mlx.runner.EXTERNAL_MLX_CANDIDATE_MODULES`.  This module installs
the accepted native default's behaviour (order-preserving ``mx.compile`` of the
memoized oracle RMSNorm/RoPE seams plus the fused gate/up MLP projection) into
the *same model instance* the public ``mlx_lm.generate.generate_step`` product
path drives, and then quantizes the seven per-layer projection roles to
weight-only 8-bit on top of it.

Self-containment is mandatory, not stylistic.  ``_variant_external_public_base``
starts every external candidate from the bare ``public`` spec, so without
re-installing the seams and the fusion this arm would begin ~13.4% behind the
shipping default and the A/B would measure quantization against a baseline that
is missing already-banked work.  Every seam call installed here is the runner's
own -- ``_compiled_weight_rmsnorm``, ``_compiled_table_rope`` -- exactly as
``enginetailor.mlx_candidate_compile_seams`` reuses them; only the MLP call is a local
transcription, and it differs from ``enginetailor.models.mlx.runner._fused_gate_up_mlp`` in one
token: ``x @ w.T`` becomes ``mx.quantized_matmul(x, w_q, ...)``.

Scope
-----
Quantized: ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj`` per layer, the fused
``concat(gate_proj, up_proj)`` MLP projection, and ``down_proj`` -- 880.9 MB of
the measured 1265.5 MB read per decode token.

Never quantized: ``lm_head`` / ``embed_tokens`` (tied; it produces the very
logits whose top-1 the gate judges, and the roofline probe measured it as the
*cheapest* role at 5.19% of the step -- the risky role and the low-value role
are the same one) and every RMSNorm (0.13 MB/token).

The accepted default's gate/up fusion is **kept**: ``mx.quantize`` groups
``group_size`` elements within a row, so quantizing ``concat(gate, up)`` along
axis 0 is bit-identical to quantizing the two matrices separately and
concatenating the packed results (verified: ``wq``, ``scales`` and ``biases``
all compare equal).  Quantization therefore costs **zero** extra dispatches
relative to the accepted base -- the per-token non-view primitive count is
unchanged.

Hypothesis under test
---------------------
``runs/mlx-decode-roofline-attribution/RESULT.md`` measured, on this box: an
achieved bandwidth of 191.2 GB/s, 1265.5 MB read per decode token (transformer
weights 880.9, tied ``lm_head`` 311.2, KV 73.4), and -- the decisive fact --
interleaved decode-shape GEMV ratios of **W8 1.59-1.93x against a 1.882x byte
reduction = 85-103% realisation**, versus W4 at only 64-73% of 3.556x (W4 is
dequant-limited, which is why this lane is W8).  At M=1 the projection GEMVs are
genuinely bandwidth-bound and W8 converts bytes into time nearly 1:1.

After the landed compile-seams win the step is 13.147868 ms/token, so the BF16
bytes floor of 6.619 ms is 50.3% of it.  Cutting the transformer roles
880.9 -> ~468 MB removes ~413 MB = 32.6% of all bytes/token, predicted worth
~2.16 ms = ~16.4% of the step at the measured realisation.

The falsifiable claim has two halves and the *quality* half is the razor:
(1) weight-only affine W8 at MLX's default group size holds the gate anchor
(main >= 126/128, sequential B4 >= 63/64, split-prefill 2/2, Paris) -- this
candidate is the first in the campaign that is not bit-exact by construction;
(2) if it does, the median paired product block B/A is <= 0.950.

Memory
------
Unlike the compile-seams win (which cost +177.80 MiB of compiled graph), this
lane should *return* memory: ``_quantize_linear`` rebinds ``weight`` to the
packed ``uint32`` array and drops the BF16 original, so the 880.9 MB of BF16
projection weight is replaced by ~468 MB of packed weight plus scales/biases.
The rebind is one-way for the lifetime of one ``MlxRunner`` -- ``close()``
discards the model immediately after ``cleanup()`` -- and ``install`` refuses to
run twice over the same instance.

VERDICT (see RESULT.md for the measured gate counts and product A/B)
--------------------------------------------------------------------
Weight-only W8 over the seven transformer projection roles, group size 64,
affine mode, ``lm_head``/``embed_tokens``/norms left BF16.
"""

from __future__ import annotations

import os
from typing import Any, Callable

CANDIDATE_VARIANT = "w8-transformer"

QUANT_BITS = 8
# MLX's affine default.  The TASK authorizes exactly ONE finer-group retry if
# the gate does not hold the anchor; ``ENGINETAILOR_W8_GROUP_SIZE`` is that knob, so the
# retry costs no source edit and both configurations stay reproducible from this
# one committed file.
DEFAULT_QUANT_GROUP_SIZE = 64
QUANT_GROUP_SIZE_ENV = "ENGINETAILOR_W8_GROUP_SIZE"
QUANT_MODE = "affine"

# The per-layer projection roles this lane quantizes.  ``gate_proj``/``up_proj``
# are absent because they are consumed through the fused projection below.
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def quant_group_size() -> int:
    """Return the affine group size, honouring the single-retry env override."""

    raw = os.environ.get(QUANT_GROUP_SIZE_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_QUANT_GROUP_SIZE
    group_size = int(raw)
    if group_size <= 0 or group_size & (group_size - 1):
        raise ValueError(
            f"{QUANT_GROUP_SIZE_ENV} must be a positive power of two, got {raw!r}"
        )
    return group_size


def _quantize_linear(linear: Any, group_size: int, bits: int) -> int:
    """Rebind one ``nn.Linear`` to its packed W8 parameters.

    Returns the BF16 byte count the rebind releases.  The layout matches
    ``mlx.nn.QuantizedLinear`` (``weight`` packed in ``uint32`` plus ``scales``
    and ``biases``) so ``model.parameters()`` stays a coherent tree, and the
    BF16 array is dropped rather than retained -- holding it would keep the
    bytes resident and forfeit the memory this lane is supposed to return.
    """

    import mlx.core as mx

    weight = linear.weight
    if weight.dtype != mx.bfloat16:
        raise RuntimeError(
            f"w8-transformer expects a BF16 projection weight, got {weight.dtype}"
        )
    if int(weight.shape[-1]) % group_size:
        raise ValueError(
            f"projection input dim {weight.shape[-1]} is not divisible by "
            f"group size {group_size}"
        )
    released = int(weight.nbytes)
    packed, scales, biases = mx.quantize(
        weight, group_size=group_size, bits=bits, mode=QUANT_MODE
    )
    mx.eval(packed, scales, biases)
    linear.weight = packed
    linear.scales = scales
    linear.biases = biases
    return released


def _quantize_fused_gate_up(mlp: Any, group_size: int, bits: int) -> int:
    """Quantize the accepted default's fused ``[6144, 1024]`` gate/up matrix.

    ``mx.quantize`` shares one scale/bias per ``group_size`` elements *within a
    row*, and the fusion concatenates along axis 0, so this is bit-identical to
    quantizing ``gate_proj`` and ``up_proj`` separately -- the fusion is kept
    for free.  Both BF16 sources are released; the fused BF16 concatenation that
    ``_fused_gate_up_mlp`` would have materialized (+352.3 MB resident) is never
    built at all, because the packed result is produced from it directly and it
    is dropped on return.
    """

    import mlx.core as mx

    gate = mlp.gate_proj.weight
    up = mlp.up_proj.weight
    if gate.dtype != mx.bfloat16 or up.dtype != mx.bfloat16:
        raise RuntimeError("w8-transformer expects BF16 gate/up projections")
    released = int(gate.nbytes) + int(up.nbytes)
    packed, scales, biases = mx.quantize(
        mx.concatenate([gate, up], axis=0),
        group_size=group_size,
        bits=bits,
        mode=QUANT_MODE,
    )
    mx.eval(packed, scales, biases)
    mlp._enginetailor_w8_gate_up = (packed, scales, biases)
    # The unfused BF16 halves are unreachable from the fused call; drop them so
    # the bytes are actually returned instead of merely unread.
    del mlp.gate_proj.weight
    del mlp.up_proj.weight
    return released


def _make_w8_linear_call(group_size: int, bits: int) -> Callable[..., Any]:
    """One ``nn.Linear.__call__`` replacement with the quant spec bound in."""

    import mlx.core as mx

    def w8_linear_call(self, x):
        return mx.quantized_matmul(
            x,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=QUANT_MODE,
        )

    w8_linear_call.__name__ = "enginetailor_w8_linear_call"
    return w8_linear_call


def _make_w8_gate_up_mlp(group_size: int, bits: int) -> Callable[..., Any]:
    """``enginetailor.models.mlx.runner._fused_gate_up_mlp`` with a quantized fused GEMV.

    Same split, same ``swiglu``, same ``down_proj`` call as the accepted
    default; only ``x @ gate_up_weight.T`` becomes ``mx.quantized_matmul``.
    """

    import mlx.core as mx
    import mlx_lm.models.qwen3 as qwen3_module

    def w8_fused_gate_up_mlp(self, x):
        packed, scales, biases = self._enginetailor_w8_gate_up
        gate, up = mx.split(
            mx.quantized_matmul(
                x,
                packed,
                scales=scales,
                biases=biases,
                transpose=True,
                group_size=group_size,
                bits=bits,
                mode=QUANT_MODE,
            ),
            2,
            axis=-1,
        )
        return self.down_proj(qwen3_module.swiglu(gate, up))

    w8_fused_gate_up_mlp.__name__ = "enginetailor_w8_fused_gate_up_mlp"
    return w8_fused_gate_up_mlp


def _assert_quantized_matmul_consistent(
    linear: Any, group_size: int, bits: int
) -> None:
    """Prove the call's quant spec matches the one the weight was packed with.

    A ``group_size``/``bits``/``mode`` mismatch between ``mx.quantize`` and
    ``mx.quantized_matmul`` does not raise -- it silently returns wrong numbers.
    This checks the installed call against ``mx.dequantize`` of the same packed
    weight, which is the definition of what the quantized GEMV should compute.
    Bit-exactness against BF16 is *not* asserted: this lane is lossy by
    construction and the gate, not this check, is the acceptance authority.
    """

    import mlx.core as mx

    packed, scales, biases = linear.weight, linear.scales, linear.biases
    dequantized = mx.dequantize(
        packed, scales, biases, group_size=group_size, bits=bits, mode=QUANT_MODE
    )
    x = (
        mx.arange(int(dequantized.shape[-1]), dtype=mx.float32)
        / float(dequantized.shape[-1])
        - 0.5
    ).reshape(1, 1, -1).astype(mx.bfloat16)
    reference = (x @ dequantized.T).astype(mx.float32)
    candidate = mx.quantized_matmul(
        x,
        packed,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=QUANT_MODE,
    ).astype(mx.float32)
    scale = float(mx.max(mx.abs(reference)).item())
    error = float(mx.max(mx.abs(reference - candidate)).item())
    if not scale > 0.0:
        raise RuntimeError("w8-transformer consistency probe produced a zero row")
    if error / scale > 1e-2:
        raise RuntimeError(
            "w8-transformer quantized_matmul disagrees with dequantize@matmul "
            f"by {error / scale:.4f} relative -- the group_size/bits used to "
            "pack the weight and to call the GEMV have drifted"
        )


def install(runner) -> Callable[[], None]:
    """Install the accepted base, then weight-only W8 on the projections.

    The seams are the runner's own calls, installed through
    ``runner.install_private_call`` so each patch is a per-instance dynamic
    subclass restored on close.  Quantization then rebinds the projection
    parameters in place; that part is one-way for this runner's lifetime, which
    is why the model is checked for an already-installed lane first.
    """

    import mlx.core as mx

    from enginetailor.models.mlx.runner import (
        _assert_order_preserving,
        _compiled_table_rope,
        _compiled_weight_rmsnorm,
        _seam_norm_instances,
        _seam_rope_instances,
    )

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError(
            "w8-transformer candidate requires a Qwen3 model with layers"
        )
    if any(getattr(layer.mlp, "_enginetailor_w8_gate_up", None) is not None
           for layer in model.layers):
        raise RuntimeError(
            "w8-transformer is already installed on this model; the BF16 "
            "projection weights it replaced are gone and cannot be re-quantized"
        )

    group_size = quant_group_size()
    bits = QUANT_BITS

    ropes = _seam_rope_instances(model)
    norms = _seam_norm_instances(model)

    _assert_order_preserving(norms, ropes)

    for rope in ropes:
        runner.install_private_call(rope, _compiled_table_rope, "w8_rope")
    for norm in norms:
        runner.install_private_call(norm, _compiled_weight_rmsnorm, "w8_norm")

    linear_call = _make_w8_linear_call(group_size, bits)
    mlp_call = _make_w8_gate_up_mlp(group_size, bits)

    released_bytes = 0
    for layer in model.layers:
        attention = layer.self_attn
        for name in ATTENTION_PROJECTIONS:
            projection = getattr(attention, name)
            released_bytes += _quantize_linear(projection, group_size, bits)
            runner.install_private_call(projection, linear_call, f"w8_{name}")
        mlp = layer.mlp
        released_bytes += _quantize_linear(mlp.down_proj, group_size, bits)
        runner.install_private_call(mlp.down_proj, linear_call, "w8_down_proj")
        released_bytes += _quantize_fused_gate_up(mlp, group_size, bits)
        runner.install_private_call(mlp, mlp_call, "w8_gate_up_mlp")

    _assert_quantized_matmul_consistent(
        model.layers[0].self_attn.q_proj, group_size, bits
    )
    # Return the released BF16 buffers to the system rather than leaving them in
    # the MLX allocator's free list, so the memory claim is measurable.
    mx.clear_cache()

    runner.w8_quantization = {
        "bits": bits,
        "group_size": group_size,
        "mode": QUANT_MODE,
        "quantized_roles": list(ATTENTION_PROJECTIONS)
        + ["gate_up_fused", "down_proj"],
        "bf16_roles": ["embed_tokens (tied lm_head)", "rmsnorm weights"],
        "released_bf16_bytes": released_bytes,
        "layers": len(model.layers),
    }

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the per-instance memo
        # caches (RoPE tables, FP32 norm weight, compiled-seam binding, packed
        # gate/up projection).  The rebound projection parameters are NOT
        # restored -- their BF16 originals were released at install and
        # ``MlxRunner.close`` discards the model on the next line.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_compiled_norm"):
                delattr(norm, "_enginetailor_compiled_norm")
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")
        for layer in model.layers:
            if hasattr(layer.mlp, "_enginetailor_w8_gate_up"):
                delattr(layer.mlp, "_enginetailor_w8_gate_up")

    return cleanup
