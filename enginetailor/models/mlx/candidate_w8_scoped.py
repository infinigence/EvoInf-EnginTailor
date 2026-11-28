"""External MLX performance candidate: the ``w8-scoped`` lane.

``CANDIDATE_VARIANT = "w8-scoped"``.  Registered in
:data:`enginetailor.models.mlx.runner.EXTERNAL_MLX_CANDIDATE_MODULES`.  This lane changes
**when** the merged ``w8-transformer`` quantization applies, not **what** it
does: every projection carries both weight sets and each call dispatches on
``M`` -- the number of tokens in that forward.  ``M == 1`` (decode) takes the
weight-only W8 GEMV; ``M > 1`` (the 512-token prefill) takes the accepted
default's BF16 arithmetic, unchanged and bit-for-bit.

The quantization itself is **imported**, not restated: :data:`QUANT_BITS`,
:func:`quant_group_size`, :data:`QUANT_MODE`, :data:`ATTENTION_PROJECTIONS` and
the ``quantized_matmul``/``dequantize`` consistency probe all come from
:mod:`enginetailor.mlx_candidate_w8_transformer` (merged ``cdf8c2c``), so the bits, the
group size and the set of quantized roles cannot drift from the merged lane.

Why scope by M
--------------
``recipes/blockscaled-fp8-scope-by-M`` (CONDITIONAL) states the shape law from a
different backend entirely: weight-only low-precision GEMM wins where the
projection is bandwidth-bound and loses as M grows, because the dequant becomes
added compute once the GEMM stops being byte-bound.  The merged unscoped lane
measured exactly that shape on this box -- decode -20.41%, TTFT +30.51%.

Measured here on the real snapshot weights (all 28 layers per timed pass,
interleaved arms, ``evidence/m-sweep-probe.json``), summed over the six
quantized roles, per forward:

===== ============ ============ ==============
M     BF16 (ms)    W8 (ms)      W8 speedup
===== ============ ============ ==============
1        5.4913       3.0425     **1.805x**
8       15.7963      14.9387       1.057x
16      14.5814      20.5550       0.709x
512    158.6545     240.2327       0.660x
===== ============ ============ ==============

W8 wins through M=8 and loses from M=16.  At the prefill shape the six roles
cost **+81.578 ms** in W8 -- which is the whole of the merged lane's measured
**+70.440 ms** TTFT regression, so the dispatch below is aimed at the entire
cost, not a fraction of it.  :data:`W8_MAX_TOKENS_PER_FORWARD` is 1 because this
target's workload only ever presents M=1 and M=512; the probe supports raising
it as far as 8 if a future workload needs it, and that is a one-constant change.

Residency
---------
Both weight sets stay resident (the TASK's option 1).  The alternative --
``mx.dequantize`` per prefill forward -- would keep one weight set but make the
prefill *numerically W8*, which is exactly the fidelity this lane is buying
back, so it is rejected on quality rather than on speed.

The dual-weight cost is **smaller than it looks** because the accepted default
holds the gate/up projection twice: ``enginetailor.models.mlx.runner._fused_gate_up_mlp``
memoizes ``concat(gate, up)`` (352.3 MB) and never drops the unfused halves
(another 352.3 MB).  This lane materializes the same fused concat, drops the
halves the way the merged lane does, and adds 467.9 MB of packed weight:

===================================== ==========
resident transformer weights          MB
===================================== ==========
accepted default (halves + fused)     1233.2
merged ``w8-transformer`` (packed)      467.9
this lane (BF16 fused + packed)       1349.0
===================================== ==========

See ``RESULT.md`` for the measured peaks and the attribution of the merged
lane's 855 MB saving.

Never quantized, exactly as in the merged lane: ``lm_head`` / ``embed_tokens``
(tied) and every RMSNorm.

Self-containment is mandatory.  ``_variant_external_public_base`` starts every
external candidate from the bare ``public`` spec, so this module installs the
accepted default's memoized+compiled RMSNorm/RoPE seams and its fused gate/up
MLP first -- through the runner's own calls -- and only then adds the scoped
quantization.  Without that, arm B would start ~13.4% behind the shipping
default and the A/B would be meaningless.

VERDICT (see RESULT.md for the measured gate counts, product A/B and memory)
---------------------------------------------------------------------------
Weight-only W8 (bits, group size, mode and roles imported from the merged
``w8-transformer`` lane) dispatched on M: quantized GEMV at M=1, the accepted
default's BF16 arithmetic at M>1.
"""

from __future__ import annotations

from typing import Any, Callable

from enginetailor.models.mlx.candidate_w8_transformer import (
    ATTENTION_PROJECTIONS,
    QUANT_BITS,
    QUANT_MODE,
    _assert_quantized_matmul_consistent,
    quant_group_size,
)

CANDIDATE_VARIANT = "w8-scoped"

# Forwards with at most this many tokens take the quantized path.  Measured
# crossover (see the module docstring): W8 wins to M=8, loses from M=16.  The
# workload this target freezes presents M=1 (decode) and M=512 (prefill) only.
W8_MAX_TOKENS_PER_FORWARD = 1


def _tokens_in_forward(x: Any) -> int:
    """Return M, the number of tokens this forward carries.

    Every call site on this path passes ``(batch, tokens, features)``: the
    attention projections and the MLP receive the block input, ``o_proj``
    receives the reshaped attention output, and ``down_proj`` receives the
    swiglu output.
    """

    return int(x.shape[-2])


def _packed_from(weight: Any, group_size: int, bits: int) -> tuple[Any, Any, Any]:
    """Pack one BF16 projection weight, leaving the BF16 array untouched.

    Identical call to the merged lane's ``_quantize_linear`` -- same
    ``group_size``, ``bits`` and ``mode`` -- with the one difference this task
    exists to make: the BF16 source is **kept**, because it is what the M>1
    prefill path multiplies by.
    """

    import mlx.core as mx

    if weight.dtype != mx.bfloat16:
        raise RuntimeError(
            f"w8-scoped expects a BF16 projection weight, got {weight.dtype}"
        )
    if int(weight.shape[-1]) % group_size:
        raise ValueError(
            f"projection input dim {weight.shape[-1]} is not divisible by "
            f"group size {group_size}"
        )
    packed, scales, biases = mx.quantize(
        weight, group_size=group_size, bits=bits, mode=QUANT_MODE
    )
    mx.eval(packed, scales, biases)
    return packed, scales, biases


def _attach_packed(linear: Any, group_size: int, bits: int) -> int:
    """Give one ``nn.Linear`` a packed W8 twin under a private attribute.

    The name is underscore-prefixed so ``mlx.nn.Module.parameters()`` keeps
    ignoring it (``valid_parameter_filter`` skips ``_``-prefixed keys) and the
    module tree stays a plain BF16 ``Linear`` -- the prefill path is then the
    public ``x @ weight.T`` with nothing rebound under it.
    """

    if "bias" in linear:
        raise RuntimeError(
            "w8-scoped expects bias-free Qwen3 projections; the BF16 arm "
            "reproduces nn.Linear's bias-free arithmetic only"
        )
    packed = _packed_from(linear.weight, group_size, bits)
    linear._enginetailor_w8_packed = packed
    return sum(int(part.nbytes) for part in packed)


def _attach_fused_gate_up(mlp: Any, group_size: int, bits: int) -> tuple[int, int]:
    """Install both gate/up weight sets: the fused BF16 concat and its W8 twin.

    ``enginetailor.models.mlx.runner._fused_gate_up_mlp`` memoizes ``concat(gate, up)`` into
    ``_enginetailor_gate_up_weight`` on first use; building it here eagerly under the
    same attribute name means the M>1 arm runs the accepted default's exact
    fused arithmetic on the exact same array, and the unfused halves can then be
    dropped the way the merged lane drops them.  ``mx.quantize`` groups elements
    *within a row* and the fusion concatenates along axis 0, so quantizing the
    concat is bit-identical to quantizing the halves separately -- the same
    property the merged lane relies on.
    """

    import mlx.core as mx

    gate = mlp.gate_proj.weight
    up = mlp.up_proj.weight
    if gate.dtype != mx.bfloat16 or up.dtype != mx.bfloat16:
        raise RuntimeError("w8-scoped expects BF16 gate/up projections")
    fused = mx.concatenate([gate, up], axis=0)
    mx.eval(fused)
    packed = _packed_from(fused, group_size, bits)
    mlp._enginetailor_gate_up_weight = fused
    mlp._enginetailor_w8_gate_up = packed
    # Unreachable from either arm once the fused concat exists; dropping them is
    # what keeps this lane's resident cost below "the default plus a full packed
    # copy" (see the residency table in the module docstring).
    del mlp.gate_proj.weight
    del mlp.up_proj.weight
    return int(fused.nbytes), sum(int(part.nbytes) for part in packed)


def _make_scoped_linear_call(group_size: int, bits: int) -> Callable[..., Any]:
    """``nn.Linear.__call__`` that dispatches on M.

    The M>1 branch is ``mlx.nn.Linear.__call__``'s own bias-free body; the M<=1
    branch is the merged lane's ``enginetailor_w8_linear_call`` verbatim.
    """

    import mlx.core as mx

    def scoped_linear_call(self, x):
        if _tokens_in_forward(x) > W8_MAX_TOKENS_PER_FORWARD:
            return x @ self["weight"].T
        packed, scales, biases = self._enginetailor_w8_packed
        return mx.quantized_matmul(
            x,
            packed,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=QUANT_MODE,
        )

    scoped_linear_call.__name__ = "enginetailor_w8_scoped_linear_call"
    return scoped_linear_call


def _make_scoped_gate_up_mlp(group_size: int, bits: int) -> Callable[..., Any]:
    """``enginetailor.models.mlx.runner._fused_gate_up_mlp`` with the projection scoped by M.

    Same split, same ``swiglu``, same ``down_proj`` call in both arms; only the
    fused gate/up projection changes, and only at M<=1.
    """

    import mlx.core as mx
    import mlx_lm.models.qwen3 as qwen3_module

    def scoped_gate_up_mlp(self, x):
        if _tokens_in_forward(x) > W8_MAX_TOKENS_PER_FORWARD:
            projected = x @ self._enginetailor_gate_up_weight.T
        else:
            packed, scales, biases = self._enginetailor_w8_gate_up
            projected = mx.quantized_matmul(
                x,
                packed,
                scales=scales,
                biases=biases,
                transpose=True,
                group_size=group_size,
                bits=bits,
                mode=QUANT_MODE,
            )
        gate, up = mx.split(projected, 2, axis=-1)
        return self.down_proj(qwen3_module.swiglu(gate, up))

    scoped_gate_up_mlp.__name__ = "enginetailor_w8_scoped_gate_up_mlp"
    return scoped_gate_up_mlp


def _assert_scoped_dispatch(linear: Any, group_size: int, bits: int) -> None:
    """Prove both arms are reached and that each computes what it claims.

    A dispatch bug is silent -- the wrong arm returns plausible numbers at full
    speed -- and it is the specific failure this lane risks: firing the BF16 arm
    on decode steps would erase the win, and firing the W8 arm at M=512 would
    leave the TTFT cost in place.  So the installed call is checked at both
    shapes: at M=512 it must be **bit-identical** to ``x @ weight.T`` (the
    accepted default's arithmetic), and at M=1 it must equal the quantized GEMV
    rather than the BF16 one.
    """

    import mlx.core as mx

    call = type(linear).__call__
    weight = linear.weight
    in_dim = int(weight.shape[-1])
    base = (
        mx.arange(in_dim, dtype=mx.float32) / float(in_dim) - 0.5
    ).astype(mx.bfloat16)

    prefill_x = mx.broadcast_to(base.reshape(1, 1, in_dim), (1, 512, in_dim))
    prefill = call(linear, prefill_x)
    reference = prefill_x @ weight.T
    if not bool(mx.all(prefill == reference).item()):
        raise RuntimeError(
            "w8-scoped M=512 arm is not bit-identical to the BF16 projection"
        )

    decode_x = base.reshape(1, 1, in_dim)
    decode = call(linear, decode_x).astype(mx.float32)
    bf16 = (decode_x @ weight.T).astype(mx.float32)
    packed, scales, biases = linear._enginetailor_w8_packed
    quantized = mx.quantized_matmul(
        decode_x,
        packed,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=QUANT_MODE,
    ).astype(mx.float32)
    if not bool(mx.all(decode == quantized).item()):
        raise RuntimeError("w8-scoped M=1 arm did not take the quantized path")
    if bool(mx.all(decode == bf16).item()):
        raise RuntimeError(
            "w8-scoped M=1 arm returned the BF16 result; the M dispatch is "
            "not firing and the decode win would be silently absent"
        )


def install(runner) -> Callable[[], None]:
    """Install the accepted base, then the M-scoped W8 projections."""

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
        raise ValueError("w8-scoped candidate requires a Qwen3 model with layers")
    if any(
        getattr(layer.mlp, "_enginetailor_w8_gate_up", None) is not None
        for layer in model.layers
    ):
        raise RuntimeError(
            "a W8 lane is already installed on this model; the unfused BF16 "
            "gate/up halves it replaced are gone"
        )

    group_size = quant_group_size()
    bits = QUANT_BITS

    ropes = _seam_rope_instances(model)
    norms = _seam_norm_instances(model)

    _assert_order_preserving(norms, ropes)

    for rope in ropes:
        runner.install_private_call(rope, _compiled_table_rope, "w8s_rope")
    for norm in norms:
        runner.install_private_call(norm, _compiled_weight_rmsnorm, "w8s_norm")

    linear_call = _make_scoped_linear_call(group_size, bits)
    mlp_call = _make_scoped_gate_up_mlp(group_size, bits)

    packed_bytes = 0
    bf16_fused_bytes = 0
    for layer in model.layers:
        attention = layer.self_attn
        for name in ATTENTION_PROJECTIONS:
            projection = getattr(attention, name)
            packed_bytes += _attach_packed(projection, group_size, bits)
            runner.install_private_call(projection, linear_call, f"w8s_{name}")
        mlp = layer.mlp
        packed_bytes += _attach_packed(mlp.down_proj, group_size, bits)
        runner.install_private_call(mlp.down_proj, linear_call, "w8s_down_proj")
        fused, gate_up_packed = _attach_fused_gate_up(mlp, group_size, bits)
        bf16_fused_bytes += fused
        packed_bytes += gate_up_packed
        runner.install_private_call(mlp, mlp_call, "w8s_gate_up_mlp")

    probe = model.layers[0].self_attn.q_proj
    _assert_quantized_matmul_consistent(
        # The merged lane's probe reads the packed triple off ``weight``/
        # ``scales``/``biases``; hand it a shim carrying this lane's triple so
        # the identical check runs against the identical quantization.
        _PackedProbe(probe._enginetailor_w8_packed),
        group_size,
        bits,
    )
    _assert_scoped_dispatch(probe, group_size, bits)
    # Return the concatenation transients to the system so the residency claim
    # is measurable rather than merely argued.
    mx.clear_cache()

    runner.w8_quantization = {
        "lane": CANDIDATE_VARIANT,
        "bits": bits,
        "group_size": group_size,
        "mode": QUANT_MODE,
        "quantized_roles": list(ATTENTION_PROJECTIONS)
        + ["gate_up_fused", "down_proj"],
        "bf16_roles": ["embed_tokens (tied lm_head)", "rmsnorm weights"],
        "scope": {
            "quantized_when": f"tokens_per_forward <= {W8_MAX_TOKENS_PER_FORWARD}",
            "bf16_when": f"tokens_per_forward > {W8_MAX_TOKENS_PER_FORWARD}",
        },
        "resident_packed_bytes": packed_bytes,
        "resident_bf16_fused_gate_up_bytes": bf16_fused_bytes,
        "layers": len(model.layers),
    }

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the per-instance
        # memos this lane added (RoPE tables, FP32 norm weight, compiled-seam
        # binding, both gate/up weight sets, the per-projection packed twins).
        # The unfused BF16 gate/up halves are NOT restored -- they were released
        # at install and ``MlxRunner.close`` discards the model on the next line.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_compiled_norm"):
                delattr(norm, "_enginetailor_compiled_norm")
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")
        for layer in model.layers:
            for name in ATTENTION_PROJECTIONS:
                projection = getattr(layer.self_attn, name)
                if hasattr(projection, "_enginetailor_w8_packed"):
                    delattr(projection, "_enginetailor_w8_packed")
            mlp = layer.mlp
            if hasattr(mlp.down_proj, "_enginetailor_w8_packed"):
                delattr(mlp.down_proj, "_enginetailor_w8_packed")
            for attribute in ("_enginetailor_w8_gate_up", "_enginetailor_gate_up_weight"):
                if hasattr(mlp, attribute):
                    delattr(mlp, attribute)

    return cleanup


class _PackedProbe:
    """Adapt this lane's packed triple to the merged lane's consistency probe."""

    def __init__(self, packed: tuple[Any, Any, Any]):
        self.weight, self.scales, self.biases = packed
