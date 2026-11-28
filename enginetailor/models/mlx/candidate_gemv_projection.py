"""External MLX performance candidate: the ``gemv-projection`` lane.

``CANDIDATE_VARIANT = "gemv-projection"``.  Registered in
:data:`enginetailor.models.mlx.runner.EXTERNAL_MLX_CANDIDATE_MODULES`; absent on ``main`` by
design.  This module installs a bit-exact projection GPU-work reduction on top
of the accepted-public oracle-ordered RMSNorm+RoPE base, memoized, into the
*same model instance* that the public ``mlx_lm.generate.generate_step`` product
path drives.  Both A/B arms run through that one public ``generate_step``; arm A
is the accepted ``public`` variant (oracle norm/rope, recomputed per call) and
arm B is this candidate (the memoized seams *plus* the fused gate/up
projection).

Hypothesis under test
---------------------
The ``fusion`` lane already showed the memoized parity seams recover most of the
explicit-seam host-dispatch cost (synchronized ``cached-norm-rope`` -14% vs the
accepted ``public`` today; product dry-run ~4.7%, just under the 5% bar because
``generate_step``'s ``mx.async_eval`` one-token lookahead overlaps the freed
host dispatch).  The remaining B=1 GPU-busy is dominated by weight-GEMV
(roofline prior).  This candidate asks whether *also* fusing the two MLP
projection GEMVs -- ``gate_proj`` and ``up_proj`` into one ``[2*I, H]`` GEMV per
layer (56 -> 28 MLP-projection dispatches per model call) -- moves the product
dry-run B/A ratio and the synchronized decode toward ``<20.08 ms/token`` by the
extra headroom needed to clear ~5% on the product surface, where the launch-count
reduction is not hidden under ``async_eval`` the way host-dispatch is.

The gate/up concatenation is the one *bit-safe* projection fusion on this MLX
path: the recorded ``projection-parity STOP`` convicts universal QKV fusion as
K/V-non-identical (do not re-litigate), but stacking ``gate_proj`` over
``up_proj`` and slicing the ``[2*I]`` output reproduces each dot product, and on
this box the larger-N BF16 GEMV selects the *same* accumulation schedule -- the
fused MLP is bit-identical to the two-GEMV public MLP at the decode (L=1) and
prefill (L=512) shapes (see the focused test).  So this lane carries no new
numerics of its own: the seams are the trusted runner's own verified
``_cached_table_rope`` / ``_cached_weight_rmsnorm`` and the MLP is the runner's
own verified ``_fused_gate_up_mlp`` -- all reused, never reimplemented.

VERDICT
-------
Filled in ``RESULT.md`` after the gate + exploratory dry-run.  EXPLORATORY: the
best possible outcome is a gate-passing candidate KEPT default-OFF (ENABLE) as
staged substrate; strict product WINs are blocked pending host quiescence, so no
``MEASURED_PRODUCT_AB`` is claimed here.
"""

from __future__ import annotations

from typing import Any, Callable

CANDIDATE_VARIANT = "gemv-projection"


def _norm_instances(model: Any) -> list[Any]:
    """The exact RMSNorm instances the accepted-public base patches.

    Mirrors ``MlxRunner._install_builtin_variant`` so this candidate overrides
    the same instances (final norm + per-layer input/post/q/k norms) rather than
    a different set.
    """

    norms = [model.model.norm]
    for layer in model.layers:
        norms.extend(
            (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.self_attn.q_norm,
                layer.self_attn.k_norm,
            )
        )
    return norms


def _rope_instances(model: Any) -> list[Any]:
    """The per-layer RoPE instances the accepted-public base patches."""

    return [layer.self_attn.rope for layer in model.layers]


def _mlp_instances(model: Any) -> list[Any]:
    """The per-layer MLP instances whose gate/up projections this lane fuses."""

    return [layer.mlp for layer in model.layers]


def install(runner) -> Callable[[], None]:
    """Install the memoized seams + fused gate/up projection on ``runner``.

    Uses ``runner.install_private_call`` so each patch is a per-instance dynamic
    subclass that the runner restores on close (no global class patch --
    ``global_class_patch_allowed`` is False).  The reused calls fully replace the
    base oracle ``__call__`` with the bit-identical memoized / fused form.
    Returns a cleanup that drops the per-instance memo caches (RoPE tables,
    FP32 norm weight, concatenated gate/up weight); the class restores are owned
    by the runner's restore stack.
    """

    from enginetailor.models.mlx.runner import (
        _cached_table_rope,
        _cached_weight_rmsnorm,
        _fused_gate_up_mlp,
    )

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError(
            "gemv-projection candidate requires a Qwen3 model with layers"
        )

    ropes = _rope_instances(model)
    norms = _norm_instances(model)
    mlps = _mlp_instances(model)

    for rope in ropes:
        runner.install_private_call(rope, _cached_table_rope, "gemvproj_rope")
    for norm in norms:
        runner.install_private_call(norm, _cached_weight_rmsnorm, "gemvproj_norm")
    for mlp in mlps:
        runner.install_private_call(mlp, _fused_gate_up_mlp, "gemvproj_mlp")

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the per-instance memo
        # caches so any reused component instance rebuilds them cleanly.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")
        for mlp in mlps:
            if hasattr(mlp, "_enginetailor_gate_up_weight"):
                delattr(mlp, "_enginetailor_gate_up_weight")

    return cleanup
