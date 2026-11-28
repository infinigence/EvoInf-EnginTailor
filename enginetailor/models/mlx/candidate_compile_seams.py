"""External MLX performance candidate: the ``compile-seams`` lane.

``CANDIDATE_VARIANT = "compile-seams"``.  Registered in
:data:`enginetailor.models.mlx.runner.EXTERNAL_MLX_CANDIDATE_MODULES`.  This module installs
the accepted native default's behaviour (order-preserving ``mx.compile`` of the
memoized oracle RMSNorm/RoPE seams plus the fused gate/up MLP projection) into
the *same model instance* the public ``mlx_lm.generate.generate_step`` product
path drives.  It is the external packaging of what the native
``cached-norm-rope-gate-up-compiled`` default now installs directly, kept
registered so the archived product A/B that first verified this content stays
reproducible.

Every call it installs is the runner's own -- ``_compiled_weight_rmsnorm``,
``_compiled_table_rope``, ``_fused_gate_up_mlp`` -- exactly as
``enginetailor.mlx_candidate_gemv_projection`` reuses ``_cached_weight_rmsnorm`` /
``_cached_table_rope`` / ``_fused_gate_up_mlp``.  Nothing is re-implemented
here, so this lane can never drift from the shipping default.  The seams and
the MLP have to be re-installed because ``_variant_external_public_base`` starts
an external candidate from the bare ``public`` base.

Hypothesis under test (VERIFIED)
--------------------------------
The merged roofline attribution measured the B=1 decode step at 1748 non-view
graph primitives, of which 1353 are tiny elementwise ops, and fitted the
dependent-chain dispatch cost at 2.963 us/kernel -- 4.009 ms = 26.0% of the
15.427 ms/token step.  Those elementwise kernels are the standing cost of a
*correctness* fix: the accepted variant deliberately replaced MLX's native fused
RMSNorm/RoPE with oracle-ordered seams, which repaired sequential B4 from 62/64
FAIL to 63/64 PASS (``recipes/cross-backend-norm-rope-cast-parity``).  Reverting
to ``mx.fast.rms_norm`` would re-break that and is a recorded loser.

``mx.compile`` fuses *the ops it is given, in the order it is given them*, so
the oracle's cast/order survives.  The falsifiable claim was that wrapping the
seams drops the per-token non-view primitive count by ~677 (113 norms x 5 +
56 ropes x 2), which at the measured dispatch cost is ~2.0 ms = ~13% of the
step.  Measured on branch ``task/mlx-compile-parity-seams`` (``59ad058``):
1748 -> 1071 primitives (-677, -38.7%), median product block B/A 0.874252 =
-12.575%, 15.709176 -> 13.746079 ms/token, gate anchor unmoved, control
convicted.

Order preservation
------------------
``enginetailor.models.mlx.runner._assert_order_preserving`` proves the compiled bodies
bit-identical to ``_cached_weight_rmsnorm`` / ``_cached_table_rope`` at install
time, at both a decode and a prefill shape, for the 1024-wide and 128-wide norms
and for RoPE.  A drift raises instead of quietly costing the gate.

VERDICT (GRADUATED)
-------------------
WIN, verified twice.  This content is now the *native* tip default
``cached-norm-rope-gate-up-compiled``; see ``RESULT.md`` for the graduation
gate, same-session absolute pair, and paired product A/B.  This external
packaging is retained for archived reproducibility, not as the shipping path.
"""

from __future__ import annotations

from typing import Any, Callable

CANDIDATE_VARIANT = "compile-seams"


def _norm_instances(model: Any) -> list[Any]:
    """The exact RMSNorm instances the accepted default patches."""

    from enginetailor.models.mlx.runner import _seam_norm_instances

    return _seam_norm_instances(model)


def _rope_instances(model: Any) -> list[Any]:
    """The per-layer RoPE instances the accepted default patches."""

    from enginetailor.models.mlx.runner import _seam_rope_instances

    return _seam_rope_instances(model)


def _mlp_instances(model: Any) -> list[Any]:
    """The per-layer MLP instances the accepted default fuses."""

    return [layer.mlp for layer in model.layers]


def install(runner) -> Callable[[], None]:
    """Install the accepted default's compiled seams on ``runner``.

    Uses ``runner.install_private_call`` so each patch is a per-instance dynamic
    subclass the runner restores on close.  The MLP keeps the runner's own
    ``_fused_gate_up_mlp`` untouched -- its GEMV is not a fusion target, and
    re-installing it is what keeps this lane's only difference from the previous
    default's ``gemv-projection`` packaging the compile of the two seams.
    """

    from enginetailor.models.mlx.runner import (
        _assert_order_preserving,
        _compiled_table_rope,
        _compiled_weight_rmsnorm,
        _fused_gate_up_mlp,
    )

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("compile-seams candidate requires a Qwen3 model with layers")

    ropes = _rope_instances(model)
    norms = _norm_instances(model)
    mlps = _mlp_instances(model)

    _assert_order_preserving(norms, ropes)

    for rope in ropes:
        runner.install_private_call(rope, _compiled_table_rope, "compileseams_rope")
    for norm in norms:
        runner.install_private_call(norm, _compiled_weight_rmsnorm, "compileseams_norm")
    for mlp in mlps:
        runner.install_private_call(mlp, _fused_gate_up_mlp, "compileseams_mlp")

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the per-instance memo
        # caches (RoPE tables, FP32 norm weight, compiled-seam binding,
        # concatenated gate/up weight) so a reused instance rebuilds cleanly.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_compiled_norm"):
                delattr(norm, "_enginetailor_compiled_norm")
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")
        for mlp in mlps:
            if hasattr(mlp, "_enginetailor_gate_up_weight"):
                delattr(mlp, "_enginetailor_gate_up_weight")

    return cleanup
