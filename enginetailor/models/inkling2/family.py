"""Inkling-2-Mini family registration: native Metal/MLX long-context gates."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="inkling2",
    gates=(
        (
            "enginetailor.models.inkling2.gate",
            GateCapability(
                precisions=frozenset({"mlx_affine_q4_mixed_bf16"}),
                allowed_flags=frozenset(),
                max_shape_positionals=0,
                smoke_module="enginetailor.models.inkling2.smoke",
            ),
        ),
        (
            "enginetailor.models.inkling2.gate_native_judge",
            GateCapability(
                precisions=frozenset({"mlx_affine_q4_mixed_bf16"}),
                allowed_flags=frozenset(),
                max_shape_positionals=0,
                smoke_module="enginetailor.models.inkling2.smoke",
                trusted_entry=True,
                default_timeout_seconds=600,
            ),
        ),
    ),
)
