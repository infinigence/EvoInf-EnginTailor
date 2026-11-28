"""MiniMax-H3 family registration: exact Metal video-generation gates."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="minimax_h3",
    gates=(
        (
            "enginetailor.models.minimax_h3.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset(),
                max_shape_positionals=0,
                smoke_module="enginetailor.models.minimax_h3.smoke",
                default_timeout_seconds=1800,
            ),
        ),
        (
            "enginetailor.models.minimax_h3.gate_judge",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset(),
                max_shape_positionals=0,
                smoke_module="enginetailor.models.minimax_h3.smoke",
                trusted_entry=True,
                default_timeout_seconds=600,
            ),
        ),
    ),
)
