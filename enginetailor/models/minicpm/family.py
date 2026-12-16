"""MiniCPM5 family registration: DSpark draft and agent acceptance gates."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

# Final and historical DSpark qualification share one capability: same frozen
# scorer, same independent oracle, same trusted controller bytes. The final
# gate additionally covers the untapped no-draft engine on the same corpus.
_DSPARK = GateCapability(
    precisions=frozenset({"bf16"}),
    allowed_flags=frozenset(),
    max_shape_positionals=0,
    smoke_module="enginetailor.models.minicpm.smoke",
    trusted_entry=True,
    semantic_module="enginetailor.models.minicpm.gate_semantic_dspark",
)

MANIFEST = FamilyManifest(
    name="minicpm",
    gates=(
        ("enginetailor.models.minicpm.gate_dspark_final", _DSPARK),
        ("enginetailor.models.minicpm.gate_dspark", _DSPARK),
        (
            # Stability and correctness are separate registered layers, so
            # teacher forcing cannot hide semantic drift along the trajectory.
            "enginetailor.models.minicpm.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset({"--candidate-variant"}),
                value_flags=(("--candidate-variant", frozenset({"public", "candidate"})),),
                max_shape_positionals=0,
                smoke_module="enginetailor.models.minicpm.smoke",
                semantic_module="enginetailor.models.minicpm.gate_semantic_agent",
            ),
        ),
    ),
)
