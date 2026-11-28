"""Wall-OSS VLA family registration: gate and oracle."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="walloss",
    gates=(
        (
            "enginetailor.models.walloss.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset(),
            ),
        ),
    ),
    oracles=(
        (
            "enginetailor/models/walloss/model.py",
            ("WallOSSModel._official_model", "WallOSSModel.forward"),
        ),
    ),
)
