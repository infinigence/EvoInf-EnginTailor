"""d3-lite family registration: the decision-model acceptance gate on the Apple GPU."""

from __future__ import annotations

from enginetailor.models._manifest import ControlInvocation, FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="d3lite",
    gates=(
        ("enginetailor.models.d3lite.gate_final", GateCapability(
            precisions=frozenset({"bf16"}),
            allowed_flags=frozenset(),
            control=ControlInvocation(argv_suffix=("--control",)),
            max_shape_positionals=0,
            smoke_module="enginetailor.models.d3lite.smoke",
        )),
    ),
)
