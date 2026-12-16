"""Qwen3.5-4B + DLite family registration: the M4 speculative-decoding gate."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="qwen35_dlite",
    gates=(
        ("enginetailor.models.qwen35_dlite.gate_final", GateCapability(
            precisions=frozenset({"bf16"}),
            allowed_flags=frozenset(),
            max_shape_positionals=0,
            smoke_module="enginetailor.models.qwen35_dlite.smoke",
        )),
    ),
)
