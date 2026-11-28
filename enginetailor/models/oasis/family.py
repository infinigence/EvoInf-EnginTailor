"""Oasis-500M world-model family registration: gate and oracle."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="oasis",
    gates=(
        (
            "enginetailor.models.oasis.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset(),
            ),
        ),
    ),
    oracles=(
        (
            "enginetailor/models/oasis/model.py",
            (
                "OasisRollout.alphas_cumprod",
                "OasisRollout.pinned_noise",
                "OasisRollout.encode_prompt",
                "OasisRollout.forward_eager",
                "OasisRollout.rollout",
                "OasisRollout.decode",
            ),
        ),
    ),
)
