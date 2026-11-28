"""Pi05 VLA family registration: gate, oracle, and the Gemma oracle dependency."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="pi05",
    gates=(
        (
            "enginetailor.models.pi05.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset(),
            ),
        ),
    ),
    oracles=(
        (
            "enginetailor/models/pi05/model.py",
            (
                "create_sinusoidal_pos_embedding",
                "make_att_2d_masks",
                "Pi0Network.embed_prefix",
                "Pi0Network.embed_suffix",
                "Pi0Network.run_language_model_prefix",
                "Pi0Network.run_action_expert_forward",
                "Pi0Network.denoise_step",
                "Pi0Network.forward",
            ),
        ),
    ),
    # Transitive Pi05 oracle implementation: model_pi05.py imports this class and
    # both reference and candidate paths would otherwise observe a worker edit
    # self-consistently.
    protected_paths=("enginetailor/pi05_gemma.py",),
)
