"""Clef-Flash family registration: typed-decision gates and protected protocol."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="clef_flash",
    gates=(
        # Full 542-request final gate on the pinned protocol (90 min).
        (
            "enginetailor.models.clef_flash.gate",
            GateCapability(
                precisions=frozenset({"mlx_affine_q4_g64"}),
                allowed_flags=frozenset(),
                precision_policy="same_quant",
                max_shape_positionals=0,
                smoke_module="enginetailor.models.clef_flash.smoke",
                default_timeout_seconds=5400,
            ),
        ),
        # Request-capped exploration screen (30 min).
        (
            "enginetailor.models.clef_flash.explore_gate",
            GateCapability(
                precisions=frozenset({"mlx_affine_q4_g64"}),
                allowed_flags=frozenset(),
                precision_policy="same_quant",
                max_shape_positionals=0,
                smoke_module="enginetailor.models.clef_flash.smoke",
                default_timeout_seconds=1800,
            ),
        ),
        # Request-capped reassessment screen (30 min).
        (
            "enginetailor.models.clef_flash.reassess_gate",
            GateCapability(
                precisions=frozenset({"mlx_affine_q4_g64"}),
                allowed_flags=frozenset(),
                precision_policy="same_quant",
                max_shape_positionals=0,
                smoke_module="enginetailor.models.clef_flash.smoke",
                default_timeout_seconds=1800,
            ),
        ),
    ),
    # Clef oracle, comparator, protocol and request suite: the trusted reference
    # execution and the evaluation inputs cannot be rewritten by a candidate.
    protected_paths=(
        "enginetailor/models/clef_flash/reference.py",
        "enginetailor/models/clef_flash/contract.py",
        "enginetailor/models/clef_flash/review.py",
        "enginetailor/models/clef_flash/prediction.py",
        "enginetailor/models/clef_flash/qualify.py",
        "enginetailor/models/clef_flash/vision_corpus.py",
        "enginetailor/models/clef_flash/vision_manifest.json",
        "enginetailor/models/clef_flash/quality.py",
        "enginetailor/models/clef_flash/explore_gate.py",
        "enginetailor/models/clef_flash/reassess_gate.py",
        "enginetailor/models/clef_flash/request_budget.py",
        "enginetailor/models/clef_flash/protocol_contract.py",
        "enginetailor/models/clef_flash/snapshot_contract.py",
        "enginetailor/models/clef_flash/__init__.py",
        "enginetailor/models/clef_flash/chip.py",
        "enginetailor/models/clef_flash/LICENSE",
        "targets/clef-flash9b-4bit-m1pro-text-b1-4k/**",
        "tests/test_clef*.py",
        "mlx_vlm/**",
    ),
)
