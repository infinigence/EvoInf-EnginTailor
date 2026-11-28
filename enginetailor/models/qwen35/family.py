"""Qwen3.5 family registration: gates, oracles, and relocated reference state."""

from __future__ import annotations

from enginetailor.models._manifest import (
    ControlInvocation,
    FamilyManifest,
    GateCapability,
)

MANIFEST = FamilyManifest(
    name="qwen35",
    gates=(
        ("enginetailor.models.qwen35.gate", GateCapability(
            precisions=frozenset({"bf16"}),
            allowed_flags=frozenset(),
        )),
        # Native Qwen3.5-122B-A10B block-FP8 correctness authority. Its only
        # accepted argument binds the checkpoint-native FP8 baseline declaration;
        # workload shapes and the internal negative control are module-frozen.
        ("enginetailor.models.qwen35.gate_moe", GateCapability(
            precisions=frozenset({"fp8"}),
            allowed_flags=frozenset({"--fp8-baseline-attr"}),
            control=ControlInvocation(argv_suffix=(), expected_marker="GATE PASS"),
        )),
        # Provider-owned Qwen3.5-122B TP2 authority; the module hard-binds the
        # SGLang/model/provider identities and the protected FlashInfer parity arm.
        ("enginetailor.models.qwen35.gate_sglang_tp2", GateCapability(
            precisions=frozenset({"fp8"}),
            allowed_flags=frozenset({"--fp8-baseline-attr"}),
        )),
    ),
    oracles=(
        (
            "enginetailor/models/qwen35/model.py",
            (
                "linear",
                "gemma_rmsnorm",
                "Qwen35._cos_sin",
                "Qwen35._full_attn",
                "Qwen35.forward",
            ),
        ),
        # Qwen3.5-122B-A10B-MoE text oracle; reachability expansion freezes all
        # same-module helpers called by forward.
        (
            "enginetailor/models/qwen35/model_moe.py",
            (
                "Qwen35Moe._cos_sin",
                "Qwen35Moe.apply_text_rope",
                "Qwen35Moe._full_attention",
                "Qwen35Moe._gdn",
                "Qwen35Moe._moe",
                "Qwen35Moe.forward",
            ),
        ),
        (
            "enginetailor/backends/qwen35_moe.py",
            (
                "dequantize_weight",
                "reference_linear",
                "reference_moe",
                "route_top8",
                "rms_norm_offset",
                "gated_rms_norm",
            ),
        ),
        (
            "enginetailor/ops/gdn.py",
            (
                "l2norm",
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "torch_chunk_gated_delta_rule",
                "torch_recurrent_gated_delta_rule",
                "reference",
            ),
        ),
    ),
    protected_paths=(
        "enginetailor/models/qwen35/cache.py",
        "enginetailor/models/qwen35/state_moe.py",
    ),
)
