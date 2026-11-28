"""Apple MLX/Metal family registration: gates and workload-protected semantics."""

from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability

MANIFEST = FamilyManifest(
    name="mlx",
    gates=(
        (
            "enginetailor.models.mlx.gate_agent_text",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset({"--mode"}),
                value_flags=(("--mode", frozenset({"gain", "qualify", "calibrate"})),),
                required_flags=frozenset({"--mode"}), max_shape_positionals=0,
                trusted_entry=True,
                semantic_module="enginetailor.models.mlx.gate_semantic_agent_text",
                default_timeout_seconds=7200,
            ),
        ),
        # Separately identified Qwen3 M4 real-answer workload. Trusted controller
        # bytes measure immutable candidate runtime; gain and qualification are
        # distinct prospective modes, never worker-controlled thresholds.
        (
            "enginetailor.models.mlx.gate_realqa",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset({"--mode"}),
                value_flags=(("--mode", frozenset({"gain", "qualify", "calibrate"})),),
                max_shape_positionals=0,
                trusted_entry=True,
                semantic_module="enginetailor.models.mlx.gate_semantic_realqa",
            ),
        ),
        # Apple MLX/Metal Qwen3-0.6B gate. The trusted module pins the workload
        # defaults; the gate still judges each variant against PyTorch/MPS.
        (
            "enginetailor.models.mlx.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset({"--candidate-variant"}),
                value_flags=(("--candidate-variant", frozenset({"public", "fusion", "compile-seams"})),),
                max_shape_positionals=0,
            ),
        ),
        # Owner-reviewed real-question authority: fixed bilingual fixture and
        # PyTorch/MPS teacher trajectories; engineering prompt is timing only.
        (
            "enginetailor.models.mlx.gate_questions",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset({"--candidate-variant"}),
                value_flags=(("--candidate-variant", frozenset({"public", "fusion", "compile-seams"})),),
                max_shape_positionals=0,
            ),
        ),
        # Standalone M4 packaging lane: identical bilingual oracle protocol,
        # selected standalone runtime and the required public comparison only.
        (
            "enginetailor.models.mlx.gate_m4",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset({"--candidate-variant"}),
                value_flags=(("--candidate-variant", frozenset({"public", "fusion"})),),
                max_shape_positionals=0,
            ),
        ),
    ),
    # MLX workload/snapshot/cache semantics feed the trusted measurement path.
    protected_paths=(
        "enginetailor/models/mlx/contracts.py",
        "enginetailor/models/mlx/snapshot.py",
        "enginetailor/models/mlx/variants.py",
        "enginetailor/models/mlx/runtime.py",
        "enginetailor/models/mlx/m4/reference.py",
        "enginetailor/models/mlx/m4/runtime.py",
        "enginetailor/models/mlx/m4/support.py",
        "enginetailor/models/mlx/agent_text_eval.py",
        "enginetailor/models/mlx/agent_text_oracle_lifetime.py",
        "enginetailor/models/mlx/agent_text_protocol.py",
        "targets/text-agent-eval-v1/**",
        "tests/test_agent_text*.py",
    ),
)
