from __future__ import annotations

from dataclasses import replace

import pytest

from enginetailor.backends import mlp as mlp_backends
from enginetailor.engine_plan import (
    CapabilitySnapshot,
    ExecutionPlan,
    RuntimeOptions,
    PlanError,
    TargetSpec,
    compile_execution_plan,
)


def _target(*, precision: str = "bf16") -> TargetSpec:
    return TargetSpec(
        model="Qwen3-4B",
        hardware="1x NVIDIA SM100",
        workload="OpenAI serving, concurrency=16",
        arch="qwen3",
        precision=precision,
        device_kind="cuda",
        capacity=16,
        max_len=2048,
        served_model_name="qwen3",
    )


def _capabilities() -> CapabilitySnapshot:
    return CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=True,
        sgl_kernel=True,
        sglang_jit=True,
        triton=True,
        fa4=True,
        deepgemm=True,
    )


@pytest.mark.parametrize(
    "selector",
    ["ENGINETAILOR_MLP_BACKEND", "ENGINETAILOR_PREFILL_MLP_BACKEND"],
)
def test_plan_aware_qwen_rejects_native_swiglu_without_a_capability(
    selector: str,
) -> None:
    with pytest.raises(PlanError, match=r"cannot select native-swiglu.*CapabilitySnapshot"):
        compile_execution_plan(
            _target(),
            _capabilities(),
            options=RuntimeOptions.from_dict({selector: "native-swiglu"}),
        )

    # The migration guard is planner-only: direct legacy users retain the
    # registered variant until a native-SwiGLU capability can be represented.
    assert mlp_backends.get("native-swiglu") is mlp_backends.native_swiglu


def test_qwen_model_plan_materializes_only_residual_effective_defaults() -> None:
    plan = compile_execution_plan(
        _target(),
        _capabilities(),
        options=RuntimeOptions(),
    )
    values = plan.model.options.to_dict()

    assert values == {
        "ENGINETAILOR_B1_FP8_DG_LAYERS": "",
        "ENGINETAILOR_B1_FP8_DG_ROLES": "down",
        "ENGINETAILOR_B1_FUSED_NORM_QUANT": "0",
        "ENGINETAILOR_B1_QK_FUSE": "1",
        "ENGINETAILOR_BATCHED_SWIGLU": "1",
        "ENGINETAILOR_BP_FUSED_NORM_QUANT": "0",
        "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT": "0",
        "ENGINETAILOR_BP_KV_OVERLAP": "0",
        "ENGINETAILOR_BP_MERGED_QKV": "1",
        "ENGINETAILOR_BP_SGL_ADD_NORM": "1",
        "ENGINETAILOR_BP_SGL_FP8": "1",
        "ENGINETAILOR_BP_SGL_MODE": "auto",
        "ENGINETAILOR_BP_SGL_QK_FUSE": "1",
        "ENGINETAILOR_BP_SGL_QK_ROPE_STORE": "1",
        "ENGINETAILOR_BP_SGL_REF_RESIDUAL": "0",
        "ENGINETAILOR_BP_SPLIT_QKV": "1",
        "ENGINETAILOR_BP_SRC_SWIGLU": "1",
        "ENGINETAILOR_BP_SRC_SWIGLU_IMPL": "2",
        "ENGINETAILOR_PP_SRC_SWIGLU": "1",
        "ENGINETAILOR_PREFILL_FP8_KV": "1",
        "ENGINETAILOR_PREFILL_FP8_LM_HEAD": "1",
        "ENGINETAILOR_KVSTORE_NATIVE": "0",
        "ENGINETAILOR_QKNORM_NATIVE": "0",
        "ENGINETAILOR_RMSNORM_NATIVE_A": "0",
        "ENGINETAILOR_RMSNORM_NATIVE_B": "0",
        "ENGINETAILOR_ROPE_STORE_NATIVE": "0",
        "ENGINETAILOR_SGL_JIT_AOT": "0",
    }
    assert "ENGINETAILOR_ATTN_BACKEND" not in values
    assert "ENGINETAILOR_SERVE_CBATCH" not in values


def test_qwen_fp8_materializes_the_shape_dependent_sgl_policy_and_round_trips() -> None:
    plan = compile_execution_plan(
        _target(precision="fp8"),
        _capabilities(),
        options=RuntimeOptions(),
    )

    assert plan.model.options.get("ENGINETAILOR_BP_SGL_MODE") == "auto"
    assert plan.model.options.get("ENGINETAILOR_B1_QK_FUSE") == "0"
    assert plan.model.options.get("ENGINETAILOR_BP_SGL_ADD_NORM") == "0"
    assert plan.model.options.get("ENGINETAILOR_BP_SGL_QK_FUSE") == "0"
    assert plan.model.options.get("ENGINETAILOR_BP_MERGED_QKV") == "0"
    assert plan.model.options.get("ENGINETAILOR_BP_FUSED_NORM_QUANT") == "1"
    assert plan.model.options.get("ENGINETAILOR_BP_FUSED_SWIGLU_QUANT") == "0"
    assert ExecutionPlan.from_json_bytes(plan.to_json_bytes()) == plan


def test_qwen_auto_preserves_bf16_and_fp8_shape_defaults() -> None:
    plan = compile_execution_plan(
        _target(precision="fp8"),
        _capabilities(),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_PREFILL_GEMM": "auto"}),
    )

    values = plan.model.options
    assert plan.model.prefill_gemm == "auto"
    # Short-shape bf16 arm.
    assert values.get("ENGINETAILOR_BP_SGL_ADD_NORM") == "1"
    assert values.get("ENGINETAILOR_BP_SGL_QK_FUSE") == "1"
    assert values.get("ENGINETAILOR_BP_MERGED_QKV") == "1"
    # Long-shape fp8 arm.
    assert values.get("ENGINETAILOR_BP_FUSED_NORM_QUANT") == "1"
    assert values.get("ENGINETAILOR_PREFILL_FP8_KV") == "1"
    assert values.get("ENGINETAILOR_BP_SPLIT_QKV") == "1"
    assert ExecutionPlan.from_json_bytes(plan.to_json_bytes()) == plan


def test_fused_norm_quant_requires_the_jit_capability() -> None:
    capabilities = replace(_capabilities(), sglang_jit=False)
    plan = compile_execution_plan(
        _target(precision="fp8"),
        capabilities,
        options=RuntimeOptions(),
    )

    assert plan.model.prefill_fp8_gemm_backend == "deepgemm"
    assert plan.model.options.get("ENGINETAILOR_BP_FUSED_NORM_QUANT") == "0"
    with pytest.raises(PlanError, match="sglang-jit capability"):
        compile_execution_plan(
            _target(precision="fp8"),
            capabilities,
            options=RuntimeOptions.from_dict(
                {"ENGINETAILOR_BP_FUSED_NORM_QUANT": "1"}
            ),
        )


def test_qwen_fp8_fused_swiglu_quant_is_bound_to_triton() -> None:
    triton = compile_execution_plan(
        _target(precision="fp8"),
        _capabilities(),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_FP8_ACT_QUANT": "triton",
                "ENGINETAILOR_FP8_GEMM": "rowwise",
            }
        ),
    )
    assert triton.model.fp8_act_quant_backend == "triton"
    assert triton.model.options.get("ENGINETAILOR_BP_FUSED_SWIGLU_QUANT") == "1"

    with pytest.raises(
        PlanError,
        match=r"ENGINETAILOR_BP_FUSED_SWIGLU_QUANT=1 requires.*triton",
    ):
        compile_execution_plan(
            _target(precision="fp8"),
            _capabilities(),
            options=RuntimeOptions.from_dict(
                {
                    "ENGINETAILOR_FP8_ACT_QUANT": "sgl",
                    "ENGINETAILOR_FP8_GEMM": "rowwise",
                    "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT": "1",
                }
            ),
        )

    with pytest.raises(PlanError, match="prefill_fp8_gemm_backend=rowwise"):
        compile_execution_plan(
            _target(precision="fp8"),
            _capabilities(),
            options=RuntimeOptions.from_dict(
                {
                    "ENGINETAILOR_FP8_ACT_QUANT": "triton",
                    "ENGINETAILOR_FP8_GEMM": "deepgemm",
                    "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT": "1",
                }
            ),
        )


def test_qwen_fixed_sgl_mode_remains_explicit() -> None:
    plan = compile_execution_plan(
        _target(precision="fp8"),
        _capabilities(),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_BP_SGL_MODE": "full"}),
    )
    assert plan.model.options.get("ENGINETAILOR_BP_SGL_MODE") == "full"


@pytest.mark.parametrize(
    ("precision", "values", "message"),
    [
        (
            "bf16",
            {"ENGINETAILOR_BP_FUSED_NORM_QUANT": "1"},
            "ENGINETAILOR_BP_FUSED_NORM_QUANT=1 requires an fp8 prefill shape",
        ),
        (
            "fp8",
            {
                "ENGINETAILOR_FP8_GEMM": "rowwise",
                "ENGINETAILOR_B1_FUSED_NORM_QUANT": "1",
            },
            "ENGINETAILOR_B1_FUSED_NORM_QUANT=1 requires an fp8 prefill shape with",
        ),
        (
            "bf16",
            {
                "ENGINETAILOR_NORM_BACKEND": "reference",
                "ENGINETAILOR_BP_SGL_ADD_NORM": "1",
            },
            "ENGINETAILOR_BP_SGL_ADD_NORM=1 requires a bf16 prefill shape",
        ),
    ],
)
def test_qwen_rejects_residual_backend_contradictions(
    precision: str,
    values: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(PlanError, match=message):
        compile_execution_plan(
            _target(precision=precision),
            _capabilities(),
            options=RuntimeOptions.from_dict(values),
        )


@pytest.mark.parametrize(
    ("precision", "values", "message"),
    [
        (
            "bf16",
            {
                "ENGINETAILOR_BP_SGL_QK_ROPE_STORE": "0",
                "ENGINETAILOR_BP_SGL_QK_FUSE": "1",
            },
            "ENGINETAILOR_BP_SGL_QK_FUSE=1 requires ENGINETAILOR_BP_SGL_QK_ROPE_STORE=1",
        ),
        (
            "bf16",
            {
                "ENGINETAILOR_BP_SGL_QK_ROPE_STORE": "0",
                "ENGINETAILOR_BP_MERGED_QKV": "1",
            },
            "ENGINETAILOR_BP_MERGED_QKV=1 requires ENGINETAILOR_BP_SGL_QK_ROPE_STORE=1",
        ),
        (
            "bf16",
            {
                "ENGINETAILOR_BP_SGL_MODE": "rope_store",
                "ENGINETAILOR_BP_SGL_QK_FUSE": "1",
            },
            "ENGINETAILOR_BP_SGL_QK_FUSE=1 requires",
        ),
        (
            "fp8",
            {
                "ENGINETAILOR_PREFILL_FP8_KV": "0",
                "ENGINETAILOR_BP_FUSED_NORM_QUANT": "1",
            },
            "ENGINETAILOR_BP_FUSED_NORM_QUANT=1 requires ENGINETAILOR_PREFILL_FP8_KV=1",
        ),
        (
            "fp8",
            {
                "ENGINETAILOR_BP_SPLIT_QKV": "0",
                "ENGINETAILOR_BP_FUSED_NORM_QUANT": "1",
            },
            "ENGINETAILOR_BP_FUSED_NORM_QUANT=1 requires ENGINETAILOR_PREFILL_FP8_KV=1",
        ),
    ],
)
def test_qwen_rejects_explicit_residual_dependency_conflicts(
    precision: str,
    values: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(PlanError, match=message):
        compile_execution_plan(
            _target(precision=precision),
            _capabilities(),
            options=RuntimeOptions.from_dict(values),
        )


@pytest.mark.parametrize(
    ("precision", "disabled", "dependant"),
    [
        ("bf16", "ENGINETAILOR_BP_SGL_QK_ROPE_STORE", "ENGINETAILOR_BP_SGL_QK_FUSE"),
        ("bf16", "ENGINETAILOR_BP_SGL_QK_ROPE_STORE", "ENGINETAILOR_BP_MERGED_QKV"),
        ("fp8", "ENGINETAILOR_PREFILL_FP8_KV", "ENGINETAILOR_BP_FUSED_NORM_QUANT"),
        ("fp8", "ENGINETAILOR_BP_SPLIT_QKV", "ENGINETAILOR_BP_FUSED_NORM_QUANT"),
    ],
)
def test_qwen_implicit_residual_dependant_follows_disabled_prerequisite(
    precision: str,
    disabled: str,
    dependant: str,
) -> None:
    plan = compile_execution_plan(
        _target(precision=precision),
        _capabilities(),
        options=RuntimeOptions.from_dict({disabled: "0"}),
    )

    assert plan.model.options.get(disabled) == "0"
    assert plan.model.options.get(dependant) == "0"


def test_qk_fuse_implicitly_follows_a_non_full_sgl_mode() -> None:
    plan = compile_execution_plan(
        _target(),
        _capabilities(),
        options=RuntimeOptions.from_dict(
            {"ENGINETAILOR_BP_SGL_MODE": "rope_store"}
        ),
    )
    assert plan.model.options.get("ENGINETAILOR_BP_SGL_QK_FUSE") == "0"


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (
            {"ENGINETAILOR_B1_FUSED_NORM_QUANT": "1"},
            "requires a qkv or gate_up",
        ),
        (
            {
                "ENGINETAILOR_B1_FUSED_NORM_QUANT": "1",
                "ENGINETAILOR_B1_FP8_DG_ROLES": "qkv",
                "ENGINETAILOR_PREFILL_FP8_KV": "0",
            },
            "requires ENGINETAILOR_PREFILL_FP8_KV=1",
        ),
    ],
)
def test_b1_fused_norm_quant_requires_a_usable_deepgemm_consumer(
    values: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(PlanError, match=message):
        compile_execution_plan(
            _target(precision="fp8"),
            _capabilities(),
            options=RuntimeOptions.from_dict(values),
        )

    usable = compile_execution_plan(
        _target(precision="fp8"),
        _capabilities(),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_B1_FUSED_NORM_QUANT": "1",
                "ENGINETAILOR_B1_FP8_DG_ROLES": "gate_up@18:36",
            }
        ),
    )
    assert usable.model.options.get("ENGINETAILOR_B1_FUSED_NORM_QUANT") == "1"


def test_plan_bound_optional_backend_cannot_silently_fallback() -> None:
    from enginetailor.models.qwen3.model import _bind_optional_plan_backend

    assert not _bind_optional_plan_backend(
        None,
        requested=True,
        available=False,
        name="legacy candidate",
    )
    assert _bind_optional_plan_backend(
        object(),
        requested=True,
        available=True,
        name="qualified candidate",
    )
    with pytest.raises(RuntimeError, match="qualified backend is unavailable"):
        _bind_optional_plan_backend(
            object(),
            requested=True,
            available=False,
            name="planned candidate",
        )


def test_qwen_residual_overrides_are_normalized_and_affect_the_plan_hash() -> None:
    baseline = compile_execution_plan(
        _target(),
        _capabilities(),
        options=RuntimeOptions(),
    )
    overridden = compile_execution_plan(
        _target(),
        _capabilities(),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_BP_KV_OVERLAP": "yes",
                "ENGINETAILOR_BP_SPLIT_QKV": "off",
            }
        ),
    )

    assert overridden.model.options.get("ENGINETAILOR_BP_KV_OVERLAP") == "1"
    assert overridden.model.options.get("ENGINETAILOR_BP_SPLIT_QKV") == "0"
    assert overridden.plan_hash != baseline.plan_hash


@pytest.mark.parametrize(
    "selector",
    [
        "ENGINETAILOR_KVSTORE_NATIVE",
        "ENGINETAILOR_QKNORM_NATIVE",
        "ENGINETAILOR_RMSNORM_NATIVE_A",
        "ENGINETAILOR_RMSNORM_NATIVE_B",
        "ENGINETAILOR_ROPE_STORE_NATIVE",
        "ENGINETAILOR_SGL_JIT_AOT",
    ],
)
def test_qwen_rejects_unmodeled_graceful_fallback_backends(selector: str) -> None:
    with pytest.raises(PlanError, match=rf"{selector}.*CapabilitySnapshot"):
        compile_execution_plan(
            _target(),
            _capabilities(),
            options=RuntimeOptions.from_dict({selector: "1"}),
        )

    disabled = compile_execution_plan(
        _target(),
        _capabilities(),
        options=RuntimeOptions.from_dict({selector: "0"}),
    )
    assert disabled.model.options.get(selector) == "0"


@pytest.mark.parametrize(
    "selector",
    [
        "ENGINETAILOR_KVSTORE_NATIVE_SO",
        "ENGINETAILOR_QKNORM_NATIVE_SO",
        "ENGINETAILOR_RMSNORM_NATIVE_A_SO",
        "ENGINETAILOR_ROPE_STORE_NATIVE_SO",
        "ENGINETAILOR_SGL_JIT_AOT_SO",
        "ENGINETAILOR_SGL_JIT_ROOT",
        "ENGINETAILOR_SWIGLU_NATIVE_SO",
    ],
)
def test_qwen_rejects_external_backend_paths(selector: str) -> None:
    with pytest.raises(PlanError, match=rf"external path {selector}"):
        compile_execution_plan(
            _target(),
            _capabilities(),
            options=RuntimeOptions.from_dict({selector: "/tmp/unbound-artifact"}),
        )
