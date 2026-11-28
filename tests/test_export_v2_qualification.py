from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from enginetailor.engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    TargetSpec,
    compile_execution_plan,
)
from orchestrate.exporter.common import sha256_bytes
from orchestrate.exporter.contract import ExportError
from orchestrate.exporter.qualification import (
    _api_smoke_script,
    _clean_environment,
    _validate_api_smoke_script,
    _validate_execution_plan_binding,
    _validate_execution_plan_receipt,
    _validate_runtime_environment,
)


def _plan_and_spec(tmp_path: Path, *, arch: str = "qwen3"):
    if arch == "qwen3":
        model = "Qwen/Qwen3-4B"
        served_model_name = "qwen3"
        options = RuntimeOptions.from_dict({"ENGINETAILOR_BP_SRC_SWIGLU": "0"})
    elif arch == "llama":
        model = "Meta-Llama-3.1-8B"
        served_model_name = "llama"
        options = RuntimeOptions.from_dict({"ENGINETAILOR_LLAMA_DECODE": "eager"})
    else:
        raise AssertionError(f"unsupported test architecture {arch!r}")
    target = TargetSpec(
        model=model,
        hardware="SM100",
        workload="openai-serving",
        arch=arch,
        precision="bf16",
        device_kind="cuda",
        capacity=16,
        max_len=2048,
        served_model_name=served_model_name,
    )
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        attributes=(
            ("compute_capability", "10.0"),
            ("cuda_runtime", "13.0"),
            ("device_name", "NVIDIA SM100"),
            ("total_memory_bytes", "1"),
        ),
    )
    plan = compile_execution_plan(target, capabilities, options=options)
    spec = SimpleNamespace(
        data={
            "schema_version": 2,
            "profile": arch,
            "target": {
                "model": target.model,
                "hardware": target.hardware,
                "workload": target.workload,
                "precision": target.precision,
                "served_model_name": target.served_model_name,
                "gpu_name": "NVIDIA SM100",
                "compute_capability": "10.0",
                "cuda_version": "13.0",
            },
            "service": {
                "capacity": target.capacity,
                "max_len": target.max_len,
            },
            "runtime": {
                "environment": plan.model.options.to_dict(),
                "jit_policy": "runtime",
            },
        },
        receipt=tmp_path / "receipt.json",
    )
    return plan, spec


def test_plan_aware_clean_environment_removes_ambient_selectors(
    tmp_path: Path,
) -> None:
    base = {
        "PATH": "/bin",
        "ENGINETAILOR_PREFILL_GEMM": "ambient",
        "ENGINETAILOR_QKNORM_NATIVE": "ambient",
        "ENGINETAILOR_NOT_A_PLAN_SELECTOR": "ambient",
        "PYTHONPATH": "ambient",
    }
    runtime = {
        "ENGINETAILOR_PREFILL_GEMM": "bf16",
        "ENGINETAILOR_QKNORM_NATIVE": "1",
    }

    child = _clean_environment(
        base,
        contract_environment={},
        runtime_environment=runtime,
        model_dir=tmp_path,
        plan_aware=True,
    )

    assert child["ENGINETAILOR_PREFILL_GEMM"] == "bf16"
    assert child["ENGINETAILOR_QKNORM_NATIVE"] == "1"
    assert "ENGINETAILOR_NOT_A_PLAN_SELECTOR" not in child
    assert "PYTHONPATH" not in child
    assert child["ENGINETAILOR_MODEL_DIR"] == str(tmp_path)


def test_clean_environment_strips_unpinned_selectors_for_every_schema(tmp_path: Path) -> None:
    child = _clean_environment(
        {"ENGINETAILOR_QKNORM_NATIVE": "ambient"},
        contract_environment={},
        runtime_environment={},
        model_dir=tmp_path,
    )
    assert "ENGINETAILOR_QKNORM_NATIVE" not in child


def test_plan_aware_clean_environment_rejects_contract_smuggling(
    tmp_path: Path,
) -> None:
    with pytest.raises(ExportError, match="outside the execution plan"):
        _clean_environment(
            {},
            contract_environment={"ENGINETAILOR_QKNORM_NATIVE": "1"},
            runtime_environment={},
            model_dir=tmp_path,
            plan_aware=True,
        )


def test_v2_api_smoke_replays_sidecar_through_engine_from_plan(
    tmp_path: Path,
) -> None:
    sidecar = tmp_path / "execution-plan.json"
    script = _api_smoke_script(
        tmp_path / "worktree",
        arch="qwen3",
        model_dir=tmp_path / "model",
        capacity=16,
        max_len=2048,
        served_model_name="qwen3",
        execution_plan=sidecar,
        execution_plan_hash="a" * 64,
    )

    assert repr(str(sidecar)) in script
    assert "ExecutionPlan.from_json_bytes(raw)" in script
    assert f"assert plan.plan_hash == {'a' * 64!r}" in script
    assert "Engine.from_plan(plan,model_dir=" in script
    assert "engine.generate_tokens('Hello',1)" in script
    assert "engine=Engine('qwen3'" not in script
    _validate_api_smoke_script(
        script,
        schema_version=2,
        arch="qwen3",
        capacity=16,
        max_len=2048,
        served_model_name="qwen3",
        expected_plan_hash="a" * 64,
    )
    with pytest.raises(ExportError, match="canonical plan lane"):
        _validate_api_smoke_script(
            script,
            schema_version=2,
            arch="qwen3",
            capacity=16,
            max_len=2048,
            served_model_name="qwen3",
            expected_plan_hash="b" * 64,
        )


def test_v1_api_smoke_uses_explicit_legacy_constructor(tmp_path: Path) -> None:
    script = _api_smoke_script(
        tmp_path / "worktree",
        arch="llama",
        model_dir=tmp_path / "model",
        capacity=4,
        max_len=256,
        served_model_name="llama",
    )

    assert "getattr(Engine,'from_runtime_environment',Engine)" in script
    assert "engine=factory('llama'," in script
    assert "Engine.from_plan" not in script
    assert "ExecutionPlan.from_json_bytes" not in script
    _validate_api_smoke_script(
        script,
        schema_version=1,
        arch="llama",
        capacity=4,
        max_len=256,
        served_model_name="llama",
        legacy_named_constructor_available=False,
    )

    historical = script.replace(
        "factory=getattr(Engine,'from_runtime_environment',Engine)\n",
        "",
        1,
    ).replace("engine=factory(", "engine=Engine(", 1)
    _validate_api_smoke_script(
        historical,
        schema_version=1,
        arch="llama",
        capacity=4,
        max_len=256,
        served_model_name="llama",
        legacy_named_constructor_available=False,
    )


def test_v2_execution_plan_binding_is_exact(tmp_path: Path) -> None:
    plan, spec = _plan_and_spec(tmp_path)
    _validate_execution_plan_binding(spec, plan)

    spec.data["runtime"]["environment"] = {}
    with pytest.raises(ExportError, match="legacy environment"):
        _validate_execution_plan_binding(spec, plan)


def test_v3_execution_plan_binding_accepts_llama(tmp_path: Path) -> None:
    plan, spec = _plan_and_spec(tmp_path, arch="llama")
    spec.data["schema_version"] = 3

    _validate_execution_plan_binding(spec, plan)


def test_v2_receipt_validates_canonical_qualified_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, spec = _plan_and_spec(tmp_path)
    raw = plan.to_json_bytes()
    (tmp_path / "execution-plan.json").write_bytes(raw)
    monkeypatch.setattr(
        "orchestrate.exporter.qualification.load_execution_plan",
        lambda loaded: plan,
    )
    receipt = {
        "execution_plan": {
            "plan_hash": plan.plan_hash,
            "sha256": sha256_bytes(raw),
        }
    }

    assert _validate_execution_plan_receipt(spec, receipt) == plan

    (tmp_path / "execution-plan.json").write_bytes(raw + b" ")
    with pytest.raises(ExportError, match="sidecar hash differs"):
        _validate_execution_plan_receipt(spec, receipt)

    receipt["execution_plan"]["sha256"] = sha256_bytes(raw + b" ")
    with pytest.raises(ExportError, match="execution plan is invalid"):
        _validate_execution_plan_receipt(spec, receipt)


def test_v1_receipt_rejects_v2_execution_plan_record(tmp_path: Path) -> None:
    spec = SimpleNamespace(
        data={"schema_version": 1},
        receipt=tmp_path / "receipt.json",
    )
    with pytest.raises(ExportError, match="must not contain execution_plan"):
        _validate_execution_plan_receipt(
            spec,
            {"execution_plan": {"plan_hash": "x", "sha256": "y"}},
        )


def test_v2_source_cannot_introduce_an_unplanned_runtime_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SimpleNamespace(
        data={
            "schema_version": 2,
            "profile": "fixture",
            "runtime": {"environment": {}},
        },
        repo=Path("/fixture"),
    )
    monkeypatch.setattr(
        "orchestrate.exporter.qualification._profile_for_spec",
        lambda *_args, **_kwargs: SimpleNamespace(
            source_files=("enginetailor/runtime.py",)
        ),
    )
    monkeypatch.setattr(
        "orchestrate.exporter.qualification.read_blob",
        lambda *_args, **_kwargs: (
            b'import os\nVALUE = os.environ.get("ENGINETAILOR_NEW_UNPLANNED")\n',
            "100644",
        ),
    )

    with pytest.raises(ExportError, match="outside the execution-plan allowlist"):
        _validate_runtime_environment(spec, commit="0" * 40)
