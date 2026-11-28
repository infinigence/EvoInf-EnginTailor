from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from enginetailor.artifacts import CompilerSpecializationManifest
from enginetailor.engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    PlanError,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.runtime.abi import CURRENT_RUNTIME_ABI
from orchestrate.exporter.common import canonical_json_bytes, sha256_file
from orchestrate.exporter.contract import (
    ExportError,
    load_execution_plan,
    load_spec,
    portable_contract,
    render_spec,
)

MODEL = "Qwen3-4B"
HARDWARE = "1x NVIDIA SM100"
WORKLOAD = "OpenAI serving, concurrency=4"
SERVED_MODEL = "fixture"
GPU_NAME = "NVIDIA SM100"
COMPUTE_CAPABILITY = "10.0"
CUDA_VERSION = "13.0"
CAPACITY = 4
MAX_LEN = 256


def _execution_plan(
    path: Path,
    *,
    environment: dict[str, str] | None = None,
    arch: str = "qwen3",
    model: str = MODEL,
) -> object:
    target = TargetSpec(
        model=model,
        hardware=HARDWARE,
        workload=WORKLOAD,
        arch=arch,
        precision="bf16",
        device_kind="cuda",
        capacity=CAPACITY,
        max_len=MAX_LEN,
        served_model_name=SERVED_MODEL,
    )
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        attributes=(
            ("compute_capability", COMPUTE_CAPABILITY),
            ("cuda_runtime", CUDA_VERSION),
            ("device_name", GPU_NAME),
        ),
    )
    plan = compile_execution_plan(
        target,
        capabilities,
        options=RuntimeOptions.from_dict(
            environment
            or {
                "ENGINETAILOR_PREFILL_GEMM": "bf16",
                "ENGINETAILOR_QKNORM_NATIVE": "0",
            }
        ),
    )
    path.write_bytes(plan.to_json_bytes())
    return plan


def _render(
    tmp_path: Path,
    *,
    execution_plan: Path | None,
    runtime_environment: dict[str, str],
    capacity: int = CAPACITY,
    profile_name: str = "qwen3",
    model: str = MODEL,
    runtime_abi=None,
    compiler_specializations: Path | None = None,
    compiler_artifact_root: Path | None = None,
) -> Path:
    evidence = tmp_path / "run"
    evidence.mkdir(exist_ok=True)
    task_base = evidence / ".task-base"
    task = evidence / "TASK.md"
    task_contract = evidence / ".task-contract.json"
    result = evidence / "RESULT.md"
    task_base.write_text("a" * 40 + "\n")
    task.write_text("fixture task\n")
    task_contract.write_text("{}\n")
    result.write_text("fixture result\n")

    output = tmp_path / "deploy" / "fixture.toml"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        render_spec(
            output=output,
            name="fixture",
            profile_name=profile_name,
            repo=Path(__file__).resolve().parents[1],
            commit="a" * 40,
            main_ref="main",
            task_base=task_base,
            task=task,
            task_contract=task_contract,
            result=result,
            model=model,
            hardware=HARDWARE,
            workload=WORKLOAD,
            precision="bf16",
            served_model_name=SERVED_MODEL,
            gpu_name=GPU_NAME,
            compute_capability=COMPUTE_CAPABILITY,
            cuda_version=CUDA_VERSION,
            host="0.0.0.0",
            port=8000,
            capacity=capacity,
            max_len=MAX_LEN,
            model_mount="/models/model",
            receipt=tmp_path / "receipt.json",
            runtime_environment=runtime_environment,
            execution_plan=execution_plan,
            runtime_abi=runtime_abi,
            compiler_specializations=compiler_specializations,
            compiler_artifact_root=compiler_artifact_root,
        )
    )
    return output


def test_v2_binds_canonical_plan_without_local_path_in_digest(
    tmp_path: Path,
) -> None:
    environment = {
        "ENGINETAILOR_PREFILL_GEMM": "bf16",
        "ENGINETAILOR_QKNORM_NATIVE": "0",
    }
    plan_path = tmp_path / "execution-plan.json"
    plan = _execution_plan(plan_path, environment=environment)
    spec = load_spec(
        _render(
            tmp_path,
            execution_plan=plan_path,
            runtime_environment=plan.model.options.to_dict(),
        )
    )

    assert spec.data["schema_version"] == 2
    assert spec.execution_plan == plan_path
    assert load_execution_plan(spec) == plan
    portable = portable_contract(spec.data)
    assert portable["execution_plan"] == {
        "sha256": sha256_file(plan_path),
        "plan_hash": plan.plan_hash,
    }
    assert "path" not in portable["execution_plan"]
    assert spec.digest == hashlib.sha256(canonical_json_bytes(portable)).hexdigest()


def test_v1_contract_and_digest_shape_remain_plan_free(tmp_path: Path) -> None:
    spec = load_spec(
        _render(
            tmp_path,
            execution_plan=None,
            runtime_environment={"ENGINETAILOR_PREFILL_GEMM": "bf16"},
        )
    )

    assert spec.data["schema_version"] == 1
    assert spec.execution_plan is None
    assert load_execution_plan(spec) is None
    assert "execution_plan" not in portable_contract(spec.data)


def test_v3_accepts_a_llama_plan_through_the_shared_export_boundary(
    tmp_path: Path,
) -> None:
    model = "Meta-Llama-3.1-8B"
    plan_path = tmp_path / "execution-plan.json"
    plan = _execution_plan(
        plan_path,
        arch="llama",
        model=model,
        environment={"ENGINETAILOR_LLAMA_DECODE": "eager"},
    )

    spec = load_spec(
        _render(
            tmp_path,
            execution_plan=plan_path,
            runtime_environment=plan.model.options.to_dict(),
            profile_name="llama",
            model=model,
            runtime_abi=CURRENT_RUNTIME_ABI,
        )
    )

    assert spec.data["schema_version"] == 3
    assert spec.data["runtime_abi"] == CURRENT_RUNTIME_ABI.to_dict()
    assert load_execution_plan(spec) == plan


def test_v3_binds_target_compiler_specializations_without_local_paths(
    tmp_path: Path,
) -> None:
    plan_path = tmp_path / "execution-plan.json"
    plan = _execution_plan(plan_path)
    artifact_root = tmp_path / "compiler-assets"
    artifact_records = []
    for stage, name, payload in (
        ("source", "attention.source", b"source\n"),
        ("ttir", "attention.ttir", b"ttir\n"),
        ("cubin", "attention.cubin", b"cubin\n"),
    ):
        relative = f"runtime/compiler-specializations/attention/{name}"
        path = artifact_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        artifact_records.append(
            {
                "stage": stage,
                "path": relative,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
            }
        )
    artifact_records.sort(key=lambda record: (record["stage"], record["path"]))
    manifest = CompilerSpecializationManifest.from_dict(
        {
            "schema_version": 1,
            "kind": "enginetailor.compiler-specializations",
            "runtime_abi": CURRENT_RUNTIME_ABI.to_dict(),
            "specializations": [
                {
                    "specialization_id": "fixture.attention",
                    "kernel": "_fwd_kernel",
                    "target": "cuda.sm100",
                    "compiler": "triton",
                    "compiler_version": "3.6.0",
                    "cache_key_sha256": "a" * 64,
                    "tensor_abi": [
                        {
                            "name": "qo_indptr",
                            "dtype": "int64",
                            "rank": 1,
                            "shape_class": "batch_plus_one",
                            "layout": "contiguous",
                            "alignment_bytes": 8,
                            "index_width_bits": 64,
                        }
                    ],
                    "bindings": [],
                    "artifacts": artifact_records,
                    "resources": {
                        "registers_per_thread": 222,
                        "static_shared_memory_bytes": 0,
                        "dynamic_shared_memory_bytes": 65544,
                        "local_memory_bytes": 0,
                        "spills": 0,
                        "threads_per_block": 256,
                    },
                }
            ],
        }
    )
    manifest_path = tmp_path / "compiler-specializations.json"
    manifest_path.write_bytes(manifest.to_json_bytes())

    spec = load_spec(
        _render(
            tmp_path,
            execution_plan=plan_path,
            runtime_environment=plan.model.options.to_dict(),
            runtime_abi=CURRENT_RUNTIME_ABI,
            compiler_specializations=manifest_path,
            compiler_artifact_root=artifact_root,
        )
    )

    assert spec.compiler_specializations == manifest_path
    assert spec.compiler_artifact_root == artifact_root
    assert portable_contract(spec.data)["compiler_specializations"] == {
        "sha256": manifest.manifest_sha256
    }
    assert "manifest" not in portable_contract(spec.data)[
        "compiler_specializations"
    ]

    (artifact_root / artifact_records[-1]["path"]).write_bytes(b"tampered\n")
    with pytest.raises(ExportError, match="compiler-specialization input"):
        load_spec(spec.path)


def test_v3_preserves_the_typed_paged_kv_plan_slice(tmp_path: Path) -> None:
    plan_path = tmp_path / "execution-plan.json"
    plan = _execution_plan(
        plan_path,
        environment={
            "ENGINETAILOR_KV_LAYOUT": "paged",
            "ENGINETAILOR_KV_PAGE_SIZE": "32",
            "ENGINETAILOR_KV_PREFIX_CACHE": "1",
            "ENGINETAILOR_SERVE_CBATCH": "0",
        },
    )
    spec = load_spec(
        _render(
            tmp_path,
            execution_plan=plan_path,
            runtime_environment=plan.model.options.to_dict(),
            runtime_abi=CURRENT_RUNTIME_ABI,
        )
    )

    loaded = load_execution_plan(spec)
    assert loaded is not None
    assert loaded.kv_cache.layout == "paged"
    assert loaded.kv_cache.page_size == 32
    assert loaded.kv_cache.total_pages == CAPACITY * 8
    assert loaded.plan_hash == plan.plan_hash


@pytest.mark.parametrize(
    ("environment", "capacity", "message"),
    [
        ({"ENGINETAILOR_PREFILL_GEMM": "fp8", "ENGINETAILOR_QKNORM_NATIVE": "0"}, CAPACITY, "exactly"),
        (
            {
                "ENGINETAILOR_PREFILL_GEMM": "bf16",
                "ENGINETAILOR_QKNORM_NATIVE": "0",
                "ENGINETAILOR_SERVE_CBATCH": "1",
            },
            CAPACITY,
            "exactly",
        ),
        (
            {"ENGINETAILOR_PREFILL_GEMM": "bf16", "ENGINETAILOR_QKNORM_NATIVE": "0"},
            CAPACITY + 1,
            "capacity",
        ),
    ],
)
def test_v2_rejects_environment_or_service_drift(
    tmp_path: Path,
    environment: dict[str, str],
    capacity: int,
    message: str,
) -> None:
    plan_path = tmp_path / "execution-plan.json"
    _execution_plan(plan_path)
    spec_path = _render(
        tmp_path,
        execution_plan=plan_path,
        runtime_environment=environment,
        capacity=capacity,
    )

    with pytest.raises(ExportError, match=message):
        load_spec(spec_path)


def test_v2_rechecks_plan_bytes_after_spec_creation(tmp_path: Path) -> None:
    environment = {
        "ENGINETAILOR_PREFILL_GEMM": "bf16",
        "ENGINETAILOR_QKNORM_NATIVE": "0",
    }
    plan_path = tmp_path / "execution-plan.json"
    plan = _execution_plan(plan_path, environment=environment)
    spec_path = _render(
        tmp_path,
        execution_plan=plan_path,
        runtime_environment=plan.model.options.to_dict(),
    )
    plan_path.write_bytes(plan_path.read_bytes() + b" ")

    with pytest.raises(ExportError, match="changed after spec creation"):
        load_spec(spec_path)


def test_renderer_rejects_noncanonical_plan_json(tmp_path: Path) -> None:
    plan_path = tmp_path / "execution-plan.json"
    plan = _execution_plan(plan_path)
    plan_path.write_text(json.dumps(plan.to_dict()))

    with pytest.raises(ExportError, match="not canonical"):
        _render(
            tmp_path,
            execution_plan=plan_path,
            runtime_environment=plan.model.options.to_dict(),
        )


@pytest.mark.parametrize(
    "environment",
    [
        {
            "ENGINETAILOR_PREFILL_GEMM": "bf16",
            "ENGINETAILOR_QKNORM_NATIVE": "1",
        },
        {
            "ENGINETAILOR_PREFILL_GEMM": "bf16",
            "ENGINETAILOR_SGL_JIT_ROOT": "/tmp/developer-only-kernels",
        },
    ],
)
def test_plan_compiler_rejects_unmaterialized_native_or_external_assets(
    tmp_path: Path,
    environment: dict[str, str],
) -> None:
    plan_path = tmp_path / "execution-plan.json"
    with pytest.raises(PlanError, match="CapabilitySnapshot|external path"):
        _execution_plan(plan_path, environment=environment)
