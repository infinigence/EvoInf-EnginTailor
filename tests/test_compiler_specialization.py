from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from enginetailor.artifacts import (
    CapsuleContractError,
    CapsuleDescriptor,
    CompilerArtifact,
    CompilerBinding,
    CompilerResourceUsage,
    CompilerSpecialization,
    CompilerSpecializationError,
    CompilerSpecializationManifest,
    TensorABI,
)
from enginetailor.engine_plan import CapabilitySnapshot, TargetSpec, compile_execution_plan
from enginetailor.runtime import (
    CURRENT_RUNTIME_ABI,
    CapsuleLoadSpec,
    DeploymentPolicy,
    LocalRuntimeHost,
    RuntimeContractError,
)
from orchestrate.exporter.builder import _copy_runtime_assets
from orchestrate.exporter.capsule import _descriptor_from_verified_bundle
from orchestrate.exporter.common import canonical_json_bytes
from orchestrate.exporter.contract import ExportError, LoadedSpec
from orchestrate.exporter.qualification import _copy_compiler_specializations


def _write(root: Path, relative: str, payload: bytes) -> CompilerArtifact:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    stage = path.suffix.removeprefix(".")
    return CompilerArtifact(
        stage=stage,
        path=relative,
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )


def _manifest(root: Path, *, qo_index_bits: int = 64) -> CompilerSpecializationManifest:
    artifacts = tuple(
        sorted(
            (
                _write(
                    root,
                    "runtime/compiler-specializations/attention/attention.source",
                    b"source-v1\n",
                ),
                _write(
                    root,
                    "runtime/compiler-specializations/attention/attention.ttir",
                    b"ttir-v1\n",
                ),
                _write(
                    root,
                    "runtime/compiler-specializations/attention/attention.cubin",
                    b"cubin-v1\n",
                ),
            ),
            key=lambda item: (item.stage, item.path),
        )
    )
    specialization = CompilerSpecialization(
        specialization_id="qwen35.attention.prefill.16k",
        kernel="_fwd_kernel",
        target="cuda.sm100",
        compiler="triton",
        compiler_version="3.6.0",
        cache_key_sha256="a" * 64,
        tensor_abi=(
            TensorABI(
                name="q",
                dtype="bfloat16",
                rank=3,
                shape_class="tokens_heads_dim256",
                layout="contiguous",
                alignment_bytes=16,
                index_width_bits=64,
            ),
            TensorABI(
                name="qo_indptr",
                dtype="int64" if qo_index_bits == 64 else "int32",
                rank=1,
                shape_class="batch_plus_one",
                layout="contiguous",
                alignment_bytes=8 if qo_index_bits == 64 else 4,
                index_width_bits=qo_index_bits,
            ),
        ),
        bindings=(
            CompilerBinding(kind="constant", name="HEAD_DIM", value="256"),
            CompilerBinding(kind="toolchain", name="cuda", value="13.0"),
        ),
        artifacts=artifacts,
        resources=CompilerResourceUsage(
            registers_per_thread=222,
            static_shared_memory_bytes=0,
            dynamic_shared_memory_bytes=65544,
            local_memory_bytes=0,
            spills=0,
            threads_per_block=256,
        ),
    )
    return CompilerSpecializationManifest(
        runtime_abi=CURRENT_RUNTIME_ABI,
        specializations=(specialization,),
    )


def _capsule(**overrides: object) -> CapsuleDescriptor:
    values = {
        "capsule_id": "qwen35-sm100/" + "a" * 64,
        "bundle_id": "bundle-001",
        "manifest_sha256": "b" * 64,
        "qualification_receipt_sha256": "c" * 64,
        "plan_hash": "d" * 64,
        "runtime_abi": CURRENT_RUNTIME_ABI,
        "model": "Qwen3.5-122B-A10B",
        "revision": "0123456789abcdef",
        "hardware": "2x NVIDIA SM100",
        "workload": "TP2 serving",
        "precision": "fp8",
        "arch": "qwen35",
        "capacity": 108,
        "max_len": 32768,
    }
    values.update(overrides)
    return CapsuleDescriptor(**values)


def test_compiler_specialization_round_trip_and_artifact_verification(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    raw = manifest.to_json_bytes()

    assert CompilerSpecializationManifest.from_json_bytes(raw) == manifest
    assert manifest.manifest_sha256 == hashlib.sha256(raw).hexdigest()
    manifest.verify_artifacts(tmp_path)


def test_tensor_abi_is_specialization_identity(tmp_path: Path) -> None:
    int64_manifest = _manifest(tmp_path / "int64", qo_index_bits=64)
    int32_manifest = _manifest(tmp_path / "int32", qo_index_bits=32)

    assert int64_manifest.manifest_sha256 != int32_manifest.manifest_sha256
    assert (
        int64_manifest.specializations[0].resources.registers_per_thread
        == 222
    )


def test_compiler_specialization_rejects_tampering_and_noncanonical_input(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    (tmp_path / "runtime/compiler-specializations/attention/attention.cubin").write_bytes(
        b"tampered\n"
    )
    with pytest.raises(CompilerSpecializationError, match="(size|hash) differs"):
        manifest.verify_artifacts(tmp_path)

    with pytest.raises(CompilerSpecializationError, match="canonical JSON"):
        CompilerSpecializationManifest.from_json_bytes(
            manifest.to_json_bytes().replace(b'"kind":', b'"kind": ')
        )
    with pytest.raises(CompilerSpecializationError, match="safe relative path"):
        replace(manifest.specializations[0].artifacts[0], path="../kernel.cubin")
    with pytest.raises(CompilerSpecializationError, match="sorted and unique"):
        replace(
            manifest.specializations[0],
            tensor_abi=tuple(reversed(manifest.specializations[0].tensor_abi)),
        )


def test_compiler_specialization_rejects_symlinked_artifact_tree(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    runtime = tmp_path / "runtime"
    outside = tmp_path / "outside-runtime"
    runtime.rename(outside)
    runtime.symlink_to(outside, target_is_directory=True)

    with pytest.raises(CompilerSpecializationError, match="missing or unsafe"):
        manifest.verify_artifacts(tmp_path)


def test_capsule_descriptor_v2_binds_specialization_manifest() -> None:
    legacy = _capsule()
    assert legacy.to_dict()["schema_version"] == 1
    assert CapsuleDescriptor.from_dict(legacy.to_dict()) == legacy

    specialized = _capsule(compiler_specializations_sha256="e" * 64)
    value = specialized.to_dict()
    assert value["schema_version"] == 2
    assert value["compiler_specializations_sha256"] == "e" * 64
    assert CapsuleDescriptor.from_dict(value) == specialized

    with pytest.raises(CapsuleContractError, match="invalid schema"):
        CapsuleDescriptor.from_dict({**legacy.to_dict(), "future": True})
    with pytest.raises(CapsuleContractError, match="SHA-256"):
        _capsule(compiler_specializations_sha256="invalid")


def test_exporter_derives_and_verifies_specialized_capsule_identity(
    tmp_path: Path,
) -> None:
    target = TargetSpec(
        model="Qwen3.5-122B-A10B",
        revision="0123456789abcdef",
        hardware="2x NVIDIA SM100",
        workload="TP2 serving",
        arch="qwen3",
        precision="fp8",
        device_kind="cuda",
        capacity=108,
        max_len=32768,
        served_model_name="qwen35-tp2",
    )
    plan = compile_execution_plan(target, CapabilitySnapshot(device_kind="cuda"))
    config = tmp_path / "config"
    config.mkdir()
    (config / "execution-plan.json").write_bytes(plan.to_json_bytes())
    specialization_manifest = _manifest(tmp_path)
    specialization_path = config / "compiler-specializations.json"
    specialization_path.write_bytes(specialization_manifest.to_json_bytes())
    manifest = {
        "schema_version": 3,
        "name": "qwen35-tp2",
        "bundle_id": "bundle-001",
        "runtime_abi": CURRENT_RUNTIME_ABI.to_dict(),
        "target": {
            "model": target.model,
            "hardware": target.hardware,
            "workload": target.workload,
            "precision": target.precision,
            "served_model_name": target.served_model_name,
        },
        "service": {"capacity": target.capacity, "max_len": target.max_len},
        "source": {"qualification_receipt_sha256": "f" * 64},
        "runtime": {"arch": target.arch},
        "weights": {"mode": "external", "files": []},
    }
    (tmp_path / "manifest.json").write_bytes(canonical_json_bytes(manifest))

    descriptor = _descriptor_from_verified_bundle(tmp_path, manifest)
    assert descriptor.compiler_specializations_sha256 == hashlib.sha256(
        specialization_manifest.to_json_bytes()
    ).hexdigest()
    assert descriptor.to_dict()["schema_version"] == 2

    with pytest.raises(RuntimeContractError, match="requires its manifest"):
        CapsuleLoadSpec(descriptor, plan, "/models/qwen35")
    load_spec = CapsuleLoadSpec(
        descriptor,
        plan,
        "/models/qwen35",
        compiler_specializations=specialization_manifest,
        compiler_artifact_root=str(tmp_path.resolve()),
    )

    cubin = (
        tmp_path
        / "runtime/compiler-specializations/attention/attention.cubin"
    )
    cubin.write_bytes(b"tampered\n")
    host = LocalRuntimeHost(engine_factory=lambda _plan, _model_dir: object())
    with pytest.raises(RuntimeContractError, match="compiler artifact hash differs"):
        host.load(load_spec, DeploymentPolicy())
    with pytest.raises(ExportError, match="compiler artifact hash differs"):
        _descriptor_from_verified_bundle(tmp_path, manifest)

    specialization_value = specialization_manifest.to_dict()
    specialization_value["runtime_abi"] = {
        "name": "enginetailor.runtime",
        "major": 1,
        "minor": CURRENT_RUNTIME_ABI.minor - 1,
    }
    cubin.write_bytes(b"cubin-v1\n")
    specialization_path.write_bytes(
        CompilerSpecializationManifest.from_dict(
            specialization_value
        ).to_json_bytes()
    )
    with pytest.raises(ExportError, match="Runtime ABI differs"):
        _descriptor_from_verified_bundle(tmp_path, manifest)


def test_qualification_snapshots_and_builder_materializes_specializations(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "target-assets"
    manifest = _manifest(source_root)
    source_manifest = tmp_path / "compiler-specializations.json"
    source_manifest.write_bytes(manifest.to_json_bytes())
    qualification = tmp_path / "qualification"
    qualification.mkdir()
    placeholder = tmp_path / "placeholder"
    spec = LoadedSpec(
        path=placeholder,
        data={
            "runtime_abi": CURRENT_RUNTIME_ABI.to_dict(),
            "compiler_specializations": {"sha256": manifest.manifest_sha256},
        },
        digest="a" * 64,
        repo=tmp_path,
        task_base=placeholder,
        task=placeholder,
        task_contract=placeholder,
        result=placeholder,
        receipt=qualification / "receipt.json",
        compiler_specializations=source_manifest,
        compiler_artifact_root=source_root,
    )

    records, binding = _copy_compiler_specializations(spec, qualification)

    assert binding == {
        "manifest_path": (
            "assets/compiler-specializations/config/compiler-specializations.json"
        ),
        "manifest_sha256": manifest.manifest_sha256,
        "artifact_root": "assets/compiler-specializations",
        "specialization_ids": ["qwen35.attention.prefill.16k"],
    }
    assert {record["role"] for record in records} == {
        "compiler-specialization-manifest",
        "compiler-specialization-artifact",
    }

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _copy_runtime_assets(bundle, spec, {"assets": records})
    embedded = CompilerSpecializationManifest.from_json_bytes(
        (bundle / "config/compiler-specializations.json").read_bytes()
    )
    embedded.verify_artifacts(bundle)
    assert embedded == manifest
