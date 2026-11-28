"""Seal and verify an Export-V3 payload as an immutable Engine Capsule."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from enginetailor.artifacts import (
    CapsuleContractError,
    CapsuleDescriptor,
    CompilerSpecializationError,
    CompilerSpecializationManifest,
    ExecutionPlanEnvelope,
    PlanEnvelopeError,
)
from enginetailor.engine_plan import ExecutionPlan, ModelPlanPlugin, PlanError
from enginetailor.runtime.abi import RuntimeABI, RuntimeABIError
from enginetailor.runtime.host import CapsuleLoadSpec

from .common import (
    atomic_directory,
    canonical_json_bytes,
    copy_regular_tree,
    sha256_file,
)
from .contract import ExportError
from .verifier import verify_bundle

_DESCRIPTOR = "capsule.json"
_PAYLOAD = "payload"
_COMPILER_SPECIALIZATIONS = Path("config/compiler-specializations.json")


def _descriptor_from_verified_bundle(
    bundle: Path,
    manifest: dict[str, Any],
) -> CapsuleDescriptor:
    if manifest.get("schema_version") != 3:
        raise ExportError("Engine Capsules require an Export-V3 payload")
    try:
        runtime_abi = RuntimeABI.from_dict(manifest["runtime_abi"])
        plan = ExecutionPlanEnvelope.from_json_bytes(
            (bundle / "config" / "execution-plan.json").read_bytes()
        )
    except (KeyError, OSError, RuntimeABIError, PlanEnvelopeError) as exc:
        raise ExportError(f"cannot derive Capsule contract: {exc}") from exc

    target = manifest["target"]
    service = manifest["service"]
    source = manifest["source"]
    weight_contract_hash = hashlib.sha256(
        canonical_json_bytes(manifest["weights"])
    ).hexdigest()
    plan_target = plan.target
    target_bindings = {
        "model": plan_target.model,
        "hardware": plan_target.hardware,
        "workload": plan_target.workload,
        "precision": plan_target.precision,
        "served_model_name": plan_target.served_model_name,
    }
    mismatches = sorted(
        name for name, value in target_bindings.items() if target.get(name) != value
    )
    if (
        service.get("capacity") != plan_target.capacity
        or service.get("max_len") != plan_target.max_len
    ):
        mismatches.append("service_shape")
    if manifest.get("runtime", {}).get("arch") != plan_target.arch:
        mismatches.append("arch")
    if mismatches:
        raise ExportError(
            "Capsule manifest differs from its execution-plan envelope at: "
            + ", ".join(mismatches)
        )
    revision = plan_target.revision or f"weights-sha256:{weight_contract_hash}"
    specialization_path = bundle / _COMPILER_SPECIALIZATIONS
    specialization_hash: str | None = None
    if specialization_path.exists():
        try:
            specialization_manifest = CompilerSpecializationManifest.from_json_bytes(
                specialization_path.read_bytes()
            )
            specialization_manifest.verify_artifacts(bundle)
        except (OSError, CompilerSpecializationError) as exc:
            raise ExportError(f"invalid compiler-specialization manifest: {exc}") from exc
        if specialization_manifest.runtime_abi != runtime_abi:
            raise ExportError(
                "compiler-specialization Runtime ABI differs from the Capsule"
            )
        specialization_hash = sha256_file(specialization_path)
    identity_input = {
        "kind": "enginetailor.engine-capsule-identity",
        "bundle_id": manifest["bundle_id"],
        "manifest_sha256": sha256_file(bundle / "manifest.json"),
        "plan_hash": plan.plan_hash,
        "runtime_abi": runtime_abi.to_dict(),
        "target": plan_target.to_dict(),
    }
    if specialization_hash is not None:
        identity_input["compiler_specializations_sha256"] = specialization_hash
    identity_hash = hashlib.sha256(canonical_json_bytes(identity_input)).hexdigest()
    return CapsuleDescriptor(
        capsule_id=f"{manifest['name']}@{identity_hash}",
        bundle_id=manifest["bundle_id"],
        manifest_sha256=identity_input["manifest_sha256"],
        qualification_receipt_sha256=source["qualification_receipt_sha256"],
        plan_hash=plan.plan_hash,
        runtime_abi=runtime_abi,
        model=target["model"],
        revision=revision,
        hardware=target["hardware"],
        workload=target["workload"],
        precision=target["precision"],
        arch=manifest["runtime"]["arch"],
        capacity=service["capacity"],
        max_len=service["max_len"],
        compiler_specializations_sha256=specialization_hash,
    )


def verify_capsule(capsule: str | Path) -> CapsuleDescriptor:
    """Verify the wrapper, payload, ABI, and derived semantic identity."""
    candidate = Path(capsule).expanduser()
    if candidate.is_symlink():
        raise ExportError(f"Capsule directory does not exist or is unsafe: {candidate}")
    root = candidate.resolve()
    if not root.is_dir():
        raise ExportError(f"Capsule directory does not exist or is unsafe: {root}")
    entries = {path.name for path in root.iterdir()}
    if entries != {_DESCRIPTOR, _PAYLOAD}:
        raise ExportError("Capsule root must contain only capsule.json and payload/")
    descriptor_path = root / _DESCRIPTOR
    payload = root / _PAYLOAD
    if descriptor_path.is_symlink() or payload.is_symlink():
        raise ExportError("Capsule root contains a symlink")
    try:
        raw = descriptor_path.read_bytes()
        value = json.loads(raw)
        descriptor = CapsuleDescriptor.from_dict(value)
    except (OSError, UnicodeError, json.JSONDecodeError, CapsuleContractError) as exc:
        raise ExportError(f"invalid Capsule descriptor: {exc}") from exc
    if raw != canonical_json_bytes(value):
        raise ExportError("Capsule descriptor is not canonical JSON")
    manifest = verify_bundle(payload)
    expected = _descriptor_from_verified_bundle(payload, manifest)
    if descriptor != expected:
        raise ExportError("Capsule descriptor differs from its verified payload")
    return descriptor


def seal_bundle(bundle: str | Path, output: str | Path) -> Path:
    """Wrap one verified Export-V3 bundle without mutating the source payload."""
    source = Path(bundle).expanduser().resolve()
    manifest = verify_bundle(source)
    descriptor = _descriptor_from_verified_bundle(source, manifest)
    destination = Path(output).expanduser().resolve()
    with atomic_directory(destination) as staging:
        payload = staging / _PAYLOAD
        payload.mkdir()
        copy_regular_tree(source, payload)
        (staging / _DESCRIPTOR).write_bytes(
            canonical_json_bytes(descriptor.to_dict())
        )
        verify_capsule(staging)
    return destination


def resolve_capsule(
    capsule: str | Path,
    *,
    model_dir: str | Path,
    model_plan_plugin: ModelPlanPlugin | None = None,
) -> CapsuleLoadSpec:
    """Verify a local Capsule and resolve it into the Runtime Host load contract."""
    candidate = Path(capsule).expanduser()
    descriptor = verify_capsule(candidate)
    root = candidate.resolve()
    plan_path = root / _PAYLOAD / "config" / "execution-plan.json"
    try:
        plan = ExecutionPlan.from_json_bytes(
            plan_path.read_bytes(),
            model_plan_plugin=model_plan_plugin,
        )
    except (OSError, PlanError) as exc:
        raise ExportError(f"cannot resolve Capsule execution plan: {exc}") from exc
    specialization_manifest = None
    if descriptor.compiler_specializations_sha256 is not None:
        specialization_path = root / _PAYLOAD / _COMPILER_SPECIALIZATIONS
        try:
            specialization_manifest = (
                CompilerSpecializationManifest.from_json_bytes(
                    specialization_path.read_bytes()
                )
            )
        except (OSError, CompilerSpecializationError) as exc:
            raise ExportError(
                f"cannot resolve compiler-specialization manifest: {exc}"
            ) from exc
    return CapsuleLoadSpec(
        descriptor=descriptor,
        execution_plan=plan,
        model_dir=str(Path(model_dir).expanduser().resolve()),
        compiler_specializations=specialization_manifest,
        compiler_artifact_root=(
            str((root / _PAYLOAD).resolve())
            if specialization_manifest is not None
            else None
        ),
    )
