"""Versioned export specification and deterministic TOML rendering."""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib

from enginetailor.artifacts import (
    CompilerSpecializationError,
    CompilerSpecializationManifest,
    ExecutionPlanEnvelope,
    PlanEnvelopeError,
)
from enginetailor.artifacts.plugin_package import (
    PluginPackageError,
    SignedPluginPackageManifest,
    verify_plugin_package_manifest,
)
from enginetailor.engine_plan import (
    RUNTIME_OPTION_NAMES,
    ExecutionPlan,
    PlanError,
)
from enginetailor.runtime.abi import RuntimeABI, RuntimeABIError

from .common import canonical_json_bytes, sha256_file
from .profiles import profile

SPEC_VERSION = 1
SUPPORTED_SPEC_VERSIONS = frozenset({1, 2, 3})
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_COMMIT_RE = re.compile(r"[0-9a-f]{40,64}\Z")
_ENV_RE = re.compile(r"ENGINETAILOR_[A-Z0-9_]+\Z")
_SECRET_PARTS = ("TOKEN", "PASSWORD", "SECRET", "API_KEY")


class ExportError(ValueError):
    """The requested artifact cannot be built without weakening its contract."""


@dataclass(frozen=True)
class LoadedSpec:
    path: Path
    data: dict[str, Any]
    digest: str
    repo: Path
    task_base: Path
    task: Path
    task_contract: Path
    result: Path
    receipt: Path
    execution_plan: Path | None = None
    compiler_specializations: Path | None = None
    compiler_artifact_root: Path | None = None
    provider_plugin: Path | None = None
    provider_plugin_statement: Path | None = None
    provider_plugin_trusted_key: Path | None = None


def portable_contract(data: dict[str, Any]) -> dict[str, Any]:
    """Return the path-free semantic contract embedded in an artifact.

    Repository, archive, and receipt locations are build inputs.  Their hashes
    and the selected Git commit are release semantics; local checkout paths are
    not.
    """
    source = data["source"]
    evidence = data["evidence"]
    contract = {
        "schema_version": data["schema_version"],
        "name": data["name"],
        "profile": data["profile"],
        "source": {
            "commit": source["commit"],
            "main_ref": source["main_ref"],
        },
        "evidence": {
            "task_base_sha256": evidence["task_base_sha256"],
            "task_sha256": evidence["task_sha256"],
            "task_contract_sha256": evidence["task_contract_sha256"],
            "result_sha256": evidence["result_sha256"],
        },
        "target": data["target"],
        "service": data["service"],
        "runtime": data["runtime"],
        "weights": data["weights"],
    }
    if data["schema_version"] in {2, 3}:
        execution_plan = data["execution_plan"]
        contract["execution_plan"] = {
            "sha256": execution_plan["sha256"],
            "plan_hash": execution_plan["plan_hash"],
        }
    if data["schema_version"] == 3:
        contract["runtime_abi"] = data["runtime_abi"]
        if "compiler_specializations" in data:
            contract["compiler_specializations"] = {
                "sha256": data["compiler_specializations"]["sha256"]
            }
        if "provider_plugin" in data:
            plugin = data["provider_plugin"]
            contract["provider_plugin"] = {
                name: plugin[name]
                for name in (
                    "sha256",
                    "statement_sha256",
                    "trusted_key_sha256",
                    "key_id",
                    "distribution",
                    "version",
                    "module",
                    "model_plan_attribute",
                    "engine_provider_attribute",
                )
            }
    return contract


def _table(
    mapping: dict[str, Any],
    key: str,
    *,
    allowed: set[str],
) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise ExportError(f"[{key}] table is required")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ExportError(f"[{key}] has unknown fields: {', '.join(unknown)}")
    return value


def _string(mapping: dict[str, Any], key: str, label: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ExportError(f"{label} must be a non-empty string")
    return value.strip()


def _positive_int(mapping: dict[str, Any], key: str, label: str) -> int:
    value = mapping.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ExportError(f"{label} must be an integer >= 1")
    return value


def _resolve_from_spec(spec_path: Path, value: str, label: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = spec_path.parent / path
    try:
        return path.resolve(strict=False)
    except OSError as exc:
        raise ExportError(f"cannot resolve {label}: {exc}") from exc


def _verify_evidence_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise ExportError(f"{label} is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ExportError(
            f"{label} changed after spec creation: "
            f"expected {expected[:12]}, got {actual[:12]}"
        )


def _read_execution_plan(
    path: Path,
    *,
    expected_sha256: str,
    expected_plan_hash: str,
    external: bool = False,
) -> Any:
    if not path.is_file():
        raise ExportError(f"execution plan is missing: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ExportError(
            "execution plan changed after spec creation: "
            f"expected {expected_sha256[:12]}, got {actual_sha256[:12]}"
        )
    try:
        parser = (
            ExecutionPlanEnvelope.from_json_bytes
            if external
            else ExecutionPlan.from_json_bytes
        )
        plan = parser(path.read_bytes())
    except (OSError, PlanError, PlanEnvelopeError) as exc:
        raise ExportError(f"invalid execution plan {path}: {exc}") from exc
    if plan.plan_hash != expected_plan_hash:
        raise ExportError(
            "execution-plan hash differs from the export spec: "
            f"expected {expected_plan_hash}, got {plan.plan_hash}"
        )
    return plan


def load_execution_plan(spec: LoadedSpec, *, semantic: bool = False) -> Any | None:
    """Load and re-verify the canonical plan bound to a V2/V3 spec."""
    if spec.execution_plan is None:
        return None
    binding = spec.data.get("execution_plan")
    if not isinstance(binding, dict):
        raise ExportError("plan-bound LoadedSpec has no execution-plan binding")
    return _read_execution_plan(
        spec.execution_plan,
        expected_sha256=binding["sha256"],
        expected_plan_hash=binding["plan_hash"],
        external=(
            profile(spec.data["profile"]).execution_mode == "engine-provider"
            and not semantic
        ),
    )


def _validate_execution_plan_binding(
    plan: Any,
    *,
    selected_profile: Any,
    target: dict[str, Any],
    service: dict[str, Any],
    runtime_environment: dict[str, str],
) -> None:
    if (
        selected_profile.execution_mode == "local-engine"
        and selected_profile.arch != plan.target.arch
    ):
        raise ExportError(
            "execution plan arch differs from the selected runtime profile"
        )
    expected_target = {
        "model": target["model"],
        "hardware": target["hardware"],
        "workload": target["workload"],
        "precision": target["precision"],
        "served_model_name": target["served_model_name"],
        "capacity": service["capacity"],
        "max_len": service["max_len"],
    }
    actual_target = {
        "model": plan.target.model,
        "hardware": plan.target.hardware,
        "workload": plan.target.workload,
        "precision": plan.target.precision,
        "served_model_name": plan.target.served_model_name,
        "capacity": plan.target.capacity,
        "max_len": plan.target.max_len,
    }
    target_mismatches = [
        name
        for name, expected in expected_target.items()
        if actual_target[name] != expected
    ]
    if target_mismatches:
        raise ExportError(
            "execution plan disagrees with export target/service/profile at: "
            + ", ".join(target_mismatches)
        )
    if plan.target.device_kind != "cuda":
        raise ExportError("plan-bound export requires a CUDA execution plan")

    if selected_profile.execution_mode == "engine-provider":
        if plan.provider.name == "local":
            raise ExportError("engine-provider export requires a non-local provider")
        return

    attributes = dict(plan.capabilities.attributes)
    expected_attributes = {
        "device_name": target["gpu_name"],
        "compute_capability": target["compute_capability"],
        "cuda_runtime": target["cuda_version"],
    }
    capability_mismatches = [
        name
        for name, expected in expected_attributes.items()
        if attributes.get(name) != expected
    ]
    if capability_mismatches:
        raise ExportError(
            "execution-plan capability snapshot disagrees with export target at: "
            + ", ".join(capability_mismatches)
        )

    plan_environment = plan.model.options.to_dict()
    if runtime_environment != plan_environment:
        changed = sorted(
            name
            for name in set(runtime_environment) | set(plan_environment)
            if runtime_environment.get(name) != plan_environment.get(name)
        )
        raise ExportError(
            "runtime.environment must exactly match execution-plan legacy options: "
            + ", ".join(changed)
        )

    # Schema V2 is asset-complete: local developer paths and prebuilt native
    # libraries are not portable merely because their selector was hashed.
    # Keep these variants in the research substrate, but fail closed until a
    # qualification profile materializes their exact bytes into the bundle.
    external_path_selectors = {
        "ENGINETAILOR_KVSTORE_NATIVE_SO",
        "ENGINETAILOR_QKNORM_NATIVE_SO",
        "ENGINETAILOR_RMSNORM_NATIVE_A_SO",
        "ENGINETAILOR_ROPE_STORE_NATIVE_SO",
        "ENGINETAILOR_SGL_JIT_AOT_SO",
        "ENGINETAILOR_SGL_JIT_ROOT",
        "ENGINETAILOR_SWIGLU_NATIVE_SO",
    }
    external_paths = sorted(external_path_selectors & set(plan_environment))
    if external_paths:
        raise ExportError(
            "execution plan selects external runtime paths that are not "
            "materialized by the plan-bound exporter: " + ", ".join(external_paths)
        )
    unmaterialized_switches = {
        "ENGINETAILOR_KVSTORE_NATIVE",
        "ENGINETAILOR_QKNORM_NATIVE",
        "ENGINETAILOR_RMSNORM_NATIVE_A",
        "ENGINETAILOR_RMSNORM_NATIVE_B",
        "ENGINETAILOR_ROPE_STORE_NATIVE",
        "ENGINETAILOR_SGL_JIT_AOT",
    }
    enabled_unmaterialized = sorted(
        name
        for name in unmaterialized_switches
        if plan.model.options.enabled(name, False)
    )
    if (
        getattr(plan.model, "mlp_backend", None) == "native-swiglu"
        or getattr(plan.model, "prefill_mlp_backend", None) == "native-swiglu"
    ):
        enabled_unmaterialized.append("ENGINETAILOR_*_MLP_BACKEND=native-swiglu")
    if enabled_unmaterialized:
        raise ExportError(
            "execution plan selects native/AOT assets that are not materialized "
            "by the plan-bound exporter: " + ", ".join(enabled_unmaterialized)
        )


def load_spec(path: str | Path, *, require_receipt: bool = False) -> LoadedSpec:
    spec_path = Path(path).expanduser().resolve()
    if not spec_path.is_file():
        raise ExportError(f"export spec does not exist: {spec_path}")
    try:
        raw = tomllib.loads(spec_path.read_text())
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ExportError(f"cannot parse export spec {spec_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ExportError("export spec must be a TOML table")

    schema_version = raw.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version not in SUPPORTED_SPEC_VERSIONS
    ):
        raise ExportError(
            f"unsupported export schema {schema_version!r}; expected 1, 2, or 3"
        )
    allowed_top = {
        "schema_version",
        "name",
        "profile",
        "source",
        "evidence",
        "target",
        "service",
        "runtime",
        "weights",
        "qualification",
    }
    if schema_version in {2, 3}:
        allowed_top.add("execution_plan")
    if schema_version == 3:
        allowed_top.update(
            {"runtime_abi", "compiler_specializations", "provider_plugin"}
        )
    unknown_top = sorted(set(raw) - allowed_top)
    if unknown_top:
        raise ExportError(f"unknown top-level fields: {', '.join(unknown_top)}")
    name = _string(raw, "name", "name")
    if not _NAME_RE.fullmatch(name):
        raise ExportError(f"invalid bundle name: {name!r}")
    profile_name = _string(raw, "profile", "profile")
    try:
        selected_profile = profile(profile_name)
    except ValueError as exc:
        raise ExportError(str(exc)) from exc

    source = _table(
        raw,
        "source",
        allowed={"repo", "commit", "main_ref"},
    )
    repo_text = _string(source, "repo", "source.repo")
    commit = _string(source, "commit", "source.commit").lower()
    main_ref = _string(source, "main_ref", "source.main_ref")
    if not _COMMIT_RE.fullmatch(commit):
        raise ExportError("source.commit must be one full hexadecimal commit id")
    if main_ref != "main":
        raise ExportError(
            f"schema v{schema_version} fixes source.main_ref to the "
            "owner-controlled local main"
        )

    evidence = _table(
        raw,
        "evidence",
        allowed={
            "task_base",
            "task_base_sha256",
            "task",
            "task_sha256",
            "task_contract",
            "task_contract_sha256",
            "result",
            "result_sha256",
        },
    )
    task_base_text = _string(evidence, "task_base", "evidence.task_base")
    task_base_hash = _string(evidence, "task_base_sha256", "evidence.task_base_sha256")
    task_text = _string(evidence, "task", "evidence.task")
    task_hash = _string(evidence, "task_sha256", "evidence.task_sha256")
    contract_text = _string(evidence, "task_contract", "evidence.task_contract")
    contract_hash = _string(
        evidence, "task_contract_sha256", "evidence.task_contract_sha256"
    )
    result_text = _string(evidence, "result", "evidence.result")
    result_hash = _string(evidence, "result_sha256", "evidence.result_sha256")
    for label, digest in (
        ("evidence.task_base_sha256", task_base_hash),
        ("evidence.task_sha256", task_hash),
        ("evidence.task_contract_sha256", contract_hash),
        ("evidence.result_sha256", result_hash),
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ExportError(f"{label} must be a SHA-256 digest")

    target = _table(
        raw,
        "target",
        allowed={
            "model",
            "hardware",
            "workload",
            "precision",
            "served_model_name",
            "gpu_name",
            "compute_capability",
            "cuda_version",
        },
    )
    for key in (
        "model",
        "hardware",
        "workload",
        "precision",
        "served_model_name",
        "gpu_name",
        "compute_capability",
        "cuda_version",
    ):
        _string(target, key, f"target.{key}")
    if not re.fullmatch(r"\d+\.\d+", target["compute_capability"]):
        raise ExportError("target.compute_capability must look like 10.0")
    if not re.fullmatch(r"\d+(?:\.\d+){1,2}", target["cuda_version"]):
        raise ExportError("target.cuda_version must look like 13.0")

    service = _table(
        raw,
        "service",
        allowed={"host", "port", "capacity", "max_len"},
    )
    _string(service, "host", "service.host")
    port = _positive_int(service, "port", "service.port")
    if port > 65535:
        raise ExportError("service.port must be <= 65535")
    _positive_int(service, "capacity", "service.capacity")
    _positive_int(service, "max_len", "service.max_len")

    runtime = _table(
        raw,
        "runtime",
        allowed={"jit_policy", "environment"},
    )
    jit_policy = _string(runtime, "jit_policy", "runtime.jit_policy")
    if jit_policy != "runtime":
        raise ExportError(
            "schema v1 supports jit_policy=runtime only; materialized JIT "
            "requires a future asset-complete exporter"
        )
    environment = runtime.get("environment", {})
    if not isinstance(environment, dict):
        raise ExportError("[runtime.environment] must be a TOML table")
    normalized_environment: dict[str, str] = {}
    for key, value in sorted(environment.items()):
        if schema_version == 1:
            if not isinstance(key, str) or not _ENV_RE.fullmatch(key):
                raise ExportError(
                    f"runtime.environment key must be an ENGINETAILOR_* name: {key!r}"
                )
        elif not isinstance(key, str) or key not in RUNTIME_OPTION_NAMES:
            raise ExportError(
                f"schema-v{schema_version} runtime.environment key is not in the "
                f"execution-plan allowlist: {key!r}"
            )
        if key in ("ENGINETAILOR_MODEL_DIR", "ENGINETAILOR_MODEL_REPO"):
            raise ExportError(
                f"{key} is a deployment input, not a frozen backend setting"
            )
        if any(part in key for part in _SECRET_PARTS):
            raise ExportError(f"secrets must not be stored in the export spec: {key}")
        if not isinstance(value, str):
            raise ExportError(f"runtime.environment.{key} must be a string")
        if key == "ENGINETAILOR_BP_SRC_SWIGLU" and value not in {"0", "1"}:
            raise ExportError(
                "runtime.environment.ENGINETAILOR_BP_SRC_SWIGLU must be literal '0' or '1'"
            )
        normalized_environment[key] = value
    runtime["environment"] = normalized_environment

    runtime_abi: RuntimeABI | None = None
    if schema_version == 3:
        runtime_abi_value = _table(
            raw,
            "runtime_abi",
            allowed={"name", "major", "minor"},
        )
        try:
            runtime_abi = RuntimeABI.from_dict(runtime_abi_value)
        except RuntimeABIError as exc:
            raise ExportError(f"invalid runtime ABI: {exc}") from exc

    compiler_manifest_text: str | None = None
    compiler_manifest_sha256: str | None = None
    compiler_artifact_root_text: str | None = None
    if "compiler_specializations" in raw:
        if schema_version != 3 or runtime_abi is None:
            raise ExportError(
                "compiler specializations require a Runtime-ABI-bound V3 export"
            )
        compiler_binding = _table(
            raw,
            "compiler_specializations",
            allowed={"manifest", "sha256", "artifact_root"},
        )
        compiler_manifest_text = _string(
            compiler_binding,
            "manifest",
            "compiler_specializations.manifest",
        )
        compiler_manifest_sha256 = _string(
            compiler_binding,
            "sha256",
            "compiler_specializations.sha256",
        )
        compiler_artifact_root_text = _string(
            compiler_binding,
            "artifact_root",
            "compiler_specializations.artifact_root",
        )
        if not re.fullmatch(r"[0-9a-f]{64}", compiler_manifest_sha256):
            raise ExportError(
                "compiler_specializations.sha256 must be a SHA-256 digest"
            )

    provider_plugin_text: str | None = None
    provider_statement_text: str | None = None
    provider_trusted_key_text: str | None = None
    provider_plugin_data: dict[str, str] | None = None
    if "provider_plugin" in raw:
        if schema_version != 3 or runtime_abi is None:
            raise ExportError("provider plugins require a Runtime-ABI-bound V3 export")
        binding = _table(
            raw,
            "provider_plugin",
            allowed={
                "wheel",
                "sha256",
                "statement",
                "statement_sha256",
                "trusted_key",
                "trusted_key_sha256",
                "key_id",
                "distribution",
                "version",
                "module",
                "model_plan_attribute",
                "engine_provider_attribute",
            },
        )
        provider_plugin_text = _string(binding, "wheel", "provider_plugin.wheel")
        provider_statement_text = _string(
            binding, "statement", "provider_plugin.statement"
        )
        provider_trusted_key_text = _string(
            binding, "trusted_key", "provider_plugin.trusted_key"
        )
        provider_plugin_data = {
            name: _string(binding, name, f"provider_plugin.{name}")
            for name in (
                "sha256",
                "statement_sha256",
                "trusted_key_sha256",
                "key_id",
                "distribution",
                "version",
                "module",
                "model_plan_attribute",
                "engine_provider_attribute",
            )
        }
        for digest_name in (
            "sha256",
            "statement_sha256",
            "trusted_key_sha256",
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", provider_plugin_data[digest_name]):
                raise ExportError(
                    f"provider_plugin.{digest_name} must be a SHA-256 digest"
                )
        for name in (
            "module",
            "model_plan_attribute",
            "engine_provider_attribute",
        ):
            if not provider_plugin_data[name].isidentifier():
                raise ExportError(f"provider_plugin.{name} must be an identifier")

    weights = _table(
        raw,
        "weights",
        allowed={"mode", "mount"},
    )
    if _string(weights, "mode", "weights.mode") != "external":
        raise ExportError("schema v1 supports external weights only")
    mount = Path(_string(weights, "mount", "weights.mount"))
    if not mount.is_absolute() or ".." in mount.parts:
        raise ExportError("weights.mount must be an absolute deployment path")

    qualification = _table(
        raw,
        "qualification",
        allowed={"receipt"},
    )
    receipt_text = _string(qualification, "receipt", "qualification.receipt")

    execution_plan_text: str | None = None
    execution_plan_sha256: str | None = None
    execution_plan_hash: str | None = None
    if schema_version in {2, 3}:
        execution_plan_binding = _table(
            raw,
            "execution_plan",
            allowed={"path", "sha256", "plan_hash"},
        )
        execution_plan_text = _string(
            execution_plan_binding,
            "path",
            "execution_plan.path",
        )
        execution_plan_sha256 = _string(
            execution_plan_binding,
            "sha256",
            "execution_plan.sha256",
        )
        execution_plan_hash = _string(
            execution_plan_binding,
            "plan_hash",
            "execution_plan.plan_hash",
        )
        for label, digest in (
            ("execution_plan.sha256", execution_plan_sha256),
            ("execution_plan.plan_hash", execution_plan_hash),
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ExportError(f"{label} must be a SHA-256 digest")

    repo = _resolve_from_spec(spec_path, repo_text, "source.repo")
    task_base = _resolve_from_spec(spec_path, task_base_text, "evidence.task_base")
    task = _resolve_from_spec(spec_path, task_text, "evidence.task")
    task_contract = _resolve_from_spec(
        spec_path, contract_text, "evidence.task_contract"
    )
    result = _resolve_from_spec(spec_path, result_text, "evidence.result")
    receipt = _resolve_from_spec(spec_path, receipt_text, "qualification.receipt")
    execution_plan_path = (
        _resolve_from_spec(
            spec_path,
            execution_plan_text,
            "execution_plan.path",
        )
        if execution_plan_text is not None
        else None
    )
    compiler_manifest_path = (
        _resolve_from_spec(
            spec_path,
            compiler_manifest_text,
            "compiler-specialization manifest",
        )
        if compiler_manifest_text is not None
        else None
    )
    compiler_artifact_root = (
        _resolve_from_spec(
            spec_path,
            compiler_artifact_root_text,
            "compiler-specialization artifact root",
        )
        if compiler_artifact_root_text is not None
        else None
    )
    provider_plugin_path = (
        _resolve_from_spec(spec_path, provider_plugin_text, "provider plugin wheel")
        if provider_plugin_text is not None
        else None
    )
    provider_statement_path = (
        _resolve_from_spec(
            spec_path,
            provider_statement_text,
            "signed provider plugin statement",
        )
        if provider_statement_text is not None
        else None
    )
    provider_trusted_key_path = (
        _resolve_from_spec(
            spec_path,
            provider_trusted_key_text,
            "provider plugin trusted key",
        )
        if provider_trusted_key_text is not None
        else None
    )
    if not (repo / ".git").exists():
        # Linked worktrees use a .git file; normal repositories use a directory.
        raise ExportError(f"source.repo is not a Git worktree: {repo}")
    _verify_evidence_hash(task_base, task_base_hash, "task base evidence")
    _verify_evidence_hash(task, task_hash, "TASK evidence")
    _verify_evidence_hash(task_contract, contract_hash, "task contract evidence")
    _verify_evidence_hash(result, result_hash, "RESULT evidence")
    if execution_plan_path is not None:
        assert execution_plan_sha256 is not None
        assert execution_plan_hash is not None
        execution_plan = _read_execution_plan(
            execution_plan_path,
            expected_sha256=execution_plan_sha256,
            expected_plan_hash=execution_plan_hash,
            external=(selected_profile.execution_mode == "engine-provider"),
        )
        _validate_execution_plan_binding(
            execution_plan,
            selected_profile=selected_profile,
            target=target,
            service=service,
            runtime_environment=normalized_environment,
        )
        if selected_profile.execution_mode == "engine-provider":
            try:
                envelope_value = json.loads(execution_plan_path.read_bytes())
                compatibility_environment = envelope_value["compatibility"][
                    "runtime_environment"
                ]
                capability_attributes = dict(
                    envelope_value["capability_snapshot"]["attributes"]
                )
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ExportError(
                    f"external execution-plan shared envelope is invalid: {exc}"
                ) from exc
            if compatibility_environment != normalized_environment:
                raise ExportError(
                    "external execution-plan legacy environment differs from export runtime"
                )
            expected_capabilities = {
                "device_name": target["gpu_name"],
                "compute_capability": target["compute_capability"],
                "cuda_runtime": target["cuda_version"],
            }
            drift = sorted(
                name
                for name, expected in expected_capabilities.items()
                if capability_attributes.get(name) != expected
            )
            if drift:
                raise ExportError(
                    "external execution-plan capabilities differ from export target at: "
                    + ", ".join(drift)
                )
    if compiler_manifest_path is not None:
        assert compiler_manifest_sha256 is not None
        assert compiler_artifact_root is not None
        _verify_evidence_hash(
            compiler_manifest_path,
            compiler_manifest_sha256,
            "compiler-specialization manifest",
        )
        try:
            compiler_manifest = CompilerSpecializationManifest.from_json_bytes(
                compiler_manifest_path.read_bytes()
            )
            compiler_manifest.verify_artifacts(compiler_artifact_root)
        except (OSError, CompilerSpecializationError) as exc:
            raise ExportError(f"invalid compiler-specialization input: {exc}") from exc
        if compiler_manifest.runtime_abi != runtime_abi:
            raise ExportError(
                "compiler-specialization Runtime ABI differs from the export spec"
            )
        artifact_prefix = Path("runtime/compiler-specializations")
        invalid_paths = sorted(
            artifact.path
            for specialization in compiler_manifest.specializations
            for artifact in specialization.artifacts
            if artifact_prefix not in Path(artifact.path).parents
        )
        if invalid_paths:
            raise ExportError(
                "compiler-specialization artifacts must be under "
                "runtime/compiler-specializations/: " + ", ".join(invalid_paths)
            )
    if selected_profile.execution_mode == "engine-provider":
        if provider_plugin_path is None or provider_plugin_data is None:
            raise ExportError(
                "engine-provider profiles require a bound provider_plugin wheel"
            )
    elif provider_plugin_path is not None:
        raise ExportError("local-engine profiles cannot bind a provider plugin")
    if provider_plugin_path is not None:
        assert provider_plugin_data is not None
        if provider_statement_path is None or provider_trusted_key_path is None:
            raise ExportError(
                "provider plugin requires a signed statement and trusted key"
            )
        _verify_evidence_hash(
            provider_plugin_path,
            provider_plugin_data["sha256"],
            "provider plugin wheel",
        )
        if provider_plugin_path.suffix != ".whl":
            raise ExportError("provider_plugin.wheel must be a .whl file")
        try:
            with zipfile.ZipFile(provider_plugin_path) as archive:
                metadata_names = [
                    name
                    for name in archive.namelist()
                    if name.endswith(".dist-info/METADATA")
                ]
                bootstrap = (
                    provider_plugin_data["module"] + "/__init__.py"
                )
                if len(metadata_names) != 1 or bootstrap not in archive.namelist():
                    raise ExportError(
                        "provider plugin wheel lacks one metadata record or bootstrap"
                    )
                metadata = archive.read(metadata_names[0]).decode("utf-8")
        except (OSError, UnicodeError, zipfile.BadZipFile) as exc:
            raise ExportError(f"provider plugin wheel is invalid: {exc}") from exc
        fields = {}
        for line in metadata.splitlines():
            key, separator, value = line.partition(":")
            if separator and key in {"Name", "Version"}:
                fields[key] = value.strip()
        if (
            fields.get("Name") != provider_plugin_data["distribution"]
            or fields.get("Version") != provider_plugin_data["version"]
        ):
            raise ExportError(
                "provider plugin wheel metadata differs from the export spec"
            )
        _verify_evidence_hash(
            provider_statement_path,
            provider_plugin_data["statement_sha256"],
            "signed provider plugin statement",
        )
        _verify_evidence_hash(
            provider_trusted_key_path,
            provider_plugin_data["trusted_key_sha256"],
            "provider plugin trusted key",
        )
        try:
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PublicKey,
            )

            signed_plugin = SignedPluginPackageManifest.from_json_bytes(
                provider_statement_path.read_bytes()
            )
            public_key = serialization.load_pem_public_key(
                provider_trusted_key_path.read_bytes()
            )
            if not isinstance(public_key, Ed25519PublicKey):
                raise ExportError("provider plugin trusted key is not Ed25519")
            manifest = verify_plugin_package_manifest(
                signed_plugin,
                {provider_plugin_data["key_id"]: public_key},
            )
            manifest.dependency_lock.verify(provider_plugin_path.parent)
        except ExportError:
            raise
        except (OSError, TypeError, ValueError, PluginPackageError) as exc:
            raise ExportError(
                f"signed provider plugin admission failed: {exc}"
            ) from exc
        entrypoints = {
            item.kind: (item.module, item.attribute)
            for item in manifest.entrypoints
        }
        expected_entrypoints = {
            "model_plan": (
                provider_plugin_data["module"],
                provider_plugin_data["model_plan_attribute"],
            ),
            "engine_provider": (
                provider_plugin_data["module"],
                provider_plugin_data["engine_provider_attribute"],
            ),
        }
        if (
            signed_plugin.key_id != provider_plugin_data["key_id"]
            or manifest.distribution != provider_plugin_data["distribution"]
            or manifest.version != provider_plugin_data["version"]
            or manifest.wheel.filename != provider_plugin_path.name
            or manifest.wheel.sha256 != provider_plugin_data["sha256"]
            or entrypoints != expected_entrypoints
        ):
            raise ExportError(
                "signed provider plugin semantics differ from the export spec"
            )
    if require_receipt and not receipt.is_file():
        raise ExportError(
            f"release qualification receipt is missing: {receipt}; "
            "run `python -m orchestrate.export_engine qualify --spec ...`"
        )

    # Normalize values that downstream code relies on.  Local absolute paths
    # stay in LoadedSpec and never enter the distributable manifest.
    normalized = dict(raw)
    normalized["name"] = name
    normalized["profile"] = selected_profile.name
    normalized["source"] = {
        "repo": repo_text,
        "commit": commit,
        "main_ref": main_ref,
    }
    normalized["runtime"] = {
        "jit_policy": jit_policy,
        "environment": normalized_environment,
    }
    if runtime_abi is not None:
        normalized["runtime_abi"] = runtime_abi.to_dict()
    if execution_plan_text is not None:
        normalized["execution_plan"] = {
            "path": execution_plan_text,
            "sha256": execution_plan_sha256,
            "plan_hash": execution_plan_hash,
        }
    if compiler_manifest_text is not None:
        normalized["compiler_specializations"] = {
            "manifest": compiler_manifest_text,
            "sha256": compiler_manifest_sha256,
            "artifact_root": compiler_artifact_root_text,
        }
    if provider_plugin_text is not None:
        assert provider_plugin_data is not None
        normalized["provider_plugin"] = {
            "wheel": provider_plugin_text,
            "statement": provider_statement_text,
            "trusted_key": provider_trusted_key_text,
            **provider_plugin_data,
        }
    digest = hashlib.sha256(
        canonical_json_bytes(portable_contract(normalized))
    ).hexdigest()
    return LoadedSpec(
        path=spec_path,
        data=normalized,
        digest=digest,
        repo=repo,
        task_base=task_base,
        task=task,
        task_contract=task_contract,
        result=result,
        receipt=receipt,
        execution_plan=execution_plan_path,
        compiler_specializations=compiler_manifest_path,
        compiler_artifact_root=compiler_artifact_root,
        provider_plugin=provider_plugin_path,
        provider_plugin_statement=provider_statement_path,
        provider_plugin_trusted_key=provider_trusted_key_path,
    )


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _relative_path(path: Path, *, from_directory: Path) -> str:
    return Path(os.path.relpath(path, from_directory)).as_posix()


def render_spec(
    *,
    output: Path,
    name: str,
    profile_name: str,
    repo: Path,
    commit: str,
    main_ref: str,
    task_base: Path,
    task: Path,
    task_contract: Path,
    result: Path,
    model: str,
    hardware: str,
    workload: str,
    precision: str,
    served_model_name: str,
    gpu_name: str,
    compute_capability: str,
    cuda_version: str,
    host: str,
    port: int,
    capacity: int,
    max_len: int,
    model_mount: str,
    receipt: Path,
    runtime_environment: dict[str, str],
    execution_plan: Path | None = None,
    runtime_abi: RuntimeABI | None = None,
    compiler_specializations: Path | None = None,
    compiler_artifact_root: Path | None = None,
    provider_plugin: Path | None = None,
    provider_plugin_statement: Path | None = None,
    provider_plugin_trusted_key: Path | None = None,
    provider_plugin_key_id: str | None = None,
    provider_plugin_distribution: str | None = None,
    provider_plugin_version: str | None = None,
    provider_plugin_module: str | None = None,
    provider_model_plan_attribute: str | None = None,
    provider_engine_attribute: str | None = None,
) -> str:
    """Render V1, plan-bound V2, or Runtime-ABI-bound V3 deterministically."""
    base = output.parent.resolve()
    if runtime_abi is not None and execution_plan is None:
        raise ExportError("runtime ABI requires a plan-bound export")
    if (compiler_specializations is None) != (compiler_artifact_root is None):
        raise ExportError(
            "compiler specialization manifest and artifact root must be "
            "provided together"
        )
    if compiler_specializations is not None and runtime_abi is None:
        raise ExportError("compiler specializations require a Runtime ABI")
    provider_values = (
        provider_plugin_statement,
        provider_plugin_trusted_key,
        provider_plugin_key_id,
        provider_plugin_distribution,
        provider_plugin_version,
        provider_plugin_module,
        provider_model_plan_attribute,
        provider_engine_attribute,
    )
    if provider_plugin is None and any(value is not None for value in provider_values):
        raise ExportError("provider plugin metadata requires a wheel")
    if provider_plugin is not None and any(value is None for value in provider_values):
        raise ExportError("provider plugin wheel requires complete metadata")
    if provider_plugin is not None and runtime_abi is None:
        raise ExportError("provider plugins require a Runtime ABI")
    schema_version = (
        3 if runtime_abi is not None else (2 if execution_plan is not None else SPEC_VERSION)
    )
    plan_binding: tuple[Path, str, str] | None = None
    if execution_plan is not None:
        plan_path = execution_plan.expanduser().resolve()
        if not plan_path.is_file():
            raise ExportError(f"execution plan is missing: {plan_path}")
        try:
            parser = (
                ExecutionPlanEnvelope.from_json_bytes
                if profile(profile_name).execution_mode == "engine-provider"
                else ExecutionPlan.from_json_bytes
            )
            loaded_plan = parser(plan_path.read_bytes())
        except (OSError, PlanError, PlanEnvelopeError) as exc:
            raise ExportError(f"invalid execution plan {plan_path}: {exc}") from exc
        plan_binding = (
            plan_path,
            sha256_file(plan_path),
            loaded_plan.plan_hash,
        )
    lines = [
        f"schema_version = {schema_version}",
        f"name = {_toml_string(name)}",
        f"profile = {_toml_string(profile_name)}",
        "",
        "[source]",
        f"repo = {_toml_string(_relative_path(repo, from_directory=base))}",
        f"commit = {_toml_string(commit)}",
        f"main_ref = {_toml_string(main_ref)}",
        "",
        "[evidence]",
        ("task_base = " + _toml_string(_relative_path(task_base, from_directory=base))),
        f"task_base_sha256 = {_toml_string(sha256_file(task_base))}",
        f"task = {_toml_string(_relative_path(task, from_directory=base))}",
        f"task_sha256 = {_toml_string(sha256_file(task))}",
        (
            "task_contract = "
            + _toml_string(_relative_path(task_contract, from_directory=base))
        ),
        f"task_contract_sha256 = {_toml_string(sha256_file(task_contract))}",
        f"result = {_toml_string(_relative_path(result, from_directory=base))}",
        f"result_sha256 = {_toml_string(sha256_file(result))}",
        "",
        "[target]",
        f"model = {_toml_string(model)}",
        f"hardware = {_toml_string(hardware)}",
        f"workload = {_toml_string(workload)}",
        f"precision = {_toml_string(precision)}",
        f"served_model_name = {_toml_string(served_model_name)}",
        f"gpu_name = {_toml_string(gpu_name)}",
        f"compute_capability = {_toml_string(compute_capability)}",
        f"cuda_version = {_toml_string(cuda_version)}",
        "",
        "[service]",
        f"host = {_toml_string(host)}",
        f"port = {port}",
        f"capacity = {capacity}",
        f"max_len = {max_len}",
        "",
        "[runtime]",
        'jit_policy = "runtime"',
        "",
        "[runtime.environment]",
    ]
    for key, value in sorted(runtime_environment.items()):
        lines.append(f"{key} = {_toml_string(value)}")
    lines.extend(
        [
            "",
            "[weights]",
            'mode = "external"',
            f"mount = {_toml_string(model_mount)}",
            "",
            "[qualification]",
            ("receipt = " + _toml_string(_relative_path(receipt, from_directory=base))),
            "",
        ]
    )
    if plan_binding is not None:
        plan_path, plan_sha256, plan_hash = plan_binding
        target_index = lines.index("[target]")
        lines[target_index:target_index] = [
            "[execution_plan]",
            ("path = " + _toml_string(_relative_path(plan_path, from_directory=base))),
            f"sha256 = {_toml_string(plan_sha256)}",
            f"plan_hash = {_toml_string(plan_hash)}",
            "",
        ]
    if runtime_abi is not None:
        source_index = lines.index("[source]")
        lines[source_index:source_index] = [
            "[runtime_abi]",
            f"name = {_toml_string(runtime_abi.name)}",
            f"major = {runtime_abi.major}",
            f"minor = {runtime_abi.minor}",
            "",
        ]
    if compiler_specializations is not None:
        compiler_manifest_path = compiler_specializations.expanduser().resolve()
        compiler_root_path = compiler_artifact_root.expanduser().resolve()
        if not compiler_manifest_path.is_file():
            raise ExportError(
                f"compiler-specialization manifest is missing: {compiler_manifest_path}"
            )
        source_index = lines.index("[source]")
        lines[source_index:source_index] = [
            "[compiler_specializations]",
            (
                "manifest = "
                + _toml_string(
                    _relative_path(compiler_manifest_path, from_directory=base)
                )
            ),
            f"sha256 = {_toml_string(sha256_file(compiler_manifest_path))}",
            (
                "artifact_root = "
                + _toml_string(
                    _relative_path(compiler_root_path, from_directory=base)
                )
            ),
            "",
        ]
    if provider_plugin is not None:
        provider_path = provider_plugin.expanduser().resolve()
        statement_path = provider_plugin_statement.expanduser().resolve()
        trusted_key_path = provider_plugin_trusted_key.expanduser().resolve()
        if not provider_path.is_file():
            raise ExportError(f"provider plugin wheel is missing: {provider_path}")
        if not statement_path.is_file() or not trusted_key_path.is_file():
            raise ExportError("provider plugin statement/trusted key is missing")
        source_index = lines.index("[source]")
        lines[source_index:source_index] = [
            "[provider_plugin]",
            "wheel = "
            + _toml_string(_relative_path(provider_path, from_directory=base)),
            f"sha256 = {_toml_string(sha256_file(provider_path))}",
            "statement = "
            + _toml_string(_relative_path(statement_path, from_directory=base)),
            f"statement_sha256 = {_toml_string(sha256_file(statement_path))}",
            "trusted_key = "
            + _toml_string(_relative_path(trusted_key_path, from_directory=base)),
            f"trusted_key_sha256 = {_toml_string(sha256_file(trusted_key_path))}",
            f"key_id = {_toml_string(provider_plugin_key_id)}",
            f"distribution = {_toml_string(provider_plugin_distribution)}",
            f"version = {_toml_string(provider_plugin_version)}",
            f"module = {_toml_string(provider_plugin_module)}",
            "model_plan_attribute = "
            + _toml_string(provider_model_plan_attribute),
            "engine_provider_attribute = "
            + _toml_string(provider_engine_attribute),
            "",
        ]
    return "\n".join(lines)
