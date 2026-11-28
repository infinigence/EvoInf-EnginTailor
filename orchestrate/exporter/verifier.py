"""Read-only structural and semantic verification for exported runtimes."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enginetailor.artifacts import (
    CompilerSpecializationError,
    CompilerSpecializationManifest,
    ExecutionPlanEnvelope,
    PlanEnvelopeError,
)
from enginetailor.artifacts.plugin_package import (
    PluginPackageError,
    inspect_engine_provider_package_bundle,
)
from enginetailor.engine_plan import RUNTIME_OPTION_NAMES
from enginetailor.runtime.abi import CURRENT_RUNTIME_ABI, RuntimeABI, RuntimeABIError

from enginetailor.models import _manifest

# Exportable families name their plan/model modules in their manifests.
_ARCH_PLAN_MODULES = {
    p.arch: p.plan_module for p in _manifest.exporter_profiles() if p.plan_module
}
_ARCH_MODEL_MODULES = {
    p.arch: p.model_module for p in _manifest.exporter_profiles() if p.model_module
}

from .common import (
    bundle_identity,
    canonical_json_bytes,
    ensure_relative_path,
    file_record,
    sha256_file,
)
from .contract import ExportError
from .qualification import (
    _DEPLOYMENT_INPUT_NAMES,
    _engine_supports_named_legacy_constructor,
    _runtime_selector_literals,
    _validate_api_smoke_script,
)

_SPECIAL_FILES = {"manifest.json", "MANIFEST.sha256"}
_PROHIBITED_PREFIXES = (
    "orchestrate/",
    "runs/",
    "recipes/",
    "campaigns/",
    "tasks/",
    "tests/",
    "docs/",
    "paper/",
    "scratch/",
    "webui/",
)
_REQUIREMENTS_PATH = "locks/requirements-runtime.txt"
_STATIC_BUNDLE_FILES_V1 = {
    "Dockerfile",
    "README.md",
    "config/engine.json",
    "config/model-files.json",
    "config/profile.json",
    "engine.py",
    "export-contract.json",
    _REQUIREMENTS_PATH,
    "verification/receipt.json",
    "verification/task-contract.json",
}
_STATIC_BUNDLE_FILES_V2 = _STATIC_BUNDLE_FILES_V1 | {
    "config/execution-plan.json",
}
_COMPILER_ASSET_ROOT = Path("assets/compiler-specializations")
_COMPILER_MANIFEST = Path("config/compiler-specializations.json")
_CHECK_LOGS = {
    "guard": "logs/guard.log",
    "smoke": "logs/smoke.log",
    "faithful_gate": "logs/faithful-gate.log",
    "negative_control": "logs/negative-control.log",
    "benchmark": "logs/benchmark.log",
    "api_smoke": "logs/api-smoke.log",
    "hardware": "logs/hardware.log",
}
_VERDICT_RE = re.compile(r"^(?:GATE|CONTROL) (?:PASS|FAIL)(?:\s|$)")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_BUNDLE_ID_RE = re.compile(r"[0-9a-f]{24}\Z")
_PROFILE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_MODULE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z")


@dataclass(frozen=True)
class RuntimeGate:
    module: str
    faithful_marker: str
    control_argv_suffix: tuple[str, ...]
    control_marker: str


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    arch: str
    source_files: tuple[str, ...]
    required_distributions: tuple[str, ...]
    observed_distributions: tuple[str, ...]
    source_swiglu_distributions: tuple[str, ...]
    capabilities: tuple[str, ...]
    gates: tuple[RuntimeGate, ...]
    model_types: tuple[str, ...]
    execution_mode: str


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ExportError(f"{label} must be a JSON object")
    return value


def _canonical_json_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise ExportError(f"{label} is missing or symlinked")
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot read {label}: {exc}") from exc
    result = _mapping(value, label)
    if raw != canonical_json_bytes(result):
        raise ExportError(f"{label} is not canonical JSON")
    return result, raw


def _unique_strings(
    value: object,
    label: str,
    *,
    pattern: re.Pattern[str] | None = None,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "a list" if allow_empty else "a non-empty list"
        raise ExportError(f"{label} must be {qualifier}")
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if (
            not isinstance(item, str)
            or not item
            or item != item.strip()
            or any(character in item for character in ("\x00", "\n", "\r"))
            or item in seen
            or (pattern is not None and not pattern.fullmatch(item))
        ):
            raise ExportError(f"{label} contains an invalid or duplicate entry")
        seen.add(item)
        result.append(item)
    return tuple(result)


def _load_profile_descriptor(
    bundle: Path,
    manifest: dict[str, Any],
) -> RuntimeProfile:
    descriptor, _raw = _canonical_json_object(
        bundle / "config" / "profile.json", "runtime profile descriptor"
    )
    if descriptor != manifest.get("profile_descriptor"):
        raise ExportError("runtime profile descriptor differs from manifest")
    base_fields = {
        "schema_version",
        "name",
        "arch",
        "source_files",
        "required_distributions",
        "observed_distributions",
        "source_swiglu_distributions",
        "capabilities",
        "gates",
        "model_types",
    }
    descriptor_schema = descriptor.get("schema_version")
    expected_fields = set(base_fields)
    if descriptor_schema == 2:
        expected_fields.add("execution_mode")
    if set(descriptor) != expected_fields:
        raise ExportError("runtime profile descriptor has an invalid schema")
    if descriptor_schema not in {1, 2}:
        raise ExportError("unsupported runtime profile descriptor schema")
    execution_mode = descriptor.get("execution_mode", "local-engine")
    if execution_mode not in {"local-engine", "engine-provider"}:
        raise ExportError("runtime profile execution mode is invalid")
    if descriptor_schema == 1 and execution_mode != "local-engine":
        raise ExportError("legacy runtime profile cannot select a provider")
    name = descriptor.get("name")
    arch = descriptor.get("arch")
    if (
        not isinstance(name, str)
        or not _PROFILE_NAME_RE.fullmatch(name)
        or not isinstance(arch, str)
        or not _PROFILE_NAME_RE.fullmatch(arch)
    ):
        raise ExportError("runtime profile name/arch is invalid")

    source_files = _unique_strings(
        descriptor.get("source_files"), "runtime profile source_files"
    )
    normalized_sources: list[str] = []
    for source in source_files:
        if "\\" in source:
            raise ExportError("runtime profile source path is not canonical")
        relative = ensure_relative_path(source, label="runtime profile source file")
        normalized = relative.as_posix()
        if (
            normalized != source
            or len(relative.parts) < 2
            or relative.parts[0] != "enginetailor"
        ):
            raise ExportError(f"runtime profile source path is unsafe: {source}")
        if source.endswith(".py"):
            module_parts = list(relative.with_suffix("").parts)
            if not all(part.isidentifier() for part in module_parts):
                raise ExportError(
                    f"runtime profile Python module path is invalid: {source}"
                )
        normalized_sources.append(normalized)

    distributions = _unique_strings(
        descriptor.get("required_distributions"),
        "runtime profile required_distributions",
        pattern=_PROFILE_NAME_RE,
    )
    observed_distributions = _unique_strings(
        descriptor.get("observed_distributions"),
        "runtime profile observed_distributions",
        pattern=_PROFILE_NAME_RE,
        allow_empty=(execution_mode == "engine-provider"),
    )
    source_swiglu_distributions = _unique_strings(
        descriptor.get("source_swiglu_distributions"),
        "runtime profile source_swiglu_distributions",
        pattern=_PROFILE_NAME_RE,
        allow_empty=(execution_mode == "engine-provider"),
    )
    capabilities = _unique_strings(
        descriptor.get("capabilities"), "runtime profile capabilities"
    )
    model_types = _unique_strings(
        descriptor.get("model_types"),
        "runtime profile model_types",
        pattern=(
            None if execution_mode == "engine-provider" else _PROFILE_NAME_RE
        ),
    )
    if execution_mode == "engine-provider" and model_types != ("*",):
        raise ExportError("engine-provider profile must use wildcard model_types")

    gates_raw = descriptor.get("gates")
    if not isinstance(gates_raw, list) or not gates_raw:
        raise ExportError("runtime profile gates must be a non-empty list")
    gates: list[RuntimeGate] = []
    gate_modules: set[str] = set()
    for item in gates_raw:
        if not isinstance(item, dict) or set(item) not in (
            {"module", "faithful_marker", "control_marker"},
            {
                "module",
                "faithful_marker",
                "control_argv_suffix",
                "control_marker",
            },
        ):
            raise ExportError("runtime profile gate has an invalid schema")
        module = item.get("module")
        faithful = item.get("faithful_marker")
        control_argv_suffix = _unique_strings(
            item.get("control_argv_suffix", ["--negative-control"]),
            "runtime profile gate control_argv_suffix",
            allow_empty=True,
        )
        control = item.get("control_marker")
        if (
            not isinstance(module, str)
            or not _MODULE_RE.fullmatch(module)
            or module in gate_modules
            or not isinstance(faithful, str)
            or (faithful != "GATE PASS" and not faithful.startswith("GATE PASS "))
            or not isinstance(control, str)
            or (
                control != "GATE PASS"
                and not control.startswith("GATE PASS ")
                and control != "CONTROL PASS"
                and not control.startswith("CONTROL PASS ")
            )
            or any(
                character in faithful + control for character in ("\x00", "\n", "\r")
            )
        ):
            raise ExportError("runtime profile gate is invalid or duplicated")
        gate_modules.add(module)
        gates.append(
            RuntimeGate(module, faithful, control_argv_suffix, control)
        )

    runtime = _mapping(manifest.get("runtime"), "manifest runtime")
    if runtime.get("profile") != name or runtime.get("arch") != arch:
        raise ExportError("runtime profile descriptor identity differs from manifest")
    if manifest.get("capabilities") != list(capabilities):
        raise ExportError("manifest capabilities differ from runtime profile")
    return RuntimeProfile(
        name=name,
        arch=arch,
        source_files=tuple(normalized_sources),
        required_distributions=distributions,
        observed_distributions=observed_distributions,
        source_swiglu_distributions=source_swiglu_distributions,
        capabilities=capabilities,
        gates=tuple(gates),
        model_types=model_types,
        execution_mode=execution_mode,
    )


def _load_manifest(bundle: Path) -> tuple[dict[str, Any], bytes]:
    manifest, raw = _canonical_json_object(bundle / "manifest.json", "bundle manifest")
    schema_version = manifest.get("schema_version")
    if schema_version not in {1, 2, 3}:
        raise ExportError("unsupported bundle manifest schema")
    if manifest.get("kind") != "enginetailor.target-runtime":
        raise ExportError("bundle manifest has the wrong kind")
    expected_fields = {
        "schema_version",
        "kind",
        "name",
        "bundle_id",
        "source",
        "target",
        "service",
        "runtime",
        "profile_descriptor",
        "capabilities",
        "dependencies",
        "qualified_environment",
        "weights",
        "files",
    }
    if schema_version in {2, 3}:
        expected_fields.add("execution_plan")
    if schema_version == 3:
        expected_fields.add("runtime_abi")
        if "compiler_specializations" in manifest:
            expected_fields.add("compiler_specializations")
        if "provider_plugin" in manifest:
            expected_fields.add("provider_plugin")
    if set(manifest) != expected_fields:
        raise ExportError("bundle manifest has an invalid schema")
    return manifest, raw


def _expected_role(relative: str) -> str:
    if relative.startswith("runtime/enginetailor/kernels/"):
        return "kernel-source"
    if relative.startswith("runtime/vendor/"):
        return "derived-runtime"
    if relative.startswith("runtime/"):
        return "runtime-source"
    if relative.startswith("verification/"):
        return "verification"
    if relative.startswith("locks/"):
        return "dependency-lock"
    return "bundle-infrastructure"


def _verify_file_inventory(
    bundle: Path,
    records_raw: object,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(records_raw, list):
        raise ExportError("manifest files must be a list")

    records: dict[str, dict[str, Any]] = {}
    actual_records: list[dict[str, Any]] = []
    ordered_paths: list[str] = []
    for record in records_raw:
        if not isinstance(record, dict):
            raise ExportError("manifest file record must be an object")
        if set(record) != {"path", "role", "size", "sha256"}:
            raise ExportError("manifest file record has an invalid schema")
        relative = ensure_relative_path(
            str(record.get("path", "")), label="manifest file"
        ).as_posix()
        if relative in records or relative in _SPECIAL_FILES:
            raise ExportError(f"duplicate/reserved manifest path: {relative}")
        if relative.startswith(_PROHIBITED_PREFIXES):
            raise ExportError(f"development-plane path leaked into bundle: {relative}")
        path = bundle / relative
        if not path.is_file() or path.is_symlink():
            raise ExportError(f"manifest file is missing or unsafe: {relative}")
        if record.get("role") != _expected_role(relative):
            raise ExportError(f"bundle file role differs: {relative}")
        size = path.stat().st_size
        if type(record.get("size")) is not int or record["size"] != size:
            raise ExportError(f"bundle file size differs: {relative}")
        digest = sha256_file(path)
        if not isinstance(record.get("sha256"), str) or not _SHA256_RE.fullmatch(
            record["sha256"]
        ):
            raise ExportError(f"bundle file hash is malformed: {relative}")
        if record["sha256"] != digest:
            raise ExportError(f"bundle file hash differs: {relative}")
        actual = file_record(
            path,
            relative_to=bundle,
            role=_expected_role(relative),
        )
        if record != actual:
            raise ExportError(f"bundle file record differs: {relative}")
        records[relative] = record
        actual_records.append(actual)
        ordered_paths.append(relative)

    if ordered_paths != sorted(ordered_paths):
        raise ExportError("manifest file records are not in canonical path order")

    actual_files: set[str] = set()
    for path in bundle.rglob("*"):
        if path.is_symlink():
            raise ExportError(f"bundle contains a symlink: {path.relative_to(bundle)}")
        if path.is_file():
            actual_files.add(path.relative_to(bundle).as_posix())
    expected_files = set(records) | _SPECIAL_FILES
    if actual_files != expected_files:
        raise ExportError(
            "bundle inventory differs: "
            f"missing={sorted(expected_files - actual_files)} "
            f"unexpected={sorted(actual_files - expected_files)}"
        )
    return records, actual_records


def _top_level_symbols(tree: ast.AST) -> set[str]:
    """Collect names that a ``from module import name`` can resolve."""

    symbols: set[str] = set()

    def assigned_names(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            symbols.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                assigned_names(element)

    def visit_statements(statements: list[ast.stmt]) -> None:
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    assigned_names(target)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    symbols.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        symbols.add(alias.asname or alias.name)
            elif isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
                visit_statements(node.body)
                visit_statements(node.orelse)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                visit_statements(node.body)
                visit_statements(node.orelse)
                visit_statements(node.finalbody)
                for handler in node.handlers:
                    visit_statements(handler.body)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                visit_statements(node.body)

    visit_statements(getattr(tree, "body", []))
    return symbols


def _verify_python_closure(
    bundle: Path,
    records: list[dict[str, Any]],
    selected: RuntimeProfile,
) -> None:
    selected_plan_module = _ARCH_PLAN_MODULES.get(selected.arch)
    selected_model_module = _ARCH_MODEL_MODULES.get(selected.arch)
    known_model_modules = set(_ARCH_MODEL_MODULES.values())
    modules: dict[str, tuple[ast.AST, bool]] = {}
    for record in records:
        relative = record["path"]
        if not relative.startswith("runtime/enginetailor/") or not relative.endswith(".py"):
            continue
        path = bundle / relative
        try:
            tree = ast.parse(path.read_bytes(), filename=relative)
        except SyntaxError as exc:
            raise ExportError(
                f"Python syntax error in bundle {relative}: {exc}"
            ) from exc
        package_relative = Path(relative).relative_to("runtime")
        parts = list(package_relative.parts)
        is_package = parts[-1] == "__init__.py"
        if is_package:
            parts = parts[:-1]
        else:
            parts[-1] = parts[-1][:-3]
        modules[".".join(parts)] = (tree, is_package)

    symbols = {
        module_name: _top_level_symbols(tree)
        for module_name, (tree, _is_package) in modules.items()
    }
    for module_name, (tree, is_package) in modules.items():
        package_name = module_name if is_package else module_name.rpartition(".")[0]
        function_scoped_imports = {
            descendant
            for scope in ast.walk(tree)
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
            for descendant in ast.walk(scope)
            if isinstance(descendant, (ast.Import, ast.ImportFrom))
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("enginetailor") and alias.name not in modules:
                        raise ExportError(
                            "bundle internal import is unresolved: "
                            f"{module_name} -> {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    relative = "." * node.level + (node.module or "")
                    try:
                        target = importlib.util.resolve_name(relative, package_name)
                    except (ImportError, ValueError) as exc:
                        raise ExportError(
                            f"cannot resolve relative import in {module_name}: {relative}"
                        ) from exc
                else:
                    target = node.module or ""
                if not target.startswith("enginetailor"):
                    continue
                if target not in modules:
                    if (
                        selected.execution_mode == "engine-provider"
                        and module_name == "enginetailor.runtime.host"
                        and target == "enginetailor.serve_openai"
                        and node in function_scoped_imports
                    ):
                        continue
                    if (
                        module_name == "enginetailor.serve_openai"
                        and target in known_model_modules
                        and target != selected_model_module
                    ):
                        continue
                    if (
                        module_name == "enginetailor.runtime.model_registry"
                        and target in known_model_modules
                        and target != selected_model_module
                        and node in function_scoped_imports
                    ):
                        continue
                    # engine_plan owns the common wire format and therefore
                    # contains lazy imports for every registered model family.
                    # A target bundle intentionally carries only its selected
                    # family policy; imports for other families are unreachable
                    # in that profile and are not part of its runtime closure.
                    if (
                        module_name == "enginetailor.engine_plan"
                        and target in {"enginetailor.models.qwen3.plan", "enginetailor.models.llama.plan"}
                        and node in function_scoped_imports
                        and (
                            selected.execution_mode == "engine-provider"
                            or (
                                selected_plan_module in modules
                                and target != selected_plan_module
                            )
                        )
                    ):
                        continue
                    raise ExportError(
                        f"bundle internal import is unresolved: {module_name} -> {target}"
                    )
                if (
                    (
                        module_name == "enginetailor.runtime.model_registry"
                        or module_name.endswith(".family")
                    )
                    and target in known_model_modules
                    and node in function_scoped_imports
                ):
                    # The registry, and a family manifest's loader, deliberately
                    # import a model implementation only after the family is
                    # selected.  Requiring the imported class to be visible to
                    # this shallow AST symbol scan rejects valid modules that
                    # publish it dynamically (and lightweight export fixtures),
                    # while module-presence and the optional isolated import
                    # check still enforce the runtime closure.
                    continue
                if (
                    module_name == "enginetailor.runtime.host"
                    and target == "enginetailor.serve_openai"
                    and node in function_scoped_imports
                ):
                    # The compatibility factory is another deliberate lazy seam:
                    # the stable host contract can be imported without pulling in
                    # an HTTP adapter or model runtime.  The target module itself
                    # must still be present in the exported closure.
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    submodule = f"{target}.{alias.name}"
                    if submodule not in modules and (
                        target == module_name or alias.name not in symbols[target]
                    ):
                        raise ExportError(
                            "bundle internal from-import is unresolved: "
                            f"{module_name} -> {submodule}"
                        )


def _validate_weights(value: object, label: str) -> dict[str, Any]:
    weights = _mapping(value, label)
    if set(weights) != {"mode", "files"} or weights.get("mode") != "external":
        raise ExportError(f"{label} has an invalid schema")
    files = weights.get("files")
    if not isinstance(files, list):
        raise ExportError(f"{label}.files must be a list")
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
            raise ExportError(f"{label} file record has an invalid schema")
        relative = ensure_relative_path(
            str(item.get("path", "")), label=f"{label} file"
        )
        if len(relative.parts) != 1 or relative.as_posix() in seen:
            raise ExportError(f"{label} file path is duplicate or not root-relative")
        seen.add(relative.as_posix())
        if type(item.get("size")) is not int or item["size"] < 0:
            raise ExportError(f"{label} file size is invalid: {relative}")
        if not isinstance(item.get("sha256"), str) or not _SHA256_RE.fullmatch(
            item["sha256"]
        ):
            raise ExportError(f"{label} file hash is malformed: {relative}")
    if not {"config.json", "tokenizer.json"} <= seen or not any(
        name.endswith(".safetensors") for name in seen
    ):
        raise ExportError(f"{label} lacks required model files")
    return weights


def _load_export_contract(
    bundle: Path,
    manifest: dict[str, Any],
    selected: RuntimeProfile,
) -> dict[str, Any]:
    contract, _raw = _canonical_json_object(
        bundle / "export-contract.json", "embedded export contract"
    )
    schema_version = manifest.get("schema_version")
    if contract.get("schema_version") != schema_version:
        raise ExportError("unsupported embedded export contract schema")
    expected_fields = {
        "schema_version",
        "name",
        "profile",
        "source",
        "evidence",
        "target",
        "service",
        "runtime",
        "weights",
    }
    if schema_version in {2, 3}:
        expected_fields.add("execution_plan")
    if schema_version == 3:
        expected_fields.add("runtime_abi")
        if "compiler_specializations" in contract:
            expected_fields.add("compiler_specializations")
        if "provider_plugin" in contract:
            expected_fields.add("provider_plugin")
    if set(contract) != expected_fields:
        raise ExportError("embedded export contract has an invalid schema")

    source = _mapping(manifest.get("source"), "manifest source")
    if sha256_file(bundle / "export-contract.json") != source.get(
        "export_contract_sha256"
    ):
        raise ExportError("embedded export-contract hash differs from manifest")
    contract_source = _mapping(contract.get("source"), "export contract source")
    if contract_source.get("commit") != source.get("commit"):
        raise ExportError("export contract source commit differs from manifest")
    if contract.get("name") != manifest.get("name"):
        raise ExportError("export contract name differs from manifest")
    if contract.get("target") != manifest.get("target"):
        raise ExportError("export contract target differs from manifest")
    if contract.get("service") != manifest.get("service"):
        raise ExportError("export contract service differs from manifest")

    runtime = _mapping(manifest.get("runtime"), "manifest runtime")
    profile_name = contract.get("profile")
    if profile_name != selected.name or runtime.get("profile") != selected.name:
        raise ExportError("export contract profile differs from manifest")
    contract_runtime = _mapping(contract.get("runtime"), "export contract runtime")
    runtime_environment = _mapping(
        contract_runtime.get("environment"), "export contract runtime environment"
    )
    allowed_prefixes = ("ENGINETAILOR_",)
    if not all(
        isinstance(key, str)
        and key.startswith(allowed_prefixes)
        and isinstance(value, str)
        for key, value in runtime_environment.items()
    ):
        raise ExportError("export contract runtime environment is invalid")
    expected_runtime = {
        "profile": selected.name,
        "arch": selected.arch,
        "environment": runtime_environment,
        "jit_policy": contract_runtime.get("jit_policy"),
    }
    if runtime != expected_runtime:
        raise ExportError("export contract runtime differs from manifest")
    if schema_version == 3:
        compiler_binding = contract.get("compiler_specializations")
        manifest_binding = manifest.get("compiler_specializations")
        if compiler_binding is None:
            if manifest_binding is not None:
                raise ExportError(
                    "manifest has unrequested compiler specializations"
                )
        else:
            if not isinstance(compiler_binding, dict) or set(compiler_binding) != {
                "sha256"
            }:
                raise ExportError(
                    "export contract compiler-specialization binding is invalid"
                )
            expected_manifest_binding = {
                "path": _COMPILER_MANIFEST.as_posix(),
                "sha256": compiler_binding.get("sha256"),
            }
            if manifest_binding != expected_manifest_binding:
                raise ExportError(
                    "compiler-specialization binding differs across contract/manifest"
                )
        contract_plugin = contract.get("provider_plugin")
        manifest_plugin = manifest.get("provider_plugin")
        if selected.execution_mode == "engine-provider":
            if not isinstance(contract_plugin, dict) or not isinstance(
                manifest_plugin, dict
            ):
                raise ExportError("provider plugin binding is missing")
            semantic = {
                name: manifest_plugin.get(name)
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
            if contract_plugin != semantic:
                raise ExportError(
                    "provider plugin differs across contract and manifest"
                )
        elif contract_plugin is not None or manifest_plugin is not None:
            raise ExportError("local-engine bundle carries a provider plugin")
    return contract


def _verify_generated_config(
    bundle: Path,
    manifest: dict[str, Any],
    contract: dict[str, Any],
    receipt: dict[str, Any],
) -> None:
    engine_config, _raw = _canonical_json_object(
        bundle / "config" / "engine.json", "engine config"
    )
    expected_engine_config = {
        "schema_version": manifest.get("schema_version"),
        "name": manifest.get("name"),
        "target": manifest.get("target"),
        "service": manifest.get("service"),
        "runtime": manifest.get("runtime"),
        "weights": contract.get("weights"),
    }
    if manifest.get("schema_version") in {2, 3}:
        expected_engine_config["execution_plan"] = manifest.get("execution_plan")
    if manifest.get("schema_version") == 3:
        expected_engine_config["runtime_abi"] = manifest.get("runtime_abi")
        if "compiler_specializations" in manifest:
            expected_engine_config["compiler_specializations"] = manifest[
                "compiler_specializations"
            ]
        if "provider_plugin" in manifest:
            expected_engine_config["provider_plugin"] = manifest["provider_plugin"]
    if engine_config != expected_engine_config:
        raise ExportError("engine config differs from manifest/export contract")

    model_files, _raw = _canonical_json_object(
        bundle / "config" / "model-files.json", "model-files config"
    )
    if model_files != receipt.get("weights") or model_files != manifest.get("weights"):
        raise ExportError("model-files config differs from manifest/receipt")


def _verify_launcher_binding(bundle: Path, manifest: dict[str, Any]) -> None:
    """Bind the deployed root launcher to a reviewed schema implementation."""
    from .builder import (
        _LAUNCHER,
        _launcher_v1_legacy_variant,
        _launcher_v2,
        _launcher_v3,
    )

    path = bundle / "engine.py"
    try:
        source = path.read_text()
        ast.parse(source, filename="engine.py")
    except (OSError, UnicodeError, SyntaxError) as exc:
        raise ExportError(f"bundle launcher is invalid: {exc}") from exc

    schema_version = manifest.get("schema_version")
    if schema_version == 1:
        # Schema V1 was issued with both the original direct constructor and
        # the later explicit compatibility constructor.  The current launcher
        # probes for the latter and falls back to the former so old source
        # commits remain rebuildable.
        accepted = {_LAUNCHER}
        constructor = (
            "Engine.from_runtime_environment"
            if _bundled_engine_supports_named_legacy_constructor(bundle)
            else "Engine"
        )
        accepted.add(_launcher_v1_legacy_variant(constructor))
    elif schema_version == 2:
        accepted = {_launcher_v2()}
    elif schema_version == 3:
        descriptor = manifest.get("profile_descriptor")
        mode = (
            descriptor.get("execution_mode", "local-engine")
            if isinstance(descriptor, dict)
            else ""
        )
        accepted = {_launcher_v3(execution_mode=mode)}
    else:
        raise ExportError("unsupported bundle launcher schema")
    if source not in accepted:
        raise ExportError(
            f"bundle launcher is not the canonical schema-V{schema_version} runtime"
        )


def _bundled_engine_supports_named_legacy_constructor(bundle: Path) -> bool:
    path = bundle / "runtime" / "enginetailor" / "serve_openai.py"
    try:
        tree = ast.parse(path.read_bytes(), filename="runtime/enginetailor/serve_openai.py")
    except (OSError, SyntaxError) as exc:
        raise ExportError(f"cannot inspect bundled Engine compatibility API: {exc}")
    return _engine_supports_named_legacy_constructor(tree)


def _verify_runtime_selector_closure(
    bundle: Path,
    records: list[dict[str, Any]],
    *,
    schema_version: int,
) -> None:
    """Reject plan-aware source that introduces policy outside the plan."""
    if schema_version == 1:
        return
    if schema_version not in {2, 3}:
        raise ExportError("unsupported runtime-selector closure schema")
    selectors: set[str] = set()
    for record in records:
        relative = record["path"]
        if not relative.startswith("runtime/enginetailor/") or not relative.endswith(".py"):
            continue
        try:
            tree = ast.parse((bundle / relative).read_bytes(), filename=relative)
        except (OSError, SyntaxError) as exc:
            raise ExportError(
                f"cannot inspect bundled runtime selectors in {relative}: {exc}"
            ) from exc
        selectors.update(_runtime_selector_literals(tree))
    unmanaged = sorted(
        selectors - RUNTIME_OPTION_NAMES - _DEPLOYMENT_INPUT_NAMES
    )
    if unmanaged:
        raise ExportError(
            "plan-aware bundle contains selectors outside the execution-plan "
            "allowlist: " + ", ".join(unmanaged)
        )


def _python_argv_matches(
    actual: object, declared: object, *, suffix: tuple[str, ...] = ()
) -> bool:
    if not isinstance(actual, list) or not all(
        isinstance(item, str) for item in actual
    ):
        return False
    if not isinstance(declared, list) or not all(
        isinstance(item, str) for item in declared
    ):
        return False
    expected = list(declared) + list(suffix)
    if not expected:
        return actual == expected
    if expected[0] in ("python", "python3"):
        return (
            len(actual) == len(expected)
            and Path(actual[0]).name.startswith("python")
            and actual[1:] == expected[1:]
        )
    return actual == expected


def _verify_check_argv(
    name: str,
    argv: object,
    task: dict[str, Any],
    source_commit: object,
    *,
    control_argv_suffix: tuple[str, ...],
) -> None:
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(item, str) for item in argv)
    ):
        raise ExportError(f"qualification check argv is invalid: {name}")
    if name == "faithful_gate":
        valid = _python_argv_matches(argv, task.get("gate_argv"))
    elif name == "negative_control":
        valid = _python_argv_matches(
            argv,
            task.get("gate_argv"),
            suffix=control_argv_suffix,
        )
    elif name == "benchmark":
        valid = _python_argv_matches(argv, task.get("benchmark_argv"))
    elif name == "smoke":
        valid = (
            len(argv) == 3
            and Path(argv[0]).name.startswith("python")
            and argv[1:] == ["-m", "enginetailor.smoke"]
        )
    elif name in ("api_smoke", "hardware"):
        valid = (
            len(argv) == 4
            and Path(argv[0]).name.startswith("python")
            and argv[1:3] == ["-I", "-c"]
            and bool(argv[3])
        )
    elif name == "guard":
        valid = (
            len(argv) == 6
            and Path(argv[0]).name.startswith("python")
            and Path(argv[1]).as_posix().endswith("/orchestrate/guard.py")
            and argv[2] == source_commit
            and argv[3] == "--worktree"
            and bool(argv[4])
            and argv[5] == "--warnings-as-errors"
        )
    else:
        valid = False
    if not valid:
        raise ExportError(f"qualification check argv differs: {name}")


def _verify_check_logs(
    bundle: Path,
    manifest_records: dict[str, dict[str, Any]],
    receipt: dict[str, Any],
    selected: RuntimeProfile,
    task: dict[str, Any],
) -> set[str]:
    checks = receipt.get("checks")
    if not isinstance(checks, dict) or set(checks) != set(_CHECK_LOGS):
        raise ExportError("embedded receipt has an incomplete check set")
    gates = {gate.module: gate for gate in selected.gates}
    gate_module = task.get("gate_module")
    registered = gates.get(gate_module) if isinstance(gate_module, str) else None
    if registered is None:
        raise ExportError("embedded receipt gate is incompatible with profile")
    expected_markers = {
        "guard": "guard: PASS",
        "smoke": "SMOKE PASS",
        "faithful_gate": registered.faithful_marker,
        "negative_control": registered.control_marker,
        "benchmark": "EXIT 0",
        "api_smoke": "API SMOKE PASS",
        "hardware": "HARDWARE PASS",
    }

    embedded_logs: set[str] = set()
    hardware_from_log: dict[str, Any] | None = None
    for name, expected_log in _CHECK_LOGS.items():
        check = checks[name]
        expected_fields = {
            "argv",
            "returncode",
            "marker",
            "output_sha256",
            "log",
            "log_sha256",
        }
        if name == "benchmark":
            expected_fields.add("repeats")
        if not isinstance(check, dict) or set(check) != expected_fields:
            raise ExportError(f"qualification check schema differs: {name}")
        if type(check.get("returncode")) is not int or check["returncode"] != 0:
            raise ExportError(f"qualification check is not green: {name}")
        _verify_check_argv(
            name,
            check.get("argv"),
            task,
            _mapping(receipt.get("source"), "embedded receipt source").get("commit"),
            control_argv_suffix=registered.control_argv_suffix,
        )
        if check.get("log") != expected_log:
            raise ExportError(f"qualification log path differs: {name}")
        embedded_relative = (Path("verification") / expected_log).as_posix()
        if embedded_relative not in manifest_records:
            raise ExportError(f"qualification log is absent: {embedded_relative}")
        embedded_logs.add(embedded_relative)
        log_path = bundle / embedded_relative
        try:
            raw = log_path.read_bytes()
            output = raw.decode()
        except (OSError, UnicodeError) as exc:
            raise ExportError(f"cannot read qualification log {name}: {exc}") from exc
        digest = sha256_file(log_path)
        if not isinstance(check.get("log_sha256"), str) or not _SHA256_RE.fullmatch(
            check["log_sha256"]
        ):
            raise ExportError(f"qualification log hash is malformed: {name}")
        if (
            check["log_sha256"] != digest
            or check.get("output_sha256") != digest
            or manifest_records[embedded_relative]["sha256"] != digest
        ):
            raise ExportError(f"qualification log hash differs: {name}")

        expected_marker = expected_markers[name]
        marker = check.get("marker")
        if not isinstance(marker, str) or (
            marker != expected_marker and not marker.startswith(expected_marker + " ")
        ):
            raise ExportError(f"qualification check marker differs: {name}")
        lines = [line.strip() for line in output.splitlines()]
        if name == "benchmark":
            if marker != "EXIT 0":
                raise ExportError("benchmark marker must be EXIT 0")
            repeats = check.get("repeats")
            if (
                type(repeats) is not int
                or repeats < 1
                or repeats != task.get("benchmark_repeats")
            ):
                raise ExportError("benchmark repeat count differs from task contract")
            expected_repetitions = [
                f"=== repetition {index}/{repeats} ==="
                for index in range(1, repeats + 1)
            ]
            positions = [output.find(header) for header in expected_repetitions]
            if (
                any(position < 0 for position in positions)
                or positions != sorted(positions)
                or any(output.count(header) != 1 for header in expected_repetitions)
            ):
                raise ExportError("benchmark log repetition framing differs")
        else:
            matching = [
                line
                for line in lines
                if line == expected_marker or line.startswith(expected_marker + " ")
            ]
            if matching != [marker]:
                raise ExportError(f"qualification marker/log semantics differ: {name}")
            if name in ("faithful_gate", "negative_control"):
                verdicts = [line for line in lines if _VERDICT_RE.match(line)]
                if verdicts != matching:
                    raise ExportError(
                        f"qualification log has contradictory verdicts: {name}"
                    )

        if name == "hardware":
            json_lines: list[dict[str, Any]] = []
            for line in output.splitlines():
                if not line.startswith("{"):
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ExportError("hardware log contains invalid JSON") from exc
                if not isinstance(value, dict):
                    raise ExportError("hardware log JSON record is not an object")
                json_lines.append(value)
            if len(json_lines) != 1:
                raise ExportError("hardware log must contain one JSON record")
            hardware_from_log = json_lines[0]

    environment = _mapping(receipt.get("environment"), "embedded receipt environment")
    hardware = _mapping(environment.get("hardware"), "qualified hardware")
    if hardware_from_log != hardware:
        raise ExportError("qualified hardware differs from hardware log")
    target = _mapping(receipt.get("target"), "embedded receipt target")
    capability_parts = hardware.get("gpu_capability")
    if not isinstance(capability_parts, list) or ".".join(
        str(part) for part in capability_parts
    ) != target.get("compute_capability"):
        raise ExportError("qualified GPU capability differs from receipt target")
    if hardware.get("gpu_name") != target.get("gpu_name"):
        raise ExportError("qualified GPU name differs from receipt target")
    if str(hardware.get("torch_cuda")) != target.get("cuda_version"):
        raise ExportError("qualified CUDA version differs from receipt target")
    return embedded_logs


def _verify_receipt_binding(
    bundle: Path,
    manifest: dict[str, Any],
    records: dict[str, dict[str, Any]],
    contract: dict[str, Any],
    selected: RuntimeProfile,
) -> tuple[dict[str, Any], set[str], set[str]]:
    path = bundle / "verification" / "receipt.json"
    receipt, _raw = _canonical_json_object(path, "embedded qualification receipt")
    schema_version = manifest.get("schema_version")
    if receipt.get("schema_version") != schema_version:
        raise ExportError("unsupported embedded qualification receipt schema")
    if receipt.get("kind") != "enginetailor.release-qualification":
        raise ExportError("embedded qualification receipt has the wrong kind")
    if receipt.get("overall") != "PASS":
        raise ExportError("embedded qualification receipt is not PASS")
    expected_receipt_fields = {
        "schema_version",
        "kind",
        "overall",
        "export_contract_sha256",
        "source",
        "target",
        "runtime",
        "task_contract",
        "control_plane",
        "environment",
        "weights",
        "assets",
        "checks",
    }
    if schema_version in {2, 3}:
        expected_receipt_fields.add("execution_plan")
    if schema_version == 3:
        expected_receipt_fields.add("runtime_abi")
        if "compiler_specializations" in contract:
            expected_receipt_fields.add("compiler_specializations")
        if "provider_plugin" in contract:
            expected_receipt_fields.add("provider_plugin")
    if set(receipt) != expected_receipt_fields:
        raise ExportError("embedded qualification receipt has an invalid schema")

    source = _mapping(manifest.get("source"), "manifest source")
    receipt_source = _mapping(receipt.get("source"), "embedded receipt source")
    if receipt_source.get("commit") != source.get("commit"):
        raise ExportError("embedded receipt source commit differs from manifest")
    if receipt_source.get("tree") != source.get("tree"):
        raise ExportError("embedded receipt source tree differs from manifest")
    contract_source = _mapping(contract.get("source"), "export contract source")
    if receipt_source.get("main_ref") != contract_source.get("main_ref"):
        raise ExportError("embedded receipt main ref differs from export contract")
    if receipt.get("export_contract_sha256") != source.get("export_contract_sha256"):
        raise ExportError("embedded receipt export-contract hash differs")
    if sha256_file(path) != source.get("qualification_receipt_sha256"):
        raise ExportError("embedded qualification receipt hash differs")
    if receipt.get("target") != manifest.get("target"):
        raise ExportError("embedded receipt target differs from manifest")
    if receipt.get("runtime") != manifest.get("runtime"):
        raise ExportError("embedded receipt runtime differs from manifest")
    if schema_version == 3:
        runtime_abi = manifest.get("runtime_abi")
        if (
            runtime_abi != contract.get("runtime_abi")
            or runtime_abi != receipt.get("runtime_abi")
        ):
            raise ExportError("Runtime ABI differs across Capsule bindings")
        try:
            required_abi = RuntimeABI.from_dict(_mapping(runtime_abi, "runtime ABI"))
            CURRENT_RUNTIME_ABI.require_supports(required_abi)
        except RuntimeABIError as exc:
            raise ExportError(f"Runtime ABI is incompatible: {exc}") from exc
        contract_specializations = contract.get("compiler_specializations")
        receipt_specializations = receipt.get("compiler_specializations")
        if contract_specializations is None:
            if receipt_specializations is not None:
                raise ExportError(
                    "receipt has unrequested compiler specializations"
                )
        elif not isinstance(receipt_specializations, dict):
            raise ExportError(
                "embedded compiler-specialization receipt binding is missing"
            )
        contract_plugin = contract.get("provider_plugin")
        receipt_plugin = receipt.get("provider_plugin")
        manifest_plugin = manifest.get("provider_plugin")
        if contract_plugin is None:
            if receipt_plugin is not None or manifest_plugin is not None:
                raise ExportError("receipt has an unrequested provider plugin")
        else:
            wheel_filename = manifest_plugin.get("wheel_filename")
            if not isinstance(wheel_filename, str):
                raise ExportError("provider plugin wheel filename is missing")
            expected_plugin = {
                "wheel_path": "provider-plugin-wheelhouse/" + wheel_filename,
                "wheelhouse_path": "provider-plugin-wheelhouse",
                "statement_path": "provider-plugin.signed.json",
                "trusted_key_path": "provider-plugin-trusted-key.pem",
                **contract_plugin,
            }
            if receipt_plugin != expected_plugin:
                raise ExportError(
                    "provider plugin differs across receipt and export contract"
                )
    if receipt.get("environment") != manifest.get("qualified_environment"):
        raise ExportError("qualified environment differs from embedded receipt")

    weights = _validate_weights(receipt.get("weights"), "embedded receipt weights")
    if weights != manifest.get("weights"):
        raise ExportError("embedded receipt weights differ from manifest")

    embedded_contract, _raw = _canonical_json_object(
        bundle / "verification" / "task-contract.json",
        "embedded task contract",
    )
    task = _mapping(receipt.get("task_contract"), "embedded receipt task contract")
    if set(task) != {
        "base_commit",
        "task_base_sha256",
        "task_sha256",
        "compiled_sha256",
        "gate_module",
        "gate_argv",
        "gate_environment",
        "benchmark_argv",
        "benchmark_environment",
        "benchmark_repeats",
    }:
        raise ExportError("embedded receipt task contract has an invalid schema")
    if not isinstance(task.get("base_commit"), str) or not re.fullmatch(
        r"[0-9a-f]{40,64}", task["base_commit"]
    ):
        raise ExportError("embedded receipt task base commit is malformed")
    evidence = _mapping(contract.get("evidence"), "export contract evidence")
    actual_contract_hash = sha256_file(bundle / "verification" / "task-contract.json")
    if (
        task.get("compiled_sha256") != actual_contract_hash
        or evidence.get("task_contract_sha256") != actual_contract_hash
    ):
        raise ExportError("embedded task-contract hash differs")
    if task.get("task_sha256") != evidence.get("task_sha256"):
        raise ExportError("embedded receipt TASK hash differs from export contract")
    if task.get("task_base_sha256") != evidence.get("task_base_sha256"):
        raise ExportError(
            "embedded receipt task-base hash differs from export contract"
        )
    acceptance = _mapping(
        embedded_contract.get("acceptance"), "embedded task acceptance"
    )
    benchmark = _mapping(embedded_contract.get("benchmark"), "embedded task benchmark")
    expected_task_fields = {
        "gate_module": acceptance.get("gate_module"),
        "gate_argv": acceptance.get("argv"),
        "gate_environment": acceptance.get("environment"),
        "benchmark_argv": benchmark.get("argv"),
        "benchmark_environment": benchmark.get("environment"),
        "benchmark_repeats": benchmark.get("repeats"),
    }
    for key, expected in expected_task_fields.items():
        if task.get(key) != expected:
            raise ExportError(f"embedded receipt task contract differs: {key}")
    embedded_target = _mapping(embedded_contract.get("target"), "embedded task target")
    receipt_target = _mapping(receipt.get("target"), "embedded receipt target")
    for key in ("model", "hardware", "workload"):
        if embedded_target.get(key) != receipt_target.get(key):
            raise ExportError(f"embedded task target differs: {key}")
    if acceptance.get("precision") != receipt_target.get("precision"):
        raise ExportError("embedded task precision differs from receipt target")

    embedded_logs = _verify_check_logs(
        bundle,
        records,
        receipt,
        selected,
        task,
    )
    api_argv = _mapping(receipt.get("checks"), "embedded receipt checks")[
        "api_smoke"
    ].get("argv")
    api_script = (
        api_argv[3]
        if isinstance(api_argv, list)
        and len(api_argv) == 4
        and isinstance(api_argv[3], str)
        else ""
    )
    service = _mapping(manifest.get("service"), "manifest service")
    target = _mapping(manifest.get("target"), "manifest target")
    capacity = service.get("capacity")
    max_len = service.get("max_len")
    served_model_name = target.get("served_model_name")
    if (
        type(capacity) is not int
        or type(max_len) is not int
        or not isinstance(served_model_name, str)
    ):
        raise ExportError("manifest service/target shape is invalid")
    _validate_api_smoke_script(
        api_script,
        schema_version=int(schema_version),
        arch=selected.arch,
        capacity=capacity,
        max_len=max_len,
        served_model_name=served_model_name,
        expected_plan_hash=(
            _mapping(
                receipt.get("execution_plan"),
                "embedded receipt execution_plan",
            ).get("plan_hash")
            if schema_version in {2, 3}
            else None
        ),
        legacy_named_constructor_available=(
            _bundled_engine_supports_named_legacy_constructor(bundle)
            if schema_version == 1
            else None
        ),
        execution_mode=selected.execution_mode,
        provider_plugin=(
            {
                "wheel": str(
                    bundle
                    / _mapping(
                        manifest.get("provider_plugin"),
                        "manifest provider_plugin",
                    )["wheelhouse_path"]
                    / _mapping(
                        manifest.get("provider_plugin"),
                        "manifest provider_plugin",
                    )["wheel_filename"]
                ),
                **{
                    name: _mapping(
                        receipt.get("provider_plugin"),
                        "embedded receipt provider_plugin",
                    )[name]
                    for name in (
                        "sha256",
                        "distribution",
                        "version",
                        "module",
                        "model_plan_attribute",
                        "engine_provider_attribute",
                    )
                },
            }
            if selected.execution_mode == "engine-provider"
            else None
        ),
    )

    assets = receipt.get("assets")
    if not isinstance(assets, list):
        raise ExportError("embedded receipt assets must be a list")
    runtime_assets: set[str] = set()
    materialized_assets: set[str] = set()
    for record in assets:
        if not isinstance(record, dict) or set(record) != {
            "path",
            "role",
            "size",
            "sha256",
        }:
            raise ExportError("embedded qualification asset has an invalid schema")
        relative = ensure_relative_path(
            str(record.get("path", "")), label="embedded qualification asset"
        )
        allowed_roots = (
            Path("assets/vendor/deep_gemm_enginetailor"),
            Path("assets/vendor/sgl_jit"),
            _COMPILER_ASSET_ROOT,
        )
        if not any(
            relative == root or root in relative.parents for root in allowed_roots
        ):
            raise ExportError(f"embedded qualification asset is unsafe: {relative}")
        is_compiler_asset = (
            relative == _COMPILER_ASSET_ROOT
            or _COMPILER_ASSET_ROOT in relative.parents
        )
        if is_compiler_asset:
            materialized_path = relative.relative_to(_COMPILER_ASSET_ROOT).as_posix()
            expected_receipt_role = (
                "compiler-specialization-manifest"
                if materialized_path == _COMPILER_MANIFEST.as_posix()
                else "compiler-specialization-artifact"
            )
        else:
            materialized_path = Path("runtime", *relative.parts[1:]).as_posix()
            expected_receipt_role = "derived-runtime"
        if materialized_path in materialized_assets:
            raise ExportError(
                f"duplicate embedded qualification asset: {materialized_path}"
            )
        materialized_assets.add(materialized_path)
        if materialized_path.startswith("runtime/"):
            runtime_assets.add(materialized_path)
        materialized = records.get(materialized_path)
        if (
            record.get("role") != expected_receipt_role
            or not materialized
            or materialized["role"] != _expected_role(materialized_path)
            or materialized["size"] != record.get("size")
            or materialized["sha256"] != record.get("sha256")
        ):
            raise ExportError(
                "materialized runtime asset differs from qualification: "
                f"{materialized_path}"
            )
    if "compiler_specializations" in contract:
        binding = _mapping(
            receipt.get("compiler_specializations"),
            "embedded compiler-specialization binding",
        )
        if set(binding) != {
            "manifest_path",
            "manifest_sha256",
            "artifact_root",
            "specialization_ids",
        }:
            raise ExportError(
                "embedded compiler-specialization binding has an invalid schema"
            )
        expected_sha = _mapping(
            contract["compiler_specializations"],
            "export compiler-specialization binding",
        ).get("sha256")
        if (
            binding.get("manifest_path")
            != (_COMPILER_ASSET_ROOT / _COMPILER_MANIFEST).as_posix()
            or binding.get("artifact_root") != _COMPILER_ASSET_ROOT.as_posix()
            or binding.get("manifest_sha256") != expected_sha
            or sha256_file(bundle / _COMPILER_MANIFEST) != expected_sha
        ):
            raise ExportError(
                "embedded compiler-specialization binding differs"
            )
        try:
            specialization_manifest = (
                CompilerSpecializationManifest.from_json_bytes(
                    (bundle / _COMPILER_MANIFEST).read_bytes()
                )
            )
            specialization_manifest.verify_artifacts(bundle)
        except (OSError, CompilerSpecializationError) as exc:
            raise ExportError(
                f"embedded compiler-specialization closure is invalid: {exc}"
            ) from exc
        if specialization_manifest.runtime_abi.to_dict() != manifest.get(
            "runtime_abi"
        ):
            raise ExportError(
                "compiler-specialization Runtime ABI differs from bundle"
            )
        identifiers = [
            specialization.specialization_id
            for specialization in specialization_manifest.specializations
        ]
        if binding.get("specialization_ids") != identifiers:
            raise ExportError(
                "embedded compiler-specialization identifiers differ"
            )
    return receipt, embedded_logs, runtime_assets


def _bundled_execution_plan_summary(
    bundle: Path,
    plan_path: Path,
    *,
    execution_mode: str = "local-engine",
) -> dict[str, Any]:
    """Parse and semantically validate a plan with the exported runtime code."""
    runtime = bundle / "runtime"
    if execution_mode == "engine-provider":
        try:
            raw = plan_path.read_bytes()
            plan = ExecutionPlanEnvelope.from_json_bytes(raw)
            value = json.loads(raw)
            return {
                "plan_hash": plan.plan_hash,
                "target_spec": plan.target.to_dict(),
                "capability_snapshot": value["capability_snapshot"],
                "runtime_environment": value["compatibility"][
                    "runtime_environment"
                ],
            }
        except (OSError, KeyError, TypeError, json.JSONDecodeError, PlanEnvelopeError) as exc:
            raise ExportError(
                f"bundled execution-plan envelope failed: {exc}"
            ) from exc
    elif execution_mode == "local-engine":
        parser_script = (
            "from enginetailor.engine_plan import ExecutionPlan\n"
            "plan=ExecutionPlan.from_json_bytes(path.read_bytes())\n"
            "summary={'plan_hash':plan.plan_hash,"
            "'target_spec':plan.target.to_dict(),"
            "'capability_snapshot':plan.capabilities.to_dict(),"
            "'runtime_environment':plan.model.options.to_dict()}\n"
        )
    else:
        raise ExportError("unsupported execution-plan verifier mode")
    script = (
        "import json,pathlib,sys\n"
        f"runtime=pathlib.Path({str(runtime)!r}).resolve()\n"
        f"path=pathlib.Path({str(plan_path)!r}).resolve()\n"
        "sys.path.insert(0,str(runtime))\n"
        f"{parser_script}"
        "print(json.dumps(summary,sort_keys=True,separators=(',',':')))\n"
    )
    environment = dict(os.environ)
    for key in list(environment):
        if key.startswith("ENGINETAILOR_") or key in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONPYCACHEPREFIX",
        ):
            environment.pop(key, None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=bundle.parent,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = result.stdout.splitlines()
    if result.returncode != 0 or len(lines) != 1:
        detail = (result.stdout + result.stderr).strip()[-800:]
        raise ExportError(f"bundled execution-plan parser failed: {detail}")
    try:
        summary = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise ExportError("bundled execution-plan parser emitted invalid JSON") from exc
    return _mapping(summary, "bundled execution-plan summary")


def _verify_execution_plan_binding(
    bundle: Path,
    manifest: dict[str, Any],
    records: dict[str, dict[str, Any]],
    contract: dict[str, Any],
    receipt: dict[str, Any],
) -> None:
    """Verify V2's plan across file, manifest, contract, receipt, and target."""
    schema_version = manifest.get("schema_version")
    if schema_version == 1:
        if any("execution_plan" in value for value in (manifest, contract, receipt)):
            raise ExportError("schema V1 must not carry an execution plan")
        return
    if schema_version not in {2, 3}:
        raise ExportError("unsupported execution-plan binding schema")

    metadata = _mapping(manifest.get("execution_plan"), "manifest execution_plan")
    if set(metadata) != {"path", "plan_hash", "sha256"}:
        raise ExportError("manifest execution_plan has an invalid schema")
    if metadata.get("path") != "config/execution-plan.json":
        raise ExportError("manifest execution_plan path is invalid")
    plan_path = bundle / "config" / "execution-plan.json"
    record = records.get("config/execution-plan.json")
    if (
        record is None
        or record.get("sha256") != metadata.get("sha256")
        or sha256_file(plan_path) != metadata.get("sha256")
    ):
        raise ExportError("execution-plan file hash differs from manifest")
    for owner, value in (
        ("export contract", contract.get("execution_plan")),
        ("qualification receipt", receipt.get("execution_plan")),
    ):
        binding = _mapping(value, f"{owner} execution_plan")
        if set(binding) != {"plan_hash", "sha256"}:
            raise ExportError(f"{owner} execution_plan has an invalid schema")
        if binding != {
            "plan_hash": metadata.get("plan_hash"),
            "sha256": metadata.get("sha256"),
        }:
            raise ExportError(f"{owner} execution_plan differs from manifest")

    descriptor = _mapping(
        manifest.get("profile_descriptor"), "manifest profile descriptor"
    )
    execution_mode = descriptor.get("execution_mode", "local-engine")
    summary = _bundled_execution_plan_summary(
        bundle,
        plan_path,
        execution_mode=str(execution_mode),
    )
    if summary.get("plan_hash") != metadata.get("plan_hash"):
        raise ExportError("execution-plan semantic hash differs from manifest")
    target_spec = _mapping(summary.get("target_spec"), "execution-plan target_spec")
    target = _mapping(manifest.get("target"), "manifest target")
    service = _mapping(manifest.get("service"), "manifest service")
    runtime = _mapping(manifest.get("runtime"), "manifest runtime")
    expected_target_fields = {
        "model": target.get("model"),
        "hardware": target.get("hardware"),
        "workload": target.get("workload"),
        "precision": target.get("precision"),
        "served_model_name": target.get("served_model_name"),
        "arch": runtime.get("arch"),
        "capacity": service.get("capacity"),
        "max_len": service.get("max_len"),
        "device_kind": "cuda",
    }
    for field, expected in expected_target_fields.items():
        if target_spec.get(field) != expected:
            raise ExportError(
                f"execution-plan target differs from export target: {field}"
            )

    capabilities = _mapping(
        summary.get("capability_snapshot"),
        "execution-plan capability_snapshot",
    )
    attributes = _mapping(
        capabilities.get("attributes"), "execution-plan capability attributes"
    )
    expected_attributes = {
        "device_name": target.get("gpu_name"),
        "compute_capability": target.get("compute_capability"),
        "cuda_runtime": target.get("cuda_version"),
    }
    if capabilities.get("device_kind") != "cuda":
        raise ExportError("execution-plan capability device_kind is not cuda")
    for field, expected in expected_attributes.items():
        if attributes.get(field) != expected:
            raise ExportError(f"execution-plan capability differs from target: {field}")

    runtime_environment = _mapping(
        summary.get("runtime_environment"),
        "execution-plan legacy environment",
    )
    if runtime_environment != _mapping(
        runtime.get("environment"), "manifest runtime environment"
    ):
        raise ExportError(
            "execution-plan legacy environment differs from manifest runtime"
        )


def _verify_requirements(
    bundle: Path,
    manifest: dict[str, Any],
    receipt: dict[str, Any],
    selected: RuntimeProfile,
    *,
    source_swiglu_enabled: bool | None = None,
) -> None:
    runtime = _mapping(receipt.get("runtime"), "embedded receipt runtime")
    runtime_environment = _mapping(
        runtime.get("environment"), "embedded receipt runtime environment"
    )
    conditional_roots = (
        set(selected.source_swiglu_distributions)
        if (
            _source_swiglu_enabled(runtime_environment)
            if source_swiglu_enabled is None
            else source_swiglu_enabled
        )
        else set()
    )
    required_roots = set(selected.required_distributions) | conditional_roots
    observed_roots = set(selected.observed_distributions)
    expected_roots = required_roots | observed_roots

    dependencies = manifest.get("dependencies")
    if not isinstance(dependencies, list):
        raise ExportError("manifest dependencies must be a list")
    normalized: list[dict[str, str]] = []
    names: set[str] = set()
    for item in dependencies:
        if not isinstance(item, dict) or set(item) != {"name", "version"}:
            raise ExportError("manifest dependency has an invalid schema")
        name = item.get("name")
        version = item.get("version")
        if (
            not isinstance(name, str)
            or not name
            or "\n" in name
            or "==" in name
            or not isinstance(version, str)
            or not version
            or "\n" in version
            or name in names
        ):
            raise ExportError("manifest dependency name/version is invalid")
        names.add(name)
        normalized.append({"name": name, "version": version})
    if normalized != sorted(normalized, key=lambda item: item["name"]):
        raise ExportError("manifest dependencies are not in canonical name order")
    missing = sorted(required_roots - names)
    if missing:
        raise ExportError("bundle dependency lock is incomplete: " + ", ".join(missing))

    environment = _mapping(receipt.get("environment"), "embedded receipt environment")
    distributions = _mapping(
        environment.get("distributions"), "qualified distributions"
    )
    missing_inventory = sorted(expected_roots - set(distributions))
    if missing_inventory:
        raise ExportError(
            "qualified distribution inventory lacks profile roots: "
            + ", ".join(missing_inventory)
        )
    absent_required = sorted(
        name for name in required_roots if not distributions.get(name)
    )
    if absent_required:
        raise ExportError(
            "qualified required distribution is absent: " + ", ".join(absent_required)
        )
    expected_dependencies: list[dict[str, str]] = []
    for name, version in sorted(distributions.items()):
        if not isinstance(name, str) or not name:
            raise ExportError("qualified distribution name is invalid")
        if version is None:
            continue
        if not isinstance(version, str) or not version:
            raise ExportError(f"qualified distribution version is invalid: {name}")
        expected_dependencies.append({"name": name, "version": version})
    if normalized != expected_dependencies:
        raise ExportError(
            "manifest dependencies differ from the qualified environment closure"
        )
    for item in normalized:
        if distributions.get(item["name"]) != item["version"]:
            raise ExportError(
                f"manifest dependency differs from qualification: {item['name']}"
            )

    expected = "".join(
        f"{item['name']}=={item['version']}\n" for item in normalized
    ).encode()
    path = bundle / _REQUIREMENTS_PATH
    try:
        actual = path.read_bytes()
    except OSError as exc:
        raise ExportError(f"cannot read runtime requirements: {exc}") from exc
    if actual != expected:
        raise ExportError("runtime requirements differ from manifest/receipt")


def _source_swiglu_enabled(environment: object) -> bool:
    if not isinstance(environment, dict):
        return True
    return (
        environment.get("ENGINETAILOR_BP_SRC_SWIGLU", "1") != "0"
        and environment.get("ENGINETAILOR_LLAMA_PP_SRC_SWIGLU", "1") != "0"
    )


def _bound_source_swiglu_enabled(
    bundle: Path,
    manifest: dict[str, Any],
    selected: RuntimeProfile,
) -> bool | None:
    """Return V2's typed source-SwiGLU decision; V1 remains environment-bound."""
    if selected.execution_mode == "engine-provider":
        return False
    if manifest.get("schema_version") == 1:
        return None
    plan, _raw = _canonical_json_object(
        bundle / "config" / "execution-plan.json",
        "execution plan",
    )
    model = _mapping(plan.get("model"), "execution-plan model")
    if model.get("kind") == "qwen3":
        value = model.get("source_swiglu_enabled")
        if not isinstance(value, bool):
            raise ExportError(
                "Qwen execution-plan model lacks source_swiglu_enabled"
            )
        return value
    if model.get("kind") == "llama":
        return _source_swiglu_enabled(
            _mapping(model.get("runtime_options"), "Llama legacy options")
        )
    raise ExportError("execution-plan model kind is unsupported")


def _apply_external_cache_environment(
    environment: dict[str, str],
    *,
    working_directory: Path | None = None,
) -> None:
    """Mirror the generated launcher's writable, out-of-bundle cache policy."""
    cache_input = Path(
        environment.get("ENGINETAILOR_CACHE_DIR", "/tmp/enginetailor-cache")
    ).expanduser()
    if working_directory is not None and not cache_input.is_absolute():
        cache_input = working_directory / cache_input
    cache = cache_input.resolve()
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(
            f"cannot create isolated import cache {cache}: {exc}"
        ) from exc
    defaults = {
        "TORCH_EXTENSIONS_DIR": cache / "torch-extensions",
        "TRITON_CACHE_DIR": cache / "triton",
        "CUDA_CACHE_PATH": cache / "cuda",
        "FLASHINFER_WORKSPACE_BASE": cache / "flashinfer-workspace",
        "TVM_FFI_CACHE_DIR": cache / "tvm-ffi",
        "SGLANG_CACHE_DIR": cache / "sglang",
    }
    for name, path in defaults.items():
        environment.setdefault(name, str(path))


def _verify_profile_closure(
    records: dict[str, dict[str, Any]],
    selected: RuntimeProfile,
    receipt: dict[str, Any],
    embedded_logs: set[str],
    runtime_assets: set[str],
    *,
    schema_version: int,
    source_swiglu_enabled: bool | None = None,
) -> None:
    expected_runtime = {
        (Path("runtime") / source).as_posix() for source in selected.source_files
    } | runtime_assets
    actual_runtime = {
        relative for relative in records if relative.startswith("runtime/")
    }
    if actual_runtime != expected_runtime:
        raise ExportError(
            "bundle runtime profile closure differs: "
            f"missing={sorted(expected_runtime - actual_runtime)} "
            f"unexpected={sorted(actual_runtime - expected_runtime)}"
        )
    swiglu_enabled = (
        _source_swiglu_enabled(
            _mapping(receipt.get("runtime"), "embedded receipt runtime").get(
                "environment"
            )
        )
        if source_swiglu_enabled is None
        else source_swiglu_enabled
    )
    has_vendor_runtime = any(
        path.startswith("runtime/vendor/deep_gemm_enginetailor/") for path in runtime_assets
    )
    has_sgl_jit_runtime = any(
        path.startswith("runtime/vendor/sgl_jit/") for path in runtime_assets
    )
    if swiglu_enabled and not has_vendor_runtime:
        raise ExportError("source-fused SwiGLU lacks materialized vendor runtime")
    if not swiglu_enabled and has_vendor_runtime:
        raise ExportError(
            "disabled source-fused SwiGLU unexpectedly includes vendor runtime"
        )
    expects_sgl_jit = selected.name == "qwen3-bf16-c16"
    if expects_sgl_jit != has_sgl_jit_runtime:
        raise ExportError(
            "minimal Qwen profile and materialized SGL JIT runtime disagree"
        )
    if expects_sgl_jit:
        required_sgl_assets = {
            "runtime/vendor/sgl_jit/LICENSE",
            "runtime/vendor/sgl_jit/csrc/elementwise/fused_add_rmsnorm.cuh",
            "runtime/vendor/sgl_jit/csrc/elementwise/kvcache.cuh",
            "runtime/vendor/sgl_jit/csrc/elementwise/qknorm.cuh",
            "runtime/vendor/sgl_jit/csrc/elementwise/rope.cuh",
        }
        missing_sgl_assets = required_sgl_assets - runtime_assets
        has_headers = any(
            path.startswith("runtime/vendor/sgl_jit/include/sgl_kernel/")
            for path in runtime_assets
        )
        if missing_sgl_assets or not has_headers:
            raise ExportError(
                "minimal Qwen SGL JIT asset closure is incomplete: "
                + ", ".join(sorted(missing_sgl_assets))
            )

    static_files = (
        _STATIC_BUNDLE_FILES_V1 if schema_version == 1 else _STATIC_BUNDLE_FILES_V2
    )
    if "compiler_specializations" in receipt:
        static_files = static_files | {_COMPILER_MANIFEST.as_posix()}
    provider_plugin = receipt.get("provider_plugin")
    if provider_plugin is not None:
        # Receipt paths are qualification-local. The immutable bundle path is
        # validated separately and added by the caller through its inventory.
        plugin_records = {
            path for path in records if path.startswith("plugins/wheelhouse/")
        }
        if not plugin_records:
            raise ExportError(
                "provider bundle must contain a locked plugin wheelhouse"
            )
        static_files = static_files | plugin_records | {"config/provider-plugin.json"}
    expected_files = static_files | expected_runtime | embedded_logs
    if set(records) != expected_files:
        raise ExportError(
            "bundle file closure differs: "
            f"missing={sorted(expected_files - set(records))} "
            f"unexpected={sorted(set(records) - expected_files)}"
        )


def _verify_provider_plugin_binding(
    bundle: Path,
    manifest: dict[str, Any],
    records: dict[str, dict[str, Any]],
    contract: dict[str, Any],
    receipt: dict[str, Any],
    selected: RuntimeProfile,
) -> None:
    binding = manifest.get("provider_plugin")
    if selected.execution_mode == "local-engine":
        if binding is not None:
            raise ExportError("local-engine manifest carries a provider plugin")
        return
    if not isinstance(binding, dict) or set(binding) != {
        "statement_path",
        "wheelhouse_path",
        "wheel_filename",
        "sha256",
        "statement_sha256",
        "trusted_key_sha256",
        "key_id",
        "distribution",
        "version",
        "module",
        "model_plan_attribute",
        "engine_provider_attribute",
    }:
        raise ExportError("provider plugin manifest binding is invalid")
    wheelhouse_relative = ensure_relative_path(
        str(binding["wheelhouse_path"]), label="provider plugin wheelhouse path"
    )
    if wheelhouse_relative.as_posix() != "plugins/wheelhouse":
        raise ExportError("provider plugin wheelhouse path is unsafe")
    wheel_filename = binding["wheel_filename"]
    if (
        not isinstance(wheel_filename, str)
        or Path(wheel_filename).name != wheel_filename
        or not wheel_filename.endswith(".whl")
    ):
        raise ExportError("provider plugin wheel filename is unsafe")
    relative = wheelhouse_relative / wheel_filename
    path = bundle / relative
    statement_relative = ensure_relative_path(
        str(binding["statement_path"]), label="signed provider statement path"
    )
    if statement_relative.as_posix() != "config/provider-plugin.json":
        raise ExportError("signed provider statement path is unsafe")
    statement_path = bundle / statement_relative
    record = records.get(relative.as_posix())
    if (
        record is None
        or path.is_symlink()
        or not path.is_file()
        or sha256_file(path) != binding["sha256"]
        or record.get("sha256") != binding["sha256"]
    ):
        raise ExportError("provider plugin wheel differs from its binding")
    statement_record = records.get(statement_relative.as_posix())
    if (
        statement_record is None
        or statement_path.is_symlink()
        or not statement_path.is_file()
        or sha256_file(statement_path) != binding["statement_sha256"]
        or statement_record.get("sha256") != binding["statement_sha256"]
    ):
        raise ExportError("signed provider statement differs from its binding")
    try:
        inspected = inspect_engine_provider_package_bundle(
            statement_path.read_bytes(),
            wheelhouse=bundle / wheelhouse_relative,
        )
    except (OSError, PluginPackageError) as exc:
        raise ExportError(f"signed provider statement is invalid: {exc}") from exc
    entrypoints = {item.kind: item for item in inspected.entrypoints}
    if (
        inspected.wheel.filename != wheel_filename
        or inspected.wheel.sha256 != binding["sha256"]
        or inspected.distribution != binding["distribution"]
        or inspected.version != binding["version"]
        or entrypoints["model_plan"].module != binding["module"]
        or entrypoints["model_plan"].attribute
        != binding["model_plan_attribute"]
        or entrypoints["engine_provider"].module != binding["module"]
        or entrypoints["engine_provider"].attribute
        != binding["engine_provider_attribute"]
    ):
        raise ExportError("signed provider statement semantics differ")
    signed_value = json.loads(statement_path.read_bytes())
    if signed_value["key_id"] != binding["key_id"]:
        raise ExportError("signed provider statement key differs from manifest")
    semantic = {
        name: binding[name]
        for name in binding
        if name
        not in {
            "statement_path",
            "wheelhouse_path",
            "wheel_filename",
        }
    }
    if contract.get("provider_plugin") != semantic:
        raise ExportError("provider plugin contract binding differs")
    expected_receipt = {
        "wheel_path": "provider-plugin-wheelhouse/" + wheel_filename,
        "wheelhouse_path": "provider-plugin-wheelhouse",
        "statement_path": "provider-plugin.signed.json",
        "trusted_key_path": "provider-plugin-trusted-key.pem",
        **semantic,
    }
    if receipt.get("provider_plugin") != expected_receipt:
        raise ExportError("provider plugin receipt binding differs")


def _isolated_import(
    bundle: Path,
    selected: RuntimeProfile,
    runtime_environment: dict[str, Any],
    records_raw: list[dict[str, Any]],
    *,
    source_swiglu_enabled: bool | None = None,
) -> None:
    runtime = bundle / "runtime"
    model_modules = tuple(
        Path(source).with_suffix("").as_posix().replace("/", ".")
        for source in selected.source_files
        if len(Path(source).parts) == 2
        and Path(source).suffix == ".py"
        and (Path(source).stem == "model" or Path(source).stem.startswith("model_"))
    )
    if not model_modules and selected.execution_mode == "local-engine":
        raise ExportError("runtime profile does not identify a model module")
    swiglu_enabled = (
        _source_swiglu_enabled(runtime_environment)
        if source_swiglu_enabled is None
        else source_swiglu_enabled
    )
    dynamic_check = (
        "import enginetailor.backends.dg_swiglu as dg_swiglu\n"
        "assert dg_swiglu.load() is not None, 'source-fused SwiGLU failed to load'\n"
        if swiglu_enabled
        else ""
    )
    entry_import = (
        "import enginetailor.runtime.host as runtime_entry\n"
        if selected.execution_mode == "engine-provider"
        else "import enginetailor.serve_openai as runtime_entry\n"
    )
    script = (
        "import importlib,pathlib,sys\n"
        "assert sys.dont_write_bytecode\n"
        f"root=pathlib.Path({str(runtime)!r}).resolve()\n"
        "sys.path.insert(0,str(root))\n"
        f"{entry_import}"
        f"models=[importlib.import_module(name) for name in {model_modules!r}]\n"
        f"{dynamic_check}"
        "checked=[runtime_entry,*models]\n"
        + ("checked.append(dg_swiglu)\n" if swiglu_enabled else "")
        + "for module in checked:\n"
        " p=pathlib.Path(module.__file__).resolve()\n"
        " assert p.is_relative_to(root),(p,root)\n"
        "print('IMPORT PASS')\n"
    )
    environment = dict(os.environ)
    for key in list(environment):
        if key.startswith("ENGINETAILOR_") or key in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONPYCACHEPREFIX",
            "PYTHONDONTWRITEBYTECODE",
        ):
            environment.pop(key, None)
    if not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in runtime_environment.items()
    ):
        raise ExportError("manifest runtime environment must contain strings")
    environment.update(runtime_environment)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    _apply_external_cache_environment(
        environment,
        working_directory=bundle.parent,
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=bundle.parent,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or result.stdout.splitlines().count("IMPORT PASS") != 1:
        detail = (result.stdout + result.stderr).strip()[-800:]
        raise ExportError(f"isolated runtime import failed: {detail}")
    # Imports must be observationally read-only. This also rejects __pycache__,
    # JIT scratch files, or any mutation of a manifest-covered byte.
    _verify_file_inventory(bundle, records_raw)


def verify_bundle(
    bundle: str | Path,
    *,
    import_check: bool = False,
) -> dict[str, Any]:
    root = Path(bundle).expanduser().resolve()
    if not root.is_dir():
        raise ExportError(f"bundle directory does not exist: {root}")
    manifest, _raw = _load_manifest(root)
    manifest_hash = sha256_file(root / "manifest.json")
    checksum_path = root / "MANIFEST.sha256"
    if checksum_path.is_symlink() or not checksum_path.is_file():
        raise ExportError("MANIFEST.sha256 is missing or symlinked")
    try:
        checksum = checksum_path.read_bytes()
    except (OSError, UnicodeError) as exc:
        raise ExportError(f"cannot read MANIFEST.sha256: {exc}") from exc
    if checksum != f"{manifest_hash}  manifest.json\n".encode():
        raise ExportError("MANIFEST.sha256 does not match manifest.json")

    records, actual_records = _verify_file_inventory(root, manifest.get("files"))
    _verify_launcher_binding(root, manifest)
    selected = _load_profile_descriptor(root, manifest)
    contract = _load_export_contract(root, manifest, selected)
    runtime = _mapping(manifest.get("runtime"), "manifest runtime")

    receipt, embedded_logs, runtime_assets = _verify_receipt_binding(
        root,
        manifest,
        records,
        contract,
        selected,
    )
    _verify_generated_config(root, manifest, contract, receipt)
    _verify_execution_plan_binding(
        root,
        manifest,
        records,
        contract,
        receipt,
    )
    _verify_provider_plugin_binding(
        root,
        manifest,
        records,
        contract,
        receipt,
        selected,
    )
    source_swiglu_enabled = _bound_source_swiglu_enabled(root, manifest, selected)
    _verify_requirements(
        root,
        manifest,
        receipt,
        selected,
        source_swiglu_enabled=source_swiglu_enabled,
    )
    _verify_profile_closure(
        records,
        selected,
        receipt,
        embedded_logs,
        runtime_assets,
        schema_version=int(manifest["schema_version"]),
        source_swiglu_enabled=source_swiglu_enabled,
    )
    _verify_python_closure(root, actual_records, selected)
    _verify_runtime_selector_closure(
        root,
        actual_records,
        schema_version=int(manifest["schema_version"]),
    )

    source = _mapping(manifest.get("source"), "manifest source")
    for key in ("commit", "tree"):
        value = source.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40,64}", value):
            raise ExportError(f"manifest source {key} is malformed")
    for key in ("export_contract_sha256", "qualification_receipt_sha256"):
        value = source.get(key)
        if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
            raise ExportError(f"manifest source {key} is malformed")
    expected_bundle_id = bundle_identity(
        source_tree=str(source.get("tree", "")),
        export_contract_sha256=str(source.get("export_contract_sha256", "")),
        qualification_receipt_sha256=str(
            source.get("qualification_receipt_sha256", "")
        ),
        files=actual_records,
    )
    bundle_id = manifest.get("bundle_id")
    if not isinstance(bundle_id, str) or not _BUNDLE_ID_RE.fullmatch(bundle_id):
        raise ExportError("manifest bundle_id is malformed")
    if bundle_id != expected_bundle_id:
        raise ExportError("manifest bundle_id differs from final file records")

    if import_check:
        _isolated_import(
            root,
            selected,
            _mapping(runtime.get("environment"), "manifest runtime environment"),
            actual_records,
            source_swiglu_enabled=source_swiglu_enabled,
        )
    return manifest


def inspect_bundle(bundle: str | Path) -> dict[str, Any]:
    manifest = verify_bundle(bundle)
    result = {
        "name": manifest["name"],
        "bundle_id": manifest["bundle_id"],
        "source": manifest["source"],
        "target": manifest["target"],
        "runtime": manifest["runtime"],
        "service": manifest["service"],
        "capabilities": manifest["capabilities"],
        "file_count": len(manifest["files"]),
        "code_and_metadata_bytes": sum(record["size"] for record in manifest["files"]),
        "weight_bytes": sum(record["size"] for record in manifest["weights"]["files"]),
    }
    if manifest["schema_version"] in {2, 3}:
        result["execution_plan"] = manifest["execution_plan"]
    if manifest["schema_version"] == 3:
        result["runtime_abi"] = manifest["runtime_abi"]
        if "compiler_specializations" in manifest:
            result["compiler_specializations"] = manifest[
                "compiler_specializations"
            ]
    return result
