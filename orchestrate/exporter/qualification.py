"""Release qualification bound to the final source commit.

Historical RESULT.md files are worker reports, not release certificates.  This
module creates a fresh receipt by checking the exact commit that will be
exported: contract integrity -> oracle guard -> smoke -> faithful gate ->
negative control -> OpenAI route smoke.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from enginetailor.artifacts import (
    CompilerSpecializationError,
    CompilerSpecializationManifest,
)
from enginetailor.engine_plan import (
    RUNTIME_OPTION_NAMES,
    known_arches,
    register_model_plan_plugin,
)
from enginetailor.runtime.abi import CURRENT_RUNTIME_ABI, RuntimeABI, RuntimeABIError
from orchestrate import acceptance_runner
from orchestrate.gate_registry import capability
from orchestrate.task_contract import TaskContractError, verify_compiled_contract

from .common import (
    atomic_directory,
    canonical_json_bytes,
    copy_regular_tree,
    ensure_relative_path,
    file_record,
    sha256_bytes,
    sha256_file,
)
from .contract import ExportError, LoadedSpec, load_execution_plan
from .profiles import RuntimeProfile, profile, profile_for_source
from .source import (
    blob_exists,
    commit_tree,
    detached_worktree,
    read_blob,
    require_ancestor,
    resolve_commit,
    verify_tracked_checkout,
)

RECEIPT_VERSION = 1
_VERDICT_RE = re.compile(r"^(?:GATE|CONTROL) (?:PASS|FAIL)(?:\s|$)")
_RUNTIME_SELECTOR_LITERAL_RE = re.compile(rb"\bENGINETAILOR_[A-Z0-9_]+\b")
_RUNTIME_SELECTOR_TEXT_RE = re.compile(r"\bENGINETAILOR_[A-Z0-9_]+\b")
_DEPLOYMENT_INPUT_NAMES = frozenset({"ENGINETAILOR_MODEL_DIR", "ENGINETAILOR_MODEL_REPO"})
_CONTROL_PATHS = (
    "orchestrate/guard.py",
    "orchestrate/task_contract.py",
    "orchestrate/verify_config.py",
    "orchestrate/acceptance_runner.py",
    "orchestrate/gate_registry.py",
    "orchestrate/export_engine.py",
    "orchestrate/exporter",
)
_COMPILER_ASSET_ROOT = Path("assets/compiler-specializations")
_COMPILER_MANIFEST_RELATIVE = Path("config/compiler-specializations.json")
_COMPILER_ARTIFACT_PREFIX = Path("runtime/compiler-specializations")


def _profile_for_spec(
    spec: LoadedSpec,
    commit: str | None = None,
) -> RuntimeProfile:
    resolved = commit or str(spec.data["source"]["commit"])
    selected = profile_for_source(
        spec.data["profile"],
        schema_version=int(spec.data["schema_version"]),
        source_exists=lambda path: blob_exists(spec.repo, resolved, path),
    )
    if selected.execution_mode == "engine-provider":
        plan = load_execution_plan(spec)
        if plan is None:
            raise ExportError("engine-provider profile lacks an execution plan")
        selected = replace(selected, arch=plan.target.arch)
    return selected


def _runtime_selector_literals(tree: ast.AST) -> set[str]:
    """Return selector names in executable Python literals, excluding docs."""
    docstrings = {
        statement.value
        for owner in ast.walk(tree)
        if isinstance(
            owner,
            (
                ast.Module,
                ast.ClassDef,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        )
        and owner.body
        and isinstance((statement := owner.body[0]), ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    }
    selectors: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node not in docstrings
        ):
            selectors.update(_RUNTIME_SELECTOR_TEXT_RE.findall(node.value))
    return selectors


def _engine_supports_named_legacy_constructor(tree: ast.AST) -> bool:
    for node in getattr(tree, "body", ()):
        if isinstance(node, ast.ClassDef) and node.name == "Engine":
            return any(
                isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name == "from_runtime_environment"
                for child in node.body
            )
    return False


def _source_engine_supports_named_legacy_constructor(
    spec: LoadedSpec,
    commit: str,
) -> bool:
    blob, _mode = read_blob(spec.repo, commit, "enginetailor/serve_openai.py")
    try:
        tree = ast.parse(blob, filename="enginetailor/serve_openai.py")
    except SyntaxError as exc:
        raise ExportError(
            f"cannot inspect source Engine compatibility API: {exc}"
        ) from exc
    return _engine_supports_named_legacy_constructor(tree)


def _run(
    argv: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
) -> tuple[int, str]:
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=dict(environment),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        return 124, output
    return process.returncode, output


def _check(
    name: str,
    argv: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
    expected_marker: str | None,
) -> tuple[dict[str, Any], str]:
    print(f"qualification: {name} ...", flush=True)
    returncode, output = _run(
        argv,
        cwd=cwd,
        environment=environment,
        timeout_seconds=timeout_seconds,
    )
    print(output, end="" if output.endswith("\n") or not output else "\n", flush=True)
    matching = (
        [
            line.strip()
            for line in output.splitlines()
            if line.strip() == expected_marker
            or line.strip().startswith(expected_marker + " ")
        ]
        if expected_marker is not None
        else []
    )
    marker_ok = expected_marker is None or len(matching) == 1
    if expected_marker and expected_marker.startswith(("GATE ", "CONTROL ")):
        verdicts = [
            line.strip()
            for line in output.splitlines()
            if _VERDICT_RE.match(line.strip())
        ]
        marker_ok = marker_ok and verdicts == matching
    if returncode != 0 or not marker_ok:
        tail = " | ".join(output.splitlines()[-4:])
        raise ExportError(
            f"release qualification {name} failed: rc={returncode}, "
            f"expected one {expected_marker!r}; {tail[:500]}"
        )
    return (
        {
            "argv": argv,
            "returncode": returncode,
            "marker": matching[0] if matching else "EXIT 0",
            "output_sha256": sha256_bytes(output.encode()),
        },
        output,
    )


def _benchmark_check(
    argv: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
    repeats: int,
) -> tuple[dict[str, Any], str]:
    outputs: list[str] = []
    for repetition in range(1, repeats + 1):
        record, output = _check(
            f"benchmark[{repetition}/{repeats}]",
            argv,
            cwd=cwd,
            environment=environment,
            timeout_seconds=timeout_seconds,
            expected_marker=None,
        )
        outputs.append(
            f"=== repetition {repetition}/{repeats} ===\n{output}"
        )
        if record["returncode"] != 0:  # defensive; _check already rejects
            raise ExportError(f"benchmark repetition {repetition} failed")
    combined = "".join(outputs)
    return (
        {
            "argv": argv,
            "returncode": 0,
            "marker": "EXIT 0",
            "repeats": repeats,
            "output_sha256": sha256_bytes(combined.encode()),
        },
        combined,
    )


def _clean_environment(
    base: Mapping[str, str],
    *,
    contract_environment: Mapping[str, str],
    runtime_environment: Mapping[str, str],
    model_dir: Path,
    plan_aware: bool = False,
) -> dict[str, str]:
    child = dict(base)
    for key in list(child):
        if (
            key.startswith("ENGINETAILOR_")
            or key in ("PYTHONHOME", "PYTHONPATH")
        ):
            child.pop(key, None)
    overlap = set(contract_environment) & set(runtime_environment)
    conflicts = sorted(
        key
        for key in overlap
        if contract_environment[key] != runtime_environment[key]
    )
    if conflicts:
        raise ExportError(
            "runtime environment conflicts with the task acceptance contract: "
            + ", ".join(conflicts)
        )
    if plan_aware:
        unplanned = sorted(
            key
            for key, value in contract_environment.items()
            if key.startswith("ENGINETAILOR_")
            and key not in {"ENGINETAILOR_MODEL_DIR", "ENGINETAILOR_MODEL_REPO"}
            and runtime_environment.get(key) != value
        )
        if unplanned:
            raise ExportError(
                "task acceptance contract contains selectors outside the "
                "execution plan: " + ", ".join(unplanned)
            )
    child.update(runtime_environment)
    child.update(contract_environment)
    child["ENGINETAILOR_MODEL_DIR"] = str(model_dir)
    return child


def control_plane_fingerprint(repo: Path) -> dict[str, Any]:
    status = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "status",
            "--short",
            "--untracked-files=all",
            "--",
            *_CONTROL_PATHS,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0:
        raise ExportError(f"cannot inspect release control plane: {status.stderr[:300]}")
    if status.stdout.strip():
        changed = ", ".join(
            line[3:].strip() for line in status.stdout.splitlines()[:8]
        )
        raise ExportError(
            "release control plane has uncommitted files; commit and review it "
            f"before qualification: {changed}"
        )
    head = resolve_commit(repo, "HEAD")
    files: list[dict[str, Any]] = []
    for relative_text in _CONTROL_PATHS:
        relative = Path(relative_text)
        candidate = repo / relative
        if candidate.is_dir():
            candidates = sorted(candidate.rglob("*.py"))
        else:
            candidates = [candidate]
        for path in candidates:
            if not path.is_file():
                raise ExportError(f"release control-plane file is missing: {path}")
            files.append(
                {
                    "path": path.relative_to(repo).as_posix(),
                    "sha256": sha256_file(path),
                }
            )
    return {"commit": head, "files": files}


def _model_candidates(
    model_dir: Path,
    *,
    allowed_model_types: tuple[str, ...],
) -> list[Path]:
    required = [model_dir / "config.json", model_dir / "tokenizer.json"]
    missing = [path.name for path in required if not path.is_file()]
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        missing.append("*.safetensors")
    if missing:
        raise ExportError(
            f"model directory lacks release inputs ({', '.join(missing)}): {model_dir}"
        )
    unsafe = [
        path.name
        for path in required + shards
        if path.is_symlink() or not path.is_file()
    ]
    if unsafe:
        raise ExportError(
            "model release inputs must be regular non-symlink files: "
            + ", ".join(unsafe)
        )
    try:
        config = json.loads(required[0].read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot parse model config.json: {exc}") from exc
    model_type = str(config.get("model_type", "")).strip().lower()
    if "*" not in allowed_model_types and model_type not in allowed_model_types:
        raise ExportError(
            f"model config type {model_type!r} is incompatible with runtime "
            f"profile; expected one of {allowed_model_types}"
        )
    return required + shards


def _weight_snapshot(paths: list[Path]) -> dict[str, tuple[int, int, str]]:
    return {
        path.name: (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            sha256_file(path),
        )
        for path in paths
    }


def _weight_inventory(
    paths: list[Path],
    before: dict[str, tuple[int, int, str]],
) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for path in paths:
        pre = before[path.name]
        current = (path.stat().st_size, path.stat().st_mtime_ns)
        if current != pre[:2]:
            raise ExportError(f"model file changed during qualification: {path.name}")
        digest = sha256_file(path)
        after = (path.stat().st_size, path.stat().st_mtime_ns)
        if after != pre[:2] or digest != pre[2]:
            raise ExportError(f"model file changed while hashing: {path.name}")
        inventory.append(
            {"path": path.name, "size": pre[0], "sha256": pre[2]}
        )
    return inventory


def _distribution_versions(
    required: tuple[str, ...],
    observed: tuple[str, ...],
) -> dict[str, str | None]:
    try:
        from packaging.markers import default_environment
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name
    except ImportError as exc:
        raise ExportError(
            "release qualification requires the packaging distribution"
        ) from exc

    versions: dict[str, str | None] = {}
    pending: list[str] = []
    active_extras: dict[str, set[str]] = {}
    missing: list[str] = []
    roots = sorted(set(required) | set(observed))
    required_names = {canonicalize_name(name) for name in required}
    for requested_name in roots:
        name = canonicalize_name(requested_name)
        try:
            distribution = importlib.metadata.distribution(requested_name)
        except importlib.metadata.PackageNotFoundError:
            if name in required_names:
                missing.append(requested_name)
            else:
                versions[name] = None
            continue
        versions[name] = distribution.version
        active_extras.setdefault(name, set())
        pending.append(name)
    if missing:
        raise ExportError(
            "qualification environment lacks runtime distributions: "
            + ", ".join(missing)
        )

    # Freeze the complete active dependency closure, not only the direct roots.
    # Optional backend roots remain present with ``None`` when absent so a
    # deployment cannot silently select a different import-driven fast path.
    marker_environment = default_environment()
    evaluated_contexts: dict[str, set[str]] = {}
    while pending:
        name = pending.pop()
        contexts = {"", *active_extras.get(name, set())}
        already_evaluated = evaluated_contexts.setdefault(name, set())
        new_contexts = contexts - already_evaluated
        if not new_contexts:
            continue
        already_evaluated.update(new_contexts)
        try:
            distribution = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            raise ExportError(
                f"runtime dependency disappeared while resolving closure: {name}"
            )
        for requirement_text in distribution.requires or ():
            requirement = Requirement(requirement_text)
            if requirement.marker is not None and not any(
                requirement.marker.evaluate(
                    {**marker_environment, "extra": extra}
                )
                for extra in new_contexts
            ):
                continue
            dependency = canonicalize_name(requirement.name)
            try:
                dependency_distribution = importlib.metadata.distribution(dependency)
            except importlib.metadata.PackageNotFoundError as exc:
                raise ExportError(
                    f"active runtime dependency is missing: {name} -> {dependency}"
                ) from exc
            version = dependency_distribution.version
            if requirement.specifier and not requirement.specifier.contains(
                version,
                prereleases=True,
            ):
                raise ExportError(
                    "active runtime dependency violates its requirement: "
                    f"{name} requires {requirement}, got {dependency}=={version}"
                )
            existing = versions.get(dependency)
            if existing is not None and existing != version:
                raise ExportError(
                    f"runtime dependency version changed while resolving: {dependency}"
                )
            versions[dependency] = version
            requested_extras = {
                canonicalize_name(extra) for extra in requirement.extras
            }
            known_extras = active_extras.setdefault(dependency, set())
            extras_changed = not requested_extras <= known_extras
            known_extras.update(requested_extras)
            if dependency not in evaluated_contexts or extras_changed:
                pending.append(dependency)
    return dict(sorted(versions.items()))


def _hardware_script() -> str:
    return (
        "import json, platform, torch\n"
        "assert torch.cuda.is_available(), 'CUDA is not available'\n"
        "i=torch.cuda.current_device()\n"
        # Board class rather than the driver's product name: the same three rows as
        # enginetailor/capability.py, inlined because this probe runs in the export venv.
        "def _class(c): return 'sm100' if tuple(c) in ((10,0),(10,1)) else 'sm%d%d'%tuple(c)\n"
        "print(json.dumps({"
        "'python':platform.python_version(),"
        "'platform':platform.platform(),"
        "'torch':torch.__version__,"
        "'torch_cuda':torch.version.cuda,"
        "'gpu_name':_class(torch.cuda.get_device_capability(i)),"
        "'gpu_capability':list(torch.cuda.get_device_capability(i)),"
        "'gpu_index':i"
        "},sort_keys=True))\n"
        "print('HARDWARE PASS')\n"
    )


def _platform_identity() -> dict[str, Any]:
    libc_name, libc_version = platform.libc_ver()
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "libc": [libc_name, libc_version],
        "python_implementation": platform.python_implementation(),
        "python_cache_tag": sys.implementation.cache_tag,
        "python_soabi": sysconfig.get_config_var("SOABI"),
    }


def _api_smoke_script(
    worktree: Path,
    *,
    arch: str,
    model_dir: Path,
    capacity: int,
    max_len: int,
    served_model_name: str,
    execution_plan: Path | None = None,
    execution_plan_hash: str | None = None,
    execution_mode: str = "local-engine",
    provider_plugin: Mapping[str, str] | None = None,
) -> str:
    root = str(worktree)
    if execution_plan is not None:
        if (
            not isinstance(execution_plan_hash, str)
            or not re.fullmatch(r"[0-9a-f]{64}", execution_plan_hash)
        ):
            raise ExportError(
                "V2 qualification API smoke requires an expected plan hash"
            )
        if execution_mode == "engine-provider":
            if provider_plugin is None:
                raise ExportError(
                    "provider qualification API smoke requires plugin metadata"
                )
            required = {
                "wheel",
                "sha256",
                "distribution",
                "version",
                "module",
                "model_plan_attribute",
                "engine_provider_attribute",
            }
            if set(provider_plugin) != required:
                raise ExportError("provider qualification plugin metadata is invalid")
            wheel = provider_plugin["wheel"]
            return (
                "import hashlib,importlib,sys\n"
                f"sys.path.insert(0, {root!r})\n"
                f"plugin_wheel={wheel!r}\n"
                "assert hashlib.sha256(open(plugin_wheel,'rb').read()).hexdigest()=="
                f"{provider_plugin['sha256']!r}\n"
                "sys.path.insert(0,plugin_wheel)\n"
                "from enginetailor.engine_plan import ExecutionPlan,register_model_plan_plugin\n"
                "from enginetailor.plugin_sdk import check_model_plan_plugin\n"
                "from enginetailor.runtime.providers import require_engine_provider_support\n"
                f"bootstrap=importlib.import_module({provider_plugin['module']!r})\n"
                "model_plan=getattr(bootstrap,"
                f"{provider_plugin['model_plan_attribute']!r})\n"
                "provider=getattr(bootstrap,"
                f"{provider_plugin['engine_provider_attribute']!r})\n"
                "register_model_plan_plugin(model_plan)\n"
                f"raw=open({str(execution_plan)!r},'rb').read()\n"
                "plan=ExecutionPlan.from_json_bytes(raw)\n"
                f"assert plan.plan_hash == {execution_plan_hash!r}\n"
                "check_model_plan_plugin(model_plan,capabilities=plan.capabilities,"
                "options=plan.model.options,precision=plan.target.precision).require()\n"
                "assert model_plan.from_dict(plan.model.to_dict())==plan.model\n"
                "require_engine_provider_support(provider,plan)\n"
                f"assert plan.target.served_model_name == {served_model_name!r}\n"
                "assert plan.parallel.provider==provider.name\n"
                "from enginetailor.runtime.contracts import DeploymentPolicy,EngineIdentity\n"
                "from enginetailor.runtime.host import HostedEngineInstance\n"
                "from enginetailor.serve_openai import build_app\n"
                "class ProbeEngine:\n"
                " arch=plan.target.arch\n"
                " model_id=plan.target.served_model_name\n"
                " capacity=plan.target.capacity\n"
                " cbatch=None\n"
                " gpu_pool=None\n"
                " lock=None\n"
                " execution_plan=plan\n"
                " def path_metrics(self): return {'serve_path':'provider-probe'}\n"
                " def close(self): pass\n"
                "probe=HostedEngineInstance(identity=EngineIdentity("
                "capsule_id=plan.plan_hash,bundle_id=plan.plan_hash,"
                "plan_hash=plan.plan_hash,model=plan.target.model),"
                "policy=DeploymentPolicy(),engine=ProbeEngine(),on_close=lambda _id:None)\n"
                "routes={r.path for r in build_app(probe).routes}\n"
                "expected={'/health','/health/live','/health/ready','/metrics',"
                "'/v1/models','/v1/completions','/v1/chat/completions'}\n"
                "assert expected <= routes, sorted(expected-routes)\n"
                "probe.close()\n"
                "print('API SMOKE PASS provider-admission')\n"
            )
        if execution_mode != "local-engine":
            raise ExportError(f"unsupported qualification execution mode: {execution_mode}")
        return (
            "import sys\n"
            f"sys.path.insert(0, {root!r})\n"
            "from enginetailor.engine_plan import ExecutionPlan\n"
            "from enginetailor.serve_openai import Engine,build_app\n"
            f"raw=open({str(execution_plan)!r},'rb').read()\n"
            "plan=ExecutionPlan.from_json_bytes(raw)\n"
            f"assert plan.plan_hash == {execution_plan_hash!r}\n"
            f"engine=Engine.from_plan(plan,model_dir={str(model_dir)!r})\n"
            f"assert engine.model_id == {served_model_name!r}\n"
            "assert engine.execution_plan is not None\n"
            "assert engine.execution_plan.plan_hash == plan.plan_hash\n"
            "sample=list(engine.generate_tokens('Hello',1))\n"
            "assert len(sample) == 1\n"
            "assert sample[0][1] in {'stop','length'}\n"
            "routes={r.path for r in build_app(engine).routes}\n"
            "expected={'/health','/v1/models','/v1/completions',"
            "'/v1/chat/completions'}\n"
            "assert expected <= routes, sorted(expected-routes)\n"
            "if engine.cbatch is not None: engine.cbatch.close()\n"
            "engine.gpu_pool.shutdown(wait=False,cancel_futures=True)\n"
            "print('API SMOKE PASS')\n"
        )
    return (
        "import sys\n"
        f"sys.path.insert(0, {root!r})\n"
        "from enginetailor.serve_openai import Engine,build_app\n"
        "factory=getattr(Engine,'from_runtime_environment',Engine)\n"
        "engine=factory("
        f"{arch!r},{str(model_dir)!r},{max_len!r},{capacity!r})\n"
        f"engine.model_id={served_model_name!r}\n"
        "routes={r.path for r in build_app(engine).routes}\n"
        "expected={'/health','/v1/models','/v1/completions',"
        "'/v1/chat/completions'}\n"
        "assert expected <= routes, sorted(expected-routes)\n"
        f"assert engine.model_id == {served_model_name!r}\n"
        "if engine.cbatch is not None: engine.cbatch.close()\n"
        "engine.gpu_pool.shutdown(wait=False,cancel_futures=True)\n"
        "print('API SMOKE PASS')\n"
    )


def _api_smoke_assignment(tree: ast.Module, name: str) -> ast.Assign:
    matches = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id == name
    ]
    if len(matches) != 1:
        raise ExportError(
            f"qualification API smoke must assign {name!r} exactly once at top level"
        )
    return matches[0]


def _api_smoke_constant(node: ast.AST, label: str) -> str:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise ExportError(f"qualification API smoke {label} must be a string literal")
    return node.value


def _validate_api_smoke_script(
    script: object,
    *,
    schema_version: int,
    arch: str,
    capacity: int,
    max_len: int,
    served_model_name: str,
    expected_plan_hash: str | None = None,
    legacy_named_constructor_available: bool | None = None,
    execution_mode: str = "local-engine",
    provider_plugin: Mapping[str, str] | None = None,
) -> None:
    """Require the exact generated, top-level runtime-construction smoke.

    Receipt hashes are integrity bindings, not signatures.  A verifier must
    therefore reject scripts that merely mention ``Engine.from_plan`` in a
    comment, function, or dead branch while actually constructing a legacy
    engine.  Paths are qualification-local, so they are extracted from the
    parsed canonical shape and then fed back through the generator.

    Schema V1 accepts the two historical constructor spellings in addition to
    the capability-safe current spelling.  This keeps old receipts readable
    without widening schema V2's plan-only lane.
    """
    if not isinstance(script, str) or not script:
        raise ExportError("qualification API smoke script is absent")
    try:
        tree = ast.parse(script, filename="<qualification-api-smoke>")
        path_statement = tree.body[1]
        if not isinstance(path_statement, ast.Expr):
            raise TypeError("sys.path insertion is not a top-level expression")
        path_call = path_statement.value
        if (
            not isinstance(path_call, ast.Call)
            or not isinstance(path_call.func, ast.Attribute)
            or path_call.func.attr != "insert"
            or len(path_call.args) != 2
        ):
            raise ValueError("sys.path insertion has an unexpected shape")
        worktree = _api_smoke_constant(path_call.args[1], "worktree path")

        if schema_version in {2, 3}:
            if (
                not isinstance(expected_plan_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_plan_hash)
            ):
                raise ExportError(
                    "plan-aware qualification API smoke has no bound plan hash"
                )
            raw_assignment = _api_smoke_assignment(tree, "raw")
            raw_call = raw_assignment.value
            if (
                not isinstance(raw_call, ast.Call)
                or not isinstance(raw_call.func, ast.Attribute)
                or raw_call.func.attr != "read"
                or not isinstance(raw_call.func.value, ast.Call)
                or not isinstance(raw_call.func.value.func, ast.Name)
                or raw_call.func.value.func.id != "open"
                or not raw_call.func.value.args
            ):
                raise ValueError("execution-plan read has an unexpected shape")
            plan_path = _api_smoke_constant(
                raw_call.func.value.args[0],
                "execution-plan path",
            )
            if execution_mode == "engine-provider":
                if provider_plugin is None:
                    raise ExportError(
                        "provider API smoke lacks bound plugin metadata"
                    )
                wheel_assignment = _api_smoke_assignment(tree, "plugin_wheel")
                wheel = _api_smoke_constant(
                    wheel_assignment.value,
                    "provider plugin wheel",
                )
                expected_plugin = dict(provider_plugin)
                expected_plugin["wheel"] = wheel
                expected = _api_smoke_script(
                    Path(worktree),
                    arch=arch,
                    model_dir=Path("/unused-provider-model-dir"),
                    capacity=capacity,
                    max_len=max_len,
                    served_model_name=served_model_name,
                    execution_plan=Path(plan_path),
                    execution_plan_hash=expected_plan_hash,
                    execution_mode=execution_mode,
                    provider_plugin=expected_plugin,
                )
                if script != expected:
                    raise ExportError(
                        "provider qualification API smoke is not the canonical lane"
                    )
                return
            if execution_mode != "local-engine":
                raise ExportError("unsupported qualification execution mode")
            engine_assignment = _api_smoke_assignment(tree, "engine")
            if not isinstance(engine_assignment.value, ast.Call):
                raise ValueError("engine assignment is not a call")
            engine_call = engine_assignment.value
            model_keywords = {
                keyword.arg: keyword.value
                for keyword in engine_call.keywords
                if keyword.arg is not None
            }
            model_dir = _api_smoke_constant(
                model_keywords.get("model_dir"),
                "model directory",
            )
            expected = _api_smoke_script(
                Path(worktree),
                arch=arch,
                model_dir=Path(model_dir),
                capacity=capacity,
                max_len=max_len,
                served_model_name=served_model_name,
                execution_plan=Path(plan_path),
                execution_plan_hash=expected_plan_hash,
            )
            if script != expected:
                raise ExportError(
                    "plan-aware qualification API smoke is not the canonical plan lane"
                )
            return

        if schema_version != 1:
            raise ExportError("unsupported qualification API smoke schema")
        if execution_mode != "local-engine":
            raise ExportError("V1 API smoke cannot use an engine provider")
        engine_assignment = _api_smoke_assignment(tree, "engine")
        if not isinstance(engine_assignment.value, ast.Call):
            raise TypeError("engine assignment is not a call")
        engine_call = engine_assignment.value
        if not isinstance(legacy_named_constructor_available, bool):
            raise ExportError(
                "V1 qualification API smoke lacks its Engine API generation"
            )
        if len(engine_call.args) < 2:
            raise ValueError("legacy engine call lacks a model directory")
        model_dir = _api_smoke_constant(
            engine_call.args[1],
            "model directory",
        )
        current = _api_smoke_script(
            Path(worktree),
            arch=arch,
            model_dir=Path(model_dir),
            capacity=capacity,
            max_len=max_len,
            served_model_name=served_model_name,
        )
        historical = current.replace(
            "factory=getattr(Engine,'from_runtime_environment',Engine)\n",
            "",
            1,
        ).replace("engine=factory(", "engine=Engine(", 1)
        named = current.replace(
            "factory=getattr(Engine,'from_runtime_environment',Engine)\n",
            "",
            1,
        ).replace(
            "engine=factory(",
            "engine=Engine.from_runtime_environment(",
            1,
        )
        accepted = {current}
        accepted.add(
            named if legacy_named_constructor_available else historical
        )
        if script not in accepted:
            raise ExportError(
                "V1 qualification API smoke is not a canonical legacy lane"
            )
    except (IndexError, KeyError, TypeError, ValueError, SyntaxError) as exc:
        if isinstance(exc, ExportError):
            raise
        raise ExportError(f"qualification API smoke is malformed: {exc}") from exc


def _write_log(
    root: Path,
    name: str,
    record: dict[str, Any],
    output: str,
) -> dict[str, Any]:
    relative = Path("logs") / f"{name}.log"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output)
    enriched = dict(record)
    enriched["log"] = relative.as_posix()
    enriched["log_sha256"] = sha256_file(path)
    return enriched


def _swiglu_source_enabled(environment: Mapping[str, str]) -> bool:
    # Llama adds a family-local gate on top of the shared source-SwiGLU gate.
    return (
        environment.get("ENGINETAILOR_BP_SRC_SWIGLU", "1") != "0"
        and environment.get("ENGINETAILOR_LLAMA_PP_SRC_SWIGLU", "1") != "0"
    )


def _plan_source_swiglu_enabled(
    execution_plan: Any | None,
    environment: Mapping[str, str],
) -> bool:
    if execution_plan is not None:
        model = getattr(execution_plan, "model", None)
        typed = getattr(model, "source_swiglu_enabled", None)
        if typed is not None:
            return bool(typed)
    return _swiglu_source_enabled(environment)


def _active_observed_distributions(
    selected: RuntimeProfile,
    environment: Mapping[str, str],
    *,
    execution_plan: Any | None = None,
) -> tuple[str, ...]:
    roots = list(selected.observed_distributions)
    source_swiglu_enabled = _plan_source_swiglu_enabled(
        execution_plan,
        environment,
    )
    if source_swiglu_enabled:
        roots.extend(selected.source_swiglu_distributions)
    return tuple(dict.fromkeys(roots))


def _copy_vendor_runtime(source: Path, destination: Path) -> list[Path]:
    """Copy stable DeepGEMM runtime inputs, excluding interpreter/build debris."""
    copied: list[Path] = []
    for candidate in sorted(source.rglob("*")):
        relative = candidate.relative_to(source)
        if candidate.is_symlink():
            raise ExportError(f"vendor runtime contains a symlink: {relative}")
        transient_part = any(
            part in {"__pycache__", ".git", "build", "dist"}
            or part.startswith((".build-", ".dead-"))
            for part in relative.parts
        )
        if transient_part:
            continue
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise ExportError(f"unsupported vendor runtime entry: {relative}")
        if (
            candidate.suffix in {".pyc", ".pyo", ".tmp", ".lock"}
            or candidate.name == ".build.lock"
        ):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate, target)
        copied.append(target)
    if not copied:
        raise ExportError("materialized DeepGEMM runtime contains no stable files")
    return copied


_SGL_JIT_SOURCES = (
    "elementwise/fused_add_rmsnorm.cuh",
    "elementwise/kvcache.cuh",
    "elementwise/qknorm.cuh",
    "elementwise/rope.cuh",
)


def _copy_sgl_jit_runtime(destination: Path) -> list[Path]:
    """Materialize the exact narrow SGL JIT source/header closure."""
    try:
        distribution = importlib.metadata.distribution("sglang")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ExportError(
            "qwen3-bf16-c16 qualification needs the sglang distribution only "
            "as a source provider for its qualified JIT assets"
        ) from exc

    kernel_root = Path(distribution.locate_file("sglang/jit_kernel")).resolve()
    source_files = [
        kernel_root / "csrc" / relative for relative in _SGL_JIT_SOURCES
    ]
    include_root = kernel_root / "include"
    if not include_root.is_dir() or any(not path.is_file() for path in source_files):
        raise ExportError("installed sglang lacks the required JIT kernel assets")

    license_candidates = [
        Path(distribution.locate_file(item)).resolve()
        for item in (distribution.files or ())
        if str(item).endswith(".dist-info/licenses/LICENSE")
    ]
    if len(license_candidates) != 1 or not license_candidates[0].is_file():
        raise ExportError("cannot locate the installed SGLang license")

    copied: list[Path] = []
    inputs = [(license_candidates[0], Path("LICENSE"))]
    inputs.extend(
        (path, Path("csrc") / path.relative_to(kernel_root / "csrc"))
        for path in source_files
    )
    inputs.extend(
        (path, Path("include") / path.relative_to(include_root))
        for path in sorted(include_root.rglob("*"))
        if path.is_file()
    )
    for source, relative in inputs:
        if source.is_symlink():
            raise ExportError(f"SGL JIT source asset is a symlink: {source}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied.append(target)
    return copied


def _copy_compiler_specializations(
    spec: LoadedSpec,
    staging: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Snapshot one target-produced specialization closure into qualification."""
    manifest_path = spec.compiler_specializations
    artifact_root = spec.compiler_artifact_root
    if manifest_path is None and artifact_root is None:
        return [], None
    if manifest_path is None or artifact_root is None:
        raise ExportError("compiler-specialization input is incomplete")
    expected = spec.data["compiler_specializations"]["sha256"]
    try:
        raw = manifest_path.read_bytes()
        manifest = CompilerSpecializationManifest.from_json_bytes(raw)
        manifest.verify_artifacts(artifact_root)
    except (OSError, CompilerSpecializationError) as exc:
        raise ExportError(f"invalid compiler-specialization input: {exc}") from exc
    if sha256_bytes(raw) != expected:
        raise ExportError("compiler-specialization manifest differs from export spec")
    if manifest.runtime_abi.to_dict() != spec.data.get("runtime_abi"):
        raise ExportError(
            "compiler-specialization Runtime ABI differs from qualification"
        )

    snapshot_root = staging / _COMPILER_ASSET_ROOT
    snapshot_manifest = snapshot_root / _COMPILER_MANIFEST_RELATIVE
    snapshot_manifest.parent.mkdir(parents=True, exist_ok=True)
    snapshot_manifest.write_bytes(raw)
    copied = [snapshot_manifest]
    seen: set[str] = set()
    for specialization in manifest.specializations:
        for artifact in specialization.artifacts:
            if artifact.path in seen:
                continue
            seen.add(artifact.path)
            relative = ensure_relative_path(
                artifact.path,
                label="compiler-specialization artifact",
            )
            if _COMPILER_ARTIFACT_PREFIX not in relative.parents:
                raise ExportError(
                    "compiler-specialization artifact is outside the registered "
                    f"runtime namespace: {relative}"
                )
            source = artifact_root / relative
            destination = snapshot_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            copied.append(destination)
    try:
        manifest.verify_artifacts(snapshot_root)
    except CompilerSpecializationError as exc:
        raise ExportError(
            f"snapshotted compiler-specialization artifacts differ: {exc}"
        ) from exc
    records = [
        file_record(
            path,
            relative_to=staging,
            role=(
                "compiler-specialization-manifest"
                if path == snapshot_manifest
                else "compiler-specialization-artifact"
            ),
        )
        for path in sorted(copied)
    ]
    return records, {
        "manifest_path": snapshot_manifest.relative_to(staging).as_posix(),
        "manifest_sha256": expected,
        "artifact_root": _COMPILER_ASSET_ROOT.as_posix(),
        "specialization_ids": [
            specialization.specialization_id
            for specialization in manifest.specializations
        ],
    }


def _validate_runtime_environment(
    spec: LoadedSpec,
    *,
    commit: str,
) -> None:
    selected = _profile_for_spec(spec, commit)
    recognized: set[str] = set()
    executable_selectors: set[str] = set()
    for source_path in selected.source_files:
        blob, _mode = read_blob(spec.repo, commit, source_path)
        recognized.update(
            match.decode() for match in _RUNTIME_SELECTOR_LITERAL_RE.findall(blob)
        )
        if source_path.endswith(".py"):
            try:
                tree = ast.parse(blob, filename=source_path)
            except SyntaxError as exc:
                raise ExportError(
                    f"cannot inspect runtime selectors in {source_path}: {exc}"
                ) from exc
            executable_selectors.update(_runtime_selector_literals(tree))
    unknown = sorted(set(spec.data["runtime"]["environment"]) - recognized)
    if unknown:
        raise ExportError(
            "runtime environment contains knobs unused by the selected commit/"
            f"profile: {', '.join(unknown)}"
        )
    if spec.data["schema_version"] in {2, 3}:
        unmanaged = sorted(
            executable_selectors
            - RUNTIME_OPTION_NAMES
            - _DEPLOYMENT_INPUT_NAMES
        )
        if unmanaged:
            raise ExportError(
                "plan-aware runtime source contains selectors outside the "
                "execution-plan allowlist: " + ", ".join(unmanaged)
            )


def _validate_execution_plan_binding(spec: LoadedSpec, execution_plan: Any) -> None:
    """Bind a plan-aware schema to every duplicated export dimension."""
    if spec.data["schema_version"] not in {2, 3}:
        raise ExportError(
            "execution plans are qualification inputs only in schemas v2/v3"
        )
    selected = profile(spec.data["profile"])
    target = execution_plan.target
    if (
        selected.execution_mode == "local-engine"
        and selected.arch != target.arch
    ):
        raise ExportError(
            "execution plan arch differs from the qualification profile"
        )
    expected_target = spec.data["target"]
    target_bindings = {
        "model": target.model,
        "hardware": target.hardware,
        "workload": target.workload,
        "precision": target.precision,
        "served_model_name": target.served_model_name,
    }
    mismatches = sorted(
        name
        for name, value in target_bindings.items()
        if value != expected_target[name]
    )
    if mismatches:
        raise ExportError(
            "execution plan target differs from export target: " + ", ".join(mismatches)
        )
    service = spec.data["service"]
    if target.capacity != service["capacity"] or target.max_len != service["max_len"]:
        raise ExportError("execution plan target differs from export service shape")
    if target.device_kind != "cuda":
        raise ExportError("plan-aware qualification requires a CUDA execution plan")
    if selected.execution_mode == "engine-provider":
        return
    if execution_plan.capabilities.device_kind != "cuda":
        raise ExportError("plan-aware qualification requires a CUDA execution plan")

    attributes = dict(execution_plan.capabilities.attributes)
    expected_attributes = {
        "device_name": expected_target["gpu_name"],
        "compute_capability": expected_target["compute_capability"],
        "cuda_runtime": expected_target["cuda_version"],
    }
    capability_mismatches = sorted(
        name
        for name, value in expected_attributes.items()
        if attributes.get(name) != value
    )
    if capability_mismatches:
        raise ExportError(
            "execution plan capability snapshot differs from export target: "
            + ", ".join(capability_mismatches)
        )
    if execution_plan.model.options.to_dict() != spec.data["runtime"]["environment"]:
        raise ExportError(
            "execution plan legacy environment differs from export runtime"
        )


def _load_bound_execution_plan(spec: LoadedSpec) -> Any | None:
    selected = profile(spec.data["profile"])
    execution_plan = (
        load_execution_plan(spec, semantic=True)
        if selected.execution_mode == "engine-provider"
        else load_execution_plan(spec)
    )
    if spec.data["schema_version"] == 1:
        if execution_plan is not None:
            raise ExportError("schema v1 must not carry an execution plan")
        return None
    if spec.data["schema_version"] not in {2, 3}:
        raise ExportError("unsupported export schema for qualification")
    if execution_plan is None:
        raise ExportError("plan-aware qualification requires an execution plan")
    if spec.data["schema_version"] == 3:
        try:
            required_abi = RuntimeABI.from_dict(spec.data["runtime_abi"])
            CURRENT_RUNTIME_ABI.require_supports(required_abi)
        except RuntimeABIError as exc:
            raise ExportError(f"Runtime ABI is incompatible: {exc}") from exc
    _validate_execution_plan_binding(spec, execution_plan)
    return execution_plan


def _activate_provider_codec(spec: LoadedSpec) -> None:
    """Import only the hash-bound qualification wheel, then register its codec."""
    selected = profile(spec.data["profile"])
    if selected.execution_mode != "engine-provider":
        return
    if (
        spec.provider_plugin is None
        or spec.provider_plugin_statement is None
        or spec.provider_plugin_trusted_key is None
    ):
        raise ExportError("engine-provider qualification lacks signed plugin inputs")
    binding = spec.data["provider_plugin"]
    wheel = spec.provider_plugin.resolve()
    current_hashes = {
        "sha256": sha256_file(wheel),
        "statement_sha256": sha256_file(spec.provider_plugin_statement),
        "trusted_key_sha256": sha256_file(spec.provider_plugin_trusted_key),
    }
    if any(current_hashes[name] != binding[name] for name in current_hashes):
        raise ExportError("provider plugin trust inputs changed before activation")
    sys.path.insert(0, str(wheel))
    try:
        bootstrap = importlib.import_module(binding["module"])
        origin = Path(str(getattr(bootstrap, "__file__", ""))).resolve()
        if not str(origin).startswith(str(wheel) + os.sep):
            raise ExportError("provider bootstrap resolved outside the bound wheel")
        model_plan = getattr(bootstrap, binding["model_plan_attribute"])
        if getattr(model_plan, "arch", None) not in known_arches():
            register_model_plan_plugin(model_plan)
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"cannot activate provider model-plan codec: {exc}") from exc


def _validate_execution_plan_receipt(
    spec: LoadedSpec,
    receipt: Mapping[str, Any],
) -> Any | None:
    """Validate the qualified sidecar and its exact receipt/spec binding."""
    version = spec.data["schema_version"]
    record = receipt.get("execution_plan")
    if version == 1:
        if "execution_plan" in receipt:
            raise ExportError(
                "schema v1 qualification receipt must not contain execution_plan"
            )
        return None
    if version not in {2, 3}:
        raise ExportError("unsupported export schema for qualification")
    if not isinstance(record, dict) or set(record) != {"plan_hash", "sha256"}:
        raise ExportError(
            "plan-aware qualification receipt has an invalid execution_plan record"
        )
    sidecar = spec.receipt.parent / "execution-plan.json"
    if not sidecar.is_file() or sidecar.is_symlink():
        raise ExportError("qualified execution-plan sidecar is missing or unsafe")
    try:
        raw = sidecar.read_bytes()
    except OSError as exc:
        raise ExportError(f"cannot read qualified execution plan: {exc}") from exc
    if sha256_bytes(raw) != record["sha256"]:
        raise ExportError("qualified execution-plan sidecar hash differs")
    # Offline receipt validation must not activate an external target codec.
    # load_execution_plan() returns the shared envelope for engine-provider
    # profiles and the full built-in plan for local-engine profiles.
    specified_plan = load_execution_plan(spec)
    if specified_plan is None:
        raise ExportError("qualified execution plan has no export-spec binding")
    try:
        execution_plan = type(specified_plan).from_json_bytes(raw)
    except (TypeError, ValueError) as exc:
        raise ExportError(f"qualified execution plan is invalid: {exc}") from exc
    if execution_plan.plan_hash != record["plan_hash"]:
        raise ExportError("qualified execution-plan semantic hash differs")
    binding = spec.data.get("execution_plan")
    differs = (
        record["sha256"] != binding.get("sha256")
        if isinstance(binding, dict)
        else specified_plan.to_json_bytes() != raw
    )
    if differs:
        raise ExportError(
            "qualified execution-plan sidecar differs from the export spec"
        )
    _validate_execution_plan_binding(spec, execution_plan)
    return execution_plan


def qualify(
    spec: LoadedSpec,
    *,
    output: Path,
    model_dir: Path,
    timeout_seconds: float = 3600.0,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Run a fresh release qualification and return ``receipt.json``."""
    if timeout_seconds <= 0:
        raise ExportError("timeout_seconds must be positive")
    _activate_provider_codec(spec)
    execution_plan = _load_bound_execution_plan(spec)
    schema_version = spec.data["schema_version"]
    model_dir = model_dir.expanduser().resolve()
    resolved = resolve_commit(spec.repo, spec.data["source"]["commit"])
    if resolved != spec.data["source"]["commit"]:
        raise ExportError("source.commit is not a canonical full commit id")
    require_ancestor(
        spec.repo,
        resolved,
        spec.data["source"]["main_ref"],
    )
    _validate_runtime_environment(spec, commit=resolved)
    control_plane = control_plane_fingerprint(spec.repo)
    selected_profile = _profile_for_spec(spec, resolved)
    require_ancestor(
        spec.repo,
        control_plane["commit"],
        spec.data["source"]["main_ref"],
    )
    model_files = _model_candidates(
        model_dir,
        allowed_model_types=selected_profile.model_types,
    )
    model_before = _weight_snapshot(model_files)
    distributions = _distribution_versions(
        selected_profile.required_distributions,
        _active_observed_distributions(
            selected_profile,
            spec.data["runtime"]["environment"],
            execution_plan=execution_plan,
        ),
    )

    try:
        archived_contract = json.loads(spec.task_contract.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot read archived task contract: {exc}") from exc
    if archived_contract.get("mode") not in {"v1", "v2", "v3"}:
        raise ExportError(
            "release qualification requires a strict versioned task contract; "
            "legacy run reports are not release evidence"
        )

    output = output.expanduser().resolve()
    with atomic_directory(output) as staging:
        qualified_plan_path: Path | None = None
        if execution_plan is not None:
            qualified_plan_path = staging / "execution-plan.json"
            qualified_plan_path.write_bytes(execution_plan.to_json_bytes())
        provider_plugin: dict[str, str] | None = None
        if spec.provider_plugin is not None:
            wheelhouse_path = staging / "provider-plugin-wheelhouse"
            try:
                copy_regular_tree(spec.provider_plugin.parent, wheelhouse_path)
            except ValueError as exc:
                raise ExportError(
                    f"cannot snapshot provider plugin wheelhouse: {exc}"
                ) from exc
            plugin_path = wheelhouse_path / spec.provider_plugin.name
            statement_path = staging / "provider-plugin.signed.json"
            trusted_key_path = staging / "provider-plugin-trusted-key.pem"
            shutil.copyfile(spec.provider_plugin_statement, statement_path)
            shutil.copyfile(spec.provider_plugin_trusted_key, trusted_key_path)
            binding = spec.data["provider_plugin"]
            snapshot_hashes = {
                "sha256": sha256_file(plugin_path),
                "statement_sha256": sha256_file(statement_path),
                "trusted_key_sha256": sha256_file(trusted_key_path),
            }
            if any(snapshot_hashes[name] != binding[name] for name in snapshot_hashes):
                raise ExportError(
                    "provider plugin trust inputs changed while snapshotting"
                )
            provider_plugin = {
                "wheel": str(plugin_path),
                **{
                    name: binding[name]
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
        with detached_worktree(spec.repo, resolved) as worktree:
            shutil.copyfile(spec.task, worktree / "TASK.md")
            shutil.copyfile(spec.task_contract, worktree / ".task-contract.json")
            shutil.copyfile(spec.task_base, worktree / ".task-base")
            try:
                contract = verify_compiled_contract(
                    worktree / "TASK.md",
                    worktree / ".task-contract.json",
                    repo_root=worktree,
                )
            except TaskContractError as exc:
                raise ExportError(f"release task contract is invalid: {exc}") from exc
            if contract.get("mode") not in {"v1", "v2", "v3"}:
                raise ExportError("release task contract is not strictly versioned")
            contracted_target = contract["target"]
            for key in ("model", "hardware", "workload"):
                if spec.data["target"][key] != contracted_target[key]:
                    raise ExportError(
                        f"export target.{key} differs from the qualified task contract"
                    )
            if (
                spec.data["target"]["precision"]
                != contract["acceptance"]["precision"]
            ):
                raise ExportError(
                    "export target.precision differs from the qualified gate"
                )
            if (
                contract["acceptance"]["gate_module"]
                not in selected_profile.gate_modules
            ):
                raise ExportError(
                    f"runtime profile {selected_profile.name} cannot be qualified "
                    f"by {contract['acceptance']['gate_module']}"
                )

            acceptance_argv, contract_environment, config = (
                acceptance_runner.command(
                    worktree,
                    python_executable=sys.executable,
                )
            )
            child_environment = _clean_environment(
                os.environ if environ is None else environ,
                contract_environment=contract_environment,
                runtime_environment=spec.data["runtime"]["environment"],
                model_dir=model_dir,
                plan_aware=schema_version in {2, 3},
            )
            checks: dict[str, Any] = {}

            guard_record, guard_output = _check(
                "guard",
                [
                    sys.executable,
                    str(spec.repo / "orchestrate" / "guard.py"),
                    resolved,
                    "--worktree",
                    str(worktree),
                    "--warnings-as-errors",
                ],
                cwd=spec.repo,
                environment=child_environment,
                timeout_seconds=min(timeout_seconds, 300),
                expected_marker="guard: PASS",
            )
            checks["guard"] = _write_log(
                staging, "guard", guard_record, guard_output
            )

            smoke_record, smoke_output = _check(
                "smoke",
                [sys.executable, "-m", "enginetailor.smoke"],
                cwd=worktree,
                environment=child_environment,
                timeout_seconds=min(timeout_seconds, 600),
                expected_marker="SMOKE PASS",
            )
            checks["smoke"] = _write_log(
                staging, "smoke", smoke_record, smoke_output
            )

            registered = capability(str(config["gate_module"]))
            gate_record, gate_output = _check(
                "faithful_gate",
                acceptance_argv,
                cwd=worktree,
                environment=child_environment,
                timeout_seconds=timeout_seconds,
                expected_marker=registered.faithful_marker,
            )
            checks["faithful_gate"] = _write_log(
                staging, "faithful-gate", gate_record, gate_output
            )

            negative_argv = registered.control.resolve(acceptance_argv)
            control_record, control_output = _check(
                "negative_control",
                negative_argv,
                cwd=worktree,
                environment=child_environment,
                timeout_seconds=timeout_seconds,
                expected_marker=registered.control.expected_marker,
            )
            checks["negative_control"] = _write_log(
                staging, "negative-control", control_record, control_output
            )

            benchmark_argv = list(contract["benchmark"]["argv"] or [])
            if not benchmark_argv:
                raise ExportError("strict release contract has no benchmark argv")
            if benchmark_argv[0] in ("python", "python3"):
                benchmark_argv[0] = sys.executable
            benchmark_environment = _clean_environment(
                os.environ if environ is None else environ,
                contract_environment=contract["benchmark"]["environment"],
                runtime_environment=spec.data["runtime"]["environment"],
                model_dir=model_dir,
                plan_aware=schema_version in {2, 3},
            )
            benchmark_record, benchmark_output = _benchmark_check(
                benchmark_argv,
                cwd=worktree,
                environment=benchmark_environment,
                timeout_seconds=timeout_seconds,
                repeats=int(contract["benchmark"]["repeats"]),
            )
            checks["benchmark"] = _write_log(
                staging, "benchmark", benchmark_record, benchmark_output
            )

            api_record, api_output = _check(
                "api_smoke",
                [
                    sys.executable,
                    "-I",
                    "-c",
                    _api_smoke_script(
                        worktree,
                        arch=selected_profile.arch,
                        model_dir=model_dir,
                        capacity=spec.data["service"]["capacity"],
                        max_len=spec.data["service"]["max_len"],
                        served_model_name=spec.data["target"]["served_model_name"],
                        execution_plan=qualified_plan_path,
                        execution_plan_hash=(
                            execution_plan.plan_hash
                            if execution_plan is not None
                            else None
                        ),
                        execution_mode=selected_profile.execution_mode,
                        provider_plugin=provider_plugin,
                    ),
                ],
                cwd=worktree.parent,
                environment=child_environment,
                timeout_seconds=min(timeout_seconds, 300),
                expected_marker="API SMOKE PASS",
            )
            checks["api_smoke"] = _write_log(
                staging, "api-smoke", api_record, api_output
            )

            hardware_record, hardware_output = _check(
                "hardware",
                [sys.executable, "-I", "-c", _hardware_script()],
                cwd=worktree.parent,
                environment=child_environment,
                timeout_seconds=min(timeout_seconds, 120),
                expected_marker="HARDWARE PASS",
            )
            checks["hardware"] = _write_log(
                staging, "hardware", hardware_record, hardware_output
            )
            hardware_lines = [
                line for line in hardware_output.splitlines() if line.startswith("{")
            ]
            if len(hardware_lines) != 1:
                raise ExportError("hardware qualification did not emit one JSON record")
            hardware = json.loads(hardware_lines[0])
            expected_capability = spec.data["target"]["compute_capability"]
            actual_capability = ".".join(
                str(part) for part in hardware["gpu_capability"]
            )
            if actual_capability != expected_capability:
                raise ExportError(
                    "qualified GPU compute capability differs from target: "
                    f"{actual_capability} != {expected_capability}"
                )
            if hardware["gpu_name"] != spec.data["target"]["gpu_name"]:
                raise ExportError(
                    "qualified GPU name differs from target: "
                    f"{hardware['gpu_name']!r} != "
                    f"{spec.data['target']['gpu_name']!r}"
                )
            if str(hardware["torch_cuda"]) != spec.data["target"]["cuda_version"]:
                raise ExportError(
                    "qualified torch CUDA build differs from target: "
                    f"{hardware['torch_cuda']!r} != "
                    f"{spec.data['target']['cuda_version']!r}"
                )

            assets: list[dict[str, Any]] = []
            compiler_assets, compiler_specializations = (
                _copy_compiler_specializations(spec, staging)
            )
            assets.extend(compiler_assets)
            if selected_profile.name == "qwen3-bf16-c16":
                sgl_destination = staging / "assets" / "vendor" / "sgl_jit"
                copied = _copy_sgl_jit_runtime(sgl_destination)
                assets.extend(
                    file_record(path, relative_to=staging, role="derived-runtime")
                    for path in copied
                )
            vendor_source = worktree / "vendor" / "deep_gemm_enginetailor"
            source_swiglu_enabled = _plan_source_swiglu_enabled(
                execution_plan,
                spec.data["runtime"]["environment"],
            )
            if source_swiglu_enabled:
                if not vendor_source.is_dir():
                    raise ExportError(
                        "source-fused SwiGLU is enabled but qualification did not "
                        "materialize vendor/deep_gemm_enginetailor; disable it explicitly "
                        "or qualify in the complete target environment"
                    )
                missing_vendor = [
                    name
                    for name in selected_profile.source_swiglu_distributions
                    if not distributions.get(name)
                ]
                if missing_vendor:
                    raise ExportError(
                        "materialized DeepGEMM runtime lacks pinned dependencies: "
                        + ", ".join(missing_vendor)
                    )
                vendor_destination = (
                    staging / "assets" / "vendor" / "deep_gemm_enginetailor"
                )
                copied = _copy_vendor_runtime(vendor_source, vendor_destination)
                assets.extend(
                    file_record(path, relative_to=staging, role="derived-runtime")
                    for path in copied
                )
            verify_tracked_checkout(worktree, resolved)

        final_model_files = _model_candidates(
            model_dir,
            allowed_model_types=selected_profile.model_types,
        )
        if [path.name for path in final_model_files] != [
            path.name for path in model_files
        ]:
            raise ExportError(
                "model config/tokenizer/shard inventory changed during qualification"
            )
        weights = _weight_inventory(final_model_files, model_before)
        receipt = {
            "schema_version": schema_version,
            "kind": "enginetailor.release-qualification",
            "overall": "PASS",
            "export_contract_sha256": spec.digest,
            "source": {
                "commit": resolved,
                "tree": commit_tree(spec.repo, resolved),
                "main_ref": spec.data["source"]["main_ref"],
            },
            "target": spec.data["target"],
            "runtime": {
                "profile": selected_profile.name,
                "arch": selected_profile.arch,
                "environment": spec.data["runtime"]["environment"],
                "jit_policy": spec.data["runtime"]["jit_policy"],
            },
            "task_contract": {
                "base_commit": spec.task_base.read_text(errors="strict").strip(),
                "task_base_sha256": sha256_file(spec.task_base),
                "task_sha256": sha256_file(spec.task),
                "compiled_sha256": sha256_file(spec.task_contract),
                "gate_module": archived_contract["acceptance"]["gate_module"],
                "gate_argv": archived_contract["acceptance"]["argv"],
                "gate_environment": archived_contract["acceptance"]["environment"],
                "benchmark_argv": archived_contract["benchmark"]["argv"],
                "benchmark_environment": archived_contract["benchmark"]["environment"],
                "benchmark_repeats": archived_contract["benchmark"]["repeats"],
            },
            "control_plane": control_plane,
            "environment": {
                "python": platform.python_version(),
                "platform": _platform_identity(),
                "distributions": distributions,
                "hardware": hardware,
            },
            "weights": {
                "mode": "external",
                "files": weights,
            },
            "assets": assets,
            "checks": checks,
        }
        if schema_version == 3:
            receipt["runtime_abi"] = spec.data["runtime_abi"]
        if provider_plugin is not None:
            receipt["provider_plugin"] = {
                "wheel_path": (
                    "provider-plugin-wheelhouse/" + spec.provider_plugin.name
                ),
                "wheelhouse_path": "provider-plugin-wheelhouse",
                "statement_path": "provider-plugin.signed.json",
                "trusted_key_path": "provider-plugin-trusted-key.pem",
                **{
                    name: spec.data["provider_plugin"][name]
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
                },
            }
        if compiler_specializations is not None:
            receipt["compiler_specializations"] = compiler_specializations
        if execution_plan is not None:
            assert qualified_plan_path is not None
            receipt["execution_plan"] = {
                "plan_hash": execution_plan.plan_hash,
                "sha256": sha256_file(qualified_plan_path),
            }
        (staging / "receipt.json").write_bytes(canonical_json_bytes(receipt))
    return output / "receipt.json"


def validate_receipt(spec: LoadedSpec) -> dict[str, Any]:
    """Validate a receipt and every referenced log/asset without executing it."""
    try:
        raw = spec.receipt.read_bytes()
        receipt = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot read release receipt {spec.receipt}: {exc}") from exc
    if not isinstance(receipt, dict):
        raise ExportError("release receipt must be a JSON object")
    if raw != canonical_json_bytes(receipt):
        raise ExportError("release receipt is not canonical JSON")
    receipt_schema = receipt.get("schema_version")
    if (
        type(receipt_schema) is not int
        or receipt_schema != spec.data["schema_version"]
        or receipt_schema not in {1, 2, 3}
    ):
        raise ExportError("unsupported release receipt schema")
    if receipt.get("kind") != "enginetailor.release-qualification":
        raise ExportError("qualification receipt has the wrong kind")
    if receipt.get("overall") != "PASS":
        raise ExportError("qualification receipt is not PASS")
    if receipt.get("export_contract_sha256") != spec.digest:
        raise ExportError("qualification receipt does not bind this export spec")
    execution_plan = _validate_execution_plan_receipt(spec, receipt)
    source = receipt.get("source")
    if not isinstance(source, dict) or source.get("commit") != spec.data["source"]["commit"]:
        raise ExportError("qualification receipt does not bind source.commit")
    if source.get("main_ref") != "main":
        raise ExportError("qualification receipt is not bound to local main")
    if source.get("tree") != commit_tree(spec.repo, source["commit"]):
        raise ExportError("qualification receipt source tree differs from Git")
    selected_profile = _profile_for_spec(spec, str(source["commit"]))
    runtime = receipt.get("runtime")
    expected_runtime = {
        "profile": spec.data["profile"],
        "arch": selected_profile.arch,
        "environment": spec.data["runtime"]["environment"],
        "jit_policy": spec.data["runtime"]["jit_policy"],
    }
    if runtime != expected_runtime:
        raise ExportError("qualification receipt runtime differs from the spec")
    provider_plugin = receipt.get("provider_plugin")
    if selected_profile.execution_mode == "engine-provider":
        binding = spec.data.get("provider_plugin")
        expected_plugin = {
            "wheel_path": (
                "provider-plugin-wheelhouse/" + spec.provider_plugin.name
            ),
            "wheelhouse_path": "provider-plugin-wheelhouse",
            "statement_path": "provider-plugin.signed.json",
            "trusted_key_path": "provider-plugin-trusted-key.pem",
            **{
                name: binding[name]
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
            },
        }
        if provider_plugin != expected_plugin:
            raise ExportError("qualification provider plugin differs from the spec")
        wheelhouse_sidecar = spec.receipt.parent / "provider-plugin-wheelhouse"
        plugin_sidecar = wheelhouse_sidecar / spec.provider_plugin.name
        statement_sidecar = spec.receipt.parent / "provider-plugin.signed.json"
        trusted_key_sidecar = spec.receipt.parent / "provider-plugin-trusted-key.pem"
        if (
            wheelhouse_sidecar.is_symlink()
            or not wheelhouse_sidecar.is_dir()
            or plugin_sidecar.is_symlink()
            or not plugin_sidecar.is_file()
            or sha256_file(plugin_sidecar) != binding["sha256"]
            or statement_sidecar.is_symlink()
            or not statement_sidecar.is_file()
            or sha256_file(statement_sidecar) != binding["statement_sha256"]
            or trusted_key_sidecar.is_symlink()
            or not trusted_key_sidecar.is_file()
            or sha256_file(trusted_key_sidecar)
            != binding["trusted_key_sha256"]
        ):
            raise ExportError("qualification provider plugin sidecar differs")
    elif provider_plugin is not None:
        raise ExportError("local-engine qualification carries a provider plugin")
    if receipt_schema == 3 and receipt.get("runtime_abi") != spec.data.get(
        "runtime_abi"
    ):
        raise ExportError("qualification receipt Runtime ABI differs from the spec")
    task = receipt.get("task_contract")
    if not isinstance(task, dict):
        raise ExportError("qualification receipt lacks task_contract")
    if task.get("task_sha256") != sha256_file(spec.task):
        raise ExportError("qualification receipt TASK hash differs")
    if task.get("compiled_sha256") != sha256_file(spec.task_contract):
        raise ExportError("qualification receipt contract hash differs")
    if task.get("base_commit") != spec.task_base.read_text(errors="strict").strip():
        raise ExportError("qualification receipt task base differs")
    if task.get("task_base_sha256") != sha256_file(spec.task_base):
        raise ExportError("qualification receipt task base hash differs")
    if receipt.get("target") != spec.data["target"]:
        raise ExportError("qualification receipt target differs from the spec")
    try:
        compiled = json.loads(spec.task_contract.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot re-read task contract: {exc}") from exc
    if task.get("gate_module") not in selected_profile.gate_modules:
        raise ExportError("qualification receipt gate is incompatible with profile")
    if task.get("gate_module") != compiled["acceptance"]["gate_module"]:
        raise ExportError("qualification receipt gate module differs")
    if task.get("gate_argv") != compiled["acceptance"]["argv"]:
        raise ExportError("qualification receipt gate argv differs")
    if task.get("gate_environment") != compiled["acceptance"]["environment"]:
        raise ExportError("qualification receipt gate environment differs")
    if task.get("benchmark_argv") != compiled["benchmark"]["argv"]:
        raise ExportError("qualification receipt benchmark argv differs")
    if task.get("benchmark_environment") != compiled["benchmark"]["environment"]:
        raise ExportError("qualification receipt benchmark environment differs")
    if task.get("benchmark_repeats") != compiled["benchmark"]["repeats"]:
        raise ExportError("qualification receipt benchmark repeats differ")

    control = receipt.get("control_plane")
    if (
        not isinstance(control, dict)
        or not isinstance(control.get("commit"), str)
        or not isinstance(control.get("files"), list)
        or not control["files"]
    ):
        raise ExportError("qualification receipt lacks a control-plane fingerprint")
    control_paths: set[str] = set()
    for record in control["files"]:
        if not isinstance(record, dict):
            raise ExportError("control-plane file record must be an object")
        relative = ensure_relative_path(
            str(record.get("path", "")), label="control-plane file"
        ).as_posix()
        digest = record.get("sha256")
        if (
            relative in control_paths
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ExportError("control-plane fingerprint is malformed")
        control_paths.add(relative)

    environment = receipt.get("environment")
    if not isinstance(environment, dict):
        raise ExportError("qualification receipt lacks environment identity")
    if not isinstance(environment.get("python"), str):
        raise ExportError("qualification receipt lacks Python version")
    platform_identity = environment.get("platform")
    required_platform_fields = {
        "system",
        "machine",
        "libc",
        "python_implementation",
        "python_cache_tag",
        "python_soabi",
    }
    if (
        not isinstance(platform_identity, dict)
        or set(platform_identity) != required_platform_fields
        or not isinstance(platform_identity.get("libc"), list)
        or len(platform_identity["libc"]) != 2
    ):
        raise ExportError("qualification platform identity is malformed")
    distributions = environment.get("distributions")
    expected_distributions = (
        set(selected_profile.required_distributions)
        | set(
            _active_observed_distributions(
                selected_profile,
                spec.data["runtime"]["environment"],
                execution_plan=execution_plan,
            )
        )
    )
    if (
        not isinstance(distributions, dict)
        or not expected_distributions <= set(distributions)
    ):
        raise ExportError("qualification distribution inventory is incomplete")
    if any(
        not distributions.get(name)
        for name in selected_profile.required_distributions
    ):
        raise ExportError("qualification required distribution is absent")
    source_swiglu_enabled = _plan_source_swiglu_enabled(
        execution_plan,
        spec.data["runtime"]["environment"],
    )
    if source_swiglu_enabled and any(
        not distributions.get(name)
        for name in selected_profile.source_swiglu_distributions
    ):
        raise ExportError(
            "qualification source-fused SwiGLU distribution is absent"
        )
    for name, version in distributions.items():
        if version is not None and (
            not isinstance(version, str) or not version.strip()
        ):
            raise ExportError(f"qualification distribution version is invalid: {name}")
    hardware = environment.get("hardware")
    if not isinstance(hardware, dict):
        raise ExportError("qualification receipt lacks hardware identity")
    actual_capability = ".".join(
        str(part) for part in hardware.get("gpu_capability", [])
    )
    if (
        hardware.get("gpu_name") != spec.data["target"]["gpu_name"]
        or actual_capability != spec.data["target"]["compute_capability"]
        or str(hardware.get("torch_cuda")) != spec.data["target"]["cuda_version"]
    ):
        raise ExportError("qualification hardware identity differs from target")

    root = spec.receipt.parent
    checks = receipt.get("checks")
    required_checks = {
        "guard",
        "smoke",
        "faithful_gate",
        "negative_control",
        "benchmark",
        "api_smoke",
        "hardware",
    }
    if not isinstance(checks, dict) or set(checks) != required_checks:
        raise ExportError("qualification receipt has an incomplete check set")
    log_texts: dict[str, str] = {}
    log_paths: set[str] = set()
    for name, check in checks.items():
        if not isinstance(check, dict) or check.get("returncode") != 0:
            raise ExportError(f"qualification check is not green: {name}")
        log_relative = ensure_relative_path(
            str(check.get("log", "")), label=f"{name} log"
        )
        if not log_relative.parts or log_relative.parts[0] != "logs":
            raise ExportError(f"qualification log is outside logs/: {log_relative}")
        if log_relative.as_posix() in log_paths:
            raise ExportError(f"qualification checks share a log: {log_relative}")
        log_paths.add(log_relative.as_posix())
        log_path = root / log_relative
        if not log_path.is_file():
            raise ExportError(f"qualification log is missing: {log_relative}")
        if sha256_file(log_path) != check.get("log_sha256"):
            raise ExportError(f"qualification log hash differs: {log_relative}")
        if check.get("output_sha256") != check.get("log_sha256"):
            raise ExportError(f"qualification output/log hash differs: {name}")
        try:
            log_texts[name] = log_path.read_text()
        except (OSError, UnicodeError) as exc:
            raise ExportError(f"cannot read qualification log {log_relative}: {exc}") from exc

    registered = capability(str(task["gate_module"]))
    expected_markers = {
        "guard": "guard: PASS",
        "smoke": "SMOKE PASS",
        "faithful_gate": registered.faithful_marker,
        "negative_control": registered.control.expected_marker,
        "benchmark": "EXIT 0",
        "api_smoke": "API SMOKE PASS",
        "hardware": "HARDWARE PASS",
    }
    for name, expected in expected_markers.items():
        marker = str(checks[name].get("marker", ""))
        if marker != expected and not marker.startswith(expected + " "):
            raise ExportError(
                f"qualification check marker differs for {name}: {marker!r}"
            )
        if name == "benchmark":
            if checks[name].get("repeats") != task["benchmark_repeats"]:
                raise ExportError("qualification benchmark repeat count differs")
            continue
        matching = [
            line.strip()
            for line in log_texts[name].splitlines()
            if line.strip() == expected or line.strip().startswith(expected + " ")
        ]
        if len(matching) != 1 or matching[0] != marker:
            raise ExportError(
                f"qualification log does not contain exactly its marker: {name}"
            )
        if expected.startswith(("GATE ", "CONTROL ")):
            verdicts = [
                line.strip()
                for line in log_texts[name].splitlines()
                if _VERDICT_RE.match(line.strip())
            ]
            if verdicts != matching:
                raise ExportError(
                    f"qualification log contains contradictory verdicts: {name}"
                )

    expected_gate_argv = list(task["gate_argv"])
    expected_gate_argv[0] = sys.executable
    if checks["faithful_gate"].get("argv") != expected_gate_argv:
        raise ExportError("qualification faithful-gate argv differs")
    if checks["negative_control"].get("argv") != registered.control.resolve(
        expected_gate_argv
    ):
        raise ExportError("qualification negative-control argv differs")
    expected_benchmark_argv = list(task["benchmark_argv"])
    if expected_benchmark_argv[0] in ("python", "python3"):
        expected_benchmark_argv[0] = sys.executable
    if checks["benchmark"].get("argv") != expected_benchmark_argv:
        raise ExportError("qualification benchmark argv differs")
    api_argv = checks["api_smoke"].get("argv")
    if (
        not isinstance(api_argv, list)
        or len(api_argv) != 4
        or not all(isinstance(item, str) for item in api_argv)
        or not Path(api_argv[0]).name.startswith("python")
        or api_argv[1:3] != ["-I", "-c"]
    ):
        raise ExportError("qualification API smoke argv differs")
    _validate_api_smoke_script(
        api_argv[3],
        schema_version=int(spec.data["schema_version"]),
        arch=selected_profile.arch,
        capacity=int(spec.data["service"]["capacity"]),
        max_len=int(spec.data["service"]["max_len"]),
        served_model_name=str(spec.data["target"]["served_model_name"]),
        expected_plan_hash=(
            execution_plan.plan_hash
            if execution_plan is not None
            else None
        ),
        legacy_named_constructor_available=(
            _source_engine_supports_named_legacy_constructor(
                spec,
                str(source["commit"]),
            )
            if spec.data["schema_version"] == 1
            else None
        ),
        execution_mode=selected_profile.execution_mode,
        provider_plugin=(
            {
                **{
                    name: spec.data["provider_plugin"][name]
                    for name in (
                        "sha256",
                        "distribution",
                        "version",
                        "module",
                        "model_plan_attribute",
                        "engine_provider_attribute",
                    )
                },
                "wheel": str(
                    spec.receipt.parent
                    / "provider-plugin-wheelhouse"
                    / spec.provider_plugin.name
                ),
            }
            if selected_profile.execution_mode == "engine-provider"
            else None
        ),
    )

    weights = receipt.get("weights")
    if not isinstance(weights, dict) or weights.get("mode") != "external":
        raise ExportError("qualification weight policy is invalid")
    weight_files = weights.get("files")
    if not isinstance(weight_files, list):
        raise ExportError("qualification weight inventory is invalid")
    weight_names: set[str] = set()
    for record in weight_files:
        if not isinstance(record, dict):
            raise ExportError("qualification weight record must be an object")
        relative = ensure_relative_path(
            str(record.get("path", "")), label="model file"
        )
        name = relative.as_posix()
        digest = record.get("sha256")
        size = record.get("size")
        if (
            len(relative.parts) != 1
            or name in weight_names
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ExportError("qualification weight inventory is malformed")
        weight_names.add(name)
    if (
        not {"config.json", "tokenizer.json"} <= weight_names
        or not any(name.endswith(".safetensors") for name in weight_names)
        or any(
            name not in {"config.json", "tokenizer.json"}
            and not name.endswith(".safetensors")
            for name in weight_names
        )
    ):
        raise ExportError("qualification weight inventory has unexpected files")

    assets = receipt.get("assets")
    if not isinstance(assets, list):
        raise ExportError("qualification receipt assets must be a list")
    for record in assets:
        if not isinstance(record, dict):
            raise ExportError("qualification asset record must be an object")
        relative = ensure_relative_path(
            str(record.get("path", "")), label="qualification asset"
        )
        allowed_roots = (
            Path("assets/vendor/deep_gemm_enginetailor"),
            Path("assets/vendor/sgl_jit"),
            _COMPILER_ASSET_ROOT,
        )
        if not any(
            relative == root or root in relative.parents
            for root in allowed_roots
        ):
            raise ExportError(
                f"qualification asset is outside the registered vendor root: {relative}"
            )
        if (
            "__pycache__" in relative.parts
            or relative.suffix in {".pyc", ".pyo", ".tmp", ".lock"}
            or any(part.startswith((".build-", ".dead-")) for part in relative.parts)
        ):
            raise ExportError(
                f"qualification asset contains transient build state: {relative}"
            )
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ExportError(f"qualification asset is missing or unsafe: {relative}")
        if path.stat().st_size != record.get("size"):
            raise ExportError(f"qualification asset size differs: {relative}")
        if sha256_file(path) != record.get("sha256"):
            raise ExportError(f"qualification asset hash differs: {relative}")
    compiler_binding = receipt.get("compiler_specializations")
    if spec.compiler_specializations is None:
        if compiler_binding is not None:
            raise ExportError(
                "qualification receipt has unrequested compiler specializations"
            )
    else:
        expected_binding = spec.data["compiler_specializations"]
        if not isinstance(compiler_binding, dict) or set(compiler_binding) != {
            "manifest_path",
            "manifest_sha256",
            "artifact_root",
            "specialization_ids",
        }:
            raise ExportError(
                "qualification compiler-specialization binding is malformed"
            )
        if (
            compiler_binding["manifest_path"]
            != (_COMPILER_ASSET_ROOT / _COMPILER_MANIFEST_RELATIVE).as_posix()
            or compiler_binding["manifest_sha256"] != expected_binding["sha256"]
            or compiler_binding["artifact_root"] != _COMPILER_ASSET_ROOT.as_posix()
        ):
            raise ExportError(
                "qualification compiler-specialization binding differs from spec"
            )
        snapshot_root = root / _COMPILER_ASSET_ROOT
        snapshot_manifest = root / compiler_binding["manifest_path"]
        try:
            manifest = CompilerSpecializationManifest.from_json_bytes(
                snapshot_manifest.read_bytes()
            )
            manifest.verify_artifacts(snapshot_root)
        except (OSError, CompilerSpecializationError) as exc:
            raise ExportError(
                f"qualification compiler-specialization closure is invalid: {exc}"
            ) from exc
        if manifest.runtime_abi.to_dict() != spec.data.get("runtime_abi"):
            raise ExportError(
                "qualification compiler-specialization Runtime ABI differs"
            )
        identifiers = [
            specialization.specialization_id
            for specialization in manifest.specializations
        ]
        if compiler_binding["specialization_ids"] != identifiers:
            raise ExportError(
                "qualification compiler-specialization identifiers differ"
            )
    return receipt
