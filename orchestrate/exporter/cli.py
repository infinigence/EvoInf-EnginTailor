"""Command-line facade for release qualification and target export."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from enginetailor.artifacts import ExecutionPlanEnvelope, PlanEnvelopeError
from enginetailor.engine_plan import ExecutionPlan, PlanError
from enginetailor.plugin_sdk import discover_plugin_package
from enginetailor.runtime.abi import CURRENT_RUNTIME_ABI
from orchestrate.task_contract import TaskContractError, verify_compiled_contract

from .builder import build, plan
from .capsule import seal_bundle, verify_capsule
from .contract import ExportError, load_spec, render_spec
from .profiles import PROFILES
from .qualification import qualify
from .release_request import (
    fulfill_provider_plugin_release_request,
    load_provider_plugin_release_request,
)
from .source import GitSourceError, require_ancestor, resolve_commit
from .supply_chain import (
    build_push_and_sign_capsule_release,
    load_ed25519_private_key,
    load_ed25519_public_key,
    materialize_capsule_wheelhouse,
    publish_signed_plugin_package,
    publish_signed_supply_chain,
    read_plugin_package_manifest,
    read_signed_plugin_package,
    read_signed_supply_chain,
    sign_capsule_supply_chain,
    sign_plugin_package,
    verify_capsule_supply_chain,
)
from .verifier import inspect_bundle, verify_bundle

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_QWEN3_BF16_C16_DEFAULTS = {
    "ENGINETAILOR_BP_SRC_SWIGLU": "1",
    "ENGINETAILOR_IDENTICAL_BATCH_FASTPATH": "0",
    "ENGINETAILOR_PREFILL_GEMM": "bf16",
    "ENGINETAILOR_SERVE_BATCHED_PREFILL": "1",
    "ENGINETAILOR_SERVE_PAD_BUCKET": "1",
    "ENGINETAILOR_SERVE_PAD_MAX_RATIO": "2.0",
    "ENGINETAILOR_UNIFORM_INDEX": "0",
}


def _environment(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for assignment in values:
        key, separator, value = assignment.partition("=")
        if not separator or not key:
            raise ExportError(f"--env must be KEY=VALUE, got {assignment!r}")
        if key in result and result[key] != value:
            raise ExportError(f"--env assigns {key} more than once")
        result[key] = value
    return result


def _execution_plan(
    path: Path | None,
    *,
    external: bool = False,
) -> tuple[Path | None, object | None]:
    if path is None:
        return None, None
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ExportError(f"execution plan does not exist: {resolved}")
    try:
        parser = (
            ExecutionPlanEnvelope.from_json_bytes
            if external
            else ExecutionPlan.from_json_bytes
        )
        plan = parser(resolved.read_bytes())
    except (OSError, PlanError, PlanEnvelopeError) as exc:
        raise ExportError(f"invalid execution plan {resolved}: {exc}") from exc
    return resolved, plan


def _write_new(path: Path, text: str) -> None:
    path = path.expanduser().resolve()
    if path.exists():
        raise ExportError(f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-link publication is atomic and fails if another process creates
        # the contract path between the read-only preflight and publication.
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_fixed_profile(
    profile_name: str,
    *,
    model: str,
    hardware: str,
    precision: str,
    capacity: int,
    max_len: int,
    gpu_name: str,
    compute_capability: str,
    cuda_version: str,
) -> None:
    if profile_name != "qwen3-bf16-c16":
        return
    normalized_model = re.sub(r"[^a-z0-9]", "", model.lower())
    failures = []
    if "qwen34b" not in normalized_model:
        failures.append("task model must be Qwen3-4B")
    if "sm100" not in hardware.lower() or "sm100" not in gpu_name.lower():
        failures.append("task/qualified GPU must be SM100")
    if precision.lower() != "bf16":
        failures.append("precision must be bf16")
    if capacity != 16:
        failures.append("service capacity must be 16")
    if max_len != 2048:
        failures.append("service max_len must be 2048")
    if compute_capability != "10.0":
        failures.append("compute capability must be 10.0")
    if cuda_version.split(".", 1)[0] != "13":
        failures.append("torch CUDA build must be CUDA 13.x")
    if failures:
        raise ExportError(
            "qwen3-bf16-c16 is a fixed target profile: " + "; ".join(failures)
        )


def _init(args: argparse.Namespace) -> int:
    if not _NAME_RE.fullmatch(args.name):
        raise ExportError(f"invalid bundle name: {args.name!r}")
    repo = args.repo_root.expanduser().resolve()
    run = args.from_run.expanduser().resolve()
    task_base = run / ".task-base"
    task = run / "TASK.md"
    task_contract = run / ".task-contract.json"
    result = run / "RESULT.md"
    for path in (task_base, task, task_contract, result):
        if not path.is_file():
            raise ExportError(
                f"canonical archived run file is missing: {path}; "
                "legacy RESULT-only runs cannot initialize a release"
            )
    try:
        compiled = verify_compiled_contract(
            task,
            task_contract,
            repo_root=repo,
        )
    except TaskContractError as exc:
        raise ExportError(f"archived task contract is invalid: {exc}") from exc
    if compiled.get("mode") not in {"v1", "v2", "v3"}:
        raise ExportError(
            "release export requires a strict versioned task contract; "
            "legacy runs must be re-qualified with a strict target contract"
        )

    commit = resolve_commit(repo, args.source_ref)
    require_ancestor(repo, commit, args.main_ref)
    archived_base = task_base.read_text(errors="strict").strip()
    resolved_base = resolve_commit(repo, archived_base)
    if archived_base != resolved_base:
        raise ExportError(".task-base must contain one canonical full commit id")
    require_ancestor(repo, resolved_base, commit)
    target = compiled["target"]
    selected_profile = PROFILES[args.profile]
    gate_module = compiled["acceptance"]["gate_module"]
    if gate_module not in selected_profile.gate_modules:
        raise ExportError(
            f"profile {args.profile!r} cannot be qualified by {gate_module!r}; "
            f"expected one of {selected_profile.gate_modules}"
        )
    model = target.get("model")
    hardware = target.get("hardware")
    workload = target.get("workload")
    missing = [
        name
        for name, value in (
            ("model", model),
            ("hardware", hardware),
            ("workload", workload),
        )
        if not value
    ]
    if missing:
        raise ExportError("strict target contract lacks " + ", ".join(missing))
    precision = str(compiled["acceptance"]["precision"])
    _validate_fixed_profile(
        args.profile,
        model=str(model),
        hardware=str(hardware),
        precision=precision,
        capacity=args.capacity,
        max_len=args.max_len,
        gpu_name=args.gpu_name,
        compute_capability=args.compute_capability,
        cuda_version=args.cuda_version,
    )
    for label, override, contracted in (
        ("model", args.model, model),
        ("hardware", args.hardware, hardware),
        ("workload", args.workload, workload),
    ):
        if override is not None and override != contracted:
            raise ExportError(
                f"--{label} cannot relabel the strict task contract "
                f"({override!r} != {contracted!r})"
            )
    output = args.output.expanduser().resolve()
    receipt = (
        args.receipt.expanduser().resolve()
        if args.receipt
        else output.parent / "receipts" / args.name / "receipt.json"
    )
    execution_plan_path, execution_plan = _execution_plan(
        args.execution_plan,
        external=(selected_profile.execution_mode == "engine-provider"),
    )
    acceptance_environment = dict(compiled["acceptance"]["environment"])
    requested_environment = _environment(args.env)
    if execution_plan is None:
        frozen_environment = acceptance_environment
        conflicts = sorted(
            key
            for key in set(frozen_environment) & set(requested_environment)
            if frozen_environment[key] != requested_environment[key]
        )
        if conflicts:
            raise ExportError(
                "runtime --env conflicts with acceptance precision environment: "
                + ", ".join(conflicts)
            )
        frozen_environment.update(requested_environment)
    else:
        if selected_profile.execution_mode == "engine-provider":
            try:
                plan_environment = json.loads(execution_plan_path.read_bytes())[
                    "compatibility"
                ]["runtime_environment"]
            except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ExportError(
                    f"cannot read external plan legacy environment: {exc}"
                ) from exc
        else:
            plan_environment = execution_plan.model.options.to_dict()
        acceptance_conflicts = sorted(
            key
            for key in set(acceptance_environment) & set(plan_environment)
            if acceptance_environment[key] != plan_environment[key]
        )
        if acceptance_conflicts:
            raise ExportError(
                "execution plan conflicts with acceptance precision environment: "
                + ", ".join(acceptance_conflicts)
            )
        requested_conflicts = sorted(
            key
            for key, value in requested_environment.items()
            if plan_environment.get(key) != value
        )
        if requested_conflicts:
            raise ExportError(
                "runtime --env conflicts with execution-plan legacy options: "
                + ", ".join(requested_conflicts)
            )
        frozen_environment = plan_environment
    if args.profile == "qwen3-bf16-c16":
        conflicts = sorted(
            key
            for key, value in _QWEN3_BF16_C16_DEFAULTS.items()
            if key in frozen_environment and frozen_environment[key] != value
        )
        if conflicts:
            raise ExportError(
                "qwen3-bf16-c16 runtime settings are fixed and conflict at: "
                + ", ".join(conflicts)
            )
        if execution_plan is None:
            for key, value in _QWEN3_BF16_C16_DEFAULTS.items():
                frozen_environment.setdefault(key, value)
    rendered = render_spec(
        output=output,
        name=args.name,
        profile_name=args.profile,
        repo=repo,
        commit=commit,
        main_ref=args.main_ref,
        task_base=task_base,
        task=task,
        task_contract=task_contract,
        result=result,
        model=str(model),
        hardware=str(hardware),
        workload=str(workload),
        precision=precision,
        served_model_name=args.served_model_name or args.name,
        gpu_name=args.gpu_name,
        compute_capability=args.compute_capability,
        cuda_version=args.cuda_version,
        host=args.host,
        port=args.port,
        capacity=args.capacity,
        max_len=args.max_len,
        model_mount=args.model_mount,
        receipt=receipt,
        runtime_environment=frozen_environment,
        execution_plan=execution_plan_path,
        runtime_abi=(CURRENT_RUNTIME_ABI if execution_plan_path is not None else None),
        compiler_specializations=args.compiler_specializations,
        compiler_artifact_root=args.compiler_artifact_root,
        provider_plugin=args.provider_plugin,
        provider_plugin_statement=args.provider_plugin_statement,
        provider_plugin_trusted_key=args.provider_plugin_trusted_key,
        provider_plugin_key_id=args.provider_plugin_key_id,
        provider_plugin_distribution=args.provider_plugin_distribution,
        provider_plugin_version=args.provider_plugin_version,
        provider_plugin_module=args.provider_plugin_module,
        provider_model_plan_attribute=args.provider_model_plan_attribute,
        provider_engine_attribute=args.provider_engine_attribute,
    )
    _write_new(output, rendered)
    # Re-parse before reporting success so a renderer/validator drift cannot
    # leave behind a silently-invalid release contract.
    try:
        loaded = load_spec(output)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    print(
        f"export init: PASS — {loaded.path}\n"
        f"source={commit} profile={args.profile} receipt={loaded.receipt}"
    )
    return 0


def _plan(args: argparse.Namespace) -> int:
    loaded = load_spec(args.spec)
    print(json.dumps(plan(loaded), indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def _qualify(args: argparse.Namespace) -> int:
    loaded = load_spec(args.spec)
    if loaded.receipt.name != "receipt.json":
        raise ExportError("qualification.receipt must end in receipt.json")
    model_dir = args.model_dir or os.environ.get("ENGINETAILOR_MODEL_DIR")
    if not model_dir:
        raise ExportError("--model-dir or ENGINETAILOR_MODEL_DIR is required")
    receipt = qualify(
        loaded,
        output=loaded.receipt.parent,
        model_dir=Path(model_dir),
        timeout_seconds=args.timeout_seconds,
    )
    print(f"qualification: PASS — {receipt}")
    return 0


def _build(args: argparse.Namespace) -> int:
    loaded = load_spec(args.spec)
    model_dir = args.model_dir or os.environ.get("ENGINETAILOR_MODEL_DIR")
    if not model_dir:
        raise ExportError("--model-dir or ENGINETAILOR_MODEL_DIR is required")
    output = args.output.expanduser().resolve()
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")

    # A release build never trusts a long-lived, user-writable receipt.  The
    # final commit is qualified again and the private receipt is consumed by
    # the builder in this same process before the temporary directory vanishes.
    with tempfile.TemporaryDirectory(prefix="enginetailor-export-transaction-") as td:
        qualification_root = Path(td) / "qualification"
        transactional = replace(
            loaded,
            receipt=qualification_root / "receipt.json",
        )
        qualify(
            transactional,
            output=qualification_root,
            model_dir=Path(model_dir),
            timeout_seconds=args.timeout_seconds,
        )
        output = build(transactional, output)
    manifest = verify_bundle(output, import_check=True)
    print(
        f"export build: PASS — {output}\n"
        f"bundle_id={manifest['bundle_id']} files={len(manifest['files'])}"
    )
    return 0


def _verify(args: argparse.Namespace) -> int:
    manifest = verify_bundle(args.bundle, import_check=args.import_check)
    print(
        f"export verify: PASS — {Path(args.bundle).resolve()}\n"
        f"bundle_id={manifest['bundle_id']} source={manifest['source']['commit']}"
    )
    return 0


def _inspect(args: argparse.Namespace) -> int:
    print(
        json.dumps(
            inspect_bundle(args.bundle),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return 0


def _seal_capsule(args: argparse.Namespace) -> int:
    output = seal_bundle(args.bundle, args.output)
    descriptor = verify_capsule(output)
    print(
        f"capsule seal: PASS — {output}\n"
        f"capsule_id={descriptor.capsule_id} bundle_id={descriptor.bundle_id}"
    )
    return 0


def _verify_capsule(args: argparse.Namespace) -> int:
    descriptor = verify_capsule(args.capsule)
    print(
        f"capsule verify: PASS — {Path(args.capsule).resolve()}\n"
        f"capsule_id={descriptor.capsule_id} bundle_id={descriptor.bundle_id}"
    )
    return 0


def _sign_capsule_supply_chain(args: argparse.Namespace) -> int:
    signed = sign_capsule_supply_chain(
        args.capsule,
        wheelhouse=args.wheelhouse,
        oci_digest=args.oci_digest,
        key_id=args.key_id,
        private_key=load_ed25519_private_key(args.private_key),
    )
    output = publish_signed_supply_chain(signed, args.output)
    print(
        f"capsule supply-chain sign: PASS — {output}\n"
        f"capsule_id={signed.statement.descriptor.capsule_id} "
        f"key_id={signed.key_id} oci_digest={signed.statement.oci_digest}"
    )
    return 0


def _materialize_wheelhouse(args: argparse.Namespace) -> int:
    output, lock = materialize_capsule_wheelhouse(
        args.capsule,
        args.output,
        index_url=args.index_url,
        python_executable=args.python_executable,
    )
    print(
        f"capsule wheelhouse materialize: PASS — {output}\n"
        f"wheels={len(lock.records)}"
    )
    return 0


def _publish_capsule(args: argparse.Namespace) -> int:
    output, signed = build_push_and_sign_capsule_release(
        args.capsule,
        wheelhouse=args.wheelhouse,
        package_index_url=args.index_url,
        base_image=args.base_image,
        image_reference=args.image,
        platform=args.platform,
        builder_executable=args.builder_executable,
        key_id=args.key_id,
        private_key=load_ed25519_private_key(args.private_key),
        output=args.output,
        max_push_attempts=args.max_push_attempts,
    )
    print(
        f"capsule publish: PASS — {output}\n"
        f"capsule_id={signed.statement.descriptor.capsule_id} "
        f"image={signed.statement.provenance.image_reference} "
        f"digest={signed.statement.oci_digest} key_id={signed.key_id}"
    )
    return 0


def _trusted_keys(values: list[str]) -> dict[str, object]:
    result: dict[str, object] = {}
    for assignment in values:
        key_id, separator, path = assignment.partition("=")
        if not separator or not key_id or not path:
            raise ExportError(
                f"--trusted-key must be KEY_ID=PEM_PATH, got {assignment!r}"
            )
        if key_id in result:
            raise ExportError(f"duplicate trusted key id: {key_id!r}")
        result[key_id] = load_ed25519_public_key(path)
    return result


def _verify_capsule_supply_chain(args: argparse.Namespace) -> int:
    signed = read_signed_supply_chain(args.statement)
    statement = verify_capsule_supply_chain(
        args.capsule,
        signed=signed,
        wheelhouse=args.wheelhouse,
        trust_store=_trusted_keys(args.trusted_key),
    )
    print(
        f"capsule supply-chain verify: PASS — {Path(args.capsule).resolve()}\n"
        f"capsule_id={statement.descriptor.capsule_id} "
        f"key_id={signed.key_id} oci_digest={statement.oci_digest}"
    )
    return 0


def _sign_plugin_package(args: argparse.Namespace) -> int:
    manifest = read_plugin_package_manifest(args.manifest)
    signed = sign_plugin_package(
        manifest,
        key_id=args.key_id,
        private_key=load_ed25519_private_key(args.private_key),
    )
    output = publish_signed_plugin_package(signed, args.output)
    print(
        f"plugin package sign: PASS — {output}\n"
        f"distribution={manifest.distribution} version={manifest.version} "
        f"key_id={signed.key_id} entrypoints={len(manifest.entrypoints)}"
    )
    return 0


def _inspect_provider_release_request(args: argparse.Namespace) -> int:
    request = load_provider_plugin_release_request(args.request)
    print(json.dumps(request.summary(), indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def _fulfill_provider_release_request(args: argparse.Namespace) -> int:
    output, signed = fulfill_provider_plugin_release_request(
        args.request,
        key_id=args.key_id,
        private_key=load_ed25519_private_key(args.private_key),
        output=args.output,
    )
    manifest = signed.manifest
    print(
        f"provider release request fulfill: PASS — {output}\n"
        f"distribution={manifest.distribution} version={manifest.version} "
        f"key_id={signed.key_id} entrypoints={len(manifest.entrypoints)}"
    )
    return 0


def _discover_plugin_package(args: argparse.Namespace) -> int:
    signed = read_signed_plugin_package(args.statement)
    discovered = discover_plugin_package(
        signed,
        wheelhouse=args.wheelhouse,
        trust_store=_trusted_keys(args.trusted_key),
    )
    identities = ",".join(f"{item.kind}:{item.name}" for item in discovered)
    print(
        "plugin package discovery: PASS — "
        f"distribution={signed.manifest.distribution} "
        f"version={signed.manifest.version} key_id={signed.key_id}\n"
        f"entrypoints={identities}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m orchestrate.export_engine",
        description=(
            "qualify one final Git commit and export a target-specific enginetailor runtime"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="create a strict export specification")
    init.add_argument("--name", required=True)
    init.add_argument("--from-run", type=Path, required=True)
    init.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    init.add_argument("--source-ref", default="main")
    init.add_argument("--main-ref", default="main")
    init.add_argument("--profile", required=True, choices=sorted(PROFILES))
    init.add_argument("--model")
    init.add_argument("--hardware")
    init.add_argument("--workload")
    init.add_argument("--served-model-name")
    init.add_argument("--gpu-name", required=True)
    init.add_argument("--compute-capability", required=True)
    init.add_argument("--cuda-version", required=True)
    init.add_argument("--capacity", required=True, type=int)
    init.add_argument("--max-len", required=True, type=int)
    init.add_argument("--host", default="0.0.0.0")
    init.add_argument("--port", default=8000, type=int)
    init.add_argument("--model-mount", default="/models/model")
    init.add_argument(
        "--execution-plan",
        type=Path,
        help=(
            "bind one canonical enginetailor ExecutionPlan and the current Runtime ABI; "
            "emit export schema v3"
        ),
    )
    init.add_argument(
        "--compiler-specializations",
        type=Path,
        help=(
            "bind one canonical target-produced compiler-specialization manifest; "
            "requires --execution-plan and --compiler-artifact-root"
        ),
    )
    init.add_argument(
        "--compiler-artifact-root",
        type=Path,
        help=(
            "root containing every manifest artifact under "
            "runtime/compiler-specializations/"
        ),
    )
    init.add_argument(
        "--provider-plugin",
        type=Path,
        help="bind the exact external EngineProvider wheel (Export-V3 only)",
    )
    init.add_argument("--provider-plugin-statement", type=Path)
    init.add_argument("--provider-plugin-trusted-key", type=Path)
    init.add_argument("--provider-plugin-key-id")
    init.add_argument("--provider-plugin-distribution")
    init.add_argument("--provider-plugin-version")
    init.add_argument("--provider-plugin-module")
    init.add_argument("--provider-model-plan-attribute")
    init.add_argument("--provider-engine-attribute")
    init.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="ENGINETAILOR_NAME=VALUE",
        help="freeze one runtime backend setting (repeatable)",
    )
    init.add_argument("--receipt", type=Path)
    init.add_argument("--output", type=Path, required=True)
    init.set_defaults(func=_init)

    plan_parser = sub.add_parser("plan", help="print the deterministic file plan")
    plan_parser.add_argument("--spec", type=Path, required=True)
    plan_parser.set_defaults(func=_plan)

    qualification = sub.add_parser(
        "qualify",
        help="run guard/smoke/gate/control/API checks on the final source commit",
    )
    qualification.add_argument("--spec", type=Path, required=True)
    qualification.add_argument("--model-dir", type=Path)
    qualification.add_argument("--timeout-seconds", type=float, default=3600.0)
    qualification.set_defaults(func=_qualify)

    build_parser = sub.add_parser(
        "build",
        help="freshly qualify and atomically build one immutable target bundle",
    )
    build_parser.add_argument("--spec", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument("--model-dir", type=Path)
    build_parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    build_parser.set_defaults(func=_build)

    verification = sub.add_parser("verify", help="verify bundle hashes and closure")
    verification.add_argument("bundle", type=Path)
    verification.add_argument(
        "--import-check",
        action="store_true",
        help="also import the selected runtime in an isolated subprocess",
    )
    verification.set_defaults(func=_verify)

    inspection = sub.add_parser("inspect", help="show a verified bundle summary")
    inspection.add_argument("bundle", type=Path)
    inspection.set_defaults(func=_inspect)

    seal = sub.add_parser(
        "seal-capsule",
        help="wrap one verified Export-V3 bundle as an immutable Engine Capsule",
    )
    seal.add_argument("bundle", type=Path)
    seal.add_argument("--output", type=Path, required=True)
    seal.set_defaults(func=_seal_capsule)

    capsule_verify = sub.add_parser(
        "verify-capsule",
        help="verify an Engine Capsule descriptor and its complete payload",
    )
    capsule_verify.add_argument("capsule", type=Path)
    capsule_verify.set_defaults(func=_verify_capsule)

    wheelhouse = sub.add_parser(
        "materialize-wheelhouse",
        help="atomically download the verified Capsule dependency lock as wheels",
    )
    wheelhouse.add_argument("capsule", type=Path)
    wheelhouse.add_argument("--output", type=Path, required=True)
    wheelhouse.add_argument("--index-url", required=True)
    wheelhouse.add_argument(
        "--python-executable",
        type=Path,
        default=Path(sys.executable),
    )
    wheelhouse.set_defaults(func=_materialize_wheelhouse)

    publish = sub.add_parser(
        "publish-capsule",
        help="build/push a verified Capsule and sign the emitted OCI digest",
    )
    publish.add_argument("capsule", type=Path)
    publish.add_argument("--wheelhouse", type=Path, required=True)
    publish.add_argument("--index-url", required=True)
    publish.add_argument("--base-image", required=True)
    publish.add_argument("--image", required=True)
    publish.add_argument("--platform", default="linux/amd64")
    publish.add_argument("--builder-executable", type=Path, required=True)
    publish.add_argument("--max-push-attempts", type=int, default=1)
    publish.add_argument("--key-id", required=True)
    publish.add_argument("--private-key", type=Path, required=True)
    publish.add_argument("--output", type=Path, required=True)
    publish.set_defaults(func=_publish_capsule)

    capsule_sign = sub.add_parser(
        "sign-capsule",
        help=(
            "sign a verified Capsule, exact wheelhouse, and pinned OCI digest "
            "as release evidence"
        ),
    )
    capsule_sign.add_argument("capsule", type=Path)
    capsule_sign.add_argument("--wheelhouse", type=Path, required=True)
    capsule_sign.add_argument("--oci-digest", required=True)
    capsule_sign.add_argument("--key-id", required=True)
    capsule_sign.add_argument("--private-key", type=Path, required=True)
    capsule_sign.add_argument("--output", type=Path, required=True)
    capsule_sign.set_defaults(func=_sign_capsule_supply_chain)

    supply_verify = sub.add_parser(
        "verify-capsule-supply-chain",
        help="verify signed Capsule, wheelhouse, OCI, and trust-key bindings",
    )
    supply_verify.add_argument("capsule", type=Path)
    supply_verify.add_argument("--statement", type=Path, required=True)
    supply_verify.add_argument("--wheelhouse", type=Path, required=True)
    supply_verify.add_argument(
        "--trusted-key",
        action="append",
        default=[],
        metavar="KEY_ID=PEM_PATH",
        required=True,
    )
    supply_verify.set_defaults(func=_verify_capsule_supply_chain)

    plugin_sign = sub.add_parser(
        "sign-plugin-package",
        help="sign one canonical explicit plugin-package manifest",
    )
    plugin_sign.add_argument("manifest", type=Path)
    plugin_sign.add_argument("--key-id", required=True)
    plugin_sign.add_argument("--private-key", type=Path, required=True)
    plugin_sign.add_argument("--output", type=Path, required=True)
    plugin_sign.set_defaults(func=_sign_plugin_package)

    request_inspect = sub.add_parser(
        "inspect-provider-release-request",
        help="validate a target-produced Provider signing request without execution",
    )
    request_inspect.add_argument("request", type=Path)
    request_inspect.set_defaults(func=_inspect_provider_release_request)

    request_fulfill = sub.add_parser(
        "fulfill-provider-release-request",
        help="fulfill one verified Provider request with an external owner key",
    )
    request_fulfill.add_argument("request", type=Path)
    request_fulfill.add_argument("--key-id", required=True)
    request_fulfill.add_argument("--private-key", type=Path, required=True)
    request_fulfill.add_argument("--output", type=Path, required=True)
    request_fulfill.set_defaults(func=_fulfill_provider_release_request)

    plugin_discover = sub.add_parser(
        "discover-plugin-package",
        help="verify and load explicit entrypoints from one signed plugin package",
    )
    plugin_discover.add_argument("--statement", type=Path, required=True)
    plugin_discover.add_argument("--wheelhouse", type=Path, required=True)
    plugin_discover.add_argument(
        "--trusted-key",
        action="append",
        default=[],
        metavar="KEY_ID=PEM_PATH",
        required=True,
    )
    plugin_discover.set_defaults(func=_discover_plugin_package)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (
        ExportError,
        GitSourceError,
        FileExistsError,
        OSError,
        ValueError,
    ) as exc:
        print(f"export: FAIL — {exc}", file=sys.stderr)
        return 1
