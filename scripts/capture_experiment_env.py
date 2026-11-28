#!/usr/bin/env python3
"""Capture an immutable, per-result-cell experiment environment bundle.

This intentionally distinguishes a live capture from historical reconstruction.
Historical mode never probes the current Python/GPU stack: all historical facts
must come from explicit source artifacts supplied with ``--overrides``.

Examples
--------
Live capture (draft until protocol/model fields are completed):

  python scripts/capture_experiment_env.py \
    --run-dir runs/my-run --cell-id qwen-sm100-tg4k \
    --commands-file runs/my-run/commands.txt

Historical reconstruction:

  python scripts/capture_experiment_env.py \
    --mode historical --run-dir runs/my-run --cell-id qwen-sm100-tg4k \
    --overrides evidence/qwen-sm100-tg4k-known-fields.json

Freeze only after all required leaf fields are populated:

  python scripts/capture_experiment_env.py ... --freeze
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SCHEMA = REPO / "docs" / "schemas" / "experiment-manifest.schema.json"
EVIDENCE_FILES = (
    "benchmark.json",
    "commands.txt",
    "packages.txt",
    "hardware.txt",
    "raw-runs.json",
)


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _run(argv: list[str], *, timeout: int = 10) -> str | None:
    try:
        proc = subprocess.run(
            argv,
            cwd=REPO,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (proc.stdout or proc.stderr).strip()
    return text if proc.returncode == 0 and text else None


def _git_sha() -> str | None:
    return _run(["git", "rev-parse", "HEAD"])


def _pkg_version(name: str) -> str | None:
    candidates = {
        "flashinfer": ("flashinfer-python", "flashinfer"),
        "deep_gemm": ("deep-gemm", "deep_gemm"),
        "sgl_kernel": ("sgl-kernel", "sgl_kernel"),
    }.get(name, (name,))
    for candidate in candidates:
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            pass
    return None


def _torch_facts() -> tuple[dict[str, Any], dict[str, Any]]:
    software: dict[str, Any] = {"torch": _pkg_version("torch")}
    hardware: dict[str, Any] = {
        "accelerator": None,
        "gpu_memory_gib": None,
        "compute_capability": None,
        "cuda_runtime": None,
    }
    try:
        import torch

        software["torch"] = str(torch.__version__)
        hardware["cuda_runtime"] = str(torch.version.cuda) if torch.version.cuda else None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            hardware.update(
                {
                    "accelerator": str(props.name),
                    "gpu_memory_gib": round(props.total_memory / (1024**3), 3),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    except Exception:  # noqa: BLE001 - capture must preserve partial evidence
        pass
    return software, hardware


def _nvidia_facts() -> dict[str, Any]:
    query = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,power.limit,"
            "clocks.current.graphics,clocks.current.memory,temperature.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ]
    )
    uuid = _run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", "0"]
    )
    out: dict[str, Any] = {
        "driver": None,
        "power_limit_w": None,
        "clocks_policy": None,
        "temperature_range": None,
        "gpu_uuid_hash": (
            f"sha256:{hashlib.sha256(uuid.encode()).hexdigest()}" if uuid else None
        ),
    }
    if not query:
        return out
    parts = [part.strip() for part in query.split(",")]
    if len(parts) >= 7:
        out.update(
            {
                "accelerator": parts[0] or None,
                "gpu_memory_gib": _mib_to_gib(parts[1]),
                "driver": parts[2] or None,
                "power_limit_w": _float_or_none(parts[3]),
                "clocks_policy": (
                    f"observed graphics={parts[4]} MHz, memory={parts[5]} MHz; "
                    "lock/persistence policy not established"
                ),
                "temperature_range": f"capture point {parts[6]} C",
            }
        )
    return out


def _float_or_none(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _mib_to_gib(value: str) -> float | None:
    number = _float_or_none(value)
    return round(number / 1024, 3) if number is not None else None


def _host_memory_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(float(line.split()[1]) / 1024 / 1024, 3)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cpu_name() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, IndexError):
        pass
    return platform.processor() or None


def _platform_kind() -> str:
    release = platform.release().lower()
    os_release = _read_text(Path("/proc/sys/kernel/osrelease")).lower()
    model = _read_text(Path("/proc/device-tree/model")).lower()
    if "microsoft" in release or "microsoft" in os_release:
        return "wsl2"
    if "jetson" in model or "orin" in model:
        return "jetson"
    if Path("/.dockerenv").exists() or os.environ.get("container"):
        return "container"
    return "native"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _sanitize_text(text: str) -> str:
    """Remove user-specific absolute paths while preserving command meaning."""
    text = text.replace(str(REPO), "$REPO")
    text = re.sub(r"/mnt/[^/\s\"']+/home/[^/\s\"']+", "$HOME", text)
    text = re.sub(r"/Users/[^/\s\"']+", "$HOME", text)
    text = re.sub(r"/home/[^/\s\"']+", "$HOME", text)
    # Data mounts carry site-specific volume labels, so redact the mount point
    # while keeping the path below it (model/dataset layout is reproducible).
    text = re.sub(r"/mnt/[^/\s\"']+", "$DATA", text)
    # A raw GPU UUID identifies the physical host. Substitute the same digest
    # the manifest stores in hardware.gpu_uuid_hash so a reader can still tell
    # which device produced which arm.
    text = re.sub(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
        lambda match: "sha256:"
        + hashlib.sha256(match.group(0).encode("utf-8")).hexdigest(),
        text,
    )
    return text


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize_value(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(child) for child in value]
    if isinstance(value, str):
        return _sanitize_text(value)
    return value


def _artifact_ref(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO))
    except ValueError:
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        return f"external:{resolved.name}:sha256:{digest}"


def _nvcc_version() -> str | None:
    text = _run(["nvcc", "--version"])
    if not text:
        return None
    match = re.search(r"release\s+([^,\s]+)", text)
    return match.group(1) if match else text.splitlines()[-1]


def _empty_protocol() -> dict[str, Any]:
    return {
        key: None
        for key in (
            "workload",
            "input_shape",
            "precision",
            "batch",
            "concurrency",
            "max_output_tokens",
            "timing_frontend",
            "synchronization",
            "warmup",
            "repeats",
            "aggregation",
            "uncertainty",
            "process_restart_policy",
            "run_order",
            "gpu_exclusivity",
        )
    }


def _empty_agent() -> dict[str, Any]:
    return {
        key: None
        for key in (
            "orchestrator_model",
            "worker_model",
            "cli_version",
            "prompt_or_task_sha",
            "max_workers",
            "candidate_budget",
            "wall_time_budget",
            "fresh_context_policy",
            "memory_policy",
            "human_interventions",
            "token_calls_cost",
        )
    }


def _base_manifest(cell_id: str, mode: str) -> dict[str, Any]:
    captured_at = _now()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "manifest_id": None,
        "status": "draft",
        "cell_id": cell_id,
        "evidence_date": captured_at if mode == "live" else None,
        "enginetailor_sha": _git_sha() if mode == "live" else None,
        "provenance": {
            "capture_mode": mode,
            "captured_at": captured_at,
            "source_artifacts": [],
            "missing_fields": [],
            "historical_environment_warning": (
                None
                if mode == "live"
                else "Historical reconstruction: no values were inferred from the current "
                "requirements lock, Python environment, or GPU host."
            ),
        },
        "model": {
            "model_id": None,
            "revision": None,
            "weight_hash": None,
            "tokenizer_hash": None,
        },
        "hardware": {
            key: None
            for key in (
                "accelerator",
                "gpu_memory_gib",
                "compute_capability",
                "gpu_uuid_hash",
                "cpu",
                "host_memory_gib",
                "os",
                "native_or_wsl",
                "driver",
                "cuda_runtime",
                "cuda_toolkit",
                "power_mode",
                "power_limit_w",
                "clocks_policy",
                "temperature_range",
            )
        },
        "software": {
            key: None
            for key in (
                "python",
                "torch",
                "triton",
                "flashinfer",
                "sglang",
                "sgl_kernel",
                "deep_gemm",
                "comparator_name",
                "comparator_version",
                "comparator_sha",
                "container_digest",
            )
        },
        "protocol": _empty_protocol(),
        "agent": _empty_agent(),
        "evidence": {
            "environment": "environment.json",
            "benchmark": "benchmark.json",
            "commands": "commands.txt",
            "packages": "packages.txt",
            "hardware": "hardware.txt",
            "raw_runs": "raw-runs.json",
            "file_sha256": {},
        },
    }
    if mode == "live":
        torch_software, torch_hardware = _torch_facts()
        manifest["hardware"].update(torch_hardware)
        manifest["hardware"].update(
            {k: v for k, v in _nvidia_facts().items() if v is not None}
        )
        manifest["hardware"].update(
            {
                "cpu": _cpu_name(),
                "host_memory_gib": _host_memory_gib(),
                "os": platform.platform(),
                "native_or_wsl": _platform_kind(),
                "cuda_toolkit": _nvcc_version(),
            }
        )
        manifest["software"].update(
            {
                "python": platform.python_version(),
                "triton": _pkg_version("triton"),
                "flashinfer": _pkg_version("flashinfer"),
                "sglang": _pkg_version("sglang"),
                "sgl_kernel": _pkg_version("sgl_kernel"),
                "deep_gemm": _pkg_version("deep_gemm"),
                **torch_software,
            }
        )
    return manifest


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"unknown manifest field in overrides: {key}")
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            try:
                _deep_merge(base[key], value)
            except ValueError as exc:
                raise ValueError(f"{key}.{exc}") from exc
        else:
            base[key] = value
    return base


def _leaf_missing(value: Any, prefix: str = "") -> list[str]:
    missing: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            if path in {
                "manifest_id",
                "provenance.missing_fields",
                "provenance.historical_environment_warning",
                "evidence.file_sha256",
            }:
                continue
            missing.extend(_leaf_missing(child, path))
    elif value is None:
        missing.append(prefix)
    return missing


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _packages_text(mode: str) -> str:
    if mode == "historical":
        return (
            "# MISSING: historical package list was not supplied.\n"
            "# Do not substitute environments/requirements-lock.txt or the current environment.\n"
        )
    rows: set[str] = set()
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            rows.add(f"{name}=={dist.version}")
    return "\n".join(sorted(rows, key=str.lower)) + "\n"


def _hardware_text(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest["hardware"], indent=2, sort_keys=True) + "\n"


def _copy_or_placeholder(source: Path | None, placeholder: str) -> str:
    return _sanitize_text(_read_text(source)) + "\n" if source else placeholder


def _json_artifact(source: Path | None, *, kind: str) -> str:
    if source:
        payload = _sanitize_value(json.loads(source.read_text(encoding="utf-8")))
    else:
        payload = {
            "capture_status": "missing",
            "kind": kind,
            "note": "Not available at capture time; do not infer from another run.",
        }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _existing_or_new(
    destination: Path,
    source: Path | None,
    new_text: str,
    *,
    force: bool,
) -> str:
    if not destination.exists():
        return new_text
    existing = destination.read_text(encoding="utf-8")
    if source is None:
        return existing
    if existing == new_text:
        return existing
    if not force:
        raise RuntimeError(
            f"refusing to overwrite existing evidence file: {destination}; "
            "pass --force only after preserving the original"
        )
    return new_text


def _payload_is_missing(name: str, text: str) -> bool:
    if name.endswith(".json"):
        try:
            return json.loads(text).get("capture_status") == "missing"
        except (json.JSONDecodeError, AttributeError):
            return False
    return text.lstrip().startswith("# MISSING:")


def _validate_shape(manifest: dict[str, Any]) -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    _validate_node(manifest, schema, schema, "$")


def _validate_node(value: Any, rule: dict[str, Any], root: dict[str, Any], path: str) -> None:
    if "$ref" in rule:
        ref = rule["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"{path}: unsupported schema reference {ref}")
        resolved: Any = root
        for part in ref[2:].split("/"):
            resolved = resolved[part]
        _validate_node(value, resolved, root, path)
        return
    if "const" in rule and value != rule["const"]:
        raise ValueError(f"{path}: expected constant {rule['const']!r}")
    if "enum" in rule and value not in rule["enum"]:
        raise ValueError(f"{path}: expected one of {rule['enum']!r}, got {value!r}")

    expected = rule.get("type")
    expected_types = [expected] if isinstance(expected, str) else (expected or [])
    type_checks = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "null": lambda item: item is None,
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
    }
    if expected_types and not any(type_checks[kind](value) for kind in expected_types):
        raise ValueError(
            f"{path}: expected {' or '.join(expected_types)}, "
            f"got {type(value).__name__}"
        )

    if isinstance(value, dict) and expected == "object":
        properties = rule.get("properties", {})
        for key in rule.get("required", []):
            if key not in value:
                raise ValueError(f"{path}.{key}: required field missing")
        if rule.get("additionalProperties") is False:
            unknown = set(value) - set(properties)
            if unknown:
                raise ValueError(f"{path}: unknown fields {sorted(unknown)}")
        for key, child in value.items():
            child_rule = properties.get(key)
            if child_rule is None and isinstance(rule.get("additionalProperties"), dict):
                child_rule = rule["additionalProperties"]
            if child_rule is not None:
                _validate_node(child, child_rule, root, f"{path}.{key}")
    elif isinstance(value, list) and expected == "array" and "items" in rule:
        for index, child in enumerate(value):
            _validate_node(child, rule["items"], root, f"{path}[{index}]")

    if isinstance(value, str):
        if "minLength" in rule and len(value) < rule["minLength"]:
            raise ValueError(f"{path}: string is shorter than {rule['minLength']}")
        if "pattern" in rule and not re.search(rule["pattern"], value):
            raise ValueError(f"{path}: value does not match {rule['pattern']}")


def capture(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.resolve()
    evidence_dir = run_dir / "evidence"
    environment_path = evidence_dir / "environment.json"
    if environment_path.exists():
        old = json.loads(environment_path.read_text(encoding="utf-8"))
        if old.get("status") == "frozen":
            raise RuntimeError(f"refusing to overwrite frozen manifest: {environment_path}")
        if not args.force:
            raise RuntimeError(
                f"draft manifest exists: {environment_path}; pass --force to replace it"
            )

    manifest = _base_manifest(args.cell_id, args.mode)
    if args.overrides:
        override = _sanitize_value(
            json.loads(args.overrides.read_text(encoding="utf-8"))
        )
        _deep_merge(manifest, override)
        source = _artifact_ref(args.overrides)
        manifest["provenance"]["source_artifacts"] = sorted(
            set(manifest["provenance"]["source_artifacts"] + [source])
        )
    manifest["cell_id"] = args.cell_id
    manifest["provenance"]["capture_mode"] = args.mode
    _validate_shape(manifest)

    proposed_payloads = {
        "benchmark.json": _json_artifact(args.benchmark_json, kind="benchmark"),
        "raw-runs.json": _json_artifact(args.raw_runs_json, kind="raw-runs"),
        "commands.txt": _copy_or_placeholder(
            args.commands_file,
            "# MISSING: exact historical benchmark/launch commands were not supplied.\n",
        ),
        "packages.txt": _copy_or_placeholder(
            args.packages_file, _packages_text(args.mode)
        ),
        "hardware.txt": _copy_or_placeholder(
            args.hardware_file, _hardware_text(manifest)
        ),
    }
    sources = {
        "benchmark.json": args.benchmark_json,
        "raw-runs.json": args.raw_runs_json,
        "commands.txt": args.commands_file,
        "packages.txt": args.packages_file,
        "hardware.txt": args.hardware_file,
    }
    payloads = {
        name: _existing_or_new(
            evidence_dir / name,
            sources[name],
            text,
            force=args.force,
        )
        for name, text in proposed_payloads.items()
    }

    missing = _leaf_missing(manifest)
    missing.extend(
        f"evidence_content.{name}"
        for name, text in payloads.items()
        if _payload_is_missing(name, text)
    )
    manifest["provenance"]["missing_fields"] = sorted(set(missing))
    if args.freeze and missing and not args.allow_unknown:
        raise RuntimeError(
            "refusing to freeze with unknown required fields or missing evidence; "
            f"complete them or pass --allow-unknown explicitly ({len(missing)} missing)"
        )

    evidence_dir.mkdir(parents=True, exist_ok=True)
    for name, text in payloads.items():
        (evidence_dir / name).write_text(text, encoding="utf-8")
    manifest["evidence"]["file_sha256"] = {
        name: _file_hash(evidence_dir / name) for name in EVIDENCE_FILES
    }

    if args.freeze:
        manifest["status"] = "frozen"
        frozen_basis = json.loads(json.dumps(manifest))
        frozen_basis["manifest_id"] = None
        manifest["manifest_id"] = f"sha256:{_canonical_hash(frozen_basis)}"
    else:
        manifest["status"] = "draft"
        manifest["manifest_id"] = None

    _validate_shape(manifest)
    environment_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return environment_path


def verify_bundle(run_dir: Path) -> list[str]:
    evidence_dir = run_dir.resolve() / "evidence"
    environment_path = evidence_dir / "environment.json"
    if not environment_path.is_file():
        return [f"missing manifest: {environment_path}"]
    try:
        manifest = json.loads(environment_path.read_text(encoding="utf-8"))
        _validate_shape(manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [f"invalid manifest: {exc}"]

    errors: list[str] = []
    expected_hashes = manifest["evidence"].get("file_sha256", {})
    for name in EVIDENCE_FILES:
        path = evidence_dir / name
        if not path.is_file():
            errors.append(f"missing evidence file: {name}")
            continue
        actual = _file_hash(path)
        expected = expected_hashes.get(name)
        if expected != actual:
            errors.append(f"hash mismatch: {name} expected={expected} actual={actual}")

    if manifest.get("status") == "frozen":
        basis = json.loads(json.dumps(manifest))
        recorded = basis.get("manifest_id")
        basis["manifest_id"] = None
        actual_id = f"sha256:{_canonical_hash(basis)}"
        if recorded != actual_id:
            errors.append(
                f"manifest_id mismatch: expected={recorded} actual={actual_id}"
            )
    return errors


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cell-id")
    parser.add_argument("--mode", choices=("live", "historical"), default="live")
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--benchmark-json", type=Path)
    parser.add_argument("--raw-runs-json", type=Path)
    parser.add_argument("--commands-file", type=Path)
    parser.add_argument("--packages-file", type=Path)
    parser.add_argument("--hardware-file", type=Path)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--allow-unknown", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify a frozen bundle's file hashes and manifest_id",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.verify:
        errors = verify_bundle(args.run_dir)
        if errors:
            for error in errors:
                print(f"capture_experiment_env: {error}", file=sys.stderr)
            return 1
        print(f"{args.run_dir.resolve() / 'evidence'}: PASS")
        return 0
    if not args.cell_id:
        print("capture mode requires --cell-id", file=sys.stderr)
        return 2
    if args.mode == "historical" and not args.overrides:
        print("historical mode requires --overrides source evidence", file=sys.stderr)
        return 2
    try:
        path = capture(args)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"capture_experiment_env: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
