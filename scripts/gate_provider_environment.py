#!/usr/bin/env python3
"""Fail-closed provider source, package, checkpoint, and GPU preflight gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ProviderEnvironmentError(RuntimeError):
    pass


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _regular_absolute(
    value: Any,
    label: str,
    *,
    allow_symlink: bool = False,
) -> Path:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ProviderEnvironmentError(f"{label} must be a canonical path")
    path = Path(value)
    if (
        not path.is_absolute()
        or (path.is_symlink() and not allow_symlink)
        or not path.is_file()
    ):
        raise ProviderEnvironmentError(
            f"{label} must be an absolute regular file"
            + ("" if allow_symlink else " and not a symlink")
        )
    return path


def _directory_absolute(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ProviderEnvironmentError(f"{label} must be a canonical path")
    path = Path(value)
    if not path.is_absolute() or not path.is_dir():
        raise ProviderEnvironmentError(f"{label} must be an absolute directory")
    return path.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(arguments: list[str], *, env: Mapping[str, str] | None = None) -> str:
    completed = subprocess.run(
        arguments,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=None if env is None else dict(env),
    )
    if completed.returncode != 0:
        detail = completed.stdout.strip()
        raise ProviderEnvironmentError(
            f"command failed ({completed.returncode}): {arguments[0]}"
            + (f": {detail}" if detail else "")
        )
    return completed.stdout


def _config(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProviderEnvironmentError("provider environment config is invalid") from exc
    expected = {
        "schema_version",
        "kind",
        "provider",
        "python",
        "source_root",
        "source_commit",
        "model_root",
        "model_files",
        "distributions",
        "torch_cuda",
        "physical_gpu_ids",
        "accelerator_class",
        "minimum_memory_mib",
        "nvidia_smi",
    }
    if not isinstance(value, dict) or set(value) != expected:
        raise ProviderEnvironmentError("provider environment config schema is invalid")
    if not isinstance(value["accelerator_class"], str) or not value["accelerator_class"]:
        raise ProviderEnvironmentError("accelerator_class must be a nonempty board-class token")
    if value["schema_version"] != 1 or value["kind"] != "enginetailor.provider-environment-gate":
        raise ProviderEnvironmentError("provider environment config is unsupported")
    if not isinstance(value["distributions"], dict) or not value["distributions"]:
        raise ProviderEnvironmentError("provider distributions must be non-empty")
    if not isinstance(value["model_files"], dict) or not value["model_files"]:
        raise ProviderEnvironmentError("provider model_files must be non-empty")
    gpu_ids = value["physical_gpu_ids"]
    if (
        not isinstance(gpu_ids, list)
        or not gpu_ids
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in gpu_ids)
        or gpu_ids != sorted(set(gpu_ids))
    ):
        raise ProviderEnvironmentError("physical_gpu_ids must be sorted and unique")
    return value


CLASS_TOKENS = {(10, 0): "sm100", (10, 1): "sm100", (10, 3): "sm103"}


def _class_token(capability: str) -> str:
    """Board-class token for an ``nvidia-smi compute_cap`` field.

    Mirrors ``enginetailor/capability.py``: this fail-closed script runs inside the
    provider venv, which does not put the repository on ``sys.path``.
    """
    parts = capability.strip().split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ProviderEnvironmentError(f"unexpected compute capability: {capability!r}")
    major, minor = (int(part) for part in parts)
    return CLASS_TOKENS.get((major, minor), f"sm{major}{minor}")


_PROBE = r"""
import importlib.metadata as metadata
import json
import torch
import sgl_kernel
import flashinfer
import deep_gemm
import sglang
from sglang.srt.server_args import ServerArgs

expected = json.loads(__import__("os").environ["ENGINETAILOR_EXPECTED_DISTRIBUTIONS"])
versions = {name: metadata.version(name) for name in expected}
if versions != expected:
    raise RuntimeError(f"distribution mismatch: {versions!r}")
expected_cuda = __import__("os").environ["ENGINETAILOR_EXPECTED_TORCH_CUDA"]
if torch.version.cuda != expected_cuda:
    raise RuntimeError(f"torch CUDA mismatch: {torch.version.cuda!r}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")
devices = []
for index in range(torch.cuda.device_count()):
    properties = torch.cuda.get_device_properties(index)
    devices.append({
        "logical_index": index,
        "name": properties.name,
        "total_memory": properties.total_memory,
        "capability": [properties.major, properties.minor],
    })
print(json.dumps({
    "python": __import__("sys").version.split()[0],
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "distributions": versions,
    "devices": devices,
    "imports": {
        "sglang": sglang.__file__,
        "sgl_kernel": sgl_kernel.__file__,
        "flashinfer": flashinfer.__file__,
        "deep_gemm": deep_gemm.__file__,
        "server_args": ServerArgs.__module__,
    },
}, sort_keys=True, separators=(",", ":")))
"""


def gate(config_path: Path) -> dict[str, Any]:
    selected = _config(config_path)
    # Venv interpreters are normally symlinks; preserve the venv-facing path so
    # CPython discovers pyvenv.cfg rather than invoking its resolved base path.
    python = _regular_absolute(selected["python"], "python", allow_symlink=True)
    nvidia_smi = _regular_absolute(selected["nvidia_smi"], "nvidia_smi")
    source = _directory_absolute(selected["source_root"], "source_root")
    model = _directory_absolute(selected["model_root"], "model_root")

    head = _run(["git", "-C", str(source), "rev-parse", "HEAD"]).strip()
    if head != selected["source_commit"]:
        raise ProviderEnvironmentError("provider source commit differs")
    if _run(["git", "-C", str(source), "status", "--porcelain"]).strip():
        raise ProviderEnvironmentError("provider source tree is dirty")

    model_hashes = {}
    for name, expected_digest in sorted(selected["model_files"].items()):
        if Path(name).name != name:
            raise ProviderEnvironmentError("model file names must be basenames")
        path = model / name
        if path.is_symlink():
            path = path.resolve(strict=True)
        if not path.is_file():
            raise ProviderEnvironmentError(f"model file is missing: {name}")
        observed = _sha256(path)
        if observed != expected_digest:
            raise ProviderEnvironmentError(f"model file hash differs: {name}")
        model_hashes[name] = observed

    ids = selected["physical_gpu_ids"]
    selector = ",".join(str(item) for item in ids)
    query = _run(
        [
            str(nvidia_smi),
            "-i",
            selector,
            "--query-gpu=index,name,compute_cap,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    physical_devices = []
    for line in query.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise ProviderEnvironmentError("nvidia-smi returned malformed GPU data")
        index, name, capability, total, used, driver = fields
        if int(index) not in ids or _class_token(capability) != selected["accelerator_class"]:
            raise ProviderEnvironmentError("physical GPU identity differs")
        if int(total) < selected["minimum_memory_mib"] or int(used) != 0:
            raise ProviderEnvironmentError("physical GPU is undersized or not idle")
        physical_devices.append(
            {
                "index": int(index),
                "name": name,
                "memory_total_mib": int(total),
                "memory_used_mib": int(used),
                "driver": driver,
            }
        )
    if [item["index"] for item in physical_devices] != ids:
        raise ProviderEnvironmentError("nvidia-smi did not return the selected GPUs")

    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = selector
    environment["PYTHONPATH"] = str(source / "python")
    environment["ENGINETAILOR_EXPECTED_DISTRIBUTIONS"] = json.dumps(
        selected["distributions"], sort_keys=True, separators=(",", ":")
    )
    environment["ENGINETAILOR_EXPECTED_TORCH_CUDA"] = selected["torch_cuda"]
    probe_output = _run([str(python), "-c", _PROBE], env=environment)
    try:
        probe = json.loads(probe_output.splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ProviderEnvironmentError("provider probe returned malformed JSON") from exc
    if len(probe["devices"]) != len(ids):
        raise ProviderEnvironmentError("provider CUDA visibility differs from TP world")
    if any(
        _class_token(".".join(str(part) for part in item["capability"]))
        != selected["accelerator_class"]
        for item in probe["devices"]
    ):
        raise ProviderEnvironmentError("provider logical GPU identity differs")

    return {
        "schema_version": 1,
        "kind": "enginetailor.provider-environment-receipt",
        "status": "pass",
        "observed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "config_sha256": _sha256(config_path),
        "provider": selected["provider"],
        "source_commit": head,
        "model_files": model_hashes,
        "physical_devices": physical_devices,
        "probe": probe,
    }


def _publish(value: dict[str, Any], output: Path) -> Path:
    requested = output.expanduser()
    requested.parent.mkdir(parents=True, exist_ok=True)
    destination = requested.parent.resolve() / requested.name
    if os.path.lexists(destination):
        raise FileExistsError(f"output already exists: {destination}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_json(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = gate(args.config.resolve())
        output = _publish(receipt, args.output)
    except (FileExistsError, OSError, ProviderEnvironmentError) as exc:
        print(f"provider environment: FAIL — {exc}")
        return 1
    print(f"provider environment: PASS — {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
