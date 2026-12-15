"""Owner-controlled SGLang TP2 acceptance authority for Qwen3.5-122B FP8.

The candidate is the pinned SGLang provider, not EngineTailor's native model runner.
The faithful lane launches the explicit DeepGEMM backend in CUDA Graph and
eager modes. Both are compared with the independent native semantic oracle,
the protected FlashInfer TensorRT-LLM parity arm, and each other. The graph
mode also proves the frozen B108 capacity cell. The negative lane is CPU-only
and proves that the judge rejects a mechanically corrupted teacher-forced
oracle.

Only the final stdout line is a verdict marker.  All preceding diagnostics are
JSON so ``orchestrate.acceptance_runner`` can enforce a single authority line.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from enginetailor.capability import class_token_from_text
from enginetailor.models.qwen35.sglang_tp2_contract import (
    TEACHER_BATCH_SIZE,
    TEACHER_GENERATION_STEPS,
    TEACHER_PROMPT_TOKENS,
)

EXPECTED_ATTR = "sglang_checkpoint_native_block_fp8"
NATIVE_ORACLE = "enginetailor_native_qwen35_moe_reference"
PARITY_BACKEND = "flashinfer_trtllm"
CANDIDATE_BACKEND = "deep_gemm"
AGREEMENT_BAR = 0.98
MAX_LOGPROB_MEAN_ABS = 0.50
MAX_LOGPROB_ABS = 3.0
REFERENCE_SCHEMA_VERSION = 4
NATIVE_CACHE_SCHEMA = "enginetailor.qwen35-sglang-tp2-native-cache/3"
NATIVE_CANDIDATE_SCHEMA = "enginetailor.qwen35-sglang-tp2-native-candidate-diagnostic/3"
BASE_SGLANG_COMMIT = "2a51dee179cb3ebde8cf54185017eba65217203a"
MODEL_REVISION = "a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9"
PROVIDER_CONFIG_SHA256 = (
    "1da0e0e7d335f7e0abeac97381e0e8fab1ee491a8ce2b9e4b5376db11e5e90fa"
)
PROVIDER_RECEIPT_SHA256 = (
    "5c4da1d1e356ecfdf5ad3cb174d762896a078d2a14b2b8e705090028a76d036f"
)
ALLOWED_PHYSICAL_GPUS = frozenset({0, 1, 2})
FORBIDDEN_PHYSICAL_GPU = 3
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
EXPECTED_CHECKPOINT_MANIFEST_SHA256 = (
    "6ebbb52bb0f5caa8d82e2e5f76b75403c9c720ac2b7512a2e0d9b11dd98a80f3"
)
RUNTIME_ARTIFACT_MANIFEST_ENV = "ENGINETAILOR_SGLANG_RUNTIME_ARTIFACT_MANIFEST"

_REPO = Path(__file__).resolve().parents[3]
_PROVIDER_CONFIG = (
    _REPO / "targets" / "qwen35-122b-a10b-fp8-sm100-tp2" / "provider-environment.json"
)
_PROVIDER_RECEIPT = (
    _REPO
    / "runs"
    / "qwen35-122b-a10b-fp8-sm100-tp2-p0"
    / "provider-environment.receipt.json"
)
_REFERENCE = Path(__file__).with_name("testdata") / "qwen35_sglang_tp2_reference.json"
_ROUTING_REPLAY_OVERLAY = (
    _REPO / "enginetailor" / "instrumentation" / "sglang_routing_replay"
)


class GateError(RuntimeError):
    """A fail-closed provider, admission, server, or quality violation."""


def _emit(event: str, **fields: object) -> None:
    print(
        json.dumps(
            {"event": event, **fields},
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read trusted JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise GateError(f"trusted JSON must be an object: {path}")
    return value


def _load_protected_reference() -> dict[str, Any]:
    if not _REFERENCE.is_file():
        raise GateError(f"protected reference is missing: {_REFERENCE}")
    reference = _read_json(_REFERENCE)
    validate_reference(reference)
    return reference


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def checkpoint_manifest(model_root: Path) -> dict[str, Any]:
    """Hash the complete indexed checkpoint, not merely its mutable path.

    The 39 shard files are read in a bounded pool.  This happens before model
    launch and gives the protected reference a content identity that remains
    valid even if a Hugging Face cache symlink or blob is replaced in place.
    """
    index = _read_json(model_root / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise GateError("checkpoint index has no weight_map")
    names = sorted(set(weight_map.values()))
    if any(
        not isinstance(name, str)
        or Path(name).name != name
        or not name.endswith(".safetensors")
        for name in names
    ):
        raise GateError("checkpoint index contains an unsafe shard name")
    paths = [model_root / name for name in names]
    for path in paths:
        if not path.is_file():
            raise GateError(f"checkpoint shard is missing: {path.name}")

    with ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
        hashes = list(pool.map(_sha256, paths))
    shards = [
        {"name": path.name, "size": path.stat().st_size, "sha256": digest}
        for path, digest in zip(paths, hashes)
    ]
    manifest = {
        "schema_version": 1,
        "model_revision": MODEL_REVISION,
        "tokenizer_sha256": _sha256(model_root / "tokenizer.json"),
        "shards": shards,
    }
    if manifest["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise GateError("checkpoint tokenizer identity mismatch")
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    return manifest


def load_provider_contract() -> dict[str, Any]:
    """Load the hard-digest-bound provider config and clean preflight receipt."""
    from enginetailor.models.qwen35.sglang_tp2_contract import EMBEDDED_PROVIDER_CONFIG

    config = copy.deepcopy(EMBEDDED_PROVIDER_CONFIG)
    if _PROVIDER_CONFIG.exists():
        if _sha256(_PROVIDER_CONFIG) != PROVIDER_CONFIG_SHA256:
            raise GateError(
                "provider config digest does not match owner-reviewed value"
            )
        if _read_json(_PROVIDER_CONFIG) != config:
            raise GateError(
                "repository provider config differs from embedded authority"
            )
    if _PROVIDER_RECEIPT.exists():
        if _sha256(_PROVIDER_RECEIPT) != PROVIDER_RECEIPT_SHA256:
            raise GateError(
                "provider receipt digest does not match owner-reviewed value"
            )
        receipt = _read_json(_PROVIDER_RECEIPT)
        if receipt.get("status") != "pass":
            raise GateError("provider preflight receipt is not PASS")
        if receipt.get("config_sha256") != PROVIDER_CONFIG_SHA256:
            raise GateError("provider receipt does not bind the trusted config")
    if config.get("source_commit") != BASE_SGLANG_COMMIT:
        raise GateError("provider config has the wrong SGLang base commit")
    if Path(str(config.get("model_root", ""))).name != MODEL_REVISION:
        raise GateError("provider config has the wrong model revision")
    return config


def validate_lease(
    lease_text: str,
    visible_text: str,
) -> tuple[int, int]:
    """Validate an ordered physical two-GPU lease without enumerating devices."""
    if lease_text != visible_text:
        raise GateError(
            f"GPU lease mismatch: file={lease_text!r}, visible={visible_text!r}"
        )
    parts = lease_text.split(",")
    if len(parts) != 2 or any(not part.isdigit() for part in parts):
        raise GateError("Qwen3.5 SGLang gate requires exactly two numeric GPUs")
    devices = tuple(int(part) for part in parts)
    if len(set(devices)) != 2:
        raise GateError("Qwen3.5 SGLang gate requires two distinct GPUs")
    if not set(devices) <= ALLOWED_PHYSICAL_GPUS:
        raise GateError(
            "physical GPU lease must be a subset of 0,1,2; GPU3 is forbidden"
        )
    if FORBIDDEN_PHYSICAL_GPU in devices:
        raise GateError("physical GPU3 is forbidden")
    return devices  # type: ignore[return-value]


def _run_text(argv: Sequence[str], *, cwd: Path | None = None) -> str:
    process = subprocess.run(
        list(argv),
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if process.returncode:
        detail = (process.stderr or process.stdout).strip().splitlines()
        raise GateError(
            f"command failed ({argv[0]}): {detail[-1] if detail else process.returncode}"
        )
    return process.stdout.strip()


def _validate_source(source_root: Path, *, expected_head: str) -> str:
    if not source_root.is_dir():
        raise GateError(f"SGLang source root does not exist: {source_root}")
    head = _run_text(["git", "rev-parse", "HEAD"], cwd=source_root)
    if head != expected_head:
        raise GateError(
            f"SGLang candidate HEAD {head} does not match trusted binding "
            f"{expected_head}"
        )
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", BASE_SGLANG_COMMIT, head],
        cwd=source_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if ancestor.returncode != 0:
        raise GateError(
            f"SGLang candidate {head} is not descended from pinned base "
            f"{BASE_SGLANG_COMMIT}"
        )
    if _run_text(["git", "status", "--porcelain=v1"], cwd=source_root):
        raise GateError("SGLang candidate source is dirty")
    return head


def _validate_provider(config: Mapping[str, Any]) -> dict[str, Any]:
    expected_python = Path(str(config["python"]))
    actual_python = Path(sys.executable)
    if actual_python != expected_python:
        raise GateError(
            f"wrong provider interpreter: {actual_python} != {expected_python}"
        )
    if not expected_python.is_absolute() or not expected_python.is_file():
        raise GateError("provider interpreter is not an absolute executable file")
    if not (expected_python.parent.parent / "pyvenv.cfg").is_file():
        raise GateError("provider interpreter is not owned by the pinned venv")

    model_root = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(config["model_root"])))
    if model_root.resolve() != Path(str(config["model_root"])).resolve():
        raise GateError("ENGINETAILOR_MODEL_DIR does not identify the pinned model snapshot")
    for name, expected in dict(config["model_files"]).items():
        if _sha256(model_root / name) != expected:
            raise GateError(f"checkpoint identity mismatch: {name}")

    source_override = os.environ.get("ENGINETAILOR_SGLANG_SOURCE_ROOT", "").strip()
    expected_override = os.environ.get("ENGINETAILOR_SGLANG_EXPECTED_COMMIT", "").strip()
    if bool(source_override) != bool(expected_override):
        raise GateError(
            "ENGINETAILOR_SGLANG_SOURCE_ROOT and ENGINETAILOR_SGLANG_EXPECTED_COMMIT must be "
            "pinned together by the trusted task contract"
        )
    source_root = Path(source_override or str(config["source_root"])).resolve()
    source_head = _validate_source(
        source_root,
        expected_head=expected_override or BASE_SGLANG_COMMIT,
    )

    observed_distributions: dict[str, str] = {}
    for distribution, expected in dict(config["distributions"]).items():
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise GateError(f"missing provider distribution: {distribution}") from exc
        if actual != expected:
            raise GateError(
                f"provider distribution drift: {distribution}={actual}, expected={expected}"
            )
        observed_distributions[distribution] = actual
    return {
        "model_root": model_root,
        "source_root": source_root,
        "source_head": source_head,
        # Keep the venv launcher path. Resolving its normal symlink to
        # /usr/bin/python would discard the provider site-packages at launch.
        "python": str(expected_python),
        "distributions": observed_distributions,
    }


def _query_gpu_rows(devices: Sequence[int]) -> list[dict[str, Any]]:
    selector = ",".join(str(device) for device in devices)
    output = _run_text(
        [
            str(load_provider_contract()["nvidia_smi"]),
            "-i",
            selector,
            "--query-gpu=index,compute_cap,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: list[dict[str, Any]] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            raise GateError(f"unexpected nvidia-smi GPU row: {line!r}")
        try:
            accelerator_class = class_token_from_text(parts[1])
        except ValueError as exc:
            raise GateError(str(exc)) from exc
        rows.append(
            {
                "index": int(parts[0]),
                "accelerator_class": accelerator_class,
                "memory_used_mib": int(parts[2]),
                "memory_total_mib": int(parts[3]),
            }
        )
    if {row["index"] for row in rows} != set(devices):
        raise GateError("nvidia-smi did not return exactly the leased GPUs")
    return rows


def _query_compute_pids(devices: Sequence[int], nvidia_smi: str) -> set[int]:
    selector = ",".join(str(device) for device in devices)
    process = subprocess.run(
        [
            nvidia_smi,
            "-i",
            selector,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if process.returncode:
        raise GateError("nvidia-smi compute-process query failed")
    pids: set[int] = set()
    for row in process.stdout.splitlines():
        value = row.strip()
        if value and value.isdigit():
            pids.add(int(value))
    return pids


def _is_descendant(pid: int, root_pid: int) -> bool:
    seen: set[int] = set()
    current = pid
    while current > 1 and current not in seen:
        if current == root_pid:
            return True
        seen.add(current)
        try:
            stat = Path(f"/proc/{current}/stat").read_text(encoding="utf-8")
            # comm is parenthesized and may contain spaces; ppid is the second
            # field after the final ')'.
            current = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
    return False


def _audit_server_processes(
    devices: Sequence[int], nvidia_smi: str, server_pid: int
) -> list[int]:
    pids = sorted(_query_compute_pids(devices, nvidia_smi))
    foreign = [pid for pid in pids if not _is_descendant(pid, server_pid)]
    if foreign:
        raise GateError(f"foreign GPU process detected on leased devices: {foreign}")
    return pids


def _mapped_runtime_paths(pids: Sequence[int]) -> set[Path]:
    markers = (
        "libnccl",
        "libtorch",
        "sgl_kernel",
        "flashinfer",
        "deep_gemm",
        "libcudart",
    )
    paths: set[Path] = set()
    for pid in pids:
        try:
            rows = (
                Path(f"/proc/{pid}/maps")
                .read_text(encoding="utf-8", errors="replace")
                .splitlines()
            )
        except OSError:
            continue
        for row in rows:
            value = row.rsplit(maxsplit=1)[-1].removesuffix(" (deleted)")
            if not value.startswith("/") or not any(
                marker in value.lower() for marker in markers
            ):
                continue
            path = Path(value)
            if path.is_file():
                paths.add(path.resolve())
    return paths


def mapped_runtime_artifacts(pids: Sequence[int]) -> list[dict[str, Any]]:
    """Bind loaded provider DSOs from the admitted process ancestry."""
    paths = _mapped_runtime_paths(pids)
    artifacts = [
        {
            "path": str(path),
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(paths)
    ]
    if not any("libnccl" in row["path"].lower() for row in artifacts):
        raise GateError("provider process ancestry has no loaded NCCL DSO")
    return artifacts


def validate_runtime_artifact_manifest(
    manifest_path: Path, mapped_paths: Sequence[Path]
) -> list[dict[str, Any]]:
    """Fail closed when a frozen provider DSO is absent or content-drifted."""
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != "enginetailor.runtime-artifact-manifest/1":
        raise GateError("runtime artifact manifest has the wrong schema")
    rows = manifest.get("artifacts")
    if not isinstance(rows, list) or not rows:
        raise GateError("runtime artifact manifest has no artifacts")

    admitted = {path.resolve() for path in mapped_paths}
    observed: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise GateError(f"runtime artifact row {index} is not an object")
        raw_path = row.get("path")
        expected_size = row.get("size")
        expected_sha256 = row.get("sha256")
        if not isinstance(raw_path, str) or not raw_path:
            raise GateError(f"runtime artifact row {index} has an invalid path")
        path = Path(raw_path)
        if not path.is_absolute() or str(path.resolve()) != raw_path:
            raise GateError(f"runtime artifact path is not canonical: {raw_path}")
        if path in seen:
            raise GateError(f"duplicate runtime artifact path: {path}")
        seen.add(path)
        if path not in admitted:
            raise GateError(f"runtime artifact is not mapped by the provider: {path}")
        if not path.is_file():
            raise GateError(f"runtime artifact is missing: {path}")
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size < 0
        ):
            raise GateError(f"runtime artifact has an invalid size: {path}")
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            raise GateError(f"runtime artifact has an invalid sha256: {path}")
        actual_size = path.stat().st_size
        actual_sha256 = _sha256(path)
        if actual_size != expected_size or actual_sha256 != expected_sha256:
            raise GateError(
                "runtime artifact content mismatch: "
                f"{path}; expected size={expected_size} sha256={expected_sha256}, "
                f"observed size={actual_size} sha256={actual_sha256}"
            )
        observed.append(
            {"path": str(path), "size": actual_size, "sha256": actual_sha256}
        )
    return observed


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _http_json(
    base_url: str,
    path: str,
    payload: Mapping[str, Any] | None = None,
    *,
    timeout: float = 300.0,
) -> Any:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url + path,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GateError(f"non-JSON response from {path}") from exc


def _wait_ready(base_url: str, process: subprocess.Popen[Any], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "server not contacted"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise GateError(
                f"SGLang server exited during startup: {process.returncode}"
            )
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=3) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError) as exc:
            last_error = str(exc)
        time.sleep(2)
    raise GateError(f"SGLang server did not become healthy: {last_error}")


def _validate_server_info(
    info: Mapping[str, Any],
    *,
    model_root: Path,
    backend: str,
    moe_runner_backend: str = "flashinfer_trtllm",
    disable_cuda_graph: bool = False,
    context_length: int = 32768,
) -> None:
    if int(info.get("tp_size", -1)) != 2:
        raise GateError("SGLang server did not start with tp_size=2")
    if Path(str(info.get("model_path", ""))).resolve() != model_root.resolve():
        raise GateError("SGLang server reports the wrong model path")
    if str(info.get("kv_cache_dtype")) != "bf16":
        raise GateError("SGLang server reports the wrong KV-cache dtype")
    if int(info.get("context_length", -1)) != context_length:
        raise GateError("SGLang server reports the wrong context length")
    if info.get("quantization") != "fp8":
        raise GateError("SGLang server did not recognize checkpoint-native FP8")
    observed_backend = info.get("fp8_gemm_runner_backend", info.get("fp8_gemm_backend"))
    if observed_backend != backend:
        raise GateError(
            f"SGLang server reports FP8 backend {observed_backend!r}, expected {backend!r}"
        )
    if info.get("moe_runner_backend") != moe_runner_backend:
        raise GateError(
            "SGLang server did not retain the requested MoE backend "
            f"{moe_runner_backend!r}"
        )
    if bool(info.get("disable_cuda_graph", False)) != disable_cuda_graph:
        raise GateError("SGLang server reports the wrong CUDA Graph mode")


def _apply_command_prefix(
    command: Sequence[str], command_prefix: Sequence[str]
) -> list[str]:
    """Prepend a trusted measurement launcher without invoking a shell."""

    if isinstance(command_prefix, (str, bytes)):
        raise GateError("server command prefix must be an argument sequence")
    normalized = tuple(command_prefix)
    if any(
        not isinstance(argument, str) or not argument or "\0" in argument
        for argument in normalized
    ):
        raise GateError("server command prefix has an invalid argument")
    return [*normalized, *command]


@contextmanager
def _server(
    provider: Mapping[str, Any],
    devices: Sequence[int],
    *,
    backend: str,
    moe_runner_backend: str = "flashinfer_trtllm",
    disable_cuda_graph: bool = False,
    context_length: int = 32768,
    expert_distribution_dir: Path | None = None,
    enable_return_routed_experts: bool = False,
    enable_production_routing_replay: bool = False,
    measurement_cuda_graph_bs_decode: Sequence[int] | None = None,
    measurement_cuda_graph_profile_dir: Path | None = None,
    command_prefix: Sequence[str] = (),
    startup_timeout: float = 1800.0,
) -> Iterator[tuple[str, subprocess.Popen[Any], Path]]:
    config = load_provider_contract()
    nvidia_smi = str(config["nvidia_smi"])
    for row in _query_gpu_rows(devices):
        if row["accelerator_class"] != config["accelerator_class"]:
            raise GateError(f"wrong accelerator class: {row['accelerator_class']}")
        if row["memory_total_mib"] < int(config["minimum_memory_mib"]):
            raise GateError("leased accelerator does not meet the memory floor")
        if row["memory_used_mib"] >= 1024:
            raise GateError(
                f"leased accelerator {row['index']} is not idle before launch: "
                f"{row['memory_used_mib']} MiB used"
            )
    before = _query_compute_pids(devices, nvidia_smi)
    if before:
        raise GateError(f"leased GPUs are not idle before launch: {sorted(before)}")
    measurement_graph_bs: tuple[int, ...] | None = None
    if measurement_cuda_graph_bs_decode is not None:
        measurement_graph_bs = tuple(measurement_cuda_graph_bs_decode)
        if disable_cuda_graph:
            raise GateError("measurement CUDA Graph batches require CUDA Graph mode")
        if (
            not measurement_graph_bs
            or len(set(measurement_graph_bs)) != len(measurement_graph_bs)
            or any(
                isinstance(value, bool) or value <= 0 or value > 128
                for value in measurement_graph_bs
            )
            or tuple(sorted(measurement_graph_bs)) != measurement_graph_bs
        ):
            raise GateError(
                "measurement CUDA Graph batches must be unique sorted integers in 1..128"
            )
    if measurement_cuda_graph_profile_dir is not None:
        if disable_cuda_graph:
            raise GateError("CUDA Graph mapping profile requires CUDA Graph mode")
        measurement_cuda_graph_profile_dir = (
            measurement_cuda_graph_profile_dir.resolve()
        )
        measurement_cuda_graph_profile_dir.mkdir(parents=True, exist_ok=True)

    port = _free_local_port()
    base_url = f"http://127.0.0.1:{port}"
    temporary = tempfile.TemporaryDirectory(prefix="enginetailor-qwen35-tp2-")
    log_path = Path(temporary.name) / "server.log"
    log_handle = log_path.open("w", encoding="utf-8")
    source_python = Path(str(provider["source_root"])) / "python"
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": ",".join(str(device) for device in devices),
            "HF_HUB_OFFLINE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": str(source_python),
        }
    )
    if enable_production_routing_replay:
        sitecustomize = _ROUTING_REPLAY_OVERLAY / "sitecustomize.py"
        replay_module = _REPO / "enginetailor" / "sglang_routing_replay_overlay.py"
        if not sitecustomize.is_file() or not replay_module.is_file():
            raise GateError("production routing replay overlay is incomplete")
        env["PYTHONPATH"] = os.pathsep.join(
            (str(_ROUTING_REPLAY_OVERLAY), str(_REPO), str(source_python))
        )
        env["ENGINETAILOR_SGLANG_ROUTING_REPLAY"] = "1"
    if measurement_cuda_graph_profile_dir is not None:
        env["SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE"] = "1"
        env["SGLANG_TORCH_PROFILER_DIR"] = str(measurement_cuda_graph_profile_dir)
    if expert_distribution_dir is not None:
        expert_distribution_dir = expert_distribution_dir.resolve()
        expert_distribution_dir.mkdir(parents=True, exist_ok=True)
        env["SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR"] = str(
            expert_distribution_dir
        )
    command = [
        str(provider["python"]),
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(provider["model_root"]),
        "--tp-size",
        "2",
        "--context-length",
        str(context_length),
        "--kv-cache-dtype",
        "bf16",
        "--mem-fraction-static",
        "0.80",
        "--max-running-requests",
        "128",
        "--cuda-graph-max-bs-decode",
        "128",
        "--enable-metrics",
        "--fp8-gemm-backend",
        backend,
        "--moe-runner-backend",
        moe_runner_backend,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if expert_distribution_dir is not None:
        command.extend(
            [
                "--expert-distribution-recorder-mode",
                "stat",
                "--expert-distribution-recorder-buffer-size",
                "256",
            ]
        )
    if enable_return_routed_experts:
        command.append("--enable-return-routed-experts")
    if measurement_graph_bs is not None:
        command.extend(
            ["--cuda-graph-bs-decode", *(str(value) for value in measurement_graph_bs)]
        )
    if measurement_cuda_graph_profile_dir is not None:
        command.append("--enable-profile-cuda-graph")
    if disable_cuda_graph:
        command.append("--disable-cuda-graph")
    command = _apply_command_prefix(command, command_prefix)
    process = subprocess.Popen(
        command,
        cwd=provider["source_root"],
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )
    try:
        _wait_ready(base_url, process, startup_timeout)
        pids = _audit_server_processes(devices, nvidia_smi, process.pid)
        info = _http_json(base_url, "/server_info", timeout=30)
        if not isinstance(info, dict):
            raise GateError("SGLang /server_info did not return an object")
        _validate_server_info(
            info,
            model_root=provider["model_root"],
            backend=backend,
            moe_runner_backend=moe_runner_backend,
            disable_cuda_graph=disable_cuda_graph,
            context_length=context_length,
        )
        runtime_manifest = os.environ.get(RUNTIME_ARTIFACT_MANIFEST_ENV, "").strip()
        if runtime_manifest:
            artifacts = validate_runtime_artifact_manifest(
                Path(runtime_manifest), _mapped_runtime_paths(pids)
            )
            _emit(
                "runtime_artifact_manifest_validated",
                manifest=runtime_manifest,
                artifacts=artifacts,
            )
        yield base_url, process, log_path
        _audit_server_processes(devices, nvidia_smi, process.pid)
    except BaseException as exc:
        with suppress(Exception):
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                -20:
            ]
            _emit("server_failure", error=str(exc), log_tail=tail)
        raise
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=15)
        log_handle.close()
        temporary.cleanup()


def _top1(rows: Any) -> tuple[list[int], list[float]]:
    if not isinstance(rows, list):
        raise GateError("input_top_logprobs is not a list")
    token_ids: list[int] = []
    values: list[float] = []
    for position, row in enumerate(rows):
        # SGLang intentionally emits no probability for the first prompt
        # token because it has no predecessor in this request.
        if position == 0 and (row is None or row == []):
            continue
        if not isinstance(row, list) or not row:
            raise GateError(f"input_top_logprobs contains an empty row at {position}")
        entry = row[0]
        if isinstance(entry, dict):
            token_id = entry.get("token_id")
            logprob = entry.get("logprob")
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            logprob, token_id = entry[0], entry[1]
        else:
            raise GateError("unrecognized top-logprob entry")
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise GateError("top-logprob token id is not an integer")
        if isinstance(logprob, bool) or not isinstance(logprob, (int, float)):
            raise GateError("top-logprob value is not numeric")
        token_ids.append(token_id)
        values.append(float(logprob))
    return token_ids, values


def _teacher_inputs(inputs: Mapping[str, Any]) -> list[list[int]]:
    rows = inputs.get("teacher_forced_ids")
    if not isinstance(rows, list) or len(rows) != TEACHER_BATCH_SIZE:
        raise GateError(
            f"teacher-forced batch must contain exactly {TEACHER_BATCH_SIZE} rows"
        )
    if any(
        not isinstance(row, list)
        or len(row) != TEACHER_PROMPT_TOKENS
        or any(isinstance(token, bool) or not isinstance(token, int) for token in row)
        for row in rows
    ):
        raise GateError(
            "teacher-forced rows must be integer lists with exactly "
            f"{TEACHER_PROMPT_TOKENS} tokens"
        )
    return [list(row) for row in rows]


def _teacher_token_count(inputs: Mapping[str, Any]) -> int:
    _teacher_inputs(inputs)
    return TEACHER_BATCH_SIZE * TEACHER_GENERATION_STEPS


def _teacher_continuations(inputs: Mapping[str, Any]) -> list[list[int]]:
    rows = inputs.get("teacher_continuation_ids")
    if not isinstance(rows, list) or len(rows) != TEACHER_BATCH_SIZE:
        raise GateError(
            f"teacher continuation batch must contain exactly {TEACHER_BATCH_SIZE} rows"
        )
    if any(
        not isinstance(row, list)
        or len(row) != TEACHER_GENERATION_STEPS
        or any(isinstance(token, bool) or not isinstance(token, int) for token in row)
        for row in rows
    ):
        raise GateError(
            "teacher continuation rows must be integer lists with exactly "
            f"{TEACHER_GENERATION_STEPS} tokens"
        )
    return [list(row) for row in rows]


def _with_teacher_continuations(
    inputs: Mapping[str, Any], observation: Mapping[str, Any]
) -> dict[str, Any]:
    teacher = observation.get("teacher_forced")
    flat = teacher.get("top1_ids") if isinstance(teacher, Mapping) else None
    expected = TEACHER_BATCH_SIZE * TEACHER_GENERATION_STEPS
    if not isinstance(flat, list) or len(flat) != expected:
        raise GateError("native oracle did not produce the frozen teacher trajectory")
    selected = copy.deepcopy(dict(inputs))
    selected["teacher_continuation_ids"] = [
        list(flat[start : start + TEACHER_GENERATION_STEPS])
        for start in range(0, expected, TEACHER_GENERATION_STEPS)
    ]
    return selected


def _teacher_observation(response: Any, *, batch_size: int) -> dict[str, Any]:
    rows = response if isinstance(response, list) else [response]
    if len(rows) != batch_size:
        raise GateError(
            f"teacher-forced response has {len(rows)} rows; expected {batch_size}"
        )
    top_ids: list[int] = []
    top_values: list[float] = []
    for row in rows:
        meta = row.get("meta_info") if isinstance(row, Mapping) else None
        if not isinstance(meta, Mapping):
            raise GateError("teacher-forced response has no meta_info")
        row_ids, row_values = _top1(meta.get("input_top_logprobs"))
        expected_positions = TEACHER_PROMPT_TOKENS + TEACHER_GENERATION_STEPS - 1
        if len(row_ids) != expected_positions:
            raise GateError(
                "teacher-forced response has "
                f"{len(row_ids)} positions; expected {expected_positions}"
            )
        top_ids.extend(row_ids[-TEACHER_GENERATION_STEPS:])
        top_values.extend(row_values[-TEACHER_GENERATION_STEPS:])
    return {
        "batch_size": batch_size,
        "prompt_tokens": TEACHER_PROMPT_TOKENS,
        "teacher_steps": TEACHER_GENERATION_STEPS,
        "top1_ids": top_ids,
        "top1_logprobs": top_values,
    }


def _teacher_batch_sequential_agreement(
    teacher: Mapping[str, Any], *, required: bool, enforce: bool = True
) -> dict[str, Any]:
    batch = teacher.get("top1_ids")
    sequential = teacher.get("sequential_top1_ids")
    if sequential is None and not required:
        return {"matches": 0, "total": 0, "ratio": None}
    if (
        not isinstance(batch, list)
        or not isinstance(sequential, list)
        or len(batch) != len(sequential)
        or len(batch) != TEACHER_BATCH_SIZE * TEACHER_GENERATION_STEPS
        or any(
            isinstance(token, bool) or not isinstance(token, int)
            for token in (*batch, *sequential)
        )
    ):
        raise GateError("teacher batch/sequential proof is missing or malformed")
    matches = sum(left == right for left, right in zip(batch, sequential))
    ratio = matches / len(batch)
    if enforce and ratio < AGREEMENT_BAR:
        mismatches = [
            {
                "row": index // TEACHER_GENERATION_STEPS,
                "step": index % TEACHER_GENERATION_STEPS,
                "batch_token": left,
                "sequential_token": right,
            }
            for index, (left, right) in enumerate(zip(batch, sequential))
            if left != right
        ]
        raise GateError(
            f"teacher batch/sequential top-1 agreement {ratio:.6f} < "
            f"{AGREEMENT_BAR:.2f}; mismatches="
            + json.dumps(mismatches[:8], separators=(",", ":"))
        )
    return {"matches": matches, "total": len(batch), "ratio": ratio}


def _generate(
    base_url: str,
    input_ids: list[int] | list[list[int]],
    *,
    max_new_tokens: int,
    logprobs: bool = False,
) -> Any:
    payload: dict[str, Any] = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
    }
    if logprobs:
        payload.update(
            {
                "return_logprob": True,
                "logprob_start_len": 0,
                "top_logprobs_num": 1,
            }
        )
    return _http_json(base_url, "/generate", payload, timeout=600)


def _flush_cache(base_url: str) -> None:
    request = urllib.request.Request(base_url + "/flush_cache", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8", errors="replace")
            if response.status != 200 or "cache flushed" not in body.lower():
                raise GateError(f"SGLang cache flush was not acknowledged: {body!r}")
    except (OSError, urllib.error.URLError) as exc:
        raise GateError(f"SGLang cache flush failed: {exc}") from exc


def _common_prefix_length(rows: Sequence[Sequence[int]]) -> int:
    if not rows:
        return 0
    length = 0
    for values in zip(*rows):
        if len(set(values)) != 1:
            break
        length += 1
    return length


def _response_output(response: Any) -> tuple[list[int], str]:
    if not isinstance(response, dict):
        raise GateError("generation response is not an object")
    output_ids = response.get("output_ids")
    text = response.get("text")
    if not isinstance(output_ids, list) or any(
        isinstance(token, bool) or not isinstance(token, int) for token in output_ids
    ):
        raise GateError("generation response has invalid output_ids")
    if not isinstance(text, str):
        raise GateError("generation response has invalid text")
    return output_ids, text


def observe(base_url: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Collect the frozen teacher-forced, Paris, and batch/prefix probes."""
    teacher_inputs = _teacher_inputs(inputs)
    teacher_continuations = _teacher_continuations(inputs)
    combined_teacher_inputs = [
        prompt + continuation
        for prompt, continuation in zip(
            teacher_inputs,
            teacher_continuations,
        )
    ]
    _flush_cache(base_url)
    teacher = _generate(
        base_url,
        combined_teacher_inputs,
        max_new_tokens=1,
        logprobs=True,
    )
    teacher_observation = _teacher_observation(
        teacher,
        batch_size=len(teacher_inputs),
    )
    sequential_teacher_top1: list[int] = []
    sequential_teacher_logprobs: list[float] = []
    for row in combined_teacher_inputs:
        _flush_cache(base_url)
        sequential = _teacher_observation(
            _generate(
                base_url,
                row,
                max_new_tokens=1,
                logprobs=True,
            ),
            batch_size=1,
        )
        sequential_teacher_top1.extend(sequential["top1_ids"])
        sequential_teacher_logprobs.extend(sequential["top1_logprobs"])
    teacher_observation["sequential_top1_ids"] = sequential_teacher_top1
    teacher_observation["sequential_top1_logprobs"] = sequential_teacher_logprobs

    paris_ids, paris_text = _response_output(
        _generate(
            base_url,
            list(inputs["paris_ids"]),
            max_new_tokens=int(inputs["paris_max_new_tokens"]),
        )
    )

    prefix_inputs = [list(row) for row in inputs["prefix_batch_ids"]]
    shared_prefix_length = _common_prefix_length(prefix_inputs)
    if shared_prefix_length <= 0:
        raise GateError("prefix probe inputs have no shared prefix")
    _flush_cache(base_url)
    batch_response = _generate(
        base_url,
        prefix_inputs,
        max_new_tokens=int(inputs["prefix_max_new_tokens"]),
        logprobs=True,
    )
    if not isinstance(batch_response, list) or len(batch_response) != len(
        prefix_inputs
    ):
        raise GateError("batched prefix response has the wrong cardinality")
    batch_outputs = [_response_output(row)[0] for row in batch_response]
    batch_teacher_top1: list[list[int]] = []
    for row in batch_response:
        meta = row.get("meta_info")
        if not isinstance(meta, Mapping):
            raise GateError("batched prefix response lacks meta_info")
        batch_teacher_top1.append(_top1(meta.get("input_top_logprobs"))[0])
    sequential_outputs: list[list[int]] = []
    sequential_teacher_top1: list[list[int]] = []
    for row in prefix_inputs:
        _flush_cache(base_url)
        response = _generate(
            base_url,
            row,
            max_new_tokens=int(inputs["prefix_max_new_tokens"]),
            logprobs=True,
        )
        output_ids, _ = _response_output(response)
        meta = response.get("meta_info") if isinstance(response, Mapping) else None
        if not isinstance(meta, Mapping):
            raise GateError("sequential prefix response lacks meta_info")
        sequential_outputs.append(output_ids)
        sequential_teacher_top1.append(_top1(meta.get("input_top_logprobs"))[0])

    _flush_cache(base_url)
    prefix_reuse_outputs: list[list[int]] = []
    prefix_reuse_teacher_top1: list[list[int]] = []
    for row in prefix_inputs:
        response = _generate(
            base_url,
            row,
            max_new_tokens=int(inputs["prefix_max_new_tokens"]),
            logprobs=True,
        )
        output_ids, _ = _response_output(response)
        meta = response.get("meta_info") if isinstance(response, Mapping) else None
        if not isinstance(meta, Mapping):
            raise GateError("prefix-reuse response lacks meta_info")
        prefix_reuse_outputs.append(output_ids)
        prefix_reuse_teacher_top1.append(_top1(meta.get("input_top_logprobs"))[0])
    return {
        "teacher_forced": teacher_observation,
        "paris": {"output_ids": paris_ids, "text": paris_text},
        "prefix_batch": {
            "batch_output_ids": batch_outputs,
            "sequential_output_ids": sequential_outputs,
            "batch_teacher_top1": batch_teacher_top1,
            "sequential_teacher_top1": sequential_teacher_top1,
            "prefix_reuse_output_ids": prefix_reuse_outputs,
            "prefix_reuse_teacher_top1": prefix_reuse_teacher_top1,
            "shared_prefix_length": shared_prefix_length,
            "generation_batch_matches_sequential": (
                batch_outputs == sequential_outputs
            ),
            "generation_reset_matches_prefix_reuse": (
                sequential_outputs == prefix_reuse_outputs
            ),
        },
    }


def _capacity_response(
    response: Any, *, batch_size: int, output_length: int
) -> list[list[int]]:
    if not isinstance(response, list) or len(response) != batch_size:
        observed = len(response) if isinstance(response, list) else 1
        raise GateError(f"capacity response has {observed} rows; expected {batch_size}")
    outputs: list[list[int]] = []
    for row in response:
        output_ids, _ = _response_output(row)
        if len(output_ids) != output_length:
            raise GateError(
                "capacity response output length differs from "
                f"the frozen {output_length}"
            )
        outputs.append(output_ids)
    return outputs


def capacity_probe(base_url: str, model_root: Path) -> dict[str, Any]:
    """Prove the frozen B108 capacity cell without treating tokens as an oracle."""

    from enginetailor.models.qwen35.sglang_tp2_contract import (
        BENCHMARK_RANDOM_SEED,
        DECODE_BATCHES,
        DECODE_INPUT_LEN,
        DECODE_OUTPUT_LEN,
        deterministic_token_inputs,
    )

    batch_size = 108
    if batch_size not in DECODE_BATCHES:
        raise GateError("B108 is no longer present in the frozen workload")
    config = _read_json(model_root / "config.json")
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise GateError("checkpoint config has no text_config")
    vocab_size = int(text_config.get("vocab_size", 0))
    # B108 is ordinal three in the frozen decode matrix (B1/B8/B32/B108).
    inputs = deterministic_token_inputs(
        batch_size=batch_size,
        input_length=DECODE_INPUT_LEN,
        vocab_size=vocab_size,
        seed=BENCHMARK_RANDOM_SEED + DECODE_BATCHES.index(batch_size),
    )
    started = time.perf_counter()
    response = _http_json(
        base_url,
        "/generate",
        {
            "input_ids": inputs,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": DECODE_OUTPUT_LEN,
                "ignore_eos": True,
            },
        },
        timeout=1800.0,
    )
    elapsed = time.perf_counter() - started
    outputs = _capacity_response(
        response,
        batch_size=batch_size,
        output_length=DECODE_OUTPUT_LEN,
    )
    payload = json.dumps(outputs, separators=(",", ":")).encode("utf-8")
    input_payload = json.dumps(inputs, separators=(",", ":")).encode("utf-8")
    return {
        "status": "pass",
        "batch_size": batch_size,
        "input_length": DECODE_INPUT_LEN,
        "output_length": DECODE_OUTPUT_LEN,
        "response_rows": len(outputs),
        "elapsed_seconds": elapsed,
        "input_sha256": hashlib.sha256(input_payload).hexdigest(),
        "output_sha256": hashlib.sha256(payload).hexdigest(),
    }


def _prefix_agreement(
    prefix: Mapping[str, Any], *, required: bool, enforce: bool = True
) -> dict[str, Any]:
    batch = prefix.get("batch_teacher_top1")
    sequential = prefix.get("sequential_teacher_top1")
    if batch is None and sequential is None and not required:
        return {"matches": 0, "total": 0, "ratio": None}
    if (
        not isinstance(batch, list)
        or not isinstance(sequential, list)
        or len(batch) != len(sequential)
        or not batch
    ):
        raise GateError("prefix teacher-forced proof is missing or malformed")
    shared_prefix_length = prefix.get("shared_prefix_length")
    if isinstance(shared_prefix_length, bool) or not isinstance(
        shared_prefix_length, int
    ):
        if required:
            raise GateError("prefix shared-prefix length is missing or malformed")
        shared_prefix_length = 1
    if shared_prefix_length <= 0:
        raise GateError("prefix shared-prefix length must be positive")
    # A top-logprob row at position i predicts input token i+1. The shared
    # prefix therefore occupies rows [0, shared_prefix_length-2]. Batch-shape
    # reductions may legitimately differ there; the branch rows are the
    # scheduler isolation proof and must remain stable.
    branch_start = max(0, shared_prefix_length - 1)
    left: list[int] = []
    right: list[int] = []
    branch_left: list[int] = []
    branch_right: list[int] = []
    branch_mismatches: list[dict[str, int]] = []
    for row_index, (batch_row, sequential_row) in enumerate(zip(batch, sequential)):
        if (
            not isinstance(batch_row, list)
            or not isinstance(sequential_row, list)
            or len(batch_row) != len(sequential_row)
            or any(
                isinstance(token, bool) or not isinstance(token, int)
                for token in (*batch_row, *sequential_row)
            )
        ):
            raise GateError("prefix teacher-forced rows are malformed")
        left.extend(batch_row)
        right.extend(sequential_row)
        branch_left.extend(batch_row[branch_start:])
        branch_right.extend(sequential_row[branch_start:])
        branch_mismatches.extend(
            {
                "row": row_index,
                "position": branch_start + offset,
                "batch_token": batch_token,
                "sequential_token": sequential_token,
            }
            for offset, (batch_token, sequential_token) in enumerate(
                zip(
                    batch_row[branch_start:],
                    sequential_row[branch_start:],
                )
            )
            if batch_token != sequential_token
        )
    if not right:
        raise GateError("prefix teacher-forced proof is empty")
    if not branch_right:
        raise GateError("prefix branch teacher-forced proof is empty")
    matches = sum(a == b for a, b in zip(left, right))
    ratio = matches / len(right)
    branch_matches = sum(a == b for a, b in zip(branch_left, branch_right))
    branch_ratio = branch_matches / len(branch_right)
    if enforce and branch_ratio < AGREEMENT_BAR:
        raise GateError(
            f"prefix branch top-1 agreement {branch_ratio:.6f} < {AGREEMENT_BAR:.2f}; "
            "mismatches=" + json.dumps(branch_mismatches[:8], separators=(",", ":"))
        )
    return {
        "matches": matches,
        "total": len(right),
        "ratio": ratio,
        "branch_matches": branch_matches,
        "branch_total": len(branch_right),
        "branch_ratio": branch_ratio,
    }


def _validate_observation(
    label: str,
    observation: Mapping[str, Any],
    teacher_token_count: int,
    *,
    require_prefix_proof: bool,
) -> None:
    teacher = observation.get("teacher_forced")
    if (
        not isinstance(teacher, dict)
        or teacher.get("batch_size") != TEACHER_BATCH_SIZE
        or teacher.get("prompt_tokens") != TEACHER_PROMPT_TOKENS
        or teacher.get("teacher_steps") != TEACHER_GENERATION_STEPS
        or len(teacher.get("top1_ids", [])) != teacher_token_count
        or len(teacher.get("top1_logprobs", [])) != teacher_token_count
    ):
        raise GateError(f"reference {label} teacher-forced case is malformed")
    _teacher_batch_sequential_agreement(
        teacher,
        required=require_prefix_proof,
        enforce=False,
    )
    sequential_logprobs = teacher.get("sequential_top1_logprobs")
    if require_prefix_proof and (
        not isinstance(sequential_logprobs, list)
        or len(sequential_logprobs) != teacher_token_count
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in sequential_logprobs
        )
    ):
        raise GateError(f"reference {label} sequential teacher logprobs are malformed")
    expected_prefix = observation.get("prefix_batch")
    if not isinstance(expected_prefix, dict):
        raise GateError(f"reference {label} prefix observation is malformed")
    _prefix_agreement(
        expected_prefix,
        required=require_prefix_proof,
        enforce=False,
    )
    if require_prefix_proof:
        _prefix_agreement(
            {
                "batch_teacher_top1": expected_prefix.get("sequential_teacher_top1"),
                "sequential_teacher_top1": expected_prefix.get(
                    "prefix_reuse_teacher_top1"
                ),
                "shared_prefix_length": expected_prefix.get("shared_prefix_length"),
            },
            required=True,
        )
    paris = observation.get("paris")
    if not isinstance(paris, dict) or "paris" not in str(paris.get("text", "")).lower():
        raise GateError(f"reference {label} Paris probe does not answer Paris")


def validate_reference(reference: Mapping[str, Any]) -> None:
    if reference.get("schema_version") != REFERENCE_SCHEMA_VERSION:
        raise GateError("unsupported Qwen3.5 TP2 reference schema")
    if reference.get("kind") != "enginetailor.qwen35-sglang-tp2-reference":
        raise GateError("wrong Qwen3.5 TP2 reference kind")
    identity = reference.get("identity")
    if not isinstance(identity, dict):
        raise GateError("reference identity is missing")
    required_identity = {
        "model_revision": MODEL_REVISION,
        "sglang_base_commit": BASE_SGLANG_COMMIT,
        "sglang_capture_commit": BASE_SGLANG_COMMIT,
        "reference_backend": NATIVE_ORACLE,
        "parity_backend": PARITY_BACKEND,
        "tp_size": 2,
        "kv_cache_dtype": "bf16",
    }
    for key, expected in required_identity.items():
        if identity.get(key) != expected:
            raise GateError(f"reference identity mismatch: {key}")
    if (
        identity.get("checkpoint_manifest_sha256")
        != EXPECTED_CHECKPOINT_MANIFEST_SHA256
    ):
        raise GateError("reference checkpoint manifest digest is not owner-approved")
    inputs = reference.get("inputs")
    expected = reference.get("expected")
    backend_reference = reference.get("backend_reference")
    if (
        not isinstance(inputs, dict)
        or not isinstance(expected, dict)
        or not isinstance(backend_reference, dict)
    ):
        raise GateError("reference inputs/native/parity observations are missing")
    teacher_token_count = _teacher_token_count(inputs)
    continuations = _teacher_continuations(inputs)
    native_teacher_ids = reference.get("native_teacher_top1_ids")
    if (
        not isinstance(native_teacher_ids, list)
        or [token for row in continuations for token in row] != native_teacher_ids
    ):
        raise GateError(
            "reference teacher continuation does not match the native oracle"
        )
    prefix = inputs.get("prefix_batch_ids")
    if not isinstance(prefix, list) or len(prefix) < 2:
        raise GateError("reference prefix batch must contain at least two rows")
    for label, observation, require_prefix_proof in (
        ("native", expected, False),
        ("parity", backend_reference, True),
    ):
        _validate_observation(
            label,
            observation,
            teacher_token_count,
            require_prefix_proof=require_prefix_proof,
        )
    runtime_artifacts = reference.get("parity_runtime_artifacts")
    if not isinstance(runtime_artifacts, list) or not any(
        isinstance(row, dict)
        and "libnccl" in str(row.get("path", "")).lower()
        and isinstance(row.get("sha256"), str)
        and len(row["sha256"]) == 64
        for row in runtime_artifacts
    ):
        raise GateError("reference parity runtime does not bind a loaded NCCL DSO")


def judge(
    observation: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    allow_native_observation: bool = False,
) -> dict[str, Any]:
    """Judge a candidate observation against the selected protected snapshot."""
    validate_reference(reference)
    expected = reference["expected"]
    observed_teacher = observation.get("teacher_forced")
    expected_teacher = expected["teacher_forced"]
    if not isinstance(observed_teacher, dict):
        raise GateError("candidate teacher-forced observation is missing")
    observed_ids = observed_teacher.get("top1_ids")
    expected_ids = expected_teacher["top1_ids"]
    if not isinstance(observed_ids, list) or len(observed_ids) != len(expected_ids):
        raise GateError("candidate teacher-forced cardinality mismatch")
    matches = sum(left == right for left, right in zip(observed_ids, expected_ids))
    agreement = matches / len(expected_ids)
    if agreement < AGREEMENT_BAR:
        raise GateError(
            f"teacher-forced top-1 agreement {agreement:.6f} < {AGREEMENT_BAR:.2f}"
        )

    observed_values = observed_teacher.get("top1_logprobs")
    expected_values = expected_teacher["top1_logprobs"]
    if not isinstance(observed_values, list) or len(observed_values) != len(
        expected_values
    ):
        raise GateError("candidate teacher-forced logprob cardinality mismatch")
    deltas = [
        abs(float(a) - float(b)) for a, b in zip(observed_values, expected_values)
    ]
    mean_abs = sum(deltas) / len(deltas)
    max_abs = max(deltas)
    if mean_abs > MAX_LOGPROB_MEAN_ABS or max_abs > MAX_LOGPROB_ABS:
        raise GateError(
            f"FP8 backend logprob parity failed: mean_abs={mean_abs:.6g}, "
            f"max_abs={max_abs:.6g}"
        )

    sequential_agreement: float | None = None
    sequential_mean_abs: float | None = None
    sequential_max_abs: float | None = None
    if not allow_native_observation:
        sequential_ids = observed_teacher.get("sequential_top1_ids")
        expected_sequential_ids = expected_teacher.get(
            "sequential_top1_ids",
            expected_ids,
        )
        if not isinstance(sequential_ids, list) or len(sequential_ids) != len(
            expected_sequential_ids
        ):
            raise GateError("candidate sequential teacher cardinality mismatch")
        sequential_matches = sum(
            left == right
            for left, right in zip(sequential_ids, expected_sequential_ids)
        )
        sequential_agreement = sequential_matches / len(expected_sequential_ids)
        if sequential_agreement < AGREEMENT_BAR:
            raise GateError(
                "sequential teacher-forced top-1 agreement "
                f"{sequential_agreement:.6f} < {AGREEMENT_BAR:.2f}"
            )
        sequential_values = observed_teacher.get("sequential_top1_logprobs")
        expected_sequential_values = expected_teacher.get(
            "sequential_top1_logprobs",
            expected_values,
        )
        if not isinstance(sequential_values, list) or len(sequential_values) != len(
            expected_sequential_values
        ):
            raise GateError("candidate sequential logprob cardinality mismatch")
        sequential_deltas = [
            abs(float(left) - float(right))
            for left, right in zip(
                sequential_values,
                expected_sequential_values,
            )
        ]
        sequential_mean_abs = sum(sequential_deltas) / len(sequential_deltas)
        sequential_max_abs = max(sequential_deltas)
        if (
            sequential_mean_abs > MAX_LOGPROB_MEAN_ABS
            or sequential_max_abs > MAX_LOGPROB_ABS
        ):
            raise GateError(
                "sequential FP8 backend logprob parity failed: "
                f"mean_abs={sequential_mean_abs:.6g}, "
                f"max_abs={sequential_max_abs:.6g}"
            )

    paris = observation.get("paris")
    if not isinstance(paris, dict) or "paris" not in str(paris.get("text", "")).lower():
        raise GateError("candidate Paris probe did not answer Paris")
    if paris.get("output_ids") != expected["paris"]["output_ids"]:
        raise GateError("candidate Paris greedy tokens differ from the trusted backend")

    prefix = observation.get("prefix_batch")
    if not isinstance(prefix, dict):
        raise GateError("candidate batch/prefix observation is missing")
    prefix_report = _prefix_agreement(
        prefix,
        required=not allow_native_observation,
        enforce=False,
    )
    teacher_batch_sequential_report = _teacher_batch_sequential_agreement(
        observed_teacher,
        required=not allow_native_observation,
        enforce=False,
    )
    prefix_reuse_report = (
        {"branch_ratio": None}
        if allow_native_observation
        else _prefix_agreement(
            {
                "batch_teacher_top1": prefix.get("sequential_teacher_top1"),
                "sequential_teacher_top1": prefix.get("prefix_reuse_teacher_top1"),
                "shared_prefix_length": prefix.get("shared_prefix_length"),
            },
            required=True,
        )
    )
    expected_prefix = expected.get("prefix_batch")
    if not isinstance(expected_prefix, Mapping):
        raise GateError("trusted backend lacks a prefix observation")
    expected_batch_top1 = expected_prefix.get("batch_teacher_top1")
    observed_batch_top1 = prefix.get("batch_teacher_top1")
    cross_prefix_ratio: float | None = None
    if expected_batch_top1 is not None:
        comparison = _prefix_agreement(
            {
                "batch_teacher_top1": observed_batch_top1,
                "sequential_teacher_top1": expected_batch_top1,
                "shared_prefix_length": prefix.get("shared_prefix_length"),
            },
            required=True,
            enforce=False,
        )
        cross_prefix_ratio = comparison["branch_ratio"]
    return {
        "teacher_forced_tokens": len(expected_ids),
        "teacher_forced_matches": matches,
        "teacher_forced_agreement": agreement,
        "logprob_mean_abs": mean_abs,
        "logprob_max_abs": max_abs,
        "sequential_teacher_forced_agreement": sequential_agreement,
        "sequential_logprob_mean_abs": sequential_mean_abs,
        "sequential_logprob_max_abs": sequential_max_abs,
        "paris": True,
        "prefix_cases": len(prefix.get("batch_output_ids", [])),
        "teacher_batch_sequential_agreement": teacher_batch_sequential_report["ratio"],
        "prefix_batch_sequential_agreement": prefix_report["ratio"],
        "prefix_branch_agreement": prefix_report.get("branch_ratio"),
        "prefix_reset_reuse_branch_agreement": prefix_reuse_report.get("branch_ratio"),
        "prefix_reference_agreement": cross_prefix_ratio,
    }


def _mutated_reference(reference: Mapping[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(reference)
    ids = mutated["expected"]["teacher_forced"]["top1_ids"]
    if not ids:
        raise GateError("cannot mutate an empty teacher-forced oracle")
    # Every expected token becomes mechanically wrong without inventing a
    # second model runner.  Vocabulary size is intentionally irrelevant: the
    # judge compares integer identities, and +1 cannot equal the source id.
    mutated["expected"]["teacher_forced"]["top1_ids"] = [token + 1 for token in ids]
    return mutated


def _reference_inputs(model_root: Path) -> dict[str, Any]:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise GateError("provider environment has no tokenizers package") from exc
    tokenizer = Tokenizer.from_file(str(model_root / "tokenizer.json"))
    teacher_ids = [
        tokenizer.encode(
            f"Question {row:02d}: What is the capital of France? Answer:"
        ).ids
        for row in range(TEACHER_BATCH_SIZE)
    ]
    if {len(row) for row in teacher_ids} != {TEACHER_PROMPT_TOKENS}:
        raise GateError("pinned tokenizer changed the frozen teacher prompt shape")
    paris_ids = tokenizer.encode(
        "Question: What is the capital of France? Answer with only the city name.\nAnswer:"
    ).ids
    shared = (
        "Shared prefix: deterministic serving must preserve outputs across batching. "
        "Case "
    )
    prefix_ids = [
        tokenizer.encode(shared + suffix).ids
        for suffix in ("alpha concludes:", "beta concludes:", "gamma concludes:")
    ]
    return {
        "teacher_forced_ids": teacher_ids,
        "paris_ids": paris_ids,
        "paris_max_new_tokens": 8,
        "prefix_batch_ids": prefix_ids,
        "prefix_max_new_tokens": 4,
    }


def _native_reference(
    provider: Mapping[str, Any],
    devices: Sequence[int],
    inputs: Mapping[str, Any],
    *,
    reference: bool = True,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Run the protected native oracle in a disposable one-GPU process."""
    nvidia_smi = str(load_provider_contract()["nvidia_smi"])
    # The semantic oracle owns only rank 0 of the ordered lease. The second
    # device is required later by the TP2 parity arm and may still be draining
    # an unmanaged workload while the independently cached oracle is produced.
    if _query_compute_pids((devices[0],), nvidia_smi):
        raise GateError("native-oracle GPU is not idle before launch")
    with tempfile.TemporaryDirectory(prefix="enginetailor-qwen35-native-oracle-") as temporary:
        root = Path(temporary)
        input_path = root / "inputs.json"
        output_path = root / "observation.json"
        log_path = root / "native-oracle.log"
        input_path.write_text(
            json.dumps(inputs, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        environment = dict(os.environ)
        environment.update(
            {
                "ENGINETAILOR_MODEL_DIR": str(provider["model_root"]),
                "CUDA_VISIBLE_DEVICES": str(devices[0]),
                "PYTHONNOUSERSITE": "1",
                "PYTHONPATH": str(_REPO),
            }
        )
        with log_path.open("w", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                [
                    str(provider["python"]),
                    "-m",
                    "enginetailor.models.qwen35.sglang_tp2_contract",
                    (
                        "--native-reference-worker"
                        if reference
                        else "--native-candidate-worker"
                    ),
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                cwd=_REPO,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
            try:
                deadline = time.monotonic() + timeout
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise GateError("native semantic oracle timed out")
                    _audit_server_processes((devices[0],), nvidia_smi, process.pid)
                    time.sleep(1)
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=15)
        if process.returncode:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                -20:
            ]
            raise GateError(
                f"native semantic oracle failed with rc={process.returncode}: {tail}"
            )
        observation = _read_json(output_path)
        deadline = time.monotonic() + 30
        while _query_compute_pids((devices[0],), nvidia_smi):
            if time.monotonic() >= deadline:
                raise GateError("native semantic oracle left a GPU process behind")
            time.sleep(1)
        return observation


def _with_expected(
    reference: Mapping[str, Any], expected: Mapping[str, Any]
) -> dict[str, Any]:
    selected = copy.deepcopy(reference)
    selected["expected"] = copy.deepcopy(expected)
    return selected


def _inputs_sha256(inputs: Mapping[str, Any]) -> str:
    payload = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validated_native_cache(
    path: Path,
    *,
    inputs: Mapping[str, Any],
    checkpoint_sha256: str,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    cache = _read_json(path)
    if cache.get("schema") != NATIVE_CACHE_SCHEMA:
        raise GateError("native cache has the wrong schema")
    if cache.get("source_commit") != BASE_SGLANG_COMMIT:
        raise GateError("native cache has the wrong source commit")
    if cache.get("checkpoint_manifest_sha256") != checkpoint_sha256:
        raise GateError("native cache has the wrong checkpoint identity")
    if cache.get("inputs_sha256") != _inputs_sha256(inputs):
        raise GateError("native cache has the wrong workload identity")
    expected = cache.get("expected")
    if not isinstance(expected, dict):
        raise GateError("native cache has no semantic observation")
    _validate_observation(
        "native cache",
        expected,
        _teacher_token_count(inputs),
        require_prefix_proof=False,
    )
    return expected


def capture_native_cache(output: Path, *, reference: bool = True) -> dict[str, Any]:
    """Capture only the one-GPU semantic oracle for a later TP2 transaction."""

    config = load_provider_contract()
    provider = _validate_provider(config)
    try:
        lease = (Path.cwd() / ".gpu-lease").read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise GateError(f"cannot read GPU lease: {exc}") from exc
    devices = validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    row = _query_gpu_rows((devices[0],))[0]
    if row["accelerator_class"] != config["accelerator_class"]:
        raise GateError(f"wrong native-oracle accelerator class: {row['accelerator_class']}")
    if row["memory_total_mib"] < int(config["minimum_memory_mib"]):
        raise GateError("native-oracle accelerator does not meet the memory floor")
    inputs = _reference_inputs(provider["model_root"])
    checkpoint = checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise GateError("complete checkpoint content is not owner-approved")
    expected = _native_reference(provider, devices, inputs, reference=reference)
    _validate_observation(
        "native cache",
        expected,
        _teacher_token_count(inputs),
        require_prefix_proof=False,
    )
    cache = {
        "schema": (NATIVE_CACHE_SCHEMA if reference else NATIVE_CANDIDATE_SCHEMA),
        "source_commit": BASE_SGLANG_COMMIT,
        "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
        "inputs_sha256": _inputs_sha256(inputs),
        "expected": expected,
    }
    _atomic_write_json(output, cache)
    return cache


def capture_reference(
    output: Path,
    *,
    native_cache: Path | None = None,
    diagnostic_output: Path | None = None,
) -> dict[str, Any]:
    """Capture the protected alternative-backend snapshot after full admission."""
    config = load_provider_contract()
    provider = _validate_provider(config)
    lease_path = Path.cwd() / ".gpu-lease"
    try:
        lease = lease_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise GateError(f"cannot read GPU lease: {exc}") from exc
    devices = validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    rows = _query_gpu_rows(devices)
    for row in rows:
        if row["accelerator_class"] != config["accelerator_class"]:
            raise GateError(f"wrong accelerator class: {row['accelerator_class']}")
        if row["memory_total_mib"] < int(config["minimum_memory_mib"]):
            raise GateError("leased accelerator does not meet the memory floor")
        if row["memory_used_mib"] >= 1024:
            raise GateError(
                f"leased accelerator {row['index']} is not idle: "
                f"{row['memory_used_mib']} MiB used"
            )
    inputs = _reference_inputs(provider["model_root"])
    checkpoint = checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise GateError("complete checkpoint content is not owner-approved")
    native_expected = (
        _validated_native_cache(
            native_cache,
            inputs=inputs,
            checkpoint_sha256=checkpoint["manifest_sha256"],
        )
        if native_cache is not None
        else None
    )
    if native_expected is None:
        native_expected = _native_reference(provider, devices, inputs)
        if native_cache is not None:
            _atomic_write_json(
                native_cache,
                {
                    "schema": NATIVE_CACHE_SCHEMA,
                    "source_commit": BASE_SGLANG_COMMIT,
                    "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
                    "inputs_sha256": _inputs_sha256(inputs),
                    "expected": native_expected,
                },
            )
            _emit(
                "native_cache_written",
                path=str(native_cache),
                sha256=_sha256(native_cache),
            )
    inputs = _with_teacher_continuations(inputs, native_expected)
    with _server(provider, devices, backend=PARITY_BACKEND) as (
        base_url,
        parity_process,
        _,
    ):
        parity_expected = observe(base_url, inputs)
        parity_pids = _audit_server_processes(
            devices, str(config["nvidia_smi"]), parity_process.pid
        )
        parity_runtime_artifacts = mapped_runtime_artifacts(parity_pids)
    reference = {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "kind": "enginetailor.qwen35-sglang-tp2-reference",
        "identity": {
            "model_revision": MODEL_REVISION,
            "sglang_base_commit": BASE_SGLANG_COMMIT,
            "sglang_capture_commit": provider["source_head"],
            "reference_backend": NATIVE_ORACLE,
            "parity_backend": PARITY_BACKEND,
            "tp_size": 2,
            "kv_cache_dtype": "bf16",
            "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
        },
        "inputs": inputs,
        "native_teacher_top1_ids": list(native_expected["teacher_forced"]["top1_ids"]),
        "expected": native_expected,
        "backend_reference": parity_expected,
        "parity_runtime_artifacts": parity_runtime_artifacts,
    }
    try:
        validate_reference(reference)
        # The trusted SGLang alternative must first qualify against the independent
        # native semantics; otherwise it cannot become the DeepGEMM parity arm.
        judge(parity_expected, reference)
    except GateError as exc:
        if diagnostic_output is not None:
            diagnostic = {
                "schema": "enginetailor.qwen35-sglang-tp2-capture-diagnostic/1",
                "status": "failed",
                "reason": str(exc),
                "candidate_reference": reference,
            }
            _atomic_write_json(diagnostic_output, diagnostic)
            _emit(
                "capture_diagnostic_written",
                path=str(diagnostic_output),
                sha256=_sha256(diagnostic_output),
                reason=str(exc),
            )
        raise
    _atomic_write_json(output, reference)
    return reference


def run_faithful(reference: Mapping[str, Any]) -> dict[str, Any]:
    config = load_provider_contract()
    provider = _validate_provider(config)
    checkpoint = checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise GateError("complete checkpoint content is not owner-approved")
    if (
        checkpoint["manifest_sha256"]
        != reference["identity"]["checkpoint_manifest_sha256"]
    ):
        raise GateError("complete checkpoint content differs from trusted reference")
    try:
        lease = (Path.cwd() / ".gpu-lease").read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise GateError(f"cannot read GPU lease: {exc}") from exc
    devices = validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    rows = _query_gpu_rows(devices)
    for row in rows:
        if row["accelerator_class"] != config["accelerator_class"]:
            raise GateError(f"wrong accelerator class: {row['accelerator_class']}")
        if row["memory_total_mib"] < int(config["minimum_memory_mib"]):
            raise GateError("leased accelerator does not meet the memory floor")
        if row["memory_used_mib"] >= 1024:
            raise GateError(
                f"leased accelerator {row['index']} is not idle: "
                f"{row['memory_used_mib']} MiB used"
            )
    _emit(
        "provider_admission",
        devices=list(devices),
        source_head=provider["source_head"],
        backend=CANDIDATE_BACKEND,
        gpu_rows=rows,
    )
    with _server(provider, devices, backend=CANDIDATE_BACKEND) as (
        base_url,
        candidate_process,
        _,
    ):
        graph_observation = observe(base_url, reference["inputs"])
        capacity_report = capacity_probe(base_url, provider["model_root"])
        candidate_pids = _audit_server_processes(
            devices, str(config["nvidia_smi"]), candidate_process.pid
        )
        graph_runtime_artifacts = mapped_runtime_artifacts(candidate_pids)
    graph_semantic_report = judge(graph_observation, reference)
    graph_parity_report = judge(
        graph_observation,
        _with_expected(reference, reference["backend_reference"]),
    )

    # A fresh process is intentional: it proves reset/reload behavior as well
    # as eager execution, rather than toggling mutable state in one server.
    with _server(
        provider,
        devices,
        backend=CANDIDATE_BACKEND,
        disable_cuda_graph=True,
    ) as (base_url, eager_process, _):
        eager_observation = observe(base_url, reference["inputs"])
        eager_pids = _audit_server_processes(
            devices, str(config["nvidia_smi"]), eager_process.pid
        )
        eager_runtime_artifacts = mapped_runtime_artifacts(eager_pids)
    eager_semantic_report = judge(eager_observation, reference)
    eager_parity_report = judge(
        eager_observation,
        _with_expected(reference, reference["backend_reference"]),
    )
    graph_eager_report = judge(
        graph_observation,
        _with_expected(reference, eager_observation),
    )
    report = {
        **graph_semantic_report,
        "parity_teacher_forced_agreement": graph_parity_report[
            "teacher_forced_agreement"
        ],
        "parity_logprob_mean_abs": graph_parity_report["logprob_mean_abs"],
        "parity_logprob_max_abs": graph_parity_report["logprob_max_abs"],
        "eager_teacher_forced_agreement": eager_semantic_report[
            "teacher_forced_agreement"
        ],
        "eager_logprob_mean_abs": eager_semantic_report["logprob_mean_abs"],
        "eager_logprob_max_abs": eager_semantic_report["logprob_max_abs"],
        "eager_parity_teacher_forced_agreement": eager_parity_report[
            "teacher_forced_agreement"
        ],
        "eager_parity_logprob_mean_abs": eager_parity_report["logprob_mean_abs"],
        "eager_parity_logprob_max_abs": eager_parity_report["logprob_max_abs"],
        "graph_eager_teacher_forced_agreement": graph_eager_report[
            "teacher_forced_agreement"
        ],
        "graph_eager_logprob_mean_abs": graph_eager_report["logprob_mean_abs"],
        "graph_eager_logprob_max_abs": graph_eager_report["logprob_max_abs"],
    }
    report.update(
        {
            "candidate_backend": CANDIDATE_BACKEND,
            "reference_backend": NATIVE_ORACLE,
            "parity_backend": PARITY_BACKEND,
            "source_head": provider["source_head"],
            "devices": list(devices),
            "graph_runtime_artifacts": graph_runtime_artifacts,
            "eager_runtime_artifacts": eager_runtime_artifacts,
            "capacity": capacity_report,
        }
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp8-baseline-attr", required=True)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument(
        "--capture-reference",
        type=Path,
        help="owner-only capture path; never registered as an acceptance flag",
    )
    parser.add_argument(
        "--native-cache",
        type=Path,
        help="owner-only restart cache for the independent native observation",
    )
    parser.add_argument(
        "--capture-diagnostic",
        type=Path,
        help="owner-only failed-capture diagnostic; never accepted as a reference",
    )
    parser.add_argument(
        "--capture-native-only",
        type=Path,
        help="owner-only one-GPU semantic-cache capture path",
    )
    parser.add_argument(
        "--capture-native-candidate",
        type=Path,
        help="owner-only native FP8-path diagnostic; never a semantic reference",
    )
    args = parser.parse_args(argv)
    if args.fp8_baseline_attr != EXPECTED_ATTR:
        print(
            "Qwen3.5 SGLang TP2 gate: FAIL — wrong FP8 baseline declaration",
            file=sys.stderr,
        )
        return 1
    try:
        if not args.negative_control and os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
            raise GateError("faithful and capture modes require ENGINETAILOR_PREFILL_GEMM=fp8")
        if (
            args.native_cache is not None or args.capture_diagnostic is not None
        ) and args.capture_reference is None:
            raise GateError(
                "--native-cache/--capture-diagnostic require --capture-reference"
            )
        if args.capture_native_only is not None:
            if (
                args.negative_control
                or args.capture_reference is not None
                or args.capture_native_candidate is not None
            ):
                raise GateError(
                    "native-only, final capture, and negative-control modes are exclusive"
                )
            cache = capture_native_cache(args.capture_native_only.resolve())
            _emit(
                "native_cache_captured",
                path=str(args.capture_native_only.resolve()),
                sha256=_sha256(args.capture_native_only.resolve()),
                teacher_forced_tokens=len(
                    cache["expected"]["teacher_forced"]["top1_ids"]
                ),
            )
            return 0
        if args.capture_native_candidate is not None:
            if args.negative_control or args.capture_reference is not None:
                raise GateError(
                    "native candidate, final capture, and negative-control modes are exclusive"
                )
            cache = capture_native_cache(
                args.capture_native_candidate.resolve(),
                reference=False,
            )
            _emit(
                "native_candidate_diagnostic_captured",
                path=str(args.capture_native_candidate.resolve()),
                sha256=_sha256(args.capture_native_candidate.resolve()),
                teacher_forced_tokens=len(
                    cache["expected"]["teacher_forced"]["top1_ids"]
                ),
            )
            return 0
        if args.capture_reference is not None:
            if args.negative_control:
                raise GateError(
                    "capture and negative-control modes are mutually exclusive"
                )
            reference = capture_reference(
                args.capture_reference.resolve(),
                native_cache=(
                    args.native_cache.resolve()
                    if args.native_cache is not None
                    else None
                ),
                diagnostic_output=(
                    args.capture_diagnostic.resolve()
                    if args.capture_diagnostic is not None
                    else None
                ),
            )
            _emit(
                "reference_captured",
                path=str(args.capture_reference.resolve()),
                sha256=_sha256(args.capture_reference.resolve()),
                teacher_forced_tokens=len(
                    reference["expected"]["teacher_forced"]["top1_ids"]
                ),
            )
            return 0

        reference = _load_protected_reference()
        if args.negative_control:
            try:
                judge(
                    reference["expected"],
                    _mutated_reference(reference),
                    allow_native_observation=True,
                )
            except GateError as exc:
                _emit("negative_control", convicted=True, reason=str(exc))
                print("CONTROL PASS: mechanically corrupted teacher oracle convicted")
                return 0
            raise GateError("mechanically corrupted teacher oracle was not convicted")

        report = run_faithful(reference)
        _emit("quality_report", **report)
        print("GATE PASS: Qwen3.5-122B FP8 SGLang TP2 DeepGEMM parity qualified")
        return 0
    except (GateError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Qwen3.5 SGLang TP2 gate: FAIL — {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
