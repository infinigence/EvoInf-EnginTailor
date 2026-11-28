"""Owner-controlled P0 profiler and expert-routing evidence capture.

This module does not benchmark an optimization candidate.  It launches the
same pinned SGLang TP2 provider as the protected gate, records one exact
frozen request per workload bucket, and archives:

* rank-local torch-profiler traces;
* exact per-layer logical-expert histograms;
* deterministic uniform and bounded adversarial replay controls;
* process ancestry, runtime artifact, provider, and cleanup receipts.

The capture is deliberately separate from the throughput benchmark: profiler
and routing-observation overhead must never contaminate the frozen performance
matrix.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from enginetailor.models.qwen35 import bench_sglang_tp2 as bench
from enginetailor.models.qwen35 import gate_sglang_tp2 as gate
from enginetailor.models.qwen35.sglang_tp2_contract import BENCHMARK_SERVER_CONTEXT_LENGTH

REPORT_SCHEMA = "enginetailor.qwen35-sglang-tp2-profile-capture/2"
TOP_K = 8
EXPECTED_LAYERS = 48
EXPECTED_EXPERTS = 256
PROFILE_ACTIVITIES = ("CPU", "GPU")
ROUTING_OBSERVATION_MOE_BACKEND = "flashinfer_trtllm"
FROZEN_MATRIX = (
    Path("runs")
    / "qwen35-122b-a10b-fp8-sm100-tp2-p0"
    / "frozen-matrix-v2.json"
)


class CaptureError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path, *, root: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": resolved.relative_to(root.resolve()).as_posix(),
        "size": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _source_artifact(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "size": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _frozen_case_hashes(path: Path) -> dict[str, dict[str, str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CaptureError(f"cannot read frozen matrix {path}: {exc}") from exc
    rows = payload.get("raw_samples") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list) or not rows:
        raise CaptureError("frozen matrix has no raw_samples")
    hashes: dict[str, dict[str, str]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise CaptureError("frozen matrix sample is not an object")
        case_id = row.get("case_id")
        input_sha256 = row.get("input_sha256")
        output_sha256 = row.get("output_sha256")
        if (
            not isinstance(case_id, str)
            or not case_id
            or not isinstance(input_sha256, str)
            or len(input_sha256) != 64
            or not isinstance(output_sha256, str)
            or len(output_sha256) != 64
        ):
            raise CaptureError("frozen matrix sample hashes are malformed")
        observed = {
            "input_sha256": input_sha256,
            "output_sha256": output_sha256,
        }
        previous = hashes.setdefault(case_id, observed)
        if previous != observed:
            raise CaptureError(f"frozen matrix hashes drift within {case_id}")
    return hashes


def _persist_case_record(root: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """Journal one completed arm before a later arm or final join can fail."""

    case_id = str(record["case_id"])
    arm = str(record.get("profile_kind", "routing"))
    if arm not in {"mapping", "routing", "formal"}:
        raise CaptureError(f"invalid capture arm {arm!r}")
    path = root / "cases" / case_id / arm / "record.json"
    _write_json(path, dict(record))
    return _artifact(path, root=root)


def _write_failure_receipt(output_dir: str, exc: BaseException) -> None:
    """Best-effort durable failure receipt for an otherwise fail-closed run."""

    try:
        root = _normalized_output_root(output_dir)
        completed = [
            _artifact(path, root=root)
            for path in sorted((root / "cases").glob("*/*/record.json"))
        ]
        _write_json(
            root / "failure.json",
            {
                "schema": REPORT_SCHEMA,
                "status": "fail",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "completed_case_records": completed,
            },
        )
    except (CaptureError, OSError, ValueError):
        # Preserve the original failure and stderr/stdout contract even when
        # the destination itself is invalid or unwritable.
        return


def _normalized_output_root(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise CaptureError("--output-dir must be a normalized relative path")
    cwd = Path.cwd().resolve()
    destination = (cwd / path).resolve()
    if not destination.is_relative_to(cwd):
        raise CaptureError("capture output escapes the task worktree")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _post(base_url: str, path: str, payload: Mapping[str, Any] | None = None) -> str:
    body = None
    headers: dict[str, str] = {}
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        base_url + path,
        data=body,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600.0) as response:
        if response.status != 200:
            raise CaptureError(f"{path} returned HTTP {response.status}")
        return response.read().decode("utf-8", errors="replace")


def _wait_for_files(
    directory: Path,
    pattern: str,
    *,
    minimum: int,
    timeout: float = 180.0,
    require_complete_trace: bool = False,
) -> list[Path]:
    deadline = time.monotonic() + timeout
    stable: tuple[tuple[str, int], ...] | None = None
    stable_since = 0.0
    while time.monotonic() < deadline:
        paths = sorted(directory.glob(pattern))
        snapshot = tuple((str(path), path.stat().st_size) for path in paths)
        if len(paths) >= minimum and all(size > 0 for _, size in snapshot):
            if snapshot == stable:
                if time.monotonic() - stable_since >= 2.0:
                    if require_complete_trace and not all(
                        _trace_stream_is_complete(path) for path in paths
                    ):
                        # Export may pause long enough to look size-stable.  Do
                        # not tear the provider down while gzip writers are
                        # still open; wait for another stable interval.
                        stable = None
                        continue
                    return paths
            else:
                stable = snapshot
                stable_since = time.monotonic()
        time.sleep(0.25)
    raise CaptureError(
        f"timed out waiting for {minimum} stable {pattern} files in {directory}"
    )


def _trace_stream_is_complete(path: Path) -> bool:
    """Stream through a torch trace and require gzip EOF plus JSON boundaries."""

    first_nonspace: int | None = None
    last_nonspace: int | None = None
    try:
        with gzip.open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                stripped = chunk.strip()
                if not stripped:
                    continue
                if first_nonspace is None:
                    first_nonspace = stripped[0]
                last_nonspace = stripped[-1]
    except (EOFError, OSError):
        return False
    return first_nonspace == ord("{") and last_nonspace == ord("}")


def _uniform_row(total: int, experts: int = EXPECTED_EXPERTS) -> list[int]:
    quotient, remainder = divmod(total, experts)
    return [quotient + (1 if expert < remainder else 0) for expert in range(experts)]


def _adversarial_row(
    total: int,
    *,
    active_experts: int = TOP_K,
    experts: int = EXPECTED_EXPERTS,
) -> list[int]:
    if active_experts <= 0 or active_experts > experts:
        raise CaptureError("invalid adversarial active-expert bound")
    row = [0] * experts
    quotient, remainder = divmod(total, active_experts)
    for expert in range(active_experts):
        row[expert] = quotient + (1 if expert < remainder else 0)
    return row


def _sum_histograms(rows: Sequence[Sequence[Sequence[int]]]) -> list[list[int]]:
    if not rows:
        return [[0] * EXPECTED_EXPERTS for _ in range(EXPECTED_LAYERS)]
    result = [[0] * EXPECTED_EXPERTS for _ in range(EXPECTED_LAYERS)]
    for histogram in rows:
        if len(histogram) != EXPECTED_LAYERS:
            raise CaptureError("expert record has the wrong layer count")
        for layer, values in enumerate(histogram):
            if len(values) != EXPECTED_EXPERTS:
                raise CaptureError("expert record has the wrong expert count")
            for expert, value in enumerate(values):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise CaptureError("expert histogram contains an invalid count")
                result[layer][expert] += value
    return result


def summarize_expert_counts(
    pass_histograms: Sequence[Sequence[Sequence[int]]],
    *,
    batch_size: int,
    input_length: int,
    output_length: int,
) -> dict[str, Any]:
    """Normalize TP-replicated counts and split prefill from decode passes."""

    # SGLang's bounded stat recorder serializes the complete circular buffer,
    # including never-written zero slots.  They are storage capacity, not
    # forward passes.
    pass_histograms = [
        histogram
        for histogram in pass_histograms
        if any(value for layer in histogram for value in layer)
    ]
    if not pass_histograms:
        raise CaptureError(
            "expert recorder produced no routed counts; CUDA Graph replay may "
            "have bypassed the recorder hook"
        )
    raw_total = _sum_histograms(pass_histograms)
    expected_tokens_per_layer = batch_size * (input_length + max(output_length - 1, 0))
    expected_assignments = expected_tokens_per_layer * TOP_K
    layer_totals = [sum(row) for row in raw_total]
    if not layer_totals or any(total != layer_totals[0] for total in layer_totals):
        raise CaptureError("expert record has inconsistent per-layer totals")
    if expected_assignments <= 0 or layer_totals[0] % expected_assignments:
        raise CaptureError("expert record cannot be normalized to the frozen workload")
    replication_factor = layer_totals[0] // expected_assignments
    if replication_factor not in (1, 2):
        raise CaptureError(
            f"unexpected TP expert-count replication factor {replication_factor}"
        )

    normalized_passes: list[list[list[int]]] = []
    for histogram in pass_histograms:
        normalized: list[list[int]] = []
        for values in histogram:
            if any(value % replication_factor for value in values):
                raise CaptureError("TP-replicated expert count is not exactly divisible")
            normalized.append([value // replication_factor for value in values])
        normalized_passes.append(normalized)

    decode_assignments_per_layer = batch_size * TOP_K
    prefill_passes: list[list[list[int]]] = []
    decode_passes: list[list[list[int]]] = []
    for histogram in normalized_passes:
        totals = [sum(row) for row in histogram]
        if any(total != totals[0] for total in totals):
            raise CaptureError("one forward pass has inconsistent layer totals")
        if totals[0] == decode_assignments_per_layer and output_length > 1:
            decode_passes.append(histogram)
        else:
            prefill_passes.append(histogram)

    prefill = _sum_histograms(prefill_passes)
    decode = _sum_histograms(decode_passes)
    combined = _sum_histograms(normalized_passes)
    if any(sum(row) != expected_assignments for row in combined):
        raise CaptureError("normalized expert record does not close the workload total")

    controls = {
        "uniform": [_uniform_row(sum(row)) for row in combined],
        "adversarial_top8": [_adversarial_row(sum(row)) for row in combined],
        "adversarial_active_logical_experts": list(range(TOP_K)),
    }
    return {
        "tp_replication_factor_removed": replication_factor,
        "recorded_forward_passes": len(normalized_passes),
        "prefill_forward_passes": len(prefill_passes),
        "decode_forward_passes": len(decode_passes),
        "expected_tokens_per_layer": expected_tokens_per_layer,
        "expected_assignments_per_layer": expected_assignments,
        "prefill_per_layer": prefill,
        "decode_per_layer": decode,
        "combined_per_layer": combined,
        "replay_controls": controls,
    }


def summarize_routed_expert_rows(
    encoded_rows: Sequence[str],
    *,
    batch_size: int,
    input_length: int,
    output_length: int,
) -> dict[str, Any]:
    """Aggregate SGLang's exact logical routed-expert response tensors.

    Each response tensor is ``[input_length + output_length - 1, 48, 8]``.
    Unlike the EPLB stat recorder, this capturer is installed before model
    compilation and its device-buffer writes therefore survive compiled MoE
    execution.  The raw base64 tensors are reduced immediately and are not
    retained as evidence payloads.
    """

    import numpy as np

    if len(encoded_rows) != batch_size:
        raise CaptureError(
            f"routed-expert response has {len(encoded_rows)} rows; expected {batch_size}"
        )
    route_tokens = input_length + max(output_length - 1, 0)
    expected_values = route_tokens * EXPECTED_LAYERS * TOP_K
    prefill = [[0] * EXPECTED_EXPERTS for _ in range(EXPECTED_LAYERS)]
    decode = [[0] * EXPECTED_EXPERTS for _ in range(EXPECTED_LAYERS)]
    raw_sha256: list[str] = []
    for row_index, encoded in enumerate(encoded_rows):
        if not isinstance(encoded, str) or not encoded:
            raise CaptureError(f"routed-expert row {row_index} is missing")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise CaptureError(
                f"routed-expert row {row_index} is not canonical base64"
            ) from exc
        raw_sha256.append(hashlib.sha256(raw).hexdigest())
        values = np.frombuffer(raw, dtype="<i4")
        if values.size != expected_values:
            raise CaptureError(
                f"routed-expert row {row_index} has {values.size} values; "
                f"expected {expected_values}"
            )
        if values.size and (
            int(values.min()) < 0 or int(values.max()) >= EXPECTED_EXPERTS
        ):
            raise CaptureError(f"routed-expert row {row_index} has an invalid expert id")
        routed = values.reshape(route_tokens, EXPECTED_LAYERS, TOP_K)
        if np.any(np.diff(np.sort(routed, axis=2), axis=2) == 0):
            raise CaptureError(
                f"routed-expert row {row_index} repeats an expert within top-{TOP_K}"
            )
        for layer in range(EXPECTED_LAYERS):
            prefill_counts = np.bincount(
                routed[:input_length, layer, :].reshape(-1),
                minlength=EXPECTED_EXPERTS,
            )
            decode_counts = np.bincount(
                routed[input_length:, layer, :].reshape(-1),
                minlength=EXPECTED_EXPERTS,
            )
            prefill[layer] = [
                left + int(right)
                for left, right in zip(prefill[layer], prefill_counts, strict=True)
            ]
            decode[layer] = [
                left + int(right)
                for left, right in zip(decode[layer], decode_counts, strict=True)
            ]

    combined = [
        [left + right for left, right in zip(prefill_row, decode_row, strict=True)]
        for prefill_row, decode_row in zip(prefill, decode, strict=True)
    ]
    expected_prefill = batch_size * input_length * TOP_K
    expected_decode = batch_size * max(output_length - 1, 0) * TOP_K
    expected_assignments = expected_prefill + expected_decode
    if any(sum(row) != expected_prefill for row in prefill):
        raise CaptureError("routed-expert prefill histogram does not close")
    if any(sum(row) != expected_decode for row in decode):
        raise CaptureError("routed-expert decode histogram does not close")
    if any(sum(row) != expected_assignments for row in combined):
        raise CaptureError("routed-expert combined histogram does not close")
    return {
        "source": "flashinfer_routing_replay_out_via_sglang_capturer",
        "raw_row_sha256": raw_sha256,
        "recorded_request_rows": batch_size,
        "expected_tokens_per_layer": batch_size * route_tokens,
        "expected_assignments_per_layer": expected_assignments,
        "prefill_per_layer": prefill,
        "decode_per_layer": decode,
        "combined_per_layer": combined,
        "replay_controls": {
            "uniform": [_uniform_row(sum(row)) for row in combined],
            "adversarial_top8": [_adversarial_row(sum(row)) for row in combined],
            "adversarial_active_logical_experts": list(range(TOP_K)),
        },
    }


def _load_expert_histograms(path: Path) -> list[list[list[int]]]:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except RuntimeError as exc:
        raise CaptureError(f"cannot load expert distribution payload: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise CaptureError("expert distribution payload is not a mapping")
    counts = payload.get("logical_count")
    if not isinstance(counts, torch.Tensor) or counts.ndim != 3:
        raise CaptureError("expert distribution payload has no rank-3 logical_count")
    return counts.to(dtype=torch.int64).tolist()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _wait_for_gpu_release(
    devices: Sequence[int], nvidia_smi: str, *, timeout: float = 60.0
) -> list[dict[str, Any]]:
    """Require complete provider teardown, allowing only bounded async release."""

    deadline = time.monotonic() + timeout
    last_rows: list[dict[str, Any]] = []
    last_pids: set[int] = set()
    while time.monotonic() < deadline:
        last_rows = gate._query_gpu_rows(devices)
        last_pids = gate._query_compute_pids(devices, nvidia_smi)
        if not last_pids and all(
            int(row["memory_used_mib"]) == 0 for row in last_rows
        ):
            return last_rows
        time.sleep(0.25)
    raise CaptureError(
        "provider teardown did not release the leased GPUs: "
        f"pids={sorted(last_pids)}, rows={last_rows}"
    )


def _capture_case(
    *,
    root: Path,
    profile_kind: str,
    base_url: str,
    process_pid: int,
    devices: Sequence[int],
    nvidia_smi: str,
    case: Mapping[str, Any],
) -> dict[str, Any]:
    case_id = str(case["case_id"])
    if profile_kind not in {"mapping", "formal"}:
        raise CaptureError("profile kind must be mapping or formal")
    case_root = root / "cases" / case_id / profile_kind
    profile_root = case_root / "profile"
    profile_root.mkdir(parents=True, exist_ok=True)

    gate._flush_cache(base_url)
    profile_started = False
    stop_profile_transport_error: str | None = None
    sample: dict[str, Any] | None = None
    try:
        _post(
            base_url,
            "/start_profile",
            {
                "output_dir": str(profile_root.resolve()),
                "activities": list(PROFILE_ACTIVITIES),
                "with_stack": True,
                "record_shapes": True,
                "profile_by_stage": False,
                "merge_profiles": False,
                "profile_prefix": f"qwen35-tp2-p0-{profile_kind}-{case_id}",
            },
        )
        profile_started = True
        sample = bench._run_case(
            base_url=base_url,
            devices=devices,
            nvidia_smi=nvidia_smi,
            server_pid=process_pid,
            case=case,
        )
    finally:
        if profile_started:
            try:
                _post(base_url, "/stop_profile")
            except OSError as exc:
                # Some SGLang/Uvicorn combinations close this HTTP response
                # while rank-local profiler writers continue successfully.
                # Acceptance below still requires two complete trace streams;
                # otherwise the case fails after the bounded export timeout.
                stop_profile_transport_error = f"{type(exc).__name__}: {exc}"

    if sample is None:
        raise CaptureError(f"{case_id} did not produce a sample")
    traces = _wait_for_files(
        profile_root,
        "*.trace.json.gz",
        minimum=2,
        timeout=900.0,
        require_complete_trace=True,
    )
    record = {
        "case_id": case_id,
        "profile_kind": profile_kind,
        "kind": case["kind"],
        "batch_size": case["batch_size"],
        "input_length": case["input_length"],
        "output_length": case["output_length"],
        "input_sha256": case["input_sha256"],
        "output_sha256": sample["output_sha256"],
        "process_audit": sample["process_audit"],
        "stop_profile_transport": (
            "response_ok"
            if stop_profile_transport_error is None
            else "connection_closed_trace_export_completed"
        ),
        "stop_profile_transport_error": stop_profile_transport_error,
        "trace_artifacts": [_artifact(path, root=root) for path in traces],
    }
    _persist_case_record(root, record)
    return record


def _capture_routing_case(
    *,
    root: Path,
    base_url: str,
    process_pid: int,
    devices: Sequence[int],
    nvidia_smi: str,
    case: Mapping[str, Any],
    retain_output_ids: bool = False,
) -> dict[str, Any]:
    """Capture exact routes outside profiler timing and reduce them to counts."""

    case_id = str(case["case_id"])
    gate._flush_cache(base_url)
    with bench._process_audit(devices, nvidia_smi, process_pid) as process_audit:
        response = gate._http_json(
            base_url,
            "/generate",
            {
                "input_ids": case["input_ids"],
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": int(case["output_length"]),
                    "ignore_eos": True,
                },
                "return_routed_experts": True,
                "routed_experts_start_len": 0,
            },
            timeout=1800.0,
        )
    rows = bench._response_rows(response, int(case["batch_size"]))
    generated = [bench._output_ids(row, int(case["output_length"])) for row in rows]
    encoded_rows: list[str] = []
    for row in rows:
        meta = row.get("meta_info")
        if not isinstance(meta, Mapping):
            raise CaptureError(f"{case_id} routed response has no meta_info")
        encoded = meta.get("routed_experts")
        if not isinstance(encoded, str):
            raise CaptureError(f"{case_id} routed response has no routed_experts")
        encoded_rows.append(encoded)
    histogram = summarize_routed_expert_rows(
        encoded_rows,
        batch_size=int(case["batch_size"]),
        input_length=int(case["input_length"]),
        output_length=int(case["output_length"]),
    )
    histogram_path = root / "cases" / case_id / "routing" / "expert-histogram.json"
    _write_json(histogram_path, histogram)
    record = {
        "case_id": case_id,
        "profile_kind": "routing",
        "kind": case["kind"],
        "batch_size": case["batch_size"],
        "input_length": case["input_length"],
        "output_length": case["output_length"],
        "input_sha256": case["input_sha256"],
        "output_sha256": bench._input_digest(generated),
        "process_audit": process_audit,
        "expert_histogram": _artifact(histogram_path, root=root),
        "expert_summary": {
            key: histogram[key]
            for key in (
                "source",
                "recorded_request_rows",
                "expected_tokens_per_layer",
                "expected_assignments_per_layer",
            )
        },
    }
    if retain_output_ids:
        record["diagnostic_output_ids"] = generated
    _persist_case_record(root, record)
    return record


def run_routing_probe(
    output_dir: str,
    case_ids: Sequence[str] = (),
    mapping_record_root: str | None = None,
    formal_record_root: str | None = None,
    enable_cuda_graph: bool = False,
    retain_output_ids: bool = False,
    cuda_graph_bs_decode: Sequence[int] = (),
    capture_cuda_graph_mapping: bool = False,
) -> dict[str, Any]:
    """Qualify production routing replay before paying for a full trace run."""

    if os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
        raise CaptureError("capture requires ENGINETAILOR_PREFILL_GEMM=fp8")
    root = _normalized_output_root(output_dir)
    config = gate.load_provider_contract()
    provider = gate._validate_provider(config)
    checkpoint = gate.checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise CaptureError("complete checkpoint content is not owner-approved")
    lease = (Path.cwd() / ".gpu-lease").read_text(encoding="utf-8").strip()
    devices = gate.validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    gpu_rows_before = gate._query_gpu_rows(devices)
    model_config = gate._read_json(provider["model_root"] / "config.json")
    text_config = model_config.get("text_config")
    if not isinstance(text_config, Mapping):
        raise CaptureError("checkpoint config has no text_config")
    all_cases = bench._cases(int(text_config["vocab_size"]), include_b128=False)
    case_map = {str(case["case_id"]): case for case in all_cases}
    if mapping_record_root is not None and formal_record_root is not None:
        raise CaptureError("routing probe accepts only one semantic record root")
    semantic_record_root = mapping_record_root or formal_record_root
    semantic_record_kind = "formal" if formal_record_root is not None else "mapping"
    if enable_cuda_graph and formal_record_root is None:
        raise CaptureError("CUDA Graph routing probe requires a formal record root")
    if not enable_cuda_graph and formal_record_root is not None:
        raise CaptureError("formal record root requires CUDA Graph routing probe")
    if cuda_graph_bs_decode and not enable_cuda_graph:
        raise CaptureError("routing CUDA Graph batches require CUDA Graph mode")
    if capture_cuda_graph_mapping and not enable_cuda_graph:
        raise CaptureError("CUDA Graph mapping capture requires CUDA Graph mode")
    requested = tuple(case_ids) or (
        tuple(case_map)
        if semantic_record_root is not None
        else ("decode-b1-i1024-o64", "decode-b8-i1024-o64")
    )
    if len(set(requested)) != len(requested):
        raise CaptureError("routing probe case IDs must be unique")
    unknown = sorted(set(requested) - set(case_map))
    if unknown:
        raise CaptureError(f"unknown routing probe cases: {unknown}")
    cases = [case_map[case_id] for case_id in requested]
    frozen_matrix = FROZEN_MATRIX.resolve()
    frozen_hashes = _frozen_case_hashes(frozen_matrix)
    semantic_root: Path | None = None
    if semantic_record_root is not None:
        candidate = Path(semantic_record_root)
        if candidate.is_absolute() or any(
            part in ("", ".", "..") for part in candidate.parts
        ):
            raise CaptureError("semantic record root must be a normalized relative path")
        semantic_root = (Path.cwd() / candidate).resolve()
        if not semantic_root.is_relative_to(Path.cwd().resolve()):
            raise CaptureError("semantic record root escapes the task worktree")
    nvidia_smi = str(config["nvidia_smi"])
    captured: list[dict[str, Any]] = []
    runtime_artifacts: list[dict[str, Any]] = []
    graph_mapping_artifacts: list[dict[str, Any]] = []
    graph_mapping_root = root / "cuda-graph-mapping"

    with gate._server(
        provider,
        devices,
        backend=gate.CANDIDATE_BACKEND,
        moe_runner_backend=ROUTING_OBSERVATION_MOE_BACKEND,
        disable_cuda_graph=not enable_cuda_graph,
        context_length=BENCHMARK_SERVER_CONTEXT_LENGTH,
        enable_return_routed_experts=True,
        enable_production_routing_replay=True,
        measurement_cuda_graph_bs_decode=(
            tuple(cuda_graph_bs_decode) if cuda_graph_bs_decode else None
        ),
        measurement_cuda_graph_profile_dir=(
            graph_mapping_root if capture_cuda_graph_mapping else None
        ),
    ) as (base_url, process, log_path):
        for case in cases:
            record = _capture_routing_case(
                root=root,
                base_url=base_url,
                process_pid=process.pid,
                devices=devices,
                nvidia_smi=nvidia_smi,
                case=case,
                retain_output_ids=retain_output_ids,
            )
            frozen = frozen_hashes[record["case_id"]]
            reference = frozen
            reference_artifact: dict[str, Any] | None = None
            if semantic_root is not None:
                reference_path = (
                    semantic_root
                    / "cases"
                    / record["case_id"]
                    / semantic_record_kind
                    / "record.json"
                )
                reference_record = gate._read_json(reference_path)
                reference = {
                    "input_sha256": reference_record.get("input_sha256"),
                    "output_sha256": reference_record.get("output_sha256"),
                }
                if not all(
                    isinstance(value, str) and len(value) == 64
                    for value in reference.values()
                ):
                    raise CaptureError(
                        f"{record['case_id']} semantic reference hashes are malformed"
                    )
                reference_artifact = _source_artifact(reference_path)
            if record["input_sha256"] != reference["input_sha256"]:
                raise CaptureError(
                    f"{record['case_id']} probe input hash differs from reference"
                )
            if record["output_sha256"] != reference["output_sha256"]:
                raise CaptureError(
                    f"{record['case_id']} probe output hash differs from reference"
                )
            captured.append(
                {
                    **record,
                    "frozen_v2": frozen,
                    "frozen_output_match": (
                        record["output_sha256"] == frozen["output_sha256"]
                    ),
                    "semantic_reference": {
                        "kind": (
                            f"graph_{'on' if enable_cuda_graph else 'off'}_"
                            f"{semantic_record_kind}_record"
                            if semantic_root is not None
                            else "frozen_v2"
                        ),
                        **reference,
                        "artifact": reference_artifact,
                    },
                }
            )
        provider_pids = gate._audit_server_processes(
            devices, nvidia_smi, process.pid
        )
        runtime_artifacts = gate.mapped_runtime_artifacts(provider_pids)
        if capture_cuda_graph_mapping:
            graph_mapping_paths = _wait_for_files(
                graph_mapping_root / "graph_capture_profile",
                "*.json.gz",
                minimum=2,
                timeout=900.0,
                require_complete_trace=True,
            )
            graph_mapping_artifacts = [
                _artifact(path, root=root) for path in graph_mapping_paths
            ]
        shutil.copy2(log_path, root / "routing-server.log")

    gpu_rows_after = _wait_for_gpu_release(devices, nvidia_smi)
    report = {
        "schema": "enginetailor.qwen35-sglang-tp2-routing-replay-probe/1",
        "status": "pass",
        "provider": {
            "source_head": provider["source_head"],
            "model_revision": gate.MODEL_REVISION,
            "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
            "candidate_backend": gate.CANDIDATE_BACKEND,
            "moe_backend": ROUTING_OBSERVATION_MOE_BACKEND,
            "physical_devices": list(devices),
            "loaded_runtime_artifacts": runtime_artifacts,
        },
        "contract": {
            "routing_source": (
                "flashinfer_routing_replay_out_via_sglang_capturer"
            ),
            "execution": (
                "cuda_graph_enabled_isolated_production_backend"
                if enable_cuda_graph
                else "cuda_graph_disabled_isolated_production_backend"
            ),
            "semantic_join": (
                f"exact_output_sha256_equal_to_graph_"
                f"{'on' if enable_cuda_graph else 'off'}_"
                f"{semantic_record_kind}_record"
                if semantic_root is not None
                else "exact_output_sha256_equal_to_frozen_v2"
            ),
            "semantic_record_root": (
                str(semantic_root) if semantic_root is not None else None
            ),
            "semantic_record_kind": (
                semantic_record_kind if semantic_root is not None else None
            ),
            "frozen_matrix": _source_artifact(frozen_matrix),
            "server_context_length": BENCHMARK_SERVER_CONTEXT_LENGTH,
            "diagnostic_output_ids_retained": retain_output_ids,
            "measurement_cuda_graph_bs_decode": list(cuda_graph_bs_decode),
            "cuda_graph_mapping_capture": capture_cuda_graph_mapping,
        },
        "gpu_rows_before": gpu_rows_before,
        "gpu_rows_after": gpu_rows_after,
        "cases": captured,
        "cuda_graph_mapping_artifacts": graph_mapping_artifacts,
        "routing_server_log": _artifact(root / "routing-server.log", root=root),
    }
    _write_json(root / "probe.json", report)
    return report


def run_profile_arm(
    output_dir: str, profile_kind: str, case_ids: Sequence[str] = ()
) -> dict[str, Any]:
    """Capture one resumable graph-off mapping or graph-on formal arm."""

    if profile_kind not in {"mapping", "formal"}:
        raise CaptureError("profile arm must be mapping or formal")
    if os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
        raise CaptureError("capture requires ENGINETAILOR_PREFILL_GEMM=fp8")
    root = _normalized_output_root(output_dir)
    config = gate.load_provider_contract()
    provider = gate._validate_provider(config)
    checkpoint = gate.checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise CaptureError("complete checkpoint content is not owner-approved")
    lease = (Path.cwd() / ".gpu-lease").read_text(encoding="utf-8").strip()
    devices = gate.validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    gpu_rows_before = gate._query_gpu_rows(devices)
    model_config = gate._read_json(provider["model_root"] / "config.json")
    text_config = model_config.get("text_config")
    if not isinstance(text_config, Mapping):
        raise CaptureError("checkpoint config has no text_config")
    all_cases = bench._cases(int(text_config["vocab_size"]), include_b128=False)
    case_map = {str(case["case_id"]): case for case in all_cases}
    requested = tuple(case_ids) or tuple(case_map)
    if len(set(requested)) != len(requested):
        raise CaptureError("profile arm case IDs must be unique")
    unknown = sorted(set(requested) - set(case_map))
    if unknown:
        raise CaptureError(f"unknown profile arm cases: {unknown}")
    cases = [case_map[case_id] for case_id in requested]
    frozen_matrix = FROZEN_MATRIX.resolve()
    frozen_hashes = _frozen_case_hashes(frozen_matrix)
    nvidia_smi = str(config["nvidia_smi"])
    captured: list[dict[str, Any]] = []
    runtime_artifacts: list[dict[str, Any]] = []

    with gate._server(
        provider,
        devices,
        backend=gate.CANDIDATE_BACKEND,
        disable_cuda_graph=profile_kind == "mapping",
        context_length=BENCHMARK_SERVER_CONTEXT_LENGTH,
    ) as (base_url, process, log_path):
        for case in cases:
            record = _capture_case(
                root=root,
                profile_kind=profile_kind,
                base_url=base_url,
                process_pid=process.pid,
                devices=devices,
                nvidia_smi=nvidia_smi,
                case=case,
            )
            frozen = frozen_hashes[record["case_id"]]
            captured.append(
                {
                    **record,
                    "frozen_v2": frozen,
                    "frozen_input_match": (
                        record["input_sha256"] == frozen["input_sha256"]
                    ),
                    "frozen_output_match": (
                        record["output_sha256"] == frozen["output_sha256"]
                    ),
                }
            )
        provider_pids = gate._audit_server_processes(
            devices, nvidia_smi, process.pid
        )
        runtime_artifacts = gate.mapped_runtime_artifacts(provider_pids)
        shutil.copy2(log_path, root / f"{profile_kind}-server.log")

    gpu_rows_after = _wait_for_gpu_release(devices, nvidia_smi)
    report = {
        "schema": "enginetailor.qwen35-sglang-tp2-profile-arm/1",
        "status": "pass",
        "profile_kind": profile_kind,
        "provider": {
            "source_head": provider["source_head"],
            "model_revision": gate.MODEL_REVISION,
            "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
            "candidate_backend": gate.CANDIDATE_BACKEND,
            "moe_backend": "flashinfer_trtllm",
            "physical_devices": list(devices),
            "loaded_runtime_artifacts": runtime_artifacts,
        },
        "contract": {
            "execution": (
                "cuda_graph_disabled" if profile_kind == "mapping" else "cuda_graph_enabled"
            ),
            "profiler_activities": list(PROFILE_ACTIVITIES),
            "with_stack": True,
            "record_shapes": True,
            "cache_policy": "flush_before_each_profiled_case",
            "server_context_length": BENCHMARK_SERVER_CONTEXT_LENGTH,
            "frozen_matrix": _source_artifact(frozen_matrix),
            "frozen_output_policy": "record_comparison_do_not_conflate_graph_forms",
        },
        "gpu_rows_before": gpu_rows_before,
        "gpu_rows_after": gpu_rows_after,
        "cases": captured,
        "server_log": _artifact(root / f"{profile_kind}-server.log", root=root),
    }
    _write_json(root / "arm.json", report)
    return report


def join_execution_form_cases(
    mapping_captured: Sequence[Mapping[str, Any]],
    routing_captured: Sequence[Mapping[str, Any]],
    formal_captured: Sequence[Mapping[str, Any]],
    frozen_hashes: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Join only semantically identical mapping, routing, and formal evidence."""

    joined_cases: list[dict[str, Any]] = []
    for mapping, routing, formal in zip(
        mapping_captured, routing_captured, formal_captured, strict=True
    ):
        if not (mapping["case_id"] == routing["case_id"] == formal["case_id"]):
            raise CaptureError("mapping/routing/formal case order diverged")
        case_id = str(mapping["case_id"])
        frozen = frozen_hashes[case_id]
        inputs = {
            str(mapping["input_sha256"]),
            str(routing["input_sha256"]),
            str(formal["input_sha256"]),
        }
        if inputs != {frozen["input_sha256"]}:
            raise CaptureError(f"{case_id} input hash differs across execution forms")
        outputs = {
            str(mapping["output_sha256"]),
            str(routing["output_sha256"]),
            str(formal["output_sha256"]),
        }
        if outputs != {frozen["output_sha256"]}:
            raise CaptureError(
                f"{case_id} mapping/routing/formal output hash diverged"
            )
        joined_cases.append(
            {
                "case_id": case_id,
                "frozen_v2": dict(frozen),
                "mapping": dict(mapping),
                "routing": dict(routing),
                "formal": dict(formal),
                "semantic_join": "exact_three_arm_and_frozen_hash_match",
            }
        )
    return joined_cases


def run(output_dir: str) -> dict[str, Any]:
    if os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
        raise CaptureError("capture requires ENGINETAILOR_PREFILL_GEMM=fp8")
    root = _normalized_output_root(output_dir)

    config = gate.load_provider_contract()
    provider = gate._validate_provider(config)
    checkpoint = gate.checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise CaptureError("complete checkpoint content is not owner-approved")
    lease = (Path.cwd() / ".gpu-lease").read_text(encoding="utf-8").strip()
    devices = gate.validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    gpu_rows_before = gate._query_gpu_rows(devices)
    model_config = gate._read_json(provider["model_root"] / "config.json")
    text_config = model_config.get("text_config")
    if not isinstance(text_config, Mapping):
        raise CaptureError("checkpoint config has no text_config")
    cases = bench._cases(int(text_config["vocab_size"]), include_b128=False)
    frozen_matrix = FROZEN_MATRIX.resolve()
    frozen_hashes = _frozen_case_hashes(frozen_matrix)
    expected_case_ids = {str(case["case_id"]) for case in cases}
    if set(frozen_hashes) != expected_case_ids:
        raise CaptureError("frozen matrix case set differs from capture workload")
    nvidia_smi = str(config["nvidia_smi"])
    mapping_captured: list[dict[str, Any]] = []
    routing_captured: list[dict[str, Any]] = []
    formal_captured: list[dict[str, Any]] = []
    mapping_runtime_artifacts: list[dict[str, Any]] = []
    routing_runtime_artifacts: list[dict[str, Any]] = []
    formal_runtime_artifacts: list[dict[str, Any]] = []

    # Graph-off is the source-mapping arm.  It intentionally carries no route
    # capturer so capture-buffer writes and D2H copies do not pollute the trace.
    with gate._server(
        provider,
        devices,
        backend=gate.CANDIDATE_BACKEND,
        disable_cuda_graph=True,
        context_length=BENCHMARK_SERVER_CONTEXT_LENGTH,
    ) as (base_url, process, log_path):
        for case in cases:
            mapping_captured.append(
                _capture_case(
                    root=root,
                    profile_kind="mapping",
                    base_url=base_url,
                    process_pid=process.pid,
                    devices=devices,
                    nvidia_smi=nvidia_smi,
                    case=case,
                )
            )
        provider_pids = gate._audit_server_processes(devices, nvidia_smi, process.pid)
        mapping_runtime_artifacts = gate.mapped_runtime_artifacts(provider_pids)
        shutil.copy2(log_path, root / "mapping-server.log")
    mapping_gpu_rows_after = _wait_for_gpu_release(devices, nvidia_smi)

    # Observe the exact production flashinfer_trtllm path in isolation.  The
    # repository-owned overlay supplies FlashInfer's routing_replay_out tensor
    # to the same fused call, then feeds those selected IDs into SGLang's
    # existing response capturer.  It does not materialize a different top-k
    # implementation or modify the pinned provider checkout.
    with gate._server(
        provider,
        devices,
        backend=gate.CANDIDATE_BACKEND,
        moe_runner_backend=ROUTING_OBSERVATION_MOE_BACKEND,
        disable_cuda_graph=True,
        context_length=BENCHMARK_SERVER_CONTEXT_LENGTH,
        enable_return_routed_experts=True,
        enable_production_routing_replay=True,
    ) as (base_url, process, log_path):
        for case in cases:
            routing_captured.append(
                _capture_routing_case(
                    root=root,
                    base_url=base_url,
                    process_pid=process.pid,
                    devices=devices,
                    nvidia_smi=nvidia_smi,
                    case=case,
                )
            )
        provider_pids = gate._audit_server_processes(devices, nvidia_smi, process.pid)
        routing_runtime_artifacts = gate.mapped_runtime_artifacts(provider_pids)
        shutil.copy2(log_path, root / "routing-server.log")
    routing_gpu_rows_after = _wait_for_gpu_release(devices, nvidia_smi)

    # Graph-on is the production-formal timing/overlap arm. It intentionally
    # does not claim expert counts; those are joined from the graph-off arm.
    with gate._server(
        provider,
        devices,
        backend=gate.CANDIDATE_BACKEND,
        context_length=BENCHMARK_SERVER_CONTEXT_LENGTH,
    ) as (base_url, process, log_path):
        for case in cases:
            formal_captured.append(
                _capture_case(
                    root=root,
                    profile_kind="formal",
                    base_url=base_url,
                    process_pid=process.pid,
                    devices=devices,
                    nvidia_smi=nvidia_smi,
                    case=case,
                )
            )
        provider_pids = gate._audit_server_processes(devices, nvidia_smi, process.pid)
        formal_runtime_artifacts = gate.mapped_runtime_artifacts(provider_pids)
        shutil.copy2(log_path, root / "formal-server.log")

    joined_cases = join_execution_form_cases(
        mapping_captured,
        routing_captured,
        formal_captured,
        frozen_hashes,
    )
    gpu_rows_after = _wait_for_gpu_release(devices, nvidia_smi)
    report = {
        "schema": REPORT_SCHEMA,
        "status": "pass",
        "provider": {
            "source_head": provider["source_head"],
            "model_revision": gate.MODEL_REVISION,
            "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
            "candidate_backend": gate.CANDIDATE_BACKEND,
            "moe_backend": "flashinfer_trtllm",
            "routing_observation_moe_backend": ROUTING_OBSERVATION_MOE_BACKEND,
            "physical_devices": list(devices),
            "distributions": provider["distributions"],
            "mapping_loaded_runtime_artifacts": mapping_runtime_artifacts,
            "routing_loaded_runtime_artifacts": routing_runtime_artifacts,
            "formal_loaded_runtime_artifacts": formal_runtime_artifacts,
            "routing_observation_overlay": [
                _source_artifact(
                    Path(gate.__file__).resolve().parent
                    / "sglang_routing_replay_overlay.py"
                ),
                _source_artifact(
                    Path(gate.__file__).resolve().parent
                    / "instrumentation"
                    / "sglang_routing_replay"
                    / "sitecustomize.py"
                ),
            ],
        },
        "capture_contract": {
            "profiler_activities": list(PROFILE_ACTIVITIES),
            "with_stack": True,
            "record_shapes": True,
            "routing_source": (
                "flashinfer_routing_replay_out_via_sglang_capturer"
            ),
            "routing_execution": (
                "cuda_graph_disabled_isolated_production_flashinfer_trtllm_server"
            ),
            "routing_semantic_join": (
                "exact_output_sha256_equal_to_mapping_formal_and_frozen_v2"
            ),
            "frozen_matrix": _source_artifact(frozen_matrix),
            "routing_raw_retention": "sha256_only_after_histogram_reduction",
            "mapping_execution": "cuda_graph_disabled",
            "formal_execution": "cuda_graph_enabled",
            "cache_policy": "flush_before_each_profiled_case",
            "server_context_length": BENCHMARK_SERVER_CONTEXT_LENGTH,
            "controls": ["uniform", "adversarial_top8"],
        },
        "gpu_rows_before": gpu_rows_before,
        "mapping_gpu_rows_after": mapping_gpu_rows_after,
        "routing_gpu_rows_after": routing_gpu_rows_after,
        "gpu_rows_after": gpu_rows_after,
        "cases": joined_cases,
        "mapping_server_log": _artifact(root / "mapping-server.log", root=root),
        "routing_server_log": _artifact(root / "routing-server.log", root=root),
        "formal_server_log": _artifact(root / "formal-server.log", root=root),
    }
    _write_json(root / "capture.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--routing-probe", action="store_true")
    parser.add_argument("--profile-arm", choices=("mapping", "formal"))
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--mapping-record-root")
    parser.add_argument("--formal-record-root")
    parser.add_argument("--routing-cuda-graph", action="store_true")
    parser.add_argument("--retain-output-ids", action="store_true")
    parser.add_argument("--routing-cuda-graph-bs-decode", nargs="+", type=int)
    parser.add_argument("--capture-cuda-graph-mapping", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.routing_probe and args.profile_arm:
            raise CaptureError("--routing-probe and --profile-arm are exclusive")
        if args.mapping_record_root and not args.routing_probe:
            raise CaptureError("--mapping-record-root requires --routing-probe")
        if args.formal_record_root and not args.routing_probe:
            raise CaptureError("--formal-record-root requires --routing-probe")
        if args.routing_cuda_graph and not args.routing_probe:
            raise CaptureError("--routing-cuda-graph requires --routing-probe")
        if args.retain_output_ids and not args.routing_probe:
            raise CaptureError("--retain-output-ids requires --routing-probe")
        if args.routing_cuda_graph_bs_decode and not args.routing_cuda_graph:
            raise CaptureError(
                "--routing-cuda-graph-bs-decode requires --routing-cuda-graph"
            )
        if args.capture_cuda_graph_mapping and not args.routing_cuda_graph:
            raise CaptureError(
                "--capture-cuda-graph-mapping requires --routing-cuda-graph"
            )
        if args.case_id and not (args.routing_probe or args.profile_arm):
            raise CaptureError("--case-id requires --routing-probe or --profile-arm")
        if args.routing_probe:
            report = run_routing_probe(
                args.output_dir,
                args.case_id,
                args.mapping_record_root,
                args.formal_record_root,
                args.routing_cuda_graph,
                args.retain_output_ids,
                args.routing_cuda_graph_bs_decode or (),
                args.capture_cuda_graph_mapping,
            )
            output_name = "probe.json"
        elif args.profile_arm:
            report = run_profile_arm(args.output_dir, args.profile_arm, args.case_id)
            output_name = "arm.json"
        else:
            report = run(args.output_dir)
            output_name = "capture.json"
    except (CaptureError, gate.GateError, OSError, ValueError) as exc:
        _write_failure_receipt(args.output_dir, exc)
        print(json.dumps({"status": "fail", "error": str(exc)}, sort_keys=True))
        return 1
    print(
        json.dumps(
            {
                "status": report["status"],
                "cases": len(report["cases"]),
                "output": str(
                    Path(args.output_dir) / output_name
                ),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
