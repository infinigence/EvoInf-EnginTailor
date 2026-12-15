"""Frozen SGLang TP2 benchmark for Qwen3.5-122B-A10B-FP8 on SM100.

This is owner-controlled measurement infrastructure.  It admits the same
provider and exact two-GPU lease as the acceptance gate, starts one explicit
DeepGEMM server, and executes the immutable P0 matrix.  Every raw sample and
interleaving position is retained; no sample deletion or outlier filtering is
performed.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import statistics
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from enginetailor.models.qwen35 import gate_sglang_tp2 as gate
from enginetailor.models.qwen35.sglang_tp2_contract import (
    BENCHMARK_RANDOM_SEED,
    BENCHMARK_ROUNDS,
    BENCHMARK_SERVER_CONTEXT_LENGTH,
    DECODE_BATCHES,
    DECODE_INPUT_LEN,
    DECODE_OUTPUT_LEN,
    PREFILL_LENGTHS,
    PREFILL_OUTPUT_LEN,
    PROCESS_AUDIT_SECONDS,
    NativeOracleError,
    deterministic_token_inputs,
    validate_workload,
)

REPORT_SCHEMA = "enginetailor.qwen35-sglang-tp2-benchmark/1"
RANDOM_SEED = BENCHMARK_RANDOM_SEED


class BenchmarkError(RuntimeError):
    """The frozen provider cell or measurement contract was violated."""


def _input_digest(rows: Sequence[Sequence[int]]) -> str:
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _random_inputs(
    *, batch_size: int, input_length: int, vocab_size: int, seed: int
) -> list[list[int]]:
    try:
        return deterministic_token_inputs(
            batch_size=batch_size,
            input_length=input_length,
            vocab_size=vocab_size,
            seed=seed,
        )
    except NativeOracleError as exc:
        raise BenchmarkError(str(exc)) from exc


def _response_rows(value: Any, expected: int) -> list[Mapping[str, Any]]:
    rows = value if isinstance(value, list) else [value]
    if len(rows) != expected or any(not isinstance(row, Mapping) for row in rows):
        raise BenchmarkError(
            f"SGLang returned {len(rows)} response rows; expected {expected}"
        )
    return list(rows)


def _output_ids(row: Mapping[str, Any], expected: int) -> list[int]:
    ids = row.get("output_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != expected
        or any(isinstance(token, bool) or not isinstance(token, int) for token in ids)
    ):
        raise BenchmarkError(
            f"SGLang output token count/type differs from the frozen {expected}"
        )
    return ids


@contextlib.contextmanager
def _process_audit(
    devices: Sequence[int], nvidia_smi: str, server_pid: int
) -> Iterator[dict[str, Any]]:
    """Audit process ancestry before, during, and after one timed case."""

    stop = threading.Event()
    failures: list[BaseException] = []
    samples: list[dict[str, Any]] = []

    def inspect() -> None:
        try:
            pids = gate._audit_server_processes(devices, nvidia_smi, server_pid)
            samples.append(
                {
                    "monotonic_seconds": time.monotonic(),
                    "provider_descendant_pids": pids,
                }
            )
        except BaseException as exc:  # noqa: BLE001 - transfer to caller
            failures.append(exc)
            stop.set()

    def monitor() -> None:
        while not stop.wait(PROCESS_AUDIT_SECONDS):
            inspect()

    inspect()
    if failures:
        raise BenchmarkError(f"process ancestry audit failed: {failures[0]}")
    thread = threading.Thread(target=monitor, name="qwen35-tp2-process-audit")
    thread.start()
    evidence = {"interval_seconds": PROCESS_AUDIT_SECONDS, "samples": samples}
    try:
        yield evidence
    finally:
        stop.set()
        thread.join(timeout=PROCESS_AUDIT_SECONDS + 2.0)
        inspect()
        if failures:
            raise BenchmarkError(f"process ancestry audit failed: {failures[0]}")


def _run_case(
    *,
    base_url: str,
    devices: Sequence[int],
    nvidia_smi: str,
    server_pid: int,
    case: Mapping[str, Any],
) -> dict[str, Any]:
    inputs = case["input_ids"]
    batch_size = int(case["batch_size"])
    output_length = int(case["output_length"])
    with _process_audit(devices, nvidia_smi, server_pid) as process_audit:
        started = time.perf_counter()
        response = gate._http_json(
            base_url,
            "/generate",
            {
                "input_ids": inputs,
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": output_length,
                    "ignore_eos": True,
                },
            },
            timeout=1800.0,
        )
        finished = time.perf_counter()
    elapsed = finished - started
    rows = _response_rows(response, batch_size)
    generated = [_output_ids(row, output_length) for row in rows]
    request_timings: list[dict[str, Any]] = []
    for row in rows:
        meta = row.get("meta_info")
        if not isinstance(meta, Mapping):
            raise BenchmarkError("SGLang response has no timing meta_info")
        e2e = float(meta.get("e2e_latency", 0.0))
        decode_tps = float(meta.get("decode_throughput", 0.0))
        completion = int(meta.get("completion_tokens", output_length))
        decode_seconds = (
            (completion - 1) / decode_tps if completion > 1 and decode_tps > 0 else 0.0
        )
        request_timings.append(
            {
                "e2e_seconds": e2e,
                "ttft_seconds": max(0.0, e2e - decode_seconds),
                "itl_seconds": 1.0 / decode_tps if decode_tps > 0 else None,
                "decode_tokens_per_second": decode_tps or None,
            }
        )
    if elapsed <= 0:
        raise BenchmarkError("non-positive benchmark duration")
    generated_tokens = batch_size * output_length
    input_tokens = batch_size * int(case["input_length"])
    return {
        "case_id": case["case_id"],
        "kind": case["kind"],
        "batch_size": batch_size,
        "input_length": case["input_length"],
        "output_length": output_length,
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "elapsed_seconds": elapsed,
        "generated_tokens_per_second": generated_tokens / elapsed,
        "input_tokens_per_second": input_tokens / elapsed,
        "input_sha256": case["input_sha256"],
        "output_sha256": _input_digest(generated),
        "request_timings": request_timings,
        "gpu_rows_after": gate._query_gpu_rows(devices),
        "process_audit": process_audit,
    }


def _run_uncached_case(**kwargs: Any) -> dict[str, Any]:
    """Run one retained case after clearing all server-side prefix state."""

    gate._flush_cache(str(kwargs["base_url"]))
    return _run_case(**kwargs)


def _cases(vocab_size: int, *, include_b128: bool) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    decode_batches = (*DECODE_BATCHES, *((128,) if include_b128 else ()))
    for ordinal, batch_size in enumerate(decode_batches):
        case_id = f"decode-b{batch_size}-i{DECODE_INPUT_LEN}-o{DECODE_OUTPUT_LEN}"
        rows = _random_inputs(
            batch_size=batch_size,
            input_length=DECODE_INPUT_LEN,
            vocab_size=vocab_size,
            seed=RANDOM_SEED + ordinal,
        )
        cases.append(
            {
                "case_id": case_id,
                "kind": "capacity_ablation" if batch_size == 128 else "decode",
                "batch_size": batch_size,
                "input_length": DECODE_INPUT_LEN,
                "output_length": DECODE_OUTPUT_LEN,
                "input_ids": rows,
                "input_sha256": _input_digest(rows),
            }
        )
    for ordinal, input_length in enumerate(PREFILL_LENGTHS):
        case_id = f"prefill-b1-i{input_length}-o{PREFILL_OUTPUT_LEN}"
        rows = _random_inputs(
            batch_size=1,
            input_length=input_length,
            vocab_size=vocab_size,
            seed=RANDOM_SEED + 100 + ordinal,
        )
        cases.append(
            {
                "case_id": case_id,
                "kind": "prefill",
                "batch_size": 1,
                "input_length": input_length,
                "output_length": PREFILL_OUTPUT_LEN,
                "input_ids": rows,
                "input_sha256": _input_digest(rows),
            }
        )
    return cases


def _geomean(values: Sequence[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise BenchmarkError("geomean requires positive samples")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def summarize(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[Mapping[str, Any]]] = {}
    for sample in samples:
        buckets.setdefault(str(sample["case_id"]), []).append(sample)
    summary: dict[str, Any] = {}
    for case_id, rows in sorted(buckets.items()):
        if len(rows) != BENCHMARK_ROUNDS:
            raise BenchmarkError(
                f"{case_id} has {len(rows)} samples; expected {BENCHMARK_ROUNDS}"
            )
        metric = (
            "input_tokens_per_second"
            if rows[0]["kind"] == "prefill"
            else "generated_tokens_per_second"
        )
        summary[case_id] = {
            "kind": rows[0]["kind"],
            "metric": metric,
            "p50": statistics.median(float(row[metric]) for row in rows),
            "sample_count": len(rows),
        }
    decode = [row["p50"] for row in summary.values() if row["kind"] == "decode"]
    prefill = [row["p50"] for row in summary.values() if row["kind"] == "prefill"]
    return {
        "buckets": summary,
        "decode_bucket_geomean_tokens_per_second": _geomean(decode),
        "prefill_bucket_geomean_input_tokens_per_second": _geomean(prefill),
        "b108_capacity": "pass"
        if f"decode-b108-i{DECODE_INPUT_LEN}-o{DECODE_OUTPUT_LEN}" in summary
        else "fail",
    }


def _write_report(path_text: str, report: Mapping[str, Any]) -> str:
    path = Path(path_text)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise BenchmarkError("--output must be a normalized relative path")
    cwd = Path.cwd().resolve()
    destination = (cwd / path).resolve()
    if not destination.is_relative_to(cwd):
        raise BenchmarkError("benchmark report escapes the task worktree")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        delete=False,
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, destination)
    return path.as_posix()


def run(*, include_b128: bool = False) -> dict[str, Any]:
    if os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
        raise BenchmarkError("benchmark requires ENGINETAILOR_PREFILL_GEMM=fp8")
    validate_workload(
        decode_batches=DECODE_BATCHES,
        decode_input_len=DECODE_INPUT_LEN,
        decode_output_len=DECODE_OUTPUT_LEN,
        prefill_lengths=PREFILL_LENGTHS,
        prefill_output_len=PREFILL_OUTPUT_LEN,
        rounds=BENCHMARK_ROUNDS,
        process_audit_seconds=PROCESS_AUDIT_SECONDS,
    )
    config = gate.load_provider_contract()
    provider = gate._validate_provider(config)
    checkpoint = gate.checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise BenchmarkError("complete checkpoint content is not owner-approved")
    try:
        lease = (Path.cwd() / ".gpu-lease").read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise BenchmarkError(f"cannot read GPU lease: {exc}") from exc
    devices = gate.validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    gpu_rows = gate._query_gpu_rows(devices)
    for row in gpu_rows:
        if row["accelerator_class"] != config["accelerator_class"]:
            raise BenchmarkError(f"wrong accelerator class: {row['accelerator_class']}")
        if row["memory_total_mib"] < int(config["minimum_memory_mib"]):
            raise BenchmarkError("leased accelerator does not meet the memory floor")
    model_config = gate._read_json(provider["model_root"] / "config.json")
    text_config = model_config.get("text_config")
    if not isinstance(text_config, dict):
        raise BenchmarkError("checkpoint config has no text_config")
    vocab_size = int(text_config.get("vocab_size", 0))
    cases = _cases(vocab_size, include_b128=include_b128)
    samples: list[dict[str, Any]] = []
    interleaving: list[dict[str, Any]] = []
    nvidia_smi = str(config["nvidia_smi"])
    with gate._server(
        provider,
        devices,
        backend=gate.CANDIDATE_BACKEND,
        context_length=BENCHMARK_SERVER_CONTEXT_LENGTH,
    ) as (base_url, process, _):
        # Exactly one common warmup precedes every retained sample.
        warmup_inputs = _random_inputs(
            batch_size=1,
            input_length=32,
            vocab_size=vocab_size,
            seed=RANDOM_SEED - 1,
        )
        warmup = gate._http_json(
            base_url,
            "/generate",
            {
                "input_ids": warmup_inputs,
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": 1,
                    "ignore_eos": True,
                },
            },
            timeout=600.0,
        )
        _output_ids(_response_rows(warmup, 1)[0], 1)
        measured = [case for case in cases if case["kind"] != "capacity_ablation"]
        for round_index in range(BENCHMARK_ROUNDS):
            rotated = measured[round_index:] + measured[:round_index]
            for position, case in enumerate(rotated):
                sample = _run_uncached_case(
                    base_url=base_url,
                    devices=devices,
                    nvidia_smi=nvidia_smi,
                    server_pid=process.pid,
                    case=case,
                )
                sample.update({"round": round_index, "position": position})
                samples.append(sample)
                interleaving.append(
                    {
                        "round": round_index,
                        "position": position,
                        "case_id": case["case_id"],
                    }
                )
        if include_b128:
            ablation = next(
                case for case in cases if case["kind"] == "capacity_ablation"
            )
            sample = _run_uncached_case(
                base_url=base_url,
                devices=devices,
                nvidia_smi=nvidia_smi,
                server_pid=process.pid,
                case=ablation,
            )
            sample.update({"round": None, "position": None})
            samples.append(sample)
        provider_pids = gate._audit_server_processes(devices, nvidia_smi, process.pid)
        loaded_runtime_artifacts = gate.mapped_runtime_artifacts(provider_pids)
    primary_samples = [row for row in samples if row["kind"] != "capacity_ablation"]
    return {
        "schema": REPORT_SCHEMA,
        "status": "pass",
        "provider": {
            "source_head": provider["source_head"],
            "model_revision": gate.MODEL_REVISION,
            "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
            "candidate_backend": gate.CANDIDATE_BACKEND,
            "moe_backend": "flashinfer_trtllm",
            "physical_devices": list(devices),
            "loaded_runtime_artifacts": loaded_runtime_artifacts,
            "gpu_rows": gpu_rows,
            "distributions": provider["distributions"],
        },
        "workload": {
            "decode_batches": list(DECODE_BATCHES),
            "decode_input_length": DECODE_INPUT_LEN,
            "decode_output_length": DECODE_OUTPUT_LEN,
            "prefill_lengths": list(PREFILL_LENGTHS),
            "prefill_output_length": PREFILL_OUTPUT_LEN,
            "rounds": BENCHMARK_ROUNDS,
            "process_audit_seconds": PROCESS_AUDIT_SECONDS,
            "random_seed": RANDOM_SEED,
            "common_warmup_count": 1,
            "cache_policy": "flush_before_each_retained_case",
            "server_context_length": BENCHMARK_SERVER_CONTEXT_LENGTH,
        },
        "interleaving": interleaving,
        "raw_samples": samples,
        "summary": summarize(primary_samples),
        "capacity_ablation_b128": "measured" if include_b128 else "not_requested",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode-batches", type=int, nargs="+", required=True)
    parser.add_argument("--decode-input-len", type=int, required=True)
    parser.add_argument("--decode-output-len", type=int, required=True)
    parser.add_argument("--prefill-lengths", type=int, nargs="+", required=True)
    parser.add_argument("--prefill-output-len", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--process-audit-seconds", type=float, required=True)
    parser.add_argument("--capacity-ablation-b128", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        validate_workload(
            decode_batches=tuple(args.decode_batches),
            decode_input_len=args.decode_input_len,
            decode_output_len=args.decode_output_len,
            prefill_lengths=tuple(args.prefill_lengths),
            prefill_output_len=args.prefill_output_len,
            rounds=args.rounds,
            process_audit_seconds=args.process_audit_seconds,
        )
        report = run(include_b128=args.capacity_ablation_b128)
        if args.output:
            print(f"benchmark report: {_write_report(args.output, report)}")
        print(json.dumps(report, sort_keys=True, separators=(",", ":")))
        print("BENCH PASS")
        return 0
    except Exception as exc:  # noqa: BLE001 - one fail-closed CLI boundary
        print(f"BENCH FAIL — {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
