#!/usr/bin/env python3
"""Run a pinned baseline/candidate SGLang serving trial end to end."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from orchestrate.canonical import canonical_json_bytes, sha256_file
from orchestrate.sglang_e2e_contract import (
    CommandSpec,
    SGLangE2EError,
    SGLangE2EManifest,
    ServerSpec,
    command_environment,
    load_manifest,
    manifest_sha256,
    preflight_manifest,
    write_manifest,
)


RECEIPT_KIND = "enginetailor.sglang-e2e-receipt"
RECEIPT_SCHEMA_VERSION = 1
_OUTPUT_LIMIT = 16 * 1024 * 1024


def _tail(value: str, limit: int = 1200) -> str:
    return value[-limit:]


def _registered_verdict(output: str, token: str) -> bool:
    return any(line.strip().startswith(token) for line in output.splitlines())


def _run_command(
    command: CommandSpec,
    *,
    variant: str,
    environ: Mapping[str, str] | None,
    runtime: ServerSpec,
) -> subprocess.CompletedProcess[str]:
    environment = command_environment(command, variant=variant, environ=environ)
    health = urlsplit(runtime.health_url)
    environment["ENGINETAILOR_RUNTIME_BASE_URL"] = f"{health.scheme}://{health.netloc}"
    environment["ENGINETAILOR_RUNTIME_HEALTH_URL"] = runtime.health_url
    process = subprocess.Popen(
        list(command.argv),
        cwd=command.cwd,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=command.timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        raise SGLangE2EError(
            f"{variant}: command timed out after {command.timeout_seconds}s: "
            f"{command.argv!r}; stderr={_tail(stderr)}"
        ) from exc
    result = subprocess.CompletedProcess(
        args=list(command.argv),
        returncode=process.returncode,
        stdout=stdout,
        stderr=stderr,
    )
    if len(result.stdout.encode(errors="replace")) > _OUTPUT_LIMIT or len(
        result.stderr.encode(errors="replace")
    ) > _OUTPUT_LIMIT:
        raise SGLangE2EError(f"{variant}: command output exceeded {_OUTPUT_LIMIT} bytes")
    return result


def _command_receipt(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    return {
        "returncode": result.returncode,
        "stdout_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr.encode()).hexdigest(),
    }


@dataclass
class _RunningServer:
    variant: str
    spec: ServerSpec
    process: subprocess.Popen[bytes]
    stdout_path: Path
    stderr_path: Path
    started_monotonic: float
    ready_seconds: float = 0.0
    exit_code: int | None = None
    log_receipt: dict[str, Any] = field(default_factory=dict)


def _health_ready(url: str) -> bool:
    request = Request(url, method="GET", headers={"User-Agent": "enginetailor-sglang-e2e/1"})
    try:
        with urlopen(request, timeout=1.0) as response:
            return 200 <= response.status < 300
    except (HTTPError, URLError, TimeoutError, ConnectionError, OSError):
        return False


def _stop_process_group(process: subprocess.Popen[bytes], timeout: float) -> int:
    if process.poll() is not None:
        return int(process.returncode)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        return process.wait(timeout=30)


@contextlib.contextmanager
def _server(
    spec: ServerSpec,
    *,
    variant: str,
    log_root: Path,
    environ: Mapping[str, str] | None,
) -> Iterator[_RunningServer]:
    stdout_path = log_root / f"{variant}.stdout.log"
    stderr_path = log_root / f"{variant}.stderr.log"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            list(spec.command.argv),
            cwd=spec.command.cwd,
            env=command_environment(spec.command, variant=variant, environ=environ),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        running = _RunningServer(
            variant=variant,
            spec=spec,
            process=process,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            started_monotonic=time.monotonic(),
        )
        try:
            deadline = running.started_monotonic + spec.ready_timeout_seconds
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    stdout.flush()
                    stderr.flush()
                    detail = _tail(stderr_path.read_text(errors="replace"))
                    raise SGLangE2EError(
                        f"{variant}: server exited before readiness "
                        f"({process.returncode}): {detail}"
                    )
                if _health_ready(spec.health_url):
                    running.ready_seconds = time.monotonic() - running.started_monotonic
                    break
                time.sleep(0.1)
            else:
                raise SGLangE2EError(
                    f"{variant}: server did not become ready at {spec.health_url} "
                    f"within {spec.ready_timeout_seconds}s"
                )
            yield running
        finally:
            running.exit_code = _stop_process_group(process, spec.shutdown_timeout_seconds)
            stdout.flush()
            stderr.flush()
    running.log_receipt = {
        "ready_seconds": running.ready_seconds,
        "exit_code": running.exit_code,
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
    }


def _lookup(payload: Mapping[str, Any], dotted_key: str) -> Any:
    value: Any = payload
    for component in dotted_key.split("."):
        if not isinstance(value, Mapping) or component not in value:
            raise SGLangE2EError(f"benchmark result is missing {dotted_key!r}")
        value = value[component]
    return value


def _benchmark_result(
    result: subprocess.CompletedProcess[str],
    manifest: SGLangE2EManifest,
    *,
    variant: str,
) -> tuple[float, dict[str, Any]]:
    if result.returncode != 0:
        raise SGLangE2EError(
            f"{variant}: benchmark failed ({result.returncode}): "
            f"{_tail(result.stderr or result.stdout or '')}"
        )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise SGLangE2EError(f"{variant}: benchmark printed no JSON result")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise SGLangE2EError(
            f"{variant}: final benchmark line is not a JSON object"
        ) from exc
    if not isinstance(payload, Mapping):
        raise SGLangE2EError(f"{variant}: benchmark result must be a JSON object")
    correctness = _lookup(payload, manifest.benchmark.correctness_key)
    if correctness is not True:
        raise SGLangE2EError(f"{variant}: benchmark correctness field is not true")
    metric = _lookup(payload, manifest.benchmark.metric_key)
    if isinstance(metric, bool) or not isinstance(metric, (int, float)):
        raise SGLangE2EError(f"{variant}: benchmark metric must be numeric")
    value = float(metric)
    if not math.isfinite(value) or value <= 0:
        raise SGLangE2EError(f"{variant}: benchmark metric must be finite and positive")
    receipt = _command_receipt(result)
    receipt["metric"] = value
    return value, receipt


def _run_variant(
    manifest: SGLangE2EManifest,
    server_spec: ServerSpec,
    *,
    variant: str,
    log_root: Path,
    environ: Mapping[str, str] | None,
    run_negative_control: bool,
) -> dict[str, Any]:
    with _server(
        server_spec,
        variant=variant,
        log_root=log_root,
        environ=environ,
    ) as running:
        gate = _run_command(
            manifest.gate,
            variant=variant,
            environ=environ,
            runtime=server_spec,
        )
        if gate.returncode != 0 or not _registered_verdict(gate.stdout, "GATE PASS"):
            raise SGLangE2EError(
                f"{variant}: trusted gate did not emit GATE PASS: "
                f"{_tail(gate.stderr or gate.stdout or '')}"
            )
        samples = []
        benchmark_receipts = []
        for _ in range(manifest.benchmark.repeats):
            result = _run_command(
                manifest.benchmark.command,
                variant=variant,
                environ=environ,
                runtime=server_spec,
            )
            metric, receipt = _benchmark_result(result, manifest, variant=variant)
            samples.append(metric)
            benchmark_receipts.append(receipt)
        control_receipt: dict[str, Any] | None = None
        if run_negative_control:
            control = _run_command(
                manifest.negative_control,
                variant=variant,
                environ=environ,
                runtime=server_spec,
            )
            if control.returncode != 0 or not _registered_verdict(
                control.stdout, "CONTROL PASS"
            ):
                raise SGLangE2EError(
                    f"{variant}: negative control did not emit CONTROL PASS: "
                    f"{_tail(control.stderr or control.stdout or '')}"
                )
            control_receipt = _command_receipt(control)
    return {
        "variant": variant,
        "server": running.log_receipt,
        "gate": _command_receipt(gate),
        "negative_control": control_receipt,
        "samples": samples,
        "median": statistics.median(samples),
        "benchmark_commands": benchmark_receipts,
    }


def run_manifest(
    manifest: SGLangE2EManifest,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run baseline then candidate; E2E evidence, not a leaf benchmark, decides."""
    preflight = preflight_manifest(manifest, environ=environ)
    with tempfile.TemporaryDirectory(prefix="enginetailor-sglang-e2e-") as temporary:
        log_root = Path(temporary)
        baseline = _run_variant(
            manifest,
            manifest.baseline,
            variant="baseline",
            log_root=log_root,
            environ=environ,
            run_negative_control=False,
        )
        candidate = _run_variant(
            manifest,
            manifest.candidate,
            variant="candidate",
            log_root=log_root,
            environ=environ,
            run_negative_control=True,
        )
    postflight = preflight_manifest(manifest, environ=environ)
    if postflight["preflight_sha256"] != preflight["preflight_sha256"]:
        raise SGLangE2EError("source/import identity changed during the E2E trial")
    baseline_median = baseline["median"]
    candidate_median = candidate["median"]
    if manifest.target.metric_direction == "lower":
        relative_gain = (baseline_median - candidate_median) / baseline_median
    else:
        relative_gain = (candidate_median - baseline_median) / baseline_median
    verdict = (
        "WIN"
        if relative_gain >= manifest.target.min_relative_gain
        else "STOP"
    )
    core = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "kind": RECEIPT_KIND,
        "target_id": manifest.target.target_id,
        "manifest_sha256": manifest_sha256(manifest),
        "preflight_sha256": preflight["preflight_sha256"],
        "postflight_sha256": postflight["preflight_sha256"],
        "primary_metric": manifest.target.primary_metric,
        "metric_direction": manifest.target.metric_direction,
        "min_relative_gain": manifest.target.min_relative_gain,
        "baseline": baseline,
        "candidate": candidate,
        "relative_gain": relative_gain,
        "verdict": verdict,
    }
    return {**core, "receipt_sha256": hashlib.sha256(canonical_json_bytes(core)).hexdigest()}


def write_receipt(path: str | Path, receipt: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise SGLangE2EError(f"refusing to overwrite receipt: {destination}")
    content = canonical_json_bytes(dict(receipt))
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "preflight", "run"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument(
        "--canonical-output",
        type=Path,
        help="with validate, write a non-canonical draft to a canonical new path",
    )
    args = parser.parse_args(argv)
    if args.canonical_output is not None and args.command != "validate":
        parser.error("--canonical-output is valid only with validate")
    try:
        manifest = load_manifest(
            args.manifest,
            expected_sha256=args.manifest_sha256,
            require_canonical=(
                args.command != "validate" or args.canonical_output is None
            ),
        )
        if args.command == "validate":
            if args.canonical_output is not None:
                write_manifest(args.canonical_output, manifest)
            payload: Mapping[str, Any] = {
                "manifest_sha256": manifest_sha256(manifest),
                "target_id": manifest.target.target_id,
                "repositories": [item.name for item in manifest.repositories],
                "canonical_output": (
                    str(args.canonical_output) if args.canonical_output else ""
                ),
            }
        elif args.command == "preflight":
            payload = preflight_manifest(manifest)
        else:
            if args.receipt is None:
                parser.error("run requires --receipt")
            payload = run_manifest(manifest)
            write_receipt(args.receipt, payload)
        print(json.dumps(payload, sort_keys=True))
        return 0
    except (OSError, SGLangE2EError) as exc:
        print(f"SGLANG E2E FAIL: {exc}", file=os.sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
