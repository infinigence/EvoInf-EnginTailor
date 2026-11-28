#!/usr/bin/env python3
"""Process-isolated MLX Q/K RMSNorm-to-RoPE Metal product A/B.

The parent never imports MLX.  It launches two long-lived product children
with exact accepted/candidate variants, loads one model per child, and drives
requests serially over JSON-line IPC.  A separate pair of clean diagnostic
children reuses the archived Metal stage-counter interposer for one warmed
final decode token per variant.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shlex
import statistics
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable, Mapping, MutableMapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_SOURCE = REPO_ROOT / "vendor/mlx_stage_counter/metal_stage_counter.mm"
EXPECTED_VENDOR_SHA256 = (
    "b94f04f7fb011541e77d33943e2a1c56a33b82405a6911c548b6e001498df081"
)
EXPECTED_MODEL = "Qwen/Qwen3-0.6B"
EXPECTED_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EXPECTED_PROMPT_TOKENS = 512
EXPECTED_STEPS = 128
EXPECTED_MAX_CONTEXT = 2048
EXPECTED_CUDA_VISIBLE_DEVICES = "0"
EXPECTED_ACCEPTED_VARIANT = (
    "cached-norm-rope-gate-up-compiled-w8-scoped-lmhead"
)
EXPECTED_CANDIDATE_VARIANT = "metal-qk-norm-rope"
EXPECTED_ACCEPTED_DISPATCHES = 1046
EXPECTED_CANDIDATE_DISPATCHES = 626
EXPECTED_CUSTOM_CALLS = 28
EXPECTED_W8_QMV_DISPATCHES = 169
EXPECTED_SDPA_DISPATCHES = 28
EXPECTED_KV_COPY_DISPATCHES = 56
CUSTOM_KERNEL = "enginetailor_metal_qk_norm_rope_tg256_hd128"
RUNTIME_CUSTOM_KERNEL = f"custom_kernel_{CUSTOM_KERNEL}__bfloat16_t"
KILL_SWITCH_ENV = "ENGINETAILOR_MLX_METAL_QK_NORM_ROPE"
MAX_OPS_ENV = "MLX_MAX_OPS_PER_BUFFER"
MAX_MB_ENV = "MLX_MAX_MB_PER_BUFFER"
POLICY_ENV = "ENGINETAILOR_MLX_COMMAND_BUFFER_POLICY"
VARIANTS = (EXPECTED_ACCEPTED_VARIANT, EXPECTED_CANDIDATE_VARIANT)

SCHEMA = "enginetailor.mlx_qk_norm_rope_product_ab.v1"
DIAGNOSTIC_SCHEMA = "enginetailor.mlx_qk_norm_rope_mechanism.v1"
RAW_COUNTER_SCHEMA = "enginetailor.mlx_stage_counter.raw.v1"
CAPABILITY_SCHEMA = "enginetailor.mlx_stage_counter.capabilities.v1"
INTERPOSER_ABI = 1
WARMUP_ORDER = "ABBA"
BLOCK_ORDERS = ("ABBA", "BAAB", "ABBA", "BAAB", "ABBA", "BAAB")
SAMPLES_PER_ARM = 12
CHILD_TIMEOUT_SECONDS = 600.0
PROCESS_EXIT_TIMEOUT_SECONDS = 30.0
LOCK_PATH = "/tmp/enginetailor-m1pro-metal.lock"


class ProtocolError(RuntimeError):
    """A child crashed, timed out, or violated the frozen IPC protocol."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def population_cv(values: Sequence[float]) -> float:
    numeric = [float(value) for value in values]
    if not numeric or not all(
        math.isfinite(value) and value > 0.0 for value in numeric
    ):
        raise ValueError("population CV requires finite positive values")
    return float(statistics.pstdev(numeric) / statistics.fmean(numeric))


def _median(samples: Sequence[Mapping[str, Any]], field: str) -> float:
    if not samples:
        raise ValueError(f"cannot summarize empty samples for {field}")
    values = [float(sample[field]) for sample in samples]
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError(f"{field} samples must be finite and positive")
    return float(statistics.median(values))


def _sample_summary(samples: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    post_first = _median(samples, "post_first_ms_per_token")
    return {
        "time_to_first_token_ms": _median(samples, "time_to_first_token_ms"),
        "post_first_ms_per_token": post_first,
        "post_first_tokens_per_second": 1000.0 / post_first,
        "end_to_end_ms": _median(samples, "end_to_end_ms"),
        "end_to_end_tokens_per_second": _median(
            samples, "end_to_end_tokens_per_second"
        ),
    }


def summarize_product_samples(
    timed_requests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute every frozen headline and guardrail from all 24 requests."""

    if len(timed_requests) != len(BLOCK_ORDERS) * 4:
        raise ValueError("formal product result must retain exactly 24 requests")
    seen: set[tuple[int, int]] = set()
    by_arm: dict[str, list[Mapping[str, Any]]] = {"A": [], "B": []}
    by_block: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for request in timed_requests:
        block_index = int(request["block_index"])
        position = int(request["position"])
        if block_index < 0 or block_index >= len(BLOCK_ORDERS):
            raise ValueError("formal block index drifted")
        order = str(request["order"])
        arm = str(request["arm"])
        if order != BLOCK_ORDERS[block_index]:
            raise ValueError("formal block order drifted")
        if position < 0 or position >= len(order) or arm != order[position]:
            raise ValueError("formal schedule position drifted")
        key = (block_index, position)
        if key in seen:
            raise ValueError("formal request position was duplicated")
        seen.add(key)
        by_arm[arm].append(request["sample"])
        by_block[block_index].append(request)

    if any(len(by_arm[arm]) != SAMPLES_PER_ARM for arm in ("A", "B")):
        raise ValueError("each product arm must retain exactly 12 requests")

    arm_summaries = {
        arm: _sample_summary(samples) for arm, samples in by_arm.items()
    }
    block_records: list[dict[str, Any]] = []
    ratios: list[float] = []
    for block_index, order in enumerate(BLOCK_ORDERS):
        requests = sorted(
            by_block[block_index], key=lambda item: int(item["position"])
        )
        if "".join(str(item["arm"]) for item in requests) != order:
            raise ValueError(f"formal block {block_index} is incomplete")
        arm_medians = {
            arm: _sample_summary(
                [
                    item["sample"]
                    for item in requests
                    if str(item["arm"]) == arm
                ]
            )
            for arm in ("A", "B")
        }
        accepted = arm_medians["A"]["post_first_ms_per_token"]
        candidate = arm_medians["B"]["post_first_ms_per_token"]
        ratio = candidate / accepted
        ratios.append(ratio)
        block_records.append(
            {
                "block_index": block_index,
                "order": order,
                "arm_medians": arm_medians,
                "comparison": {
                    "candidate_minus_accepted_ms_per_token": (
                        candidate - accepted
                    ),
                    "candidate_over_accepted_ratio": ratio,
                },
            }
        )

    accepted = arm_summaries["A"]
    candidate = arm_summaries["B"]
    headline_ratio = (
        candidate["post_first_ms_per_token"]
        / accepted["post_first_ms_per_token"]
    )
    ttft_ratio = (
        candidate["time_to_first_token_ms"]
        / accepted["time_to_first_token_ms"]
    )
    e2e_ratio = candidate["end_to_end_ms"] / accepted["end_to_end_ms"]
    checks = {
        "headline_ratio_at_most_0_950": headline_ratio <= 0.950,
        "all_six_block_effects_negative": all(
            record["comparison"][
                "candidate_minus_accepted_ms_per_token"
            ]
            < 0.0
            for record in block_records
        ),
        "block_ratio_population_cv_at_most_0_03": (
            population_cv(ratios) <= 0.03
        ),
        "ttft_regression_at_most_0_03": ttft_ratio <= 1.03,
        "request_e2e_regression_at_most_0_03": e2e_ratio <= 1.03,
    }
    return {
        "arms": {
            arm: {
                "samples": len(by_arm[arm]),
                "median": arm_summaries[arm],
            }
            for arm in ("A", "B")
        },
        "blocks": block_records,
        "comparison": {
            "candidate_minus_accepted_ms_per_token": (
                candidate["post_first_ms_per_token"]
                - accepted["post_first_ms_per_token"]
            ),
            "candidate_over_accepted_post_first_ms_per_token_ratio": (
                headline_ratio
            ),
            "block_ratios": ratios,
            "block_ratio_population_cv": population_cv(ratios),
            "candidate_over_accepted_ttft_ratio": ttft_ratio,
            "candidate_over_accepted_request_e2e_ratio": e2e_ratio,
        },
        "checks": checks,
        "win": all(checks.values()),
    }


def child_environment(
    base: Mapping[str, str],
    variant: str,
    *,
    interposer: Path | None = None,
    jsonl: Path | None = None,
    provenance_sha256: str | None = None,
) -> dict[str, str]:
    """Return one complete frozen child environment."""

    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    env = dict(base)
    env["CUDA_VISIBLE_DEVICES"] = EXPECTED_CUDA_VISIBLE_DEVICES
    # Both arms retain shipping MLX scheduling; this task changes only Q/K.
    env.pop(POLICY_ENV, None)
    env.pop(MAX_OPS_ENV, None)
    env.pop(MAX_MB_ENV, None)
    if variant == EXPECTED_CANDIDATE_VARIANT:
        env[KILL_SWITCH_ENV] = "1"
    else:
        env.pop(KILL_SWITCH_ENV, None)

    for name in (
        "ENGINETAILOR_MLX_STAGE_COUNTER_ENABLE",
        "ENGINETAILOR_MLX_STAGE_COUNTER_JSONL",
        "ENGINETAILOR_MLX_STAGE_COUNTER_PROVENANCE_SHA256",
    ):
        env.pop(name, None)
    if interposer is None:
        env.pop("DYLD_INSERT_LIBRARIES", None)
        return env

    if jsonl is None or provenance_sha256 is None:
        raise ValueError("instrumented child requires JSONL and provenance")
    ambient = env.get("DYLD_INSERT_LIBRARIES")
    env["DYLD_INSERT_LIBRARIES"] = (
        f"{interposer}:{ambient}" if ambient else str(interposer)
    )
    env["ENGINETAILOR_MLX_STAGE_COUNTER_ENABLE"] = "1"
    env["ENGINETAILOR_MLX_STAGE_COUNTER_JSONL"] = str(jsonl)
    env["ENGINETAILOR_MLX_STAGE_COUNTER_PROVENANCE_SHA256"] = provenance_sha256
    return env


def _workload_argv(args: argparse.Namespace) -> list[str]:
    return [
        "--model",
        args.model,
        "--revision",
        args.revision,
        "--prompt-tokens",
        str(args.prompt_tokens),
        "--steps",
        str(args.steps),
        "--max-context",
        str(args.max_context),
    ]


def _child_command(
    args: argparse.Namespace,
    *,
    kind: str,
    variant: str,
    arm: str,
    dylib: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.mlx_qk_norm_rope_product_ab",
        "--mode",
        "child",
        "--_child-kind",
        kind,
        "--_variant",
        variant,
        "--_arm",
        arm,
        *_workload_argv(args),
    ]
    if dylib is not None:
        command.extend(["--_dylib", str(dylib)])
    return command


def _json_message(raw_line: str) -> dict[str, Any]:
    try:
        value = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"malformed child JSON: {raw_line!r}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        raise ProtocolError(f"malformed child message: {value!r}")
    if value["type"] == "error":
        raise ProtocolError(
            f"child reported {value.get('error_type')}: {value.get('detail')}"
        )
    return value


@dataclass
class ChildTranscript:
    arm: str
    variant: str
    command: list[str]
    environment: dict[str, str | None]
    raw_stdout: list[str]
    raw_stderr: list[str]
    exit_status: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "variant": self.variant,
            "command": list(self.command),
            "command_text": " ".join(
                shlex.quote(part) for part in self.command
            ),
            "environment": dict(self.environment),
            "raw_stdout": list(self.raw_stdout),
            "raw_stderr": list(self.raw_stderr),
            "exit_status": self.exit_status,
        }


class ProductChild:
    """One long-lived child; every command has exactly one response."""

    def __init__(
        self,
        *,
        args: argparse.Namespace,
        arm: str,
        variant: str,
        timeout_seconds: float = CHILD_TIMEOUT_SECONDS,
        popen_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
    ):
        self.arm = arm
        self.variant = variant
        self.timeout_seconds = timeout_seconds
        self.command = _child_command(
            args, kind="product", variant=variant, arm=arm
        )
        env = child_environment(os.environ, variant)
        self.transcript = ChildTranscript(
            arm=arm,
            variant=variant,
            command=self.command,
            environment={
                "variant": variant,
                KILL_SWITCH_ENV: env.get(KILL_SWITCH_ENV),
                POLICY_ENV: env.get(POLICY_ENV),
                MAX_OPS_ENV: env.get(MAX_OPS_ENV),
                MAX_MB_ENV: env.get(MAX_MB_ENV),
                "ENGINETAILOR_MODEL_DIR": env.get("ENGINETAILOR_MODEL_DIR"),
                "TMPDIR": env.get("TMPDIR"),
                "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES"),
            },
            raw_stdout=[],
            raw_stderr=[],
        )
        self.process = popen_factory(
            self.command,
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1,
        )
        if (
            self.process.stdin is None
            or self.process.stdout is None
            or self.process.stderr is None
        ):
            raise ProtocolError("child pipes were not created")
        self._messages: queue.Queue[tuple[str, str | None]] = queue.Queue()
        self._stdout_thread = threading.Thread(
            target=self._read_stdout, daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            raw = line.rstrip("\n")
            self.transcript.raw_stdout.append(raw)
            self._messages.put(("line", raw))
        self._messages.put(("eof", None))

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.transcript.raw_stderr.append(line.rstrip("\n"))

    def receive(self, expected_type: str) -> dict[str, Any]:
        try:
            kind, raw = self._messages.get(timeout=self.timeout_seconds)
        except queue.Empty as exc:
            raise ProtocolError(
                f"child {self.arm} timed out waiting for {expected_type}"
            ) from exc
        if kind == "eof" or raw is None:
            status = self.process.poll()
            raise ProtocolError(
                f"child {self.arm} exited before {expected_type}; "
                f"status={status}"
            )
        message = _json_message(raw)
        if message["type"] != expected_type:
            raise ProtocolError(
                f"child {self.arm} returned {message['type']!r}, "
                f"expected {expected_type!r}"
            )
        return message

    def send(
        self, command: Mapping[str, Any], expected_type: str
    ) -> dict[str, Any]:
        if self.process.poll() is not None:
            raise ProtocolError(
                f"child {self.arm} is already dead: {self.process.returncode}"
            )
        assert self.process.stdin is not None
        self.process.stdin.write(
            json.dumps(command, sort_keys=True, separators=(",", ":")) + "\n"
        )
        self.process.stdin.flush()
        return self.receive(expected_type)

    def close(self) -> dict[str, Any]:
        closed = self.send({"cmd": "close"}, "closed")
        assert self.process.stdin is not None
        self.process.stdin.close()
        try:
            status = self.process.wait(timeout=PROCESS_EXIT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise ProtocolError(
                f"child {self.arm} did not exit after close"
            ) from exc
        self.transcript.exit_status = status
        self._stdout_thread.join(timeout=1.0)
        self._stderr_thread.join(timeout=1.0)
        if status != 0:
            raise ProtocolError(
                f"child {self.arm} close exit status was {status}"
            )
        return closed

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)
        self.transcript.exit_status = self.process.returncode
        self._stdout_thread.join(timeout=1.0)
        self._stderr_thread.join(timeout=1.0)


def run_product_protocol(
    args: argparse.Namespace,
    *,
    child_factory: Callable[..., ProductChild] = ProductChild,
) -> dict[str, Any]:
    """Load each arm once and drive the exact schedule without retries."""

    children: dict[str, ProductChild] = {}
    ready: dict[str, dict[str, Any]] = {}
    warmups: list[dict[str, Any]] = []
    timed: list[dict[str, Any]] = []
    request_index = 0
    started_at = _utc_now()
    try:
        for arm, variant in (
            ("A", args.accepted_variant),
            ("B", args.candidate_variant),
        ):
            child = child_factory(args=args, arm=arm, variant=variant)
            children[arm] = child
            ready[arm] = child.receive("ready")
            if int(ready[arm].get("model_load_count", 0)) != 1:
                raise ProtocolError(f"child {arm} did not load exactly once")

        for position, arm in enumerate(WARMUP_ORDER):
            request_id = f"warmup-{position}-{arm}"
            response = children[arm].send(
                {
                    "cmd": "run",
                    "phase": "warmup",
                    "request_id": request_id,
                },
                "sample",
            )
            warmups.append(
                {
                    "phase": "warmup",
                    "position": position,
                    "order": WARMUP_ORDER,
                    "arm": arm,
                    "request_id": request_id,
                    "sample": response["sample"],
                }
            )
            request_index += 1
        if "".join(item["arm"] for item in warmups) != WARMUP_ORDER:
            raise ProtocolError("warmup schedule drifted")

        for arm in ("A", "B"):
            children[arm].send({"cmd": "reset_peak"}, "peak_reset")

        for block_index, order in enumerate(BLOCK_ORDERS):
            for position, arm in enumerate(order):
                request_id = f"timed-{request_index}-{block_index}-{position}-{arm}"
                response = children[arm].send(
                    {
                        "cmd": "run",
                        "phase": "timed",
                        "request_id": request_id,
                    },
                    "sample",
                )
                timed.append(
                    {
                        "phase": "timed",
                        "global_request_index": request_index,
                        "block_index": block_index,
                        "position": position,
                        "order": order,
                        "arm": arm,
                        "request_id": request_id,
                        "sample": response["sample"],
                    }
                )
                request_index += 1

        final_stats = {
            arm: children[arm].send({"cmd": "stats"}, "stats")
            for arm in ("A", "B")
        }
        close_records = {
            arm: children[arm].close() for arm in ("A", "B")
        }
    except BaseException:
        for child in children.values():
            child.abort()
        raise

    summary = summarize_product_samples(timed)
    active_residency = {
        arm: ready[arm].get("memory_after_load", {}).get("active_bytes")
        for arm in ("A", "B")
    }
    if all(isinstance(value, int) for value in active_residency.values()):
        combined_active = sum(int(value) for value in active_residency.values())
    else:
        combined_active = None
    return {
        "started_at_utc": started_at,
        "completed_at_utc": _utc_now(),
        "warmup_order": WARMUP_ORDER,
        "warmup_per_arm": 2,
        "block_orders": list(BLOCK_ORDERS),
        "timed_requests_per_arm": SAMPLES_PER_ARM,
        "warmup_requests": warmups,
        "timed_requests": timed,
        "summary": summary,
        "children": {
            arm: {
                "ready": ready[arm],
                "final_stats": final_stats[arm],
                "close": close_records[arm],
                "transcript": children[arm].transcript.to_dict(),
            }
            for arm in ("A", "B")
        },
        "combined_residency_disclosure": {
            "per_child_active_bytes_after_load": active_residency,
            "combined_active_bytes_after_load": combined_active,
            "statement": (
                "Both long-lived child models coexist in unified memory; Metal "
                "requests are nevertheless acknowledged and executed serially."
            ),
        },
    }


class StageCounterProbe:
    """Minimal ABI wrapper around the byte-identical archived interposer."""

    def __init__(self, path: Path):
        self.path = path.resolve()
        self.library = ctypes.CDLL(str(self.path))
        self.library.mlx_stage_counter_abi_version.restype = ctypes.c_uint32
        self.library.mlx_stage_counter_capabilities_json.restype = ctypes.c_char_p
        self.library.mlx_stage_counter_begin.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.library.mlx_stage_counter_begin.restype = ctypes.c_int
        self.library.mlx_stage_counter_set_token.argtypes = [ctypes.c_int]
        self.library.mlx_stage_counter_set_token.restype = ctypes.c_int
        self.library.mlx_stage_counter_end.restype = ctypes.c_int
        abi = int(self.library.mlx_stage_counter_abi_version())
        if abi != INTERPOSER_ABI:
            raise RuntimeError(
                f"interposer ABI drifted: {abi} != {INTERPOSER_ABI}"
            )

    def capabilities(self) -> dict[str, Any]:
        raw = self.library.mlx_stage_counter_capabilities_json()
        if raw is None:
            raise RuntimeError("interposer returned no capability JSON")
        value = json.loads(raw.decode())
        if value.get("schema") != CAPABILITY_SCHEMA:
            raise RuntimeError("interposer capability schema drifted")
        if (
            value.get("enabled") is not True
            or value.get("initialized") is not True
            or value.get("stage_boundary") is not True
            or value.get("dispatch_boundary") is not False
            or value.get("timestamp_counter_set") is not True
            or value.get("initialization_error") is not None
            or value.get("fatal_error") is not None
        ):
            raise RuntimeError(f"interposer capability failed closed: {value}")
        return value

    def begin(self, *, arm: str, sample_id: str) -> None:
        result = int(
            self.library.mlx_stage_counter_begin(
                b"admission",
                b"mlx-qk-norm-rope",
                sample_id.encode(),
                0,
                arm.encode(),
                0,
                0,
            )
        )
        if result != 0:
            raise RuntimeError(
                f"mlx_stage_counter_begin failed {result}: {self.capabilities()}"
            )

    def set_token(self, token: int) -> None:
        result = int(self.library.mlx_stage_counter_set_token(int(token)))
        if result != 0:
            raise RuntimeError(
                f"mlx_stage_counter_set_token failed {result}: "
                f"{self.capabilities()}"
            )

    def end(self) -> None:
        result = int(self.library.mlx_stage_counter_end())
        if result != 0:
            raise RuntimeError(
                f"mlx_stage_counter_end failed {result}: {self.capabilities()}"
            )


def build_interposer() -> dict[str, Any]:
    if not VENDOR_SOURCE.is_file():
        raise RuntimeError(f"missing interposer source: {VENDOR_SOURCE}")
    source_sha256 = _sha256_file(VENDOR_SOURCE)
    if source_sha256 != EXPECTED_VENDOR_SHA256:
        raise RuntimeError(
            f"interposer source hash drifted: {source_sha256} "
            f"!= {EXPECTED_VENDOR_SHA256}"
        )
    compiler = subprocess.run(
        ["xcrun", "--find", "clang++"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout.strip()
    sdk = subprocess.run(
        ["xcrun", "--show-sdk-path"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout.strip()
    compiler_version = subprocess.run(
        [compiler, "--version"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout.strip()
    build_key = _canonical_sha256(
        {
            "source_sha256": source_sha256,
            "compiler": compiler,
            "compiler_version": compiler_version,
            "sdk": sdk,
        }
    )[:20]
    build_dir = (
        Path(os.environ.get("TMPDIR", "/tmp")).resolve()
        / "enginetailor-mlx-stage-counter"
        / build_key
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    output = build_dir / "libmlx_stage_counter.dylib"
    command = [
        compiler,
        "-std=c++20",
        "-O2",
        "-g0",
        "-dynamiclib",
        "-fobjc-arc",
        "-fblocks",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-isysroot",
        sdk,
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        str(VENDOR_SOURCE),
        "-o",
        str(output),
    ]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=180,
    )
    if not output.is_file():
        raise RuntimeError("interposer compile produced no dylib")
    otool = subprocess.run(
        ["otool", "-L", str(output)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return {
        "source": str(VENDOR_SOURCE),
        "source_sha256": source_sha256,
        "build_key": build_key,
        "output": str(output),
        "output_sha256": _sha256_file(output),
        "output_bytes": output.stat().st_size,
        "command": command,
        "command_text": " ".join(shlex.quote(value) for value in command),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "compiler": compiler,
        "compiler_version": compiler_version,
        "sdk": sdk,
        "otool_L": otool.stdout,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank counter JSONL line {line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(
                    f"counter JSONL line {line_number} is not an object"
                )
            records.append(value)
    return records


def summarize_mechanism_arm(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_provenance: str,
) -> dict[str, Any]:
    if not records:
        raise ValueError("mechanism produced no counter records")
    ordered_records = sorted(
        records,
        key=lambda record: (
            int(record["encoder_id"]),
            int(record["command_buffer_id"]),
            int(record["encoder_position"]),
        ),
    )
    encoder_ids = [int(record["encoder_id"]) for record in ordered_records]
    if len(set(encoder_ids)) != len(encoder_ids):
        raise ValueError("mechanism encoder ids are not unique")
    command_buffers: set[tuple[int, int]] = set()
    dispatches_by_command_buffer: dict[tuple[int, int], int] = defaultdict(int)
    dispatches = 0
    kernel_sequence: list[str] = []
    dispatch_sequence: list[dict[str, Any]] = []
    kernel_counts: Counter[str] = Counter()
    signature_counts: Counter[
        tuple[str, str, str, tuple[int, ...], tuple[int, ...]]
    ] = Counter()
    counter_ms = 0.0
    gpu_by_buffer: dict[tuple[int, int], float] = {}
    sample_ids: set[str] = set()
    for index, record in enumerate(ordered_records):
        if (
            record.get("schema") != RAW_COUNTER_SCHEMA
            or record.get("kind") != "encoder"
            or record.get("status") != 4
            or record.get("error") is not None
            or record.get("stage_boundary") is not True
            or record.get("dispatch_boundary") is not False
            or record.get("timestamp_counter_set") is not True
        ):
            raise ValueError(f"counter record {index} failed closed")
        if record.get("provenance_sha256") != expected_provenance:
            raise ValueError("counter record provenance drifted")
        key = (int(record["pid"]), int(record["command_buffer_id"]))
        command_buffers.add(key)
        gpu_by_buffer[key] = float(record["gpu_duration_ms"])
        counter_ms += float(record["counter_duration_ms"])
        sample_ids.add(str(record["sample_id"]))
        raw_dispatches = record.get("dispatches")
        if not isinstance(raw_dispatches, list) or not raw_dispatches:
            raise ValueError(f"counter record {index} lacks dispatches")
        raw_kernel_sequence = record.get("kernel_sequence")
        if (
            not isinstance(raw_kernel_sequence, list)
            or not raw_kernel_sequence
            or not all(
                isinstance(kernel, str) and kernel
                for kernel in raw_kernel_sequence
            )
        ):
            raise ValueError(f"counter record {index} lacks kernel sequence")
        expanded_record: list[dict[str, Any]] = []
        for dispatch in raw_dispatches:
            count = int(dispatch.get("count", 0))
            if count < 1 or not dispatch.get("kernel"):
                raise ValueError(f"counter record {index} dispatch is invalid")
            grid = dispatch.get("grid")
            group = dispatch.get("threads_per_threadgroup")
            if (
                not isinstance(grid, list)
                or len(grid) != 3
                or not isinstance(group, list)
                or len(group) != 3
            ):
                raise ValueError(
                    f"counter record {index} dispatch shape is invalid"
                )
            signature = {
                "kernel": str(dispatch["kernel"]),
                "pipeline_source": str(dispatch.get("pipeline_source", "")),
                "dispatch_kind": str(dispatch.get("dispatch_kind", "")),
                "grid": [int(value) for value in grid],
                "threads_per_threadgroup": [
                    int(value) for value in group
                ],
            }
            expanded_record.extend([signature] * count)
            kernel_counts[signature["kernel"]] += count
            signature_counts[
                (
                    signature["kernel"],
                    signature["pipeline_source"],
                    signature["dispatch_kind"],
                    tuple(signature["grid"]),
                    tuple(signature["threads_per_threadgroup"]),
                )
            ] += count
            dispatches += count
            dispatches_by_command_buffer[key] += count
        if [
            dispatch["kernel"] for dispatch in expanded_record
        ] != raw_kernel_sequence:
            raise ValueError(
                f"counter record {index} compressed dispatches disagree "
                "with kernel sequence"
            )
        kernel_sequence.extend(raw_kernel_sequence)
        dispatch_sequence.extend(expanded_record)
    if len(sample_ids) != 1:
        raise ValueError("mechanism records span more than one traced token")
    return {
        "sample_id": next(iter(sample_ids)),
        "encoder_records": len(records),
        "command_buffer_count": len(command_buffers),
        "dispatch_count": dispatches,
        "command_buffer_dispatch_counts": [
            dispatches_by_command_buffer[key]
            for key in sorted(dispatches_by_command_buffer)
        ],
        "kernel_sequence_sha256": _canonical_sha256(kernel_sequence),
        "dispatch_sequence_sha256": _canonical_sha256(dispatch_sequence),
        "kernel_counts": dict(sorted(kernel_counts.items())),
        "dispatch_signature_counts": [
            {
                "kernel": key[0],
                "pipeline_source": key[1],
                "dispatch_kind": key[2],
                "grid": list(key[3]),
                "threads_per_threadgroup": list(key[4]),
                "count": count,
            }
            for key, count in sorted(signature_counts.items())
        ],
        "counter_duration_ms": counter_ms,
        "independent_command_buffer_gpu_duration_ms": sum(
            gpu_by_buffer.values()
        ),
    }


def _kernel_prefix_count(summary: Mapping[str, Any], prefix: str) -> int:
    return sum(
        int(count)
        for kernel, count in summary["kernel_counts"].items()
        if str(kernel).startswith(prefix)
    )


def _custom_geometry_count(summary: Mapping[str, Any]) -> int:
    return sum(
        int(record["count"])
        for record in summary["dispatch_signature_counts"]
        if record["kernel"] == RUNTIME_CUSTOM_KERNEL
        and record["grid"] == [6144, 1, 1]
        and record["threads_per_threadgroup"] == [256, 1, 1]
    )


def evaluate_mechanism(arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    accepted = arms["A"]
    candidate = arms["B"]
    accepted_counts = accepted["kernel_counts"]
    candidate_counts = candidate["kernel_counts"]
    checks = {
        "accepted_dispatch_count_exact_1046": (
            int(accepted["dispatch_count"]) == EXPECTED_ACCEPTED_DISPATCHES
        ),
        "candidate_dispatch_count_exact_626": (
            int(candidate["dispatch_count"]) == EXPECTED_CANDIDATE_DISPATCHES
        ),
        "accepted_has_zero_custom_calls": (
            int(accepted_counts.get(RUNTIME_CUSTOM_KERNEL, 0)) == 0
        ),
        "candidate_has_exactly_28_custom_calls": (
            int(candidate_counts.get(RUNTIME_CUSTOM_KERNEL, 0))
            == EXPECTED_CUSTOM_CALLS
            and _custom_geometry_count(candidate) == EXPECTED_CUSTOM_CALLS
        ),
        "candidate_preserves_169_w8_qmv": (
            _kernel_prefix_count(candidate, "affine_qmv_fast_")
            == EXPECTED_W8_QMV_DISPATCHES
        ),
        "candidate_preserves_28_sdpa": (
            _kernel_prefix_count(candidate, "sdpa_vector_")
            == EXPECTED_SDPA_DISPATCHES
        ),
        "candidate_preserves_56_kv_copy": (
            int(candidate_counts.get("gg2_copybfloat16bfloat16", 0))
            == EXPECTED_KV_COPY_DISPATCHES
        ),
        "old_qk_norm_grids_absent": (
            int(candidate_counts.get("v_copybfloat16float32", 0)) == 57
            and int(candidate_counts.get("v_Squarefloat32float32", 0)) == 57
            and int(
                candidate_counts.get(
                    "row_reduce_looped_1_reduce_sumfloat32", 0
                )
            )
            == 57
            and not any(
                "11711558179257733847" in str(kernel)
                for kernel in candidate_counts
            )
        ),
        "old_qk_rope_grids_absent": (
            int(candidate_counts.get("gn1_Negativebfloat16bfloat16", 0)) == 0
            and not any(
                str(kernel).startswith("EV2IBroadcastBFV2IMultiply")
                for kernel in candidate_counts
            )
        ),
        "accepted_trace_protected_counts_match": (
            _kernel_prefix_count(accepted, "affine_qmv_fast_")
            == EXPECTED_W8_QMV_DISPATCHES
            and _kernel_prefix_count(accepted, "sdpa_vector_")
            == EXPECTED_SDPA_DISPATCHES
            and int(accepted_counts.get("gg2_copybfloat16bfloat16", 0)) == 168
        ),
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "statement": (
            "Counter and independent GPU durations are diagnostic-only; "
            "the exact 1046->626 dispatch cut, 28 TG256 custom calls, "
            "protected W8/SDPA/KV-copy counts, and absence of every old Q/K "
            "norm/RoPE grid form the mechanism gate."
        ),
    }


def run_mechanism(
    args: argparse.Namespace,
    diagnostic_output: Path,
) -> dict[str, Any]:
    build = build_interposer()
    dylib = Path(build["output"])
    provenance = _canonical_sha256(
        {
            "task": "mlx-metal-qk-norm-rope",
            "source_sha256": build["source_sha256"],
            "dylib_sha256": build["output_sha256"],
            "model": args.model,
            "revision": args.revision,
        }
    )
    arms: dict[str, Any] = {}
    for arm, variant in (
        ("A", args.accepted_variant),
        ("B", args.candidate_variant),
    ):
        jsonl = diagnostic_output.with_name(
            f"{diagnostic_output.stem}-{arm}.jsonl"
        )
        if jsonl.exists():
            raise RuntimeError(
                f"refusing to overwrite prior formal mechanism data: {jsonl}"
            )
        env = child_environment(
            os.environ,
            variant,
            interposer=dylib,
            jsonl=jsonl,
            provenance_sha256=provenance,
        )
        command = _child_command(
            args,
            kind="mechanism",
            variant=variant,
            arm=arm,
            dylib=dylib,
        )
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=CHILD_TIMEOUT_SECONDS,
            check=False,
        )
        elapsed = time.perf_counter() - started
        stdout_lines = completed.stdout.splitlines()
        if completed.returncode != 0:
            raise ProtocolError(
                f"mechanism child {arm} failed status={completed.returncode}: "
                f"{completed.stderr}"
            )
        if len(stdout_lines) != 1:
            raise ProtocolError(
                f"mechanism child {arm} emitted {len(stdout_lines)} messages"
            )
        message = _json_message(stdout_lines[0])
        if message["type"] != "mechanism":
            raise ProtocolError(
                f"mechanism child {arm} returned {message['type']!r}"
            )
        records = _load_jsonl(jsonl)
        summary = summarize_mechanism_arm(
            records, expected_provenance=provenance
        )
        arms[arm] = {
            "role": "accepted" if arm == "A" else "candidate",
            "variant": variant,
            "summary": summary,
            "worker": message,
            "raw_records": records,
            "process": {
                "command": command,
                "command_text": " ".join(
                    shlex.quote(value) for value in command
                ),
                "environment": {
                    "variant": variant,
                    KILL_SWITCH_ENV: env.get(KILL_SWITCH_ENV),
                    POLICY_ENV: env.get(POLICY_ENV),
                    MAX_OPS_ENV: env.get(MAX_OPS_ENV),
                    MAX_MB_ENV: env.get(MAX_MB_ENV),
                    "DYLD_INSERT_LIBRARIES": env.get(
                        "DYLD_INSERT_LIBRARIES"
                    ),
                    "ENGINETAILOR_MLX_STAGE_COUNTER_JSONL": env.get(
                        "ENGINETAILOR_MLX_STAGE_COUNTER_JSONL"
                    ),
                    "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES"),
                },
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "exit_status": completed.returncode,
                "elapsed_seconds": elapsed,
            },
            "jsonl": {
                "path": str(jsonl),
                "bytes": jsonl.stat().st_size,
                "sha256": _sha256_file(jsonl),
            },
        }
    summaries = {arm: arms[arm]["summary"] for arm in ("A", "B")}
    return {
        "schema": DIAGNOSTIC_SCHEMA,
        "created_at_utc": _utc_now(),
        "build": build,
        "provenance_sha256": provenance,
        "arms": arms,
        "evaluation": evaluate_mechanism(summaries),
    }


def _assert_no_mlx_imported() -> None:
    imported = sorted(
        name
        for name in sys.modules
        if name == "mlx" or name.startswith("mlx.")
    )
    if imported:
        raise RuntimeError(
            f"MLX imported before explicit child policy boundary: {imported}"
        )


def _emit(protocol: Any, value: Mapping[str, Any]) -> None:
    protocol.write(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        + "\n"
    )
    protocol.flush()


def _child_workload(args: argparse.Namespace) -> tuple[Any, Any, list[int]]:
    from enginetailor.models.mlx.runner import (
        MlxWorkload,
        build_prompt_ids,
        load_tokenizer,
        resolve_snapshot,
    )

    workload = MlxWorkload(
        model=args.model,
        revision=args.revision,
        prompt_tokens=args.prompt_tokens,
        steps=args.steps,
        max_context=args.max_context,
    ).validate()
    snapshot = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(tokenizer, workload.prompt_tokens)
    return workload, snapshot, prompt_ids


def _child_product(args: argparse.Namespace) -> int:
    protocol = sys.stdout
    started_at = _utc_now()
    _assert_no_mlx_imported()
    from enginetailor.models.mlx.bench_product import load_candidate_runtime
    from enginetailor.models.mlx.bench_stock import run_stock_generation_sample

    with contextlib.redirect_stdout(sys.stderr):
        workload, snapshot, prompt_ids = _child_workload(args)
        runtime = load_candidate_runtime(snapshot, variant=args._variant)
        prompt = runtime.mx.array([int(token) for token in prompt_ids])
    closed = False
    try:
        _emit(
            protocol,
            {
                "type": "ready",
                "arm": args._arm,
                "variant": args._variant,
                "pid": os.getpid(),
                "process_started_at_utc": started_at,
                "ready_at_utc": _utc_now(),
                "model_load_count": 1,
                "load_seconds": runtime.load_seconds,
                "memory_before_load": runtime.runner.memory_before_load,
                "memory_after_load": runtime.runner.memory_after_load,
                "variant": runtime.variant,
                "model_manifest_sha256": snapshot.manifest_sha256,
                "model_manifest_file_count": snapshot.manifest_file_count,
                "runtime_weight_dtypes": runtime.weight_dtypes,
                "public_generation_module": getattr(
                    runtime.generation_module, "__name__", None
                ),
                "public_generation_callable": getattr(
                    runtime.generate_step, "__qualname__", None
                ),
                "generation_stream": repr(runtime.generation_stream),
            },
        )
        for raw in sys.stdin:
            command = json.loads(raw)
            if not isinstance(command, dict):
                raise ProtocolError("child command is not an object")
            kind = command.get("cmd")
            if kind == "run":
                request_id = str(command.get("request_id", ""))
                phase = str(command.get("phase", ""))
                if not request_id or phase not in {"warmup", "timed"}:
                    raise ProtocolError("child request provenance is invalid")
                with contextlib.redirect_stdout(sys.stderr):
                    sample = run_stock_generation_sample(
                        mx=runtime.mx,
                        model=runtime.model,
                        prompt=prompt,
                        generate_step=runtime.generate_step,
                        generation_stream=runtime.generation_stream,
                        output_tokens=workload.steps,
                    ).validate(workload.steps)
                _emit(
                    protocol,
                    {
                        "type": "sample",
                        "arm": args._arm,
                        "variant": args._variant,
                        "phase": phase,
                        "request_id": request_id,
                        "completed_at_utc": _utc_now(),
                        "sample": sample.to_dict(),
                    },
                )
            elif kind == "reset_peak":
                runtime.reset_peak_memory()
                _emit(
                    protocol,
                    {
                        "type": "peak_reset",
                        "arm": args._arm,
                        "variant": args._variant,
                    },
                )
            elif kind == "stats":
                _emit(
                    protocol,
                    {
                        "type": "stats",
                        "arm": args._arm,
                        "variant": args._variant,
                        "memory": runtime.runner.memory_stats(),
                        "peak_memory_bytes": runtime.peak_memory_bytes(),
                    },
                )
            elif kind == "close":
                final_memory = runtime.runner.memory_stats()
                runtime.close()
                closed = True
                _emit(
                    protocol,
                    {
                        "type": "closed",
                        "arm": args._arm,
                        "variant": args._variant,
                        "model_load_count": 1,
                        "final_memory_before_close": final_memory,
                        "closed_at_utc": _utc_now(),
                    },
                )
                return 0
            else:
                raise ProtocolError(f"unknown child command {kind!r}")
        raise ProtocolError("child stdin closed without explicit close")
    finally:
        if not closed:
            runtime.close()


def _untraced_full_decode(
    runner: Any, workload: Any, prompt_ids: Sequence[int]
) -> None:
    session = runner.new_session()
    token = session.prefill_top1(prompt_ids)
    for _ in range(workload.timed_decode_tokens):
        token = session.decode_top1(token)
    runner.mx.synchronize()


def _child_mechanism(args: argparse.Namespace) -> int:
    protocol = sys.stdout
    if args._dylib is None:
        raise RuntimeError("mechanism child requires --_dylib")
    inserted = os.environ.get("DYLD_INSERT_LIBRARIES", "").split(":")
    dylib = Path(args._dylib).resolve()
    if str(dylib) not in inserted:
        raise RuntimeError("interposer was not injected before Python startup")
    probe = StageCounterProbe(dylib)
    initial_capability = probe.capabilities()
    _assert_no_mlx_imported()
    from enginetailor.models.mlx.runner import MlxRunner

    with contextlib.redirect_stdout(sys.stderr):
        workload, snapshot, prompt_ids = _child_workload(args)
        runner = MlxRunner(snapshot, variant=args._variant)
    try:
        for _ in range(2):
            _untraced_full_decode(runner, workload, prompt_ids)
        session = runner.new_session()
        token = session.prefill_top1(prompt_ids)
        for _ in range(workload.timed_decode_tokens - 1):
            token = session.decode_top1(token)
        runner.mx.synchronize()
        sample_id = f"mechanism-{args._arm}-{args._variant}"
        probe.begin(arm=args._arm, sample_id=sample_id)
        traced_token = workload.timed_decode_tokens - 1
        probe.set_token(traced_token)
        started = time.perf_counter()
        token = session.decode_top1(token)
        runner.mx.synchronize()
        instrumented_wall_ms = (time.perf_counter() - started) * 1000.0
        probe.end()
        final_capability = probe.capabilities()
        memory = runner.memory_stats()
    finally:
        runner.close()
    _emit(
        protocol,
        {
            "type": "mechanism",
            "arm": args._arm,
            "variant": args._variant,
            "pid": os.getpid(),
            "model_load_count": 1,
            "warmups": 2,
            "sample_id": sample_id,
            "traced_token": traced_token,
            "instrumented_wall_ms": instrumented_wall_ms,
            "initial_capability": initial_capability,
            "final_capability": final_capability,
            "memory_before_close": memory,
            "model_manifest_sha256": snapshot.manifest_sha256,
            "runtime_weight_dtypes": runner.weight_dtypes,
        },
    )
    return 0


def _child_main(args: argparse.Namespace) -> int:
    try:
        if args._child_kind == "product":
            return _child_product(args)
        if args._child_kind == "mechanism":
            return _child_mechanism(args)
        raise ValueError(f"unknown child kind {args._child_kind!r}")
    except BaseException as exc:
        traceback.print_exc(file=sys.stderr)
        _emit(
            sys.stdout,
            {
                "type": "error",
                "error_type": type(exc).__name__,
                "detail": str(exc),
                "arm": args._arm,
                "variant": args._variant,
            },
        )
        return 1


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _validate_campaign_args(args: argparse.Namespace) -> None:
    expected = {
        "accepted_variant": (
            args.accepted_variant,
            EXPECTED_ACCEPTED_VARIANT,
        ),
        "candidate_variant": (
            args.candidate_variant,
            EXPECTED_CANDIDATE_VARIANT,
        ),
        "model": (args.model, EXPECTED_MODEL),
        "revision": (args.revision, EXPECTED_REVISION),
        "prompt_tokens": (args.prompt_tokens, EXPECTED_PROMPT_TOKENS),
        "steps": (args.steps, EXPECTED_STEPS),
        "max_context": (args.max_context, EXPECTED_MAX_CONTEXT),
    }
    drift = {
        name: {"observed": observed, "expected": required}
        for name, (observed, required) in expected.items()
        if observed != required
    }
    if drift:
        raise ValueError(f"campaign contract drifted: {drift}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_CUDA_VISIBLE_DEVICES:
        raise ValueError("CUDA_VISIBLE_DEVICES must remain exactly lease '0'")
    if os.environ.get(MAX_OPS_ENV) is not None:
        raise ValueError(f"formal parent requires {MAX_OPS_ENV} unset")
    if os.environ.get(MAX_MB_ENV) is not None:
        raise ValueError(f"formal parent requires {MAX_MB_ENV} unset")
    if os.environ.get(POLICY_ENV) is not None:
        raise ValueError(f"formal parent requires {POLICY_ENV} unset")
    if os.environ.get(KILL_SWITCH_ENV) is not None:
        raise ValueError(f"formal parent requires {KILL_SWITCH_ENV} unset")
    if args.output is None or args.diagnostic_output is None:
        raise ValueError("campaign requires both output paths")
    if args.output.resolve() == args.diagnostic_output.resolve():
        raise ValueError("product and diagnostic output paths must differ")
    for path in (args.output, args.diagnostic_output):
        if path.exists():
            raise RuntimeError(
                f"refusing to overwrite prior formal artifact: {path}"
            )


def run_campaign(args: argparse.Namespace) -> int:
    _validate_campaign_args(args)
    _assert_no_mlx_imported()
    started_at = _utc_now()
    diagnostic = run_mechanism(args, args.diagnostic_output)
    _write_json(args.diagnostic_output, diagnostic)
    if diagnostic["evaluation"]["pass"] is not True:
        record = {
            "schema": SCHEMA,
            "created_at_utc": _utc_now(),
            "status": "STOP_MECHANISM",
            "verdict": "STOP",
            "target": _target_record(args),
            "protocol": _protocol_record(args),
            "mechanism": {
                "artifact": str(args.diagnostic_output),
                "sha256": _sha256_file(args.diagnostic_output),
                "evaluation": diagnostic["evaluation"],
                "arms": {
                    arm: diagnostic["arms"][arm]["summary"]
                    for arm in ("A", "B")
                },
            },
            "product": None,
            "started_at_utc": started_at,
            "completed_at_utc": _utc_now(),
        }
        _write_json(args.output, record)
        print("MECHANISM STOP: formal product timing was not run")
        print("BENCHMARK_JSON " + json.dumps(record, sort_keys=True))
        return 2

    product = run_product_protocol(args)
    product_win = product["summary"]["win"] is True
    record = {
        "schema": SCHEMA,
        "created_at_utc": _utc_now(),
        "status": "WIN_PRE_GRADUATION" if product_win else "STOP_PRODUCT",
        "verdict": "WIN_CANDIDATE" if product_win else "STOP",
        "target": _target_record(args),
        "protocol": _protocol_record(args),
        "mechanism": {
            "artifact": str(args.diagnostic_output),
            "sha256": _sha256_file(args.diagnostic_output),
            "evaluation": diagnostic["evaluation"],
            "arms": {
                arm: diagnostic["arms"][arm]["summary"]
                for arm in ("A", "B")
            },
        },
        "product": product,
        "correctness": {
            "authority": "enginetailor.models.mlx.gate",
            "verdict": "RUN_SEPARATELY_BEFORE_THIS_BENCHMARK",
        },
        "started_at_utc": started_at,
        "completed_at_utc": _utc_now(),
    }
    _write_json(args.output, record)
    summary = product["summary"]
    comparison = summary["comparison"]
    print("=== MLX process-isolated Q/K norm-RoPE product A/B ===")
    print("orders: " + ", ".join(BLOCK_ORDERS))
    print(
        "mechanism dispatches A/B: "
        f"{record['mechanism']['arms']['A']['dispatch_count']}/"
        f"{record['mechanism']['arms']['B']['dispatch_count']}"
    )
    print(
        "post-first medians A/B: "
        f"{summary['arms']['A']['median']['post_first_ms_per_token']:.6f}/"
        f"{summary['arms']['B']['median']['post_first_ms_per_token']:.6f} "
        "ms/token"
    )
    print(
        "B/A="
        f"{comparison['candidate_over_accepted_post_first_ms_per_token_ratio']:.6f}, "
        "block CV="
        f"{comparison['block_ratio_population_cv']:.6f}, "
        f"candidate={'PASS' if product_win else 'STOP'}"
    )
    print("BENCHMARK_JSON " + json.dumps(record, sort_keys=True, default=str))
    return 0 if product_win else 2


def _target_record(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "revision": args.revision,
        "hardware": "Apple M1 Pro applegpu_g13s",
        "batch": 1,
        "mode": "greedy_no_think",
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.steps,
        "max_context": args.max_context,
        "accepted_variant": args.accepted_variant,
        "candidate_variant": args.candidate_variant,
    }


def _protocol_record(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "process_isolated": True,
        "long_lived_child_per_arm": True,
        "one_model_load_per_arm": True,
        "execution": "serial request/acknowledgement IPC",
        "warmup_order": WARMUP_ORDER,
        "warmup_per_arm": 2,
        "block_orders": list(BLOCK_ORDERS),
        "blocks": len(BLOCK_ORDERS),
        "samples_per_arm": SAMPLES_PER_ARM,
        "accepted_variant": args.accepted_variant,
        "candidate_variant": args.candidate_variant,
        "accelerator_lock": LOCK_PATH,
        "parent_lock_held_by_contract_command": True,
        "retry_policy": "none",
        "child_timeout_seconds": CHILD_TIMEOUT_SECONDS,
        "metric": {
            "primary": (
                "product_ab_candidate_over_accepted_post_first_ms_per_token_ratio"
            ),
            "direction": "lower",
            "headline_bar": 0.950,
            "block_ratio_population_cv_bar": 0.03,
            "ttft_and_request_e2e_regression_bar": 0.03,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Frozen process-isolated MLX Q/K norm-RoPE product A/B"
    )
    parser.add_argument("--mode", choices=("campaign", "child"), required=True)
    parser.add_argument(
        "--accepted-variant",
        choices=VARIANTS,
        default=EXPECTED_ACCEPTED_VARIANT,
    )
    parser.add_argument(
        "--candidate-variant",
        choices=VARIANTS,
        default=EXPECTED_CANDIDATE_VARIANT,
    )
    parser.add_argument("--model", default=EXPECTED_MODEL)
    parser.add_argument("--revision", default=EXPECTED_REVISION)
    parser.add_argument("--prompt-tokens", type=int, default=EXPECTED_PROMPT_TOKENS)
    parser.add_argument("--steps", type=int, default=EXPECTED_STEPS)
    parser.add_argument("--max-context", type=int, default=EXPECTED_MAX_CONTEXT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--diagnostic-output", type=Path)
    parser.add_argument(
        "--_child-kind", choices=("product", "mechanism"), help=argparse.SUPPRESS
    )
    parser.add_argument("--_variant", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--_arm", choices=("A", "B"), help=argparse.SUPPRESS)
    parser.add_argument("--_dylib", type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "child":
        if args._child_kind is None or args._variant is None or args._arm is None:
            raise SystemExit("child mode requires hidden child provenance")
        return _child_main(args)
    return run_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
