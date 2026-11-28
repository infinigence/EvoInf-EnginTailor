"""MLX/Metal wall and phase profiler for the pinned Qwen3 workload.

This profiler deliberately stays at the evidence altitude exposed by public
MLX APIs.  It measures synchronized wall time, cold versus warm prefill,
unified-memory counters, and a barriered decode phase ledger.  It does not
pretend that ``sync_wait_ms`` is kernel time: that role includes Metal
execution, command-buffer progress, queueing, and the synchronization wait.

An optional ``mx.metal`` capture can be written for offline inspection.  No
CUDA, Nsight, Instruments, or kernel-level attribution is inferred here.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import statistics
import time
from typing import Any


DEFAULT_OUTPUT = "runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.json"
PROFILE_DECODE_STEPS = 16
_AUTO_CAPTURE = "__auto__"
_TOTAL_KEYS = frozenset({"total", "total_ms", "wall", "wall_ms"})
_HOST_CONTROL_ROLES = frozenset(
    {
        "lazy_graph_build_ms",
        "argmax_graph_build_ms",
        "async_schedule_ms",
        "scalar_control_ms",
    }
)


def build_parser() -> argparse.ArgumentParser:
    """Build the weight-free CLI parser with the task's exact workload."""

    from enginetailor.models.mlx.runner import add_workload_args

    parser = argparse.ArgumentParser(
        description=(
            "Profile synchronized MLX/Metal cold start, steady decode, coarse "
            "wall phases, and unified-memory counters."
        )
    )
    add_workload_args(parser)
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"JSON artifact path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--capture",
        nargs="?",
        const=_AUTO_CAPTURE,
        default=None,
        metavar="PATH",
        help=(
            "optionally capture the 16 diagnostic decode steps with "
            "mx.metal; a bare flag writes profile.gputrace beside --output"
        ),
    )
    return parser


def reconcile_role_shares(
    role_ms: Mapping[str, float],
    wall_ms: float,
) -> dict[str, Any]:
    """Reconcile non-negative phase durations to one measured wall interval.

    Sequential phases normally sum to wall exactly.  Clock rounding can leave a
    small remainder, represented explicitly as ``unattributed``.  If a future
    hook returns overlapping/nested phases whose sum exceeds wall, durations
    are proportionally normalized for shares while the raw values are retained.
    Consequently ``roles[*].wall_share`` always reconciles to one.
    """

    wall = float(wall_ms)
    if not math.isfinite(wall) or wall <= 0.0:
        raise ValueError("wall_ms must be finite and positive")

    raw: dict[str, float] = {}
    for name, value in role_ms.items():
        role = str(name)
        duration = float(value)
        if not role:
            raise ValueError("role names must not be empty")
        if role in _TOTAL_KEYS:
            raise ValueError(f"{role!r} is a wall-total key, not a role")
        if not math.isfinite(duration) or duration < 0.0:
            raise ValueError(f"role {role!r} must be finite and non-negative")
        raw[role] = raw.get(role, 0.0) + duration

    raw_total = sum(raw.values())
    tolerance = max(1e-12, wall * 1e-9)
    if raw_total > wall:
        scale = wall / raw_total
        reconciled = {name: value * scale for name, value in raw.items()}
        mode = (
            "normalized_overlapping_phases"
            if raw_total > wall + tolerance
            else "normalized_clock_rounding"
        )
    else:
        reconciled = dict(raw)
        remainder = max(0.0, wall - raw_total)
        if remainder > tolerance or not reconciled:
            reconciled["unattributed"] = remainder
        elif reconciled:
            # Absorb sub-nanosecond clock rounding into the largest role so the
            # machine-readable ledger closes exactly.
            largest = max(reconciled, key=reconciled.get)
            reconciled[largest] += remainder
        mode = "unattributed_remainder" if remainder > tolerance else "exact"

    rows = []
    for name, value in reconciled.items():
        rows.append(
            {
                "role": name,
                "raw_ms_per_token": raw.get(name, 0.0),
                "reconciled_ms_per_token": value,
                "wall_share": value / wall,
            }
        )
    rows.sort(
        key=lambda row: (-row["reconciled_ms_per_token"], row["role"])
    )
    return {
        "wall_ms_per_token": wall,
        "raw_role_total_ms_per_token": raw_total,
        "reconciliation": mode,
        "roles": rows,
        "share_sum": sum(row["wall_share"] for row in rows),
    }


def _summarize_phase_samples(
    samples: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    if not samples:
        return {
            "available": False,
            "instrumented_steps": 0,
            "reason": "no phase samples were recorded",
        }

    component_samples: dict[str, list[float]] = {}
    wall_samples: list[float] = []
    normalized_samples: list[dict[str, float]] = []
    for sample in samples:
        numeric = {str(key): float(value) for key, value in sample.items()}
        if not all(math.isfinite(value) and value >= 0.0 for value in numeric.values()):
            raise ValueError("phase samples must be finite and non-negative")
        total_key = next((key for key in _TOTAL_KEYS if key in numeric), None)
        components = {
            key: value for key, value in numeric.items() if key not in _TOTAL_KEYS
        }
        wall = numeric[total_key] if total_key is not None else sum(components.values())
        if wall <= 0.0:
            raise ValueError("each phase sample must have positive wall time")
        wall_samples.append(wall)
        normalized_samples.append({**components, "total_ms": wall})
        for key, value in components.items():
            component_samples.setdefault(key, []).append(value)

    n = len(samples)
    if any(len(values) != n for values in component_samples.values()):
        raise ValueError("every instrumented step must report the same phase keys")
    component_means = {
        key: statistics.fmean(values)
        for key, values in sorted(component_samples.items())
    }
    mean_wall = statistics.fmean(wall_samples)
    reconciled = reconcile_role_shares(component_means, mean_wall)

    top_roles = []
    for rank, row in enumerate(reconciled["roles"][:3], start=1):
        top_roles.append(
            {
                "rank": rank,
                "role": row["role"],
                "mean_ms_per_token": row["reconciled_ms_per_token"],
                "wall_share": row["wall_share"],
            }
        )

    reconciled_by_name = {
        row["role"]: row["reconciled_ms_per_token"]
        for row in reconciled["roles"]
    }
    host_control_ms = sum(
        reconciled_by_name.get(role, 0.0) for role in _HOST_CONTROL_ROLES
    )
    return {
        "available": True,
        "instrumented_steps": n,
        "scope": (
            "barriered custom-adapter diagnostic wall phases; not the stock "
            "mlx-lm product benchmark and not GPU-kernel attribution"
        ),
        "samples": normalized_samples,
        "mean_wall_ms_per_token": mean_wall,
        "median_wall_ms_per_token": statistics.median(wall_samples),
        "component_mean_ms_per_token": component_means,
        "reconciled": reconciled,
        "top_roles": top_roles,
        "recoverable_share": {
            "name": "host_control_zero_cost_ceiling",
            "ms_per_token": host_control_ms,
            "wall_share": host_control_ms / mean_wall,
            "included_roles": sorted(_HOST_CONTROL_ROLES),
            "interpretation": (
                "upper bound if measured host graph-build, submission, and "
                "scalar-control roles became free; sync_wait_ms is excluded "
                "because it contains useful Metal execution; this custom-"
                "adapter ceiling cannot authorize a stock product-path task"
            ),
        },
        "role_definitions": {
            "lazy_graph_build_ms": "host construction of the lazy model graph",
            "argmax_graph_build_ms": "host construction of the argmax graph",
            "async_schedule_ms": (
                "mx.async_eval scheduling and command submission overhead"
            ),
            "sync_wait_ms": (
                "mx.synchronize wall: Metal execution plus queue/command-buffer "
                "progress; not summed GPU-busy or kernel time"
            ),
            "scalar_control_ms": "materialized top-1 scalar transfer/control",
        },
    }


def _memory_snapshot(runner: Any) -> dict[str, int | None]:
    stats = runner.memory_stats()
    return {
        "active_bytes": stats.get("active_bytes"),
        "cache_bytes": stats.get("cache_bytes"),
        "peak_bytes": stats.get("peak_bytes"),
    }


def _measure_prefill(runner: Any, prompt_ids: Sequence[int]) -> float:
    """Time one fresh-cache prefill whose session API synchronizes internally."""

    session = runner.new_session()
    start = time.perf_counter_ns()
    session.prefill_top1(prompt_ids)
    return (time.perf_counter_ns() - start) / 1e6


def _capture_path(output: Path, capture_arg: str | None) -> Path | None:
    if capture_arg is None:
        return None
    path = output.with_suffix(".gputrace") if capture_arg == _AUTO_CAPTURE else Path(capture_arg)
    if path.suffix != ".gputrace":
        raise ValueError("--capture path must end in .gputrace")
    return path.expanduser().resolve()


def _tool_availability(runner: Any, session: Any) -> dict[str, Any]:
    metal = getattr(runner.mx, "metal", None)
    capture_api = bool(
        metal is not None
        and callable(getattr(metal, "start_capture", None))
        and callable(getattr(metal, "stop_capture", None))
    )
    memory = runner.memory_stats()
    return {
        "session_profile_decode_top1": callable(
            getattr(session, "profile_decode_top1", None)
        ),
        "mlx_memory_counters": {
            key: value is not None for key, value in memory.items()
        },
        "mlx_metal_capture_api": capture_api,
        "xcrun_on_path": shutil.which("xcrun"),
        "xctrace_on_path": shutil.which("xctrace"),
        "interpretation": (
            "executable/API presence only; this artifact makes no Xcode "
            "Instruments or kernel-level timing claim"
        ),
    }


def _run_phase_profile(
    *,
    runner: Any,
    prompt_ids: Sequence[int],
    capture_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    session = runner.new_session()
    token = session.prefill_top1(prompt_ids)
    tools = _tool_availability(runner, session)
    hook = getattr(session, "profile_decode_top1", None)

    capture = {
        "requested": capture_path is not None,
        "path": str(capture_path) if capture_path is not None else None,
        "started": False,
        "completed": False,
        "error": None,
        "scope": "16 diagnostic decode steps; prefill excluded",
    }
    metal = getattr(runner.mx, "metal", None)
    if capture_path is not None:
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not tools["mlx_metal_capture_api"]:
                raise RuntimeError("mx.metal capture API is unavailable")
            metal.start_capture(str(capture_path))
            capture["started"] = True
        except Exception as exc:  # capture is optional; retain wall evidence
            capture["error"] = f"start: {type(exc).__name__}: {exc}"

    phase_samples: list[dict[str, float]] = []
    try:
        for _ in range(PROFILE_DECODE_STEPS):
            if callable(hook):
                token, phases = hook(token)
                phase_samples.append(
                    {str(key): float(value) for key, value in phases.items()}
                )
            else:
                start = time.perf_counter_ns()
                token = session.decode_top1(token)
                elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                phase_samples.append(
                    {
                        "synchronized_decode_black_box_ms": elapsed_ms,
                        "total_ms": elapsed_ms,
                    }
                )
    finally:
        if capture["started"]:
            try:
                metal.stop_capture()
                capture["completed"] = True
            except Exception as exc:
                message = f"stop: {type(exc).__name__}: {exc}"
                capture["error"] = (
                    f"{capture['error']}; {message}" if capture["error"] else message
                )

    phase_summary = _summarize_phase_samples(phase_samples)
    if not callable(hook):
        phase_summary["available"] = False
        phase_summary["reason"] = (
            "session.profile_decode_top1 unavailable; recorded synchronized "
            "black-box wall only"
        )
    return phase_summary, capture, tools


def _print_report(artifact: Mapping[str, Any], output: Path) -> None:
    prefill = artifact["prefill_cold_warm"]
    steady = artifact["steady_decode"]
    phases = artifact["phase_decomposition"]
    samples = ", ".join(
        f"{value:.6f}" for value in steady["samples_ms_per_token"]
    )

    print("=== enginetailor MLX/Metal profile ===")
    print(
        "prefill synchronized wall: "
        f"cold={prefill['cold_ms']:.3f} ms "
        f"warm={prefill['warm_ms']:.3f} ms "
        f"cold-minus-warm={prefill['cold_minus_warm_ms']:.3f} ms"
    )
    print(f"steady synchronized decode ms/token (5): [{samples}]")
    print(
        "steady median: "
        f"{steady['median_ms_per_token']:.6f} ms/token "
        f"({steady['tokens_per_second']:.3f} tokens/s)"
    )
    print("top coarse wall roles (16 barriered diagnostic steps):")
    for role in phases.get("top_roles", []):
        print(
            f"  {role['rank']}. {role['role']}: "
            f"{role['mean_ms_per_token']:.6f} ms/token "
            f"({role['wall_share'] * 100.0:.2f}% of diagnostic wall)"
        )
    recoverable = phases.get("recoverable_share", {})
    if recoverable:
        print(
            "host/control zero-cost ceiling: "
            f"{recoverable['ms_per_token']:.6f} ms/token "
            f"({recoverable['wall_share'] * 100.0:.2f}%); "
            "sync wait excluded"
        )
    print(
        "phase share reconciliation: "
        f"{phases.get('reconciled', {}).get('share_sum', 0.0):.12f}"
    )
    print(
        "memory snapshots: "
        + json.dumps(artifact["memory_snapshots"], sort_keys=True, default=str)
    )
    capture = artifact["metal_capture"]
    if capture["requested"]:
        state = "complete" if capture["completed"] else "unavailable"
        print(
            f"Metal capture: {state} path={capture['path']} "
            f"error={capture['error']}"
        )
    print(f"profile artifact: {output}")


def main(argv: list[str] | None = None) -> int:
    from enginetailor.models.mlx.bench import validate_benchmark_result
    from enginetailor.models.mlx.runner import (
        DEFAULT_REPEATS,
        DEFAULT_WARMUP,
        MlxRunner,
        benchmark_decode,
        build_prompt_ids,
        environment_manifest,
        load_tokenizer,
        resolve_snapshot,
        workload_from_args,
    )

    parser = build_parser()
    args = parser.parse_args(argv)
    workload = workload_from_args(args)
    output = Path(args.output).expanduser().resolve()
    try:
        capture_path = _capture_path(output, args.capture)
    except ValueError as exc:
        parser.error(str(exc))

    snapshot = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(tokenizer, workload.prompt_tokens)
    runner = MlxRunner(snapshot, variant=args.mlx_variant)
    memory_snapshots: dict[str, Any] = {
        "before_model_load": runner.memory_before_load,
        "after_model_load": runner.memory_after_load,
    }
    try:
        runner.reset_peak_memory()
        cold_ms = _measure_prefill(runner, prompt_ids)
        memory_snapshots["after_cold_prefill"] = _memory_snapshot(runner)
        warm_ms = _measure_prefill(runner, prompt_ids)
        memory_snapshots["after_warm_prefill"] = _memory_snapshot(runner)

        steady = benchmark_decode(
            runner,
            prompt_ids,
            workload,
            warmup=DEFAULT_WARMUP,
            repeats=DEFAULT_REPEATS,
        )
        validate_benchmark_result(steady, expected_repeats=DEFAULT_REPEATS)
        memory_snapshots["after_steady_decode"] = _memory_snapshot(runner)

        phase_summary, capture, tools = _run_phase_profile(
            runner=runner,
            prompt_ids=prompt_ids,
            capture_path=capture_path,
        )
        memory_snapshots["after_phase_profile"] = _memory_snapshot(runner)
        manifest = environment_manifest(
            snapshot,
            mlx_variant=args.mlx_variant,
            runtime_weight_dtypes=runner.weight_dtypes,
        )

        artifact = {
            "schema": "enginetailor.mlx_metal_profile.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "complete",
            "target": {
                "model": snapshot.repo,
                "requested_revision": workload.revision,
                "resolved_revision": snapshot.revision,
                "snapshot_path": str(snapshot.path),
                "snapshot_size_bytes": snapshot.size_bytes,
                "hardware": (
                    "Apple M1 Pro 14-core GPU, 16 GiB unified memory, Metal 4"
                ),
                "precision": snapshot.precision,
                "mlx_variant": args.mlx_variant,
                "batch": 1,
                "mode": "greedy_no_think",
                "prompt_tokens": workload.prompt_tokens,
                "steps": workload.steps,
                "max_context": workload.max_context,
            },
            "environment": manifest,
            "method": {
                "timer": "time.perf_counter_ns",
                "synchronization": (
                    "session top-1 APIs call mx.eval and mx.synchronize before "
                    "the elapsed interval is read"
                ),
                "steady_warmup": DEFAULT_WARMUP,
                "steady_repeats": DEFAULT_REPEATS,
                "phase_decode_steps": PROFILE_DECODE_STEPS,
                "prefill_policy": (
                    "cold and warm are separate fresh-cache sessions; their "
                    "difference includes first-use compile/cache/allocation and "
                    "is not labeled pure compiler time"
                ),
                "command_buffer_accounting": (
                    "async_schedule_ms plus sync_wait_ms; public wall phases "
                    "cannot split command submission, queue wait, and Metal "
                    "kernel execution inside sync_wait_ms"
                ),
            },
            "prefill_cold_warm": {
                "cold_ms": cold_ms,
                "warm_ms": warm_ms,
                "cold_minus_warm_ms": cold_ms - warm_ms,
                "cold_over_warm": cold_ms / warm_ms,
                "interpretation": (
                    "cold-minus-warm is a first-use envelope, not isolated "
                    "compile time"
                ),
            },
            "steady_decode": steady.to_dict(),
            "phase_decomposition": phase_summary,
            "memory_snapshots": memory_snapshots,
            "tool_availability": tools,
            "metal_capture": capture,
            "limitations": [
                (
                    "this instruments the custom correctness adapter, not "
                    "stock mlx_lm.generate_step; its wall roles and ceiling "
                    "cannot authorize a stock product-path optimization"
                ),
                "synchronized wall phases are not GPU-busy or kernel timings",
                "sync_wait_ms combines useful execution with queue/wait effects",
                "unified-memory counters are point snapshots plus process peak",
                "no CUDA, Nsight, Xcode Instruments, or roofline claim is made",
            ],
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(artifact, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        _print_report(artifact, output)
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
