"""Pinned Qwen3-0.6B MLX/Metal decode benchmark.

The task contract's primary metric is synchronized decode milliseconds per
token, lower is better.  Prefill is outside the timed interval; every decode
step materializes its top-1 and cache state through :mod:`enginetailor.models.mlx.m4.support`.

MLX itself is intentionally not imported at module import time so this module
remains safe for the repository-wide, weight-free import smoke test.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    """Build the weight-free CLI parser with the exact task defaults."""

    from enginetailor.models.mlx.m4.support import (
        DEFAULT_REPEATS,
        DEFAULT_WARMUP,
        add_workload_args,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark synchronized B=1 greedy MLX decode for the pinned "
            "Qwen3-0.6B workload."
        )
    )
    add_workload_args(parser)
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"fresh-cache warm-up samples (contract requires {DEFAULT_WARMUP})",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"reported fresh-cache samples (contract requires {DEFAULT_REPEATS})",
    )
    return parser


def validate_benchmark_result(result: Any, expected_repeats: int | None = None) -> None:
    """Reject incomplete, non-finite, or internally inconsistent measurements.

    ``BenchmarkResult`` already guards the task's five-repeat invariant.  This
    independent boundary check protects CLI output if a future backend returns
    a duck-typed result or weakens its dataclass invariant.
    """

    from enginetailor.models.mlx.m4.support import DEFAULT_REPEATS

    repeats = DEFAULT_REPEATS if expected_repeats is None else expected_repeats
    samples = tuple(float(x) for x in result.samples_ms_per_token)
    if len(samples) != repeats:
        raise ValueError(
            f"expected exactly {repeats} raw samples, received {len(samples)}"
        )
    if not all(math.isfinite(x) and x > 0.0 for x in samples):
        raise ValueError("all synchronized decode samples must be finite and positive")

    measured_median = float(result.median_ms_per_token)
    expected_median = float(statistics.median(samples))
    if not math.isclose(
        measured_median,
        expected_median,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "reported median does not match the raw samples: "
            f"{measured_median} != {expected_median}"
        )
    expected_rate = 1000.0 / measured_median
    if not math.isclose(
        float(result.tokens_per_second),
        expected_rate,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("reported tokens/s is inconsistent with median ms/token")
    if int(result.timed_decode_tokens) < 1:
        raise ValueError("timed_decode_tokens must be positive")


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "unavailable"
    gib = value / (1024**3)
    return f"{value} bytes ({gib:.3f} GiB)"


def _print_report(
    *,
    workload: Any,
    snapshot: Any,
    result: Any,
    manifest: dict[str, Any],
) -> None:
    samples = ", ".join(f"{x:.6f}" for x in result.samples_ms_per_token)
    packages = manifest.get("packages", {})
    hardware = manifest.get(
        "mlx_device",
        {"unavailable": manifest.get("mlx_device_error", "unknown")},
    )

    print("=== enginetailor MLX/Metal synchronized decode benchmark ===")
    print(
        "workload: "
        f"B=1 greedy /no_think, prompt={workload.prompt_tokens}, "
        f"output={workload.steps}, max-context={workload.max_context}"
    )
    print(f"warm-up samples: {result.warmup}")
    print(
        f"raw synchronized decode ms/token ({len(result.samples_ms_per_token)}): "
        f"[{samples}]"
    )
    print(
        "median synchronized decode ms/token: "
        f"{result.median_ms_per_token:.6f}"
    )
    print(f"decode throughput: {result.tokens_per_second:.3f} tokens/s")
    print(f"timed decode tokens/sample: {result.timed_decode_tokens}")
    print(f"peak MLX memory: {_format_bytes(result.peak_memory_bytes)}")
    print(f"model: {snapshot.repo}")
    print(f"MLX variant: {manifest['mlx_variant']}")
    print(
        "validated safetensors weight dtypes: "
        f"{json.dumps(manifest['model']['safetensors_weight_dtypes'], sort_keys=True)}"
    )
    print(
        "loaded MLX parameter dtypes: "
        f"{json.dumps(manifest.get('runtime_weight_dtypes', {}), sort_keys=True)}"
    )
    print(f"resolved revision: {snapshot.revision}")
    print(f"snapshot manifest sha256: {snapshot.manifest_sha256}")
    print(f"snapshot: {snapshot.path}")
    print(f"snapshot disk bytes: {snapshot.size_bytes}")
    print(
        "versions: "
        f"python={manifest.get('python', 'unknown')} "
        f"mlx={packages.get('mlx', 'missing')} "
        f"mlx-lm={packages.get('mlx-lm', 'missing')} "
        f"tokenizers={packages.get('tokenizers', 'missing')}"
    )
    print(f"hardware: {json.dumps(hardware, sort_keys=True, default=str)}")

    machine_record = {
        "schema": "enginetailor.mlx_decode_benchmark.v1",
        "metric": {
            "name": "synchronized_decode_ms_per_token",
            "direction": "lower",
            **result.to_dict(),
        },
        "workload": {
            "batch": 1,
            "mode": "greedy_no_think",
            "prompt_tokens": workload.prompt_tokens,
            "steps": workload.steps,
            "max_context": workload.max_context,
        },
        "environment": manifest,
    }
    print(
        "BENCHMARK_JSON "
        + json.dumps(machine_record, sort_keys=True, default=str)
    )


def main(argv: list[str] | None = None) -> int:
    from .m4.engine import MlxRunner
    from enginetailor.models.mlx.m4.support import (
        DEFAULT_REPEATS,
        DEFAULT_WARMUP,
        benchmark_decode,
        build_prompt_ids,
        environment_manifest,
        load_tokenizer,
        resolve_snapshot,
        workload_from_args,
    )

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.warmup != DEFAULT_WARMUP:
        parser.error(f"--warmup must be {DEFAULT_WARMUP} for this task")
    if args.repeats != DEFAULT_REPEATS:
        parser.error(f"--repeats must be {DEFAULT_REPEATS} for this task")

    workload = workload_from_args(args)
    snapshot = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(tokenizer, workload.prompt_tokens)

    runner = MlxRunner(snapshot, variant=args.mlx_variant)
    try:
        result = benchmark_decode(
            runner,
            prompt_ids,
            workload,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        validate_benchmark_result(result, expected_repeats=args.repeats)
        if result.timed_decode_tokens != workload.timed_decode_tokens:
            raise ValueError(
                "benchmark timed-token count drifted from the workload: "
                f"{result.timed_decode_tokens} != {workload.timed_decode_tokens}"
            )
        manifest = environment_manifest(
            snapshot,
            mlx_variant=args.mlx_variant,
            runtime_weight_dtypes=runner.weight_dtypes,
        )
        _print_report(
            workload=workload,
            snapshot=snapshot,
            result=result,
            manifest=manifest,
        )
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
