"""Candidate MLX product-path benchmark for Qwen3-0.6B on Metal.

The candidate model is owned by :class:`enginetailor.models.mlx.runner.MlxRunner`, so the
same per-instance variant and model object can be exercised by
``enginetailor.models.mlx.gate``.  Generation itself remains the public
``mlx_lm.generate.generate_step`` implementation, including its one-token
asynchronous lookahead and thread-local generation stream.

This module is intentionally separate from :mod:`enginetailor.models.mlx.bench_stock`.
Installing a candidate variant means the result is not a stock-unmodified
baseline.  MLX imports remain lazy through ``MlxRunner`` and the public
generation-module resolver so repository-wide CPU smoke remains portable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from enginetailor.models.mlx.bench_stock import (
    ENTRYPOINT,
    EXPECTED_MLX_LM_VERSION,
    GENERATION_STREAM,
    PREFILL_STEP_SIZE,
    StockBenchmarkResult,
    StockGenerationSample,
    _source_provenance,
    benchmark_stock_generation,
    resolve_generation_module,
    run_stock_generation_sample,
    synchronize_generation_stream,
    validate_generation_symbols,
)
from enginetailor.models.mlx.runner import (
    DEFAULT_MLX_VARIANT,
    DEFAULT_REPEATS,
    DEFAULT_WARMUP,
    EXTERNAL_MLX_CANDIDATE_MODULES,
    MLX_VARIANTS,
    MlxRunner,
    MlxWorkload,
    Snapshot,
    add_workload_args,
    build_prompt_ids,
    environment_manifest,
    load_tokenizer,
    package_versions,
    resolve_snapshot,
    workload_from_args,
)

SCHEMA = "enginetailor.mlx_lm_candidate_product_benchmark.v1"
STATUS = "MEASURED_CANDIDATE_PRODUCT_EXACT"


@dataclass
class CandidateProductRuntime:
    """One candidate model instance driven by the public generation module."""

    runner: MlxRunner
    generate_step: Callable[..., Iterable[tuple[Any, Any]]]
    generation_stream: Any
    generation_module: Any

    @property
    def mx(self) -> Any:
        return self.runner.mx

    @property
    def model(self) -> Any:
        """Return the exact model instance owned by the gate-compatible runner."""

        return self.runner.model

    @property
    def variant(self) -> str:
        return self.runner.variant

    @property
    def load_seconds(self) -> float:
        return self.runner.load_seconds

    @property
    def weight_dtypes(self) -> dict[str, int]:
        return self.runner.weight_dtypes

    def reset_peak_memory(self) -> None:
        self.runner.reset_peak_memory()

    def peak_memory_bytes(self) -> int | None:
        value = self.runner.memory_stats().get("peak_bytes")
        return int(value) if value is not None else None

    def close(self) -> None:
        """Drain public generation before restoring and releasing the variant."""

        synchronize_generation_stream(self.mx, self.generation_stream)
        self.runner.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark one MlxRunner candidate through the public mlx-lm "
            "generate_step async product path."
        )
    )
    add_workload_args(parser)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional JSON artifact path; BENCHMARK_JSON is always printed",
    )
    return parser


def load_candidate_runtime(
    snapshot: Snapshot,
    *,
    variant: str = DEFAULT_MLX_VARIANT,
) -> CandidateProductRuntime:
    """Load a per-instance candidate and bind the real generation symbols."""

    installed = package_versions().get("mlx-lm")
    if installed != EXPECTED_MLX_LM_VERSION:
        raise RuntimeError(
            "candidate product benchmark requires mlx-lm "
            f"{EXPECTED_MLX_LM_VERSION}, found {installed}"
        )

    runner = MlxRunner(snapshot, variant=variant)
    try:
        generation_module = resolve_generation_module()
        runtime = CandidateProductRuntime(
            runner=runner,
            generate_step=generation_module.generate_step,
            generation_stream=generation_module.generation_stream,
            generation_module=generation_module,
        )
        validate_generation_symbols(runtime)
        return runtime
    except BaseException:
        runner.close()
        raise


def benchmark_candidate_product(
    runtime: CandidateProductRuntime,
    prompt_ids: Sequence[int],
    workload: MlxWorkload,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    sample_runner: Callable[..., StockGenerationSample] = (
        run_stock_generation_sample
    ),
) -> StockBenchmarkResult:
    """Run the candidate through public async generation and exact stream drains."""

    return benchmark_stock_generation(
        runtime,
        prompt_ids,
        workload,
        warmup=warmup,
        repeats=repeats,
        sample_runner=sample_runner,
    )


def candidate_environment_manifest(
    snapshot: Snapshot,
    runtime: CandidateProductRuntime,
) -> dict[str, Any]:
    """Record candidate, callable, stream, model, and weight provenance."""

    validate_generation_symbols(runtime)
    if runtime.model is not runtime.runner.model:
        raise RuntimeError("candidate runtime model is not the MlxRunner model")

    manifest = environment_manifest(
        snapshot,
        mlx_variant=runtime.variant,
        runtime_weight_dtypes=runtime.weight_dtypes,
    )
    variant_factory = MLX_VARIANTS.get(runtime.variant)
    if variant_factory is None:
        raise RuntimeError(f"candidate variant {runtime.variant!r} is not registered")

    candidate_path: dict[str, Any] = {
        "stock_unmodified": False,
        "candidate_variant_installed": True,
        "variant": runtime.variant,
        "variant_scope": "per-instance dynamic subclasses owned by MlxRunner",
        "global_qwen_class_patch": False,
        "entrypoint": ENTRYPOINT,
        "expected_package_version": EXPECTED_MLX_LM_VERSION,
        "callable": _source_provenance(runtime.generate_step),
        "generation_module": getattr(
            runtime.generation_module, "__name__", "unknown"
        ),
        "generation_stream": {
            "attribute": GENERATION_STREAM,
            "type": (
                f"{type(runtime.generation_stream).__module__}."
                f"{type(runtime.generation_stream).__qualname__}"
            ),
            "repr": repr(runtime.generation_stream),
        },
        "callable_and_stream_same_module": True,
        "runner": {
            "class": (
                f"{type(runtime.runner).__module__}."
                f"{type(runtime.runner).__qualname__}"
            ),
            "source": _source_provenance(type(runtime.runner).__init__),
            "variant_factory": _source_provenance(variant_factory),
            "load_seconds": runtime.load_seconds,
        },
        "model": {
            "class": (
                f"{type(runtime.model).__module__}."
                f"{type(runtime.model).__qualname__}"
            ),
            "call_source": _source_provenance(type(runtime.model).__call__),
            "is_runner_model": runtime.model is runtime.runner.model,
        },
        "correctness_instance_contract": {
            "gate": "enginetailor.models.mlx.gate",
            "same_runner_instance_supported": True,
            "new_session_api": callable(getattr(runtime.runner, "new_session", None)),
            "statement": (
                "runtime.model is runtime.runner.model; gate_mlx correctness "
                "stages consume this MlxRunner/new_session contract without "
                "requiring a second candidate implementation"
            ),
        },
    }
    static_external = manifest.get("external_candidate")
    runtime_external = runtime.runner.external_candidate_provenance
    expected_module = EXTERNAL_MLX_CANDIDATE_MODULES.get(runtime.variant)
    if expected_module is None:
        if static_external is not None or runtime_external is not None:
            raise RuntimeError(
                "built-in candidate unexpectedly carries external provenance"
            )
    else:
        if not isinstance(static_external, dict):
            raise RuntimeError(
                "external candidate manifest is missing static provenance"
            )
        if not isinstance(runtime_external, dict):
            raise RuntimeError(
                "external candidate runner is missing validated runtime provenance"
            )
        source_sha256 = static_external.get("source_sha256")
        if (
            not isinstance(source_sha256, str)
            or len(source_sha256) != 64
            or any(character not in "0123456789abcdef" for character in source_sha256)
        ):
            raise RuntimeError(
                "external candidate static provenance lacks a valid source SHA-256"
            )
        expected = {
            "module": expected_module,
            "source_sha256": source_sha256,
            "variant": runtime.variant,
        }
        observed_static = {
            "module": static_external.get("module"),
            "source_sha256": static_external.get("source_sha256"),
            "variant": static_external.get("candidate_variant_expected"),
        }
        observed_runtime = {
            "module": runtime_external.get("module"),
            "source_sha256": runtime_external.get("source_sha256"),
            "variant": runtime_external.get("candidate_variant_declared"),
        }
        if observed_static != expected or observed_runtime != expected:
            raise RuntimeError(
                "external candidate provenance mismatch: "
                f"expected={expected!r}, static={observed_static!r}, "
                f"runtime={observed_runtime!r}"
            )
        if runtime_external.get("protocol_validated") is not True:
            raise RuntimeError(
                "external candidate runtime protocol was not validated"
            )
        candidate_path["external_candidate_runtime"] = dict(runtime_external)

    manifest["mlx_lm_candidate_product_path"] = candidate_path
    return manifest


def build_machine_record(
    *,
    workload: MlxWorkload,
    result: StockBenchmarkResult,
    environment: dict[str, Any],
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build a candidate-product record without importing or executing MLX."""

    result.validate(
        expected_output_tokens=workload.steps,
        expected_repeats=DEFAULT_REPEATS,
    )
    candidate = environment.get("mlx_lm_candidate_product_path", {})
    if candidate.get("stock_unmodified") is not False:
        raise ValueError("candidate product record must explicitly be non-stock")
    variant = candidate.get("variant")
    if not isinstance(variant, str) or not variant:
        raise ValueError("candidate product record is missing its variant")

    resolved_model = environment.get("model", {})
    return {
        "schema": SCHEMA,
        "created_at_utc": created_at_utc
        or datetime.now(timezone.utc).isoformat(),
        "status": STATUS,
        "target": {
            "model": workload.model,
            "requested_revision": workload.revision,
            "revision": resolved_model.get("revision", workload.revision),
            "hardware": "Apple Metal",
            "batch": 1,
            "mode": "greedy_no_think",
            "prompt_tokens": workload.prompt_tokens,
            "output_tokens": workload.steps,
            "max_context": workload.max_context,
        },
        "candidate": {
            "variant": variant,
            "stock_unmodified": False,
            "accepted_default": variant == DEFAULT_MLX_VARIANT,
        },
        "runtime_contract": {
            "implementation": "MlxRunner candidate on public mlx_lm generation",
            "entrypoint": ENTRYPOINT,
            "sampler": "generate_step default argmax",
            "prefill_step_size": PREFILL_STEP_SIZE,
            "prompt_cache": "fresh internal cache per request",
            "async_behavior": (
                "public one-token lookahead via mx.async_eval is retained"
            ),
            "synchronization": {
                "stream": GENERATION_STREAM,
                "before_request": (
                    "mx.synchronize(mlx_lm.generate.generation_stream)"
                ),
                "inside_token_loop": "no harness eval or synchronize",
                "after_generator_exhaustion": (
                    "mx.synchronize(mlx_lm.generate.generation_stream) "
                    "to drain queued work"
                ),
            },
            "correctness_relation": (
                "the candidate model is the MlxRunner model instance accepted "
                "by gate_mlx's new_session contract; this benchmark records "
                "performance only and does not itself issue a gate verdict"
            ),
        },
        "metric": {
            "headline": "median_post_first_ms_per_token",
            "direction": "lower",
            "includes_prefill": False,
            "e2e_and_ttft_also_reported": True,
        },
        "result": result.to_dict(),
        "environment": environment,
        "limitations": [
            (
                "This is a per-instance candidate product result, not a "
                "stock-unmodified mlx-lm baseline."
            ),
            (
                "A green performance record does not replace enginetailor.models.mlx.gate; "
                "teacher-forced agreement, Paris, batch/prefix regressions, "
                "and the negative control remain mandatory."
            ),
            (
                "No paired A/B claim is synthesized; baseline and candidate "
                "records must be collected and judged under a preregistered "
                "same-session protocol."
            ),
            (
                "Post-first timing includes the final exact-stream drain of "
                "public asynchronous lookahead."
            ),
        ],
    }


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value} bytes ({value / (1024**3):.3f} GiB)"


def print_report(record: dict[str, Any]) -> None:
    result = record["result"]
    raw = result["raw_samples"]
    print("=== MLX candidate product-path generation benchmark ===")
    print(
        "workload: B=1 greedy /no_think, "
        f"prompt={record['target']['prompt_tokens']}, "
        f"output={record['target']['output_tokens']}"
    )
    print(f"candidate variant: {record['candidate']['variant']}")
    print("scope: per-instance candidate; stock_unmodified=false")
    print(f"entrypoint: {record['runtime_contract']['entrypoint']}")
    print(
        "harness synchronization: exact mlx_lm.generate.generation_stream "
        "at request boundaries only"
    )
    print(
        "raw post-first ms/token: ["
        + ", ".join(f"{sample['post_first_ms_per_token']:.6f}" for sample in raw)
        + "]"
    )
    print(
        "median post-first ms/token: "
        f"{result['median']['post_first_ms_per_token']:.6f}"
    )
    print(
        "median post-first throughput: "
        f"{result['median']['post_first_tokens_per_second']:.3f} tokens/s"
    )
    print(
        "raw TTFT ms: ["
        + ", ".join(f"{sample['time_to_first_token_ms']:.6f}" for sample in raw)
        + "]"
    )
    print(f"median TTFT ms: {result['median']['time_to_first_token_ms']:.6f}")
    print(
        "raw end-to-end ms: ["
        + ", ".join(f"{sample['end_to_end_ms']:.6f}" for sample in raw)
        + "]"
    )
    print(f"median end-to-end ms: {result['median']['end_to_end_ms']:.6f}")
    print(f"peak MLX memory: {_format_bytes(result['peak_memory_bytes'])}")
    print("correctness: separate enginetailor.models.mlx.gate verdict required")
    print("BENCHMARK_JSON " + json.dumps(record, sort_keys=True, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.warmup != DEFAULT_WARMUP:
        parser.error(f"--warmup must be {DEFAULT_WARMUP}")
    if args.repeats != DEFAULT_REPEATS:
        parser.error(f"--repeats must be {DEFAULT_REPEATS}")

    workload = workload_from_args(args)
    snapshot = resolve_snapshot(workload.model, workload.revision)
    prompt_tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(prompt_tokenizer, workload.prompt_tokens)
    runtime = load_candidate_runtime(snapshot, variant=args.mlx_variant)
    try:
        result = benchmark_candidate_product(
            runtime,
            prompt_ids,
            workload,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        environment = candidate_environment_manifest(snapshot, runtime)
        record = build_machine_record(
            workload=workload,
            result=result,
            environment=environment,
        )
        print_report(record)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(record, indent=2, sort_keys=True, default=str) + "\n"
            )
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
