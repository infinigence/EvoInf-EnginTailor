"""Stock ``mlx-lm`` product-path benchmark for Qwen3-0.6B on Metal.

This is deliberately separate from :mod:`enginetailor.models.mlx.bench`.  The latter drives
the teacher-forced correctness adapter and may select numerical variants.  This
module loads the unmodified public ``mlx-lm`` model and consumes
``mlx_lm.generate.generate_step`` exactly as an application would.

MLX and ``mlx-lm`` imports remain lazy so the repository-wide CPU smoke test
does not require the optional Apple runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from enginetailor.models.mlx.runner import (
    DEFAULT_MAX_CONTEXT,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_TOKENS,
    DEFAULT_REPEATS,
    DEFAULT_REVISION,
    DEFAULT_STEPS,
    DEFAULT_WARMUP,
    MlxWorkload,
    Snapshot,
    build_prompt_ids,
    load_tokenizer,
    mlx_parameter_dtype_summary,
    package_versions,
    resolve_snapshot,
)

SCHEMA = "enginetailor.mlx_lm_stock_generate_benchmark.v2"
ENTRYPOINT = "mlx_lm.generate.generate_step"
GENERATION_STREAM = "mlx_lm.generate.generation_stream"
EXPECTED_MLX_LM_VERSION = "0.31.3"
PREFILL_STEP_SIZE = 2048


@dataclass(frozen=True)
class StockGenerationSample:
    """One fresh-cache, fully drained public-generation request."""

    time_to_first_token_ms: float
    post_first_token_ms: float
    end_to_end_ms: float
    output_tokens: int

    def validate(self, expected_output_tokens: int) -> "StockGenerationSample":
        values = (
            self.time_to_first_token_ms,
            self.post_first_token_ms,
            self.end_to_end_ms,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("all stock generation timings must be finite and positive")
        if self.output_tokens != expected_output_tokens:
            raise ValueError(
                "stock generate_step output-token count drifted: "
                f"{self.output_tokens} != {expected_output_tokens}"
            )
        if self.output_tokens < 2:
            raise ValueError("stock generation benchmark needs at least two outputs")
        phase_sum = self.time_to_first_token_ms + self.post_first_token_ms
        if not math.isclose(
            self.end_to_end_ms,
            phase_sum,
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            raise ValueError("end-to-end time must equal its two timed phases")
        return self

    @property
    def post_first_tokens(self) -> int:
        return self.output_tokens - 1

    @property
    def post_first_ms_per_token(self) -> float:
        return self.post_first_token_ms / self.post_first_tokens

    @property
    def post_first_tokens_per_second(self) -> float:
        return 1000.0 / self.post_first_ms_per_token

    @property
    def end_to_end_tokens_per_second(self) -> float:
        return 1000.0 * self.output_tokens / self.end_to_end_ms

    def to_dict(self) -> dict[str, int | float]:
        return {
            **asdict(self),
            "post_first_tokens": self.post_first_tokens,
            "post_first_ms_per_token": self.post_first_ms_per_token,
            "post_first_tokens_per_second": self.post_first_tokens_per_second,
            "end_to_end_tokens_per_second": self.end_to_end_tokens_per_second,
        }


@dataclass(frozen=True)
class StockBenchmarkResult:
    """Raw product samples plus medians; no custom-runner attribution."""

    samples: tuple[StockGenerationSample, ...]
    warmup: int
    peak_memory_bytes: int | None

    def validate(
        self,
        *,
        expected_output_tokens: int,
        expected_repeats: int = DEFAULT_REPEATS,
    ) -> "StockBenchmarkResult":
        if self.warmup != DEFAULT_WARMUP:
            raise ValueError(f"stock benchmark requires warmup={DEFAULT_WARMUP}")
        if len(self.samples) != expected_repeats:
            raise ValueError(
                f"expected exactly {expected_repeats} stock samples, "
                f"received {len(self.samples)}"
            )
        for sample in self.samples:
            sample.validate(expected_output_tokens)
        if self.peak_memory_bytes is not None and self.peak_memory_bytes < 0:
            raise ValueError("peak_memory_bytes cannot be negative")
        return self

    def _median(self, field: str) -> float:
        return float(statistics.median(getattr(sample, field) for sample in self.samples))

    @property
    def median_time_to_first_token_ms(self) -> float:
        return self._median("time_to_first_token_ms")

    @property
    def median_post_first_ms_per_token(self) -> float:
        return self._median("post_first_ms_per_token")

    @property
    def median_post_first_tokens_per_second(self) -> float:
        return 1000.0 / self.median_post_first_ms_per_token

    @property
    def median_end_to_end_ms(self) -> float:
        return self._median("end_to_end_ms")

    @property
    def median_end_to_end_tokens_per_second(self) -> float:
        return self._median("end_to_end_tokens_per_second")

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmup": self.warmup,
            "repeats": len(self.samples),
            "peak_memory_bytes": self.peak_memory_bytes,
            "raw_samples": [sample.to_dict() for sample in self.samples],
            "median": {
                "time_to_first_token_ms": self.median_time_to_first_token_ms,
                "post_first_ms_per_token": self.median_post_first_ms_per_token,
                "post_first_tokens_per_second": (
                    self.median_post_first_tokens_per_second
                ),
                "end_to_end_ms": self.median_end_to_end_ms,
                "end_to_end_tokens_per_second": (
                    self.median_end_to_end_tokens_per_second
                ),
            },
        }


@dataclass
class StockRuntime:
    """Unmodified public runtime; unlike ``MlxRunner``, installs no variants."""

    mx: Any
    model: Any
    tokenizer: Any
    generate_step: Callable[..., Iterable[tuple[Any, Any]]]
    generation_stream: Any
    generation_module: Any
    load_seconds: float
    weight_dtypes: dict[str, int]

    def reset_peak_memory(self) -> None:
        reset = getattr(self.mx, "reset_peak_memory", None)
        if reset is not None:
            reset()

    def peak_memory_bytes(self) -> int | None:
        read = getattr(self.mx, "get_peak_memory", None)
        if read is None:
            return None
        try:
            return int(read())
        except Exception:
            return None

    def close(self) -> None:
        synchronize_generation_stream(self.mx, self.generation_stream)
        self.model = None
        self.mx.synchronize()
        clear = getattr(self.mx, "clear_cache", None)
        if clear is not None:
            clear()


def resolve_generation_module() -> Any:
    """Resolve the real module, not the package-level ``generate`` function."""

    module = importlib.import_module("mlx_lm.generate")
    generate_step = getattr(module, "generate_step", None)
    generation_stream = getattr(module, "generation_stream", None)
    if not callable(generate_step):
        raise RuntimeError(f"{ENTRYPOINT} is unavailable or not callable")
    if generation_stream is None:
        raise RuntimeError(f"{GENERATION_STREAM} is unavailable")
    return module


def synchronize_generation_stream(mx: Any, generation_stream: Any) -> None:
    """Drain exactly the stream on which public ``generate_step`` schedules."""

    if generation_stream is None:
        raise RuntimeError("generation_stream is required for exact stock timing")
    mx.synchronize(generation_stream)


def validate_generation_symbols(runtime: StockRuntime) -> None:
    """Fail closed unless callable and stream are the real module attributes."""

    module = runtime.generation_module
    if getattr(module, "__name__", None) != "mlx_lm.generate":
        raise RuntimeError("generation module must be the real mlx_lm.generate module")
    if getattr(module, "generate_step", None) is not runtime.generate_step:
        raise RuntimeError("generate_step does not match mlx_lm.generate.generate_step")
    if getattr(module, "generation_stream", None) is not runtime.generation_stream:
        raise RuntimeError(
            "generation_stream does not match "
            "mlx_lm.generate.generation_stream"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the stock mlx-lm 0.31.3 generate_step product path for "
            "the pinned Qwen3-0.6B MLX/Metal workload."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional JSON artifact path; BENCHMARK_JSON is always printed",
    )
    return parser


def workload_from_args(args: argparse.Namespace) -> MlxWorkload:
    return MlxWorkload(
        model=args.model,
        revision=args.revision,
        prompt_tokens=args.prompt_tokens,
        steps=args.steps,
        max_context=args.max_context,
    ).validate()


def load_stock_runtime(snapshot: Snapshot) -> StockRuntime:
    """Load public ``mlx-lm`` without changing any Qwen model class."""

    import mlx.core as mx
    from mlx_lm import load as mlx_lm_load

    installed = package_versions().get("mlx-lm")
    if installed != EXPECTED_MLX_LM_VERSION:
        raise RuntimeError(
            "stock product baseline requires mlx-lm "
            f"{EXPECTED_MLX_LM_VERSION}, found {installed}"
        )

    started = time.perf_counter()
    model, tokenizer = mlx_lm_load(str(snapshot.path), lazy=False)
    mx.eval(model.parameters())
    mx.synchronize()
    weight_dtypes = mlx_parameter_dtype_summary(model)
    if set(weight_dtypes) != {"bfloat16"}:
        raise ValueError(
            "stock product baseline requires MLX-loaded BF16 parameters; "
            f"observed {weight_dtypes}"
        )
    generation_module = resolve_generation_module()
    return StockRuntime(
        mx=mx,
        model=model,
        tokenizer=tokenizer,
        generate_step=generation_module.generate_step,
        generation_stream=generation_module.generation_stream,
        generation_module=generation_module,
        load_seconds=time.perf_counter() - started,
        weight_dtypes=weight_dtypes,
    )


def run_stock_generation_sample(
    *,
    mx: Any,
    model: Any,
    prompt: Any,
    generate_step: Callable[..., Iterable[tuple[Any, Any]]],
    generation_stream: Any,
    output_tokens: int,
    clock: Callable[[], float] = time.perf_counter,
) -> StockGenerationSample:
    """Time one public async generator request at end-to-end boundaries.

    The harness drains ``mlx_lm.generate.generation_stream`` once before
    starting and once after exhausting the generator. It never inserts a
    per-token ``mx.eval`` or ``mx.synchronize``. The public implementation
    therefore keeps its one-token asynchronous lookahead; its own scalar yield
    remains part of the product path. The final exact-stream barrier prevents
    queued lookahead from escaping the request.
    """

    if output_tokens < 2:
        raise ValueError("output_tokens must be >= 2")

    synchronize_generation_stream(mx, generation_stream)
    started = clock()
    first_token_at: float | None = None
    emitted = 0
    for _token, _logprobs in generate_step(
        prompt,
        model,
        max_tokens=output_tokens,
        prefill_step_size=PREFILL_STEP_SIZE,
    ):
        emitted += 1
        if first_token_at is None:
            first_token_at = clock()

    # generate_step schedules the next token before yielding the current token.
    # Drain that public lookahead before closing the e2e request interval.
    synchronize_generation_stream(mx, generation_stream)
    finished = clock()

    if first_token_at is None:
        raise ValueError("stock generate_step emitted no tokens")
    sample = StockGenerationSample(
        time_to_first_token_ms=(first_token_at - started) * 1e3,
        post_first_token_ms=(finished - first_token_at) * 1e3,
        end_to_end_ms=(finished - started) * 1e3,
        output_tokens=emitted,
    )
    return sample.validate(output_tokens)


def benchmark_stock_generation(
    runtime: StockRuntime,
    prompt_ids: Sequence[int],
    workload: MlxWorkload,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    sample_runner: Callable[..., StockGenerationSample] = (
        run_stock_generation_sample
    ),
) -> StockBenchmarkResult:
    """Run two same-shape warm-ups then five fresh-cache product requests."""

    workload.validate()
    if len(prompt_ids) != workload.prompt_tokens:
        raise ValueError(
            f"prompt has {len(prompt_ids)} tokens, expected {workload.prompt_tokens}"
        )
    if warmup != DEFAULT_WARMUP:
        raise ValueError(f"stock benchmark requires warmup={DEFAULT_WARMUP}")
    if repeats != DEFAULT_REPEATS:
        raise ValueError(f"stock benchmark requires repeats={DEFAULT_REPEATS}")

    prompt = runtime.mx.array([int(token) for token in prompt_ids])
    sample_kwargs = {
        "mx": runtime.mx,
        "model": runtime.model,
        "prompt": prompt,
        "generate_step": runtime.generate_step,
        "generation_stream": runtime.generation_stream,
        "output_tokens": workload.steps,
    }
    for _ in range(warmup):
        sample_runner(**sample_kwargs)

    runtime.reset_peak_memory()
    samples = tuple(sample_runner(**sample_kwargs) for _ in range(repeats))
    return StockBenchmarkResult(
        samples=samples,
        warmup=warmup,
        peak_memory_bytes=runtime.peak_memory_bytes(),
    ).validate(
        expected_output_tokens=workload.steps,
        expected_repeats=repeats,
    )


def _source_provenance(callable_obj: Callable[..., Any]) -> dict[str, Any]:
    source = inspect.getsourcefile(callable_obj)
    record: dict[str, Any] = {
        "module": getattr(callable_obj, "__module__", "unknown"),
        "qualname": getattr(callable_obj, "__qualname__", "unknown"),
        "signature": str(inspect.signature(callable_obj)),
        "source_path": source,
        "source_sha256": None,
    }
    if source is not None:
        path = Path(source)
        if path.is_file():
            record["source_path"] = str(path.resolve())
            record["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def stock_environment_manifest(
    snapshot: Snapshot,
    runtime: StockRuntime,
) -> dict[str, Any]:
    validate_generation_symbols(runtime)
    manifest: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "model": {
            "repo": snapshot.repo,
            "requested_revision": snapshot.requested_revision,
            "revision": snapshot.revision,
            "path": str(snapshot.path),
            "snapshot_size_bytes": snapshot.size_bytes,
            "manifest_algorithm": "sha256-v1",
            "manifest_sha256": snapshot.manifest_sha256,
            "manifest_file_count": snapshot.manifest_file_count,
            "identity_policy": snapshot.identity_policy,
            "safetensors_weight_dtypes": {
                dtype: {"tensor_count": count, "element_count": elements}
                for dtype, count, elements in snapshot.weight_dtypes
            },
            "runtime_weight_dtypes": dict(sorted(runtime.weight_dtypes.items())),
        },
        "mlx_lm_product_path": {
            "stock_unmodified": True,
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
            "load_seconds": runtime.load_seconds,
        },
    }
    try:
        manifest["mlx_device"] = dict(runtime.mx.device_info())
    except Exception as exc:
        manifest["mlx_device_error"] = f"{type(exc).__name__}: {exc}"
    return manifest


def build_machine_record(
    *,
    workload: MlxWorkload,
    result: StockBenchmarkResult,
    environment: dict[str, Any],
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build the JSON authority without importing MLX."""

    result.validate(
        expected_output_tokens=workload.steps,
        expected_repeats=DEFAULT_REPEATS,
    )
    resolved_model = environment.get("model", {})
    return {
        "schema": SCHEMA,
        "created_at_utc": created_at_utc
        or datetime.now(timezone.utc).isoformat(),
        "status": "MEASURED_STOCK_EXACT",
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
        "runtime_contract": {
            "implementation": "stock_mlx_lm",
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
                "deployment/product baseline only; teacher-forced agreement "
                "remains the separate enginetailor.models.mlx.gate authority"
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
                "This stock product baseline provides no teacher-forced "
                "correctness verdict and cannot replace enginetailor.models.mlx.gate."
            ),
            (
                "No custom-runner wall-role share is attributed to stock "
                "mlx-lm, and no recoverable stock headroom is claimed."
            ),
            (
                "Post-first timing includes the final drain of public async "
                "lookahead so queued Metal work cannot escape the request."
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
    print("=== stock mlx-lm product-path generation benchmark ===")
    print(
        "workload: B=1 greedy /no_think, "
        f"prompt={record['target']['prompt_tokens']}, "
        f"output={record['target']['output_tokens']}"
    )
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
    print(
        "scope: deployment baseline only; no custom-runner headroom attribution"
    )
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
    runtime = load_stock_runtime(snapshot)
    try:
        result = benchmark_stock_generation(
            runtime,
            prompt_ids,
            workload,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        environment = stock_environment_manifest(snapshot, runtime)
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
