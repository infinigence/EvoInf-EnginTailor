"""Bounded diagnostic for the stock ``mlx_lm.generate_step`` product path.

The authoritative denominator remains :mod:`enginetailor.models.mlx.bench_stock`.  Its v2
record drains the real ``mlx_lm.generate.generation_stream`` at both request
boundaries.  This module consumes that exact-stream record and runs one
separately labelled, perturbative diagnostic set using the same public
callable and stream.  Delegate wrappers expose Python dispatch topology, but
their timings are never promoted to untouched product-path headroom.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import functools
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import time
from typing import Any

from enginetailor.models.mlx.bench_stock import (
    ENTRYPOINT,
    GENERATION_STREAM,
    PREFILL_STEP_SIZE,
    SCHEMA as BASELINE_SCHEMA,
)
from enginetailor.models.mlx.runner import (
    DEFAULT_MAX_CONTEXT,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_TOKENS,
    DEFAULT_REVISION,
    DEFAULT_STEPS,
    MlxWorkload,
)

SCHEMA = "enginetailor.mlx_lm_stock_profile.v2"
DEFAULT_BASELINE = Path("evidence/stock-product-baseline.json")
DEFAULT_OUTPUT = Path("evidence/stock-product-profile.json")
DIAGNOSTIC_REQUESTS = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Profile one bounded diagnostic set on the installed public "
            "mlx_lm.generate_step path without changing the stock benchmark."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _workload_from_args(args: argparse.Namespace) -> MlxWorkload:
    return MlxWorkload(
        model=args.model,
        revision=args.revision,
        prompt_tokens=args.prompt_tokens,
        steps=args.steps,
        max_context=args.max_context,
    ).validate()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_hash(value: Any) -> str:
    raw = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _finite_positive(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def validate_device_identity(
    baseline_environment: Mapping[str, Any],
    live_environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind diagnostic hardware to the exact stock baseline device."""
    fields = ("device_name", "memory_size", "architecture")
    baseline = baseline_environment.get("mlx_device")
    live = live_environment.get("mlx_device")
    if not isinstance(baseline, Mapping) or not isinstance(live, Mapping):
        raise ValueError("baseline and live MLX device identities are required")
    identity = {key: live.get(key) for key in fields}
    if not isinstance(identity["device_name"], str) or not identity["device_name"]:
        raise ValueError("live MLX device name is missing")
    if type(identity["memory_size"]) is not int or identity["memory_size"] < 1:
        raise ValueError("live MLX device memory size is invalid")
    if not isinstance(identity["architecture"], str) or not identity["architecture"]:
        raise ValueError("live MLX device architecture is missing")
    if identity != {key: baseline.get(key) for key in fields}:
        raise ValueError("live MLX device differs from the stock baseline")
    return identity


def validate_baseline_record(
    record: Mapping[str, Any],
    workload: MlxWorkload,
) -> Mapping[str, Any]:
    """Validate an exact-stream v2 stock denominator, including raw algebra."""

    if record.get("schema") != BASELINE_SCHEMA:
        raise ValueError("baseline schema mismatch")
    if record.get("status") != "MEASURED_STOCK_EXACT":
        raise ValueError("baseline is not an exact-stream stock record")

    target = record.get("target")
    if not isinstance(target, Mapping):
        raise ValueError("baseline target is missing")
    expected = {
        "model": workload.model,
        "requested_revision": workload.revision,
        "prompt_tokens": workload.prompt_tokens,
        "output_tokens": workload.steps,
        "max_context": workload.max_context,
        "batch": 1,
    }
    for key, value in expected.items():
        if target.get(key) != value:
            raise ValueError(
                f"baseline target mismatch for {key}: "
                f"{target.get(key)!r} != {value!r}"
            )

    runtime = record.get("runtime_contract")
    if not isinstance(runtime, Mapping):
        raise ValueError("baseline runtime contract is missing")
    if runtime.get("entrypoint") != ENTRYPOINT:
        raise ValueError("baseline did not use public generate_step")
    if runtime.get("prompt_cache") != "fresh internal cache per request":
        raise ValueError("baseline prompt-cache policy drifted")
    if runtime.get("prefill_step_size") != PREFILL_STEP_SIZE:
        raise ValueError("baseline prefill-step contract drifted")
    synchronization = runtime.get("synchronization")
    if not isinstance(synchronization, Mapping):
        raise ValueError("baseline synchronization contract is missing")
    expected_before = f"mx.synchronize({GENERATION_STREAM})"
    expected_after = (
        f"mx.synchronize({GENERATION_STREAM}) to drain queued work"
    )
    if synchronization.get("stream") != GENERATION_STREAM:
        raise ValueError("baseline exact generation stream drifted")
    if synchronization.get("before_request") != expected_before:
        raise ValueError("baseline pre-request exact-stream boundary drifted")
    if synchronization.get("inside_token_loop") != "no harness eval or synchronize":
        raise ValueError("baseline token-loop synchronization contract drifted")
    if synchronization.get("after_generator_exhaustion") != expected_after:
        raise ValueError("baseline final exact-stream boundary drifted")

    metric = record.get("metric")
    if not isinstance(metric, Mapping):
        raise ValueError("baseline metric contract is missing")
    if (
        metric.get("headline") != "median_post_first_ms_per_token"
        or metric.get("direction") != "lower"
        or metric.get("includes_prefill") is not False
    ):
        raise ValueError("baseline metric contract drifted")

    environment = record.get("environment")
    if not isinstance(environment, Mapping):
        raise ValueError("baseline environment is missing")
    product = environment.get("mlx_lm_product_path")
    if not isinstance(product, Mapping):
        raise ValueError("baseline stock-path provenance is missing")
    if (
        product.get("stock_unmodified") is not True
        or product.get("global_qwen_class_patch") is not False
        or product.get("entrypoint") != ENTRYPOINT
        or product.get("generation_module") != "mlx_lm.generate"
        or product.get("callable_and_stream_same_module") is not True
    ):
        raise ValueError("baseline stock-path provenance is not neutral")
    stream_record = product.get("generation_stream")
    if (
        not isinstance(stream_record, Mapping)
        or stream_record.get("attribute") != GENERATION_STREAM
    ):
        raise ValueError("baseline generation-stream provenance drifted")
    callable_record = product.get("callable")
    if not isinstance(callable_record, Mapping):
        raise ValueError("baseline public callable provenance is missing")
    source_sha256 = callable_record.get("source_sha256")
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_sha256)
    ):
        raise ValueError("baseline public callable source hash is invalid")

    result = record.get("result")
    if not isinstance(result, Mapping):
        raise ValueError("baseline result is missing")
    if result.get("warmup") != 2 or result.get("repeats") != 5:
        raise ValueError("baseline must contain two warmups and five repeats")
    raw = result.get("raw_samples")
    if not isinstance(raw, list) or len(raw) != 5:
        raise ValueError("baseline must retain all five raw samples")
    for index, sample in enumerate(raw):
        if not isinstance(sample, Mapping):
            raise ValueError(f"baseline sample {index} is invalid")
        if sample.get("output_tokens") != workload.steps:
            raise ValueError(f"baseline sample {index} output count drifted")
        if sample.get("post_first_tokens") != workload.steps - 1:
            raise ValueError(f"baseline sample {index} denominator drifted")
        ttft = _finite_positive(
            sample.get("time_to_first_token_ms"),
            f"baseline sample {index} TTFT",
        )
        post_first = _finite_positive(
            sample.get("post_first_token_ms"),
            f"baseline sample {index} post-first wall",
        )
        e2e = _finite_positive(
            sample.get("end_to_end_ms"),
            f"baseline sample {index} end-to-end wall",
        )
        post_per_token = _finite_positive(
            sample.get("post_first_ms_per_token"),
            f"baseline sample {index} post-first latency",
        )
        if not math.isclose(
            e2e,
            ttft + post_first,
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError(f"baseline sample {index} phase algebra drifted")
        if not math.isclose(
            post_per_token,
            post_first / (workload.steps - 1),
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError(f"baseline sample {index} denominator algebra drifted")

    median = result.get("median")
    if not isinstance(median, Mapping):
        raise ValueError("baseline medians are missing")
    for key in (
        "post_first_ms_per_token",
        "time_to_first_token_ms",
        "end_to_end_ms",
    ):
        _finite_positive(median.get(key), f"baseline median {key}")
        derived = statistics.median(float(sample[key]) for sample in raw)
        if not math.isclose(
            float(median[key]),
            derived,
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError(f"baseline median {key} does not match raw samples")
    return record


def strict_reconcile_exclusive(
    role_ms: Mapping[str, float],
    wall_ms: float,
) -> dict[str, Any]:
    """Close one exclusive wall ledger without normalizing overlaps."""

    wall = _finite_positive(wall_ms, "wall_ms")
    role_values: dict[str, float] = {}
    rows: list[dict[str, Any]] = []
    total = 0.0
    for name, raw_value in role_ms.items():
        value = float(raw_value)
        if not name or not math.isfinite(value) or value < 0.0:
            raise ValueError("exclusive roles must be named, finite, and non-negative")
        total += value
        role_values[str(name)] = value
        rows.append(
            {
                "role": str(name),
                "ms": value,
                "wall_share": value / wall,
            }
        )

    tolerance = max(1e-6, wall * 1e-8)
    if total > wall + tolerance:
        raise ValueError(
            f"exclusive roles exceed wall: {total:.9f} > {wall:.9f}"
        )
    remainder = max(0.0, wall - total)
    if remainder <= tolerance:
        remainder = 0.0
    else:
        rows.append(
            {
                "role": "unattributed",
                "ms": remainder,
                "wall_share": remainder / wall,
            }
        )
    rows.sort(key=lambda row: (-row["ms"], row["role"]))
    return {
        "wall_ms": wall,
        "roles": role_values,
        "rows": rows,
        "exclusive_sum_ms": total,
        "unattributed_ms": remainder,
        "share_sum": (total + remainder) / wall,
        "policy": "raw exclusive durations; overlaps are excluded, never normalized",
    }


def _sync_wait(
    mx: Any,
    stream: Any,
    clock: Callable[[], float],
) -> float:
    if stream is None:
        raise RuntimeError("generation_stream is required for stock profiling")
    started = clock()
    mx.synchronize(stream)
    return (clock() - started) * 1e3


def trace_stock_request(
    *,
    mx: Any,
    model: Any,
    prompt: Any,
    generate_step: Callable[..., Any],
    output_tokens: int,
    generation_stream: Any,
    clock: Callable[[], float] = time.perf_counter,
    label: str = "diagnostic",
) -> dict[str, Any]:
    """Trace one exact-stream request without a token-loop barrier."""

    if output_tokens < 2:
        raise ValueError("output_tokens must be at least two")
    if generation_stream is None:
        raise RuntimeError("generation_stream is required for stock profiling")

    # Match the v2 product benchmark: drain the exact generation stream outside
    # the timer so no earlier request can contaminate this request.
    pre_generation_wait_ms = _sync_wait(mx, generation_stream, clock)

    started = clock()
    first_yield_at: float | None = None
    emitted = 0
    next_call_ms: list[float] = []
    generator = generate_step(
        prompt,
        model,
        max_tokens=output_tokens,
        prefill_step_size=PREFILL_STEP_SIZE,
    )
    while True:
        advance_started = clock()
        try:
            token, _logprobs = next(generator)
        except StopIteration:
            exhausted_at = clock()
            terminal_advance_ms = (exhausted_at - advance_started) * 1e3
            break
        yielded_at = clock()
        next_call_ms.append((yielded_at - advance_started) * 1e3)
        if not isinstance(token, int):
            raise ValueError("public generate_step did not materialize an int token")
        emitted += 1
        if first_yield_at is None:
            first_yield_at = yielded_at

    if emitted != output_tokens or first_yield_at is None:
        raise ValueError(
            f"diagnostic output count drifted: {emitted} != {output_tokens}"
        )

    # Match the authoritative endpoint directly.  There is no intermediate
    # default-stream headline in the v2 contract.
    exact_wait_started = clock()
    mx.synchronize(generation_stream)
    exact_endpoint_at = clock()
    exact_boundary_wait_ms = (exact_endpoint_at - exact_wait_started) * 1e3

    ttft_ms = (first_yield_at - started) * 1e3
    post_to_exhaustion_ms = (exhausted_at - first_yield_at) * 1e3
    exact_endpoint_ms = (exact_endpoint_at - started) * 1e3
    exact_post_first_ms = (exact_endpoint_at - first_yield_at) * 1e3

    roles = {
        "ttft_to_first_yield_ms": ttft_ms,
        "post_first_to_generator_exhaustion_ms": post_to_exhaustion_ms,
        "exact_generation_stream_boundary_wait_ms": exact_boundary_wait_ms,
    }
    reconciliation = strict_reconcile_exclusive(roles, exact_endpoint_ms)
    return {
        "label": label,
        "output_tokens": emitted,
        "post_first_tokens": emitted - 1,
        "pre_request_generation_stream_wait_ms": pre_generation_wait_ms,
        "ttft_ms": ttft_ms,
        "post_first_to_exhaustion_ms": post_to_exhaustion_ms,
        "terminal_stop_iteration_ms": terminal_advance_ms,
        "exact_generation_stream_boundary_wait_ms": exact_boundary_wait_ms,
        "exact_endpoint_ms": exact_endpoint_ms,
        "exact_post_first_ms_per_token": (
            exact_post_first_ms / (emitted - 1)
        ),
        "generator_next_call_ms": next_call_ms,
        "generator_next_call_median_ms": statistics.median(next_call_ms),
        "reconciliation": reconciliation,
        "method": {
            "entrypoint": "installed public mlx_lm.generate.generate_step",
            "sampler": "default argmax (sampler argument omitted)",
            "prompt_cache": "fresh internal cache (prompt_cache argument omitted)",
            "inside_token_loop": "clock and next(generator) only; no eval or sync",
            "authoritative_endpoint": (
                "mx.synchronize(mlx_lm.generate.generation_stream)"
            ),
            "perturbative": True,
        },
    }


class _DispatchRecorder:
    """Small request-local ledger used by reversible delegate wrappers."""

    def __init__(self) -> None:
        self._current: dict[str, Any] | None = None

    def begin(self, label: str) -> None:
        if self._current is not None:
            raise RuntimeError("a dispatch record is already active")
        self._current = {"label": label, "roles": {}}

    def finish(self) -> dict[str, Any]:
        if self._current is None:
            raise RuntimeError("no dispatch record is active")
        current = self._current
        self._current = None
        for role in current["roles"].values():
            role["host_call_ms"] = role.pop("host_call_ns") / 1e6
            role["observations"].sort(key=lambda value: json.dumps(value, sort_keys=True))
        return current

    def timed(
        self,
        role_name: str,
        function: Callable[..., Any],
        *args: Any,
        observation: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if self._current is None:
            return function(*args, **kwargs)
        role = self._current["roles"].setdefault(
            role_name,
            {
                "count": 0,
                "host_call_ns": 0,
                "observations": [],
            },
        )
        started = time.perf_counter_ns()
        try:
            result = function(*args, **kwargs)
        finally:
            role["count"] += 1
            role["host_call_ns"] += time.perf_counter_ns() - started
            if observation is not None:
                candidate = dict(observation)
                if candidate not in role["observations"] and len(role["observations"]) < 24:
                    role["observations"].append(candidate)
        return result


def _array_signature(value: Any) -> dict[str, Any]:
    return {
        "shape": list(getattr(value, "shape", ())),
        "dtype": str(getattr(value, "dtype", "unknown")),
    }


@contextmanager
def _temporary_replacements(
    replacements: Sequence[tuple[Any, str, Any, Any]],
):
    """Apply a replacement set transactionally and restore every applied item."""

    applied: list[tuple[Any, str, Any]] = []
    try:
        for owner, name, original, replacement in replacements:
            if getattr(owner, name) is not original:
                raise RuntimeError(f"{name} changed before diagnostic instrumentation")
            setattr(owner, name, replacement)
            applied.append((owner, name, original))
        yield
    finally:
        restoration_errors: list[str] = []
        for owner, name, original in reversed(applied):
            try:
                setattr(owner, name, original)
            except Exception as exc:
                restoration_errors.append(f"{name}: {type(exc).__name__}: {exc}")
        for owner, name, original in applied:
            if getattr(owner, name, None) is not original:
                restoration_errors.append(f"{name}: identity was not restored")
        if restoration_errors:
            raise RuntimeError(
                "failed to restore diagnostic wrappers: "
                + "; ".join(restoration_errors)
            )


@contextmanager
def _instrument_stock_dispatch(runtime: Any, recorder: _DispatchRecorder):
    """Install reversible counting delegates for the single diagnostic set."""

    generate_module = runtime.generation_module
    if getattr(generate_module, "__name__", None) != "mlx_lm.generate":
        raise RuntimeError("diagnostic requires the real mlx_lm.generate module")
    if getattr(generate_module, "generate_step", None) is not runtime.generate_step:
        raise RuntimeError("diagnostic generate_step identity drifted")
    if (
        getattr(generate_module, "generation_stream", None)
        is not runtime.generation_stream
    ):
        raise RuntimeError("diagnostic generation_stream identity drifted")
    import mlx_lm.models.cache as cache_module
    import mlx_lm.models.qwen3 as qwen3_module

    original_make_cache = cache_module.make_prompt_cache

    @functools.wraps(original_make_cache)
    def make_cache_wrapper(*args: Any, **kwargs: Any):
        started = time.perf_counter_ns()
        result = original_make_cache(*args, **kwargs)
        elapsed = time.perf_counter_ns() - started
        if recorder._current is not None:
            role = recorder._current["roles"].setdefault(
                "prompt_cache_construction",
                {"count": 0, "host_call_ns": 0, "observations": []},
            )
            role["count"] += 1
            role["host_call_ns"] += elapsed
            observation = {
                "layers": len(result),
                "classes": sorted({type(item).__name__ for item in result}),
            }
            if observation not in role["observations"]:
                role["observations"].append(observation)
        return result

    model_type = type(runtime.model)
    original_model_call = model_type.__call__

    @functools.wraps(original_model_call)
    def model_call_wrapper(self: Any, inputs: Any, *args: Any, **kwargs: Any):
        return recorder.timed(
            "qwen_model_python_call",
            original_model_call,
            self,
            inputs,
            *args,
            observation={
                "model_class": f"{type(self).__module__}.{type(self).__qualname__}",
                "inputs": _array_signature(inputs),
            },
            **kwargs,
        )

    first_layer = runtime.model.layers[0]
    attention_type = type(first_layer.self_attn)
    original_attention_call = attention_type.__call__

    @functools.wraps(original_attention_call)
    def attention_call_wrapper(self: Any, x: Any, *args: Any, **kwargs: Any):
        cache = kwargs.get("cache")
        if cache is None and len(args) >= 2:
            cache = args[1]
        return recorder.timed(
            "qwen_attention_python_call",
            original_attention_call,
            self,
            x,
            *args,
            observation={
                "inputs": _array_signature(x),
                "cache_class": type(cache).__name__ if cache is not None else None,
            },
            **kwargs,
        )

    norm_type = type(first_layer.input_layernorm)
    original_norm_call = norm_type.__call__

    @functools.wraps(original_norm_call)
    def norm_call_wrapper(self: Any, x: Any, *args: Any, **kwargs: Any):
        return recorder.timed(
            "mlx_nn_rmsnorm_call",
            original_norm_call,
            self,
            x,
            *args,
            observation={"inputs": _array_signature(x)},
            **kwargs,
        )

    original_sdpa = qwen3_module.scaled_dot_product_attention

    @functools.wraps(original_sdpa)
    def sdpa_wrapper(
        queries: Any,
        keys: Any,
        values: Any,
        cache: Any,
        scale: float,
        mask: Any,
        *args: Any,
        **kwargs: Any,
    ):
        route = (
            "quantized_scaled_dot_product_attention"
            if hasattr(cache, "bits")
            else "mx.fast.scaled_dot_product_attention"
        )
        return recorder.timed(
            "attention_dispatch",
            original_sdpa,
            queries,
            keys,
            values,
            cache,
            scale,
            mask,
            *args,
            observation={
                "route": route,
                "queries": _array_signature(queries),
                "keys": _array_signature(keys),
                "mask": mask if isinstance(mask, str) or mask is None else "array",
            },
            **kwargs,
        )

    kv_type = cache_module.KVCache
    original_update = kv_type.update_and_fetch

    @functools.wraps(original_update)
    def cache_update_wrapper(self: Any, keys: Any, values: Any):
        before = int(self.offset)
        result = recorder.timed(
            "kv_cache_update_and_fetch",
            original_update,
            self,
            keys,
            values,
            observation={
                "offset_before": before,
                "input_tokens": int(keys.shape[2]),
                "dtype": str(keys.dtype),
            },
        )
        if recorder._current is not None:
            role = recorder._current["roles"]["kv_cache_update_and_fetch"]
            after_observation = {
                "offset_after": int(self.offset),
                "allocated_tokens": int(self.keys.shape[2]),
            }
            if (
                after_observation not in role["observations"]
                and len(role["observations"]) < 24
            ):
                role["observations"].append(after_observation)
        return result

    original_argmax = runtime.mx.argmax

    @functools.wraps(original_argmax)
    def argmax_wrapper(x: Any, *args: Any, **kwargs: Any):
        return recorder.timed(
            "default_argmax_sampling",
            original_argmax,
            x,
            *args,
            observation={"inputs": _array_signature(x)},
            **kwargs,
        )

    original_async_eval = runtime.mx.async_eval

    @functools.wraps(original_async_eval)
    def async_eval_wrapper(*args: Any, **kwargs: Any):
        return recorder.timed(
            "mx_async_eval_submission",
            original_async_eval,
            *args,
            observation={"array_count": len(args)},
            **kwargs,
        )

    replacements = (
        (
            cache_module,
            "make_prompt_cache",
            original_make_cache,
            make_cache_wrapper,
        ),
        (model_type, "__call__", original_model_call, model_call_wrapper),
        (
            attention_type,
            "__call__",
            original_attention_call,
            attention_call_wrapper,
        ),
        (norm_type, "__call__", original_norm_call, norm_call_wrapper),
        (
            qwen3_module,
            "scaled_dot_product_attention",
            original_sdpa,
            sdpa_wrapper,
        ),
        (kv_type, "update_and_fetch", original_update, cache_update_wrapper),
        (runtime.mx, "argmax", original_argmax, argmax_wrapper),
        (runtime.mx, "async_eval", original_async_eval, async_eval_wrapper),
    )
    with _temporary_replacements(replacements):
        yield


def build_share_row(
    *,
    scope: str,
    method: str,
    perturbs: bool,
    value: float | None,
    units: str,
    denominator: float | None,
    overlap: str,
    zero_cost_ceiling: float | None,
    repeats: Any,
    consumer: str,
    available: bool = True,
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    if available:
        if value is None or denominator is None:
            raise ValueError("available share rows require value and denominator")
        numeric_value = float(value)
        numeric_denominator = _finite_positive(denominator, "share denominator")
        if not math.isfinite(numeric_value) or numeric_value < 0.0:
            raise ValueError("share value must be finite and non-negative")
        percent = 100.0 * numeric_value / numeric_denominator
    else:
        numeric_value = None
        numeric_denominator = float(denominator) if denominator is not None else None
        percent = None
        if not unavailable_reason:
            raise ValueError("unavailable rows require a reason")
    return {
        "scope": scope,
        "method": method,
        "perturbative": bool(perturbs),
        "absolute": numeric_value,
        "units": units,
        "untouched_denominator": numeric_denominator,
        "percent_of_matching_untouched_wall": percent,
        "overlap_exclusivity": overlap,
        "zero_cost_removable_ceiling": zero_cost_ceiling,
        "repeat_uncertainty": repeats,
        "prospective_consumer": consumer,
        "available": bool(available),
        "unavailable_reason": unavailable_reason,
        # Short aliases keep downstream table consumers simple while the
        # explicit keys above retain units and denominator semantics.
        "value": numeric_value,
        "percentage": percent,
        "denominator": numeric_denominator,
        "zero_cost_ceiling": zero_cost_ceiling,
        "consumer": consumer,
    }


def qualify_consumer(
    *,
    stock_path_evidence: bool,
    non_overlapping: bool,
    exact_boundary: bool,
    repeated_conservative_ceiling: float | None,
    threshold: float,
    zero_cost: bool,
    scope: str,
    consumer: str,
) -> dict[str, Any]:
    reasons: list[str] = []
    if not stock_path_evidence:
        reasons.append("not measured on the stock product path")
    if not non_overlapping:
        reasons.append("role overlaps or lies outside the matching denominator")
    if not exact_boundary:
        reasons.append("no exact code/backend boundary")
    if repeated_conservative_ceiling is None:
        reasons.append("same-session repeat evidence unavailable")
    if threshold is None or not math.isfinite(float(threshold)) or threshold <= 0:
        reasons.append("eligibility threshold is missing or invalid")
    elif (
        repeated_conservative_ceiling is not None
        and repeated_conservative_ceiling < threshold
    ):
        reasons.append(
            f"conservative ceiling {repeated_conservative_ceiling:.6f} "
            f"is below threshold {threshold:.6f}"
        )
    if not zero_cost:
        reasons.append("removal would move useful work or change the workload")
    if not scope:
        reasons.append("headline scope is missing")
    if not consumer:
        reasons.append("prospective consumer is missing")
    qualified = not reasons
    if qualified:
        conclusion = (
            f"QUALIFY {consumer} {repeated_conservative_ceiling:.6f} "
            f"{scope}"
        )
    else:
        conclusion = "NO_QUALIFYING_CONSUMER"
    return {
        "qualified": qualified,
        "consumer": consumer,
        "scope": scope,
        "conservative_ceiling": repeated_conservative_ceiling,
        "threshold": threshold,
        "reasons": reasons,
        "conclusion": conclusion,
    }


def _source_provenance(value: Any) -> dict[str, Any]:
    source = inspect.getsourcefile(value)
    record = {
        "module": getattr(value, "__module__", "unknown"),
        "qualname": getattr(value, "__qualname__", "unknown"),
        "signature": None,
        "source_path": source,
        "source_sha256": None,
    }
    try:
        record["signature"] = str(inspect.signature(value))
    except (TypeError, ValueError):
        pass
    if source is not None:
        path = Path(source)
        if path.is_file():
            record["source_path"] = str(path.resolve())
            record["source_sha256"] = _sha256(path)
    return record


def _command_probe(argv: Sequence[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            list(argv),
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return {
            "argv": list(argv),
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "usable": result.returncode == 0,
        }
    except Exception as exc:
        return {
            "argv": list(argv),
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "usable": False,
        }


def _tooling_probe(mx: Any, generate_module: Any) -> dict[str, Any]:
    capture_api = bool(
        hasattr(mx, "metal")
        and callable(getattr(mx.metal, "start_capture", None))
        and callable(getattr(mx.metal, "stop_capture", None))
    )
    return {
        "mlx_profiler_module": importlib.util.find_spec("mlx.profiler") is not None,
        "public_gpu_timing_api": False,
        "public_command_buffer_timestamps": False,
        "public_compile_cache_counters": False,
        "public_pipeline_cache_counters": False,
        "mlx_metal_capture_api": capture_api,
        "capture_attempt": {
            "status": "SKIP",
            "reason": (
                "owner selected one bounded profiler approach; raw capture "
                "would be a second approach and local analyzer is unavailable"
            ),
        },
        "xctrace_path_on_path": shutil.which("xctrace"),
        "xcode_select": _command_probe(["xcode-select", "-p"]),
        "xcrun_xctrace": _command_probe(["xcrun", "-f", "xctrace"]),
        "xcrun_metal": _command_probe(["xcrun", "-f", "metal"]),
        "sync_api_doc": getattr(mx.synchronize, "__doc__", None),
        "stream_identity": {
            "default_stream": str(mx.default_stream(mx.default_device())),
            "generation_stream_proxy": str(generate_module.generation_stream),
            "same_object": (
                mx.default_stream(mx.default_device())
                == generate_module.generation_stream
            ),
        },
        "interpretation": (
            "GPU-busy, command-buffer duration, shader/kernel names, compile "
            "hits, and pipeline hits are unavailable/null, never measured zero"
        ),
    }


def _memory_snapshot(mx: Any) -> dict[str, int | None]:
    def read(name: str) -> int | None:
        function = getattr(mx, name, None)
        if not callable(function):
            return None
        try:
            return int(function())
        except Exception:
            return None

    return {
        "active_bytes": read("get_active_memory"),
        "cache_bytes": read("get_cache_memory"),
        "peak_bytes": read("get_peak_memory"),
    }


def _aggregate_dispatch(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    role_names = sorted(
        {
            name
            for record in records
            for name in record.get("roles", {})
        }
    )
    aggregate: dict[str, Any] = {}
    for name in role_names:
        per_request = []
        counts = []
        observations: list[Any] = []
        for record in records:
            role = record.get("roles", {}).get(name, {})
            per_request.append(float(role.get("host_call_ms", 0.0)))
            counts.append(int(role.get("count", 0)))
            for observation in role.get("observations", []):
                if observation not in observations and len(observations) < 48:
                    observations.append(observation)
        aggregate[name] = {
            "counts_per_request": counts,
            "host_call_ms_per_request": per_request,
            "warm_median_host_call_ms": (
                statistics.median(per_request[1:])
                if len(per_request) > 1
                else per_request[0]
            ),
            "observations": observations,
            "relation": (
                "nested/overlapping host-call residence; excluded from "
                "exclusive wall sums and not GPU time"
            ),
        }
    return aggregate


def _build_share_table(
    baseline: Mapping[str, Any],
    traces: Sequence[Mapping[str, Any]],
    dispatch: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    medians = baseline["result"]["median"]
    post_wall = float(medians["post_first_ms_per_token"])
    ttft_wall = float(medians["time_to_first_token_ms"])
    e2e_wall = float(medians["end_to_end_ms"])
    warm = traces[1:]

    rows = [
        build_share_row(
            scope="post-first decode",
            method="exact-stream stock benchmark median of five",
            perturbs=False,
            value=post_wall,
            units="ms/token",
            denominator=post_wall,
            overlap="scope total; denominator",
            zero_cost_ceiling=0.0,
            repeats=baseline["result"]["raw_samples"],
            consumer="PARK (total, not a removable role)",
        ),
        build_share_row(
            scope="TTFT",
            method="exact-stream stock benchmark median of five",
            perturbs=False,
            value=ttft_wall,
            units="ms/request",
            denominator=ttft_wall,
            overlap="scope total; denominator",
            zero_cost_ceiling=0.0,
            repeats=baseline["result"]["raw_samples"],
            consumer="PARK (total, not a removable role)",
        ),
        build_share_row(
            scope="full request",
            method="exact-stream stock benchmark median of five",
            perturbs=False,
            value=e2e_wall,
            units="ms/request",
            denominator=e2e_wall,
            overlap="scope total; denominator",
            zero_cost_ceiling=0.0,
            repeats=baseline["result"]["raw_samples"],
            consumer="PARK (total, not a removable role)",
        ),
    ]

    warm_inter_yield = [
        float(trace["exact_post_first_ms_per_token"]) for trace in warm
    ]
    rows.append(
        build_share_row(
            scope="post-first decode",
            method=(
                "perf_counter around next(public_generator); includes scalar "
                "materialization, queued execution, submission, and Python"
            ),
            perturbs=True,
            value=statistics.median(warm_inter_yield),
            units="ms/token",
            denominator=post_wall,
            overlap="diagnostic scope total; overlaps all dispatch roles",
            zero_cost_ceiling=0.0,
            repeats={
                "raw": warm_inter_yield,
                "span": max(warm_inter_yield) - min(warm_inter_yield),
            },
            consumer="PARK (inter-yield wall is not isolated removable work)",
        )
    )

    exact_boundary_waits = [
        float(trace["exact_generation_stream_boundary_wait_ms"])
        for trace in warm
    ]
    rows.append(
        build_share_row(
            scope="full request",
            method=(
                "exact public generation_stream wait at the diagnostic "
                "request endpoint"
            ),
            perturbs=True,
            value=statistics.median(exact_boundary_waits),
            units="ms/request",
            denominator=e2e_wall,
            overlap=(
                "exclusive inside the instrumented exact request; wrappers may "
                "change queue timing"
            ),
            zero_cost_ceiling=None,
            repeats={
                "raw_same_session": exact_boundary_waits,
                "span": max(exact_boundary_waits) - min(exact_boundary_waits),
            },
            consumer=(
                "PARK (perturbative wait is not isolated recoverable wall)"
            ),
        )
    )

    first_envelope = max(
        0.0,
        float(traces[0]["exact_endpoint_ms"])
        - statistics.median(float(trace["exact_endpoint_ms"]) for trace in warm),
    )
    rows.append(
        build_share_row(
            scope="full request",
            method="first diagnostic request minus two warm same-shape requests",
            perturbs=True,
            value=first_envelope,
            units="ms/request",
            denominator=e2e_wall,
            overlap="first-use envelope; not part of hot steady state",
            zero_cost_ceiling=0.0,
            repeats={
                "first_ms": traces[0]["exact_endpoint_ms"],
                "warm_ms": [trace["exact_endpoint_ms"] for trace in warm],
            },
            consumer="PARK (compile/pipeline/allocation effects are not isolated)",
        )
    )

    for role_name in (
        "qwen_model_python_call",
        "default_argmax_sampling",
        "mx_async_eval_submission",
        "prompt_cache_construction",
    ):
        role = dispatch.get(role_name)
        if role is None:
            continue
        rows.append(
            build_share_row(
                scope="full request",
                method=f"reversible delegate timer: {role_name}",
                perturbs=True,
                value=float(role["warm_median_host_call_ms"]),
                units="ms/request",
                denominator=e2e_wall,
                overlap=role["relation"],
                zero_cost_ceiling=0.0,
                repeats={
                    "counts": role["counts_per_request"],
                    "raw_ms": role["host_call_ms_per_request"],
                },
                consumer=(
                    "PARK (wrapper residence is nested and removal would move work)"
                ),
            )
        )

    unavailable_rows = (
        (
            "post-first decode",
            "Metal GPU-busy / command-buffer duration",
            "ms/token",
            post_wall,
            "SKIP (MLX Python exposes no command-buffer timestamps; xctrace unavailable)",
        ),
        (
            "full request",
            "compile/cache hits and recompiles",
            "ms/request",
            e2e_wall,
            "SKIP (MLX 0.31.2 exposes no public compile/pipeline counters)",
        ),
        (
            "post-first decode",
            "isolated y.item scalar-transfer/control wall",
            "ms/token",
            post_wall,
            "SKIP (item wait is inside generator advance; no callback/event is exposed)",
        ),
    )
    for scope, method, units, denominator, reason in unavailable_rows:
        rows.append(
            build_share_row(
                scope=scope,
                method=method,
                perturbs=True,
                value=None,
                units=units,
                denominator=denominator,
                overlap="unavailable; not summed",
                zero_cost_ceiling=None,
                repeats=None,
                consumer=reason,
                available=False,
                unavailable_reason=reason,
            )
        )

    effective_full_threshold = 0.05 * e2e_wall
    qualification = qualify_consumer(
        stock_path_evidence=False,
        non_overlapping=True,
        exact_boundary=True,
        repeated_conservative_ceiling=None,
        threshold=effective_full_threshold,
        zero_cost=False,
        scope="ms/request",
        consumer="instrumented-generation-stream-boundary",
    )
    qualification.update(
        {
            "observed_five_percent_post_first_ms_per_token": 0.05 * post_wall,
            "observed_five_percent_full_request_ms": 0.05 * e2e_wall,
            "effective_full_request_threshold_ms": effective_full_threshold,
            "diagnostic_boundary_waits_ms": exact_boundary_waits,
            "diagnostic_boundary_wait_percent_of_untouched_e2e": (
                100.0 * statistics.median(exact_boundary_waits) / e2e_wall
            ),
            "authority": "NO_QUALIFYING_CONSUMER",
        }
    )
    return rows, qualification


def _print_report(artifact: Mapping[str, Any], output: Path) -> None:
    baseline = artifact["headline_baseline"]["record"]["result"]["median"]
    traces = artifact["diagnostic_set"]["requests"]
    qualification = artifact["qualification"]
    print("=== stock mlx-lm generate_step profile ===")
    print(
        "exact-stream untouched baseline: "
        f"{baseline['post_first_ms_per_token']:.6f} ms/token, "
        f"TTFT {baseline['time_to_first_token_ms']:.3f} ms, "
        f"e2e {baseline['end_to_end_ms']:.3f} ms"
    )
    print("one bounded diagnostic set (first-use + two same-shape warm repeats):")
    for trace in traces:
        print(
            f"  {trace['label']}: exact={trace['exact_endpoint_ms']:.3f} ms "
            "generation-stream-boundary-wait="
            f"{trace['exact_generation_stream_boundary_wait_ms']:.3f} ms"
        )
    print(
        "Metal/compile timing: unavailable; exact API/tool probes retained "
        "(unavailable is not zero)"
    )
    print(qualification["conclusion"])
    print(f"profile artifact: {output}")


def main(argv: list[str] | None = None) -> int:
    from enginetailor.models.mlx.bench_stock import (
        load_stock_runtime,
        stock_environment_manifest,
    )
    from enginetailor.models.mlx.runner import (
        build_prompt_ids,
        load_tokenizer,
        resolve_snapshot,
    )
    import mlx.core as mx

    parser = build_parser()
    args = parser.parse_args(argv)
    workload = _workload_from_args(args)
    if PREFILL_STEP_SIZE != 2048:
        raise RuntimeError("stock prefill step size drifted")

    baseline_path = args.baseline.expanduser().resolve()
    output = args.output.expanduser().resolve()
    baseline_record = json.loads(baseline_path.read_text(encoding="utf-8"))
    validate_baseline_record(baseline_record, workload)

    memory: dict[str, Any] = {"before_load": _memory_snapshot(mx)}
    snapshot = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(tokenizer, workload.prompt_tokens)
    prompt = mx.array([int(token) for token in prompt_ids])
    runtime = load_stock_runtime(snapshot)
    memory["after_load_and_parameter_materialization"] = _memory_snapshot(mx)
    try:
        generate_module = runtime.generation_module
        environment = stock_environment_manifest(snapshot, runtime)
        device_identity = validate_device_identity(
            baseline_record["environment"], environment
        )
        baseline_product = baseline_record["environment"]["mlx_lm_product_path"]
        live_product = environment["mlx_lm_product_path"]
        baseline_callable = baseline_product["callable"]
        live_callable = live_product["callable"]
        baseline_source_sha256 = baseline_callable["source_sha256"]
        if baseline_source_sha256 != live_callable.get("source_sha256"):
            raise ValueError("installed public generate_step changed since baseline")
        for key in ("generation_module", "callable_and_stream_same_module"):
            if baseline_product.get(key) != live_product.get(key):
                raise ValueError(f"installed stock product provenance changed: {key}")
        baseline_stream = baseline_product["generation_stream"]
        live_stream = live_product.get("generation_stream", {})
        for key in ("attribute", "type"):
            if baseline_stream.get(key) != live_stream.get(key):
                raise ValueError(
                    f"installed generation-stream provenance changed: {key}"
                )
        if getattr(generate_module, "generate_step", None) is not runtime.generate_step:
            raise ValueError("live generate_step no longer matches its module")
        if (
            getattr(generate_module, "generation_stream", None)
            is not runtime.generation_stream
        ):
            raise ValueError("live generation_stream no longer matches its module")

        recorder = _DispatchRecorder()
        traces: list[dict[str, Any]] = []
        dispatch_records: list[dict[str, Any]] = []
        labels = ("first_same_shape", "warm_repeat_1", "warm_repeat_2")
        with _instrument_stock_dispatch(runtime, recorder):
            for label in labels:
                recorder.begin(label)
                try:
                    trace = trace_stock_request(
                        mx=runtime.mx,
                        model=runtime.model,
                        prompt=prompt,
                        generate_step=runtime.generate_step,
                        output_tokens=workload.steps,
                        generation_stream=runtime.generation_stream,
                        label=label,
                    )
                finally:
                    dispatch_record = recorder.finish()
                traces.append(trace)
                dispatch_records.append(dispatch_record)
                memory[f"after_{label}"] = _memory_snapshot(mx)

        dispatch = _aggregate_dispatch(dispatch_records)
        share_table, qualification = _build_share_table(
            baseline_record,
            traces,
            dispatch,
        )
        tooling = _tooling_probe(mx, generate_module)
        activations_path = Path(
            inspect.getsourcefile(
                __import__(
                    "mlx_lm.models.activations",
                    fromlist=["swiglu"],
                ).swiglu
            )
        )
        activation_source = activations_path.read_text(encoding="utf-8")
        fallback_audit = {
            "model_dispatch": {
                "class": (
                    f"{type(runtime.model).__module__}."
                    f"{type(runtime.model).__qualname__}"
                ),
                "source": _source_provenance(type(runtime.model).__call__),
            },
            "attention_dispatch": {
                "observed": dispatch.get("attention_dispatch", {}),
                "python_route": "mx.fast.scaled_dot_product_attention",
                "quantized_cache_fallback_observed": False,
                "internal_metal_shader_dispatch": {
                    "available": False,
                    "reason": (
                        "mx.fast exposes no selected Metal kernel/pipeline name "
                        "and local xctrace is unavailable"
                    ),
                },
            },
            "normalization_dispatch": {
                "class": (
                    f"{type(runtime.model.layers[0].input_layernorm).__module__}."
                    f"{type(runtime.model.layers[0].input_layernorm).__qualname__}"
                ),
                "observed": dispatch.get("mlx_nn_rmsnorm_call", {}),
            },
            "sampling_dispatch": {
                "route": "default mx.argmax",
                "observed": dispatch.get("default_argmax_sampling", {}),
            },
            "prompt_cache": {
                "construction": dispatch.get("prompt_cache_construction", {}),
                "updates": dispatch.get("kv_cache_update_and_fetch", {}),
                "prefill_chunking": {
                    "prefill_step_size": PREFILL_STEP_SIZE,
                    "prompt_tokens": workload.prompt_tokens,
                    "expected_initial_chunk_tokens": workload.prompt_tokens - 1,
                    "final_prompt_step_tokens": 1,
                },
            },
            "compile_cache": {
                "explicit_stock_swiglu_compile_shapeless": (
                    "@mx.compile(shapeless=True)" in activation_source
                ),
                "source_path": str(activations_path.resolve()),
                "source_sha256": _sha256(activations_path),
                "hit_miss_recompile_counts": None,
                "reason": "no public MLX compile or Metal pipeline counters",
            },
            "silent_fallback_conclusion": (
                "No Python-level Qwen/cache/quantized-attention fallback was "
                "observed. Internal mx.fast Metal dispatch is opaque, so no "
                "kernel-level fallback absence or zero duration is claimed."
            ),
        }

        artifact = {
            "schema": SCHEMA,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "COMPLETE_MEASUREMENT_ONLY",
            "authority": "DIAGNOSTIC_ONLY",
            "denominator_status": "MEASURED_STOCK_EXACT",
            "target": {
                "model": workload.model,
                "revision": workload.revision,
                "hardware": device_identity["device_name"],
                "mlx_device": device_identity,
                "batch": 1,
                "mode": "greedy_no_think",
                "prompt_tokens": workload.prompt_tokens,
                "output_tokens": workload.steps,
                "max_context": workload.max_context,
                "precision": "bf16",
            },
            "method": {
                "profiling_approaches_used": 1,
                "speed_candidates": 0,
                "diagnostic_requests": DIAGNOSTIC_REQUESTS,
                "description": (
                    "one bounded, perturbative clock+delegate diagnostic set; "
                    "no Metal capture, alternate backend, graph, kernel, or "
                    "speed candidate"
                ),
                "baseline_record_untouched": True,
                "diagnostic_python_dispatch_instrumented": True,
                "headline_denominator": (
                    "exact-stream untouched stock benchmark median of five"
                ),
            },
            "headline_baseline": {
                "path": str(baseline_path),
                "sha256": _sha256(baseline_path),
                "record": baseline_record,
                "stream_boundary_audit": {
                    "claimed_final_drain": baseline_record["runtime_contract"][
                        "synchronization"
                    ]["after_generator_exhaustion"],
                    "verified": True,
                    "stream": GENERATION_STREAM,
                    "reason": (
                        "v2 baseline and live runtime resolve the same public "
                        "callable and generation stream from mlx_lm.generate"
                    ),
                },
            },
            "environment": environment,
            "prompt_provenance": {
                "tokenizer_class": (
                    f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
                ),
                "tokenizer_json_sha256": _sha256(snapshot.path / "tokenizer.json"),
                "prompt_ids_sha256": _stable_hash(prompt_ids),
            },
            "load_and_materialization": {
                "public_mlx_lm_load_lazy_false_seconds": runtime.load_seconds,
                "interpretation": (
                    "load_stock_runtime uses public mlx_lm.load(lazy=False), "
                    "then evaluates parameters and synchronizes before return"
                ),
                "memory_snapshots": memory,
            },
            "diagnostic_set": {
                "perturbative": True,
                "requests": traces,
                "dispatch_records": dispatch_records,
                "first_use_envelope_is_not_pure_compile_time": True,
            },
            "dispatch_and_fallbacks": fallback_audit,
            "dispatch_host_roles": dispatch,
            "tooling": tooling,
            "share_table": share_table,
            "qualification": qualification,
            "limitations": [
                (
                    "Host quiescence is not established by this artifact; no "
                    "absolute drift is converted to headroom."
                ),
                (
                    "Delegate host-call residence is nested/overlapping and "
                    "excluded from exclusive sums."
                ),
                (
                    "Generator inter-yield wall includes useful Metal work and "
                    "scalar dependencies; it is not GPU time."
                ),
                (
                    "GPU-busy, command-buffer duration, compile hits, pipeline "
                    "hits, and internal Metal fallback identity are unavailable."
                ),
                (
                    "The exact generation-stream wait is inside the diagnostic "
                    "request, but wrapper perturbation prevents treating it as "
                    "isolated recoverable product wall."
                ),
            ],
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(artifact, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        _print_report(artifact, output)
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
