"""Owner-frozen same-process A/B benchmark for the MLX product path.

Arm A is the target's explicitly selected accepted variant (the historical
default remains the CLI default). Arm B must be one pre-registered external
candidate. Both models are loaded
in one process, then driven serially through the same public
``mlx_lm.generate.generate_step`` callable and exact generation stream.

This is performance evidence only. Teacher-forced agreement, Paris, batch and
prefix regressions, and the negative control remain the independent
``enginetailor.models.mlx.gate`` authority.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Callable, Mapping, Sequence

from enginetailor.models.mlx.bench_product import (
    CandidateProductRuntime,
    candidate_environment_manifest,
    load_candidate_runtime,
)
from enginetailor.models.mlx.bench_stock import (
    ENTRYPOINT,
    GENERATION_STREAM,
    PREFILL_STEP_SIZE,
    StockGenerationSample,
    run_stock_generation_sample,
)
from enginetailor.models.mlx.runner import (
    DEFAULT_MAX_CONTEXT,
    DEFAULT_MLX_VARIANT,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_TOKENS,
    DEFAULT_REVISION,
    DEFAULT_STEPS,
    EXTERNAL_MLX_CANDIDATE_MODULES,
    MlxWorkload,
    Snapshot,
    build_prompt_ids,
    load_tokenizer,
    package_versions,
    resolve_snapshot,
)

SCHEMA = "enginetailor.mlx_lm_product_ab_benchmark.v2"
STATUS = "MEASURED_PRODUCT_AB_EXACT"
ACCEPTED_ARM = "A"
CANDIDATE_ARM = "B"
WARMUP_ORDER = "ABBA"
BLOCKS = 6
WARMUP_PER_ARM = 2
SAMPLES_PER_ARM = 12
ACCEPTED_VARIANTS = frozenset({"public", DEFAULT_MLX_VARIANT})
BLOCK_ORDERS = tuple(
    "ABBA" if block_index % 2 == 0 else "BAAB"
    for block_index in range(BLOCKS)
)


@dataclass(frozen=True)
class RuntimePair:
    """Two isolated runner/model instances sharing public generation symbols."""

    accepted: CandidateProductRuntime
    candidate: CandidateProductRuntime
    candidate_variant: str

    def runtime_for(self, arm: str) -> CandidateProductRuntime:
        if arm == ACCEPTED_ARM:
            return self.accepted
        if arm == CANDIDATE_ARM:
            return self.candidate
        raise ValueError(f"unknown A/B arm {arm!r}")


@dataclass(frozen=True)
class OrderedSample:
    """One measured request and its exact position in the block schedule."""

    block_index: int
    position: int
    order: str
    arm: str
    sample: StockGenerationSample

    def validate(self, output_tokens: int) -> "OrderedSample":
        if self.block_index < 0 or self.block_index >= BLOCKS:
            raise ValueError("A/B sample block index is out of range")
        expected_order = BLOCK_ORDERS[self.block_index]
        if self.order != expected_order:
            raise ValueError("A/B sample block order drifted")
        if self.position < 0 or self.position >= len(self.order):
            raise ValueError("A/B sample position is out of range")
        if self.arm != self.order[self.position]:
            raise ValueError("A/B sample arm does not match its schedule position")
        self.sample.validate(output_tokens)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "position": self.position,
            "order": self.order,
            "arm": self.arm,
            **self.sample.to_dict(),
        }


def _sample_medians(samples: Sequence[StockGenerationSample]) -> dict[str, float]:
    if not samples:
        raise ValueError("cannot summarize an empty sample set")
    post_first = float(
        statistics.median(sample.post_first_ms_per_token for sample in samples)
    )
    return {
        "time_to_first_token_ms": float(
            statistics.median(sample.time_to_first_token_ms for sample in samples)
        ),
        "post_first_ms_per_token": post_first,
        "post_first_tokens_per_second": 1000.0 / post_first,
        "end_to_end_ms": float(
            statistics.median(sample.end_to_end_ms for sample in samples)
        ),
        "end_to_end_tokens_per_second": float(
            statistics.median(
                sample.end_to_end_tokens_per_second for sample in samples
            )
        ),
    }


@dataclass(frozen=True)
class ProductABResult:
    """Six balanced four-request blocks; twelve exact samples per arm."""

    samples: tuple[OrderedSample, ...]
    warmup_order: str = WARMUP_ORDER
    block_orders: tuple[str, ...] = BLOCK_ORDERS

    def validate(self, output_tokens: int) -> "ProductABResult":
        if self.warmup_order != WARMUP_ORDER:
            raise ValueError("A/B warmup order drifted")
        if self.block_orders != BLOCK_ORDERS:
            raise ValueError("A/B formal block schedule drifted")
        if self.warmup_order.count(ACCEPTED_ARM) != WARMUP_PER_ARM:
            raise ValueError("A/B accepted warmup count drifted")
        if self.warmup_order.count(CANDIDATE_ARM) != WARMUP_PER_ARM:
            raise ValueError("A/B candidate warmup count drifted")
        if len(self.samples) != BLOCKS * 4:
            raise ValueError("A/B result must retain all twenty-four formal samples")

        observed_positions: set[tuple[int, int]] = set()
        for ordered in self.samples:
            ordered.validate(output_tokens)
            position = (ordered.block_index, ordered.position)
            if position in observed_positions:
                raise ValueError("A/B sample position was recorded twice")
            observed_positions.add(position)

        for block_index, order in enumerate(BLOCK_ORDERS):
            block = [
                sample
                for sample in self.samples
                if sample.block_index == block_index
            ]
            if len(block) != len(order):
                raise ValueError(f"A/B block {block_index} is incomplete")
            if "".join(sample.arm for sample in sorted(
                block, key=lambda sample: sample.position
            )) != order:
                raise ValueError(f"A/B block {block_index} order drifted")

        for arm in (ACCEPTED_ARM, CANDIDATE_ARM):
            if len(self.arm_samples(arm)) != SAMPLES_PER_ARM:
                raise ValueError(f"A/B arm {arm} must retain twelve raw samples")
        return self

    def arm_samples(self, arm: str) -> tuple[StockGenerationSample, ...]:
        if arm not in (ACCEPTED_ARM, CANDIDATE_ARM):
            raise ValueError(f"unknown A/B arm {arm!r}")
        return tuple(
            ordered.sample for ordered in self.samples if ordered.arm == arm
        )

    def _arm_record(self, arm: str) -> dict[str, Any]:
        ordered = [sample for sample in self.samples if sample.arm == arm]
        raw_samples = [sample.to_dict() for sample in ordered]
        return {
            "samples": len(raw_samples),
            "raw_samples": raw_samples,
            "median": _sample_medians([sample.sample for sample in ordered]),
        }

    def _block_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for block_index, order in enumerate(self.block_orders):
            block = [
                sample
                for sample in self.samples
                if sample.block_index == block_index
            ]
            accepted = [
                sample.sample for sample in block if sample.arm == ACCEPTED_ARM
            ]
            candidate = [
                sample.sample for sample in block if sample.arm == CANDIDATE_ARM
            ]
            accepted_medians = _sample_medians(accepted)
            candidate_medians = _sample_medians(candidate)
            accepted_headline = accepted_medians["post_first_ms_per_token"]
            candidate_headline = candidate_medians["post_first_ms_per_token"]
            records.append(
                {
                    "block_index": block_index,
                    "order": order,
                    "arm_medians": {
                        ACCEPTED_ARM: accepted_medians,
                        CANDIDATE_ARM: candidate_medians,
                    },
                    "comparison": {
                        "metric": "post_first_ms_per_token",
                        "candidate_over_accepted_ratio": (
                            candidate_headline / accepted_headline
                        ),
                        "candidate_minus_accepted_ms_per_token": (
                            candidate_headline - accepted_headline
                        ),
                    },
                }
            )
        return records

    def to_dict(self) -> dict[str, Any]:
        accepted = self._arm_record(ACCEPTED_ARM)
        candidate = self._arm_record(CANDIDATE_ARM)
        accepted_headline = accepted["median"]["post_first_ms_per_token"]
        candidate_headline = candidate["median"]["post_first_ms_per_token"]
        ratio = candidate_headline / accepted_headline
        return {
            "warmup_order": self.warmup_order,
            "warmup_per_arm": WARMUP_PER_ARM,
            "blocks": BLOCKS,
            "block_orders": list(self.block_orders),
            "samples_per_arm": SAMPLES_PER_ARM,
            "raw_sequence": [sample.to_dict() for sample in self.samples],
            "arms": {
                ACCEPTED_ARM: accepted,
                CANDIDATE_ARM: candidate,
            },
            "block_results": self._block_records(),
            "comparison": {
                "metric": "median_post_first_ms_per_token",
                "direction": "lower",
                "candidate_over_accepted_ratio": ratio,
                "candidate_minus_accepted_ms_per_token": (
                    candidate_headline - accepted_headline
                ),
                "candidate_speedup_percent": (1.0 - ratio) * 100.0,
            },
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed same-process accepted-vs-external MLX product A/B blocks."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument(
        "--accepted-variant",
        choices=tuple(sorted(ACCEPTED_VARIANTS)),
        default=DEFAULT_MLX_VARIANT,
        help="target-qualified accepted implementation for arm A",
    )
    parser.add_argument(
        "--candidate-variant",
        required=True,
        choices=tuple(sorted(EXTERNAL_MLX_CANDIDATE_MODULES)),
        help="one Owner-pre-registered external candidate for arm B",
    )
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


def validate_runtime_pair(pair: RuntimePair) -> RuntimePair:
    """Fail closed unless both arms are isolated and share public generation."""

    if pair.candidate_variant not in EXTERNAL_MLX_CANDIDATE_MODULES:
        raise ValueError("arm B must be one pre-registered external candidate")
    if pair.accepted.variant not in ACCEPTED_VARIANTS:
        raise RuntimeError("arm A is not a registered accepted variant")
    if pair.candidate.variant != pair.candidate_variant:
        raise RuntimeError("arm B runtime variant does not match its registration")
    if pair.accepted.runner is pair.candidate.runner:
        raise RuntimeError("A/B arms must own distinct MlxRunner instances")
    if pair.accepted.model is pair.candidate.model:
        raise RuntimeError("A/B arms must own distinct model instances")
    if pair.accepted.model is not pair.accepted.runner.model:
        raise RuntimeError("arm A model is not its runner model")
    if pair.candidate.model is not pair.candidate.runner.model:
        raise RuntimeError("arm B model is not its runner model")
    if pair.accepted.mx is not pair.candidate.mx:
        raise RuntimeError("A/B arms must use the same mlx.core runtime")
    if pair.accepted.generation_module is not pair.candidate.generation_module:
        raise RuntimeError("A/B arms must share one public generation module")
    if pair.accepted.generate_step is not pair.candidate.generate_step:
        raise RuntimeError("A/B arms must share one public generate_step callable")
    if pair.accepted.generation_stream is not pair.candidate.generation_stream:
        raise RuntimeError("A/B arms must share one exact generation stream")

    module = pair.accepted.generation_module
    if getattr(module, "__name__", None) != "mlx_lm.generate":
        raise RuntimeError("A/B generation module is not mlx_lm.generate")
    if getattr(module, "generate_step", None) is not pair.accepted.generate_step:
        raise RuntimeError("A/B generate_step module identity drifted")
    if (
        getattr(module, "generation_stream", None)
        is not pair.accepted.generation_stream
    ):
        raise RuntimeError("A/B generation_stream module identity drifted")

    if pair.accepted.runner.external_candidate_provenance is not None:
        raise RuntimeError("arm A unexpectedly installed an external candidate")
    external = pair.candidate.runner.external_candidate_provenance
    expected_module = EXTERNAL_MLX_CANDIDATE_MODULES[pair.candidate_variant]
    if not isinstance(external, Mapping):
        raise RuntimeError("arm B lacks validated external runtime provenance")
    if (
        external.get("protocol_validated") is not True
        or external.get("module") != expected_module
        or external.get("candidate_variant_declared") != pair.candidate_variant
    ):
        raise RuntimeError("arm B external runtime provenance mismatch")
    return pair


def _close_loaded(runtimes: Sequence[CandidateProductRuntime]) -> None:
    errors: list[str] = []
    for runtime in reversed(runtimes):
        try:
            runtime.close()
        except Exception as exc:
            errors.append(
                f"{runtime.variant}: {type(exc).__name__}: {exc}"
            )
    if errors:
        raise RuntimeError("A/B runtime close failed: " + "; ".join(errors))


def load_runtime_pair(
    snapshot: Snapshot,
    *,
    accepted_variant: str = DEFAULT_MLX_VARIANT,
    candidate_variant: str,
    runtime_loader: Callable[..., CandidateProductRuntime] = (
        load_candidate_runtime
    ),
) -> RuntimePair:
    """Load A then B, closing every prior runtime on any failure."""

    if candidate_variant not in EXTERNAL_MLX_CANDIDATE_MODULES:
        raise ValueError("arm B must be one pre-registered external candidate")
    if accepted_variant not in ACCEPTED_VARIANTS:
        raise ValueError("arm A is not a registered accepted variant")
    accepted = runtime_loader(snapshot, variant=accepted_variant)
    loaded = [accepted]
    try:
        try:
            candidate = runtime_loader(snapshot, variant=candidate_variant)
        except ModuleNotFoundError as exc:
            module = EXTERNAL_MLX_CANDIDATE_MODULES[candidate_variant]
            if exc.name not in (None, module):
                raise
            raise RuntimeError(
                f"pre-registered external candidate module {module!r} "
                f"for {candidate_variant!r} is unavailable"
            ) from exc
        loaded.append(candidate)
        pair = RuntimePair(
            accepted=accepted,
            candidate=candidate,
            candidate_variant=candidate_variant,
        )
        return validate_runtime_pair(pair)
    except BaseException:
        _close_loaded(loaded)
        raise


def close_runtime_pair(pair: RuntimePair) -> None:
    """Drain and close candidate then accepted, even if one close fails."""

    _close_loaded((pair.accepted, pair.candidate))


def benchmark_product_ab(
    pair: RuntimePair,
    prompt_ids: Sequence[int],
    workload: MlxWorkload,
    *,
    sample_runner: Callable[..., StockGenerationSample] = (
        run_stock_generation_sample
    ),
) -> ProductABResult:
    """Run two warmups per arm, then six balanced ABBA/BAAB blocks."""

    validate_runtime_pair(pair)
    workload.validate()
    if len(prompt_ids) != workload.prompt_tokens:
        raise ValueError(
            f"prompt has {len(prompt_ids)} tokens, expected {workload.prompt_tokens}"
        )
    prompt = pair.accepted.mx.array([int(token) for token in prompt_ids])

    def run_arm(arm: str) -> StockGenerationSample:
        runtime = pair.runtime_for(arm)
        return sample_runner(
            mx=runtime.mx,
            model=runtime.model,
            prompt=prompt,
            generate_step=runtime.generate_step,
            generation_stream=runtime.generation_stream,
            output_tokens=workload.steps,
        ).validate(workload.steps)

    for arm in WARMUP_ORDER:
        run_arm(arm)

    pair.accepted.reset_peak_memory()
    pair.candidate.reset_peak_memory()
    samples: list[OrderedSample] = []
    for block_index, order in enumerate(BLOCK_ORDERS):
        for position, arm in enumerate(order):
            samples.append(
                OrderedSample(
                    block_index=block_index,
                    position=position,
                    order=order,
                    arm=arm,
                    sample=run_arm(arm),
                )
            )
    return ProductABResult(samples=tuple(samples)).validate(workload.steps)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def pair_environment_manifest(
    snapshot: Snapshot,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    pair: RuntimePair,
) -> dict[str, Any]:
    """Record shared and per-arm provenance before any measured request."""

    validate_runtime_pair(pair)
    accepted = candidate_environment_manifest(snapshot, pair.accepted)
    candidate = candidate_environment_manifest(snapshot, pair.candidate)
    if accepted.get("packages") != candidate.get("packages"):
        raise RuntimeError("A/B package manifests differ in one process")
    accepted_path = accepted.get("mlx_lm_candidate_product_path")
    candidate_path = candidate.get("mlx_lm_candidate_product_path")
    if not isinstance(accepted_path, Mapping):
        raise RuntimeError("arm A product-path manifest is missing")
    if not isinstance(candidate_path, Mapping):
        raise RuntimeError("arm B product-path manifest is missing")
    external_runtime = candidate_path.get("external_candidate_runtime")
    if (
        not isinstance(external_runtime, Mapping)
        or external_runtime.get("protocol_validated") is not True
    ):
        raise RuntimeError("arm B validated runtime provenance is missing")

    tokenizer_json = snapshot.path / "tokenizer.json"
    if not tokenizer_json.is_file():
        raise RuntimeError("tokenizer.json is required for A/B provenance")
    benchmark_source = Path(__file__).resolve()
    return {
        "source": {
            "benchmark_path": str(benchmark_source),
            "benchmark_sha256": _sha256(benchmark_source),
        },
        "packages": package_versions(),
        "model": {
            "repo": snapshot.repo,
            "requested_revision": snapshot.requested_revision,
            "revision": snapshot.revision,
            "path": str(snapshot.path),
            "manifest_sha256": snapshot.manifest_sha256,
            "manifest_file_count": snapshot.manifest_file_count,
            "identity_policy": snapshot.identity_policy,
            "safetensors_weight_dtypes": {
                dtype: {"tensor_count": count, "element_count": elements}
                for dtype, count, elements in snapshot.weight_dtypes
            },
        },
        "tokenizer": {
            "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
            "tokenizer_json_sha256": _sha256(tokenizer_json),
            "prompt_ids_sha256": _stable_hash([int(token) for token in prompt_ids]),
        },
        "public_generation": {
            "entrypoint": ENTRYPOINT,
            "callable": accepted_path.get("callable"),
            "generation_module": accepted_path.get("generation_module"),
            "generation_stream": accepted_path.get("generation_stream"),
            "callable_same_object_between_arms": (
                pair.accepted.generate_step is pair.candidate.generate_step
            ),
            "stream_same_object_between_arms": (
                pair.accepted.generation_stream
                is pair.candidate.generation_stream
            ),
        },
        "runtime_validation": {
            "accepted_variant": pair.accepted.variant,
            "candidate_variant": pair.candidate.variant,
            "distinct_runners": pair.accepted.runner is not pair.candidate.runner,
            "distinct_models": pair.accepted.model is not pair.candidate.model,
            "shared_mx_runtime": pair.accepted.mx is pair.candidate.mx,
            "external_candidate_protocol_validated": True,
        },
        "arms": {
            ACCEPTED_ARM: accepted,
            CANDIDATE_ARM: candidate,
        },
    }


def build_machine_record(
    *,
    workload: MlxWorkload,
    accepted_variant: str = DEFAULT_MLX_VARIANT,
    candidate_variant: str,
    result: ProductABResult,
    environment: Mapping[str, Any],
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build a fail-closed paired product record without importing MLX."""

    result.validate(workload.steps)
    if candidate_variant not in EXTERNAL_MLX_CANDIDATE_MODULES:
        raise ValueError("record candidate is not a pre-registered external variant")
    if accepted_variant not in ACCEPTED_VARIANTS:
        raise ValueError("record arm A is not a registered accepted variant")
    validation = environment.get("runtime_validation")
    if not isinstance(validation, Mapping):
        raise ValueError("A/B runtime validation provenance is missing")
    required_true = (
        "distinct_runners",
        "distinct_models",
        "shared_mx_runtime",
        "external_candidate_protocol_validated",
    )
    if any(validation.get(key) is not True for key in required_true):
        raise ValueError("A/B runtime validation provenance is not closed")
    if (
        validation.get("accepted_variant") != accepted_variant
        or validation.get("candidate_variant") != candidate_variant
    ):
        raise ValueError("A/B runtime variants do not match the record")
    public_generation = environment.get("public_generation")
    if not isinstance(public_generation, Mapping):
        raise ValueError("A/B shared public-generation provenance is missing")
    if (
        public_generation.get("callable_same_object_between_arms") is not True
        or public_generation.get("stream_same_object_between_arms") is not True
    ):
        raise ValueError("A/B callable/stream identity provenance is not closed")
    arm_environments = environment.get("arms")
    if not isinstance(arm_environments, Mapping):
        raise ValueError("A/B per-arm provenance is missing")
    accepted_environment = arm_environments.get(ACCEPTED_ARM)
    candidate_environment = arm_environments.get(CANDIDATE_ARM)
    if not isinstance(accepted_environment, Mapping) or not isinstance(
        candidate_environment, Mapping
    ):
        raise ValueError("A/B per-arm product provenance is missing")
    accepted_path = accepted_environment.get("mlx_lm_candidate_product_path")
    candidate_path = candidate_environment.get("mlx_lm_candidate_product_path")
    if not isinstance(accepted_path, Mapping) or not isinstance(
        candidate_path, Mapping
    ):
        raise ValueError("A/B product-path provenance is missing")
    shared_model = environment.get("model")
    accepted_model = accepted_environment.get("model")
    candidate_model = candidate_environment.get("model")
    if (
        not isinstance(shared_model, Mapping)
        or not isinstance(accepted_model, Mapping)
        or not isinstance(candidate_model, Mapping)
    ):
        raise ValueError("A/B per-arm model provenance is missing")
    model_identity_keys = (
        "repo",
        "requested_revision",
        "revision",
        "path",
        "manifest_sha256",
        "manifest_file_count",
        "identity_policy",
    )
    shared_identity = {
        key: shared_model.get(key) for key in model_identity_keys
    }
    if any(value is None for value in shared_identity.values()):
        raise ValueError("A/B shared model identity is incomplete")
    for arm, model in (
        (ACCEPTED_ARM, accepted_model),
        (CANDIDATE_ARM, candidate_model),
    ):
        observed = {key: model.get(key) for key in model_identity_keys}
        if observed != shared_identity:
            raise ValueError(f"A/B arm {arm} snapshot/model identity mismatch")
    if accepted_path.get("variant") != accepted_variant:
        raise ValueError("arm A product-path provenance does not match the accepted variant")
    if (
        accepted_environment.get("external_candidate") is not None
        or accepted_path.get("external_candidate_runtime") is not None
    ):
        raise ValueError("arm A unexpectedly carries external provenance")
    if candidate_path.get("variant") != candidate_variant:
        raise ValueError("arm B product-path provenance variant drifted")
    external_runtime = candidate_path.get("external_candidate_runtime")
    expected_module = EXTERNAL_MLX_CANDIDATE_MODULES[candidate_variant]
    if not isinstance(external_runtime, Mapping):
        raise ValueError("arm B external runtime provenance is missing")
    source_sha256 = external_runtime.get("source_sha256")
    if (
        external_runtime.get("protocol_validated") is not True
        or external_runtime.get("module") != expected_module
        or external_runtime.get("candidate_variant_declared")
        != candidate_variant
        or not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_sha256)
    ):
        raise ValueError("arm B external runtime provenance is invalid")

    result_record = result.to_dict()
    return {
        "schema": SCHEMA,
        "created_at_utc": created_at_utc
        or datetime.now(timezone.utc).isoformat(),
        "status": STATUS,
        "authority": "PERFORMANCE_ONLY",
        "target": {
            "model": workload.model,
            "requested_revision": workload.revision,
            "revision": environment.get("model", {}).get(
                "revision", workload.revision
            ),
            "hardware": "Apple Metal",
            "batch": 1,
            "mode": "greedy_no_think",
            "prompt_tokens": workload.prompt_tokens,
            "output_tokens": workload.steps,
            "max_context": workload.max_context,
        },
        "arms": {
            ACCEPTED_ARM: {
                "role": "accepted",
                "variant": accepted_variant,
            },
            CANDIDATE_ARM: {
                "role": "external_candidate",
                "variant": candidate_variant,
                "module": EXTERNAL_MLX_CANDIDATE_MODULES[candidate_variant],
            },
        },
        "protocol": {
            "same_process": True,
            "execution": "serial",
            "warmup_order": WARMUP_ORDER,
            "warmup_per_arm": WARMUP_PER_ARM,
            "block_orders": list(BLOCK_ORDERS),
            "blocks": BLOCKS,
            "samples_per_arm": SAMPLES_PER_ARM,
            "entrypoint": ENTRYPOINT,
            "sampler": "generate_step default argmax",
            "prefill_step_size": PREFILL_STEP_SIZE,
            "prompt_cache": "fresh internal cache per request",
            "synchronization": {
                "stream": GENERATION_STREAM,
                "before_request": f"mx.synchronize({GENERATION_STREAM})",
                "inside_token_loop": "no harness eval or synchronize",
                "after_generator_exhaustion": (
                    f"mx.synchronize({GENERATION_STREAM}) to drain queued work"
                ),
            },
        },
        "metric": {
            "headline": "median_post_first_ms_per_token",
            "direction": "lower",
            "paired_block_ratio": "B/A",
            "paired_block_delta": "B-A ms/token",
        },
        "result": result_record,
        "environment": dict(environment),
        "correctness": {
            "authority": "enginetailor.models.mlx.gate",
            "verdict": "NOT_RUN_BY_THIS_BENCHMARK",
            "statement": (
                "performance evidence never replaces teacher-forced top-1, "
                "Paris, batch/prefix regressions, or the negative control"
            ),
        },
        "limitations": [
            (
                "This record is performance-only and cannot accept a candidate "
                "without an independent enginetailor.models.mlx.gate PASS."
            ),
            (
                "Both models coexist in one process, so unified-memory capacity "
                "pressure is part of this paired protocol."
            ),
            (
                "The exact-stream endpoint includes public asynchronous "
                "lookahead and no harness barrier is inserted in the token loop."
            ),
        ],
    }


def print_report(record: Mapping[str, Any]) -> None:
    result = record["result"]
    comparison = result["comparison"]
    print("=== MLX same-process product A/B benchmark ===")
    print(
        f"A={record['arms'][ACCEPTED_ARM]['variant']}, "
        f"B={record['arms'][CANDIDATE_ARM]['variant']}; "
        f"blocks={BLOCKS}, samples/arm={SAMPLES_PER_ARM}"
    )
    print("orders: " + ", ".join(result["block_orders"]))
    for arm in (ACCEPTED_ARM, CANDIDATE_ARM):
        median = result["arms"][arm]["median"]["post_first_ms_per_token"]
        print(f"arm {arm} median post-first: {median:.6f} ms/token")
    print(
        "B/A="
        f"{comparison['candidate_over_accepted_ratio']:.6f}, "
        "B-A="
        f"{comparison['candidate_minus_accepted_ms_per_token']:.6f} ms/token"
    )
    print("correctness: separate enginetailor.models.mlx.gate verdict required")
    print("BENCHMARK_JSON " + json.dumps(record, sort_keys=True, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    workload = workload_from_args(args)
    snapshot = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(tokenizer, workload.prompt_tokens)

    pair = load_runtime_pair(
        snapshot,
        accepted_variant=args.accepted_variant,
        candidate_variant=args.candidate_variant,
    )
    try:
        environment = pair_environment_manifest(
            snapshot,
            tokenizer,
            prompt_ids,
            pair,
        )
        result = benchmark_product_ab(pair, prompt_ids, workload)
    except BaseException:
        close_runtime_pair(pair)
        raise

    # Successful cleanup is part of the measurement contract. Do not build,
    # print, or write a MEASURED artifact while either model remains live.
    close_runtime_pair(pair)
    record = build_machine_record(
        workload=workload,
        accepted_variant=args.accepted_variant,
        candidate_variant=args.candidate_variant,
        result=result,
        environment=environment,
    )
    print_report(record)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
