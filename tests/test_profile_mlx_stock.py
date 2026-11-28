"""Weight-free contract tests for the stock ``mlx-lm`` path profiler."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from enginetailor.models.mlx.bench_stock import (
    ENTRYPOINT,
    EXPECTED_MLX_LM_VERSION,
    StockBenchmarkResult,
    StockGenerationSample,
    build_machine_record,
)
from enginetailor.models.mlx.runner import MlxWorkload
from enginetailor.models.mlx.profile_stock import (
    _build_share_table,
    _temporary_replacements,
    build_parser,
    build_share_row,
    qualify_consumer,
    strict_reconcile_exclusive,
    trace_stock_request,
    validate_baseline_record,
    validate_device_identity,
)


_NO_STREAM = object()


def test_profile_device_identity_uses_and_matches_live_baseline_device():
    device = {
        "device_name": "Apple M2", "memory_size": 17179869184,
        "architecture": "applegpu_g14g",
    }
    baseline = {"mlx_device": dict(device)}
    assert validate_device_identity(baseline, baseline) == device
    with pytest.raises(ValueError, match="differs"):
        validate_device_identity(
            baseline,
            {"mlx_device": {**device, "device_name": "Apple M1 Pro"}},
        )
    with pytest.raises(ValueError, match="required"):
        validate_device_identity(baseline, {})


class _FakeMx:
    def __init__(self, events: list[str]):
        self.events = events

    def synchronize(self, stream: object = _NO_STREAM) -> None:
        if stream is _NO_STREAM:
            self.events.append("sync_default")
        else:
            self.events.append("sync_generation")

    def eval(self, *_args: object, **_kwargs: object) -> None:
        self.events.append("eval")


def _sample(index: int) -> StockGenerationSample:
    ttft_ms = 100.0 + index
    post_first_ms = 1270.0 + 127.0 * index
    return StockGenerationSample(
        time_to_first_token_ms=ttft_ms,
        post_first_token_ms=post_first_ms,
        end_to_end_ms=ttft_ms + post_first_ms,
        output_tokens=128,
    )


def _baseline_record() -> tuple[dict[str, Any], MlxWorkload]:
    workload = MlxWorkload()
    result = StockBenchmarkResult(
        samples=tuple(_sample(index) for index in range(5)),
        warmup=2,
        peak_memory_bytes=1234,
    )
    environment = {
        "packages": {
            "mlx": "0.31.2",
            "mlx-lm": EXPECTED_MLX_LM_VERSION,
        },
        "model": {
            "repo": workload.model,
            "requested_revision": workload.revision,
            "revision": workload.revision,
            "manifest_algorithm": "sha256-v1",
            "manifest_sha256": "a" * 64,
            "manifest_file_count": 3,
            "identity_policy": "huggingface_commit_dirname+sha256-v1",
            "safetensors_weight_dtypes": {
                "BF16": {"tensor_count": 310, "element_count": 1000}
            },
            "runtime_weight_dtypes": {"bfloat16": 310},
        },
        "mlx_lm_product_path": {
            "stock_unmodified": True,
            "global_qwen_class_patch": False,
            "entrypoint": ENTRYPOINT,
            "expected_package_version": EXPECTED_MLX_LM_VERSION,
            "generation_module": "mlx_lm.generate",
            "callable": {
                "module": "mlx_lm.generate",
                "qualname": "generate_step",
                "signature": "(prompt, model, *, max_tokens=256)",
                "source_path": "/fake/site-packages/mlx_lm/generate.py",
                "source_sha256": "b" * 64,
            },
            "generation_stream": {
                "attribute": "mlx_lm.generate.generation_stream",
                "type": "fake.GenerationStream",
                "repr": "<generation-stream>",
            },
            "callable_and_stream_same_module": True,
            "load_seconds": 1.0,
        },
    }
    record = build_machine_record(
        workload=workload,
        result=result,
        environment=environment,
        created_at_utc="2026-07-24T00:00:00+00:00",
    )
    return record, workload


def test_cli_defaults_pin_stock_workload_without_any_variant_selector():
    args = build_parser().parse_args([])

    assert args.model == "Qwen/Qwen3-0.6B"
    assert args.prompt_tokens == 512
    assert args.steps == 128
    assert args.max_context == 2048
    assert not hasattr(args, "mlx_variant")
    assert not hasattr(args, "candidate_variant")


def test_baseline_validator_accepts_an_untampered_stock_record():
    record, workload = _baseline_record()

    assert validate_baseline_record(record, workload) is record


@pytest.mark.parametrize(
    "tamper",
    [
        lambda record: record.__setitem__(
            "schema", "enginetailor.mlx_lm_stock_generate_benchmark.v1"
        ),
        lambda record: record.__setitem__(
            "status", "MEASURED_STOCK_BASELINE"
        ),
        lambda record: record["target"].__setitem__("prompt_tokens", 511),
        lambda record: record["runtime_contract"].__setitem__(
            "entrypoint", "not.the.public.generate_step"
        ),
        lambda record: record["runtime_contract"]["synchronization"].__setitem__(
            "stream", "mlx.default_stream"
        ),
        lambda record: record["environment"]["mlx_lm_product_path"].__setitem__(
            "stock_unmodified", False
        ),
        lambda record: record["environment"]["mlx_lm_product_path"].__setitem__(
            "generation_module", "mlx_lm"
        ),
        lambda record: record["environment"]["mlx_lm_product_path"][
            "callable"
        ].__setitem__("source_sha256", None),
        lambda record: record["result"]["raw_samples"][0].__setitem__(
            "post_first_token_ms",
            record["result"]["raw_samples"][0]["post_first_token_ms"] + 1.0,
        ),
        lambda record: record["result"]["median"].__setitem__(
            "post_first_ms_per_token",
            record["result"]["median"]["post_first_ms_per_token"] + 1.0,
        ),
    ],
    ids=[
        "schema-v1",
        "legacy-status",
        "workload",
        "entrypoint",
        "default-stream",
        "stock-path-claim",
        "module-identity",
        "source-hash",
        "raw-phase-algebra",
        "derived-median",
    ],
)
def test_baseline_validator_rejects_contract_or_result_tampering(tamper):
    record, workload = _baseline_record()
    tampered = deepcopy(record)
    tamper(tampered)

    with pytest.raises(
        ValueError,
        match="baseline|exact|stock|median|target|stream|source|algebra|provenance",
    ):
        validate_baseline_record(tampered, workload)


def test_strict_reconciliation_retains_raw_roles_and_adds_remainder():
    reconciled = strict_reconcile_exclusive(
        {
            "python_generator_control_ms": 2.0,
            "exact_stream_boundary_wait_ms": 3.0,
        },
        10.0,
    )

    assert reconciled["wall_ms"] == pytest.approx(10.0)
    assert reconciled["roles"] == {
        "python_generator_control_ms": pytest.approx(2.0),
        "exact_stream_boundary_wait_ms": pytest.approx(3.0),
    }
    assert reconciled["exclusive_sum_ms"] == pytest.approx(5.0)
    assert reconciled["unattributed_ms"] == pytest.approx(5.0)
    assert reconciled["share_sum"] == pytest.approx(1.0)


def test_strict_reconciliation_rejects_overlap_instead_of_normalizing_it():
    with pytest.raises(ValueError, match="exceed|overlap|exclusive"):
        strict_reconcile_exclusive(
            {
                "nested_generator_wall_ms": 8.0,
                "nested_sync_wall_ms": 4.0,
            },
            10.0,
        )


def test_trace_matches_exact_stream_boundaries_without_default_stream_wait():
    events: list[str] = []
    mx = _FakeMx(events)
    generation_stream = object()
    clock_values = iter(10.0 + 0.05 * index for index in range(13))

    def clock() -> float:
        events.append("clock")
        return next(clock_values)

    def generate_step(
        prompt: object,
        model: object,
        *,
        max_tokens: int,
        prefill_step_size: int,
    ):
        assert prompt == "prompt"
        assert model == "model"
        assert max_tokens == 3
        assert prefill_step_size == 2048
        events.append("generator_start")
        for token in range(max_tokens):
            events.append(f"yield_{token}")
            yield token, object()
        events.append("generator_exhausted")

    trace = trace_stock_request(
        mx=mx,
        model="model",
        prompt="prompt",
        generate_step=generate_step,
        output_tokens=3,
        generation_stream=generation_stream,
        clock=clock,
    )

    assert events == [
        "clock",
        "sync_generation",
        "clock",
        "clock",
        "clock",
        "generator_start",
        "yield_0",
        "clock",
        "clock",
        "yield_1",
        "clock",
        "clock",
        "yield_2",
        "clock",
        "clock",
        "generator_exhausted",
        "clock",
        "clock",
        "sync_generation",
        "clock",
    ]
    assert "eval" not in events
    assert "sync_default" not in events
    assert trace["output_tokens"] == 3
    assert trace["ttft_ms"] == pytest.approx(100.0)
    assert trace["post_first_to_exhaustion_ms"] == pytest.approx(300.0)
    assert trace["exact_generation_stream_boundary_wait_ms"] == pytest.approx(50.0)
    assert trace["exact_endpoint_ms"] == pytest.approx(500.0)
    assert trace["exact_post_first_ms_per_token"] == pytest.approx(200.0)
    assert trace["reconciliation"]["exclusive_sum_ms"] == pytest.approx(450.0)
    assert trace["reconciliation"]["unattributed_ms"] == pytest.approx(50.0)
    assert trace["reconciliation"]["wall_ms"] == pytest.approx(500.0)
    assert trace["method"]["authoritative_endpoint"].endswith(
        "generation_stream)"
    )


def test_share_table_keeps_perturbative_wait_out_of_recoverable_headroom():
    baseline, _workload = _baseline_record()
    traces = [
        {
            "exact_endpoint_ms": 1500.0 + index * 10.0,
            "exact_post_first_ms_per_token": 10.0 + index * 0.1,
            "exact_generation_stream_boundary_wait_ms": 8.0 + index,
        }
        for index in range(3)
    ]

    rows, qualification = _build_share_table(baseline, traces, {})

    boundary = next(
        row
        for row in rows
        if "exact public generation_stream wait" in row["method"]
    )
    assert boundary["perturbative"] is True
    assert boundary["denominator"] == pytest.approx(
        baseline["result"]["median"]["end_to_end_ms"]
    )
    assert boundary["zero_cost_ceiling"] is None
    assert qualification["qualified"] is False
    assert qualification["conclusion"] == "NO_QUALIFYING_CONSUMER"
    assert qualification["authority"] == "NO_QUALIFYING_CONSUMER"
    assert qualification["conservative_ceiling"] is None


def test_replacement_transaction_restores_after_success_and_body_failure():
    original_first = object()
    original_second = object()
    replacement_first = object()
    replacement_second = object()
    first = SimpleNamespace(value=original_first)
    second = SimpleNamespace(value=original_second)
    replacements = (
        (first, "value", original_first, replacement_first),
        (second, "value", original_second, replacement_second),
    )

    with _temporary_replacements(replacements):
        assert first.value is replacement_first
        assert second.value is replacement_second
    assert first.value is original_first
    assert second.value is original_second

    with pytest.raises(ValueError, match="diagnostic body failed"):
        with _temporary_replacements(replacements):
            raise ValueError("diagnostic body failed")
    assert first.value is original_first
    assert second.value is original_second


def test_replacement_transaction_restores_partial_setup_failure():
    original_first = object()
    original_second = object()
    first = SimpleNamespace(value=original_first)
    second = SimpleNamespace(value=original_second)

    with pytest.raises(RuntimeError, match="changed before"):
        with _temporary_replacements(
            (
                (first, "value", original_first, object()),
                (second, "value", object(), object()),
            )
        ):
            raise AssertionError("setup mismatch must prevent entry")

    assert first.value is original_first
    assert second.value is original_second


def test_consumer_qualification_requires_every_task_condition():
    conditions = {
        "stock_path_evidence": True,
        "non_overlapping": True,
        "exact_boundary": "mlx_lm.generate.generation_stream",
        "repeated_conservative_ceiling": 0.600000,
        "threshold": 0.594354,
        "zero_cost": True,
        "scope": "post-first decode ms/token",
        "consumer": "generation-stream request-boundary closure",
    }

    qualified = qualify_consumer(**conditions)

    assert qualified["qualified"] is True
    assert qualified["reasons"] == []
    assert qualified["conclusion"].startswith(
        "QUALIFY generation-stream request-boundary closure"
    )

    violations = (
        ("stock_path_evidence", False),
        ("non_overlapping", False),
        ("exact_boundary", ""),
        ("repeated_conservative_ceiling", None),
        ("repeated_conservative_ceiling", 0.594353),
        ("threshold", None),
        ("zero_cost", False),
        ("scope", ""),
        ("consumer", ""),
    )
    for name, invalid_value in violations:
        invalid = {**conditions, name: invalid_value}
        rejected = qualify_consumer(**invalid)
        assert rejected["qualified"] is False, name
        assert rejected["reasons"], name
        assert rejected["conclusion"] == "NO_QUALIFYING_CONSUMER", name


def test_unavailable_share_uses_nulls_and_is_never_a_measured_zero():
    row = build_share_row(
        scope="post-first decode",
        method="MLX Python API probe",
        perturbs=False,
        value=None,
        units="ms/token",
        denominator=11.887089,
        overlap="unavailable; excluded from exclusive sums",
        zero_cost_ceiling=None,
        repeats=[],
        consumer="SKIP",
        available=False,
        unavailable_reason="Metal command-buffer timestamps are not exposed",
    )

    assert row["available"] is False
    assert row["value"] is None
    assert row["percentage"] is None
    assert row["zero_cost_ceiling"] is None
    assert row["denominator"] == pytest.approx(11.887089)
    assert row["consumer"] == "SKIP"
    assert row["unavailable_reason"]


def test_measured_zero_share_remains_available_and_distinct_from_null():
    row = build_share_row(
        scope="full request",
        method="request-boundary clock",
        perturbs=True,
        value=0.0,
        units="ms/request",
        denominator=1771.844542,
        overlap="exclusive diagnostic role",
        zero_cost_ceiling=0.0,
        repeats=[0.0, 0.0],
        consumer="PARK",
        available=True,
        unavailable_reason=None,
    )

    assert row["available"] is True
    assert row["value"] == pytest.approx(0.0)
    assert row["percentage"] == pytest.approx(0.0)
    assert row["zero_cost_ceiling"] == pytest.approx(0.0)
    assert row["unavailable_reason"] is None
