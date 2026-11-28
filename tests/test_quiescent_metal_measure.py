from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
import json

import pytest

from enginetailor.models.mlx.runner import DEFAULT_MLX_VARIANT
from orchestrate.change_policy import is_whole_file_protected
from scripts.quiescent_metal_measure import (
    CONTAMINATED,
    MEASURED,
    MEASURED_PRODUCT_AB,
    MEASUREMENT_PRODUCT_AB,
    NO_WINDOW,
    UNSTABLE_PRODUCT_AB,
    ControllerConfig,
    HostSample,
    ProcessInfo,
    QuiescenceController,
    build_parser,
    classify_processes,
    classify_stability,
    parse_ac_power,
    parse_ioreg,
    parse_iostat,
    parse_memory_pressure,
    parse_pmset_therm,
    parse_vm_stat,
    load_benchmark_values,
    validate_output_contract,
    vm_counter_delta,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeLock:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.acquire_calls = 0
        self.release_calls = 0

    def acquire(self) -> bool:
        self.acquire_calls += 1
        return self.available

    def release(self) -> None:
        self.release_calls += 1


class FakeSampler:
    def __init__(
        self,
        clock: FakeClock,
        *,
        red: bool = False,
        contaminate_runtime: bool = False,
    ) -> None:
        self.clock = clock
        self.red = red
        self.contaminate_runtime = contaminate_runtime

    def sample(self, *, allowed_roots: frozenset[int]) -> HostSample:
        sample = clean_sample(self.clock.monotonic())
        if self.red:
            return replace(
                sample,
                cpu_idle_percent=8.0,
                load1_per_logical_cpu=2.8,
                max_foreign_cpu_percent=95.0,
                drawio_export_processes=("6979:drawio -x /tmp/test.drawio",),
            )
        if allowed_roots and self.contaminate_runtime:
            return replace(sample, swapouts_delta=1)
        return sample


class FakeProcess:
    def __init__(self, pid: int = 4242, exit_code: int = 0) -> None:
        self.pid = pid
        self.exit_code = exit_code
        self.poll_calls = 0

    def poll(self) -> int | None:
        self.poll_calls += 1
        return None if self.poll_calls == 1 else self.exit_code

    def wait(self) -> int:
        return self.exit_code


def clean_sample(now: float) -> HostSample:
    return HostSample(
        monotonic_seconds=now,
        created_at_utc="2026-07-24T00:00:00+00:00",
        cpu_idle_percent=90.0,
        load1_per_logical_cpu=0.1,
        disk_mib_per_second=0.2,
        memory_free_percent=60.0,
        swapins_delta=0,
        swapouts_delta=0,
        pageouts_delta=0,
        thermal_warning=False,
        performance_warning=False,
        power_warning=False,
        ac_power=True,
        lock_available=True,
        max_foreign_cpu_percent=2.0,
        sampler_elapsed_ms=2.0,
    )


def fast_config(*, deadline: float = 100.0) -> ControllerConfig:
    return ControllerConfig(
        deadline_seconds=deadline,
        sample_interval_seconds=1.0,
        calibration_windows=3,
        calibration_window_seconds=1.0,
        calibration_gap_seconds=1.0,
        precheck_seconds=1.0,
        confirm_seconds=1.0,
        postcheck_seconds=1.0,
    )


def product_ab_record(output_tokens: int = 128) -> dict[str, Any]:
    orders = ["ABBA", "BAAB", "ABBA", "BAAB", "ABBA", "BAAB"]
    raw_sequence: list[dict[str, Any]] = []
    arm_samples: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    block_results: list[dict[str, Any]] = []
    for block_index, order in enumerate(orders):
        accepted = 10.0 + block_index * 0.1
        candidate = accepted * (1.0 + block_index * 0.001)
        for position, arm in enumerate(order):
            sample = {
                "output_tokens": output_tokens,
                "post_first_tokens": output_tokens - 1,
                "post_first_ms_per_token": accepted if arm == "A" else candidate,
            }
            arm_samples[arm].append(sample)
            raw_sequence.append(
                {
                    "block_index": block_index,
                    "position": position,
                    "order": order,
                    "arm": arm,
                    **sample,
                }
            )
        block_results.append(
            {
                "block_index": block_index,
                "order": order,
                "comparison": {
                    "metric": "post_first_ms_per_token",
                    "candidate_over_accepted_ratio": candidate / accepted,
                    "candidate_minus_accepted_ms_per_token": candidate - accepted,
                },
            }
        )

    model = {
        "repo": "Qwen/Qwen3-0.6B",
        "requested_revision": "revision",
        "revision": "revision",
        "path": "/snapshot",
        "manifest_sha256": "a" * 64,
        "manifest_file_count": 8,
        "identity_policy": "pinned",
    }
    callable_provenance = {"path": "/mlx_lm/generate.py", "sha256": "b" * 64}
    stream_provenance = {
        "attribute": "mlx_lm.generate.generation_stream",
        "type": "mlx.core.Stream",
        "repr": "Stream(gpu)",
    }
    accepted_path = {
        "variant": DEFAULT_MLX_VARIANT,
        "entrypoint": "mlx_lm.generate.generate_step",
        "callable": callable_provenance,
        "generation_stream": stream_provenance,
        "callable_and_stream_same_module": True,
    }
    external = {
        "module": "enginetailor.models.mlx.candidate_fusion",
        "source_sha256": "c" * 64,
        "candidate_variant_declared": "fusion",
        "protocol_validated": True,
    }
    candidate_path = {
        **accepted_path,
        "variant": "fusion",
        "external_candidate_runtime": external,
    }
    return {
        "schema": "enginetailor.mlx_lm_product_ab_benchmark.v2",
        "status": "MEASURED_PRODUCT_AB_EXACT",
        "authority": "PERFORMANCE_ONLY",
        "target": {"output_tokens": output_tokens},
        "arms": {
            "A": {"role": "accepted", "variant": DEFAULT_MLX_VARIANT},
            "B": {
                "role": "external_candidate",
                "variant": "fusion",
                "module": "enginetailor.models.mlx.candidate_fusion",
            },
        },
        "protocol": {
            "same_process": True,
            "execution": "serial",
            "warmup_order": "ABBA",
            "warmup_per_arm": 2,
            "blocks": 6,
            "block_orders": orders,
            "samples_per_arm": 12,
            "entrypoint": "mlx_lm.generate.generate_step",
            "synchronization": {
                "stream": "mlx_lm.generate.generation_stream",
                "inside_token_loop": "no harness eval or synchronize",
            },
        },
        "result": {
            "warmup_order": "ABBA",
            "warmup_per_arm": 2,
            "blocks": 6,
            "block_orders": orders,
            "samples_per_arm": 12,
            "raw_sequence": raw_sequence,
            "arms": {
                arm: {
                    "samples": 12,
                    "raw_samples": samples,
                }
                for arm, samples in arm_samples.items()
            },
            "block_results": block_results,
        },
        "environment": {
            "model": model,
            "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"},
            "public_generation": {
                "entrypoint": "mlx_lm.generate.generate_step",
                "callable": callable_provenance,
                "generation_stream": stream_provenance,
                "callable_same_object_between_arms": True,
                "stream_same_object_between_arms": True,
            },
            "runtime_validation": {
                "accepted_variant": DEFAULT_MLX_VARIANT,
                "candidate_variant": "fusion",
                "distinct_runners": True,
                "distinct_models": True,
                "shared_mx_runtime": True,
                "external_candidate_protocol_validated": True,
            },
            "arms": {
                "A": {
                    "model": dict(model),
                    "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"},
                    "external_candidate": None,
                    "mlx_lm_candidate_product_path": accepted_path,
                },
                "B": {
                    "model": dict(model),
                    "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"},
                    "external_candidate": {
                        "module": "enginetailor.models.mlx.candidate_fusion",
                        "source_sha256": "c" * 64,
                        "candidate_variant_expected": "fusion",
                    },
                    "mlx_lm_candidate_product_path": candidate_path,
                },
            },
        },
        "correctness": {
            "authority": "enginetailor.models.mlx.gate",
            "verdict": "NOT_RUN_BY_THIS_BENCHMARK",
        },
    }


def test_parses_low_overhead_macos_probes() -> None:
    iostat = """
                  disk0       cpu    load average
        KB/t  tps  MB/s  us sy id   1m   5m   15m
       31.07 2358 71.54  28 18 54  15.83 20.30 29.35
        8.10 4288 33.93  47 40 13  15.83 20.30 29.35
    """
    assert parse_iostat(iostat) == (33.93, 13.0)
    before = parse_vm_stat('Swapins: 10.\nSwapouts: 20.\nPageouts: 30.\n')
    after = parse_vm_stat('Swapins: 11.\nSwapouts: 24.\nPageouts: 39.\n')
    assert vm_counter_delta(before, after, "Swapins") == 1
    assert vm_counter_delta(before, after, "Swapouts") == 4
    assert vm_counter_delta(before, after, "Pageouts") == 9
    assert parse_memory_pressure("System-wide memory free percentage: 38%") == 38.0
    assert parse_pmset_therm(
        "No thermal warning level has been recorded\n"
        "No performance warning level has been recorded\n"
        "No CPU power status has been recorded\n"
    ) == (False, False, False)
    assert parse_ac_power("Now drawing from 'AC Power'") is True


def test_parses_ioreg_agc_fields() -> None:
    record = b"""<?xml version="1.0" encoding="UTF-8"?>
    <plist version="1.0"><array><dict><key>AGCInfo</key><dict>
    <key>fBusyCount</key><integer>0</integer>
    <key>fLastSubmissionPID</key><integer>411</integer>
    <key>fSubmissionsSinceLastCheck</key><integer>2</integer>
    </dict></dict></array></plist>"""
    assert parse_ioreg(record.decode()) == (0, 411, 2)


def test_process_classification_exempts_benchmark_descendants() -> None:
    processes = [
        ProcessInfo(100, 1, 1.0, 100, "S", "python controller.py"),
        ProcessInfo(200, 100, 85.0, 100, "R", "python -m enginetailor.models.mlx.bench_stock"),
        ProcessInfo(300, 1, 79.0, 100, "R", "drawio -x /tmp/test.drawio"),
        ProcessInfo(400, 1, 42.0, 100, "R", "WindowServer -daemon"),
        ProcessInfo(
            500,
            1,
            3.0,
            100,
            "S",
            "zsh -c python -m enginetailor.models.mlx.bench_stock --steps 128",
        ),
    ]
    max_cpu, accelerator, drawio = classify_processes(
        processes,
        allowed_roots=frozenset({100}),
    )
    assert max_cpu == 79.0
    assert accelerator == ()
    assert drawio == ("300:drawio -x /tmp/test.drawio",)


@pytest.mark.parametrize(
    ("values", "passed"),
    [
        ([10.0, 10.1, 9.9, 10.05, 9.95], True),
        ([10.0, 10.0, 10.0, 10.0, 11.0], False),
        ([10.0, 10.0, 10.0, 10.0], False),
    ],
)
def test_stability_classification_keeps_all_five_samples(
    values: list[float],
    passed: bool,
) -> None:
    result = classify_stability(values)
    assert result.passed is passed
    assert result.count == len(values)


def test_current_red_state_never_launches_benchmark_child() -> None:
    clock = FakeClock()
    sampler = FakeSampler(clock, red=True)
    lock = FakeLock()
    launches: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    def forbidden_popen(argv: list[str], **kwargs: Any) -> FakeProcess:
        launches.append((tuple(argv), kwargs))
        return FakeProcess()

    controller = QuiescenceController(
        sampler=sampler,
        lock=lock,
        child_argv=["python", "-m", "enginetailor.models.mlx.bench_stock"],
        benchmark_output=Path("unused.json"),
        config=fast_config(deadline=4.0),
        clock=clock,
        popen_factory=forbidden_popen,
    )
    result = controller.run()
    assert result.status == NO_WINDOW
    assert result.child_started is False
    assert launches == []
    assert lock.acquire_calls == 0
    assert any("drawio_export_process" in reason for reason in result.reasons)


def test_green_state_launches_exact_argv_once_without_shell() -> None:
    clock = FakeClock()
    sampler = FakeSampler(clock)
    lock = FakeLock()
    launches: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    def fake_popen(argv: list[str], **kwargs: Any) -> FakeProcess:
        launches.append((tuple(argv), kwargs))
        return FakeProcess()

    child_argv = ["python", "-m", "enginetailor.models.mlx.bench_stock", "--steps", "128"]
    controller = QuiescenceController(
        sampler=sampler,
        lock=lock,
        child_argv=child_argv,
        benchmark_output=Path("unused.json"),
        config=fast_config(),
        clock=clock,
        popen_factory=fake_popen,
        values_loader=lambda _path: [10.0, 10.1, 9.9, 10.05, 9.95],
    )
    result = controller.run()
    assert result.status == MEASURED
    assert result.child_started is True
    assert result.to_dict()["measurement_kind"] == "exact-baseline"
    assert result.to_dict()["stability_values_semantics"] == (
        "five_raw_post_first_ms_per_token_samples"
    )
    assert launches == [(tuple(child_argv), {"shell": False})]
    assert lock.acquire_calls == 1
    assert lock.release_calls == 1


def test_product_ab_success_has_performance_only_sidecar_status() -> None:
    clock = FakeClock()
    sampler = FakeSampler(clock)
    lock = FakeLock()
    child_argv = [
        "python",
        "-m",
        "enginetailor.models.mlx.bench_product_ab",
        "--steps",
        "128",
    ]
    controller = QuiescenceController(
        sampler=sampler,
        lock=lock,
        child_argv=child_argv,
        benchmark_output=Path("unused.json"),
        config=fast_config(),
        measurement_kind=MEASUREMENT_PRODUCT_AB,
        clock=clock,
        popen_factory=lambda _argv, **_kwargs: FakeProcess(),
        values_loader=lambda _path: [
            1.0,
            1.001,
            1.002,
            1.003,
            1.004,
            1.005,
        ],
    )

    result = controller.run()

    assert result.status == MEASURED_PRODUCT_AB
    sidecar = result.to_dict()
    assert sidecar["measurement_kind"] == "product-ab"
    assert sidecar["stability_values_semantics"] == (
        "six_recomputed_paired_block_candidate_over_accepted_ratios"
    )
    assert "WIN" not in json.dumps(sidecar)


def test_product_ab_instability_is_not_mislabeled_exact_baseline() -> None:
    clock = FakeClock()
    controller = QuiescenceController(
        sampler=FakeSampler(clock),
        lock=FakeLock(),
        child_argv=["python", "bench.py"],
        benchmark_output=Path("unused.json"),
        config=fast_config(),
        measurement_kind=MEASUREMENT_PRODUCT_AB,
        clock=clock,
        popen_factory=lambda _argv, **_kwargs: FakeProcess(),
        values_loader=lambda _path: [1.0, 1.0, 1.0, 1.0, 1.0, 1.1],
    )

    assert controller.run().status == UNSTABLE_PRODUCT_AB


def test_runtime_swap_activity_invalidates_without_rerun() -> None:
    clock = FakeClock()
    sampler = FakeSampler(clock, contaminate_runtime=True)
    lock = FakeLock()
    launches = 0

    def fake_popen(_argv: list[str], **_kwargs: Any) -> FakeProcess:
        nonlocal launches
        launches += 1
        return FakeProcess()

    controller = QuiescenceController(
        sampler=sampler,
        lock=lock,
        child_argv=["python", "-m", "enginetailor.models.mlx.bench_stock"],
        benchmark_output=Path("unused.json"),
        config=fast_config(),
        clock=clock,
        popen_factory=fake_popen,
        values_loader=lambda _path: [10.0] * 5,
    )
    result = controller.run()
    assert result.status == CONTAMINATED
    assert launches == 1
    assert result.reasons == ("runtime:swapout_activity",)


def test_sidecar_is_protected_measurement_infrastructure() -> None:
    assert is_whole_file_protected("scripts/quiescent_metal_measure.py")


def test_measurement_kind_cli_defaults_to_exact_baseline() -> None:
    common = [
        "--lock",
        "metal.lock",
        "--sidecar-output",
        "sidecar.json",
        "--benchmark-output",
        "benchmark.json",
    ]
    assert build_parser().parse_args(common + ["--", "python"]).measurement_kind == (
        "exact-baseline"
    )
    assert build_parser().parse_args(
        common + ["--measurement-kind", "product-ab", "--", "python"]
    ).measurement_kind == "product-ab"


def test_benchmark_loader_rejects_stale_or_non_exact_records(tmp_path: Path) -> None:
    output = tmp_path / "benchmark.json"
    record = {
        "schema": "enginetailor.mlx_lm_stock_generate_benchmark.v2",
        "status": "MEASURED_STOCK_EXACT",
        "runtime_contract": {
            "synchronization": {
                "stream": "mlx_lm.generate.generation_stream",
                "inside_token_loop": "no harness eval or synchronize",
            }
        },
        "result": {
            "warmup": 2,
            "repeats": 5,
            "raw_samples": [
                {
                    "output_tokens": 128,
                    "post_first_tokens": 127,
                    "post_first_ms_per_token": value,
                }
                for value in (10.0, 10.1, 9.9, 10.05, 9.95)
            ],
        },
    }
    output.write_text(json.dumps(record))
    assert load_benchmark_values(output) == [10.0, 10.1, 9.9, 10.05, 9.95]

    record["schema"] = "enginetailor.mlx_lm_stock_generate_benchmark.v1"
    output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="schema"):
        load_benchmark_values(output)


def test_product_ab_loader_uses_six_paired_block_ratios(tmp_path: Path) -> None:
    output = tmp_path / "product-ab.json"
    output.write_text(json.dumps(product_ab_record()))

    assert load_benchmark_values(
        output,
        measurement_kind=MEASUREMENT_PRODUCT_AB,
        expected_output_tokens=128,
    ) == pytest.approx([1.0, 1.001, 1.002, 1.003, 1.004, 1.005])


@pytest.mark.parametrize(
    "drift",
    [
        "schema",
        "status",
        "authority",
        "blocks",
        "block_order",
        "raw_sequence_count",
        "arm_raw_count",
        "sample_output_tokens",
        "sample_post_first_tokens",
        "block_ratio",
        "block_delta",
        "callable_identity",
        "stream_identity",
        "runtime_validation",
        "model_identity",
        "external_provenance",
    ],
)
def test_product_ab_loader_fails_closed_on_contract_drift(
    tmp_path: Path,
    drift: str,
) -> None:
    record = product_ab_record()
    if drift == "schema":
        record["schema"] = "enginetailor.mlx_lm_product_ab_benchmark.v0"
    elif drift == "status":
        record["status"] = "MEASURED_PRODUCT_AB"
    elif drift == "authority":
        record["authority"] = "WIN"
    elif drift == "blocks":
        record["result"]["blocks"] = 4
    elif drift == "block_order":
        record["result"]["block_orders"][1] = "ABBA"
    elif drift == "raw_sequence_count":
        record["result"]["raw_sequence"].pop()
    elif drift == "arm_raw_count":
        record["result"]["arms"]["A"]["raw_samples"].pop()
    elif drift == "sample_output_tokens":
        record["result"]["raw_sequence"][0]["output_tokens"] = 127
    elif drift == "sample_post_first_tokens":
        record["result"]["raw_sequence"][0]["post_first_tokens"] = 128
    elif drift == "block_ratio":
        record["result"]["block_results"][0]["comparison"][
            "candidate_over_accepted_ratio"
        ] = 0.5
    elif drift == "block_delta":
        record["result"]["block_results"][0]["comparison"][
            "candidate_minus_accepted_ms_per_token"
        ] = 5.0
    elif drift == "callable_identity":
        record["environment"]["arms"]["B"]["mlx_lm_candidate_product_path"][
            "callable"
        ] = {"path": "/different.py", "sha256": "d" * 64}
    elif drift == "stream_identity":
        record["environment"]["public_generation"][
            "stream_same_object_between_arms"
        ] = False
    elif drift == "runtime_validation":
        record["environment"]["runtime_validation"]["shared_mx_runtime"] = False
    elif drift == "model_identity":
        record["environment"]["arms"]["B"]["model"]["revision"] = "different"
    elif drift == "external_provenance":
        record["environment"]["arms"]["B"]["mlx_lm_candidate_product_path"][
            "external_candidate_runtime"
        ]["protocol_validated"] = False
    else:
        raise AssertionError(f"unhandled test drift {drift}")

    output = tmp_path / f"{drift}.json"
    output.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        load_benchmark_values(
            output,
            measurement_kind=MEASUREMENT_PRODUCT_AB,
            expected_output_tokens=128,
        )


def test_product_ab_stability_does_not_mix_absolute_arm_latencies(
    tmp_path: Path,
) -> None:
    record = product_ab_record()
    accepted_by_block = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0]
    arm_samples: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    for sample in record["result"]["raw_sequence"]:
        value = accepted_by_block[sample["block_index"]]
        sample["post_first_ms_per_token"] = value
        arm_samples[sample["arm"]].append(
            {
                "output_tokens": sample["output_tokens"],
                "post_first_tokens": sample["post_first_tokens"],
                "post_first_ms_per_token": value,
            }
        )
    for arm in ("A", "B"):
        record["result"]["arms"][arm]["raw_samples"] = arm_samples[arm]
    for block in record["result"]["block_results"]:
        block["comparison"]["candidate_over_accepted_ratio"] = 1.0
        block["comparison"]["candidate_minus_accepted_ms_per_token"] = 0.0

    output = tmp_path / "paired.json"
    output.write_text(json.dumps(record))
    ratios = load_benchmark_values(
        output,
        measurement_kind=MEASUREMENT_PRODUCT_AB,
        expected_output_tokens=128,
    )

    assert ratios == [1.0] * 6
    assert classify_stability(ratios, expected_count=6).passed is True


def test_product_ab_producer_record_is_accepted_by_quiescent_consumer(
    tmp_path: Path,
) -> None:
    from enginetailor.models.mlx.bench_product_ab import (
        OrderedSample,
        ProductABResult,
        build_machine_record,
    )
    from enginetailor.models.mlx.bench_stock import StockGenerationSample
    from enginetailor.models.mlx.runner import MlxWorkload

    ordered: list[OrderedSample] = []
    orders = ("ABBA", "BAAB", "ABBA", "BAAB", "ABBA", "BAAB")
    for block_index, order in enumerate(orders):
        accepted = 10.0 + block_index * 0.1
        candidate = accepted * (1.0 + block_index * 0.001)
        for position, arm in enumerate(order):
            post_first_ms_per_token = accepted if arm == "A" else candidate
            post_first_ms = post_first_ms_per_token * 127
            sample = StockGenerationSample(
                time_to_first_token_ms=20.0,
                post_first_token_ms=post_first_ms,
                end_to_end_ms=20.0 + post_first_ms,
                output_tokens=128,
            )
            ordered.append(
                OrderedSample(
                    block_index=block_index,
                    position=position,
                    order=order,
                    arm=arm,
                    sample=sample,
                )
            )

    environment = product_ab_record()["environment"]
    record = build_machine_record(
        workload=MlxWorkload(
            model="Qwen/Qwen3-0.6B",
            revision="revision",
            prompt_tokens=512,
            steps=128,
            max_context=2048,
        ),
        candidate_variant="fusion",
        result=ProductABResult(samples=tuple(ordered)),
        environment=environment,
    )
    output = tmp_path / "producer-record.json"
    output.write_text(json.dumps(record))

    assert load_benchmark_values(
        output,
        measurement_kind=MEASUREMENT_PRODUCT_AB,
        expected_output_tokens=128,
    ) == pytest.approx([1.0, 1.001, 1.002, 1.003, 1.004, 1.005])


def test_output_contract_requires_matching_fresh_child_path(tmp_path: Path) -> None:
    output = tmp_path / "fresh.json"
    child = [
        "python",
        "-m",
        "enginetailor.models.mlx.bench_stock",
        "--output",
        str(output),
    ]
    validate_output_contract(child, output)

    with pytest.raises(ValueError, match="equal"):
        validate_output_contract(child, tmp_path / "other.json")
    output.write_text("{}")
    with pytest.raises(ValueError, match="already exists"):
        validate_output_contract(child, output)
