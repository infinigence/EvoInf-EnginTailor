"""Weight-free tests for the Owner-frozen MLX product A/B protocol."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.bench_product_ab as ab
from enginetailor.models.mlx.bench_product import CandidateProductRuntime
from enginetailor.models.mlx.bench_stock import StockGenerationSample
from enginetailor.models.mlx.runner import MlxWorkload, Snapshot
from orchestrate.change_policy import is_whole_file_protected


class _FakeMx:
    def __init__(self):
        self.events: list[str] = []

    def array(self, values):
        self.events.append("array")
        return tuple(values)

    def synchronize(self, stream=None):
        self.events.append(f"sync:{stream}")


class _FakeRunner:
    def __init__(
        self,
        *,
        mx,
        model,
        variant,
        external_candidate_provenance,
    ):
        self.mx = mx
        self.model = model
        self.variant = variant
        self.external_candidate_provenance = external_candidate_provenance
        self.load_seconds = 1.0
        self.weight_dtypes = {"bfloat16": 310}
        self.closed = False
        self.reset_calls = 0

    def reset_peak_memory(self):
        self.reset_calls += 1

    def memory_stats(self):
        return {"peak_bytes": 1234}

    def close(self):
        self.closed = True
        self.model = None


def _pair(
    *,
    accepted_variant: str = ab.DEFAULT_MLX_VARIANT,
    candidate_variant: str = "gemv-projection",
    candidate_stream=None,
) -> ab.RuntimePair:
    mx = _FakeMx()
    stream = object()

    def generate_step(*_args, **_kwargs):
        return iter(())

    generation_module = SimpleNamespace(
        __name__="mlx_lm.generate",
        generate_step=generate_step,
        generation_stream=stream,
    )
    accepted_runner = _FakeRunner(
        mx=mx,
        model=object(),
        variant=accepted_variant,
        external_candidate_provenance=None,
    )
    candidate_runner = _FakeRunner(
        mx=mx,
        model=object(),
        variant=candidate_variant,
        external_candidate_provenance={
            "module": ab.EXTERNAL_MLX_CANDIDATE_MODULES.get(candidate_variant),
            "candidate_variant_declared": candidate_variant,
            "protocol_validated": True,
            "source_sha256": "a" * 64,
        },
    )
    accepted = CandidateProductRuntime(
        runner=accepted_runner,
        generate_step=generate_step,
        generation_stream=stream,
        generation_module=generation_module,
    )
    candidate = CandidateProductRuntime(
        runner=candidate_runner,
        generate_step=generate_step,
        generation_stream=(
            stream if candidate_stream is None else candidate_stream
        ),
        generation_module=generation_module,
    )
    return ab.RuntimePair(
        accepted=accepted,
        candidate=candidate,
        candidate_variant=candidate_variant,
    )


def _sample(ms_per_token: float, output_tokens: int = 128):
    post_first_ms = ms_per_token * (output_tokens - 1)
    return StockGenerationSample(
        time_to_first_token_ms=100.0,
        post_first_token_ms=post_first_ms,
        end_to_end_ms=100.0 + post_first_ms,
        output_tokens=output_tokens,
    )


def _snapshot(path: Path) -> Snapshot:
    return Snapshot(
        repo="Qwen/Qwen3-0.6B",
        requested_revision="b" * 40,
        revision="b" * 40,
        path=path,
        size_bytes=99,
        manifest_sha256="c" * 64,
        manifest_file_count=3,
        identity_policy="huggingface_commit_dirname+sha256-v1",
        weight_dtypes=(("BF16", 311, 12345),),
    )


def _environment(
    candidate_variant: str = "gemv-projection",
    accepted_variant: str = ab.DEFAULT_MLX_VARIANT,
):
    external_module = ab.EXTERNAL_MLX_CANDIDATE_MODULES[candidate_variant]
    model = {
        "repo": "Qwen/Qwen3-0.6B",
        "requested_revision": "b" * 40,
        "revision": "b" * 40,
        "path": "/fake/snapshot",
        "manifest_sha256": "c" * 64,
        "manifest_file_count": 3,
        "identity_policy": "huggingface_commit_dirname+sha256-v1",
    }
    product = {
        "variant": candidate_variant,
        "external_candidate_runtime": {
            "module": external_module,
            "candidate_variant_declared": candidate_variant,
            "protocol_validated": True,
            "source_sha256": "a" * 64,
        },
    }
    return {
        "model": dict(model),
        "public_generation": {
            "callable_same_object_between_arms": True,
            "stream_same_object_between_arms": True,
        },
        "runtime_validation": {
            "accepted_variant": accepted_variant,
            "candidate_variant": candidate_variant,
            "distinct_runners": True,
            "distinct_models": True,
            "shared_mx_runtime": True,
            "external_candidate_protocol_validated": True,
        },
        "arms": {
            "A": {
                "model": dict(model),
                "mlx_lm_candidate_product_path": {
                    "variant": accepted_variant,
                }
            },
            "B": {
                "model": dict(model),
                "mlx_lm_candidate_product_path": product,
            },
        },
    }


def test_parser_requires_one_preregistered_external_candidate():
    with pytest.raises(SystemExit):
        ab.build_parser().parse_args([])

    args = ab.build_parser().parse_args(
        ["--candidate-variant", "gemv-projection"]
    )
    assert args.candidate_variant == "gemv-projection"
    assert args.accepted_variant == ab.DEFAULT_MLX_VARIANT
    assert args.model == "Qwen/Qwen3-0.6B"
    assert args.prompt_tokens == 512
    assert args.steps == 128
    assert set(ab.EXTERNAL_MLX_CANDIDATE_MODULES) == {
        "gemv-projection",
        "fusion",
        "attention-kv",
        "compile-seams",
        "w8-transformer",
        "w8-scoped",
        "w8-lmhead",
    }

    with pytest.raises(SystemExit):
        ab.build_parser().parse_args(
            ["--candidate-variant", "fused-qkv-all"]
        )

    m2_args = ab.build_parser().parse_args(
        ["--accepted-variant", "public", "--candidate-variant", "fusion"]
    )
    assert m2_args.accepted_variant == "public"


def test_runtime_pair_requires_distinct_models_and_shared_public_symbols():
    pair = _pair()
    assert ab.validate_runtime_pair(pair) is pair

    wrong_stream = _pair(candidate_stream=object())
    with pytest.raises(RuntimeError, match="generation stream"):
        ab.validate_runtime_pair(wrong_stream)

    built_in = _pair(candidate_variant="fused-qkv-all")
    with pytest.raises(ValueError, match="pre-registered external"):
        ab.validate_runtime_pair(built_in)


def test_m2_public_accepted_arm_is_bound_through_pair_and_record():
    pair = _pair(accepted_variant="public", candidate_variant="fusion")
    assert ab.validate_runtime_pair(pair) is pair

    def loader(_snapshot, *, variant):
        return pair.accepted if variant == "public" else pair.candidate

    loaded = ab.load_runtime_pair(
        object(), accepted_variant="public", candidate_variant="fusion",
        runtime_loader=loader,
    )
    assert loaded.accepted.variant == "public"
    result = ab.benchmark_product_ab(
        loaded, list(range(512)), MlxWorkload(),
        sample_runner=lambda **kwargs: _sample(
            8.0 if kwargs["model"] is loaded.candidate.model else 10.0
        ),
    )
    environment = _environment("fusion", accepted_variant="public")
    record = ab.build_machine_record(
        workload=MlxWorkload(), accepted_variant="public",
        candidate_variant="fusion", result=result, environment=environment,
    )
    assert record["arms"]["A"]["variant"] == "public"
    assert record["arms"]["B"]["variant"] == "fusion"
    with pytest.raises(ValueError, match="runtime variants"):
        ab.build_machine_record(
            workload=MlxWorkload(), accepted_variant=ab.DEFAULT_MLX_VARIANT,
            candidate_variant="fusion", result=result, environment=environment,
        )


def test_missing_external_module_closes_already_loaded_accepted_runtime():
    accepted_pair = _pair()
    accepted = accepted_pair.accepted

    def loader(_snapshot, *, variant):
        if variant == ab.DEFAULT_MLX_VARIANT:
            return accepted
        raise ModuleNotFoundError("candidate source absent")

    with pytest.raises(RuntimeError, match="unavailable"):
        ab.load_runtime_pair(
            object(),
            candidate_variant="gemv-projection",
            runtime_loader=loader,
        )

    assert accepted.runner.closed is True


def test_pair_validation_failure_closes_both_loaded_runtimes():
    pair = _pair(candidate_stream=object())

    def loader(_snapshot, *, variant):
        return (
            pair.accepted
            if variant == ab.DEFAULT_MLX_VARIANT
            else pair.candidate
        )

    with pytest.raises(RuntimeError, match="generation stream"):
        ab.load_runtime_pair(
            object(),
            candidate_variant="gemv-projection",
            runtime_loader=loader,
        )

    assert pair.accepted.runner.closed is True
    assert pair.candidate.runner.closed is True


def test_fixed_abba_baab_protocol_retains_twelve_exact_samples_per_arm():
    pair = _pair()
    calls: list[str] = []
    accepted_model = pair.accepted.model
    candidate_model = pair.candidate.model
    arm_counts = {"A": 0, "B": 0}

    def sample_runner(**kwargs):
        assert kwargs["generate_step"] is pair.accepted.generate_step
        assert kwargs["generation_stream"] is pair.accepted.generation_stream
        assert kwargs["output_tokens"] == 128
        arm = "A" if kwargs["model"] is accepted_model else "B"
        assert kwargs["model"] is (
            accepted_model if arm == "A" else candidate_model
        )
        calls.append(arm)
        arm_counts[arm] += 1
        base = 10.0 if arm == "A" else 8.0
        return _sample(base + arm_counts[arm] * 0.01)

    result = ab.benchmark_product_ab(
        pair,
        list(range(512)),
        MlxWorkload(),
        sample_runner=sample_runner,
    )
    record = result.to_dict()

    assert "".join(calls) == ab.WARMUP_ORDER + "".join(ab.BLOCK_ORDERS)
    assert len(calls) == 28
    assert result.warmup_order == "ABBA"
    assert result.block_orders == (
        "ABBA",
        "BAAB",
        "ABBA",
        "BAAB",
        "ABBA",
        "BAAB",
    )
    assert len(record["arms"]["A"]["raw_samples"]) == 12
    assert len(record["arms"]["B"]["raw_samples"]) == 12
    assert len(record["raw_sequence"]) == 24
    assert [block["order"] for block in record["block_results"]] == list(
        ab.BLOCK_ORDERS
    )
    for block in record["block_results"]:
        assert set(block["arm_medians"]) == {"A", "B"}
        assert block["comparison"]["candidate_over_accepted_ratio"] < 1.0
        assert (
            block["comparison"]["candidate_minus_accepted_ms_per_token"]
            < 0.0
        )
    assert record["comparison"]["candidate_over_accepted_ratio"] < 1.0
    assert pair.accepted.runner.reset_calls == 1
    assert pair.candidate.runner.reset_calls == 1


def test_pair_environment_records_source_model_tokenizer_callable_and_stream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    (tmp_path / "tokenizer.json").write_text('{"kind":"fake"}\n')
    pair = _pair()
    snapshot = _snapshot(tmp_path)
    packages = {"mlx": "0.31.2", "mlx-lm": "0.31.3"}

    def fake_manifest(_snapshot, runtime):
        path = {
            "variant": runtime.variant,
            "callable": {"source_sha256": "d" * 64},
            "generation_module": "mlx_lm.generate",
            "generation_stream": {
                "attribute": "mlx_lm.generate.generation_stream",
                "type": "fake.Stream",
            },
        }
        if runtime.variant != ab.DEFAULT_MLX_VARIANT:
            path["external_candidate_runtime"] = dict(
                runtime.runner.external_candidate_provenance
            )
        return {
            "packages": packages,
            "mlx_lm_candidate_product_path": path,
        }

    monkeypatch.setattr(ab, "candidate_environment_manifest", fake_manifest)
    monkeypatch.setattr(ab, "package_versions", lambda: packages)

    environment = ab.pair_environment_manifest(
        snapshot,
        SimpleNamespace(),
        list(range(512)),
        pair,
    )

    assert len(environment["source"]["benchmark_sha256"]) == 64
    assert environment["model"]["manifest_sha256"] == "c" * 64
    assert len(environment["tokenizer"]["tokenizer_json_sha256"]) == 64
    assert len(environment["tokenizer"]["prompt_ids_sha256"]) == 64
    assert environment["packages"] == packages
    assert environment["public_generation"][
        "callable_same_object_between_arms"
    ] is True
    assert environment["public_generation"][
        "stream_same_object_between_arms"
    ] is True
    assert environment["runtime_validation"][
        "external_candidate_protocol_validated"
    ] is True


def test_machine_record_is_performance_only_and_fails_closed_on_provenance():
    pair = _pair()

    def sample_runner(**kwargs):
        return _sample(8.0 if kwargs["model"] is pair.candidate.model else 10.0)

    result = ab.benchmark_product_ab(
        pair,
        list(range(512)),
        MlxWorkload(),
        sample_runner=sample_runner,
    )
    environment = _environment()
    record = ab.build_machine_record(
        workload=MlxWorkload(),
        candidate_variant="gemv-projection",
        result=result,
        environment=environment,
        created_at_utc="2026-07-24T00:00:00+00:00",
    )

    assert record["schema"] == ab.SCHEMA
    assert record["status"] == "MEASURED_PRODUCT_AB_EXACT"
    assert record["authority"] == "PERFORMANCE_ONLY"
    assert record["arms"]["A"]["variant"] == ab.DEFAULT_MLX_VARIANT
    assert record["arms"]["B"]["variant"] == "gemv-projection"
    assert record["protocol"]["block_orders"] == list(ab.BLOCK_ORDERS)
    assert record["protocol"]["synchronization"]["stream"] == (
        "mlx_lm.generate.generation_stream"
    )
    assert record["protocol"]["synchronization"]["inside_token_loop"] == (
        "no harness eval or synchronize"
    )
    assert record["correctness"]["authority"] == "enginetailor.models.mlx.gate"
    assert record["correctness"]["verdict"] == "NOT_RUN_BY_THIS_BENCHMARK"

    tampered = deepcopy(environment)
    tampered["runtime_validation"][
        "external_candidate_protocol_validated"
    ] = False
    with pytest.raises(ValueError, match="validation provenance"):
        ab.build_machine_record(
            workload=MlxWorkload(),
            candidate_variant="gemv-projection",
            result=result,
            environment=tampered,
        )

    identity_tampered = deepcopy(environment)
    identity_tampered["public_generation"][
        "callable_same_object_between_arms"
    ] = False
    with pytest.raises(ValueError, match="callable/stream identity"):
        ab.build_machine_record(
            workload=MlxWorkload(),
            candidate_variant="gemv-projection",
            result=result,
            environment=identity_tampered,
        )

    model_tampered = deepcopy(environment)
    model_tampered["arms"]["B"]["model"]["revision"] = "d" * 40
    with pytest.raises(ValueError, match="snapshot/model identity"):
        ab.build_machine_record(
            workload=MlxWorkload(),
            candidate_variant="gemv-projection",
            result=result,
            environment=model_tampered,
        )

    accepted_tampered = deepcopy(environment)
    accepted_tampered["arms"]["A"]["external_candidate"] = {
        "module": "forbidden"
    }
    with pytest.raises(ValueError, match="arm A unexpectedly"):
        ab.build_machine_record(
            workload=MlxWorkload(),
            candidate_variant="gemv-projection",
            result=result,
            environment=accepted_tampered,
        )


def test_main_closes_both_runtimes_before_building_or_writing_measured_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    output = tmp_path / "ab.json"
    pair = _pair()
    events: list[str] = []
    record = {"schema": ab.SCHEMA, "result": {"comparison": {}}}

    monkeypatch.setattr(ab, "resolve_snapshot", lambda *_args: object())
    monkeypatch.setattr(ab, "load_tokenizer", lambda *_args: object())
    monkeypatch.setattr(ab, "build_prompt_ids", lambda *_args: list(range(512)))
    monkeypatch.setattr(ab, "load_runtime_pair", lambda *_args, **_kwargs: pair)
    monkeypatch.setattr(
        ab,
        "pair_environment_manifest",
        lambda *_args, **_kwargs: {"environment": True},
    )
    monkeypatch.setattr(
        ab,
        "benchmark_product_ab",
        lambda *_args, **_kwargs: "result",
    )

    def close(_pair):
        events.append("close")

    def build(**_kwargs):
        events.append("build")
        return record

    def report(_record):
        events.append("print")

    monkeypatch.setattr(ab, "close_runtime_pair", close)
    monkeypatch.setattr(ab, "build_machine_record", build)
    monkeypatch.setattr(ab, "print_report", report)

    assert ab.main(
        [
            "--candidate-variant",
            "gemv-projection",
            "--output",
            str(output),
        ]
    ) == 0
    assert events == ["close", "build", "print"]
    assert output.exists()


def test_main_cleanup_failure_leaves_no_success_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    output = tmp_path / "must-not-exist.json"
    pair = _pair()
    built = False

    monkeypatch.setattr(ab, "resolve_snapshot", lambda *_args: object())
    monkeypatch.setattr(ab, "load_tokenizer", lambda *_args: object())
    monkeypatch.setattr(ab, "build_prompt_ids", lambda *_args: list(range(512)))
    monkeypatch.setattr(ab, "load_runtime_pair", lambda *_args, **_kwargs: pair)
    monkeypatch.setattr(
        ab,
        "pair_environment_manifest",
        lambda *_args, **_kwargs: {"environment": True},
    )
    monkeypatch.setattr(
        ab,
        "benchmark_product_ab",
        lambda *_args, **_kwargs: "result",
    )

    def close(_pair):
        raise RuntimeError("cleanup failed")

    def build(**_kwargs):
        nonlocal built
        built = True
        return {}

    monkeypatch.setattr(ab, "close_runtime_pair", close)
    monkeypatch.setattr(ab, "build_machine_record", build)

    with pytest.raises(RuntimeError, match="cleanup failed"):
        ab.main(
            [
                "--candidate-variant",
                "gemv-projection",
                "--output",
                str(output),
            ]
        )
    assert built is False
    assert output.exists() is False


def test_ab_benchmark_is_protected_measurement_infrastructure():
    assert is_whole_file_protected("enginetailor/bench_mlx_product_ab.py") is True
