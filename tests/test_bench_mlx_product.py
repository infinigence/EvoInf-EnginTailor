"""Weight-free tests for the MLX candidate product-path benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.bench_product as product
from enginetailor.models.mlx.runner import MlxWorkload, Snapshot


class _FakeMx:
    def __init__(self, events: list[str] | None = None):
        self.events = events if events is not None else []

    def synchronize(self, stream: object | None = None) -> None:
        self.events.append(
            "synchronize_default" if stream is None else f"synchronize_{stream}"
        )

    def array(self, values: list[int]) -> tuple[int, ...]:
        return tuple(values)


class _FakeModel:
    def __call__(self, inputs, cache=None):
        return inputs


class _FakeRunner:
    def __init__(
        self,
        snapshot: Snapshot,
        *,
        variant: str = "public",
        events: list[str] | None = None,
    ):
        self.snapshot = snapshot
        self.variant = variant
        self.events = events if events is not None else []
        self.mx = _FakeMx(self.events)
        self.model = _FakeModel()
        self.load_seconds = 0.25
        self.weight_dtypes = {"bfloat16": 310}
        self.external_candidate_provenance = None

    def new_session(self):
        return object()

    def reset_peak_memory(self) -> None:
        self.events.append("reset_peak")

    def memory_stats(self) -> dict[str, int]:
        return {"peak_bytes": 1234}

    def close(self) -> None:
        self.events.extend(
            ("restore_variant", "model_none", "synchronize_default", "clear_cache")
        )
        self.model = None


def _snapshot(tmp_path: Path) -> Snapshot:
    return Snapshot(
        repo="Qwen/Qwen3-0.6B",
        requested_revision="a" * 40,
        revision="a" * 40,
        path=tmp_path,
        size_bytes=99,
        manifest_sha256="c" * 64,
        manifest_file_count=3,
        identity_policy="huggingface_commit_dirname+sha256-v1",
        weight_dtypes=(("BF16", 310, 12345),),
    )


def _generation_module(generate_step, generation_stream="candidate_stream"):
    return SimpleNamespace(
        __name__="mlx_lm.generate",
        generate_step=generate_step,
        generation_stream=generation_stream,
    )


def _sample(output_tokens: int = 128, shift: float = 0.0):
    return product.StockGenerationSample(
        time_to_first_token_ms=10.0 + shift,
        post_first_token_ms=127.0 + shift,
        end_to_end_ms=137.0 + 2 * shift,
        output_tokens=output_tokens,
    )


def _runtime(
    tmp_path: Path,
    *,
    events: list[str] | None = None,
    variant: str = "public",
) -> product.CandidateProductRuntime:
    def generate_step(*_args, **_kwargs):
        return iter(())

    module = _generation_module(generate_step)
    runner = _FakeRunner(_snapshot(tmp_path), variant=variant, events=events)
    return product.CandidateProductRuntime(
        runner=runner,  # type: ignore[arg-type]
        generate_step=generate_step,
        generation_stream=module.generation_stream,
        generation_module=module,
    )


def test_cli_defaults_to_accepted_metal_variant_and_keeps_alias():
    default = product.build_parser().parse_args([])
    alias = product.build_parser().parse_args(
        ["--mlx-variant", "oracle-norm-rope"]
    )
    external = product.build_parser().parse_args(
        ["--mlx-variant", "attention-kv"]
    )

    assert default.model == "Qwen/Qwen3-0.6B"
    assert default.prompt_tokens == 512
    assert default.steps == 128
    assert default.max_context == 2048
    assert default.warmup == 2
    assert default.repeats == 5
    assert default.mlx_variant == "metal-qk-norm-rope"
    assert alias.mlx_variant == "oracle-norm-rope"
    assert external.mlx_variant == "attention-kv"


def test_load_uses_one_runner_model_and_real_generation_symbols(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    created: list[_FakeRunner] = []

    def generate_step(*_args, **_kwargs):
        return iter(())

    module = _generation_module(generate_step)

    def runner_factory(snapshot, *, variant):
        runner = _FakeRunner(snapshot, variant=variant)
        created.append(runner)
        return runner

    monkeypatch.setattr(
        product, "package_versions", lambda: {"mlx-lm": "0.31.3"}
    )
    monkeypatch.setattr(product, "MlxRunner", runner_factory)
    monkeypatch.setattr(product, "resolve_generation_module", lambda: module)

    runtime = product.load_candidate_runtime(
        _snapshot(tmp_path),
        variant="oracle-norm-rope",
    )

    assert runtime.runner is created[0]
    assert runtime.model is created[0].model
    assert runtime.variant == "oracle-norm-rope"
    assert runtime.generate_step is module.generate_step
    assert runtime.generation_stream is module.generation_stream


def test_exact_stream_is_passed_to_public_async_sample():
    events: list[str] = []
    mx = _FakeMx(events)
    times = iter((1.0, 1.1, 1.3))

    def generate_step(
        prompt,
        model,
        *,
        max_tokens: int,
        prefill_step_size: int,
    ):
        assert prompt == "prompt"
        assert model == "candidate"
        assert max_tokens == 2
        assert prefill_step_size == 2048
        events.append("generate")
        yield 1, object()
        yield 2, object()

    result = product.run_stock_generation_sample(
        mx=mx,
        model="candidate",
        prompt="prompt",
        generate_step=generate_step,
        generation_stream="candidate_stream",
        output_tokens=2,
        clock=lambda: next(times),
    )

    assert result.output_tokens == 2
    assert events == [
        "synchronize_candidate_stream",
        "generate",
        "synchronize_candidate_stream",
    ]


def test_two_warmups_five_samples_and_exact_stream_forwarding(tmp_path: Path):
    events: list[str] = []
    runtime = _runtime(tmp_path, events=events)
    calls = 0

    def sample_runner(**kwargs):
        nonlocal calls
        calls += 1
        events.append(f"sample_{calls}")
        assert kwargs["model"] is runtime.model
        assert kwargs["generation_stream"] == "candidate_stream"
        assert kwargs["generate_step"] is runtime.generate_step
        assert len(kwargs["prompt"]) == 512
        return _sample(shift=float(calls) / 10)

    result = product.benchmark_candidate_product(
        runtime,
        list(range(512)),
        MlxWorkload(),
        sample_runner=sample_runner,
    )

    assert calls == 7
    assert len(result.samples) == 5
    assert result.peak_memory_bytes == 1234
    assert events == [
        "sample_1",
        "sample_2",
        "reset_peak",
        "sample_3",
        "sample_4",
        "sample_5",
        "sample_6",
        "sample_7",
    ]


def test_close_drains_exact_stream_before_variant_restore(tmp_path: Path):
    events: list[str] = []
    runtime = _runtime(tmp_path, events=events)

    runtime.close()

    assert runtime.model is None
    assert events == [
        "synchronize_candidate_stream",
        "restore_variant",
        "model_none",
        "synchronize_default",
        "clear_cache",
    ]


def test_schema_and_provenance_are_candidate_specific(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    runtime = _runtime(tmp_path)
    snapshot = _snapshot(tmp_path)
    monkeypatch.setattr(
        product,
        "environment_manifest",
        lambda *_args, **_kwargs: {
            "model": {
                "revision": snapshot.revision,
                "manifest_sha256": snapshot.manifest_sha256,
            },
            "runtime_weight_dtypes": {"bfloat16": 310},
        },
    )

    environment = product.candidate_environment_manifest(snapshot, runtime)
    candidate_path = environment["mlx_lm_candidate_product_path"]
    result = product.StockBenchmarkResult(
        samples=tuple(_sample(shift=float(index)) for index in range(5)),
        warmup=2,
        peak_memory_bytes=1234,
    )
    record = product.build_machine_record(
        workload=MlxWorkload(),
        result=result,
        environment=environment,
        created_at_utc="2026-07-24T00:00:00+00:00",
    )

    assert candidate_path["stock_unmodified"] is False
    assert candidate_path["candidate_variant_installed"] is True
    assert candidate_path["variant"] == "public"
    assert candidate_path["entrypoint"] == "mlx_lm.generate.generate_step"
    assert candidate_path["generation_module"] == "mlx_lm.generate"
    assert candidate_path["generation_stream"]["attribute"] == (
        "mlx_lm.generate.generation_stream"
    )
    assert candidate_path["model"]["is_runner_model"] is True
    assert candidate_path["correctness_instance_contract"][
        "same_runner_instance_supported"
    ] is True
    assert candidate_path["correctness_instance_contract"]["new_session_api"] is True
    assert candidate_path["runner"]["source"]["source_sha256"]
    assert candidate_path["model"]["call_source"]["source_sha256"]

    assert record["schema"] == product.SCHEMA
    assert record["status"] == "MEASURED_CANDIDATE_PRODUCT_EXACT"
    assert record["candidate"] == {
        "variant": "public",
        "stock_unmodified": False,
        "accepted_default": False,
    }
    assert record["result"]["warmup"] == 2
    assert record["result"]["repeats"] == 5
    assert len(record["result"]["raw_samples"]) == 5
    assert record["result"]["median"]["post_first_ms_per_token"] > 0
    assert "not a stock-unmodified" in " ".join(record["limitations"])
    assert "No paired A/B claim" in " ".join(record["limitations"])


def test_candidate_manifest_preserves_external_module_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    runtime = _runtime(tmp_path, variant="gemv-projection")
    external = {
        "protocol": "enginetailor.mlx_candidate.v1",
        "module": "enginetailor.models.mlx.candidate_gemv_projection",
        "source_path": str(tmp_path / "mlx_candidate_gemv_projection.py"),
        "source_sha256": "e" * 64,
        "candidate_variant_expected": "gemv-projection",
    }
    runtime.runner.external_candidate_provenance = {
        **external,
        "candidate_variant_declared": "gemv-projection",
        "protocol_validated": True,
        "cleanup_registered": False,
    }
    monkeypatch.setattr(
        product,
        "environment_manifest",
        lambda *_args, **_kwargs: {
            "model": {"revision": "a" * 40},
            "runtime_weight_dtypes": {"bfloat16": 310},
            "external_candidate": external,
        },
    )

    manifest = product.candidate_environment_manifest(
        _snapshot(tmp_path),
        runtime,
    )

    assert manifest["external_candidate"] == external
    candidate_path = manifest["mlx_lm_candidate_product_path"]
    assert candidate_path["variant"] == "gemv-projection"
    assert candidate_path["stock_unmodified"] is False
    assert candidate_path["model"]["is_runner_model"] is True
    assert candidate_path["external_candidate_runtime"] == (
        runtime.runner.external_candidate_provenance
    )


@pytest.mark.parametrize(
    ("location", "field", "value"),
    (
        ("runtime", "module", "enginetailor.mlx_candidate_wrong"),
        ("runtime", "source_sha256", "f" * 64),
        ("runtime", "candidate_variant_declared", "fusion"),
        ("static", "module", "enginetailor.mlx_candidate_wrong"),
    ),
)
def test_candidate_manifest_fails_closed_on_external_provenance_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    location: str,
    field: str,
    value: str,
):
    runtime = _runtime(tmp_path, variant="gemv-projection")
    static = {
        "protocol": "enginetailor.mlx_candidate.v1",
        "module": "enginetailor.models.mlx.candidate_gemv_projection",
        "source_path": str(tmp_path / "mlx_candidate_gemv_projection.py"),
        "source_sha256": "e" * 64,
        "candidate_variant_expected": "gemv-projection",
    }
    validated = {
        **static,
        "candidate_variant_declared": "gemv-projection",
        "protocol_validated": True,
    }
    if location == "static":
        static[field] = value
    else:
        validated[field] = value
    runtime.runner.external_candidate_provenance = validated
    monkeypatch.setattr(
        product,
        "environment_manifest",
        lambda *_args, **_kwargs: {
            "model": {"revision": "a" * 40},
            "runtime_weight_dtypes": {"bfloat16": 310},
            "external_candidate": static,
        },
    )

    with pytest.raises(RuntimeError, match="provenance mismatch"):
        product.candidate_environment_manifest(
            _snapshot(tmp_path),
            runtime,
        )


def test_main_prints_and_writes_five_raw_samples_without_real_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    output = tmp_path / "candidate.json"
    snapshot = _snapshot(tmp_path)
    runtime = _runtime(tmp_path)
    result = product.StockBenchmarkResult(
        samples=tuple(_sample(shift=float(index)) for index in range(5)),
        warmup=2,
        peak_memory_bytes=1234,
    )
    environment = {
        "model": {"revision": snapshot.revision},
        "mlx_lm_candidate_product_path": {
            "stock_unmodified": False,
            "variant": "public",
        },
    }

    monkeypatch.setattr(product, "resolve_snapshot", lambda *_args: snapshot)
    monkeypatch.setattr(product, "load_tokenizer", lambda *_args: object())
    monkeypatch.setattr(product, "build_prompt_ids", lambda *_args: list(range(512)))
    monkeypatch.setattr(
        product, "load_candidate_runtime", lambda *_args, **_kwargs: runtime
    )
    monkeypatch.setattr(
        product,
        "benchmark_candidate_product",
        lambda *_args, **_kwargs: result,
    )
    monkeypatch.setattr(
        product,
        "candidate_environment_manifest",
        lambda *_args: environment,
    )

    assert product.main(["--output", str(output)]) == 0
    written = json.loads(output.read_text())
    printed = capsys.readouterr().out

    assert written["schema"] == product.SCHEMA
    assert written["candidate"]["stock_unmodified"] is False
    assert len(written["result"]["raw_samples"]) == 5
    assert "median" in written["result"]
    assert "BENCHMARK_JSON " in printed
    assert "per-instance candidate" in printed
