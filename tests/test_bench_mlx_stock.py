"""Weight-free tests for the stock MLX product-path benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.bench_stock as stock
from enginetailor.models.mlx.runner import MlxWorkload, Snapshot


class _FakeMx:
    def __init__(self, events: list[str] | None = None):
        self.events = events if events is not None else []
        self.reset_calls = 0

    def synchronize(self, stream: object | None = None) -> None:
        self.events.append(
            "synchronize_default" if stream is None else f"synchronize_{stream}"
        )

    def array(self, values: list[int]) -> tuple[int, ...]:
        return tuple(values)

    def reset_peak_memory(self) -> None:
        self.events.append("reset_peak")
        self.reset_calls += 1

    def get_peak_memory(self) -> int:
        return 1234

    def device_info(self) -> dict[str, str]:
        return {"architecture": "fake-metal"}

    def clear_cache(self) -> None:
        self.events.append("clear_cache")


def _generation_module(generate_step, generation_stream="generation_stream"):
    return SimpleNamespace(
        __name__="mlx_lm.generate",
        generate_step=generate_step,
        generation_stream=generation_stream,
    )


def _sample(output_tokens: int = 128, shift: float = 0.0):
    return stock.StockGenerationSample(
        time_to_first_token_ms=10.0 + shift,
        post_first_token_ms=127.0 + shift,
        end_to_end_ms=137.0 + 2 * shift,
        output_tokens=output_tokens,
    )


def test_cli_defaults_pin_stock_product_workload_without_variant_selector():
    args = stock.build_parser().parse_args([])

    assert args.model == "Qwen/Qwen3-0.6B"
    assert args.prompt_tokens == 512
    assert args.steps == 128
    assert args.max_context == 2048
    assert args.warmup == 2
    assert args.repeats == 5
    assert not hasattr(args, "mlx_variant")


def test_generation_sample_synchronizes_only_at_request_boundaries():
    events: list[str] = []
    mx = _FakeMx(events)
    clock_values = iter((10.0, 10.4, 12.0))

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

    result = stock.run_stock_generation_sample(
        mx=mx,
        model="model",
        prompt="prompt",
        generate_step=generate_step,
        generation_stream="generation_stream",
        output_tokens=3,
        clock=clock,
    )

    assert result.output_tokens == 3
    assert result.time_to_first_token_ms == pytest.approx(400.0)
    assert result.post_first_token_ms == pytest.approx(1600.0)
    assert result.end_to_end_ms == pytest.approx(2000.0)
    assert events == [
        "synchronize_generation_stream",
        "clock",
        "generator_start",
        "yield_0",
        "clock",
        "yield_1",
        "yield_2",
        "generator_exhausted",
        "synchronize_generation_stream",
        "clock",
    ]


def test_generation_sample_rejects_any_output_token_count_drift():
    mx = _FakeMx()
    clock_values = iter((1.0, 1.1, 1.2))

    def short_generator(*_args, **_kwargs):
        yield 7, object()

    with pytest.raises(ValueError, match="output-token count drifted"):
        stock.run_stock_generation_sample(
            mx=mx,
            model=object(),
            prompt=object(),
            generate_step=short_generator,
            generation_stream="generation_stream",
            output_tokens=2,
            clock=lambda: next(clock_values),
        )


def test_exact_stream_is_mandatory_and_runtime_close_drains_it_first():
    mx = _FakeMx()
    with pytest.raises(RuntimeError, match="generation_stream is required"):
        stock.synchronize_generation_stream(mx, None)

    generate_step = lambda *_args, **_kwargs: iter(())
    module = _generation_module(generate_step)
    runtime = stock.StockRuntime(
        mx=mx,
        model=object(),
        tokenizer=object(),
        generate_step=generate_step,
        generation_stream=module.generation_stream,
        generation_module=module,
        load_seconds=1.0,
        weight_dtypes={"bfloat16": 310},
    )
    runtime.close()

    assert runtime.model is None
    assert mx.events == [
        "synchronize_generation_stream",
        "synchronize_default",
        "clear_cache",
    ]


def test_generation_symbol_identity_fails_closed():
    generate_step = lambda *_args, **_kwargs: iter(())
    module = _generation_module(generate_step)
    runtime = stock.StockRuntime(
        mx=_FakeMx(),
        model=object(),
        tokenizer=object(),
        generate_step=generate_step,
        generation_stream=object(),
        generation_module=module,
        load_seconds=1.0,
        weight_dtypes={"bfloat16": 310},
    )

    with pytest.raises(RuntimeError, match="generation_stream does not match"):
        stock.validate_generation_symbols(runtime)


def test_benchmark_runs_two_warmups_then_resets_peak_and_keeps_five_samples():
    events: list[str] = []
    generate_step = lambda *_args, **_kwargs: iter(())
    generation_module = _generation_module(generate_step)
    runtime = stock.StockRuntime(
        mx=_FakeMx(events),
        model=object(),
        tokenizer=object(),
        generate_step=generate_step,
        generation_stream=generation_module.generation_stream,
        generation_module=generation_module,
        load_seconds=1.0,
        weight_dtypes={"bfloat16": 310},
    )
    calls = 0

    def sample_runner(**kwargs):
        nonlocal calls
        calls += 1
        events.append(f"sample_{calls}")
        assert kwargs["output_tokens"] == 128
        assert len(kwargs["prompt"]) == 512
        assert kwargs["generation_stream"] == "generation_stream"
        return _sample(shift=float(calls) / 10)

    result = stock.benchmark_stock_generation(
        runtime,
        list(range(512)),
        MlxWorkload(),
        sample_runner=sample_runner,
    )

    assert calls == 7
    assert len(result.samples) == 5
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
    assert result.peak_memory_bytes == 1234
    assert result.samples[0].time_to_first_token_ms == pytest.approx(10.3)


def test_machine_record_separates_product_baseline_from_correctness_headroom():
    result = stock.StockBenchmarkResult(
        samples=tuple(_sample(shift=float(index)) for index in range(5)),
        warmup=2,
        peak_memory_bytes=1234,
    )
    environment = {
        "packages": {"mlx-lm": "0.31.3"},
        "mlx_lm_product_path": {
            "stock_unmodified": True,
            "global_qwen_class_patch": False,
        },
    }

    record = stock.build_machine_record(
        workload=MlxWorkload(),
        result=result,
        environment=environment,
        created_at_utc="2026-07-24T00:00:00+00:00",
    )

    assert record["schema"] == "enginetailor.mlx_lm_stock_generate_benchmark.v2"
    assert record["status"] == "MEASURED_STOCK_EXACT"
    assert record["target"]["prompt_tokens"] == 512
    assert record["target"]["output_tokens"] == 128
    assert record["runtime_contract"]["entrypoint"] == (
        "mlx_lm.generate.generate_step"
    )
    assert record["runtime_contract"]["synchronization"]["inside_token_loop"] == (
        "no harness eval or synchronize"
    )
    assert record["runtime_contract"]["synchronization"]["stream"] == (
        "mlx_lm.generate.generation_stream"
    )
    assert "no recoverable stock headroom is claimed" in " ".join(
        record["limitations"]
    )
    assert record["result"]["repeats"] == 5


def test_provenance_pins_public_callable_and_records_no_global_patch(tmp_path: Path):
    source = tmp_path / "public_generate.py"
    source.write_text("def generate_step(prompt, model):\n    return ()\n")
    namespace: dict[str, object] = {}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    generate_step = namespace["generate_step"]

    generation_module = _generation_module(generate_step)
    runtime = stock.StockRuntime(
        mx=_FakeMx(),
        model=object(),
        tokenizer=object(),
        generate_step=generate_step,  # type: ignore[arg-type]
        generation_stream=generation_module.generation_stream,
        generation_module=generation_module,
        load_seconds=0.25,
        weight_dtypes={"bfloat16": 310},
    )
    snapshot = Snapshot(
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
    manifest = stock.stock_environment_manifest(snapshot, runtime)
    product = manifest["mlx_lm_product_path"]

    assert product["stock_unmodified"] is True
    assert product["global_qwen_class_patch"] is False
    assert product["entrypoint"] == "mlx_lm.generate.generate_step"
    assert product["expected_package_version"] == "0.31.3"
    assert product["callable"]["source_path"] == str(source.resolve())
    assert len(product["callable"]["source_sha256"]) == 64
    assert product["generation_stream"]["attribute"] == (
        "mlx_lm.generate.generation_stream"
    )
    assert product["callable_and_stream_same_module"] is True
    assert manifest["model"]["revision"] == "a" * 40
    assert manifest["model"]["manifest_sha256"] == "c" * 64
    assert manifest["model"]["runtime_weight_dtypes"] == {"bfloat16": 310}


def test_main_writes_machine_readable_artifact_without_loading_real_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    output = tmp_path / "stock.json"
    snapshot = Snapshot(
        repo="Qwen/Qwen3-0.6B",
        requested_revision="b" * 40,
        revision="b" * 40,
        path=tmp_path,
        size_bytes=99,
        manifest_sha256="d" * 64,
        manifest_file_count=3,
        identity_policy="huggingface_commit_dirname+sha256-v1",
        weight_dtypes=(("BF16", 310, 12345),),
    )
    generate_step = lambda *_args, **_kwargs: iter(())
    generation_module = _generation_module(generate_step)
    runtime = stock.StockRuntime(
        mx=_FakeMx(),
        model=object(),
        tokenizer=object(),
        generate_step=generate_step,
        generation_stream=generation_module.generation_stream,
        generation_module=generation_module,
        load_seconds=0.5,
        weight_dtypes={"bfloat16": 310},
    )
    result = stock.StockBenchmarkResult(
        samples=tuple(_sample(shift=float(index)) for index in range(5)),
        warmup=2,
        peak_memory_bytes=1234,
    )

    monkeypatch.setattr(stock, "resolve_snapshot", lambda *_args: snapshot)
    monkeypatch.setattr(stock, "load_tokenizer", lambda *_args: object())
    monkeypatch.setattr(stock, "build_prompt_ids", lambda *_args: list(range(512)))
    monkeypatch.setattr(stock, "load_stock_runtime", lambda *_args: runtime)
    monkeypatch.setattr(
        stock,
        "benchmark_stock_generation",
        lambda *_args, **_kwargs: result,
    )
    monkeypatch.setattr(
        stock,
        "stock_environment_manifest",
        lambda *_args: {
            "packages": {"mlx-lm": "0.31.3"},
            "mlx_lm_product_path": {
                "stock_unmodified": True,
                "global_qwen_class_patch": False,
            },
        },
    )

    assert stock.main(["--output", str(output)]) == 0
    written = json.loads(output.read_text())
    printed = capsys.readouterr().out

    assert written["schema"] == stock.SCHEMA
    assert written["target"]["prompt_tokens"] == 512
    assert "BENCHMARK_JSON " in printed
    assert "deployment baseline only" in printed
