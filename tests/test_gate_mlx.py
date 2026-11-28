"""Weight-free contract tests for the trusted MLX/Metal gate substrate."""

from __future__ import annotations

import json
import statistics
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.runner as mlx_runner_module
from enginetailor.models.mlx.bench import build_parser as build_bench_parser
from enginetailor.models.mlx.bench import validate_benchmark_result
from enginetailor.models.mlx.gate import build_parser as build_gate_parser
from enginetailor.models.mlx.runner import (
    Agreement,
    BenchmarkResult,
    EXTERNAL_MLX_CANDIDATE_MODULES,
    MLX_VARIANTS,
    MlxRunner,
    MlxWorkload,
    build_no_think_chat_ids,
    build_prompt_ids,
    environment_manifest,
    negative_control_convicted,
    resolve_snapshot,
    sequential_batch_agreement,
    snapshot_manifest,
    split_prefill_regression,
    teacher_forced_predictions,
)
from enginetailor.models.mlx.profile import reconcile_role_shares


class _Encoding:
    def __init__(self, ids: list[int]):
        self.ids = ids


class _CharacterTokenizer:
    """Deterministic tokenizer fake that makes suffix preservation observable."""

    def encode(self, text: str) -> _Encoding:
        return _Encoding([ord(character) for character in text])


def test_gate_and_bench_no_arg_defaults_match_task_contract():
    gate = build_gate_parser().parse_args([])
    bench = build_bench_parser().parse_args([])

    for args in (gate, bench):
        assert args.model == "Qwen/Qwen3-0.6B"
        assert args.prompt_tokens == 512
        assert args.steps == 128
        assert args.max_context == 2048
        assert args.mlx_variant == "metal-qk-norm-rope"

    assert gate.negative_control is False
    assert bench.warmup == 2
    assert bench.repeats == 5


def test_candidate_variant_is_explicit_and_does_not_change_workload_defaults():
    gate = build_gate_parser().parse_args(
        ["--candidate-variant", "fused-qkv-short-context"]
    )
    compatibility_alias = build_gate_parser().parse_args(
        ["--mlx-variant", "fused-qkv-all"]
    )
    external = build_gate_parser().parse_args(
        ["--mlx-variant", "gemv-projection"]
    )

    assert gate.mlx_variant == "fused-qkv-short-context"
    assert gate.prompt_tokens == 512
    assert gate.steps == 128
    assert gate.max_context == 2048
    assert compatibility_alias.mlx_variant == "fused-qkv-all"
    assert external.mlx_variant == "gemv-projection"
    assert set(EXTERNAL_MLX_CANDIDATE_MODULES).issubset(MLX_VARIANTS)


def test_workload_rejects_context_overflow_at_exact_boundary():
    assert (
        MlxWorkload(prompt_tokens=512, steps=128, max_context=640).validate()
        .max_context
        == 640
    )
    with pytest.raises(ValueError, match="max_context must cover"):
        MlxWorkload(
            prompt_tokens=512,
            steps=128,
            max_context=639,
        ).validate()


def test_exact_prompt_is_deterministic_and_preserves_no_think_suffix():
    tokenizer = _CharacterTokenizer()
    first = build_prompt_ids(tokenizer, 512)
    second = build_prompt_ids(tokenizer, 512)
    suffix = tokenizer.encode(
        "\nBased on the context above, summarize the main engineering principles "
        "in three concise points. /no_think<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ).ids

    assert first == second
    assert len(first) == 512
    assert first[-len(suffix) :] == suffix


def test_official_no_think_helper_appends_exactly_one_directive():
    tokenizer = _CharacterTokenizer()
    text = "What is the capital of France?"
    ids = build_no_think_chat_ids(tokenizer, text)
    rendered = "".join(chr(token) for token in ids)

    assert rendered.count("/no_think") == 1
    assert rendered.endswith(
        "/no_think<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_teacher_forcing_feeds_previous_reference_token_after_mismatch():
    calls: list[tuple[str, object]] = []

    class MismatchingSession:
        def prefill_top1(
            self,
            prompt_ids: list[int],
            *,
            corrupt: bool = False,
        ) -> int:
            calls.append(("prefill", list(prompt_ids)))
            return -1

        def decode_top1(self, token_id: int, *, corrupt: bool = False) -> int:
            calls.append(("decode", token_id))
            return -1

    references = [11, 22, 33, 44]
    predictions = teacher_forced_predictions(
        MismatchingSession,
        [1, 2, 3],
        references,
    )

    assert predictions == [-1, -1, -1, -1]
    assert [value for kind, value in calls if kind == "decode"] == references[:-1]


def test_teacher_forced_agreement_threshold_is_exactly_98_percent():
    assert Agreement(125, 128).ratio == pytest.approx(125 / 128)
    assert Agreement(125, 128).passed is False
    assert Agreement(126, 128).ratio == pytest.approx(126 / 128)
    assert Agreement(126, 128).passed is True


def test_sequential_batch_uses_all_four_rows_in_denominator():
    sessions_created = 0

    class ReferenceEchoSession:
        def prefill_top1(
            self,
            prompt_ids: list[int],
            *,
            corrupt: bool = False,
        ) -> int:
            value = int(prompt_ids[0])
            return value + int(corrupt)

        def decode_top1(self, token_id: int, *, corrupt: bool = False) -> int:
            return int(token_id) + 1 + int(corrupt)

    def factory() -> ReferenceEchoSession:
        nonlocal sessions_created
        sessions_created += 1
        return ReferenceEchoSession()

    prompts = [[start] for start in (10, 20, 30, 40)]
    references = [
        [start + offset for offset in range(8)]
        for start in (10, 20, 30, 40)
    ]
    result = sequential_batch_agreement(factory, prompts, references)

    assert sessions_created == 4
    assert result.agree == 4 * 8
    assert result.total == 4 * 8
    assert result.passed


def test_split_prefill_regression_catches_one_divergent_case():
    class DivergentPrefixSession:
        def prefill_top1(self, token_ids: list[int]) -> int:
            return int(token_ids[-1])

        def append_top1(self, token_ids: list[int]) -> int:
            divergence = 1 if token_ids[0] == 20 else 0
            return int(token_ids[-1]) + divergence

    result = split_prefill_regression(
        DivergentPrefixSession,
        prefix=[1, 2],
        suffixes=[[10, 11], [20, 21]],
        oracle_top1=[11, 21],
    )

    assert result.cases == 2
    assert result.identical == 1
    assert result.oracle_matches == 1
    assert result.passed is False


def _write_fake_snapshot(path: Path, *, dtype: str = "BF16") -> None:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}\n", encoding="utf-8")
    (path / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    item_size = {"BF16": 2, "F32": 4}[dtype]
    data_size = 6 * item_size
    header = json.dumps(
        {
            "weight": {
                "dtype": dtype,
                "shape": [2, 3],
                "data_offsets": [0, data_size],
            }
        },
        separators=(",", ":"),
    ).encode()
    (path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + bytes(data_size)
    )


def test_snapshot_commit_path_must_match_requested_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    revision = "a" * 40
    snapshot_path = (
        tmp_path
        / "models--Qwen--example"
        / "snapshots"
        / revision
    )
    _write_fake_snapshot(snapshot_path)
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(snapshot_path))

    snapshot = resolve_snapshot("Qwen/example", revision)

    assert snapshot.requested_revision == revision
    assert snapshot.revision == revision
    assert snapshot.precision == "BF16"
    assert snapshot.identity_policy == "huggingface_commit_dirname+sha256-v1"
    assert len(snapshot.manifest_sha256) == 64

    with pytest.raises(ValueError, match="revision identity mismatch"):
        resolve_snapshot("Qwen/example", "b" * 40)


def test_commit_named_arbitrary_directory_is_not_treated_as_cache_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    revision = "a" * 40
    snapshot_path = tmp_path / revision
    _write_fake_snapshot(snapshot_path)
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(snapshot_path))

    with pytest.raises(ValueError, match="requires the matching Hugging Face cache"):
        resolve_snapshot("Qwen/example", revision)


def test_arbitrary_local_snapshot_requires_matching_content_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    snapshot_path = tmp_path / "copied-model"
    _write_fake_snapshot(snapshot_path)
    digest, first_rows = snapshot_manifest(snapshot_path)
    repeated_digest, repeated_rows = snapshot_manifest(snapshot_path)
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(snapshot_path))

    assert (digest, first_rows) == (repeated_digest, repeated_rows)
    snapshot = resolve_snapshot("local/example", f"sha256:{digest}")
    assert snapshot.revision == f"sha256:{digest}"
    assert snapshot.identity_policy == "content_sha256-v1"

    with pytest.raises(ValueError, match="manifest mismatch"):
        resolve_snapshot("local/example", f"sha256:{'0' * 64}")


def test_snapshot_rejects_non_bf16_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    snapshot_path = tmp_path / "float32-copy"
    _write_fake_snapshot(snapshot_path, dtype="F32")
    digest, _rows = snapshot_manifest(snapshot_path)
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(snapshot_path))

    with pytest.raises(ValueError, match="requires BF16"):
        resolve_snapshot("local/example", f"sha256:{digest}")


def test_variant_installation_does_not_mutate_public_component_class():
    class PublicAttention:
        def __call__(self, x, mask=None, cache=None):
            return ("public", x.shape, mask, cache)

    class Layer:
        def __init__(self):
            self.self_attn = PublicAttention()

    class Model:
        def __init__(self):
            self.layers = [Layer(), Layer()]

    class FakeInput:
        shape = (1, 129, 4)

    runner = object.__new__(MlxRunner)
    runner.model = Model()
    runner._variant_spec = MLX_VARIANTS["fused-qkv-short-context"]()
    runner._instance_class_restores = []
    first = runner.model.layers[0].self_attn

    runner._install_variant()
    try:
        assert type(first) is not PublicAttention
        assert type(PublicAttention()) is PublicAttention
        assert first(FakeInput())[0] == "public"
    finally:
        runner._restore_variant_classes()

    assert type(first) is PublicAttention


class _ExternalComponent:
    def __call__(self, *args, **kwargs):
        return ("public", args, kwargs)


class _ExternalAttention(_ExternalComponent):
    def __init__(self):
        self.q_norm = _ExternalComponent()
        self.k_norm = _ExternalComponent()
        self.rope = _ExternalComponent()


class _ExternalLayer:
    def __init__(self):
        self.input_layernorm = _ExternalComponent()
        self.post_attention_layernorm = _ExternalComponent()
        self.self_attn = _ExternalAttention()
        self.mlp = _ExternalComponent()


class _ExternalModel:
    def __init__(self):
        self.model = SimpleNamespace(norm=_ExternalComponent())
        self.layers = [_ExternalLayer()]


class _ExternalMx:
    def __init__(self, events: list[str]):
        self.events = events

    def synchronize(self):
        self.events.append("synchronize")

    def clear_cache(self):
        self.events.append("clear_cache")


def _external_runner(
    variant: str,
    events: list[str] | None = None,
) -> MlxRunner:
    runner = object.__new__(MlxRunner)
    runner.variant = variant
    runner._variant_spec = MLX_VARIANTS[variant]()
    runner._instance_class_restores = []
    runner._external_candidate_cleanup = None
    runner.external_candidate_provenance = None
    runner.model = _ExternalModel()
    runner.mx = _ExternalMx(events if events is not None else [])
    return runner


def test_external_candidates_are_lazy_and_public_never_imports_them(
    monkeypatch: pytest.MonkeyPatch,
):
    imports: list[str] = []
    runner = _external_runner("public")
    monkeypatch.setattr(
        mlx_runner_module.importlib,
        "import_module",
        lambda name: imports.append(name),
    )

    runner._install_variant()
    runner._restore_variant_classes()

    assert imports == []


def test_external_install_uses_public_base_and_cleanup_precedes_restore(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    runner = _external_runner("fusion", events)
    target = runner.model.layers[0].mlp
    norm = runner.model.layers[0].input_layernorm
    target_public_class = type(target)
    norm_public_class = type(norm)

    def candidate_call(instance, *args, **kwargs):
        return ("candidate", instance, args, kwargs)

    def install(selected_runner):
        assert selected_runner is runner
        assert type(norm) is not norm_public_class
        selected_runner.install_private_call(target, candidate_call, "fusion_test")

        def cleanup():
            assert type(target) is not target_public_class
            assert type(norm) is not norm_public_class
            events.append("cleanup")

        return cleanup

    module = SimpleNamespace(
        __name__="enginetailor.models.mlx.candidate_fusion",
        CANDIDATE_VARIANT="fusion",
        install=install,
    )
    imports: list[str] = []

    def import_module(name):
        imports.append(name)
        return module

    monkeypatch.setattr(mlx_runner_module.importlib, "import_module", import_module)

    runner._install_variant()
    assert imports == ["enginetailor.models.mlx.candidate_fusion"]
    assert target()[0] == "candidate"
    assert runner.external_candidate_provenance["protocol_validated"] is True
    assert runner.external_candidate_provenance["cleanup_registered"] is True

    runner.close()

    assert events == ["cleanup", "synchronize", "clear_cache"]
    assert type(target) is target_public_class
    assert type(norm) is norm_public_class
    assert runner.model is None


def test_external_install_may_return_none(
    monkeypatch: pytest.MonkeyPatch,
):
    runner = _external_runner("attention-kv")
    module = SimpleNamespace(
        CANDIDATE_VARIANT="attention-kv",
        install=lambda selected_runner: (
            selected_runner.install_private_call(
                selected_runner.model.layers[0].self_attn,
                lambda _instance, *_args, **_kwargs: "candidate",
                "attention_kv_test",
            )
        ),
    )
    monkeypatch.setattr(
        mlx_runner_module.importlib,
        "import_module",
        lambda _name: module,
    )

    runner._install_variant()
    try:
        assert runner.external_candidate_provenance["cleanup_registered"] is False
        assert runner.model.layers[0].self_attn() == "candidate"
    finally:
        runner._restore_variant_classes()


def test_external_candidate_id_mismatch_restores_public_base(
    monkeypatch: pytest.MonkeyPatch,
):
    runner = _external_runner("attention-kv")
    norm = runner.model.layers[0].input_layernorm
    norm_public_class = type(norm)
    module = SimpleNamespace(
        CANDIDATE_VARIANT="fusion",
        install=lambda _runner: None,
    )
    monkeypatch.setattr(
        mlx_runner_module.importlib,
        "import_module",
        lambda _name: module,
    )

    with pytest.raises(RuntimeError, match="declares CANDIDATE_VARIANT"):
        runner._install_variant()

    assert type(norm) is norm_public_class
    assert runner._instance_class_restores == []


def test_external_install_failure_restores_every_private_class(
    monkeypatch: pytest.MonkeyPatch,
):
    runner = _external_runner("gemv-projection")
    target = runner.model.layers[0].mlp
    norm = runner.model.layers[0].input_layernorm
    target_public_class = type(target)
    norm_public_class = type(norm)

    def candidate_call(instance, *args, **kwargs):
        return ("candidate", instance, args, kwargs)

    def install(selected_runner):
        selected_runner.install_private_call(target, candidate_call, "partial")
        raise RuntimeError("synthetic install failure")

    module = SimpleNamespace(
        CANDIDATE_VARIANT="gemv-projection",
        install=install,
    )
    monkeypatch.setattr(
        mlx_runner_module.importlib,
        "import_module",
        lambda _name: module,
    )

    with pytest.raises(RuntimeError, match="synthetic install failure"):
        runner._install_variant()

    assert type(target) is target_public_class
    assert type(norm) is norm_public_class
    assert runner._instance_class_restores == []


def test_private_call_helper_never_mutates_global_component_class():
    runner = _external_runner("public")
    target = runner.model.layers[0].mlp
    public_class = type(target)

    def candidate_call(instance):
        return ("candidate", instance)

    runner.install_private_call(target, candidate_call, "local_only")
    try:
        assert type(target) is not public_class
        assert type(public_class()) is public_class
        assert target()[0] == "candidate"
    finally:
        runner._restore_variant_classes()

    assert type(target) is public_class


def test_private_call_assignment_failure_leaves_no_restore_entry():
    runner = _external_runner("public")
    restore_was_registered: list[bool] = []

    class RejectClassAssignment:
        def __setattr__(self, name, value):
            if name == "__class__":
                restore_was_registered.append(
                    bool(runner._instance_class_restores)
                    and runner._instance_class_restores[-1][0] is self
                )
                raise TypeError("synthetic __class__ assignment failure")
            object.__setattr__(self, name, value)

    target = RejectClassAssignment()

    with pytest.raises(TypeError, match="synthetic __class__ assignment"):
        runner.install_private_call(
            target,
            lambda _instance: "candidate",
            "immutable_target",
        )

    assert restore_was_registered == [True]
    assert runner._instance_class_restores == []
    assert type(target) is RejectClassAssignment


def test_cleanup_failure_still_restores_releases_and_synchronizes(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    runner = _external_runner("fusion", events)
    target = runner.model.layers[0].mlp
    norm = runner.model.layers[0].input_layernorm
    target_public_class = type(target)
    norm_public_class = type(norm)

    def install(selected_runner):
        selected_runner.install_private_call(
            target,
            lambda _instance, *_args, **_kwargs: "candidate",
            "cleanup_failure",
        )

        def cleanup():
            events.append("cleanup")
            raise RuntimeError("synthetic cleanup failure")

        return cleanup

    module = SimpleNamespace(
        CANDIDATE_VARIANT="fusion",
        install=install,
    )
    monkeypatch.setattr(
        mlx_runner_module.importlib,
        "import_module",
        lambda _name: module,
    )

    runner._install_variant()
    with pytest.raises(RuntimeError, match="synthetic cleanup failure"):
        runner.close()

    assert events == ["cleanup", "synchronize", "clear_cache"]
    assert type(target) is target_public_class
    assert type(norm) is norm_public_class
    assert runner.model is None
    assert runner._instance_class_restores == []


def test_environment_manifest_records_external_protocol_without_import(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(
        EXTERNAL_MLX_CANDIDATE_MODULES,
        "gemv-projection",
        "enginetailor.models.mlx.runner",
    )

    external = environment_manifest(mlx_variant="gemv-projection")
    built_in = environment_manifest(mlx_variant="public")
    provenance = external["external_candidate"]

    assert provenance["module"] == "enginetailor.models.mlx.runner"
    assert provenance["source_exists"] is True
    assert len(provenance["source_sha256"]) == 64
    assert provenance["candidate_variant_expected"] == "gemv-projection"
    assert provenance["install_entrypoint"] == "install(runner)"
    assert provenance["install_return"] == "cleanup callable or None"
    assert provenance["base_variant"] == "public"
    assert provenance["base_spec"] == {
        "oracle_rmsnorm": True,
        "oracle_rope": True,
    }
    assert provenance["global_class_patch_allowed"] is False
    assert "external_candidate" not in built_in


def test_negative_control_requires_two_executed_failed_stages():
    failed_main = Agreement(0, 128)
    failed_batch = Agreement(0, 32)
    passed_main = Agreement(126, 128)
    passed_batch = Agreement(32, 32)

    assert negative_control_convicted(failed_main, failed_batch)
    assert not negative_control_convicted(passed_main, failed_batch)
    assert not negative_control_convicted(failed_main, passed_batch)
    assert not negative_control_convicted(Agreement(0, 0), failed_batch)
    assert not negative_control_convicted(failed_main, Agreement(0, 0))


def test_benchmark_result_requires_five_raw_samples_and_their_median():
    samples = (2.5, 1.5, 4.0, 3.0, 2.0)
    median = statistics.median(samples)
    result = BenchmarkResult(
        samples_ms_per_token=samples,
        median_ms_per_token=median,
        tokens_per_second=1000.0 / median,
        peak_memory_bytes=None,
        timed_decode_tokens=127,
    )

    assert len(result.samples_ms_per_token) == 5
    assert result.median_ms_per_token == median
    validate_benchmark_result(result)

    with pytest.raises(ValueError, match="exactly 5 samples"):
        BenchmarkResult(
            samples_ms_per_token=(1.0, 2.0, 3.0, 4.0),
            median_ms_per_token=2.5,
            tokens_per_second=400.0,
            peak_memory_bytes=None,
            timed_decode_tokens=127,
        )
    with pytest.raises(ValueError, match="median_ms_per_token"):
        BenchmarkResult(
            samples_ms_per_token=samples,
            median_ms_per_token=99.0,
            tokens_per_second=1000.0 / 99.0,
            peak_memory_bytes=None,
            timed_decode_tokens=127,
        )


@pytest.mark.parametrize(
    ("roles", "wall_ms", "expected_mode"),
    [
        (
            {"sync_wait_ms": 6.0, "lazy_graph_build_ms": 2.0},
            10.0,
            "unattributed_remainder",
        ),
        (
            {"sync_wait_ms": 8.0, "lazy_graph_build_ms": 4.0},
            10.0,
            "normalized_overlapping_phases",
        ),
    ],
)
def test_profile_role_shares_reconcile_to_measured_wall(
    roles: dict[str, float],
    wall_ms: float,
    expected_mode: str,
):
    report = reconcile_role_shares(roles, wall_ms)

    assert report["reconciliation"] == expected_mode
    assert report["raw_role_total_ms_per_token"] == pytest.approx(sum(roles.values()))
    assert sum(
        row["reconciled_ms_per_token"] for row in report["roles"]
    ) == pytest.approx(wall_ms)
    assert sum(row["wall_share"] for row in report["roles"]) == pytest.approx(1.0)
    assert report["share_sum"] == pytest.approx(1.0)
