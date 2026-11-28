from __future__ import annotations

# ruff: noqa: E402
import os
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from enginetailor import serve_openai
from enginetailor.engine_plan import (
    DEEPGEMM_FP8_FEATURE,
    DEEPGEMM_SOURCE_SWIGLU_FEATURE,
    CapabilitySnapshot,
    GraphExecutionPlan,
    RuntimeOptions,
    PlanError,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.models.qwen3.graph_decode import BatchedGraphDecoder, GraphDecoder
from enginetailor.runtime import (
    DeploymentPolicy,
    FinishReason,
    GenerationCapabilities,
    GenerationRequest,
    OutputOptions,
    RuntimeContractError,
    SamplingParameters,
    StopConditions,
    StructuredOutput,
    TorchPagedKVStorage,
)
from enginetailor.serve_openai import ContinuousBatchEngine, Engine


def _graph_plan(**overrides) -> GraphExecutionPlan:
    values = {
        "prefill_mode": "graph",
        "batched_attention_backend": "sdpa",
        "use_decode_buckets": True,
        "use_exact_decode": False,
        "use_combined_kv": False,
        "allow_identical_fastpath": False,
        "use_attention_scale": True,
        "batched_prefill": False,
        "uniform_index": False,
        "batched_prefill_graph": False,
        "decode_bucket_sizes": (3, 5),
        "attention_scale_bucket_sizes": (4, 6),
        "ragged_workspace_mb": 7,
        "prefill_graph_cache_limit": 8,
        "overlap_debug": False,
    }
    values.update(overrides)
    return GraphExecutionPlan(**values)


def _execution_plan(
    *,
    capacity: int,
    max_len: int,
    values=None,
    model: str = "Qwen3-4B",
    revision: str = "",
    capabilities: CapabilitySnapshot | None = None,
):
    target = TargetSpec(
        model=model,
        revision=revision,
        hardware="SM100",
        workload="OpenAI serving",
        arch="qwen3",
        precision="bf16",
        device_kind="cuda",
        capacity=capacity,
        max_len=max_len,
        served_model_name="qwen3",
    )
    return compile_execution_plan(
        target,
        capabilities or CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict(values or {}),
    )


def test_graph_decoder_prefill_uses_plan_instead_of_conflicting_environment(
    monkeypatch,
) -> None:
    decoder = GraphDecoder.__new__(GraphDecoder)
    decoder.graph_plan = _graph_plan(prefill_mode="graph")
    decoder._prefill_graph = lambda _ids: "planned-graph"
    decoder._prefill_eager = lambda _ids: "eager"
    input_ids = types.SimpleNamespace(is_cuda=True)

    monkeypatch.setenv("ENGINETAILOR_PREFILL_ORACLE", "1")
    monkeypatch.setenv("ENGINETAILOR_PREFILL_EAGER", "1")
    assert decoder.prefill(input_ids) == "planned-graph"

    decoder.graph_plan = _graph_plan(prefill_mode="eager")
    monkeypatch.delenv("ENGINETAILOR_PREFILL_EAGER")
    monkeypatch.delenv("ENGINETAILOR_PREFILL_ORACLE")
    assert decoder.prefill(input_ids) == "eager"


def test_graph_decoder_oracle_selection_is_frozen_in_plan(monkeypatch) -> None:
    calls: list[str] = []
    model = types.SimpleNamespace(
        n_layers=0,
        n_kv=1,
        head_dim=1,
        device="cpu",
        dtype=torch.float32,
        forward=lambda _ids, _cache: (
            calls.append("oracle"),
            torch.tensor([[0.0, 1.0]]),
        )[1],
        forward_prefill=lambda _ids, _cache: (
            calls.append("candidate"),
            torch.tensor([[1.0, 0.0]]),
        )[1],
    )
    decoder = GraphDecoder.__new__(GraphDecoder)
    decoder.model = model
    decoder.max_len = 8
    decoder.graph_plan = _graph_plan(prefill_mode="oracle")
    decoder.k_buf = []
    decoder.v_buf = []

    monkeypatch.delenv("ENGINETAILOR_PREFILL_ORACLE", raising=False)
    assert decoder._prefill_eager(torch.tensor([1])) == 1
    assert calls == ["oracle"]


def test_batched_decoder_consumes_immutable_graph_plan(monkeypatch) -> None:
    model = types.SimpleNamespace(
        device="cpu",
        n_layers=1,
        n_kv=1,
        head_dim=1,
        dtype=torch.float32,
    )
    plan = _graph_plan()
    monkeypatch.setenv("ENGINETAILOR_DECODE_BUCKETS", "0")
    monkeypatch.setenv("ENGINETAILOR_KV_COMBINED", "1")
    monkeypatch.setenv("ENGINETAILOR_IDENTICAL_BATCH_FASTPATH", "1")
    monkeypatch.setenv("ENGINETAILOR_DECODE_BUCKET_SIZES", "2,7")

    decoder = BatchedGraphDecoder(model, 2, 8, graph_plan=plan)

    assert decoder.graph_plan is plan
    assert decoder.use_decode_buckets
    assert not decoder.use_combined_kv
    assert not decoder.allow_identical_fastpath
    assert decoder.use_attn_scale
    assert decoder._decode_bucket_sizes(1) == [3, 5, 8]
    assert decoder._attn_scale_bucket_sizes() == [4, 6, 8]

    monkeypatch.setenv("ENGINETAILOR_DECODE_BUCKET_SIZES", "1,2")
    assert decoder._decode_bucket_sizes(1) == [3, 5, 8]


def test_serve_prefill_binds_planned_attention_backend() -> None:
    planned_attention = object()
    logits = object()
    model = types.SimpleNamespace(
        forward_prefill_batched=mock.Mock(return_value=logits)
    )
    decoder = BatchedGraphDecoder.__new__(BatchedGraphDecoder)
    decoder.model = model
    decoder.graph_plan = _graph_plan(batched_prefill_graph=False)
    decoder._batched_prefill_attn = mock.Mock(return_value=planned_attention)
    input_ids = torch.zeros(2, 4, dtype=torch.long)
    tmp_k = [object()]
    tmp_v = [object()]

    assert decoder._serve_prefill_logits(input_ids, tmp_k, tmp_v) is logits
    decoder._batched_prefill_attn.assert_called_once_with(4, 2, cache=False)
    model.forward_prefill_batched.assert_called_once_with(
        input_ids,
        tmp_k,
        tmp_v,
        attn=planned_attention,
        lengths=None,
    )


def test_serve_prefill_graph_is_keyed_by_dynamic_admit_shape() -> None:
    planned_attention = object()
    logits = object()
    static_ids = mock.Mock()
    graph = mock.Mock()
    decoder = BatchedGraphDecoder.__new__(BatchedGraphDecoder)
    decoder.model = types.SimpleNamespace()
    decoder.graph_plan = _graph_plan(batched_prefill_graph=True)
    decoder._serve_prefill_graphs = {}
    decoder._batched_prefill_attn = mock.Mock(return_value=planned_attention)
    decoder._capture_serve_prefill_graph = mock.Mock(
        return_value=(static_ids, None, graph, logits)
    )
    input_ids = types.SimpleNamespace(shape=(3, 7), is_cuda=True)

    assert decoder._serve_prefill_logits(input_ids, [], []) is logits
    assert decoder._serve_prefill_logits(input_ids, [], []) is logits

    decoder._capture_serve_prefill_graph.assert_called_once_with(
        input_ids,
        [],
        [],
        attn=planned_attention,
        lengths=None,
    )
    assert decoder._serve_prefill_graphs[(3, 7, False)][-1] is logits
    assert static_ids.copy_.call_count == 2
    assert graph.replay.call_count == 2


def test_serve_prefill_graph_cache_limit_falls_back_without_caching_attention() -> None:
    captured_attention = object()
    eager_attention = object()
    captured_logits = object()
    eager_logits = object()
    static_ids = mock.Mock()
    graph = mock.Mock()
    model = types.SimpleNamespace(
        forward_prefill_batched=mock.Mock(return_value=eager_logits)
    )
    decoder = BatchedGraphDecoder.__new__(BatchedGraphDecoder)
    decoder.model = model
    decoder.graph_plan = _graph_plan(
        batched_prefill_graph=True,
        prefill_graph_cache_limit=1,
    )
    decoder._serve_prefill_graphs = {}
    decoder._batched_prefill_attn = mock.Mock(
        side_effect=(captured_attention, eager_attention)
    )
    decoder._capture_serve_prefill_graph = mock.Mock(
        return_value=(static_ids, None, graph, captured_logits)
    )
    first_ids = types.SimpleNamespace(shape=(1, 4), is_cuda=True)
    overflow_ids = types.SimpleNamespace(shape=(2, 5), is_cuda=True)
    tmp_k = [object()]
    tmp_v = [object()]

    assert decoder._serve_prefill_logits(first_ids, tmp_k, tmp_v) is captured_logits
    assert decoder._serve_prefill_logits(overflow_ids, tmp_k, tmp_v) is eager_logits

    decoder._capture_serve_prefill_graph.assert_called_once()
    assert tuple(decoder._serve_prefill_graphs) == ((1, 4, False),)
    assert decoder._batched_prefill_attn.call_args_list == [
        mock.call(4, 1, cache=True),
        mock.call(5, 2, cache=False),
    ]
    model.forward_prefill_batched.assert_called_once_with(
        overflow_ids,
        tmp_k,
        tmp_v,
        attn=eager_attention,
        lengths=None,
    )


def test_b1_prefill_graph_cache_limit_falls_back_to_eager() -> None:
    static_ids = mock.Mock()
    graph = mock.Mock()
    captured_logits = torch.tensor([[0.0, 1.0]])
    decoder = GraphDecoder.__new__(GraphDecoder)
    decoder.graph_plan = _graph_plan(prefill_graph_cache_limit=1)
    decoder._prefill_graphs = {}
    decoder._capture_prefill_graph = mock.Mock(
        return_value=(static_ids, graph, captured_logits)
    )
    decoder._prefill_eager = mock.Mock(return_value=7)
    first_ids = torch.arange(4)
    overflow_ids = torch.arange(5)

    assert decoder._prefill_graph(first_ids) == 1
    assert decoder._prefill_graph(first_ids) == 1
    assert decoder._prefill_graph(overflow_ids) == 7

    decoder._capture_prefill_graph.assert_called_once_with(4)
    decoder._prefill_eager.assert_called_once_with(overflow_ids)
    assert tuple(decoder._prefill_graphs) == (4,)
    assert static_ids.copy_.call_count == 2
    assert graph.replay.call_count == 2


def test_compiled_prefill_graph_cache_limit_tracks_prefill_mode() -> None:
    planned_graph = _execution_plan(capacity=1, max_len=16)
    planned_eager = _execution_plan(
        capacity=1,
        max_len=16,
        values={"ENGINETAILOR_PREFILL_EAGER": "1"},
    )

    assert planned_graph.graph.prefill_mode == "graph"
    assert not planned_graph.graph.batched_prefill_graph
    assert planned_graph.graph.prefill_graph_cache_limit == 8
    assert planned_eager.graph.prefill_mode == "eager"
    assert planned_eager.graph.prefill_graph_cache_limit == 0


def test_plan_aware_qwen_singleton_uses_planned_batched_prefill_path() -> None:
    plan = _execution_plan(
        capacity=2,
        max_len=8,
        values={"ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "0"},
    )
    prompt = torch.arange(5)
    runtime = ContinuousBatchEngine.__new__(ContinuousBatchEngine)
    runtime.execution_plan = plan
    runtime.qwen_two_graph = types.SimpleNamespace(
        try_prefill=mock.Mock(return_value=None)
    )
    runtime.dec = types.SimpleNamespace(
        prefill_slots=mock.Mock(return_value=[(5, 17)]),
        prefill_slot=mock.Mock(side_effect=AssertionError("legacy fallback ran")),
    )

    assert runtime._prefill_one(1, prompt) == (5, 17)
    runtime.qwen_two_graph.try_prefill.assert_called_once_with(1, prompt)
    runtime.dec.prefill_slots.assert_called_once_with([1], [prompt])
    runtime.dec.prefill_slot.assert_not_called()


def test_plan_aware_qwen_oracle_singleton_stays_on_oracle_path() -> None:
    plan = _execution_plan(
        capacity=2,
        max_len=8,
        values={
            "ENGINETAILOR_PREFILL_ORACLE": "1",
            "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "0",
        },
    )
    prompt = torch.arange(5)
    runtime = ContinuousBatchEngine.__new__(ContinuousBatchEngine)
    runtime.execution_plan = plan
    runtime.qwen_two_graph = None
    runtime.dec = types.SimpleNamespace(
        prefill_slots=mock.Mock(side_effect=AssertionError("candidate path ran")),
        prefill_slot=mock.Mock(return_value=(5, 19)),
    )

    assert runtime._prefill_one(1, prompt) == (5, 19)
    runtime.dec.prefill_slot.assert_called_once_with(
        1,
        prompt,
        use_forward_prefill=False,
    )
    runtime.dec.prefill_slots.assert_not_called()


def test_continuous_batch_plan_does_not_project_policy_into_environment(
    monkeypatch,
) -> None:
    plan = _execution_plan(
        capacity=2,
        max_len=8,
        values={
            "ENGINETAILOR_SERVE_BATCHED_PREFILL": "0",
            "ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP": "0",
            "ENGINETAILOR_SERVE_PAD_BUCKET": "0",
            "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "0",
        },
    )
    for name in (
        "ENGINETAILOR_IDENTICAL_BATCH_FASTPATH",
        "ENGINETAILOR_UNIFORM_INDEX",
        "ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE",
    ):
        monkeypatch.delenv(name, raising=False)

    captured = {}

    class FakeDecoder:
        def __init__(self, _model, _capacity, _max_len, *, graph_plan):
            captured["graph_plan"] = graph_plan
            self.uniform_index_decode = True
            self.identical_batch = True

        def capture(self, _firsts):
            captured["capture"] = True

    fake_thread = mock.Mock()
    fake_model = types.SimpleNamespace(device="cpu")
    with (
        mock.patch("enginetailor.serve_openai.BatchedGraphDecoder", FakeDecoder),
        mock.patch("enginetailor.serve_openai.threading.Thread", return_value=fake_thread),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        runtime = ContinuousBatchEngine(
            fake_model,
            types.SimpleNamespace(),
            set(),
            2,
            8,
            execution_plan=plan,
        )

    assert captured == {"graph_plan": plan.graph, "capture": True}
    assert runtime.execution_plan is plan
    assert not runtime.use_batched_prefill
    assert not runtime.use_retire_overlap
    assert fake_thread.start.call_count == 1
    for name in (
        "ENGINETAILOR_IDENTICAL_BATCH_FASTPATH",
        "ENGINETAILOR_UNIFORM_INDEX",
        "ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE",
    ):
        assert name not in os.environ


def test_contiguous_executor_consumes_unified_prefill_and_cancel_actions() -> None:
    plan = _execution_plan(
        capacity=2,
        max_len=16,
        values={
            "ENGINETAILOR_SERVE_BATCHED_PREFILL": "0",
            "ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP": "0",
            "ENGINETAILOR_SERVE_PAD_BUCKET": "0",
            "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "0",
        },
    )

    class FakeDecoder:
        def __init__(self, _model, _capacity, _max_len, *, graph_plan):
            self.uniform_index_decode = False
            self.identical_batch = False

        def capture(self, _firsts):
            return None

        def prefill_slots(self, slots, prompts):
            return [(int(prompt.numel()), 7) for prompt in prompts]

    tokenizer = types.SimpleNamespace(
        encode=lambda text: types.SimpleNamespace(
            ids=[int(value) for value in text.split(",")]
        ),
        decode=lambda ids, **_kwargs: str(ids[0]),
    )
    fake_thread = mock.Mock()
    with (
        mock.patch("enginetailor.serve_openai.BatchedGraphDecoder", FakeDecoder),
        mock.patch("enginetailor.serve_openai.threading.Thread", return_value=fake_thread),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        runtime = ContinuousBatchEngine(
            types.SimpleNamespace(device="cpu"),
            tokenizer,
            set(),
            2,
            16,
            execution_plan=plan,
        )
    runtime.configure_policy(
        DeploymentPolicy(max_queue_size=2, priority_levels=2)
    )
    runtime._waiting = []
    runtime._available = {}

    completed = runtime.submit_request(
        GenerationRequest("complete", "1,2,3", 1, priority=1)
    )
    runtime._admit()
    assert completed.get_nowait() == ("7", "length")
    assert completed.get_nowait() is runtime._SENTINEL
    assert runtime.scheduler.request_count == 0

    cancelled = runtime.submit_request(
        GenerationRequest("cancel", "4,5", 2)
    )
    assert runtime.cancel("cancel")
    runtime._admit()
    assert cancelled.get_nowait() == ("", "cancelled")
    assert cancelled.get_nowait() is runtime._SENTINEL
    assert runtime.scheduler.request_count == 0


def test_engine_binds_same_plan_to_model_and_b1_graph() -> None:
    plan = _execution_plan(
        capacity=1,
        max_len=16,
        values={"ENGINETAILOR_LLAMA_DECODE": "eager"},
    )
    captured = {}

    class FakeQwen3:
        def __init__(self, _cfg, _weights, device, *, model_plan):
            captured["model_plan"] = model_plan
            self.device = device
            self.forward_static = object()

    with (
        mock.patch.dict(
            os.environ,
            {"ENGINETAILOR_LLAMA_DECODE": "ambient-conflict"},
            clear=False,
        ),
        mock.patch(
            "enginetailor.serve_openai.load_hf",
            return_value=({}, {}),
        ),
        mock.patch("enginetailor.models.qwen3.model.Qwen3", FakeQwen3),
        mock.patch(
            "enginetailor.serve_openai.Tokenizer.from_file",
            return_value=types.SimpleNamespace(),
        ),
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=plan.capabilities,
        ),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        engine = Engine(
            "qwen3",
            "/models/Qwen3-4B",
            16,
            1,
            capabilities=plan.capabilities,
            execution_plan=plan,
        )
        assert os.environ["ENGINETAILOR_LLAMA_DECODE"] == "eager"
        assert engine.execution_plan is plan
        assert engine.model_artifact_id == "Qwen3-4B"
        assert engine.model_id == "qwen3"
        assert captured["model_plan"] is plan.model
        assert not engine._b1_graph_enabled()
        os.environ["ENGINETAILOR_LLAMA_DECODE"] = "graph"
        assert not engine._b1_graph_enabled()
        engine.gpu_pool.shutdown(wait=True)


def test_engine_constructs_paged_storage_only_from_execution_plan() -> None:
    plan = _execution_plan(
        capacity=1,
        max_len=33,
        values={
            "ENGINETAILOR_KV_LAYOUT": "paged",
            "ENGINETAILOR_KV_PAGE_SIZE": "16",
            "ENGINETAILOR_SERVE_CBATCH": "0",
        },
    )
    captured = {}

    class FakeQwen3:
        def __init__(self, _cfg, _weights, device, *, model_plan):
            self.device = device
            self.model_plan = model_plan
            self.n_layers = 2
            self.n_kv = 1
            self.head_dim = 4
            self.dtype = torch.float32
            self.forward_static = object()

    class FakePagedStorage:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.closed = False

        def close(self):
            self.closed = True

    with (
        mock.patch("enginetailor.serve_openai.load_hf", return_value=({}, {})),
        mock.patch("enginetailor.models.qwen3.model.Qwen3", FakeQwen3),
        mock.patch(
            "enginetailor.runtime.torch_paged_kv.TorchPagedKVStorage",
            FakePagedStorage,
        ),
        mock.patch(
            "enginetailor.serve_openai.Tokenizer.from_file",
            return_value=types.SimpleNamespace(),
        ),
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=plan.capabilities,
        ),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        engine = Engine.from_plan(plan, model_dir="/models/Qwen3-4B")

    assert captured == {
        "n_layers": 2,
        "capacity_pages": 3,
        "page_size": 16,
        "n_kv_heads": 1,
        "head_dim": 4,
        "device": "cuda",
        "dtype": torch.float32,
        "direct_decode": False,
    }
    assert not engine._b1_graph_enabled()
    engine.close()
    assert engine.paged_kv_storage.closed


def test_engine_binds_flashinfer_paged_decode_only_from_execution_plan() -> None:
    plan = _execution_plan(
        capacity=1,
        max_len=33,
        capabilities=CapabilitySnapshot(device_kind="cuda", flashinfer=True),
        values={
            "ENGINETAILOR_KV_LAYOUT": "paged",
            "ENGINETAILOR_KV_PAGE_SIZE": "16",
            "ENGINETAILOR_KV_ATTENTION_BACKEND": "flashinfer",
            "ENGINETAILOR_SERVE_CBATCH": "0",
        },
    )
    captured = {}

    class FakeQwen3:
        def __init__(self, _cfg, _weights, device, *, model_plan):
            self.device = device
            self.model_plan = model_plan
            self.n_layers = 2
            self.n_heads = 8
            self.n_kv = 2
            self.head_dim = 128
            self.dtype = torch.bfloat16
            self.forward_static = object()

    class FakePagedStorage:
        def __init__(self, **kwargs):
            captured["storage"] = kwargs
            self.closed = False

        def bind_decode_backend(self, name, **kwargs):
            captured["backend"] = (name, kwargs)

        def close(self):
            self.closed = True

    with (
        mock.patch("enginetailor.serve_openai.load_hf", return_value=({}, {})),
        mock.patch("enginetailor.models.qwen3.model.Qwen3", FakeQwen3),
        mock.patch(
            "enginetailor.runtime.torch_paged_kv.TorchPagedKVStorage",
            FakePagedStorage,
        ),
        mock.patch(
            "enginetailor.serve_openai.Tokenizer.from_file",
            return_value=types.SimpleNamespace(),
        ),
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=plan.capabilities,
        ),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        engine = Engine.from_plan(plan, model_dir="/models/Qwen3-4B")

    assert captured == {
        "storage": {
            "n_layers": 2,
            "capacity_pages": 3,
            "page_size": 16,
            "n_kv_heads": 2,
            "head_dim": 128,
            "device": "cuda",
            "dtype": torch.bfloat16,
            "direct_decode": True,
        },
        "backend": ("flashinfer", {"num_qo_heads": 8, "max_pages": 3}),
    }
    assert not engine._b1_graph_enabled()
    engine.close()
    assert engine.paged_kv_storage.closed


def test_engine_binds_reference_paged_decode_only_from_execution_plan() -> None:
    plan = _execution_plan(
        capacity=1,
        max_len=33,
        values={
            "ENGINETAILOR_KV_LAYOUT": "paged",
            "ENGINETAILOR_KV_ATTENTION_BACKEND": "reference",
            "ENGINETAILOR_SERVE_CBATCH": "0",
        },
    )
    captured = {}

    class FakeQwen3:
        def __init__(self, _cfg, _weights, device, *, model_plan):
            self.n_layers = 2
            self.n_heads = 8
            self.n_kv = 2
            self.head_dim = 128
            self.dtype = torch.bfloat16
            self.forward_static = object()

    class FakePagedStorage:
        def __init__(self, **kwargs):
            captured["storage"] = kwargs
            self.closed = False

        def bind_decode_backend(self, name, **kwargs):
            captured["backend"] = (name, kwargs)

        def close(self):
            self.closed = True

    with (
        mock.patch("enginetailor.serve_openai.load_hf", return_value=({}, {})),
        mock.patch("enginetailor.models.qwen3.model.Qwen3", FakeQwen3),
        mock.patch(
            "enginetailor.runtime.torch_paged_kv.TorchPagedKVStorage",
            FakePagedStorage,
        ),
        mock.patch(
            "enginetailor.serve_openai.Tokenizer.from_file",
            return_value=types.SimpleNamespace(),
        ),
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=plan.capabilities,
        ),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        engine = Engine.from_plan(plan, model_dir="/models/Qwen3-4B")

    assert captured["storage"]["direct_decode"] is True
    assert captured["backend"] == (
        "reference",
        {"num_qo_heads": 8, "max_pages": 3},
    )
    engine.close()


def test_engine_routes_paged_capacity_to_shared_continuous_scheduler() -> None:
    plan = _execution_plan(
        capacity=2,
        max_len=33,
        values={"ENGINETAILOR_KV_LAYOUT": "paged"},
    )
    captured = {}

    class FakeQwen3:
        def __init__(self, _cfg, _weights, device, *, model_plan):
            self.device = device
            self.model_plan = model_plan
            self.n_layers = 1
            self.n_heads = 2
            self.n_kv = 1
            self.head_dim = 4
            self.dtype = torch.float32

        def forward_prefill(self, _ids, _cache):
            return torch.zeros(1, 2)

    class FakePagedStorage:
        def __init__(self, **kwargs):
            captured["storage"] = kwargs
            self.closed = False

        def close(self):
            self.closed = True

    class FakePagedScheduler:
        def __init__(self, **kwargs):
            captured["scheduler"] = kwargs
            self.closed = False

        def close(self):
            self.closed = True

    tokenizer = types.SimpleNamespace()
    with (
        mock.patch("enginetailor.serve_openai.load_hf", return_value=({}, {})),
        mock.patch("enginetailor.models.qwen3.model.Qwen3", FakeQwen3),
        mock.patch(
            "enginetailor.runtime.torch_paged_kv.TorchPagedKVStorage",
            FakePagedStorage,
        ),
        mock.patch(
            "enginetailor.runtime.paged_scheduler.PagedContinuousBatchEngine",
            FakePagedScheduler,
        ),
        mock.patch(
            "enginetailor.serve_openai.Tokenizer.from_file",
            return_value=tokenizer,
        ),
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=plan.capabilities,
        ),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        engine = Engine.from_plan(plan, model_dir="/models/Qwen3-4B")

    assert captured["scheduler"]["storage"] is engine.paged_kv_storage
    assert captured["scheduler"]["capacity"] == 2
    assert captured["scheduler"]["prefix_cache"] is True
    assert captured["scheduler"]["forward"].__self__ is engine.model
    engine.close()
    assert engine.cbatch.closed
    assert engine.paged_kv_storage.closed


def test_serialized_engine_reuses_page_aligned_prefix_without_tensor_copy() -> None:
    storage = TorchPagedKVStorage(
        n_layers=1,
        capacity_pages=4,
        page_size=16,
        n_kv_heads=1,
        head_dim=1,
        device="cpu",
        dtype=torch.float32,
    )

    class FakeModel:
        n_layers = 1
        n_kv = 1
        head_dim = 1
        dtype = torch.float32

        def __init__(self):
            self.calls = []

        def forward(self, input_ids, cache):
            self.calls.append(int(input_ids.numel()))
            values = input_ids.to(torch.float32).reshape(-1, 1, 1)
            cache.append(0, values, values)
            cache.advance(int(input_ids.numel()))
            logits = torch.zeros(1, 4)
            logits[0, 2] = 1
            return logits

    engine = Engine.__new__(Engine)
    engine.model = FakeModel()
    engine.device = "cpu"
    engine.max_len = 64
    engine.arch = "qwen3"
    engine.eos_ids = set()
    engine.cbatch = None
    engine.paged_kv_storage = storage
    engine.paged_kv_prefix_hits = 0
    engine.paged_kv_prefix_tokens = 0
    engine.b1_graph_requests = 0
    engine.b1_graph_replays = 0
    engine.b1_eager_requests = 0
    engine.eager_decode_forward_calls = 0
    engine.execution_plan = types.SimpleNamespace(
        serve=types.SimpleNamespace(serialized_decode_graph=False),
        kv_cache=types.SimpleNamespace(prefix_cache=True, page_size=16),
    )
    engine.tok = types.SimpleNamespace(
        encode=lambda _text: types.SimpleNamespace(ids=list(range(17))),
        decode=lambda ids, **_kwargs: str(ids[0]),
    )

    assert list(engine.generate_tokens("prompt", 1)) == [("2", "length")]
    assert list(engine.generate_tokens("prompt", 1)) == [("2", "length")]
    assert engine.model.calls == [17, 1]
    assert engine.paged_kv_prefix_hits == 1
    assert engine.paged_kv_prefix_tokens == 16
    storage.close()
    storage.runtime.assert_consistent()


def test_serialized_eager_engine_executes_reference_generation_contract() -> None:
    class FakeModel:
        n_layers = 1
        n_kv = 1
        head_dim = 1
        dtype = torch.float32
        vocab_size = 5

        def __init__(self):
            self.calls = 0

        def forward(self, _input_ids, _cache):
            token_id = (1, 2, 3)[self.calls]
            self.calls += 1
            logits = torch.full((1, 5), -10.0)
            logits[0, token_id] = 10.0
            return logits

    pieces = {1: "hello S", 2: "TO", 3: "Ptail"}
    engine = Engine.__new__(Engine)
    engine.model = FakeModel()
    engine.device = "cpu"
    engine.max_len = 64
    engine.arch = "qwen3"
    engine.eos_ids = set()
    engine.cbatch = None
    engine.paged_kv_storage = None
    engine.paged_kv_prefix_hits = 0
    engine.paged_kv_prefix_tokens = 0
    engine.b1_graph_requests = 0
    engine.b1_graph_replays = 0
    engine.b1_eager_requests = 0
    engine.eager_decode_forward_calls = 0
    engine.execution_plan = types.SimpleNamespace(
        serve=types.SimpleNamespace(serialized_decode_graph=False),
        kv_cache=types.SimpleNamespace(prefix_cache=False, page_size=16),
    )
    engine.tok = types.SimpleNamespace(
        encode=lambda _text: types.SimpleNamespace(ids=[10, 11]),
        decode=lambda ids, **_kwargs: pieces.get(ids[0], f"token-{ids[0]}"),
    )

    request = GenerationRequest(
        "native-reference",
        "prompt",
        3,
        sampling=SamplingParameters(temperature=0.7, top_k=1, seed=9),
        stop=StopConditions(text=("STOP",)),
        output=OutputOptions(top_logprobs=2, include_usage=True),
        trace_id="trace-native-reference",
    )
    assert engine.generation_capabilities() == GenerationCapabilities(
        sampling=True,
        token_stop=True,
        text_stop=True,
        max_top_logprobs=5,
        usage=True,
    )
    assert engine.generation_capabilities().unsupported(request) == ()
    events = list(engine.generate_request(request))

    assert [event.token_id for event in events] == [1, 2, 3]
    assert "".join(event.text for event in events) == "hello "
    assert [event.finish_reason for event in events] == [
        None,
        None,
        FinishReason.STOP,
    ]
    assert all(event.logprobs is not None for event in events)
    assert all(len(event.logprobs.alternatives) == 2 for event in events)
    assert events[-1].usage.total_tokens == 5
    assert events[-1].usage.cached_prompt_tokens == 0
    assert events[-1].trace_id == request.trace_id
    assert engine.eager_decode_forward_calls == 3

    class FakeOutput:
        def __init__(self):
            self.items = iter(
                [("batched", "length"), ContinuousBatchEngine._SENTINEL]
            )

        def get(self, *, timeout):
            assert timeout == 0.1
            return next(self.items)

    class FakeContinuous:
        def __init__(self):
            self.requests = []

        def submit_request(self, submitted):
            self.requests.append(submitted)
            return FakeOutput()

    engine.cbatch = FakeContinuous()
    assert engine.generation_capabilities() == GenerationCapabilities()
    legacy = GenerationRequest("continuous-greedy", "prompt", 1)
    legacy_events = list(engine.generate_request(legacy))
    assert engine.cbatch.requests == [legacy]
    assert [(event.text, event.finish_reason) for event in legacy_events] == [
        ("batched", FinishReason.LENGTH)
    ]
    engine.cbatch = None

    structured = GenerationRequest(
        "structured",
        "prompt",
        1,
        output=OutputOptions(
            structured=StructuredOutput("json_object", "{}"),
        ),
    )
    with pytest.raises(RuntimeContractError, match="constraint executor"):
        list(engine.generate_request(structured))

    engine.cbatch = object()
    sampled = GenerationRequest(
        "continuous-sampling",
        "prompt",
        1,
        sampling=SamplingParameters(temperature=0.7, top_k=1),
    )
    with pytest.raises(RuntimeContractError, match="logits-capable"):
        list(engine.generate_request(sampled))


@pytest.mark.parametrize(
    "model_path",
    ("enginetailor.models.qwen3.model.Qwen3", "enginetailor.models.llama.model.Llama"),
)
def test_qwen_and_llama_candidate_decode_consume_paged_view_directly(
    model_path: str,
) -> None:
    module_name, class_name = model_path.rsplit(".", 1)
    model_class = getattr(__import__(module_name, fromlist=[class_name]), class_name)
    model = model_class.__new__(model_class)
    model.scale = 0.25
    expected = object()

    class FakePagedView:
        def decode_attention(self, query, *, scale):
            assert query.shape == (1, 2, 4)
            assert scale == 0.25
            return expected

    view = FakePagedView()
    query = torch.zeros(1, 2, 4)
    assert model._attn_prefill(query, view, view) is expected


def test_llama_engine_uses_the_same_plan_aware_construction_boundary() -> None:
    target = TargetSpec(
        model="Llama-3.1-8B",
        hardware="SM100",
        workload="OpenAI serving",
        arch="llama",
        precision="bf16",
        device_kind="cuda",
        capacity=1,
        max_len=32,
        served_model_name="llama",
    )
    capabilities = CapabilitySnapshot(device_kind="cuda")
    plan = compile_execution_plan(
        target,
        capabilities,
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_LLAMA_DECODE": "eager",
                "ENGINETAILOR_LLAMA_NORM": "reference",
                "ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE": "0",
            }
        ),
    )
    captured = {}

    class FakeLlama:
        def __init__(
            self,
            _cfg,
            _weights,
            device,
            *,
            model_plan,
            graph_plan,
        ):
            captured["model_plan"] = model_plan
            captured["graph_plan"] = graph_plan
            self.device = device
            self.forward_static = object()

    with (
        mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_LLAMA_DECODE": "graph",
                "ENGINETAILOR_LLAMA_NORM": "flashinfer",
                "ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE": "1",
            },
            clear=False,
        ),
        mock.patch("enginetailor.serve_openai.load_hf", return_value=({}, {})),
        mock.patch("enginetailor.models.llama.model.Llama", FakeLlama),
        mock.patch(
            "enginetailor.serve_openai.Tokenizer.from_file",
            return_value=types.SimpleNamespace(),
        ),
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=capabilities,
        ),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        engine = Engine.from_plan(plan, model_dir="/models/Llama-3.1-8B")
        assert engine.execution_plan is plan
        assert engine.model_id == "llama"
        assert captured == {
            "model_plan": plan.model,
            "graph_plan": plan.graph,
        }
        assert os.environ["ENGINETAILOR_LLAMA_DECODE"] == "eager"
        assert os.environ["ENGINETAILOR_LLAMA_NORM"] == "reference"
        assert os.environ["ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE"] == "0"
        assert not engine._b1_graph_enabled()
        os.environ["ENGINETAILOR_LLAMA_DECODE"] = "graph"
        assert not engine._b1_graph_enabled()
        engine.gpu_pool.shutdown(wait=True)


def test_engine_legacy_lane_preserves_qwen_v1_environment_semantics() -> None:
    captured = {}

    class FakeQwen3:
        def __init__(self, _cfg, _weights, device, *, model_plan=None):
            captured["model_plan"] = model_plan
            self.device = device

    with (
        mock.patch.dict(
            os.environ,
            {"ENGINETAILOR_MLP_BACKEND": "native-swiglu"},
            clear=False,
        ),
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            side_effect=AssertionError("legacy V1 must not probe a V2 target"),
        ),
        mock.patch(
            "enginetailor.serve_openai.compile_execution_plan",
            side_effect=AssertionError("legacy V1 must not compile a V2 plan"),
        ),
        mock.patch(
            "enginetailor.serve_openai.load_hf",
            return_value=({}, {}),
        ),
        mock.patch("enginetailor.models.qwen3.model.Qwen3", FakeQwen3),
        mock.patch(
            "enginetailor.serve_openai.Tokenizer.from_file",
            return_value=types.SimpleNamespace(),
        ),
        mock.patch("enginetailor.serve_openai.torch.cuda.synchronize"),
    ):
        engine = Engine.from_runtime_environment(
            "qwen3",
            "/models/Qwen3-4B",
            16,
            1,
        )
        assert engine.execution_plan is None
        assert captured["model_plan"] is None
        assert os.environ["ENGINETAILOR_MLP_BACKEND"] == "native-swiglu"
        engine.gpu_pool.shutdown(wait=True)


def test_engine_rejects_plan_for_different_model_or_capabilities() -> None:
    plan = _execution_plan(capacity=1, max_len=16)

    with (
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=plan.capabilities,
        ),
        pytest.raises(PlanError, match="model does not match"),
    ):
        Engine(
            "qwen3",
            "/models/Different-Qwen",
            16,
            1,
            capabilities=plan.capabilities,
            execution_plan=plan,
        )

    with (
        mock.patch(
            "enginetailor.serve_openai._detect_cuda_capabilities",
            return_value=plan.capabilities,
        ),
        pytest.raises(PlanError, match="capabilities.*disagree"),
    ):
        Engine(
            "qwen3",
            "/models/Qwen3-4B",
            16,
            1,
            capabilities=CapabilitySnapshot(
                device_kind="cuda",
                flashinfer=True,
            ),
            execution_plan=plan,
        )


def test_capability_comparison_preserves_old_v1_plan_compatibility() -> None:
    old_plan = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(("compute_capability", "10.0"),),
    )
    observed = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            ("compute_capability", "10.0"),
            (DEEPGEMM_FP8_FEATURE, "1"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )
    assert serve_openai._capability_snapshots_match(old_plan, observed)

    new_plan = observed
    drifted = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            ("compute_capability", "10.0"),
            (DEEPGEMM_FP8_FEATURE, "0"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )
    assert not serve_openai._capability_snapshots_match(new_plan, drifted)

    different_hardware = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            ("compute_capability", "9.0"),
            (DEEPGEMM_FP8_FEATURE, "1"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )
    assert not serve_openai._capability_snapshots_match(
        old_plan,
        different_hardware,
    )


def test_capability_comparison_ignores_only_unrecorded_feature_markers() -> None:
    partial_plan = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            ("compute_capability", "10.0"),
            (DEEPGEMM_FP8_FEATURE, "1"),
        ),
    )
    observed = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            ("compute_capability", "10.0"),
            (DEEPGEMM_FP8_FEATURE, "1"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )
    assert serve_openai._capability_snapshots_match(partial_plan, observed)

    drifted = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            ("compute_capability", "10.0"),
            (DEEPGEMM_FP8_FEATURE, "0"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )
    assert not serve_openai._capability_snapshots_match(partial_plan, drifted)


def test_huggingface_snapshot_model_and_revision_binding(tmp_path) -> None:
    commit = "0123456789abcdef0123456789abcdef01234567"
    snapshot = tmp_path / "models--Qwen--Qwen3-4B" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(
        (f'{{"_name_or_path": "Qwen/Qwen3-4B", "_commit_hash": "{commit}"}}'),
        encoding="utf-8",
    )

    canonical, aliases, revision = serve_openai._model_artifact_binding(str(snapshot))

    assert canonical == "Qwen/Qwen3-4B"
    assert {"Qwen/Qwen3-4B", "Qwen3-4B"} <= aliases
    assert revision == commit
    target = _execution_plan(
        capacity=1,
        max_len=16,
        model="Qwen/Qwen3-4B",
        revision=commit[:12],
    ).target
    serve_openai._validate_model_binding(
        target,
        aliases=aliases,
        discovered_revision=revision,
    )

    wrong_revision = _execution_plan(
        capacity=1,
        max_len=16,
        model="Qwen/Qwen3-4B",
        revision="deadbeef",
    ).target
    with pytest.raises(PlanError, match="revision does not match"):
        serve_openai._validate_model_binding(
            wrong_revision,
            aliases=aliases,
            discovered_revision=revision,
        )
    with pytest.raises(PlanError, match="does not expose a verifiable"):
        serve_openai._validate_model_binding(
            target,
            aliases=aliases,
            discovered_revision="",
        )

    conflicting_inline_revision = _execution_plan(
        capacity=1,
        max_len=16,
        model="Qwen/Qwen3-4B@deadbeef",
        revision=commit,
    ).target
    with pytest.raises(PlanError, match="model@revision disagrees"):
        serve_openai._validate_model_binding(
            conflicting_inline_revision,
            aliases=aliases,
            discovered_revision=revision,
        )


def test_cuda_capability_probe_records_exact_runtime_attributes() -> None:
    detected = CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=True,
        sgl_kernel=True,
        sglang_jit=False,
        fa4=True,
        deepgemm=False,
        attributes=(
            (DEEPGEMM_FP8_FEATURE, "0"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )
    properties = types.SimpleNamespace(
        major=10,
        minor=0,
        name="NVIDIA SM100",
        total_memory=192_000_000_000,
    )

    with (
        mock.patch.object(
            CapabilitySnapshot,
            "detect",
            return_value=detected,
        ) as detect,
        mock.patch.object(torch.cuda, "current_device", return_value=3),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=properties,
        ) as get_properties,
        mock.patch.object(torch.version, "cuda", "12.8"),
    ):
        snapshot = serve_openai._detect_cuda_capabilities()

    detect.assert_called_once_with("cuda")
    get_properties.assert_called_once_with(3)
    assert snapshot.flashinfer
    assert snapshot.sgl_kernel
    assert not snapshot.sglang_jit
    assert snapshot.fa4
    assert not snapshot.deepgemm
    assert dict(snapshot.attributes) == {
        "compute_capability": "10.0",
        "cuda_runtime": "12.8",
        "device_name": "NVIDIA SM100",
        DEEPGEMM_FP8_FEATURE: "0",
        DEEPGEMM_SOURCE_SWIGLU_FEATURE: "0",
        "total_memory_bytes": "192000000000",
    }


def test_cli_execution_plan_is_authoritative(tmp_path) -> None:
    plan = _execution_plan(
        capacity=7,
        max_len=333,
        model="Acme/Qwen3-4B@abc123",
        values={"ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "0"},
    )
    plan_path = tmp_path / "execution-plan.json"
    plan_path.write_bytes(plan.to_json_bytes())
    fake_engine = types.SimpleNamespace(execution_plan=plan)
    fake_app = object()
    fake_uvicorn = types.SimpleNamespace(run=mock.Mock())

    with (
        mock.patch.object(
            serve_openai,
            "find_model_dir",
            return_value="/models/resolved",
        ) as find_model_dir,
        mock.patch.object(
            serve_openai.Engine,
            "from_plan",
            return_value=fake_engine,
        ) as from_plan,
        mock.patch.object(
            serve_openai,
            "build_app",
            return_value=fake_app,
        ) as build_app,
        mock.patch.dict("sys.modules", {"uvicorn": fake_uvicorn}),
    ):
        serve_openai.main(
            [
                "--execution-plan",
                str(plan_path),
                "--host",
                "0.0.0.0",
                "--port",
                "19000",
            ]
        )

    find_model_dir.assert_called_once_with("Acme/Qwen3-4B")
    from_plan.assert_called_once_with(plan, model_dir="/models/resolved")
    build_app.assert_called_once_with(fake_engine)
    fake_uvicorn.run.assert_called_once_with(
        fake_app,
        host="0.0.0.0",
        port=19000,
        log_level="info",
    )


@pytest.mark.parametrize(
    "duplicate",
    [
        ("--arch", "llama"),
        ("--max-len", "334"),
        ("--capacity", "8"),
    ],
)
def test_cli_rejects_flags_that_conflict_with_execution_plan(
    tmp_path,
    duplicate,
) -> None:
    plan = _execution_plan(
        capacity=7,
        max_len=333,
        model="Acme/Qwen3-4B",
        values={"ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "0"},
    )
    plan_path = tmp_path / "execution-plan.json"
    plan_path.write_bytes(plan.to_json_bytes())
    flag, value = duplicate

    with (
        mock.patch.object(serve_openai, "find_model_dir") as find_model_dir,
        pytest.raises(PlanError, match=flag),
    ):
        serve_openai.main(
            [
                "--execution-plan",
                str(plan_path),
                flag,
                value,
            ]
        )

    find_model_dir.assert_not_called()
