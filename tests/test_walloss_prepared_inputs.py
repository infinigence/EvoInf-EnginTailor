from __future__ import annotations

import ast
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from enginetailor.models.walloss import runtime as walloss_runtime
import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_prepared_inputs import executor as prepared

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor" / "walloss_prepared_inputs" / "executor.py"
RUNTIME = ROOT / "enginetailor" / "walloss_runtime.py"


def test_fixed_prepared_contract_is_explicit_and_closed() -> None:
    from vendor.walloss_fixed_index import FixedContractError

    assert issubclass(prepared.PreparedInputsContractError, FixedContractError)
    assert prepared.EXPECTED_FULL_SEQUENCE == 638
    assert prepared.EXPECTED_PREFIX_LENGTH == 606
    assert prepared.EXPECTED_IMAGE_TOKENS == 512
    assert prepared.EXPECTED_ACTION_HORIZON == 32
    assert prepared.EXPECTED_ACTION_DIM == 26
    assert prepared.EXPECTED_FLOW_STEPS == 10
    assert prepared._DYNAMIC_REQUEST_KEYS == {
        "pixel_values",
        "proprioception",
    }
    assert {
        "action_chunk",
        "inputs_embeds",
        "past_key_values",
        "pixel_values_videos",
        "position_ids",
        "prepared_action_interval",
        "prepared_padding_action",
        "video_grid_thw",
    } <= prepared._UNSUPPORTED_NON_NULL_KEYS


def test_tensor_and_value_guards_reject_unsupported_mutation() -> None:
    tensor = torch.zeros((2, 3), dtype=torch.float32)
    guard = prepared._TensorGuard.bind(
        "tensor",
        tensor,
        version_is_static=True,
    )
    guard.assert_live(tensor)
    with pytest.raises(prepared.PreparedInputsContractError, match="identity"):
        guard.assert_live(tensor.clone())
    tensor.add_(1)
    with pytest.raises(prepared.PreparedInputsContractError, match="version"):
        guard.assert_live(tensor)

    dynamic = torch.zeros(2)
    value = {"pixels": dynamic, "mode": "fixed"}
    dynamic_guard = prepared._ValueGuard("request", value, dynamic=True)
    dynamic.add_(1)
    dynamic_guard.assert_live(value)
    value["mode"] = "other"
    with pytest.raises(prepared.PreparedInputsContractError, match="value"):
        dynamic_guard.assert_live(value)

    empty = []
    empty_guard = prepared._ValueGuard("empty", empty)
    empty_guard.assert_live(empty)
    with pytest.raises(prepared.PreparedInputsContractError, match="identity"):
        empty_guard.assert_live([])


def test_module_registry_guard_rejects_parameter_and_child_changes() -> None:
    module = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    parameter_guard = prepared._ModuleRegistryGuard.bind("linear", module[0])
    parameter_guard.assert_live()

    with torch.no_grad():
        module[0].weight.add_(1)
    with pytest.raises(prepared.PreparedInputsContractError, match="version"):
        parameter_guard.assert_live()

    module = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    guard = prepared._ModuleRegistryGuard.bind("module", module)
    module[0] = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(
        prepared.PreparedInputsContractError,
        match="child 0 identity",
    ):
        guard.assert_live()


def test_flat_module_tree_guard_retains_registry_and_version_checks() -> None:
    module = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    guard = prepared._ModuleTreeGuard.bind(module)
    guard.assert_live()

    with torch.no_grad():
        module[0].weight.add_(1)
    with pytest.raises(prepared.PreparedInputsContractError, match="version"):
        guard.assert_live()

    module = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False),
        torch.nn.ReLU(),
    )
    guard = prepared._ModuleTreeGuard.bind(module)
    module[0] = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(
        prepared.PreparedInputsContractError,
        match="child 0 identity",
    ):
        guard.assert_live()

    module = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False),
        torch.nn.ReLU(),
    )
    guard = prepared._ModuleTreeGuard.bind(module)
    module[1].register_buffer("unexpected", torch.zeros(1))
    with pytest.raises(
        prepared.PreparedInputsContractError,
        match="buffer registry",
    ):
        guard.assert_live()

    module = torch.nn.Linear(2, 2, bias=False)
    guard = prepared._ModuleTreeGuard.bind(module)
    module.weight.data = module.weight.data.view(1, 4)
    with pytest.raises(
        prepared.PreparedInputsContractError,
        match="descriptor",
    ):
        guard.assert_live()


def test_scalar_callable_and_refreshed_guards() -> None:
    owner = SimpleNamespace(mode="fixed", values=[1, 2])
    scalar = prepared._ScalarStateGuard.bind(
        "owner",
        owner,
        ("mode", "values"),
    )
    scalar.assert_live()
    owner.values.append(3)
    with pytest.raises(prepared.PreparedInputsContractError, match="values"):
        scalar.assert_live()

    module = torch.nn.Linear(2, 2)
    callable_guard = prepared._CallableGuard.bind(
        "linear.forward",
        module,
        "forward",
    )
    callable_guard.assert_live()
    module.forward = lambda value: value
    with pytest.raises(prepared.PreparedInputsContractError, match="callable"):
        callable_guard.assert_live()

    tensor = torch.zeros(2)
    refreshed = prepared._RefreshedTensorGuard.bind("scratch", tensor)
    tensor.add_(1)
    with pytest.raises(prepared.PreparedInputsContractError, match="version"):
        refreshed.assert_live(tensor)
    refreshed.refresh_owned_version(tensor)
    refreshed.assert_live(tensor)


def test_file_guard_binds_hash_and_rejects_stat_change(tmp_path: Path) -> None:
    path = tmp_path / "source.py"
    path.write_text("value = 1\n", encoding="utf-8")
    guard = prepared._FileGuard.bind("source", path)
    guard.assert_live()
    path.write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(
        prepared.PreparedInputsContractError,
        match="file identity",
    ):
        guard.assert_live()


def test_file_guard_mmap_detects_content_when_stat_identity_is_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "source.py"
    path.write_text("value = 1\n", encoding="utf-8")
    guard = prepared._FileGuard.bind("source", path)
    monkeypatch.setattr(
        prepared,
        "_artifact_identity",
        lambda _path: guard.identity,
    )
    path.write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(
        prepared.PreparedInputsContractError,
        match="file identity",
    ):
        guard.assert_live()


def test_file_guard_rejects_atomic_path_replacement(tmp_path: Path) -> None:
    path = tmp_path / "source.py"
    replacement = tmp_path / "replacement.py"
    path.write_text("value = 1\n", encoding="utf-8")
    replacement.write_text("value = 1\n", encoding="utf-8")
    guard = prepared._FileGuard.bind("source", path)
    replacement.replace(path)
    with pytest.raises(
        prepared.PreparedInputsContractError,
        match="file identity",
    ):
        guard.assert_live()


def test_hot_source_preserves_official_prefix_and_prepared_branch_order() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {
        node.name: ast.get_source_segment(source, node) or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    prefix = functions["_manual_official_prefix"]
    prefix_order = (
        "self.model.model.embed_tokens(self.private.input_ids)",
        'model_inputs["pixel_values"].type(self.model.visual.dtype)',
        "executor.run(pixels, self.private.image_grid_thw)",
        "inputs_embeds.masked_scatter(image_mask, image_embeds)",
        "self.model.action_preprocessor.proprioception_proj(",
        "self.private.attention_mask.to(inputs_embeds.device)",
    )
    offsets = [prefix.index(fragment) for fragment in prefix_order]
    assert offsets == sorted(offsets)

    branch = functions["_call_prepared_branch"]
    assert (
        branch.index("self._manual_official_prefix(model_inputs)")
        < branch.index("self.model._prepare_flow_action_inputs(**kwargs)")
        < branch.index('ctx["img_mask"] = self.private.image_mask')
    )
    prepared_fields = (
        '"inputs_embeds": inputs_embeds',
        '"pixel_values": None',
        '"position_ids": self.private.position_ids',
        '"prepared_action_interval": self.certificate.action_interval',
        '"prepared_padding_action": self.private.padding_action',
        'ctx["flow_action_mask"] = self.private.flow_action_mask',
        'ctx["times"] = self.private.times',
        'ctx["padding_action"] = self.private.padding_action',
    )
    assert all(fragment in branch for fragment in prepared_fields)


def test_source_has_preflight_graph_guards_and_no_global_shortcuts() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    assert "self._graph_guards.preflight()" in source
    assert "self._module_guard.assert_live()" in source
    assert "self.action_tensors" in source
    assert "guard.assert_live(observed_private[name])" in source
    assert "self.certificate is not self._certificate" in source
    assert "self.action._assert_materialized_metadata(" in source
    assert "torch.Tensor.item =" not in source
    assert "TorchDispatchMode" not in source
    assert "TorchFunctionMode" not in source
    assert "gc.disable" not in source
    assert "gc.enable" not in source
    assert "gc.collect" not in source

    tree = ast.parse(source)
    hot_names = {
        "_assert_hot_contract",
        "_scoped_captured_rmsnorms",
        "_manual_official_prefix",
        "_call_prepared_branch",
        "issue_action_admission",
        "finalize_full_width_actions",
        "hot_context",
    }
    hot_body = "\n".join(
        ast.get_source_segment(source, node) or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in hot_names
    )
    assert ".item(" not in hot_body
    assert ".to(device=\"cpu\")" not in hot_body
    assert "synchronize" not in hot_body


def test_action_admission_binds_thread_context_and_single_claim() -> None:
    executor = object.__new__(prepared.PreparedInputsExecutor)
    authority = object()
    ctx: dict[str, object] = {}
    executor._lock = threading.Lock()
    executor._lock.acquire()
    executor._action_authority = authority
    executor._active_thread = threading.get_ident()
    executor._active_context = ctx
    executor._admission_available = True
    try:
        executor._assert_active_action_context(authority, ctx)
        executor._claim_action_admission(authority, ctx)
        assert executor._admission_available is False
        with pytest.raises(
            prepared.PreparedInputsContractError,
            match="already claimed",
        ):
            executor._claim_action_admission(authority, ctx)

        executor._admission_available = True
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                executor._assert_active_action_context,
                authority,
                ctx,
            )
            with pytest.raises(
                prepared.PreparedInputsContractError,
                match="thread",
            ):
                future.result()
    finally:
        executor._lock.release()


def test_runtime_cold_seals_then_hot_holds_context_through_finalize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    cold_ctx = {"times": torch.arange(11)}
    hot_ctx = {"times": torch.arange(11)}

    class FakePrepared:
        @classmethod
        def bind_from_official(cls, model, model_inputs, ctx):
            assert ctx is cold_ctx
            events.append("bind")
            return cls()

        def seal(self):
            events.append("seal")

        def bind_fused_records(self, records):
            events.append("bind_fused")

        def issue_action_admission(self, ctx):
            assert ctx is hot_ctx
            events.append("admission")
            return "single-use-token"

        def finalize_full_width_actions(self, trajectory, ctx):
            assert ctx is hot_ctx
            events.append("certified_finalize")
            return trajectory[-1]

        @contextmanager
        def hot_context(self, model_inputs, **kwargs):
            assert kwargs["expect_action_replay"] is True
            events.append("hot_enter")
            events.append("fused_enter")
            yield hot_ctx
            events.append("fused_exit")
            events.append("hot_exit")

    class FakeVisionPatch:
        def assert_complete(self):
            events.append("vision_complete")

    @contextmanager
    def fake_scoped_vision(model):
        yield FakeVisionPatch()

    @contextmanager
    def fake_fused(model):
        events.append("fused_enter")
        yield
        events.append("fused_exit")

    def fake_action(model, ctx, *, certified_admission=None):
        if ctx is hot_ctx:
            assert certified_admission == "single-use-token"
        else:
            assert certified_admission is None
        events.append("action")
        return torch.zeros(1)

    from enginetailor.ops import walloss_rmsnorm
    from vendor import walloss_prepared_inputs, walloss_vision_graph
    from vendor.walloss_fixed_index import flat_outer

    monkeypatch.setattr(
        walloss_prepared_inputs,
        "PreparedInputsExecutor",
        FakePrepared,
    )
    monkeypatch.setattr(
        walloss_vision_graph,
        "scoped_vision_graph_forward",
        fake_scoped_vision,
    )
    monkeypatch.setattr(
        flat_outer,
        "execute_fixed_index_flat_outer_action",
        fake_action,
    )
    monkeypatch.setattr(walloss_rmsnorm, "fused_action_rmsnorms", fake_fused)
    monkeypatch.setattr(
        walloss_runtime,
        "_prepare_context",
        lambda *args, **kwargs: cold_ctx,
    )

    class Model:
        def _finalize_flow_action_output(self, trajectory, ctx):
            events.append("finalize")
            return {"predict_action": trajectory[-1]}

    model = Model()
    first = walloss_runtime.fixed_index_flat_outer_vision_graph_prepared(
        model,
        {},
        action_horizon=32,
        action_dim=26,
        num_flow_steps=10,
    )
    assert first.path == "fixed_index_flat_outer_vision_graph_prepared"
    assert events.index("fused_exit") < events.index("seal")

    events.clear()
    second = walloss_runtime.fixed_index_flat_outer_vision_graph_prepared(
        model,
        {},
        action_horizon=32,
        action_dim=26,
        num_flow_steps=10,
    )
    assert second.path == "fixed_index_flat_outer_vision_graph_prepared"
    assert events == [
        "hot_enter",
        "fused_enter",
        "admission",
        "action",
        "certified_finalize",
        "fused_exit",
        "hot_exit",
    ]


def test_runtime_keeps_r10_explicit_and_default_off() -> None:
    source = RUNTIME.read_text(encoding="utf-8")
    assert "def fixed_index_flat_outer_vision_graph_prepared(" in source
    assert '"fixed_index_flat_outer_vision_graph_prepared": (' in source
    assert '"fixed_index_capture_sdpa"' in source
