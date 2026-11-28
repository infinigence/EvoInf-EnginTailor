from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_vision_graph.executor import (
    EXPECTED_FULL_CU_SEQLENS,
    EXPECTED_FULLATT_BLOCK_INDEXES,
    EXPECTED_GRID_VALUES,
    EXPECTED_HIDDEN_SIZE,
    EXPECTED_INPUT_CHANNELS,
    EXPECTED_INPUT_SHAPE,
    EXPECTED_INPUT_STRIDE,
    EXPECTED_MAX_SEQLEN_FULL,
    EXPECTED_MAX_SEQLEN_WINDOW,
    EXPECTED_OUTPUT_SHAPE,
    EXPECTED_OUTPUT_STRIDE,
    EXPECTED_TEMPORAL_PATCH_SIZE,
    EXPECTED_WINDOW_CU_SEQLENS,
    EXPECTED_WINDOW_SIZE,
    TensorDescriptor,
    VisionGraphContractError,
    _validate_provenance,
    scoped_vision_graph_forward,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor" / "walloss_vision_graph" / "executor.py"


def test_fixed_contract_records_official_visual_entry_and_output() -> None:
    assert EXPECTED_GRID_VALUES == ((1, 32, 32), (1, 32, 32))
    assert EXPECTED_HIDDEN_SIZE == 1280
    assert EXPECTED_FULLATT_BLOCK_INDEXES == (7, 15, 23, 31)
    assert EXPECTED_WINDOW_SIZE == 112
    assert EXPECTED_TEMPORAL_PATCH_SIZE == 2
    assert EXPECTED_INPUT_CHANNELS == 3
    assert EXPECTED_INPUT_SHAPE == (2048, 1176)
    assert EXPECTED_INPUT_STRIDE == (1176, 1)
    assert EXPECTED_OUTPUT_SHAPE == (512, 2048)
    assert EXPECTED_OUTPUT_STRIDE == (2048, 1)
    assert EXPECTED_FULL_CU_SEQLENS == (0, 1024, 2048)
    assert EXPECTED_WINDOW_CU_SEQLENS == tuple(range(0, 2049, 64))
    assert EXPECTED_MAX_SEQLEN_FULL == 1024
    assert EXPECTED_MAX_SEQLEN_WINDOW == 64


def test_tensor_descriptor_includes_layout_offset_dtype_and_device() -> None:
    tensor = torch.zeros((2, 4), dtype=torch.bfloat16)
    descriptor = TensorDescriptor.of(tensor)
    assert descriptor.shape == (2, 4)
    assert descriptor.stride == (4, 1)
    assert descriptor.storage_offset == 0
    assert descriptor.dtype == torch.bfloat16
    assert descriptor.device == torch.device("cpu")


class _FakeVisual(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, pixels: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        del grid_thw
        return pixels + 1


def test_scoped_patch_restores_class_forward_without_instance_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = SimpleNamespace(visual=_FakeVisual())
    original = model.visual.forward
    assert "forward" not in vars(model.visual)

    def fake_invoke(self, patched_visual, pixels, grid_thw):
        assert patched_visual is model.visual
        self.calls += 1
        return pixels + grid_thw.sum()

    monkeypatch.setattr(
        "vendor.walloss_vision_graph.executor._ScopedVisionForward.invoke",
        fake_invoke,
    )
    with scoped_vision_graph_forward(model) as state:
        result = model.visual(torch.tensor(2), torch.tensor([3]))
        state.assert_complete()
        assert result.item() == 5
        assert "forward" in vars(model.visual)

    assert "forward" not in vars(model.visual)
    assert model.visual.forward.__func__ is original.__func__


def test_scoped_patch_restores_existing_instance_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = SimpleNamespace(visual=_FakeVisual())

    def shadow(pixels, grid_thw):
        del grid_thw
        return pixels + 7

    model.visual.forward = shadow
    old_shadow = vars(model.visual)["forward"]

    def fake_invoke(self, patched_visual, pixels, grid_thw):
        del patched_visual, grid_thw
        self.calls += 1
        return pixels + 1

    monkeypatch.setattr(
        "vendor.walloss_vision_graph.executor._ScopedVisionForward.invoke",
        fake_invoke,
    )
    with scoped_vision_graph_forward(model) as state:
        assert model.visual(torch.tensor(2), torch.tensor([3])).item() == 3
        state.assert_complete()

    assert vars(model.visual)["forward"] is old_shadow
    assert model.visual(torch.tensor(2), torch.tensor([3])).item() == 9


def test_scoped_patch_restores_after_exception() -> None:
    model = SimpleNamespace(visual=_FakeVisual())
    original = model.visual.forward
    with (
        pytest.raises(RuntimeError, match="sentinel"),
        scoped_vision_graph_forward(model),
    ):
        raise RuntimeError("sentinel")
    assert "forward" not in vars(model.visual)
    assert model.visual.forward.__func__ is original.__func__


def test_scoped_patch_requires_exactly_one_call() -> None:
    model = SimpleNamespace(visual=_FakeVisual())
    with (
        scoped_vision_graph_forward(model) as state,
        pytest.raises(VisionGraphContractError, match="expected one"),
    ):
        state.assert_complete()


def test_provenance_guard_rejects_missing_wall_x_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENGINETAILOR_WALLX_PATCH_COMMIT", raising=False)
    monkeypatch.delenv("ENGINETAILOR_WALLX_PATCH_ROOT", raising=False)
    with pytest.raises(
        VisionGraphContractError,
        match="ENGINETAILOR_WALLX_PATCH_COMMIT",
    ):
        _validate_provenance(_FakeVisual())


def test_source_has_one_graph_constructor_capture_and_replay() -> None:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]

    def attribute_name(node: ast.AST) -> str | None:
        return node.attr if isinstance(node, ast.Attribute) else None

    assert sum(
        attribute_name(call.func) == "CUDAGraph" for call in calls
    ) == 1
    assert sum(attribute_name(call.func) == "graph" for call in calls) == 1
    assert sum(attribute_name(call.func) == "replay" for call in calls) == 1


def test_capture_body_reuses_official_modules_and_explicit_max_values() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_vision_body"
    )
    body = ast.get_source_segment(source, function) or ""
    assert "visual.patch_embed" in body
    assert "visual.blocks" in body
    assert "visual.merger" in body
    assert "metadata.max_seqlen_full" in body
    assert "metadata.max_seqlen_window" in body
    assert ".item(" not in body
    assert "get_window_index" not in body
    assert "rot_pos_emb" not in body
    assert "argsort" not in body


def test_official_window_index_abi_is_pinned_int32() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    assert '("window_index", window_index, (512,), (1,), torch.int32)' in source


def test_run_orders_refresh_then_one_replay_without_synchronize() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "run"
        and isinstance(getattr(node, "args", None), ast.arguments)
    )
    body = ast.get_source_segment(source, function) or ""
    assert body.index("self.input_static.copy_(pixels)") < body.index(
        "self.vision_graph.replay()"
    )
    assert "synchronize" not in body
    assert "fallback" not in body
    assert "output_static.clone" not in body
    assert "output = self.output_static" in body
