from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_vision_graph import executor, vision_compile


def test_default_on_and_kill_switch_selects_exact_r9_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(vision_compile.ENV, raising=False)
    assert vision_compile.enabled()
    monkeypatch.setenv(vision_compile.ENV, "0")
    assert not vision_compile.enabled()

    accepted = lambda pixels: pixels
    assert vision_compile.prepare(accepted) is None
    pixels = torch.randn(2, 3)
    assert vision_compile.accepted_vision_body(accepted, pixels) is pixels


def test_candidate_is_lazy_and_disables_inductor_cudagraphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_compile(function, **kwargs):
        calls.append((function, kwargs))
        return function

    monkeypatch.setenv(vision_compile.ENV, "1")
    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    candidate = vision_compile.prepare(lambda pixels: pixels)
    assert isinstance(candidate, vision_compile.CompiledVisionBody)
    assert len(calls) == 1
    assert calls[0][1] == {
        "backend": "inductor",
        "fullgraph": False,
        "dynamic": False,
        "options": {"triton.cudagraphs": False},
    }


def test_fixed_shape_input_guard_fails_closed() -> None:
    with pytest.raises(
        vision_compile.VisionCompileContractError,
        match="pinned",
    ):
        vision_compile.validate_input(
            torch.empty(2047, 1176, dtype=torch.bfloat16)
        )


def test_source_preserves_one_body_and_outer_graph_ownership() -> None:
    module = inspect.getsource(vision_compile)
    capture = inspect.getsource(executor.VisionGraphExecutor.ensure_captured)
    capture_body = capture.split("with torch.cuda.graph(graph):", 1)[1].split(
        "self.vision_graph = graph",
        1,
    )[0]

    assert "torch.compile(" in module
    assert '"triton.cudagraphs": False' in module
    assert "CUDAGraph(" not in module
    assert ".replay(" not in module
    assert capture.count("CUDAGraph()") == 1
    assert capture_body.count("self._vision_compiled_body(") == 1
    assert capture_body.count("_vision_body(") == 1


def test_named_variants_retain_verdicts() -> None:
    assert set(vision_compile.VISION_COMPILE_VARIANTS) == {
        "accepted",
        "inductor_vision_body",
    }
    for implementation in vision_compile.VISION_COMPILE_VARIANTS.values():
        assert "VERDICT" in (inspect.getdoc(implementation) or "")


def test_prepared_executor_pins_vision_compile_sources() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (
        root / "vendor" / "walloss_prepared_inputs" / "executor.py"
    ).read_text()
    assert '"vision_compile"' in source
    assert '"r9_vision_executor"' in source
