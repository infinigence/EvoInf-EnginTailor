from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_fixed_index import flat_outer, full_step_compile


def test_default_on_and_kill_switch_selects_exact_p6_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(full_step_compile.ENV, raising=False)
    assert full_step_compile.enabled()
    monkeypatch.setenv(full_step_compile.ENV, "0")
    assert not full_step_compile.enabled()

    accepted = lambda *inputs: (inputs[0], inputs[4])
    assert full_step_compile.prepare(accepted) is None
    full_inputs = torch.randn(1, 638, 2048)
    entry = torch.randn(1, 32, 26)
    output = full_step_compile.accepted_full_step(
        accepted,
        full_inputs,
        torch.randn(1, 638, 638),
        torch.zeros(3, 1, 638, dtype=torch.long),
        torch.arange(32),
        entry,
        torch.randn(1, 26),
        entry,
        torch.tensor(0.1),
    )
    assert output == (full_inputs, entry)


def test_candidate_is_lazy_and_disables_inductor_cudagraphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_compile(function, **kwargs):
        calls.append((function, kwargs))
        return function

    monkeypatch.setenv(full_step_compile.ENV, "1")
    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    candidate = full_step_compile.prepare(lambda *inputs: (inputs[4], inputs[4]))
    assert isinstance(candidate, full_step_compile.CompiledFullStep)
    assert len(calls) == 1
    assert calls[0][1] == {
        "backend": "inductor",
        "fullgraph": False,
        "dynamic": False,
        "options": {"triton.cudagraphs": False},
    }


def test_fixed_shape_guard_fails_closed() -> None:
    with pytest.raises(
        full_step_compile.FullStepCompileContractError,
        match="full_inputs",
    ):
        full_step_compile.validate_inputs(
            torch.empty(1, 637, 2048, dtype=torch.bfloat16),
            torch.empty(1, 638, 638, dtype=torch.bfloat16),
            torch.empty(3, 1, 638, dtype=torch.long),
            torch.empty(32, dtype=torch.long),
            torch.empty(1, 32, 26),
            torch.empty(1, 26),
            torch.empty(1, 32, 26),
            torch.empty(()),
        )


def test_source_preserves_single_step_scope_and_two_graph_ownership() -> None:
    module = inspect.getsource(full_step_compile)
    body = inspect.getsource(flat_outer.FlatOuterActionExecutor._flat_body)
    full_step = inspect.getsource(
        flat_outer.FlatOuterActionExecutor._full_step_direct
    )
    capture = inspect.getsource(flat_outer.FlatOuterActionExecutor.ensure_captured)

    assert "torch.compile(" in module
    assert '"triton.cudagraphs": False' in module
    assert "EXPECTED_FLOW_STEPS" not in module
    assert "CUDAGraph(" not in module
    assert ".replay(" not in module
    assert "_postfix_body_direct" not in module
    assert full_step.count("_fixed_full_transformer_hidden") == 1
    assert full_step.count("_first_euler_from_hidden") == 1
    assert body.count("self._full_step_compiled(") == 1
    assert body.count("range(1, EXPECTED_FLOW_STEPS)") == 1
    assert body.count("_postfix_compiled_step") == 1
    assert capture.count("CUDAGraph()") == 1


def test_named_variants_retain_verdicts() -> None:
    assert set(full_step_compile.FULL_STEP_COMPILE_VARIANTS) == {
        "accepted",
        "inductor_first_step",
    }
    for implementation in full_step_compile.FULL_STEP_COMPILE_VARIANTS.values():
        assert "VERDICT" in (inspect.getdoc(implementation) or "")


def test_prepared_executor_pins_full_step_sources() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (
        root / "vendor" / "walloss_prepared_inputs" / "executor.py"
    ).read_text()
    assert '"full_step_compile"' in source
    assert '"r7_flat_outer"' in source
