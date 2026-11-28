from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_fixed_index import flat_outer, postfix_compile


def test_accepted_path_is_default_on_and_kill_switch_selects_exact_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(postfix_compile.ENV, raising=False)
    assert postfix_compile.enabled()
    monkeypatch.setenv(postfix_compile.ENV, "0")
    assert not postfix_compile.enabled()

    accepted = lambda *inputs: inputs[0]
    assert postfix_compile.prepare(accepted) is None
    state = torch.randn(1, 32, 26)
    assert (
        postfix_compile.accepted_postfix_step(
            accepted,
            state,
            state,
            torch.randn(1, 32, 1024),
            torch.tensor(0.1),
        )
        is state
    )


def test_candidate_construction_is_lazy_and_disables_inductor_cudagraphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_compile(function, **kwargs):
        calls.append((function, kwargs))
        return function

    monkeypatch.setenv(postfix_compile.ENV, "1")
    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    candidate = postfix_compile.prepare(lambda *inputs: inputs[0])
    assert isinstance(candidate, postfix_compile.CompiledPostfixStep)
    assert len(calls) == 1
    assert calls[0][1] == {
        "backend": "inductor",
        "fullgraph": False,
        "dynamic": False,
        "options": {"triton.cudagraphs": False},
    }


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((1, 31, 26), "state"),
        ((2, 32, 26), "state"),
    ],
)
def test_fixed_shape_guard_fails_closed(
    shape: tuple[int, ...],
    message: str,
) -> None:
    state = torch.empty(shape)
    with pytest.raises(postfix_compile.PostfixCompileContractError, match=message):
        postfix_compile.validate_inputs(
            state,
            torch.empty(1, 32, 26),
            torch.empty(1, 32, 1024),
            torch.empty(()),
        )


def test_source_preserves_one_step_scope_and_forbids_nested_graphs() -> None:
    source = inspect.getsource(postfix_compile)
    body = inspect.getsource(flat_outer.FlatOuterActionExecutor._flat_body)
    constructor = inspect.getsource(
        flat_outer.FlatOuterActionExecutor.ensure_captured
    )

    assert "torch.compile(" in source
    assert '"triton.cudagraphs": False' in source
    assert "EXPECTED_FLOW_STEPS" not in source
    assert "CUDAGraph(" not in source
    assert ".replay(" not in source
    assert body.count("range(1, EXPECTED_FLOW_STEPS)") == 1
    assert body.count("_postfix_compiled_step") == 1
    assert constructor.count("CUDAGraph()") == 1


def test_named_variants_retain_verdicts() -> None:
    assert set(postfix_compile.POSTFIX_COMPILE_VARIANTS) == {
        "accepted",
        "inductor_single_step",
    }
    for implementation in postfix_compile.POSTFIX_COMPILE_VARIANTS.values():
        assert "VERDICT" in (inspect.getdoc(implementation) or "")


def test_prepared_executor_provenance_pins_compile_sources() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (
        root / "vendor" / "walloss_prepared_inputs" / "executor.py"
    ).read_text()
    assert '"postfix_compile"' in source
    assert '"r7_flat_outer"' in source
