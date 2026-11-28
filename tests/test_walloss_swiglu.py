from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from enginetailor.backends import native_swiglu
from enginetailor.models.walloss import runtime as walloss_swiglu


class _FakeSiLU:
    pass


class _FakeProjection(torch.nn.Module):
    def __init__(
        self,
        *,
        in_features: int | None = None,
        out_features: int | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features


class _FakeMLP(torch.nn.Module):
    def __init__(self, gate_up_width: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = _FakeProjection(out_features=gate_up_width)
        self.down_proj = _FakeProjection(in_features=intermediate)
        self.act_fn = _FakeSiLU()
        self.use_selective_recompute = False


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        vision = walloss_swiglu.SCOPE_CONTRACTS["vision"]
        prefix = walloss_swiglu.SCOPE_CONTRACTS["prefix"]
        action = walloss_swiglu.SCOPE_CONTRACTS["action"]
        self.visual = SimpleNamespace(
            blocks=[
                SimpleNamespace(
                    mlp=_FakeMLP(
                        vision.gate_up_width,
                        vision.intermediate,
                    )
                )
                for _ in range(vision.sites)
            ]
        )
        self.model = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    moe=SimpleNamespace(
                        experts=[
                            _FakeMLP(
                                prefix.gate_up_width,
                                prefix.intermediate,
                            ),
                            _FakeMLP(
                                action.gate_up_width,
                                action.intermediate,
                            ),
                        ]
                    )
                )
                for _ in range(prefix.sites)
            ]
        )


def _all_mlps(model: _FakeModel) -> list[torch.nn.Module]:
    return [
        *(block.mlp for block in model.visual.blocks),
        *(
            layer.moe.experts[index]
            for layer in model.model.layers
            for index in (0, 1)
        ),
    ]


def _fake_warm(_model: torch.nn.Module) -> None:
    native_swiglu.CALL_COUNT += 3


def test_exact_swaps_executor_isolation_and_warm_reentry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel()
    originals = _all_mlps(model)
    accepted_executor = object()
    candidate_executor = object()
    setattr(
        model,
        walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE,
        accepted_executor,
    )
    monkeypatch.setattr(
        walloss_swiglu,
        "_warm_native_specializations",
        _fake_warm,
    )

    with walloss_swiglu.native_walloss_swiglus(
        model,
        negative_control=False,
    ) as records:
        assert len(records) == walloss_swiglu.EXPECTED_SWAP_SITES == 104
        assert not hasattr(
            model,
            walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE,
        )
        assert all(
            isinstance(module, walloss_swiglu.NativeWallOSSSwiGLUMLP)
            for module in _all_mlps(model)
        )
        native_swiglu.CALL_COUNT += 284
        setattr(
            model,
            walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE,
            candidate_executor,
        )

    assert _all_mlps(model) == originals
    assert (
        getattr(model, walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE)
        is accepted_executor
    )
    assert (
        getattr(model, walloss_swiglu.CANDIDATE_EXECUTOR_ATTRIBUTE)
        is candidate_executor
    )
    assert walloss_swiglu.LAST_CONTEXT_STATS == {
        "swaps": 104,
        "call_count_before": walloss_swiglu.LAST_CONTEXT_STATS[
            "call_count_before"
        ],
        "call_count_after": walloss_swiglu.LAST_CONTEXT_STATS[
            "call_count_after"
        ],
        "call_delta": 287,
        "expected_call_delta": 287,
        "negative_control": False,
        "candidate_executor_was_warm": False,
    }

    with walloss_swiglu.native_walloss_swiglus(
        model,
        negative_control=False,
    ):
        assert (
            getattr(model, walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE)
            is candidate_executor
        )
        native_swiglu.CALL_COUNT += 104

    assert walloss_swiglu.LAST_CONTEXT_STATS["call_delta"] == 107
    assert walloss_swiglu.LAST_CONTEXT_STATS["candidate_executor_was_warm"]
    assert (
        getattr(model, walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE)
        is accepted_executor
    )
    assert (
        getattr(model, walloss_swiglu.CANDIDATE_EXECUTOR_ATTRIBUTE)
        is candidate_executor
    )


def test_exception_restores_modules_and_accepted_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel()
    originals = _all_mlps(model)
    accepted_executor = object()
    setattr(
        model,
        walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE,
        accepted_executor,
    )
    monkeypatch.setattr(
        walloss_swiglu,
        "_warm_native_specializations",
        _fake_warm,
    )

    with pytest.raises(RuntimeError, match="deliberate"):
        with walloss_swiglu.native_walloss_swiglus(
            model,
            negative_control=False,
        ):
            raise RuntimeError("deliberate")

    assert _all_mlps(model) == originals
    assert (
        getattr(model, walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE)
        is accepted_executor
    )
    assert not hasattr(model, walloss_swiglu.CANDIDATE_EXECUTOR_ATTRIBUTE)


def test_negative_control_uses_nine_update_dispatch_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel()
    originals = _all_mlps(model)
    accepted_executor = object()
    setattr(
        model,
        walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE,
        accepted_executor,
    )
    monkeypatch.setattr(
        walloss_swiglu,
        "_warm_native_specializations",
        _fake_warm,
    )

    with walloss_swiglu.native_walloss_swiglus(
        model,
        negative_control=True,
    ):
        native_swiglu.CALL_COUNT += 392

    assert _all_mlps(model) == originals
    assert (
        getattr(model, walloss_swiglu.ACCEPTED_EXECUTOR_ATTRIBUTE)
        is accepted_executor
    )
    assert not hasattr(model, walloss_swiglu.CANDIDATE_EXECUTOR_ATTRIBUTE)
    assert walloss_swiglu.LAST_CONTEXT_STATS["call_delta"] == 395
    assert walloss_swiglu.LAST_CONTEXT_STATS["expected_call_delta"] == 395
    assert walloss_swiglu.LAST_CONTEXT_STATS["negative_control"]


def test_candidate_forbids_artifact_override_before_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel()
    originals = _all_mlps(model)
    monkeypatch.setenv("ENGINETAILOR_SWIGLU_NATIVE_SO", "/tmp/not-authorized.so")

    with pytest.raises(RuntimeError, match="forbids ENGINETAILOR_SWIGLU_NATIVE_SO"):
        with walloss_swiglu.native_walloss_swiglus(
            model,
            negative_control=False,
        ):
            pass
    assert _all_mlps(model) == originals


def test_wrapper_is_fail_closed_and_uses_only_native_activation() -> None:
    source = inspect.getsource(walloss_swiglu.NativeWallOSSSwiGLUMLP.forward)
    assert "native_swiglu.swiglu(gate_up)" in source
    assert "except" not in source
    assert "silu" not in source.lower().replace("native_swiglu.swiglu", "")
    assert "chunk" not in source
