"""Reversible native MLP installation and graph-executor isolation.

Runtime owns public hooks and statistics. Resolve them at call time so existing
profilers and temporary overrides also apply to the extracted implementation.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

import torch

from enginetailor.backends import native_swiglu
from .contracts import (
    ACCEPTED_EXECUTOR_ATTRIBUTE,
    CANDIDATE_EXECUTOR_ATTRIBUTE,
    EXPECTED_SWAP_SITES,
    SCOPE_CONTRACTS,
    SwiGLUSwapRecord,
    _MISSING,
)


class NativeWallOSSSwiGLUMLP(torch.nn.Module):
    """Projection-preserving MLP wrapper for one measured Wall-OSS scope."""

    def __init__(self, original: torch.nn.Module, scope: str):
        super().__init__()
        try:
            contract = SCOPE_CONTRACTS[scope]
        except KeyError as exc:
            raise ValueError(f"unknown Wall-OSS SwiGLU scope {scope!r}") from exc
        for attribute in ("gate_up_proj", "down_proj", "act_fn"):
            if not hasattr(original, attribute):
                raise TypeError(f"{scope} MLP lacks required attribute {attribute!r}")
        activation_name = type(original.act_fn).__name__.lower()
        if "silu" not in activation_name:
            raise TypeError(
                f"{scope} MLP activation must be SiLU, got "
                f"{type(original.act_fn).__name__}"
            )
        if bool(getattr(original, "use_selective_recompute", False)):
            raise RuntimeError(
                f"{scope} MLP selective recompute is outside the inference contract"
            )

        projected_width = getattr(original.gate_up_proj, "out_features", None)
        down_width = getattr(original.down_proj, "in_features", None)
        if (
            projected_width is not None
            and int(projected_width) != contract.gate_up_width
        ):
            raise ValueError(
                f"{scope} gate_up width {projected_width} != {contract.gate_up_width}"
            )
        if down_width is not None and int(down_width) != contract.intermediate:
            raise ValueError(
                f"{scope} down input width {down_width} != {contract.intermediate}"
            )

        self.original = original
        self.scope = scope
        self.contract = contract

    @property
    def gate_up_proj(self) -> torch.nn.Module:
        return self.original.gate_up_proj

    @property
    def down_proj(self) -> torch.nn.Module:
        return self.original.down_proj

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            raise RuntimeError("Wall-OSS native SwiGLU candidate is inference-only")
        gate_up = self.original.gate_up_proj(hidden_state)
        expected = (self.contract.rows, self.contract.gate_up_width)
        if tuple(gate_up.shape) != expected:
            raise RuntimeError(
                f"{self.scope} gate_up shape {tuple(gate_up.shape)} != {expected}"
            )
        if (
            not gate_up.is_cuda
            or gate_up.dtype != torch.bfloat16
            or not gate_up.is_contiguous()
        ):
            raise RuntimeError(
                f"{self.scope} gate_up must be contiguous CUDA bf16; got "
                f"device={gate_up.device}, dtype={gate_up.dtype}, "
                f"stride={tuple(gate_up.stride())}"
            )

        activated = native_swiglu.swiglu(gate_up)
        expected_output = (self.contract.rows, self.contract.intermediate)
        if (
            tuple(activated.shape) != expected_output
            or activated.dtype != torch.bfloat16
            or not activated.is_cuda
            or not activated.is_contiguous()
        ):
            raise RuntimeError(
                f"{self.scope} native SwiGLU returned an invalid tensor: "
                f"shape={tuple(activated.shape)}, dtype={activated.dtype}, "
                f"device={activated.device}, stride={tuple(activated.stride())}"
            )
        return self.original.down_proj(activated)


def _replace_swiglu(
    records: list[SwiGLUSwapRecord],
    *,
    name: str,
    parent: Any,
    key: str | int,
    scope: str,
) -> None:
    from . import runtime as _runtime

    original = parent[key] if isinstance(key, int) else getattr(parent, key)
    if not isinstance(original, torch.nn.Module):
        raise TypeError(f"{name} is not a torch module")
    replacement = _runtime.NativeWallOSSSwiGLUMLP(original, scope)
    if isinstance(key, int):
        parent[key] = replacement
    else:
        setattr(parent, key, replacement)
    records.append(
        SwiGLUSwapRecord(
            name=name,
            parent=parent,
            key=key,
            original=original,
            replacement=replacement,
        )
    )


def restore_native_walloss_swiglus(
    records: list[SwiGLUSwapRecord],
) -> None:
    for record in reversed(records):
        if isinstance(record.key, int):
            record.parent[record.key] = record.original
        else:
            setattr(record.parent, record.key, record.original)


def install_native_walloss_swiglus(
    model: torch.nn.Module,
) -> list[SwiGLUSwapRecord]:
    """Replace the exact 32 vision + 36 prefix + 36 action MLP inventory."""

    from . import runtime as _runtime

    try:
        visual_blocks = model.visual.blocks
        layers = model.model.layers
    except AttributeError as exc:
        raise TypeError("unexpected Wall-OSS model topology") from exc
    if len(visual_blocks) != SCOPE_CONTRACTS["vision"].sites:
        raise RuntimeError(f"expected 32 vision blocks, found {len(visual_blocks)}")
    if len(layers) != SCOPE_CONTRACTS["prefix"].sites:
        raise RuntimeError(f"expected 36 action layers, found {len(layers)}")

    records: list[SwiGLUSwapRecord] = []
    try:
        for index, block in enumerate(visual_blocks):
            _runtime._replace_swiglu(
                records,
                name=f"visual.blocks.{index}.mlp",
                parent=block,
                key="mlp",
                scope="vision",
            )
        for index, layer in enumerate(layers):
            experts = layer.moe.experts
            if len(experts) != 2:
                raise RuntimeError(
                    f"model.layers.{index}.moe expected two experts, "
                    f"found {len(experts)}"
                )
            _runtime._replace_swiglu(
                records,
                name=f"model.layers.{index}.moe.experts.0",
                parent=experts,
                key=0,
                scope="prefix",
            )
            _runtime._replace_swiglu(
                records,
                name=f"model.layers.{index}.moe.experts.1",
                parent=experts,
                key=1,
                scope="action",
            )
    except Exception:
        _runtime.restore_native_walloss_swiglus(records)
        raise
    if len(records) != EXPECTED_SWAP_SITES:
        _runtime.restore_native_walloss_swiglus(records)
        raise RuntimeError(
            f"expected {EXPECTED_SWAP_SITES} MLP swaps, found {len(records)}"
        )
    return records


def _warm_native_specializations(model: torch.nn.Module) -> None:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("native SwiGLU warmup cannot run during graph capture")
    try:
        parameter = next(model.parameters())
    except StopIteration as exc:
        raise RuntimeError("Wall-OSS model has no parameters") from exc
    if not parameter.is_cuda or parameter.dtype != torch.bfloat16:
        raise RuntimeError(
            "Wall-OSS native SwiGLU requires a CUDA bf16 model; got "
            f"device={parameter.device}, dtype={parameter.dtype}"
        )
    for scope in ("vision", "prefix", "action"):
        contract = SCOPE_CONTRACTS[scope]
        probe = torch.zeros(
            (contract.rows, contract.gate_up_width),
            device=parameter.device,
            dtype=torch.bfloat16,
        )
        native_swiglu.swiglu(probe)


def _set_or_delete(model: Any, name: str, value: Any) -> None:
    if value is _MISSING:
        if hasattr(model, name):
            delattr(model, name)
    else:
        setattr(model, name, value)


@contextmanager
def native_walloss_swiglus(
    model: torch.nn.Module,
    *,
    negative_control: bool,
) -> Iterator[list[SwiGLUSwapRecord]]:
    """Install exact swaps while isolating the candidate native-GQA graph."""

    # Statistics remain owned by the public runtime module.

    from . import runtime as _runtime

    if "ENGINETAILOR_SWIGLU_NATIVE_SO" in os.environ:
        raise RuntimeError(
            "Wall-OSS native SwiGLU candidate forbids ENGINETAILOR_SWIGLU_NATIVE_SO"
        )

    accepted_executor = getattr(model, ACCEPTED_EXECUTOR_ATTRIBUTE, _MISSING)
    candidate_executor = getattr(model, CANDIDATE_EXECUTOR_ATTRIBUTE, _MISSING)
    candidate_was_warm = candidate_executor is not _MISSING
    _runtime._set_or_delete(model, ACCEPTED_EXECUTOR_ATTRIBUTE, candidate_executor)

    records: list[SwiGLUSwapRecord] = []
    call_count_before = native_swiglu.CALL_COUNT
    completed = False
    try:
        records = _runtime.install_native_walloss_swiglus(model)
        _runtime._warm_native_specializations(model)
        yield records
        completed = True
    finally:
        live_candidate = getattr(
            model,
            ACCEPTED_EXECUTOR_ATTRIBUTE,
            _MISSING,
        )
        _runtime.restore_native_walloss_swiglus(records)

        validation_error: RuntimeError | None = None
        call_count_after = native_swiglu.CALL_COUNT
        call_delta = call_count_after - call_count_before
        if completed:
            expected_delta = (
                # The skip-final mutation shortens the ten-update schedule to
                # nine updates: warm 3 + vision 32 + prefix 36 + action 9*36.
                395 if negative_control else (107 if candidate_was_warm else 287)
            )
            if call_delta != expected_delta:
                validation_error = RuntimeError(
                    "Wall-OSS native SwiGLU dispatch count "
                    f"{call_delta} != expected {expected_delta}"
                )
            elif not negative_control and live_candidate is _MISSING:
                validation_error = RuntimeError(
                    "Wall-OSS candidate did not create or reuse its graph executor"
                )
            else:
                if not negative_control:
                    setattr(
                        model,
                        CANDIDATE_EXECUTOR_ATTRIBUTE,
                        live_candidate,
                    )
                _runtime.LAST_CONTEXT_STATS = {
                    "swaps": len(records),
                    "call_count_before": call_count_before,
                    "call_count_after": call_count_after,
                    "call_delta": call_delta,
                    "expected_call_delta": expected_delta,
                    "negative_control": negative_control,
                    "candidate_executor_was_warm": candidate_was_warm,
                }

        _runtime._set_or_delete(
            model,
            ACCEPTED_EXECUTOR_ATTRIBUTE,
            accepted_executor,
        )
        if validation_error is not None:
            raise validation_error
