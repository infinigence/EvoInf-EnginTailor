"""Wall-OSS action RMSNorm candidate helpers.

The official Wall-X model is the oracle.  This module only provides a temporary
module swap for the separately dispatched candidate path.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import torch
import torch.nn.functional as F


EXPECTED_ACTION_RMSNORM_SITES = 73
EXPECTED_ACTION_HIDDEN = 1024


def _is_action_rmsnorm_site(name: str) -> bool:
    return (
        name.endswith("input_layernorms.1")
        or name.endswith("post_attention_layernorms.1")
        or name == "model.norms.1"
    )


class TorchFusedActionRMSNorm(torch.nn.Module):
    """Public native RMSNorm wrapper preserving Wall-X's regular RMSNorm API."""

    def __init__(self, original: torch.nn.Module):
        super().__init__()
        dense = getattr(original, "dense", None)
        weight = getattr(original, "weight", None)
        if dense is not None or weight is None:
            raise TypeError("Wall-OSS fused RMSNorm only supports regular RMSNorm")
        hidden_size = int(getattr(original, "hidden_size", weight.numel()))
        if hidden_size != EXPECTED_ACTION_HIDDEN or int(weight.numel()) != hidden_size:
            raise ValueError(
                f"unexpected Wall-OSS action RMSNorm hidden size {hidden_size}"
            )
        if weight.dtype != torch.float32:
            raise TypeError(
                f"Wall-OSS action RMSNorm weight must be float32, got {weight.dtype}"
            )
        self.original = original
        self.hidden_size = hidden_size
        self.variance_epsilon = float(getattr(original, "variance_epsilon"))

    @property
    def weight(self) -> torch.nn.Parameter:
        return self.original.weight

    @property
    def dense(self) -> None:
        return None

    @property
    def cond_dim(self) -> None:
        return None

    def forward(
        self, hidden_states: torch.Tensor, cond: Any = None
    ) -> tuple[torch.Tensor, None]:
        if cond is not None:
            raise RuntimeError("Wall-OSS fused RMSNorm does not handle AdaRMS cond")
        if hidden_states.shape[-1] != self.hidden_size:
            raise RuntimeError(
                "Wall-OSS fused RMSNorm reached an unexpected input shape "
                f"{tuple(hidden_states.shape)}"
            )
        input_dtype = hidden_states.dtype
        normalized = F.rms_norm(
            hidden_states.to(torch.float32),
            (self.hidden_size,),
            self.weight,
            self.variance_epsilon,
        )
        return normalized.to(input_dtype), None

    def extra_repr(self) -> str:
        return f"({self.hidden_size},), eps={self.variance_epsilon}, torch_fused=True"


@dataclass(frozen=True)
class SwapRecord:
    name: str
    original: torch.nn.Module
    replacement: torch.nn.Module


def _set_submodule(root: torch.nn.Module, name: str, module: torch.nn.Module) -> None:
    parts = name.split(".")
    if len(parts) == 1:
        setattr(root, name, module)
        return
    parent = root.get_submodule(".".join(parts[:-1]))
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = module
    else:
        setattr(parent, leaf, module)


def install_fused_action_rmsnorms(model: torch.nn.Module) -> list[SwapRecord]:
    matches = [
        (name, module)
        for name, module in model.named_modules()
        if _is_action_rmsnorm_site(name)
    ]
    if len(matches) != EXPECTED_ACTION_RMSNORM_SITES:
        raise RuntimeError(
            "Wall-OSS fused RMSNorm expected "
            f"{EXPECTED_ACTION_RMSNORM_SITES} sites, found {len(matches)}"
        )

    records: list[SwapRecord] = []
    installed: list[SwapRecord] = []
    try:
        for name, original in matches:
            replacement = TorchFusedActionRMSNorm(original)
            record = SwapRecord(name=name, original=original, replacement=replacement)
            _set_submodule(model, name, replacement)
            installed.append(record)
            records.append(record)
    except Exception:
        restore_action_rmsnorms(model, installed)
        raise
    return records


def restore_action_rmsnorms(model: torch.nn.Module, records: list[SwapRecord]) -> None:
    for record in reversed(records):
        _set_submodule(model, record.name, record.original)


@contextmanager
def fused_action_rmsnorms(model: torch.nn.Module) -> Iterator[list[SwapRecord]]:
    records = install_fused_action_rmsnorms(model)
    try:
        yield records
    finally:
        restore_action_rmsnorms(model, records)
