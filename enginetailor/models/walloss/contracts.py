"""Result, measured scope and executor-name contracts for Wall-OSS candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class CandidateResult:
    """Model-independent result returned by a Wall-OSS candidate."""

    normalized_actions: Any
    actions: Any
    path: str


@dataclass(frozen=True)
class ScopeContract:
    sites: int
    rows: int
    gate_up_width: int
    intermediate: int


@dataclass(frozen=True)
class SwiGLUSwapRecord:
    name: str
    parent: Any
    key: str | int
    original: torch.nn.Module
    replacement: torch.nn.Module


ACCEPTED_EXECUTOR_ATTRIBUTE = "_enginetailor_fixed_index_executor_native_gqa"
CANDIDATE_EXECUTOR_ATTRIBUTE = "_enginetailor_fixed_index_executor_native_gqa_swiglu"
_MISSING = object()

SCOPE_CONTRACTS = {
    "vision": ScopeContract(32, 2048, 6912, 3456),
    "prefix": ScopeContract(36, 606, 22016, 11008),
    "action": ScopeContract(36, 32, 4096, 2048),
}
EXPECTED_SWAP_SITES = sum(contract.sites for contract in SCOPE_CONTRACTS.values())
