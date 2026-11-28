"""The canonical inventory of operator-harness cases.

An ``Op`` owns its reference and variant portfolio.  This module owns the two
cross-op concerns: which Ops participate in repository-wide scans, and the
shapes used for the cheap CPU smoke pass versus the interactive demo.

Keep new Ops in this one registry so ``enginetailor.smoke`` and ``enginetailor.models.qwen3.demo`` cannot
silently drift into different inventories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..harness import Op
from .attention import attention
from .gdn import gdn
from .mlp import mlp
from .rmsnorm import add_rmsnorm, rmsnorm
from .rope import rope, rope_qk


@dataclass(frozen=True)
class RegisteredOp:
    """One Op plus its repository-wide smoke and demo workloads."""

    name: str
    op: Op
    smoke_shape: Mapping[str, object]
    demo_shape: Mapping[str, object]


OP_REGISTRY = (
    RegisteredOp(
        name="rmsnorm",
        op=rmsnorm,
        smoke_shape={"n_tokens": 8, "dim": 16},
        demo_shape={"n_tokens": 8192, "dim": 8192},
    ),
    RegisteredOp(
        name="add_rmsnorm",
        op=add_rmsnorm,
        smoke_shape={"n_tokens": 4, "dim": 16},
        demo_shape={"n_tokens": 1, "dim": 4096},
    ),
    RegisteredOp(
        name="rope",
        op=rope,
        smoke_shape={"n_tokens": 8, "n_heads": 4, "head_dim": 8},
        demo_shape={"n_tokens": 8192, "n_heads": 32, "head_dim": 128},
    ),
    RegisteredOp(
        name="rope_qk",
        op=rope_qk,
        smoke_shape={"n_tokens": 4, "n_heads": 4, "n_kv": 2, "head_dim": 8},
        demo_shape={"n_tokens": 1, "n_heads": 32, "n_kv": 8, "head_dim": 128},
    ),
    RegisteredOp(
        name="mlp",
        op=mlp,
        smoke_shape={"n_tokens": 4, "dim": 16, "inter": 32},
        # Decode-batch shape (small M): where gate/up GEMM fusion pays off.
        demo_shape={"n_tokens": 8, "dim": 4096, "inter": 14336},
    ),
    RegisteredOp(
        name="attention",
        op=attention,
        smoke_shape={"batch": 1, "n_heads": 2, "seq": 8, "head_dim": 8},
        # 4D layout required by the fused prefill candidates.
        demo_shape={"batch": 2, "n_heads": 16, "seq": 2048, "head_dim": 128},
    ),
    RegisteredOp(
        name="gdn",
        op=gdn,
        smoke_shape={"B": 1, "T": 8, "H": 2, "Dk": 8, "Dv": 8},
        # Deliberately modest: the readable torch oracle is quadratic per chunk.
        demo_shape={"B": 1, "T": 32, "H": 4, "Dk": 32, "Dv": 32},
    ),
)
