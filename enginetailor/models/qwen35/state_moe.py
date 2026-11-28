"""Weights and mutable request buffers for native Qwen3.5-122B-A10B MoE.

Both reference and candidate execution use these exact layouts.  The request
owns its static-address state; graph snapshots and replay remain in
``graph_decode_moe``. This module does not load a checkpoint or create a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from enginetailor.backends import qwen35_moe as be


@dataclass
class Qwen35Weights:
    tensors: dict[str, torch.Tensor | be.DenseFP8Weight]
    experts: tuple[be.ExpertFP8Weight, ...]
    loaded_nbytes: int


class Qwen35State:
    """Static-address full-attention and GDN state for one uniform batch."""

    def __init__(self, batch_size: int, max_context: int, device="cuda"):
        self.batch_size = batch_size
        self.max_context = max_context
        self.device = torch.device(device)
        self.length = 0
        # Full-attention KV is BF16: [layer,B,T,Hkv,D].
        self.k = torch.empty((12, batch_size, max_context, 2, 256), dtype=torch.bfloat16, device=device)
        self.v = torch.empty_like(self.k)
        # Conv state is K-last. Recurrent state is V-major/K-last, the native
        # FlashInfer BF16-state decode layout.
        self.conv = torch.zeros((36, batch_size, 12288, 4), dtype=torch.bfloat16, device=device)
        self.recurrent = torch.zeros((36, batch_size, 64, 128, 128), dtype=torch.bfloat16, device=device)

    def reset(self):
        self.length = 0
        self.conv.zero_()
        self.recurrent.zero_()

    def assert_room(self, tokens: int):
        if self.length + tokens > self.max_context:
            raise ValueError(f"state overflow: {self.length}+{tokens}>{self.max_context}")
