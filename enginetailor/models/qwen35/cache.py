"""Hybrid dense-model state: attention KV plus DeltaNet conv/recurrent buffers.

A request owns one cache. append_kv writes at len without advancing it;
forward/forward_prefill advance once after all layers. Static decode uses its
explicit idx and leaves len management to the existing graph caller.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .model import Qwen35


class HybridCache:
    def __init__(self, model: "Qwen35", max_len: int):
        self.model = model
        self.max_len = max_len
        self.len = 0
        device, dtype = model.device, model.dtype
        self.k = [None] * model.n_layers
        self.v = [None] * model.n_layers
        self.conv = [None] * model.n_layers
        self.recurrent = [None] * model.n_layers
        for i, kind in enumerate(model.layer_types):
            if kind == "full_attention":
                self.k[i] = torch.empty(
                    max_len, model.n_kv, model.head_dim, device=device, dtype=dtype
                )
                self.v[i] = torch.empty(
                    max_len, model.n_kv, model.head_dim, device=device, dtype=dtype
                )
            else:
                self.conv[i] = torch.zeros(
                    1, model.conv_dim, model.conv_kernel, device=device, dtype=dtype
                )
                self.recurrent[i] = torch.zeros(
                    1,
                    model.num_v_heads,
                    model.head_k_dim,
                    model.head_v_dim,
                    device=device,
                    dtype=torch.float32,
                )

    def append_kv(self, layer, k, v):
        t = k.shape[0]
        self.k[layer][self.len : self.len + t] = k
        self.v[layer][self.len : self.len + t] = v
        return self.k[layer][: self.len + t], self.v[layer][: self.len + t]

    def advance(self, t):
        self.len += t
