"""KV cache for one sequence.

Minimal on purpose: one contiguous preallocated buffer per layer that grows as
tokens are appended. Attention reads *all* cached K/V so far. That's the whole
reason decode is fast -- we never recompute keys/values for past tokens.

A production engine (SGLang) *pages* this: fixed-size blocks in a shared pool so
thousands of sequences share GPU memory, plus a radix tree to reuse the KV of
shared prefixes. Same mechanic, more bookkeeping. This is the seed of that.
"""

from __future__ import annotations

import torch


class KVCache:
    def __init__(self, n_layers, max_len, n_kv_heads, head_dim, device, dtype):
        self.k = [
            torch.empty(max_len, n_kv_heads, head_dim, device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.v = [
            torch.empty(max_len, n_kv_heads, head_dim, device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.len = 0  # number of tokens currently cached

    def append(self, layer, k, v):
        """Write this step's k/v for `layer`, return the full cached range."""
        t = k.shape[0]
        self.k[layer][self.len : self.len + t] = k
        self.v[layer][self.len : self.len + t] = v
        return self.k[layer][: self.len + t], self.v[layer][: self.len + t]

    def advance(self, t):
        """Call once after all layers have appended this step's t tokens."""
        self.len += t
