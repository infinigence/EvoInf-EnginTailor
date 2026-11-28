"""Prefix KV caching -- SGLang's signature trick (RadixAttention), in enginetailor.

Two requests that share a prefix (a system prompt, a few-shot preamble, a common
instruction) compute the *same* KV for that prefix. Prefilling it twice is pure
waste. So we cache the prefix's KV once and reuse it: the second request only
runs the model over its NEW suffix tokens.

Why this is exact (no approximation): attention is causal, so the KV at prefix
position j depends only on tokens 0..j. Computing the prefix's KV alone is
therefore bit-identical to computing it inside the longer sequence -- reuse
changes nothing about the result, only the work done. `bench_prefix.py` asserts
the first token is identical with and without the cache.

Real SGLang stores prefixes in a radix *tree* (so many overlapping prefixes
share), backed by paged KV blocks. Here a flat list of (prefix, KV) is enough to
see the idea and measure the win.
"""

from __future__ import annotations

from .kv_cache import KVCache


class PrefixCache:
    def __init__(self, model, max_len):
        self.model = model
        self.max_len = max_len
        self.store = []  # list of (key: list[int], k_list, v_list, length)

    def lookup(self, tokens):
        """Return (matched_len, prepopulated KVCache) for the longest cached
        prefix of `tokens`, or (0, None) on a miss."""
        toks = tokens.tolist()
        best = None
        for key, k_list, v_list, ln in self.store:
            if ln > (best[3] if best else 0) and ln <= len(toks) and toks[:ln] == key:
                best = (k_list, v_list, ln, ln)
        if best is None:
            return 0, None
        m = self.model
        k_list, v_list, ln, _ = best
        cache = KVCache(m.n_layers, self.max_len, m.n_kv, m.head_dim, m.device, m.dtype)
        for i in range(m.n_layers):
            cache.k[i][:ln].copy_(k_list[i])
            cache.v[i][:ln].copy_(v_list[i])
        cache.len = ln
        return ln, cache

    def insert(self, tokens, cache, length):
        """Store the KV of `tokens[:length]` (from a filled cache)."""
        key = tokens.tolist()[:length]
        k_list = [cache.k[i][:length].clone() for i in range(self.model.n_layers)]
        v_list = [cache.v[i][:length].clone() for i in range(self.model.n_layers)]
        self.store.append((key, k_list, v_list, length))


def prefill(model, tokens, prefix_cache=None):
    """Prefill `tokens`, reusing a cached prefix if available.

    Returns (first_token, cache, computed) where `computed` is how many tokens
    the model actually ran over (the whole point: fewer on a cache hit).
    """
    if prefix_cache is not None:
        ln, cache = prefix_cache.lookup(tokens)
        if cache is not None:
            suffix = tokens[ln:]
            logits = model.forward(suffix, cache)  # appends at position ln
            return int(logits[-1].argmax()), cache, len(suffix)
    cache = KVCache(model.n_layers, prefix_cache.max_len if prefix_cache else len(tokens) + 8,
                    model.n_kv, model.head_dim, model.device, model.dtype)
    logits = model.forward(tokens, cache)
    return int(logits[-1].argmax()), cache, len(tokens)
