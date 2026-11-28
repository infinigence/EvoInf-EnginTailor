"""Greedy reference trajectory generation shared by gates and research tools.

This is trusted oracle infrastructure. Keep generation, cache commitment and
stopping semantics unchanged when specializing a candidate engine.
"""
from __future__ import annotations


def reference_answer(model, prompt, steps, context, eos):
    import torch
    from enginetailor.kv_cache import KVCache
    with torch.inference_mode():
        cache = KVCache(model.n_layers, context, model.n_kv, model.head_dim, model.device, model.dtype)
        logits = model.forward(torch.tensor(prompt, dtype=torch.long, device=model.device), cache)
        tokens = []
        for _ in range(steps):
            token = int(logits[-1].argmax())
            tokens.append(token)
            if token in eos or len(tokens) == steps:
                break
            logits = model.forward(torch.tensor([token], dtype=torch.long, device=model.device), cache)
        return tokens
