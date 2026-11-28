"""Qwen3 residual/delta stream with explicit prefill and static decode.

Prefill uses three contiguous Q/K/V GEMMs; decode uses one packed GEMM.
Q and K are normalized per head before NeoX RoPE. Only cache.len commits
prefill progress; static decode writes a row but leaves commitment to its caller.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rope_inputs(engine, positions):
    if engine.binding.rope == "flashinfer":
        return None, None, positions.to(torch.int32)
    f = positions[:, None].float() * engine.weights.inv_freq[None, :]
    f = torch.cat((f, f), dim=-1)
    return f.cos().to(engine.weights.dtype), f.sin().to(engine.weights.dtype), positions


def attention(q, k, v, scale, rep):
    paged = getattr(k, "decode_attention", None)
    if callable(paged):
        if v is not k or q.shape[0] != 1:
            raise RuntimeError("paged decode view violated the candidate contract")
        return paged(q, scale=scale)
    t, length = q.shape[0], k.shape[0]
    if t == length:
        return (
            F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                is_causal=True,
                scale=scale,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    q_pos = torch.arange(t, device=q.device) + length - t
    k_pos = torch.arange(length, device=q.device)
    mask = torch.where(
        k_pos[None, :] <= q_pos[:, None],
        torch.zeros((), dtype=q.dtype, device=q.device),
        torch.full((), torch.finfo(q.dtype).min, dtype=q.dtype, device=q.device),
    )
    return (
        F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.repeat_interleave(rep, dim=1).transpose(0, 1)[None],
            v.repeat_interleave(rep, dim=1).transpose(0, 1)[None],
            attn_mask=mask,
            scale=scale,
        )
        .squeeze(0)
        .transpose(0, 1)
    )


def prefill(engine, input_ids, cache):
    weights, d = engine.weights, engine.weights.dims
    w, t = weights.tensors, input_ids.shape[0]
    positions = torch.arange(cache.len, cache.len + t, device=weights.device)
    cos, sin, rope_pos = rope_inputs(engine, positions)
    residual, delta = w["model.embed_tokens.weight"][input_ids], None
    for i in range(d.n_layers):
        p = f"model.layers.{i}."
        if delta is None:
            x = engine.norm(residual, w[p + "input_layernorm.weight"])
        else:
            x, residual = engine.add_norm(
                delta, residual, w[p + "input_layernorm.weight"]
            )
        qw, kw, vw = weights.qkv[i].split([d.q_size, d.kv_size, d.kv_size], dim=0)
        q = (x @ qw.T).view(t, d.n_heads, d.head_dim)
        k = (x @ kw.T).view(t, d.n_kv, d.head_dim)
        v = (x @ vw.T).view(t, d.n_kv, d.head_dim)
        if engine.binding.prefill_qk_store and hasattr(cache, "k"):
            start = int(cache.len)
            loc = torch.arange(
                start, start + t, device=weights.device, dtype=torch.int32
            )
            engine._qk_store(
                q,
                k,
                v,
                w[p + "self_attn.q_norm.weight"],
                w[p + "self_attn.k_norm.weight"],
                cache.k[i].reshape(-1, d.kv_size),
                cache.v[i].reshape(-1, d.kv_size),
                engine.rope_cache(start + t),
                loc,
                loc,
                d.eps,
                is_neox=True,
                rope_dim=d.head_dim,
            )
            k_all, v_all = cache.k[i][: start + t], cache.v[i][: start + t]
        else:
            q = engine.norm(q, w[p + "self_attn.q_norm.weight"])
            k = engine.norm(k, w[p + "self_attn.k_norm.weight"])
            q, k = engine._rope(q, k, cos, sin, rope_pos, weights.rope_theta)
            k_all, v_all = cache.append(i, k, v)
        out = attention(q, k_all, v_all, d.head_dim**-0.5, d.n_heads // d.n_kv)
        attn_delta = out.reshape(t, d.q_size) @ w[p + "self_attn.o_proj.weight"].T
        x, residual = engine.add_norm(
            attn_delta, residual, w[p + "post_attention_layernorm.weight"]
        )
        gate_up = x @ weights.gate_up[i].T
        delta = engine._prefill_mlp(gate_up) @ w[p + "mlp.down_proj.weight"].T
    # Keep the legacy candidate's commitment point (before final norm/logits).
    # The request engine invalidates the entire request if a later operation fails.
    cache.advance(t)
    x, residual = engine.add_norm(delta, residual, w["model.norm.weight"])
    return x[-1:].contiguous() @ w["lm_head.weight"].T


def static(engine, input_id, idx, k_buf, v_buf, key_pos):
    weights, d = engine.weights, engine.weights.dims
    w = weights.tensors
    cos, sin, positions = rope_inputs(engine, idx)
    residual, delta = w["model.embed_tokens.weight"][input_id], None
    allowed = key_pos <= idx
    mask = torch.where(
        allowed,
        allowed.new_zeros((), dtype=weights.dtype),
        torch.full(
            (),
            torch.finfo(weights.dtype).min,
            dtype=weights.dtype,
            device=weights.device,
        ),
    ).view(1, 1, 1, -1)
    for i in range(d.n_layers):
        p = f"model.layers.{i}."
        if delta is None:
            x = engine.norm(residual, w[p + "input_layernorm.weight"])
        else:
            x, residual = engine.add_norm(
                delta, residual, w[p + "input_layernorm.weight"]
            )
        qkv = x @ weights.qkv[i].T
        if engine.binding.qk == "sgl-fused":
            engine._fused_qk(
                qkv,
                d.n_heads,
                d.n_kv,
                d.n_kv,
                d.head_dim,
                d.eps,
                w[p + "self_attn.q_norm.weight"],
                w[p + "self_attn.k_norm.weight"],
                weights.rope_theta,
                True,
                positions.to(torch.int32),
                1.0,
                0.0,
                0.0,
                1.0,
            )
        q, k, v = qkv.split([d.q_size, d.kv_size, d.kv_size], dim=-1)
        q, k, v = (
            q.view(1, d.n_heads, d.head_dim),
            k.view(1, d.n_kv, d.head_dim),
            v.view(1, d.n_kv, d.head_dim),
        )
        if engine.binding.qk == "separate":
            q = engine.norm(q, w[p + "self_attn.q_norm.weight"])
            k = engine.norm(k, w[p + "self_attn.k_norm.weight"])
            q, k = engine._rope(q, k, cos, sin, positions, weights.rope_theta)
        k_buf[i].index_copy_(0, idx, k)
        v_buf[i].index_copy_(0, idx, v)
        out = (
            F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k_buf[i].transpose(0, 1)[None],
                v_buf[i].transpose(0, 1)[None],
                attn_mask=mask,
                scale=d.head_dim**-0.5,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(1, d.q_size)
        )
        attn_delta = out @ w[p + "self_attn.o_proj.weight"].T
        x, residual = engine.add_norm(
            attn_delta, residual, w[p + "post_attention_layernorm.weight"]
        )
        gate_up = x @ weights.gate_up[i].T
        delta = engine._decode_mlp(gate_up) @ w[p + "mlp.down_proj.weight"].T
    x, residual = engine.add_norm(delta, residual, w["model.norm.weight"])
    return x @ w["lm_head.weight"].T
