"""Ordered Llama computation. No environment reads or generation policy."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos[:, None, :] + torch.cat((-b, a), dim=-1) * sin[:, None, :]


def cos_sin(weights, positions):
    f = positions[:, None].float() * weights.inv_freq[None, :]
    f = torch.cat((f, f), dim=-1)
    return f.cos().to(weights.dtype), f.sin().to(weights.dtype)


def attention(q, k, v, scale, rep, key_shift=0):
    # The legacy serving adapter can supply an explicit paged decode view.
    # No serving module is imported into the standalone target's closure.
    paged_decode = getattr(k, "decode_attention", None)
    if callable(paged_decode) and key_shift == 0:
        if v is not k or q.shape[0] != 1:
            raise RuntimeError("paged decode view violated the candidate contract")
        return paged_decode(q, scale=scale)
    t, length = q.shape[0], k.shape[0]
    if length == t and key_shift == 0:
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
    qp = torch.arange(t, device=q.device) + length - t
    kp = torch.arange(length, device=q.device) + key_shift
    mask = torch.where(
        kp[None, :] <= qp[:, None],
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


@torch.inference_mode()
def eager(engine, ids, cache, key_shift=0):
    weights, d = engine.weights, engine.weights.dims
    w, t = weights.tensors, ids.shape[0]
    cos, sin = cos_sin(
        weights, torch.arange(cache.len, cache.len + t, device=weights.device)
    )
    rope_args = engine.prepare_rope(cos, sin)
    h = w["model.embed_tokens.weight"][ids]
    for i in range(d.n_layers):
        p = f"model.layers.{i}."
        residual = h
        x = engine.norm(h, w[p + "input_layernorm.weight"])
        q, k, v = (x @ weights.qkv[i].T).split([d.q_size, d.kv_size, d.kv_size], dim=-1)
        q, k = engine.rope(
            q.view(t, d.n_heads, d.head_dim),
            k.view(t, d.n_kv, d.head_dim),
            cos,
            sin,
            rope_args,
        )
        k_all, v_all = cache.append(i, k, v.view(t, d.n_kv, d.head_dim))
        out = attention(
            q, k_all, v_all, d.head_dim**-0.5, d.n_heads // d.n_kv, key_shift
        )
        h = residual + out.reshape(t, d.q_size) @ w[p + "self_attn.o_proj.weight"].T
        residual = h
        x = engine.norm(h, w[p + "post_attention_layernorm.weight"])
        h = residual + engine.mlp(i, x) @ w[p + "mlp.down_proj.weight"].T
    h = engine.norm(h, w["model.norm.weight"])
    logits = (h[-1:] if engine.binding.last_logits else h) @ w["lm_head.weight"].T
    # Commit only after all layer and output launches succeeded.
    cache.advance(t)
    return logits


@torch.inference_mode()
def static(engine, input_id, idx, k_buf, v_buf, key_pos):
    weights, d = engine.weights, engine.weights.dims
    w = weights.tensors
    cos, sin = cos_sin(weights, idx)
    h = w["model.embed_tokens.weight"][input_id]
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
        residual = h
        x = engine.norm(h, w[p + "input_layernorm.weight"])
        q, k, v = (x @ weights.qkv[i].T).split([d.q_size, d.kv_size, d.kv_size], dim=-1)
        q = rotate(q.view(1, d.n_heads, d.head_dim), cos, sin)
        k = rotate(k.view(1, d.n_kv, d.head_dim), cos, sin)
        k_buf[i].index_copy_(0, idx, k)
        v_buf[i].index_copy_(0, idx, v.view(1, d.n_kv, d.head_dim))
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k_buf[i].transpose(0, 1)[None],
            v_buf[i].transpose(0, 1)[None],
            attn_mask=mask,
            scale=d.head_dim**-0.5,
            enable_gqa=True,
        )
        h = (
            residual
            + out.squeeze(0).transpose(0, 1).reshape(1, d.q_size)
            @ w[p + "self_attn.o_proj.weight"].T
        )
        residual = h
        x = engine.norm(h, w[p + "post_attention_layernorm.weight"])
        gate, up = (x @ weights.gate_up[i].T).chunk(2, dim=-1)
        h = residual + (F.silu(gate) * up) @ w[p + "mlp.down_proj.weight"].T
    return engine.norm(h, w["model.norm.weight"]) @ w["lm_head.weight"].T
