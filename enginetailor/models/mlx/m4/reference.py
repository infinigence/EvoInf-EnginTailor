"""Eager Qwen3 reference for independent M4 numerical checks.

The forward uses PyTorch BF16 arithmetic on MPS. CPU is available for seeded
parity checks. Construction consumes projection entries from the supplied
weight dictionary; the request owns its separate KVCache.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def linear(x, w):
    return x @ w.t()


def rmsnorm(x, weight, eps):
    x_fp32 = x.float()
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    normed = x_fp32 * torch.rsqrt(variance + eps)
    return (normed * weight).to(x.dtype)


def _rotate_half(x):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin


class Qwen3:
    def __init__(self, cfg, weights, device, *, model_plan=None):
        if model_plan is not None:
            raise ValueError("the M4 eager reference does not accept an execution plan")
        if torch.device(device).type not in ("cpu", "mps"):
            raise ValueError("the M4 eager reference supports CPU and MPS only")
        self.w = weights
        self.device = device
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim", cfg["hidden_size"] // self.n_heads)
        self.hidden_size = cfg["hidden_size"]
        self.intermediate_size = cfg["intermediate_size"]
        self.vocab_size = cfg["vocab_size"]
        self.eps = cfg["rms_norm_eps"]
        self.rep = self.n_heads // self.n_kv
        self.scale = self.head_dim**-0.5
        self.dtype = weights["model.embed_tokens.weight"].dtype
        self.rope_theta = cfg["rope_theta"]
        d = self.head_dim
        self.inv_freq = 1.0 / (
            cfg["rope_theta"] ** (torch.arange(0, d, 2, device=device).float() / d)
        )
        self.q_size = self.n_heads * self.head_dim
        self.kv_size = self.n_kv * self.head_dim
        self.qkv_w = []
        self.gate_up_w = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            self.qkv_w.append(
                torch.cat(
                    [
                        weights.pop(p + "self_attn.q_proj.weight"),
                        weights.pop(p + "self_attn.k_proj.weight"),
                        weights.pop(p + "self_attn.v_proj.weight"),
                    ],
                    dim=0,
                )
            )
            self.gate_up_w.append(
                torch.cat(
                    [
                        weights.pop(p + "mlp.gate_proj.weight"),
                        weights.pop(p + "mlp.up_proj.weight"),
                    ],
                    dim=0,
                )
            )

    def _cos_sin(self, positions):
        freqs = positions[:, None].float() * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def _attn(self, q, k_all, v_all):
        T, L = q.shape[0], k_all.shape[0]
        past = L - T
        k = k_all.repeat_interleave(self.rep, dim=1)
        v = v_all.repeat_interleave(self.rep, dim=1)
        qh = q.transpose(0, 1).unsqueeze(0)
        kh = k.transpose(0, 1).unsqueeze(0)
        vh = v.transpose(0, 1).unsqueeze(0)
        q_pos = torch.arange(T, device=q.device) + past
        k_pos = torch.arange(L, device=q.device)
        mask = torch.where(
            k_pos.unsqueeze(0) <= q_pos.unsqueeze(1),
            torch.zeros((), dtype=q.dtype, device=q.device),
            torch.full((), torch.finfo(q.dtype).min, dtype=q.dtype, device=q.device),
        )
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=mask, scale=self.scale
        )
        return out.squeeze(0).transpose(0, 1)

    def forward(self, input_ids, cache):
        w = self.w
        T = input_ids.shape[0]
        positions = torch.arange(cache.len, cache.len + T, device=self.device)
        cos, sin = self._cos_sin(positions)
        h = w["model.embed_tokens.weight"][input_ids]

        for i in range(self.n_layers):
            p = f"model.layers.{i}."

            res = h
            x = rmsnorm(h, w[p + "input_layernorm.weight"], self.eps)
            qkv = linear(x, self.qkv_w[i])
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(T, self.n_heads, self.head_dim)
            k = k.view(T, self.n_kv, self.head_dim)
            v = v.view(T, self.n_kv, self.head_dim)
            q = rmsnorm(q, w[p + "self_attn.q_norm.weight"], self.eps)
            k = rmsnorm(k, w[p + "self_attn.k_norm.weight"], self.eps)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            k_all, v_all = cache.append(i, k, v)
            o = self._attn(q, k_all, v_all)
            o = o.reshape(T, self.n_heads * self.head_dim)
            h = res + linear(o, w[p + "self_attn.o_proj.weight"])

            res = h
            x = rmsnorm(h, w[p + "post_attention_layernorm.weight"], self.eps)
            gate_up = linear(x, self.gate_up_w[i])
            gate, up = gate_up.chunk(2, dim=-1)
            h = res + linear(F.silu(gate) * up, w[p + "mlp.down_proj.weight"])

        cache.advance(T)
        h = rmsnorm(h, w["model.norm.weight"], self.eps)
        return linear(h, w["lm_head.weight"])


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
