"""Target-owned BF16 weight packing; the caller's mapping is never consumed."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch


@dataclass(frozen=True)
class Dimensions:
    n_layers: int
    n_heads: int
    n_kv: int
    head_dim: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    eps: float

    @property
    def q_size(self):
        return self.n_heads * self.head_dim

    @property
    def kv_size(self):
        return self.n_kv * self.head_dim


def llama3_inv_freq(cfg, device):
    d = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    base = 1.0 / (
        cfg["rope_theta"] ** (torch.arange(0, d, 2, device=device).float() / d)
    )
    rs = cfg.get("rope_scaling")
    if not rs or rs.get("rope_type", rs.get("type")) != "llama3":
        return base
    factor, low, high, old = (
        rs["factor"],
        rs["low_freq_factor"],
        rs["high_freq_factor"],
        rs["original_max_position_embeddings"],
    )
    wavelen = 2 * math.pi / base
    inv = torch.where(wavelen > old / low, base / factor, base)
    smooth = (old / wavelen - low) / (high - low)
    smoothed = (1 - smooth) / factor * inv + smooth * inv
    medium = ~(wavelen < old / high) * ~(wavelen > old / low)
    return torch.where(medium, smoothed, inv)


@dataclass(frozen=True)
class PreparedWeights:
    """Immutable ownership metadata. Tensor storage is read-only by contract.

    Unpacked tensors remain shared read-only views; packed tensors are newly
    allocated. PyTorch has no read-only tensor type, so external in-place
    mutation of borrowed weights is unsupported.
    """

    dims: Dimensions
    tensors: Mapping[str, torch.Tensor]
    qkv: tuple[torch.Tensor, ...]
    gate_up: tuple[torch.Tensor, ...]
    inv_freq: torch.Tensor

    @property
    def device(self):
        return self.inv_freq.device

    @property
    def dtype(self):
        return self.tensors["model.embed_tokens.weight"].dtype

    @classmethod
    def prepare(cls, cfg, weights):
        if cfg.get("model_type", "llama") != "llama":
            raise ValueError("this target requires a Llama checkpoint")
        if (
            cfg.get("hidden_act", "silu") != "silu"
            or cfg.get("attention_bias", False)
            or cfg.get("mlp_bias", False)
        ):
            raise ValueError("only bias-free SiLU Llama is supported")
        rs = cfg.get("rope_scaling")
        if rs and rs.get("rope_type", rs.get("type")) != "llama3":
            raise ValueError("only unscaled or llama3 RoPE is supported")
        if rs and not (
            rs["factor"] > 0
            and 0 < rs["low_freq_factor"] < rs["high_freq_factor"]
            and rs["original_max_position_embeddings"] > 0
        ):
            raise ValueError("invalid llama3 RoPE scaling")
        d = Dimensions(
            cfg["num_hidden_layers"],
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
            cfg["hidden_size"],
            cfg["intermediate_size"],
            cfg["vocab_size"],
            cfg["rms_norm_eps"],
        )
        if any(
            type(v) is not int or v <= 0
            for v in (
                d.n_layers,
                d.n_heads,
                d.n_kv,
                d.head_dim,
                d.hidden_size,
                d.intermediate_size,
                d.vocab_size,
            )
        ):
            raise ValueError("model dimensions must be positive integers")
        if d.n_heads % d.n_kv or d.head_dim % 2 or d.eps <= 0 or cfg["rope_theta"] <= 0:
            raise ValueError("invalid GQA, RoPE or norm dimensions")
        source = dict(weights)
        if cfg.get("tie_word_embeddings") and "lm_head.weight" not in source:
            source["lm_head.weight"] = source["model.embed_tokens.weight"]
        embed = source["model.embed_tokens.weight"]
        if embed.dtype != torch.bfloat16:
            raise ValueError("the target requires BF16 weights")
        packed_qkv, packed_gu = [], []
        expected = {
            "model.embed_tokens.weight": (d.vocab_size, d.hidden_size),
            "model.norm.weight": (d.hidden_size,),
            "lm_head.weight": (d.vocab_size, d.hidden_size),
        }
        for i in range(d.n_layers):
            p = f"model.layers.{i}."
            expected.update(
                {
                    p + "input_layernorm.weight": (d.hidden_size,),
                    p + "post_attention_layernorm.weight": (d.hidden_size,),
                    p + "self_attn.o_proj.weight": (d.hidden_size, d.q_size),
                    p + "self_attn.q_proj.weight": (d.q_size, d.hidden_size),
                    p + "self_attn.k_proj.weight": (d.kv_size, d.hidden_size),
                    p + "self_attn.v_proj.weight": (d.kv_size, d.hidden_size),
                    p + "mlp.gate_proj.weight": (d.intermediate_size, d.hidden_size),
                    p + "mlp.up_proj.weight": (d.intermediate_size, d.hidden_size),
                    p + "mlp.down_proj.weight": (d.hidden_size, d.intermediate_size),
                }
            )
        for name, shape in expected.items():
            t = source[name]
            if (
                tuple(t.shape) != shape
                or t.dtype != embed.dtype
                or t.device != embed.device
                or not t.is_contiguous()
            ):
                raise ValueError(
                    f"invalid weight layout: {name}; expected {shape} "
                    f"contiguous BF16 on {embed.device}"
                )
        kept = {name: source[name] for name in expected}
        for i in range(d.n_layers):
            p = f"model.layers.{i}."
            packed_qkv.append(
                torch.cat(
                    [
                        kept.pop(p + f"self_attn.{x}_proj.weight")
                        for x in ("q", "k", "v")
                    ]
                )
            )
            packed_gu.append(
                torch.cat(
                    [kept.pop(p + f"mlp.{x}_proj.weight") for x in ("gate", "up")]
                )
            )
        return cls(
            d,
            MappingProxyType(kept),
            tuple(packed_qkv),
            tuple(packed_gu),
            llama3_inv_freq(cfg, embed.device),
        )
