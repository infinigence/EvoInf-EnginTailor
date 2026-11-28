"""Native text-only Qwen3.5-122B-A10B-MoE runtime semantics.

The explicit reference helpers in this module are the frozen correctness
authority.  Public FP8/GDN kernels are reached only through the separate
``enginetailor.backends.qwen35_moe`` seam.
"""

from __future__ import annotations

import math  # noqa: F401 -- retain the existing module namespace
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from enginetailor.backends import qwen35_moe as be
from enginetailor.models.qwen35.state_moe import Qwen35State, Qwen35Weights  # noqa: F401


class Qwen35Moe:
    """One-target Qwen3.5 MoE engine with reference and candidate seams."""

    checkpoint_native_block_fp8 = True

    def __init__(self, config: dict, weights: Qwen35Weights, device="cuda"):
        self.cfg = config
        self.weights = weights
        self.w = weights.tensors
        self.device = torch.device(device)
        self.layer_types = tuple(config["layer_types"])
        self.eps = float(config["rms_norm_eps"])
        self.hidden = int(config["hidden_size"])
        self.vocab = int(config["vocab_size"])
        self.full_slot = {
            layer: slot
            for slot, layer in enumerate(
                i for i, kind in enumerate(self.layer_types) if kind == "full_attention"
            )
        }
        self.linear_slot = {
            layer: slot
            for slot, layer in enumerate(
                i for i, kind in enumerate(self.layer_types) if kind == "linear_attention"
            )
        }
        rope = config["rope_parameters"]
        rotary_dim = int(config["head_dim"] * rope["partial_rotary_factor"])
        self.rotary_dim = rotary_dim
        self.profile_stages = False
        self.inv_freq = 1.0 / (
            float(rope["rope_theta"])
            ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim)
        )

    def _stage(self, name: str):
        if self.profile_stages:
            return torch.profiler.record_function(name)
        return nullcontext()

    def _tensor(self, name: str) -> torch.Tensor:
        value = self.w[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} is not a plain tensor")
        return value

    def _linear(self, x, name: str, *, reference: bool):
        value = self.w[name]
        if isinstance(value, be.DenseFP8Weight):
            return be.reference_linear(x, value) if reference else be.dense_fp8_linear(x, value)
        return F.linear(x, value)

    def _cos_sin(self, batch: int, start: int, tokens: int, dtype):
        positions = torch.arange(start, start + tokens, device=self.device, dtype=torch.float32)
        freqs = positions[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype)[None, :, :].expand(batch, -1, -1)
        sin = emb.sin().to(dtype)[None, :, :].expand(batch, -1, -1)
        return cos, sin

    @staticmethod
    def _rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    @classmethod
    def apply_text_rope(cls, q, k, cos, sin):
        """Text-only MRoPE: all three axes share positions, so interleaving is identity."""
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        rotary = cos.shape[-1]
        qr, qp = q[..., :rotary], q[..., rotary:]
        kr, kp = k[..., :rotary], k[..., rotary:]
        qr = qr * cos + cls._rotate_half(qr) * sin
        kr = kr * cos + cls._rotate_half(kr) * sin
        return torch.cat((qr, qp), dim=-1), torch.cat((kr, kp), dim=-1)

    def _full_attention(self, x, layer: int, state: Qwen35State, start: int, reference: bool):
        prefix = f"model.language_model.layers.{layer}.self_attn."
        batch, tokens, _ = x.shape
        q_gate = self._linear(x, prefix + "q_proj.weight", reference=reference)
        q_gate = q_gate.view(batch, tokens, 32, 512)
        q, gate = q_gate.chunk(2, dim=-1)
        q = be.rms_norm_offset(q, self._tensor(prefix + "q_norm.weight"), self.eps).transpose(1, 2)
        k = self._linear(x, prefix + "k_proj.weight", reference=reference).view(batch, tokens, 2, 256)
        k = be.rms_norm_offset(k, self._tensor(prefix + "k_norm.weight"), self.eps).transpose(1, 2)
        v = self._linear(x, prefix + "v_proj.weight", reference=reference).view(batch, tokens, 2, 256).transpose(1, 2)
        cos, sin = self._cos_sin(batch, start, tokens, q.dtype)
        q, k = self.apply_text_rope(q, k, cos, sin)

        slot = self.full_slot[layer]
        state.k[slot, :, start : start + tokens].copy_(k.transpose(1, 2))
        state.v[slot, :, start : start + tokens].copy_(v.transpose(1, 2))
        total = start + tokens
        k_all = state.k[slot, :, :total].transpose(1, 2)
        v_all = state.v[slot, :, :total].transpose(1, 2)
        query_pos = torch.arange(start, total, device=x.device)
        key_pos = torch.arange(total, device=x.device)
        causal = key_pos[None, :] <= query_pos[:, None]
        if reference:
            # Independent eager oracle: materialize GQA and explicitly perform
            # FP32 softmax instead of calling the candidate SDPA backend.
            kr = k_all.repeat_interleave(16, dim=1)
            vr = v_all.repeat_interleave(16, dim=1)
            scores = torch.matmul(q, kr.transpose(-1, -2)) * (256**-0.5)
            scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, vr)
        else:
            out = be.full_attention(q, k_all, v_all, causal)
        out = out.transpose(1, 2).contiguous().view(batch, tokens, 8192)
        out = out * torch.sigmoid(gate.reshape(batch, tokens, 8192))
        return self._linear(out, prefix + "o_proj.weight", reference=reference)

    def _gdn(self, x, layer: int, state: Qwen35State, start: int, reference: bool):
        prefix = f"model.language_model.layers.{layer}.linear_attn."
        batch, tokens, _ = x.shape
        mixed = self._linear(x, prefix + "in_proj_qkv.weight", reference=reference).transpose(1, 2)
        z = self._linear(x, prefix + "in_proj_z.weight", reference=reference).view(batch, tokens, 64, 128)
        b = F.linear(x, self._tensor(prefix + "in_proj_b.weight"))
        a = F.linear(x, self._tensor(prefix + "in_proj_a.weight"))
        slot = self.linear_slot[layer]
        conv_state = state.conv[slot]
        conv_weight = self._tensor(prefix + "conv1d.weight").squeeze(1)
        if start and tokens == 1:
            from enginetailor.ops.gdn import causal_conv1d_update  # noqa: PLC0415

            mixed = causal_conv1d_update(mixed, conv_state, conv_weight, activation="silu")
        else:
            from enginetailor.ops.gdn import causal_conv1d_fn  # noqa: PLC0415

            conv_input = torch.cat((conv_state, mixed), dim=-1) if start else mixed
            conv_state.copy_(F.pad(conv_input, (max(4 - conv_input.shape[-1], 0), 0))[..., -4:])
            mixed = causal_conv1d_fn(conv_input, conv_weight, activation="silu")[..., -tokens:]
        mixed = mixed.transpose(1, 2)
        q, k, v = mixed.split((2048, 2048, 8192), dim=-1)
        q = q.view(batch, tokens, 16, 128)
        k = k.view(batch, tokens, 16, 128)
        v = v.view(batch, tokens, 64, 128)

        recurrent = state.recurrent[slot]
        g_log = -self._tensor(prefix + "A_log").float().exp() * F.softplus(
            a.float() + self._tensor(prefix + "dt_bias")
        )
        beta = b.sigmoid()
        if reference:
            from enginetailor.ops.gdn import (  # noqa: PLC0415
                torch_chunk_gated_delta_rule,
                torch_recurrent_gated_delta_rule,
            )

            # Match the independently inspected Transformers oracle: its GVA
            # path repeats 16 Q/K heads to the 64 value/state heads before the
            # torch recurrence.  EngineTailor stores state in FlashInfer's V-major,
            # K-last layout, whereas the torch oracle consumes K-major/V-last.
            q_ref = q.repeat_interleave(4, dim=2)
            k_ref = k.repeat_interleave(4, dim=2)
            recurrent_ref = recurrent.transpose(-1, -2).contiguous()
            fn = torch_recurrent_gated_delta_rule if tokens == 1 else torch_chunk_gated_delta_rule
            core, last = fn(
                q_ref,
                k_ref,
                v,
                g_log,
                beta,
                initial_state=recurrent_ref,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            recurrent.copy_(last.transpose(-1, -2))
        elif tokens == 1:
            core = be.gdn_decode(
                q,
                k,
                v,
                recurrent,
                self._tensor(prefix + "A_log"),
                a,
                self._tensor(prefix + "dt_bias"),
                b,
            )
        else:
            core = be.gdn_prefill(q, k, v, g_log, beta, recurrent)
        core = be.gated_rms_norm(
            core.reshape(-1, 128),
            self._tensor(prefix + "norm.weight"),
            z.reshape(-1, 128),
            self.eps,
        ).reshape(batch, tokens, 8192)
        return self._linear(core, prefix + "out_proj.weight", reference=reference)

    def _moe(self, x, layer: int, *, reference: bool, negative_control: bool):
        prefix = f"model.language_model.layers.{layer}.mlp."
        gate_weight = self._tensor(prefix + "gate.weight")
        logits, indices, scores = be.route_top8(x, gate_weight)
        if negative_control:
            indices = (indices + 1) % 256
            # Convict through the explicit oracle so the control does not rely
            # on mutating the fused backend's hidden routing implementation.
            routed = be.reference_moe(x, indices, scores, self.weights.experts[layer])
        elif reference:
            routed = be.reference_moe(x, indices, scores, self.weights.experts[layer])
        else:
            routed = be.fused_moe_fp8(x, logits, self.weights.experts[layer])

        shared_gate = torch.sigmoid(F.linear(x, self._tensor(prefix + "shared_expert_gate.weight")))
        gate = self._linear(x, prefix + "shared_expert.gate_proj.weight", reference=reference)
        up = self._linear(x, prefix + "shared_expert.up_proj.weight", reference=reference)
        shared = self._linear(F.silu(gate) * up, prefix + "shared_expert.down_proj.weight", reference=reference)
        return routed + shared_gate * shared

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        state: Qwen35State,
        *,
        reference: bool = False,
        negative_control: bool = False,
        logits_last_only: bool = True,
        capture_layer_logits: bool = False,
    ) -> torch.Tensor:
        """Advance a uniform batch by ``T`` tokens and return BF16 logits."""
        if input_ids.ndim != 2 or input_ids.shape[0] != state.batch_size:
            raise ValueError("input_ids must be [state.batch_size,T]")
        tokens = input_ids.shape[1]
        state.assert_room(tokens)
        start = state.length
        h = F.embedding(input_ids, self._tensor("model.language_model.embed_tokens.weight"))
        layer_logits = None
        for layer, kind in enumerate(self.layer_types):
            prefix = f"model.language_model.layers.{layer}."
            residual = h
            x = be.rms_norm_offset(h, self._tensor(prefix + "input_layernorm.weight"), self.eps)
            stage = "qwen35.gdn" if kind == "linear_attention" else "qwen35.full_attention_kv"
            with self._stage(stage):
                if kind == "linear_attention":
                    mixed = self._gdn(x, layer, state, start, reference)
                else:
                    mixed = self._full_attention(x, layer, state, start, reference)
            h = residual + mixed
            residual = h
            x = be.rms_norm_offset(h, self._tensor(prefix + "post_attention_layernorm.weight"), self.eps)
            with self._stage("qwen35.moe_route_permute_gemm_reduce"):
                h = residual + self._moe(x, layer, reference=reference, negative_control=negative_control)
            if capture_layer_logits and layer == 0:
                layer_hidden = be.rms_norm_offset(
                    h, self._tensor("model.language_model.norm.weight"), self.eps
                )
                if logits_last_only:
                    layer_hidden = layer_hidden[:, -1:]
                layer_logits = F.linear(layer_hidden, self._tensor("lm_head.weight"))
        state.length += tokens
        h = be.rms_norm_offset(h, self._tensor("model.language_model.norm.weight"), self.eps)
        if logits_last_only:
            h = h[:, -1:]
        with self._stage("qwen35.lm_head"):
            logits = F.linear(h, self._tensor("lm_head.weight"))
        if capture_layer_logits:
            if layer_logits is None:
                raise RuntimeError("layer-logit capture did not execute")
            return logits, layer_logits
        return logits

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor, state: Qwen35State, chunk_size: int = 1024):
        """Populate real 32K KV/GDN state in bounded activation memory."""
        logits = None
        for start in range(0, input_ids.shape[1], chunk_size):
            logits = self.forward(input_ids[:, start : start + chunk_size], state, logits_last_only=True)
        return logits
