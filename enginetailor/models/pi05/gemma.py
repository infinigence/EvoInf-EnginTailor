# SPDX-License-Identifier: Apache-2.0
# Derived from LeRobot (https://github.com/huggingface/lerobot), Apache-2.0:
#   src/lerobot/policies/pi0/modeling_pi0.py -- PaliGemmaWithExpertModel.
# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team.
# Modified from upstream -- changes: adapted to the enginetailor pi05 oracle module
# tree and to a patched transformers build providing AdaRMSNorm. See NOTICE.
"""PaliGemma + Gemma-expert backbone for the enginetailor π₀.₅ (Pi05) port.

This is the *trusted community compute primitive* the Pi05 oracle reuses — the
dual-expert PaliGemma wrapper (SigLIP-400M vision + Gemma-2B language) plus a
Gemma-300M action expert. It is vendored into enginetailor (read from the openpi /
LeRobot / mizar-robo reference, which all follow the same reference code) so the
enginetailor oracle owns its own module tree and does **not** import mizar-robo at
runtime; mizar was read for reference only and is never modified.

It depends on a patched ``transformers==4.53.2`` that (a) removes the JAX
dependency from SigLIP and (b) adds AdaRMSNorm (`use_adarms`, `_gated_residual`,
per-layer `input_layernorm(x, cond=...)` returning a gate) to Gemma. That patch
lives in the shared pinned env (see runs/pi05-enginetailor-orin-bringup/vendor-env.md);
we reuse it as-is and never pip-install or upgrade it in-session.

The checkpoint ``pi05_libero_base/model.safetensors`` is keyed to exactly this
module tree (``paligemma_with_expert.paligemma.*`` / ``.gemma_expert.*``), so
``safetensors.torch.load_model`` maps the weights by name with no remapping.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from transformers import GemmaForCausalLM
from transformers import PaliGemmaForConditionalGeneration
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma


class PaliGemmaWithExpertModel(nn.Module):
    """Vision-language backbone (PaliGemma) + Gemma action expert.

    Reference-faithful: the two Gemma stacks share attention over a common KV
    (the action expert attends to the prefix KV produced by the language model
    plus its own suffix keys). The separated-execution paths used by the enginetailor
    oracle are ``paligemma.language_model`` (L-stage prefix) and
    ``gemma_expert.model`` (A-stage denoise); the merged ``forward`` below is the
    reference implementation kept intact for completeness.
    """

    def __init__(
        self,
        vlm_config,
        action_expert_config,
        use_adarms=None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        if use_adarms is None:
            use_adarms = [False, False]
        super().__init__()

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"

        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None

        self.set_precision(precision)

    def set_precision(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        dtype_map = {"bfloat16": torch.bfloat16, "float32": torch.float32}
        if precision not in dtype_map:
            raise ValueError(f"Invalid precision: {precision}. Supported: {list(dtype_map)}")
        self.to(dtype=dtype_map[precision])

    def embed_image(self, image: torch.Tensor):
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
    ):
        """Reference merged/separated forward (kept intact from the reference).

        The enginetailor oracle does not call this path — it drives ``language_model``
        and ``gemma_expert.model`` layer-loops directly (see model_pi05.py) for a
        legible V→L→A staging. This method is retained so the wrapper matches the
        reference API surface exactly.
        """
        if adarms_cond is None:
            adarms_cond = [None, None]
        if inputs_embeds[1] is None:
            prefix_output = self.paligemma.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0] if adarms_cond is not None else None,
            )
            prefix_past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None:
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1] if adarms_cond is not None else None,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            models = [self.paligemma.language_model, self.gemma_expert.model]
            num_layers = self.paligemma.config.text_config.num_hidden_layers

            def compute_layer_complete(layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond):
                query_states, key_states, value_states, gates = [], [], [], []
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    hidden_states, gate = layer.input_layernorm(hidden_states, cond=adarms_cond[i])
                    gates.append(gate)
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                    query_states.append(layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                    key_states.append(layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                    value_states.append(layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2))

                query_states = torch.cat(query_states, dim=2)
                key_states = torch.cat(key_states, dim=2)
                value_states = torch.cat(value_states, dim=2)

                dummy_tensor = torch.zeros(
                    query_states.shape[0], query_states.shape[2], query_states.shape[-1],
                    device=query_states.device, dtype=query_states.dtype,
                )
                cos, sin = self.paligemma.model.language_model.rotary_emb(dummy_tensor, position_ids)
                query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin, unsqueeze_dim=1
                )
                batch_size = query_states.shape[0]
                scaling = self.paligemma.language_model.layers[layer_idx].self_attn.scaling
                att_output, _ = modeling_gemma.eager_attention_forward(
                    self.paligemma.language_model.layers[layer_idx].self_attn,
                    query_states, key_states, value_states, attention_mask, scaling,
                )
                head_dim = self.paligemma.language_model.layers[layer_idx].self_attn.head_dim
                num_heads = self.paligemma.language_model.layers[layer_idx].self_attn.num_heads
                att_output = att_output.reshape(batch_size, -1, num_heads * head_dim)

                outputs_embeds = []
                start_pos = 0
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    end_pos = start_pos + hidden_states.shape[1]
                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])
                    out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])
                    after_first_residual = out_emb.clone()
                    out_emb, gate = layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])
                    mlp_dtype = layer.mlp.up_proj.weight.dtype
                    if out_emb.dtype != mlp_dtype:
                        out_emb = out_emb.to(dtype=mlp_dtype)
                    out_emb = layer.mlp(out_emb)
                    out_emb = modeling_gemma._gated_residual(after_first_residual, out_emb, gate)
                    outputs_embeds.append(out_emb)
                    start_pos = end_pos
                return outputs_embeds

            for layer_idx in range(num_layers):
                inputs_embeds = compute_layer_complete(
                    layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond
                )

            outputs_embeds = []
            for i, hidden_states in enumerate(inputs_embeds):
                out_emb, _ = models[i].norm(hidden_states, cond=adarms_cond[i])
                outputs_embeds.append(out_emb)
            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None

        return [prefix_output, suffix_output], prefix_past_key_values
