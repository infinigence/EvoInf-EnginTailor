"""Candidate prefill: fresh/prefix attention and recurrent DeltaNet routing."""

from __future__ import annotations

import torch

from .cache import HybridCache

# _runtime is the caller's model module: backend/normalization overrides remain
# live without importing model.py or copying its mutable module-level bindings.

def _prefill_fp8_enabled(self, T, *, _runtime):
    return self._fp8_prefill and T >= self._fp8_min_t


def _prefill_fp8_role(self, role, T, layer=None, *, _runtime):
    if not (self._prefill_fp8_enabled(T) and role in self._fp8_roles):
        return False
    if layer is None:
        return True
    return layer in self._fp8_layer_masks.get(role, ())


def _prefill_gdn_flashinfer_role(self, T, cache: HybridCache, *, _runtime):
    return (
        self._prefill_gdn_flashinfer
        and not self._prefill_gdn_flashinfer_disabled
        and cache.len == 0
        and T > 1
    )


def _prefill_gdn_cu_seqlens(self, T, *, _runtime):
    cu = self._gdn_cu_seqlens.get(T)
    if cu is None:
        cu = _runtime.torch.tensor([0, T], device=self.device, dtype=_runtime.torch.int64)
        self._gdn_cu_seqlens[T] = cu
    return cu


def _mlp_prefill(self, layer, h, *, _runtime):
    p = f"model.layers.{layer}.mlp."
    w = self.w
    T = h.shape[0]
    gate_up_fp8 = self._prefill_fp8_role("mlp_gate_up", T, layer)
    down_fp8 = self._prefill_fp8_role("mlp_down", T, layer)
    if self._prefill_swiglu is _runtime.swiglu_ref and not gate_up_fp8 and not down_fp8:
        return self._mlp(layer, h)
    if gate_up_fp8:
        gate_up = _runtime._linear_fp8(
            h, self.mlp_gate_up_w_fp8[layer], self.mlp_gate_up_w_scale[layer]
        )
    else:
        gate_up = _runtime.torch.cat(
            (_runtime.linear(h, w[p + "gate_proj.weight"]), _runtime.linear(h, w[p + "up_proj.weight"])),
            dim=-1,
        )
    x = self._prefill_swiglu(gate_up)
    if down_fp8:
        return _runtime._linear_fp8(x, self.mlp_down_w_fp8[layer], self.mlp_down_w_scale[layer])
    return _runtime.linear(x, w[p + "down_proj.weight"])


def _gdn_prefill(self, layer, h, cache: HybridCache, *, _runtime):
    """Prefill-only GDN candidate portfolio; oracle `_gdn` is untouched.

        VERDICT (REJECTED-but-kept / task qwen35-2b-rtx5070-prefill-fp8): role
        hooks are kept for re-score, but default auto does not enable GDN fp8.
        The only microbench win (`gdn_qkv`, 1.12x at T=4096) failed e2e when
        composed with the accepted MLP role (gate128 125/128 = 97.7%); the
        other GDN projections were clear RTX 5070 microbench rejects. Use
        ENGINETAILOR_QWEN35_PREFILL_FP8_ROLES=gdn_qkv to rerun the candidate.

        VERDICT (MERGED / task qwen35-2b-rtx5070-prefill-gdn-flashinfer):
        fresh prefill (`cache.len == 0`, `T > 1`) can route the chunk core
        through FlashInfer sm_120a behind ENGINETAILOR_QWEN35_PREFILL_GDN=auto|flashinfer.
        The wrapper pre-normalizes Q/K with the local oracle helper, passes
        alpha=exp(g), and transposes final state back to the torch cache layout.
        """
    T = h.shape[0]
    gdn_roles = ("gdn_qkv", "gdn_z", "gdn_b", "gdn_a", "gdn_out")
    use_gdn_fp8 = any(self._prefill_fp8_role(r, T, layer) for r in gdn_roles)
    use_flashinfer_gdn = self._prefill_gdn_flashinfer_role(T, cache)
    if not (use_gdn_fp8 or use_flashinfer_gdn):
        return self._gdn(layer, h, cache)

    p = f"model.layers.{layer}.linear_attn."
    w = self.w
    B = 1
    hs = h.unsqueeze(0)

    if self._prefill_fp8_role("gdn_qkv", T, layer):
        mixed_qkv = _runtime._linear_fp8(
            hs, self.gdn_qkv_w_fp8[layer], self.gdn_qkv_w_scale[layer]
        ).transpose(1, 2)
    else:
        mixed_qkv = _runtime.linear(hs, w[p + "in_proj_qkv.weight"]).transpose(1, 2)
    if self._prefill_fp8_role("gdn_z", T, layer):
        z = _runtime._linear_fp8(hs, self.gdn_z_w_fp8[layer], self.gdn_z_w_scale[layer])
    else:
        z = _runtime.linear(hs, w[p + "in_proj_z.weight"])
    z = z.reshape(B, T, -1, self.head_v_dim)
    if self._prefill_fp8_role("gdn_b", T, layer):
        b = _runtime._linear_fp8(hs, self.gdn_b_w_fp8[layer], self.gdn_b_w_scale[layer])
    else:
        b = _runtime.linear(hs, w[p + "in_proj_b.weight"])
    if self._prefill_fp8_role("gdn_a", T, layer):
        a = _runtime._linear_fp8(hs, self.gdn_a_w_fp8[layer], self.gdn_a_w_scale[layer])
    else:
        a = _runtime.linear(hs, w[p + "in_proj_a.weight"])

    conv_w = w[p + "conv1d.weight"].squeeze(1)
    has_prior = cache.len > 0
    conv_state = cache.conv[layer]
    recurrent_state = cache.recurrent[layer]

    if has_prior and T == 1:
        mixed_qkv = _runtime.causal_conv1d_update(mixed_qkv, conv_state, conv_w, None, "silu")
    else:
        if has_prior:
            mixed_qkv = _runtime.torch.cat([conv_state, mixed_qkv], dim=-1)
        new_conv = _runtime.F.pad(mixed_qkv, (self.conv_kernel - mixed_qkv.shape[-1], 0))
        conv_state.copy_(new_conv[:, :, -self.conv_kernel :])
        mixed_qkv = _runtime.causal_conv1d_fn(mixed_qkv, conv_w, None, "silu")
        if has_prior:
            mixed_qkv = mixed_qkv[:, :, -T:]

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = _runtime.torch.split(
        mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
    )
    query = query.reshape(B, T, -1, self.head_k_dim)
    key = key.reshape(B, T, -1, self.head_k_dim)
    value = value.reshape(B, T, -1, self.head_v_dim)

    beta = b.sigmoid()
    g = -w[p + "A_log"].float().exp() * _runtime.F.softplus(a.float() + w[p + "dt_bias"])
    if self.num_v_heads // self.num_k_heads > 1:
        rep = self.num_v_heads // self.num_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    if has_prior and T == 1:
        core, last = _runtime.torch_recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=recurrent_state, output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
    elif use_flashinfer_gdn and not has_prior:
        try:
            core, last = _runtime.flashinfer_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=self._prefill_gdn_cu_seqlens(T),
            )
        except Exception:
            self._prefill_gdn_flashinfer_disabled = True
            core, last = _runtime.torch_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=recurrent_state if has_prior else None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
    else:
        core, last = _runtime.torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=recurrent_state if has_prior else None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
    cache.recurrent[layer].copy_(last)

    core = core.reshape(-1, self.head_v_dim)
    z2 = z.reshape(-1, self.head_v_dim)
    core = _runtime.rmsnorm_gated(core, w[p + "norm.weight"], z2, self.eps)
    x = core.reshape(T, -1)
    if self._prefill_fp8_role("gdn_out", T, layer):
        return _runtime._linear_fp8(x, self.gdn_out_w_fp8[layer], self.gdn_out_w_scale[layer])
    return _runtime.linear(x, w[p + "out_proj.weight"])


def _full_attn_prefill(self, layer, h, positions, cache: HybridCache, *, _runtime):
    """Optimized B=1 fresh-prefill full attention; oracle `_full_attn` stays untouched.

        VERDICT (candidate / task qwen35-2b-rtx5070-sm100-transplant): transplant
        of the SM100 long-prefill SDPA/GQA mechanism. For fresh prefill
        (`cache.len == 0`) the explicit additive causal mask and Python-side KV
        repeat are avoidable: PyTorch SDPA can use `is_causal=True` and
        `enable_gqa=True` directly. Prefix/chunked calls fall back to `_full_attn`.
        """
    if cache.len != 0:
        return self._full_attn(layer, h, positions, cache)

    p = f"model.layers.{layer}.self_attn."
    w = self.w
    T = h.shape[0]

    if self._prefill_fp8_role("full_q", T, layer):
        q_gate = _runtime._linear_fp8(h, self.full_q_w_fp8[layer], self.full_q_w_scale[layer])
    else:
        q_gate = _runtime.linear(h, w[p + "q_proj.weight"])
    q_gate = q_gate.view(T, self.n_heads, self.head_dim * 2)
    q, gate = q_gate[..., : self.head_dim], q_gate[..., self.head_dim :]
    gate = gate.reshape(T, -1)

    q = _runtime.gemma_rmsnorm_fast(q, w[p + "q_norm.weight"], self.eps)
    k = _runtime.gemma_rmsnorm_fast(
        _runtime.linear(h, w[p + "k_proj.weight"]).view(T, self.n_kv, self.head_dim),
        w[p + "k_norm.weight"],
        self.eps,
    )
    v = _runtime.linear(h, w[p + "v_proj.weight"]).view(T, self.n_kv, self.head_dim)

    cos, sin = self._cos_sin(positions)
    q, k = _runtime.apply_partial_rope(q, k, cos, sin)

    k_all, v_all = cache.append_kv(layer, k, v)
    qh = q.transpose(0, 1).unsqueeze(0)
    kh = k_all.transpose(0, 1).unsqueeze(0)
    vh = v_all.transpose(0, 1).unsqueeze(0)
    out = _runtime.F.scaled_dot_product_attention(
        qh, kh, vh, is_causal=True, scale=self.scale, enable_gqa=True
    )
    out = out.squeeze(0).transpose(0, 1).reshape(T, -1)
    out = out * _runtime.torch.sigmoid(gate)
    if self._prefill_fp8_role("full_o", T, layer):
        return _runtime._linear_fp8(out, self.full_o_w_fp8[layer], self.full_o_w_scale[layer])
    return _runtime.linear(out, w[p + "o_proj.weight"])


@torch.inference_mode()
def forward_prefill(self, input_ids, cache: HybridCache, *, _runtime):
    """Task-side optimized prefill path; the oracle `forward` remains sacred.

        Transplants the SM100 PP mechanisms that map to hybrid Qwen3.5:
        last-token `lm_head` slicing (default), causal SDPA/GQA for fresh full
        attention prefill (default), and an A/B-gated FlashInfer SwiGLU
        activation (`ENGINETAILOR_QWEN35_PREFILL_SWIGLU=1`) because Qwen3.5 does not carry
        pre-concatenated gate/up weights and the required `cat` can cost more
        memory traffic than it saves.
        """
    w = self.w
    T = input_ids.shape[0]
    positions = _runtime.torch.arange(cache.len, cache.len + T, device=self.device)
    h = w["model.embed_tokens.weight"][input_ids]

    for i, kind in enumerate(self.layer_types):
        residual = h
        h = _runtime.gemma_rmsnorm_fast(h, w[f"model.layers.{i}.input_layernorm.weight"], self.eps)
        if kind == "linear_attention":
            h = self._gdn_prefill(i, h, cache)
        else:
            h = self._full_attn_prefill(i, h, positions, cache)
        h = residual + h
        residual = h
        h = _runtime.gemma_rmsnorm_fast(h, w[f"model.layers.{i}.post_attention_layernorm.weight"], self.eps)
        h = self._mlp_prefill(i, h)
        h = residual + h

    cache.advance(T)
    h = _runtime.gemma_rmsnorm_fast(h, w["model.norm.weight"], self.eps)
    return _runtime.linear(h[-1:], w["lm_head.weight"])
