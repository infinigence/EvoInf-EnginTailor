"""Static decode: idx-driven KV writes and in-place recurrent state updates."""

from __future__ import annotations

import torch

from .cache import HybridCache

# _runtime is the caller's model module: backend/normalization overrides remain
# live without importing model.py or copying its mutable module-level bindings.

def _decode_gemm_role_backend(self, role: str, *, _runtime) -> str:
    """Role map for Qwen3.5 decode-M FlashInfer GEMM candidates.

        VERDICT (MERGED-OPT-IN / task qwen35-2b-rtx5070-decode-gemm-flashinfer):
        ``flashinfer-down`` maps ``mlp.down`` via ``mm_bf16(..., backend="tinygemm")``
        but failed acceptance at top-1 125/128 in the worker scoreboard — keep
        default-off for re-score only.

        ``flashinfer-cudnn-tail`` routes ``attn.v`` / ``gdn.a`` / ``gdn.b`` /
        ``gdn.out`` to cuDNN. Worker same-session claimed small e2e lifts;
        independent cold verify was flatter / noisy at long ctx. Default torch;
        enable with ``ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail``.
        ``forward``/``_full_attn``/``_gdn`` never call this path.
        """
    backend = self.decode_gemm_backend
    if backend == "flashinfer-down":
        return "fi-mm-tinygemm" if role == "mlp.down" else "torch"
    if backend == "flashinfer-cudnn-tail":
        return "fi-mm-cudnn" if role in {"attn.v", "gdn.a", "gdn.b", "gdn.out"} else "torch"
    return "torch"


def _decode_out_buffer(self, role: str, rows: int, cols: int, dtype: torch.dtype, *, _runtime):
    key = (role, rows, cols, dtype)
    out = self._decode_gemm_out.get(key)
    if out is None:
        out = _runtime.torch.empty((rows, cols), device=self.device, dtype=dtype)
        self._decode_gemm_out[key] = out
    return out


def _decode_linear_static(self, role: str, x, w, *, _runtime):
    backend = self._decode_gemm_role_backend(role)
    if backend == "torch" or not x.is_cuda:
        return _runtime.linear(x, w)
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    out = self._decode_out_buffer(role, x2.shape[0], w.shape[0], x2.dtype)
    if backend == "fi-mm-tinygemm":
        y = _runtime.gemm_backends.flashinfer_mm_bf16_linear(x2, w, out=out, backend="tinygemm")
    elif backend == "fi-mm-cudnn":
        y = _runtime.gemm_backends.flashinfer_mm_bf16_linear(x2, w, out=out, backend="cudnn")
    else:
        y = _runtime.linear(x2, w)
    return y.view(*orig_shape[:-1], w.shape[0])


def _gdn_static(self, layer, h, cache: HybridCache, *, _runtime):
    # Decode (T==1, has_prior) specialization of `_gdn`: identical
    # projections + conv update, but the sequential recurrence is a single
    # fused Triton launch that advances `cache.recurrent[layer]` IN PLACE
    # (== the oracle's `cache.recurrent[layer].copy_(last)`). Oracle `_gdn`
    # stays the untouched correctness reference.
    p = f"model.layers.{layer}.linear_attn."
    w = self.w
    B = 1
    hs = h.unsqueeze(0)

    if self._onecopy_role("gdn_qkv", layer):
        mixed_qkv = _runtime._linear_fp8(
            hs, self.gdn_qkv_w_fp8[layer], self.gdn_qkv_w_scale[layer]
        ).transpose(1, 2)
    else:
        mixed_qkv = self._decode_linear_static(
            "gdn.qkv", hs, w[p + "in_proj_qkv.weight"]
        ).transpose(1, 2)
    z = self._decode_linear_static(
        "gdn.z", hs, w[p + "in_proj_z.weight"]
    ).reshape(B, 1, -1, self.head_v_dim)
    b = self._decode_linear_static("gdn.b", hs, w[p + "in_proj_b.weight"])
    a = self._decode_linear_static("gdn.a", hs, w[p + "in_proj_a.weight"])

    conv_w = w[p + "conv1d.weight"].squeeze(1)
    mixed_qkv = _runtime.causal_conv1d_update(
        mixed_qkv, cache.conv[layer], conv_w, None, "silu"
    )

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = _runtime.torch.split(
        mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
    )
    query = query.reshape(B, 1, -1, self.head_k_dim)
    key = key.reshape(B, 1, -1, self.head_k_dim)
    value = value.reshape(B, 1, -1, self.head_v_dim)

    beta = b.sigmoid()
    g = -w[p + "A_log"].float().exp() * _runtime.F.softplus(a.float() + w[p + "dt_bias"])

    core = _runtime.fused_gdn_recurrent_step(
        cache.recurrent[layer], query, key, value, g, beta
    )

    core = core.reshape(-1, self.head_v_dim)
    z2 = z.reshape(-1, self.head_v_dim)
    core = _runtime.fused_rmsnorm_gated(core, w[p + "norm.weight"], z2, self.eps)
    if self._onecopy_role("gdn_out", layer):
        return _runtime._linear_fp8(
            core.reshape(1, -1), self.gdn_out_w_fp8[layer], self.gdn_out_w_scale[layer]
        )
    return self._decode_linear_static(
        "gdn.out", core.reshape(1, -1), w[p + "out_proj.weight"]
    )


def _full_attn_static(self, layer, h, idx, cache: HybridCache, key_pos, *, _runtime):
    p = f"model.layers.{layer}.self_attn."
    w = self.w

    if self._decode_fp8_role("attn_q", layer):
        q_gate = _runtime._linear_fp8(
            h,
            self.decode_attn_q_w_fp8[layer],
            self.decode_attn_q_w_scale[layer],
        )
    else:
        q_gate = self._decode_linear_static(
            "attn.q", h, w[p + "q_proj.weight"]
        )
    q_gate = q_gate.view(1, self.n_heads, self.head_dim * 2)
    q, gate = q_gate[..., : self.head_dim], q_gate[..., self.head_dim :]
    gate = gate.reshape(1, -1)

    q = _runtime.gemma_rmsnorm_fast(q, w[p + "q_norm.weight"], self.eps)
    k = _runtime.gemma_rmsnorm_fast(
        self._decode_linear_static("attn.k", h, w[p + "k_proj.weight"]).view(
            1, self.n_kv, self.head_dim
        ),
        w[p + "k_norm.weight"],
        self.eps,
    )
    v = self._decode_linear_static("attn.v", h, w[p + "v_proj.weight"]).view(
        1, self.n_kv, self.head_dim
    )

    cos, sin = self._cos_sin(idx)
    q, k = _runtime.apply_partial_rope(q, k, cos, sin)

    k_buf, v_buf = cache.k[layer], cache.v[layer]
    k_buf.index_copy_(0, idx, k)
    v_buf.index_copy_(0, idx, v)

    # Split-K flash-decode: stream the bf16 KV once (upcast per tile to fp32
    # in registers, online softmax, fp32 accumulate), parallelized over the
    # KV length so it is memory-bound. head_dim=256 has no fused SDPA kernel
    # (all require <=128); the prior explicit-scores path .float()'d the WHOLE
    # bf16 KV buffer every step, and that fp32 materialization is what made
    # decode scale with max_len (6 attn layers 1.44 ms @4k -> 2.30 ms @8k).
    # Streaming instead: 0.37 ms @4k / 0.61 ms @8k, ~flat like ollama's
    # flash-attn. Keeps fp32 accuracy the gate needs; masked by key_pos<=idx.
    q2 = q.reshape(self.n_heads, self.head_dim)
    out = _runtime.flash_decode(q2, k_buf, v_buf, key_pos, idx, self.scale, self.n_kv, self.rep)
    out = out.to(h.dtype).reshape(1, -1)
    out = out * _runtime.torch.sigmoid(gate)
    return self._decode_linear_static("attn.o", out, w[p + "o_proj.weight"])


def _mlp_static(self, layer, h, *, _runtime):
    """Graph decode MLP body candidate portfolio (fp8 compose + FlashInfer GEMM).

        VERDICT (MERGED-OPT-IN / task qwen35-2b-rtx5070-decode-gemm-compose):
        even-layer `mlp_gate_up` via `ENGINETAILOR_QWEN35_DECODE_FP8_ROLES=mlp_gate_up`
        and `ENGINETAILOR_QWEN35_DECODE_FP8_MLP_GATE_UP_LAYERS=even` is kept default-off.
        Worker same-session claimed ~1.04-1.05x; independent cold verify was
        flatter / noisy at long ctx. Oracle `_mlp` stays bf16.

        VERDICT (MERGED-OPT-IN / task qwen35-2b-rtx5070-decode-gemm-flashinfer):
        when no fp8 body roles are active, `mlp.down` can route through
        `ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND` (flashinfer-down maps mlp.down).
        Default remains torch.
        """
    gate_up_fp8 = self._decode_fp8_role("mlp_gate_up", layer)
    down_fp8 = self._decode_fp8_role("mlp_down", layer)
    onecopy_gate_up = self._onecopy_role("mlp_gate_up", layer)
    p = f"model.layers.{layer}.mlp."
    w = self.w
    if not gate_up_fp8 and not down_fp8 and not onecopy_gate_up:
        return self._decode_linear_static(
            "mlp.down",
            _runtime.F.silu(_runtime.linear(h, w[p + "gate_proj.weight"]))
            * _runtime.linear(h, w[p + "up_proj.weight"]),
            w[p + "down_proj.weight"],
        )

    if onecopy_gate_up:
        # Reuse the prefill fp8 gate_up (one-copy): same rowwise fp8 bytes as
        # the decode-fp8 path, so the bf16 backing can be dropped.
        gate_up = _runtime._linear_fp8(
            h,
            self.mlp_gate_up_w_fp8[layer],
            self.mlp_gate_up_w_scale[layer],
        )
    elif gate_up_fp8:
        gate_up = _runtime._linear_fp8(
            h,
            self.decode_mlp_gate_up_w_fp8[layer],
            self.decode_mlp_gate_up_w_scale[layer],
        )
    else:
        gate_up = _runtime.torch.cat(
            (_runtime.linear(h, w[p + "gate_proj.weight"]), _runtime.linear(h, w[p + "up_proj.weight"])),
            dim=-1,
        )
    x = _runtime.swiglu_ref(gate_up)
    if down_fp8:
        return _runtime._linear_fp8(
            x,
            self.decode_mlp_down_w_fp8[layer],
            self.decode_mlp_down_w_scale[layer],
        )
    return self._decode_linear_static("mlp.down", x, w[p + "down_proj.weight"])


def _lm_head_static(self, h, *, _runtime):
    """Graph decode lm_head candidate portfolio.

        VERDICT (MERGED / task qwen35-2b-rtx5070-decode-lmhead-fp8):
        selective rowwise fp8 is kept only for graph `forward_static()`, behind
        `ENGINETAILOR_QWEN35_DECODE_LM_HEAD=fp8|bf16`. A tiny dynamic bf16 top-k repair
        (`ENGINETAILOR_QWEN35_DECODE_LM_HEAD_TOPK_BF16`, default 4) recomputes only the
        leading fp8 candidates before argmax; K=4 restored the current-main
        gate from pure-fp8 125/128 to the baseline graph 127/128. The eager
        oracle `forward()` and optimized prefill `forward_prefill()` keep bf16
        `lm_head`. Current-main RTX 5070 M=1 microbench measured `lm_head` bf16
        2.8690 ms vs fp8 1.7432 ms (1.65x); e2e gate/bench numbers are recorded
        in RESULT.md.

        VERDICT (MERGED / task qwen35-2b-rtx5070-fp8-fair-decode):
        the top-k bf16 repair can use `ENGINETAILOR_QWEN35_DECODE_LM_HEAD_REPAIR=linear`
        (the original tiny GEMM) or `dot` (rowwise fp32 dot products, default).
        The SGLang-fair task profiled the current K=4 repair/tail at 18.8% of
        4k GPU-busy and found K=2 was not an e2e win, while `dot` preserved
        gate_qwen35 128 at 127/128 and beat the matched 8k seven-repeat linear
        fallback 79.2 -> 82.8/83.5 gen tok/s (1.04-1.05x; noisy absolute
        rows). Keep `linear` as the named fallback.
        """
    if self.lm_head_w_fp8 is not None:
        logits = _runtime._linear_fp8(h, self.lm_head_w_fp8, self.lm_head_w_scale)
        k = min(self.decode_lm_head_topk_bf16, logits.shape[-1])
        if k > 0:
            _, idx = _runtime.torch.topk(logits, k, dim=-1)
            rows = self.w["lm_head.weight"].index_select(0, idx.reshape(-1))
            if self.decode_lm_head_repair_backend == "dot":
                exact = (
                    (rows.float() * h.reshape(-1, h.shape[-1]).float())
                    .sum(dim=-1)
                    .view_as(idx)
                    .to(logits.dtype)
                )
            else:
                exact = _runtime.linear(h.reshape(-1, h.shape[-1]), rows).view_as(idx)
            logits.scatter_(1, idx, exact)
        return logits
    return _runtime.linear(h, self.w["lm_head.weight"])


@torch.inference_mode()
def forward_static(self, input_id, idx, cache: HybridCache, key_pos, *, _runtime):
    w = self.w
    h = w["model.embed_tokens.weight"][input_id]

    for i, kind in enumerate(self.layer_types):
        residual = h
        h = _runtime.gemma_rmsnorm_fast(h, w[f"model.layers.{i}.input_layernorm.weight"], self.eps)
        if kind == "linear_attention":
            h = self._gdn_static(i, h, cache)
        else:
            h = self._full_attn_static(i, h, idx, cache, key_pos)
        h = residual + h
        residual = h
        h = _runtime.gemma_rmsnorm_fast(h, w[f"model.layers.{i}.post_attention_layernorm.weight"], self.eps)
        h = self._mlp_static(i, h)
        h = residual + h

    h = _runtime.gemma_rmsnorm_fast(h, w["model.norm.weight"], self.eps)
    return self._lm_head_static(h)
