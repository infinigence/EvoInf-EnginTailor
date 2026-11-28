# Frozen qualification fixture from cde9bd5768029ba830facf0eab862b6dba03ba51:enginetailor/models/llama/model.py
# Original source SHA256: d92269ee886b4beedc4153df8de47bf8ecca4e7bfb112b35fa2c14a66abbf630
# Deliberately unchanged baseline, never imported by the runtime.
"""Llama-3.1-8B-Instruct eager port for enginetailor (one model one engine).

This is the *second model family* on the substrate. enginetailor was Qwen3(+Qwen3.5)
shaped; this adds a real Llama port so the auto-optimization loop can be verified
against a paper-comparable family (VibeServe Scenario A). It is deliberately a
thin, legible vertical slice — an eager ORACLE `forward` you trust on sight, plus
one faithful optimized candidate (`forward_fast`) that the Llama gate teacher-
forces against the oracle. It reuses the exact same `rmsnorm` / `rope` reference
ops as the Qwen path — that reuse is the whole point of the op library.

How Llama-3.1-8B differs from Qwen3-4B (and what this file encodes):

  1. **No q/k norm.** Qwen3 RMSNorms each attention head after the q/k
     projections and before RoPE. Llama does NOT — q/k go straight from the
     projection into RoPE. (Compare `enginetailor/model.py::Qwen3.forward`.)
  2. **llama3 RoPE scaling.** `rope_scaling.rope_type == "llama3"` rescales the
     inverse frequencies (factor 8, low/high 1/4, orig ctx 8192) so the model
     extrapolates to 128k context. `_llama3_inv_freq` reproduces the HF math
     exactly. Qwen3-4B has `rope_scaling: null`.
  3. **Untied lm_head.** `tie_word_embeddings: false` — a separate
     `lm_head.weight` shard exists (the loader keeps it as-is).
  4. GQA 32/8, head_dim 128, SwiGLU, RMSNorm eps 1e-5 — same shapes/ops family.

The frozen ORACLE is `forward`: reference rmsnorm + reference rope + explicit
additive-mask SDPA. Never optimize it — it is the correctness authority the gate
compares against.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from enginetailor.ops.rmsnorm import reference as rmsnorm
from enginetailor.ops.rope import reference as rope_ref

try:  # fused norm is the real tip kernel; reference path never needs it
    import flashinfer  # noqa: F401
    _HAS_FLASHINFER = True
except ImportError:
    _HAS_FLASHINFER = False


def linear(x, w):
    return x @ w.T


def _llama_rmsnorm(x, weight, eps):
    """Hugging Face Llama RMSNorm ordering for the reference path.

    Llama casts the normalized activation back to the input dtype before the
    weight multiply.  The generic enginetailor RMSNorm reference multiplies in fp32 and
    casts afterward; both are sensible formulations, but they are not the same
    BF16 oracle.
    """
    input_dtype = x.dtype
    y = x.float()
    variance = y.pow(2).mean(dim=-1, keepdim=True)
    y = y * torch.rsqrt(variance + eps)
    return weight * y.to(input_dtype)


def _llama3_inv_freq(cfg, device):
    """Inverse RoPE frequencies with llama3 scaling, bit-for-bit as HF computes
    them (`transformers` ROPE_INIT_FUNCTIONS['llama3']).

    Base inv_freq = 1/theta^(2i/d); then long-wavelength (low-freq) components
    are divided by `factor`, short-wavelength (high-freq) kept, and a smooth
    interpolation is applied in the medium band. `rope_scaling: null` (Qwen)
    would skip this entirely.
    """
    d = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    theta = cfg["rope_theta"]
    base = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))

    rs = cfg.get("rope_scaling")
    if not rs or rs.get("rope_type", rs.get("type")) != "llama3":
        return base

    factor = rs["factor"]
    low_freq_factor = rs["low_freq_factor"]
    high_freq_factor = rs["high_freq_factor"]
    old_ctx = rs["original_max_position_embeddings"]

    low_freq_wavelen = old_ctx / low_freq_factor
    high_freq_wavelen = old_ctx / high_freq_factor

    wavelen = 2 * math.pi / base
    # low-freq (wavelen > low_freq_wavelen): full 1/factor scaling.
    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, base / factor, base)
    # medium band: smooth interpolation between scaled and unscaled.
    smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) / factor * inv_freq_llama + smooth * inv_freq_llama
    is_medium = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium, smoothed, inv_freq_llama)
    return inv_freq_llama


class Llama:
    """Eager Llama-3.1 decoder. `forward` is the frozen oracle; `forward_fast`
    is the faithful optimized candidate the gate validates."""

    def __init__(self, cfg, weights, device, *, model_plan=None, graph_plan=None):
        self.w = weights
        self.device = device
        self.model_plan = model_plan
        self.graph_plan = graph_plan
        if model_plan is not None and getattr(model_plan, "kind", None) != "llama":
            raise ValueError("Llama requires a llama model plan")
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim", cfg["hidden_size"] // self.n_heads)
        self.hidden_size = cfg["hidden_size"]
        self.intermediate_size = cfg["intermediate_size"]
        self.vocab_size = cfg["vocab_size"]
        self.eps = cfg["rms_norm_eps"]
        self.rep = self.n_heads // self.n_kv  # GQA repeat factor
        self.scale = self.head_dim ** -0.5
        self.dtype = weights["model.embed_tokens.weight"].dtype

        self.q_size = self.n_heads * self.head_dim
        self.kv_size = self.n_kv * self.head_dim

        # llama3-scaled RoPE frequencies (precomputed once, exactly like the op).
        self.inv_freq = _llama3_inv_freq(cfg, device)

        # Candidate storage for fused q/k/v and gate/up GEMMs.  The reference
        # path intentionally launches separate projections through row views of
        # these tensors: changing GEMM N changes BF16 accumulation on the target,
        # so a wide fused projection is a candidate, not part of the oracle.
        self.qkv_w = []
        self.gate_up_w = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            self.qkv_w.append(torch.cat([
                weights.pop(p + "self_attn.q_proj.weight"),
                weights.pop(p + "self_attn.k_proj.weight"),
                weights.pop(p + "self_attn.v_proj.weight"),
            ], dim=0))
            self.gate_up_w.append(torch.cat([
                weights.pop(p + "mlp.gate_proj.weight"),
                weights.pop(p + "mlp.up_proj.weight"),
            ], dim=0))

        # Candidate norm backend: fused flashinfer rmsnorm (the real tip kernel;
        # reorders the reduction -> 1-ULP different) when available, else torch's
        # fused rms_norm. Overridable for A/B; the ORACLE `forward` always uses
        # the reference. `ENGINETAILOR_LLAMA_NORM=reference` makes the candidate identical.
        self.norm_backend = (
            model_plan.norm_backend
            if model_plan is not None
            else (
                os.environ.get("ENGINETAILOR_LLAMA_NORM", "").strip()
                or (
                    "flashinfer"
                    if (_HAS_FLASHINFER and device != "cpu")
                    else "torch_fused"
                )
            )
        )

    # ---- shared helpers -------------------------------------------------- #
    def _cos_sin(self, positions):
        freqs = positions[:, None].float() * self.inv_freq[None, :]  # (T, d/2)
        emb = torch.cat((freqs, freqs), dim=-1)                      # (T, d)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def _cand_norm(self, x, weight):
        if self.norm_backend == "flashinfer":
            import flashinfer
            shape = x.shape
            out = flashinfer.norm.rmsnorm(x.reshape(-1, shape[-1]), weight, self.eps)
            return out.reshape(shape)
        if self.norm_backend == "torch_fused":
            return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, self.eps)
        return rmsnorm(x, weight, self.eps)

    # ---- ORACLE attention (frozen) --------------------------------------- #
    def _attn(self, q, k_all, v_all, key_shift=0):
        # q: (T, n_heads, d);  k_all/v_all: (L, n_kv, d). L may exceed T when a
        # prefix is cached. `key_shift` is the neg-control knob (default 0 = the
        # real math); key_shift=1 hides each query's own token -> gate must
        # reject. Explicit additive float mask by GLOBAL position.
        T, L = q.shape[0], k_all.shape[0]
        past = L - T
        k = k_all.repeat_interleave(self.rep, dim=1)  # GQA
        v = v_all.repeat_interleave(self.rep, dim=1)
        qh = q.transpose(0, 1).unsqueeze(0)
        kh = k.transpose(0, 1).unsqueeze(0)
        vh = v.transpose(0, 1).unsqueeze(0)
        q_pos = torch.arange(T, device=q.device) + past
        k_pos = torch.arange(L, device=q.device) + key_shift
        mask = torch.where(
            k_pos.unsqueeze(0) <= q_pos.unsqueeze(1),
            torch.zeros((), dtype=q.dtype, device=q.device),
            torch.full((), torch.finfo(q.dtype).min, dtype=q.dtype, device=q.device),
        )
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=self.scale)
        return out.squeeze(0).transpose(0, 1)  # (T, n_heads, d)

    def _attn_prefill(self, q, k_all, v_all):
        """Pure-prefill (L==T) causal SDPA with in-kernel GQA — same triangle as
        `_attn`, no explicit mask, no KV materialization. Falls back to the
        oracle path when a prefix is cached (L != T)."""
        paged_decode = getattr(k_all, "decode_attention", None)
        if callable(paged_decode):
            if v_all is not k_all or q.shape[0] != 1:
                raise RuntimeError("paged decode view violated the candidate contract")
            return paged_decode(q, scale=self.scale)
        T, L = q.shape[0], k_all.shape[0]
        if L != T:
            return self._attn(q, k_all, v_all)
        qh = q.transpose(0, 1).unsqueeze(0)
        kh = k_all.transpose(0, 1).unsqueeze(0)
        vh = v_all.transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, is_causal=True, scale=self.scale, enable_gqa=True)
        return out.squeeze(0).transpose(0, 1)

    # ---- ORACLE forward (THE correctness authority; never optimize) ------ #
    @torch.inference_mode()
    def forward(self, input_ids, cache):
        w = self.w
        T = input_ids.shape[0]
        positions = torch.arange(cache.len, cache.len + T, device=self.device)
        cos, sin = self._cos_sin(positions)
        h = w["model.embed_tokens.weight"][input_ids]

        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            res = h
            x = _llama_rmsnorm(h, w[p + "input_layernorm.weight"], self.eps)
            q_w, k_w, v_w = self.qkv_w[i].split(
                [self.q_size, self.kv_size, self.kv_size], dim=0)
            q = linear(x, q_w).view(T, self.n_heads, self.head_dim)
            k = linear(x, k_w).view(T, self.n_kv, self.head_dim)
            v = linear(x, v_w).view(T, self.n_kv, self.head_dim)
            # Llama: NO q/k norm (unlike Qwen3). Straight into RoPE.
            q = rope_ref(q, cos, sin)
            k = rope_ref(k, cos, sin)
            k_all, v_all = cache.append(i, k, v)
            o = self._attn(q, k_all, v_all)
            o = o.reshape(T, self.n_heads * self.head_dim)
            h = res + linear(o, w[p + "self_attn.o_proj.weight"])

            res = h
            x = _llama_rmsnorm(
                h, w[p + "post_attention_layernorm.weight"], self.eps)
            gate_w, up_w = self.gate_up_w[i].chunk(2, dim=0)
            gate = linear(x, gate_w)
            up = linear(x, up_w)
            h = res + linear(F.silu(gate) * up, w[p + "mlp.down_proj.weight"])

        cache.advance(T)
        h = _llama_rmsnorm(h, w["model.norm.weight"], self.eps)
        return linear(h, w["lm_head.weight"])  # (T, vocab)

    @torch.inference_mode()
    def forward_batched(self, input_rows, caches):
        """Correct reference fallback for multiple independent requests.

        Phase 0 has no vectorized Llama batch kernel yet.  This explicit loop is
        the stable correctness contract that a future batched path must match.
        """
        if len(input_rows) != len(caches):
            raise ValueError("input_rows and caches must have the same length")
        return [self.forward(row, cache) for row, cache in zip(input_rows, caches)]

    # ---- CANDIDATE forward (gate validates this vs the oracle) ----------- #
    @torch.inference_mode()
    def forward_fast(self, input_ids, cache, key_shift=0):
        """Default candidate path: eager prefill, CUDA-graph B=1 decode.

        ``ENGINETAILOR_LLAMA_DECODE=eager`` is the operational kill switch and restores
        the exact pre-qualification ``forward_fast`` implementation retained as
        :meth:`forward_fast_eager`.  A graph is captured lazily per request on
        its first one-token decode; prefill and the broken-kernel control remain
        eager, and CPU execution never enters the CUDA graph path.

        VERDICT (MERGED, default-ON / task
        llama31-sm100-graph-decode-winqual): warm, exclusive paired wall latency
        is 24.442 -> 4.744 ms/token at 4k and 21.634 -> 4.900 at 8k
        (5.15x / 4.42x); the default path passes the Llama gate at 126/128
        (98.4%).  Use the eager kill switch to re-score the preserved baseline.
        """
        use_graph = (
            self.model_plan.decode_graph
            if self.model_plan is not None
            else os.environ.get("ENGINETAILOR_LLAMA_DECODE", "graph").strip().lower()
            not in ("eager", "0", "false", "off", "no")
        )
        if (use_graph and key_shift == 0 and input_ids.is_cuda
                and input_ids.numel() == 1 and cache.len > 0):
            return self._forward_fast_graph(input_ids, cache)
        return self.forward_fast_eager(input_ids, cache, key_shift=key_shift)

    @torch.inference_mode()
    def _forward_fast_graph(self, input_ids, cache):
        decoder = getattr(cache, "_llama_graph_decoder", None)
        if decoder is None:
            # Import lazily to keep model_llama importable in the CPU smoke gate
            # and to avoid a module-level model <-> graph_decode cycle.
            from enginetailor.models.qwen3.graph_decode import GraphDecoder

            max_len = int(cache.k[0].shape[0])
            # KVCache uses torch.empty.  Static attention reads the fixed full
            # buffer behind a mask, so make masked tail values finite before
            # capture while preserving the already-computed prefix exactly.
            for k, v in zip(cache.k, cache.v):
                k[cache.len:].zero_()
                v[cache.len:].zero_()
            decoder = GraphDecoder(
                self,
                max_len,
                k_buf=cache.k,
                v_buf=cache.v,
                graph_plan=self.graph_plan,
            )
            decoder.cur_len = cache.len
            decoder.capture(input_ids)
            cache._llama_graph_decoder = decoder

        if decoder.cur_len != cache.len:
            raise RuntimeError(
                "Llama graph decoder and KVCache length diverged; create a "
                "fresh cache or use ENGINETAILOR_LLAMA_DECODE=eager")
        logits = decoder.step_logits(input_ids)
        cache.len = decoder.cur_len
        return logits

    @torch.inference_mode()
    def forward_fast_eager(self, input_ids, cache, key_shift=0):
        """Faithful optimized path: fused rmsnorm (reordered reduction, 1-ULP
        class) + causal-SDPA prefill fast path. Same math as the oracle; the gate
        teacher-forces it against `forward` and expects top-1 >= 98%. `key_shift`
        is the negative-control off-by-one that must break it.

        VERDICT (KEPT baseline / task llama31-sm100-graph-decode-winqual): this
        is the exact former public ``forward_fast`` body and remains runnable
        through ``ENGINETAILOR_LLAMA_DECODE=eager`` for rollback and future A/B work.
        It measured 24.442/21.634 ms/token at 4k/8k versus the accepted graph
        path's 4.744/4.900 ms/token; it is kept as a rollback, not the default.
        """
        w = self.w
        T = input_ids.shape[0]
        positions = torch.arange(cache.len, cache.len + T, device=self.device)
        cos, sin = self._cos_sin(positions)
        h = w["model.embed_tokens.weight"][input_ids]

        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            res = h
            x = self._cand_norm(h, w[p + "input_layernorm.weight"])
            qkv = linear(x, self.qkv_w[i])
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(T, self.n_heads, self.head_dim)
            k = k.view(T, self.n_kv, self.head_dim)
            v = v.view(T, self.n_kv, self.head_dim)
            # Fused q+k RoPE: one flashinfer cos/sin-cache kernel replaces the
            # two per-layer reference cat+mul+add calls (top prefill residual;
            # attribution runs/llama31-sm100-pp-postfuse-confirm). Fed enginetailor's own
            # llama3-scaled cos/sin so the scaling is preserved exactly. Local
            # import keeps __init__ + module scope guard-frozen; exact
            # reference fallback lives in the backend (kill switch
            # ENGINETAILOR_LLAMA_PP_ROPE_FUSED=0).
            from enginetailor.backends import rope as rope_be
            q, k = rope_be.llama_apply_rope_fused(
                q,
                k,
                cos,
                sin,
                enabled=(
                    self.model_plan.prefill_rope_fused
                    if self.model_plan is not None
                    else None
                ),
            )
            k_all, v_all = cache.append(i, k, v)
            if key_shift == 0:
                o = self._attn_prefill(q, k_all, v_all)
            else:  # negative control: exercise the explicit-mask path w/ shift
                o = self._attn(q, k_all, v_all, key_shift=key_shift)
            o = o.reshape(T, self.n_heads * self.head_dim)
            h = res + linear(o, w[p + "self_attn.o_proj.weight"])

            res = h
            x = self._cand_norm(h, w[p + "post_attention_layernorm.weight"])
            # Source-fused gate_up->SwiGLU epilogue (bf16 prefill). All state and
            # the enable/shape-probe/kill-switch logic live in dg_swiglu (keeps
            # __init__ + module scope guard-frozen); this is a lazy, cached, T>=2048
            # fast path with an exact two-kernel fallback. Local import so no new
            # module-level binding is introduced here.
            from enginetailor.backends import dg_swiglu
            h_mlp = dg_swiglu.llama_mlp_gate_up(self, i, x, T)
            h = res + linear(h_mlp, w[p + "mlp.down_proj.weight"])

        cache.advance(T)
        h = self._cand_norm(h, w["model.norm.weight"])
        # Last-token lm_head slice (default ON). The prefill lm_head GEMM runs
        # over ALL T final-norm rows, but only logits[-1] is ever consumed:
        # every forward_fast / forward_fast_batched reader in gate_llama.py
        # (candidate/batched/prefix teacher-forcing, probe, decode) and
        # bench_llama.py takes `logits[-1]` (audited — no consumer indexes a
        # position < T-1). Slicing the final row before the [vocab] GEMM shrinks
        # it from M=T (4096/8192) to M=1 and is BIT-IDENTICAL for the consumed
        # row: linear(h, W)[-1] == linear(h[-1:], W)[0] (h[-1:] is the contiguous
        # last row, same weight, same matmul reduction). The KV cache is fully
        # populated for all T positions above, so prefix reuse is unaffected;
        # decode (T=1) is a no-op slice. Returning [1, vocab] is safe since every
        # consumer takes [-1]. Kill switch ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE=0 restores
        # the exact former full-[T, vocab] logits path.
        #
        # VERDICT (task llama31-sm100-pp-lmhead-slice): op-level torch.equal True
        # at T=4096/8192 (linear(h,W)[-1] == linear(h[-1:],W)[0], and the shipped
        # forward_fast OFF[-1] == ON[-1]). Paired same-session exclusive A/B +
        # gate/anchor numbers are recorded in
        # runs/llama31-sm100-pp-lmhead-slice/RESULT.md. Disable with
        # ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE=0.
        lm_head_w = w["lm_head.weight"]
        use_lm_head_slice = (
            self.model_plan.prefill_lm_head_slice
            if self.model_plan is not None
            else os.environ.get("ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE", "1").strip().lower()
            not in ("0", "false", "off", "no")
        )
        if use_lm_head_slice:
            return linear(h[-1:], lm_head_w)
        return linear(h, lm_head_w)

    @torch.inference_mode()
    def forward_fast_batched(self, input_rows, caches, key_shift=0):
        """Candidate multi-request eager fallback until a true batch graph lands."""
        if len(input_rows) != len(caches):
            raise ValueError("input_rows and caches must have the same length")
        return [
            self.forward_fast_eager(row, cache, key_shift=key_shift)
            for row, cache in zip(input_rows, caches)
        ]

    @torch.inference_mode()
    def forward_static(self, input_id, idx, k_buf, v_buf, key_pos):
        """Llama-compatible fixed-buffer decode step for ``GraphDecoder``.

        ``input_id`` and ``idx`` are one-element CUDA tensors updated in place
        between graph replays.  Every tensor shape stays fixed: K/V are written
        at ``idx`` and attention reads the whole buffer behind a tensor-valued
        length mask.  This is the existing ``GraphDecoder`` contract with the
        Qwen-only q/k normalization removed and Llama-3 RoPE retained.

        VERDICT (MERGED, WIN, default-ON / task
        llama31-sm100-graph-decode-winqual): graph replay agrees 128/128 at both
        4k and 8k and the full Llama gate passes 126/128 (98.4%).  Exclusive
        paired wall latency is 24.442 -> 4.744 ms/token at 4k and 21.634 ->
        4.900 at 8k, clearing both task bars.  The eager ``forward`` oracle is
        untouched; ``ENGINETAILOR_LLAMA_DECODE=eager`` retains the old candidate path.
        """
        w = self.w
        cos, sin = self._cos_sin(idx)
        h = w["model.embed_tokens.weight"][input_id]

        neg = torch.finfo(self.dtype).min
        allowed = key_pos <= idx
        mask = torch.where(
            allowed,
            allowed.new_zeros((), dtype=self.dtype),
            torch.full((), neg, dtype=self.dtype, device=self.device),
        ).view(1, 1, 1, -1)

        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            res = h
            x = self._cand_norm(h, w[p + "input_layernorm.weight"])
            qkv = linear(x, self.qkv_w[i])
            q, k, v = qkv.split(
                [self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(1, self.n_heads, self.head_dim)
            k = k.view(1, self.n_kv, self.head_dim)
            v = v.view(1, self.n_kv, self.head_dim)
            q = rope_ref(q, cos, sin)
            k = rope_ref(k, cos, sin)
            k_buf[i].index_copy_(0, idx, k)
            v_buf[i].index_copy_(0, idx, v)

            qh = q.transpose(0, 1).unsqueeze(0)
            kh = k_buf[i].transpose(0, 1).unsqueeze(0)
            vh = v_buf[i].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(
                qh,
                kh,
                vh,
                attn_mask=mask,
                scale=self.scale,
                enable_gqa=True,
            )
            o = o.squeeze(0).transpose(0, 1).reshape(
                1, self.n_heads * self.head_dim)
            h = res + linear(o, w[p + "self_attn.o_proj.weight"])

            res = h
            x = self._cand_norm(h, w[p + "post_attention_layernorm.weight"])
            gate_up = linear(x, self.gate_up_w[i])
            gate, up = gate_up.chunk(2, dim=-1)
            h = res + linear(
                F.silu(gate) * up, w[p + "mlp.down_proj.weight"])

        h = self._cand_norm(h, w["model.norm.weight"])
        return linear(h, w["lm_head.weight"])

    def _attn_prefill_batched(self, q, k, v, B, T):
        """Per-row causal attention for BATCHED prefill (B uniform-length rows).

        q: (B*T, n_heads, d); k/v: (B*T, n_kv, d), row-major. Same block-diagonal
        causal triangle as ``_attn_prefill`` — row b sees only its own T keys.
        """
        qh = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        kh = k.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        vh = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, is_causal=True, scale=self.scale, enable_gqa=True)
        return out.transpose(1, 2).reshape(B * T, self.n_heads, self.head_dim)

    @torch.inference_mode()
    def forward_prefill_batched(self, input_ids, k_bufs, v_bufs, attn=None,
                                lengths=None):
        """TRUE batched prefill for B prompts — ContinuousBatchEngine admit path.

        ``input_ids``: (B, T). ``k_bufs``/``v_bufs``: per-layer
        (B, max_len, n_kv, head_dim). Returns (B, vocab) last-token logits.

        PAD-TO-BUCKET: optional ``lengths`` (len B) gathers logits at each row's
        real last position; callers mirror only ``[:lengths[b]]`` KV. No q/k
        norm (Llama). Same fused candidate kernels as ``forward_fast_eager``
        where cheap (cand norm + fused RoPE); SwiGLU stays the two-kernel form
        for ENABLE simplicity (T and N vary under serve).
        """
        w = self.w
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        N = B * T
        positions = torch.arange(T, device=self.device).repeat(B)  # (N,)
        cos, sin = self._cos_sin(positions)
        h = w["model.embed_tokens.weight"][input_ids.reshape(N)]

        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            res = h
            x = self._cand_norm(h, w[p + "input_layernorm.weight"])
            qkv = linear(x, self.qkv_w[i])
            q, k, v = qkv.split(
                [self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(N, self.n_heads, self.head_dim)
            k = k.view(N, self.n_kv, self.head_dim)
            v = v.view(N, self.n_kv, self.head_dim)
            # Reference RoPE on already-correct (N,) tables (arange(T).repeat(B)).
            # llama_apply_rope_fused rebuilds arange(q.shape[0]) and would assign
            # 0..N-1 across rows — wrong for B>1.
            q = rope_ref(q, cos, sin)
            k = rope_ref(k, cos, sin)
            k_bufs[i][:, :T].copy_(k.view(B, T, self.n_kv, self.head_dim))
            v_bufs[i][:, :T].copy_(v.view(B, T, self.n_kv, self.head_dim))
            if attn is not None:
                o = attn(q, k, v)
            else:
                o = self._attn_prefill_batched(q, k, v, B, T)
            o = o.reshape(N, self.n_heads * self.head_dim)
            h = res + linear(o, w[p + "self_attn.o_proj.weight"])

            res = h
            x = self._cand_norm(h, w[p + "post_attention_layernorm.weight"])
            gate_up = linear(x, self.gate_up_w[i])
            gate, up = gate_up.chunk(2, dim=-1)
            h = res + linear(
                F.silu(gate) * up, w[p + "mlp.down_proj.weight"])

        h = self._cand_norm(h, w["model.norm.weight"])
        xr = h.view(B, T, -1)
        if lengths is None:
            last = xr[:, -1, :].contiguous()
        else:
            if not torch.is_tensor(lengths):
                lengths = torch.as_tensor(
                    lengths, device=self.device, dtype=torch.long)
            idx = (lengths.to(self.device, torch.long) - 1).clamp_min_(0)
            rows = torch.arange(B, device=self.device)
            last = xr[rows, idx, :].contiguous()
        return linear(last, w["lm_head.weight"])

    @torch.inference_mode()
    def forward_static_batched(
        self, input_ids, idx, batch_idx, k_buf, v_buf, key_pos,
        exact_len=False, uniform_index=False, kv_buf=None,
    ):
        """``forward_static`` with a batch dimension for ``BatchedGraphDecoder``.

        Decode B sequences in one step. No q/k norm (Llama). KV layout is
        (B, max_len, n_kv, d) — the ContinuousBatchEngine / BatchedGraphDecoder
        contract. ``kv_buf`` is the optional combined
        (B, max_len, 2, n_kv, d) storage used by the non-GEMM candidate.
        """
        del exact_len  # API parity; SDPA mask path only for ENABLE
        # Guard-safe batched-decode RoPE fusion (task llama31-sm100-serve-
        # postoverlap-rope-reland). FUNCTION-LOCAL import — no module-level
        # import/binding is added to this frozen-registered module, so the
        # oracle guard sees no ambient change. Read the kill switch ONCE here
        # (baked into the captured decode graph). OFF => the byte-identical two
        # `rope_ref` calls below (exact current tip).
        from enginetailor.backends.rope import (
            llama_apply_rope_fused_batched as _batch_rope_fused,
            llama_batch_rope_enabled as _batch_rope_enabled,
        )
        _use_batch_rope = (
            self.model_plan.batch_rope_fused
            if self.model_plan is not None
            else _batch_rope_enabled()
        )
        # Guard-safe env-gated fp8 gate/up+down decode-GEMM path (task llama31-
        # sm100-serve-fp8-gate-probe, backlog LS11). FUNCTION-LOCAL import; kill
        # switch read ONCE here (baked into the captured decode graph). OFF
        # restores the byte-identical bf16 `linear` MLP below.
        from enginetailor.backends.fp8_gemm import (
            llama_decode_gemm_fp8_enabled as _decode_fp8_enabled,
            llama_decode_mlp_fp8 as _decode_mlp_fp8,
        )
        _use_decode_fp8 = (
            self.model_plan.decode_gemm_fp8
            if self.model_plan is not None
            else _decode_fp8_enabled()
        )
        _decode_fp8_backend = (
            self.model_plan.decode_fp8_backend
            if self.model_plan is not None
            else None
        )
        # LS18R non-GEMM recovery candidate. Keep every binding function-local:
        # Llama's module/class roots and eager oracle remain frozen. The master
        # selection and component flags are read while this method is captured
        # into the served CUDA graph. Master OFF executes the literal current-tip
        # loop below; ON is reached only with CUDA inputs, the decoder's existing
        # combined KV storage, and the two required FlashInfer entrypoints.
        from enginetailor.backends.nongemm_fusion import (
            fused_add_norm as _fused_add_norm,
            fusion_flags as _fusion_flags,
            nongemm_fusion_available as _nongemm_available,
            nongemm_fusion_enabled as _nongemm_enabled,
            rejected_silu_and_mul as _rejected_silu_and_mul,
            rejected_swiglu_available as _rejected_swiglu_available,
            rope_inplace_qkv as _rope_inplace_qkv,
        )
        nongemm_selected = (
            self.model_plan.decode_nongemm_fusion
            if self.model_plan is not None
            else _nongemm_enabled()
        )
        _use_nongemm = (
            input_ids.is_cuda
            and kv_buf is not None
            and nongemm_selected
            and _nongemm_available()
        )
        _kv_fused = _swiglu_reject = _add_norm_fused = False
        if _use_nongemm:
            if self.model_plan is not None:
                _kv_fused = self.model_plan.nongemm_combined_kv
                _swiglu_reject = self.model_plan.nongemm_swiglu
                _add_norm_fused = self.model_plan.nongemm_add_norm
            else:
                _kv_fused, _swiglu_reject, _add_norm_fused = _fusion_flags()
            if _swiglu_reject and not _rejected_swiglu_available():
                raise RuntimeError(
                    "ENGINETAILOR_NGF_SWIGLU=1 selected, but the retained "
                    "flashinfer.silu_and_mul arm is unavailable"
                )
        w = self.w
        B = input_ids.shape[0]
        cos, sin = self._cos_sin(idx)
        h = w["model.embed_tokens.weight"][input_ids]  # (B, hidden)

        neg = torch.finfo(self.dtype).min
        idx0 = idx[:1]
        idx_for_mask = idx0 if uniform_index else idx
        allowed = key_pos.unsqueeze(0) <= idx_for_mask.unsqueeze(1)
        mask = torch.where(
            allowed,
            allowed.new_zeros((), dtype=self.dtype),
            torch.full((), neg, dtype=self.dtype, device=self.device),
        )
        mask = mask.view(1 if uniform_index else B, 1, 1, -1)

        if _use_nongemm:
            # Carry a pending residual delta so fused_add_rmsnorm can fold the
            # exact same BF16 additions into the following norms. Combined-KV
            # and add/norm have independent diagnostic sub-gates. The retained
            # SwiGLU reject is explicit-only and never follows the master.
            residual = h
            delta = None
            for i in range(self.n_layers):
                p = f"model.layers.{i}."
                input_norm_w = w[p + "input_layernorm.weight"]
                if delta is None:
                    x = self._cand_norm(residual, input_norm_w)
                elif _add_norm_fused:
                    x, residual = _fused_add_norm(
                        delta, residual, input_norm_w, self.eps
                    )
                else:
                    residual = residual + delta
                    x = self._cand_norm(residual, input_norm_w)

                qkv = linear(x, self.qkv_w[i])
                if _kv_fused:
                    q, _k, _v, kv_src = _rope_inplace_qkv(
                        qkv,
                        self.q_size,
                        self.kv_size,
                        self.n_heads,
                        self.n_kv,
                        self.head_dim,
                        cos,
                        sin,
                    )
                    if uniform_index:
                        kv_buf[i].index_copy_(
                            1, idx0, kv_src.unsqueeze(1)
                        )
                    else:
                        kv_buf[i][batch_idx, idx] = kv_src
                else:
                    q, k, v = qkv.split(
                        [self.q_size, self.kv_size, self.kv_size],
                        dim=-1,
                    )
                    q = q.view(B, self.n_heads, self.head_dim)
                    k = k.view(B, self.n_kv, self.head_dim)
                    v = v.view(B, self.n_kv, self.head_dim)
                    if _use_batch_rope:
                        q, k = _batch_rope_fused(q, k, cos, sin)
                    else:
                        q = rope_ref(q, cos, sin)
                        k = rope_ref(k, cos, sin)
                    if uniform_index:
                        k_buf[i].index_copy_(1, idx0, k.unsqueeze(1))
                        v_buf[i].index_copy_(1, idx0, v.unsqueeze(1))
                    else:
                        k_buf[i][batch_idx, idx] = k
                        v_buf[i][batch_idx, idx] = v

                qh = q.unsqueeze(2)
                kh = k_buf[i].transpose(1, 2)
                vh = v_buf[i].transpose(1, 2)
                o = F.scaled_dot_product_attention(
                    qh,
                    kh,
                    vh,
                    attn_mask=mask,
                    scale=self.scale,
                    enable_gqa=True,
                )
                o = o.squeeze(2).reshape(
                    B, self.n_heads * self.head_dim
                )
                attn_delta = linear(
                    o, w[p + "self_attn.o_proj.weight"]
                )
                post_norm_w = w[p + "post_attention_layernorm.weight"]
                if _add_norm_fused:
                    x, residual = _fused_add_norm(
                        attn_delta, residual, post_norm_w, self.eps
                    )
                else:
                    residual = residual + attn_delta
                    x = self._cand_norm(residual, post_norm_w)

                if _use_decode_fp8:
                    delta = _decode_mlp_fp8(
                        x,
                        self.gate_up_w[i],
                        w[p + "mlp.down_proj.weight"],
                        fuse_silu=_swiglu_reject,
                        backend=_decode_fp8_backend,
                    )
                else:
                    gate_up = linear(x, self.gate_up_w[i])
                    if _swiglu_reject:
                        activation = _rejected_silu_and_mul(gate_up)
                    else:
                        gate, up = gate_up.chunk(2, dim=-1)
                        activation = F.silu(gate) * up
                    delta = linear(
                        activation, w[p + "mlp.down_proj.weight"]
                    )

            final_norm_w = w["model.norm.weight"]
            if _add_norm_fused:
                x, residual = _fused_add_norm(
                    delta, residual, final_norm_w, self.eps
                )
            else:
                residual = residual + delta
                x = self._cand_norm(residual, final_norm_w)
            return linear(x, w["lm_head.weight"])

        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            res = h
            x = self._cand_norm(h, w[p + "input_layernorm.weight"])
            qkv = linear(x, self.qkv_w[i])
            q, k, v = qkv.split(
                [self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(B, self.n_heads, self.head_dim)
            k = k.view(B, self.n_kv, self.head_dim)
            v = v.view(B, self.n_kv, self.head_dim)
            if _use_batch_rope:
                q, k = _batch_rope_fused(q, k, cos, sin)
            else:
                q = rope_ref(q, cos, sin)
                k = rope_ref(k, cos, sin)
            if uniform_index:
                k_buf[i].index_copy_(1, idx0, k.unsqueeze(1))
                v_buf[i].index_copy_(1, idx0, v.unsqueeze(1))
            else:
                k_buf[i][batch_idx, idx] = k
                v_buf[i][batch_idx, idx] = v

            qh = q.unsqueeze(2)                    # (B, n_heads, 1, d)
            kh = k_buf[i].transpose(1, 2)          # (B, n_kv, max_len, d)
            vh = v_buf[i].transpose(1, 2)
            o = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=mask, scale=self.scale, enable_gqa=True,
            )
            o = o.squeeze(2).reshape(B, self.n_heads * self.head_dim)
            h = res + linear(o, w[p + "self_attn.o_proj.weight"])

            res = h
            x = self._cand_norm(h, w[p + "post_attention_layernorm.weight"])
            if _use_decode_fp8:
                # Rowwise-fp8 gate/up + down (env-gated OFF by default). Same
                # bf16 SwiGLU; only the two projection GEMMs change bitwidth.
                h = res + _decode_mlp_fp8(
                    x,
                    self.gate_up_w[i],
                    w[p + "mlp.down_proj.weight"],
                    backend=_decode_fp8_backend,
                )
            else:
                gate_up = linear(x, self.gate_up_w[i])
                gate, up = gate_up.chunk(2, dim=-1)
                h = res + linear(
                    F.silu(gate) * up, w[p + "mlp.down_proj.weight"])

        h = self._cand_norm(h, w["model.norm.weight"])
        return linear(h, w["lm_head.weight"])  # (B, vocab)

    # convenience alias for prefill benchmarking (same as the candidate).
    forward_prefill = forward_fast
