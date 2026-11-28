"""Original B=1 portfolios outside the independent BF16 target.

Resolve old helper seams at invocation to retain legacy instrumentation.
"""


def forward_prefill(self, input_ids, cache):
    """OPTIMIZED prefill — same graph as the oracle `forward`, but with the
    fused kernels the decode path already ships wired into the T-token
    prompt pass. This is what `GraphDecoder.prefill` runs to produce TTFT;
    the oracle `forward` stays byte-identical as the correctness reference.

    Three fusions vs `forward` (each already proven on the decode path):
      - RMSNorm  -> `self._norm`  (flashinfer.norm.rmsnorm): the ~7
        pointwise/reduction ops of the reference norm collapse to ONE
        launch. Applied to input/post/q/k norms + the final norm.
      - residual add + RMSNorm -> `self._add_norm`
        (flashinfer.norm.fused_add_rmsnorm): each block's residual add folds
        into the NEXT norm, carrying (residual, delta) exactly like
        `forward_static`. Layer 0's input norm has no pending add (plain
        norm); every later norm folds one.
      - RoPE -> one fused `apply_rope_pos_ids` kernel over ALL q and k heads
        (`backend='flashinfer'`), replacing the per-tensor reference rotate
        and the `_cos_sin` table build. Prefill has T>1 positions, so we pass
        the full pos_ids vector.

    Prefill (batch=1, 64-256 tok) is eager (no CUDA graph) and launch/kernel
    -count-bound: rmsnorm+qk_norm+rope are ~53% of prefill GPU-busy in unfused
    pointwise launches. Collapsing them cuts launch count and GPU-busy.

    Attention (`self._attn`, sdpa) is unchanged — attention core is out of
    scope for this task. KV written to the cache is the post-qknorm/post-rope
    k and the projected v, identical in SEMANTICS to `forward` (numerics are
    the faithful <=1-ULP fused class the teacher-forced top-1 gate accepts).

    VERDICT (winner, MERGED): wired the decode-proven fused norm/add_norm/rope
    into an optimized prefill path; `GraphDecoder.prefill` routes here.
    e2e result recorded in RESULT.md (gate top-1 %, prefill ms @64/128/256).
    Falls back to the reference kernels when flashinfer is absent (norm/rope
    backends resolve to 'reference'), so the structure holds on CPU too."""
    from .model import (
        linear,
        apply_rope,
        torch,
        fp8_backends,
        dg_swiglu,
        fused_norm_quant,
        sgl_jit_qk_fuse,
    )

    w = self.w
    T = input_ids.shape[0]
    positions = torch.arange(cache.len, cache.len + T, device=self.device)
    rope_backend = self.rope_backend
    # Fused flashinfer rope computes cos/sin in-kernel from int32 pos_ids, so
    # only build the reference cos/sin tables when the reference rope needs
    # them; cast pos_ids to int32 ONCE (reused by all 36 layers).
    if rope_backend == "flashinfer":
        cos, sin, rope_pos = None, None, positions.to(torch.int32)
    else:
        cos, sin, rope_pos = *self._cos_sin(positions), positions
    h = w["model.embed_tokens.weight"][input_ids]  # (T, hidden)
    fp8 = self._fp8_prefill and T >= self._fp8_min_t

    # Source-fused DeepGEMM gate_up->SwiGLU (bf16 only; GEMM M == T). Mirror
    # the batched twin: grow-only compact scratch + per-M `shape_ok` probe on
    # the eager graph WARMUP (before capture, so the JIT compile / probe alloc
    # never happen inside a captured replay), and fall back to flashinfer
    # `silu_and_mul` below the fusible-tile floor (T<2048 picks an unfusible
    # BLOCK_N -> DeepGEMM static-asserts by design).
    src_swiglu = self._pp_src_swiglu and not fp8
    if src_swiglu:
        if self._src_swiglu_buf is None or self._src_swiglu_buf.shape[0] < T:
            self._src_swiglu_buf = torch.empty(
                (T + 1, self.intermediate_size),
                device=self.device,
                dtype=self.dtype,
            )
        ok = self._src_swiglu_m_ok.get(T)
        if ok is None:
            if T < self._source_swiglu_min_tokens:
                ok = False
            else:
                ok = dg_swiglu.shape_ok(
                    torch.zeros(
                        (T, self.hidden_size), device=self.device, dtype=self.dtype
                    ).normal_(0, 0.02),
                    self.gate_up_w_swiglu[0],
                    self.gate_up_w[0],
                    self._src_swiglu_buf,
                )
            self._src_swiglu_m_ok[T] = ok
        if (
            not ok
            and self.model_plan is not None
            and not self._source_swiglu_shape_fallback
        ):
            raise RuntimeError(
                "Qwen3 execution plan forbids source-SwiGLU shape fallback "
                f"for prefill M={T}"
            )
        src_swiglu = ok

    # Carry the residual stream and the pending pre-projection `delta`
    # separately, so each block's residual add folds into the NEXT norm
    # (`_add_norm` = one fused kernel), mirroring `forward_static`.
    residual = h
    delta = None
    for i in range(self.n_layers):
        p = f"model.layers.{i}."

        # --- attention block ---
        # Fold residual-add + input norm + qkv-input group-128 quant into ONE
        # kernel when qkv runs DeepGEMM on this layer (a = DeepGEMM A operand);
        # the bf16 normed x is never materialized. Layer 0 (delta is None) has
        # no residual add -> plain norm (no fold). Mirrors the batched twin.
        a_qkv = None
        fold_qkv = (
            fp8
            and self._b1_fused_norm_quant
            and self._b1_use_dg("qkv", i)
            and delta is not None
        )
        if fold_qkv:
            a_qkv, residual = fused_norm_quant.fused_add_rmsnorm_group_quant(
                delta, residual, w[p + "input_layernorm.weight"], self.eps
            )
            x = None
        elif delta is None:
            x = self._norm(residual, w[p + "input_layernorm.weight"], self.eps)
        else:
            x, residual = self._add_norm(
                delta, residual, w[p + "input_layernorm.weight"], self.eps
            )
        # QKV projection as 3 contiguous GEMMs (see q_w/k_w/v_w in __init__).
        # fp8 path: q always runs in fp8. This task optionally widens k/v to
        # fp8 too, reusing the same per-token quantized xq/xs. The B=1
        # selective-DeepGEMM task adds a per-role block-scale variant
        # (default OFF); when the "qkv" role is selected the shared attn-input
        # act is group-128 quantized ONCE and reused across q/k/v.
        if fp8:
            if self._b1_use_dg("qkv", i):
                a = a_qkv if a_qkv is not None else fp8_backends.dg_quantize_act(x)
                q = fp8_backends.dg_mm_prequant(
                    a, self.q_w_dg[i], self.q_w_dgs[i]
                ).view(T, self.n_heads, self.head_dim)
                if self._prefill_fp8_kv:
                    k = fp8_backends.dg_mm_prequant(
                        a, self.k_w_dg[i], self.k_w_dgs[i]
                    ).view(T, self.n_kv, self.head_dim)
                    v = fp8_backends.dg_mm_prequant(
                        a, self.v_w_dg[i], self.v_w_dgs[i]
                    ).view(T, self.n_kv, self.head_dim)
                else:
                    k = linear(x, self.k_w[i]).view(T, self.n_kv, self.head_dim)
                    v = linear(x, self.v_w[i]).view(T, self.n_kv, self.head_dim)
            else:
                xq, xs = fp8_backends.quantize_act(
                    x,
                    backend=self._fp8_act_quant_backend,
                )
                q = fp8_backends.mm_prequant(
                    xq, xs, self.q_w_fp8[i], self.q_w_scale[i]
                ).view(T, self.n_heads, self.head_dim)
                if self._prefill_fp8_kv:
                    k = fp8_backends.mm_prequant(
                        xq, xs, self.k_w_fp8[i], self.k_w_scale[i]
                    ).view(T, self.n_kv, self.head_dim)
                    v = fp8_backends.mm_prequant(
                        xq, xs, self.v_w_fp8[i], self.v_w_scale[i]
                    ).view(T, self.n_kv, self.head_dim)
                else:
                    k = linear(x, self.k_w[i]).view(T, self.n_kv, self.head_dim)
                    v = linear(x, self.v_w[i]).view(T, self.n_kv, self.head_dim)
        else:
            q = linear(x, self.q_w[i]).view(T, self.n_heads, self.head_dim)
            k = linear(x, self.k_w[i]).view(T, self.n_kv, self.head_dim)
            v = linear(x, self.v_w[i]).view(T, self.n_kv, self.head_dim)
        if self._b1_qk_fuse and hasattr(cache, "k"):
            # ONE fused kernel: inplace q/k RMSNorm -> NeoX RoPE (shared
            # float32 cos/sin cache, byte-exact) -> write rotated K + raw V
            # into the KVCache slots. Replaces self._norm(q)+self._norm(k)+
            # apply_rope+cache.append (2 slice-copies). out_loc == rope
            # positions for a contiguous single-sequence write (flat cache
            # row r == token at absolute position `cache.len + r`).
            L0 = int(cache.len)
            out_loc = torch.arange(L0, L0 + T, device=self.device, dtype=torch.int32)
            sgl_jit_qk_fuse.apply_qknorm_rope_store(
                q,
                k,
                v,
                w[p + "self_attn.q_norm.weight"],
                w[p + "self_attn.k_norm.weight"],
                cache.k[i].reshape(-1, self.kv_size),
                cache.v[i].reshape(-1, self.kv_size),
                self._sgl_rope_cache(L0 + T),
                out_loc,
                out_loc,
                self.eps,
                is_neox=True,
                rope_dim=self.head_dim,
            )
            k_all = cache.k[i][: L0 + T]
            v_all = cache.v[i][: L0 + T]
        else:
            q = self._norm(q, w[p + "self_attn.q_norm.weight"], self.eps)
            k = self._norm(k, w[p + "self_attn.k_norm.weight"], self.eps)
            q, k = apply_rope(
                q,
                cos,
                sin,
                k=k,
                positions=rope_pos,
                theta=self.rope_theta,
                backend=rope_backend,
            )
            k_all, v_all = cache.append(i, k, v)
        o = self._attn_prefill(q, k_all, v_all)
        o = o.reshape(T, self.n_heads * self.head_dim)
        if fp8:
            if self._b1_use_dg("o", i):
                attn_delta = fp8_backends.dg_linear(o, self.o_w_dg[i], self.o_w_dgs[i])
            else:
                attn_delta = fp8_backends.linear_fp8(
                    o,
                    self.o_w_fp8[i],
                    self.o_w_scale[i],
                    act_quant_backend=self._fp8_act_quant_backend,
                )
        else:
            attn_delta = linear(o, w[p + "self_attn.o_proj.weight"])

        # --- swiglu mlp block ---
        # Fold post-attn residual-add + norm + gate_up-input group-128 quant
        # into ONE kernel when gate_up runs DeepGEMM on this layer. The bf16
        # normed x is never materialized; the fused kernel emits gate_up's
        # DeepGEMM A operand directly, so gate_up-DG becomes a -kernel (removes
        # the standalone group-quant B29 measured as its net-0.881x drag) and
        # the 0.758x raw-GEMM win is exposed. `down` still fuses swiglu+quant.
        a_mlp = None
        fold_gu = fp8 and self._b1_fused_norm_quant and self._b1_use_dg("gate_up", i)
        if fold_gu:
            a_mlp, residual = fused_norm_quant.fused_add_rmsnorm_group_quant(
                attn_delta,
                residual,
                w[p + "post_attention_layernorm.weight"],
                self.eps,
            )
            x = None
        else:
            x, residual = self._add_norm(
                attn_delta,
                residual,
                w[p + "post_attention_layernorm.weight"],
                self.eps,
            )
        if fp8:
            if a_mlp is not None:
                gate_up = fp8_backends.dg_mm_prequant(
                    a_mlp, self.gate_up_w_dg[i], self.gate_up_w_dgs[i]
                )
            elif self._b1_use_dg("gate_up", i):
                gate_up = fp8_backends.dg_linear(
                    x, self.gate_up_w_dg[i], self.gate_up_w_dgs[i]
                )
            else:
                gate_up = fp8_backends.linear_fp8(
                    x,
                    self.gate_up_w_fp8[i],
                    self.gate_up_w_scale[i],
                    act_quant_backend=self._fp8_act_quant_backend,
                )
            if self._b1_use_dg("down", i):
                # Fused SwiGLU + group-128 quant (block-scale down twin of the
                # rowwise swiglu+quant below).
                a_down = fp8_backends.dg_swiglu_quant_act(gate_up)
                delta = fp8_backends.dg_mm_prequant(
                    a_down, self.down_w_dg[i], self.down_w_dgs[i]
                )
            else:
                delta = fp8_backends.linear_fp8(
                    self._prefill_swiglu(gate_up),
                    self.down_w_fp8[i],
                    self.down_w_scale[i],
                    act_quant_backend=self._fp8_act_quant_backend,
                )
        elif src_swiglu:
            # One kernel: the GEMM epilogue applies silu(gate)*up and writes
            # only `intermediate`, so no standalone silu_and_mul runs here
            # (batched twin: forward_prefill_batched). Compact [T, I] view of
            # the scratch feeds the dense down_proj GEMM directly.
            h_mlp = dg_swiglu.gate_up_swiglu(
                x, self.gate_up_w_swiglu[i], self._src_swiglu_buf
            )
            delta = linear(h_mlp, w[p + "mlp.down_proj.weight"])
        else:
            gate_up = linear(x, self.gate_up_w[i])
            delta = linear(self._prefill_swiglu(gate_up), w[p + "mlp.down_proj.weight"])

    cache.advance(T)
    x, residual = self._add_norm(delta, residual, w["model.norm.weight"], self.eps)
    # Prefill only consumes logits[-1] (the first generated token); every
    # `forward_prefill` call site does `logits[-1].argmax()`, and real serving
    # engines (SGLang/vLLM) compute last-token logits only. Slice the final
    # norm output to the last row so lm_head is a (1 x vocab) GEMV instead of
    # a (T x vocab) matmul (~3.8 ms @8k for the wasted T-1 rows). The oracle
    # `forward` still returns the full (T, vocab) tensor as the reference.
    # VERDICT (candidate, task qwen3-4b-sm100-pp-tg-4k8k): PP win; see RESULT.md.
    last = x[-1:].contiguous()
    if fp8 and self._prefill_fp8_lm_head:
        return fp8_backends.linear_fp8(
            last,
            self.lm_head_w_fp8,
            self.lm_head_w_scale,
            act_quant_backend=self._fp8_act_quant_backend,
        )
    return linear(last, w["lm_head.weight"])  # (1, vocab)


def forward_static(self, input_id, idx, k_buf, v_buf, key_pos):
    """A single decode step with fully STATIC shapes, so it can be captured
    as a CUDA graph and replayed with ~zero launch overhead.

    Two changes vs `forward` make the shapes static:
      - KV is written in place at row `idx` (index_copy_) into fixed
        max_len buffers, instead of appending to a growing tensor.
      - Attention runs over the WHOLE max_len buffer every step, with an
        additive mask that hides rows > idx. Constant shape, any position.
        (It attends over padding -- cheap here; real engines page to avoid
        it.) `enable_gqa=True` lets sdpa handle the 32->8 head sharing with
        no repeat_interleave.

    `input_id` and `idx` are 1-element GPU tensors updated in place before
    each replay. No host syncs here -- argmax stays outside the graph.
    """
    from .model import linear, apply_rope, torch, F, fused_qk_norm_rope_sgl

    w = self.w
    positions = idx  # position == write row for a single running sequence
    rope_backend = self.rope_backend
    # The fused flashinfer rope computes cos/sin internally from positions, so
    # only build the tables when the reference rope path needs them; and cast
    # positions to int32 ONCE here (reused by all 36 layers) rather than per call.
    if rope_backend == "flashinfer":
        cos, sin, positions = None, None, idx.to(torch.int32)
    else:
        cos, sin = self._cos_sin(positions)
    h = w["model.embed_tokens.weight"][input_id]  # (1, hidden)
    use_fi = self.attn_backend == "flashinfer"
    max_len = k_buf[0].shape[0]
    fi = self._fi_session(1, max_len) if use_fi else None
    seq_lens = (idx + 1).to(torch.int32)

    mask = None
    if not use_fi:
        neg = torch.finfo(self.dtype).min
        allowed = key_pos <= idx  # (max_len,)
        mask = torch.where(
            allowed,
            allowed.new_zeros((), dtype=self.dtype),
            torch.full((), neg, dtype=self.dtype, device=self.device),
        )
        mask = mask.view(1, 1, 1, -1)  # (1,1,1,max_len)

    # Carry the residual stream and the pending pre-projection `delta`
    # separately, so each block's residual add folds into the NEXT norm
    # (`_add_norm` = one fused kernel). Layer 0's input norm has no pending
    # add, so it's a plain norm; every later norm folds an add.
    residual = h
    delta = None
    for i in range(self.n_layers):
        p = f"model.layers.{i}."
        if delta is None:
            x = self._norm(residual, w[p + "input_layernorm.weight"], self.eps)
        else:
            x, residual = self._add_norm(
                delta, residual, w[p + "input_layernorm.weight"], self.eps
            )
        if self.gemm_backend == "torch-out":
            qkv = self._gemm(x, self.qkv_w[i], self._torch_qkv_out)
        else:
            qkv = linear(x, self.qkv_w[i])
        if self.qk_backend == "sgl-fused" and self.rope_backend == "flashinfer":
            q, k, v = fused_qk_norm_rope_sgl(
                qkv,
                self.q_size,
                self.kv_size,
                self.n_heads,
                self.n_kv,
                self.head_dim,
                w[p + "self_attn.q_norm.weight"],
                w[p + "self_attn.k_norm.weight"],
                self.eps,
                self.rope_theta,
                positions,
            )
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(1, self.n_heads, self.head_dim)
            k = k.view(1, self.n_kv, self.head_dim)
            v = v.view(1, self.n_kv, self.head_dim)
            q = self._norm(q, w[p + "self_attn.q_norm.weight"], self.eps)
            k = self._norm(k, w[p + "self_attn.k_norm.weight"], self.eps)
            q, k = apply_rope(
                q,
                cos,
                sin,
                k=k,
                positions=positions,
                theta=self.rope_theta,
                backend=rope_backend,
            )
        k_buf[i].index_copy_(0, idx, k)  # write this step's k/v at row idx
        v_buf[i].index_copy_(0, idx, v)
        if use_fi:
            o = fi.run(
                q,
                k_buf[i].unsqueeze(0),
                v_buf[i].unsqueeze(0),
                seq_lens,
            ).reshape(1, self.n_heads * self.head_dim)
        else:
            qh = q.transpose(0, 1).unsqueeze(0)  # (1, n_heads, 1, d)
            kh = k_buf[i].transpose(0, 1).unsqueeze(0)  # (1, n_kv, max_len, d)
            vh = v_buf[i].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=mask, scale=self.scale, enable_gqa=True
            )
            o = o.squeeze(0).transpose(0, 1).reshape(1, self.n_heads * self.head_dim)
        if self.gemm_backend in ("tinygemm-narrow", "torch-out"):
            attn_delta = self._gemm(
                o, w[p + "self_attn.o_proj.weight"], self._tiny_o_out
            )
        else:
            attn_delta = linear(o, w[p + "self_attn.o_proj.weight"])

        x, residual = self._add_norm(
            attn_delta, residual, w[p + "post_attention_layernorm.weight"], self.eps
        )
        if self.gemm_backend == "torch-out":
            gate_up = self._gemm(x, self.gate_up_w[i], self._torch_gate_up_out)
        else:
            gate_up = linear(x, self.gate_up_w[i])
        h_mlp = self._swiglu(gate_up)
        if self.gemm_backend in ("tinygemm-narrow", "torch-out"):
            delta = self._gemm(
                h_mlp, w[p + "mlp.down_proj.weight"], self._tiny_down_out
            )
        else:
            delta = linear(h_mlp, w[p + "mlp.down_proj.weight"])

    x, residual = self._add_norm(delta, residual, w["model.norm.weight"], self.eps)
    if self.gemm_backend == "torch-out":
        return self._gemm(x, w["lm_head.weight"], self._torch_lm_out)  # (1, vocab)
    return linear(x, w["lm_head.weight"])  # (1, vocab)
