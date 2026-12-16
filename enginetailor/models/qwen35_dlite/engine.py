"""Qwen3.5-4B target (mlx-lm) with the SJTU DLite draft ported to MLX. Candidate-editable.

Greedy B1 speculative decoding: the draft reads the target's hidden states at 12 layers for
the current anchor position (no draft KV history), proposes 7 tokens through a low-rank
recurrent head, and the target verifies the anchor plus the 7 proposals in one 8-row
forward. The longest prefix matching the target's own argmax is kept, followed by the
target's next token. On partial acceptance the Gated DeltaNet/conv states are restored and
the kept rows are re-run (KV is trimmed), as in the upstream release.

Port of github.com/SJTU-DAI-Sys/DLite@e0aa3d55 (MIT). On the frozen probe rounds the MLX
draft matched the upstream PyTorch CPU proposals on 27 of 28 tokens.

VERDICT (candidate dlite-gdn-state-rollback): partial acceptance no longer re-runs the kept
rows. The verify forward taps the GDN operands it already computes (per-instance conv1d input
plus the gated_delta_update wrapper), and after acceptance the engine rebuilds row `acc`'s
recurrent state with a T=kept recurrence over the stock kernels — the per-step arithmetic is
the stock T=8 pass, sliced, so every kept state is bitwise the stock re-run's — while the full
attention layers just trim their KV by B-kept. The re-run forward (and its ~38% round share)
is gone; every state selection reads state the verify pass already computed.

VERDICT (candidate dlite-head-quant): the draft output head runs weight-only 4-bit group-32
affine quantized matmul instead of the BF16 GEMV (ENGINETAILOR_DLITE_HEAD_QUANT, default
"w4g32"; "" selects the stock BF16 path). The 7 serial [248320, 320] head GEMVs were the
whole sequential-head cost (~1.11 GB BF16 reads per round, bandwidth-bound); quantized they
read ~178 MB per round. Accepted tokens are target-gated regardless of proposal precision,
so the head only moves proposal quality: the probe measured top-1 proposal agreement 1.0000
vs BF16 on 5 real cases x 25 rounds (all of w8g64/w4g64/w8g32/w4g32), and the registered
gate_final judged the composed engine.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import qwen3_5
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.gated_delta import compute_g, gated_delta_kernel

CACHE_LIMIT = 1 << 30
PREFILL_STEP = 512


def rms(x, w, eps):
    return mx.fast.rms_norm(x, w, eps)


class Draft:
    def __init__(self, path: Path, embed):
        cfg = json.loads((path / "config.json").read_text())
        dc = cfg["dlite_config"]
        if dc["model_role"] != "student" or dc["sequential_head"] != "rnn":
            raise ValueError("expected the DLite student checkpoint with an RNN sequential head")
        self.ids = dc["target_layer_ids"]
        self.mask_id = dc["mask_token_id"]
        self.block = cfg["block_size"]
        self.heads, self.kv_heads, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.theta, self.eps, self.n_layers = cfg["rope_theta"], cfg["rms_norm_eps"], cfg["num_hidden_layers"]
        # dlite_v1 places the anchor at local RoPE position 0, dlite_v2 at 1; context slots stay at 0.
        self.offset = 0 if dc.get("architecture_version", "dlite_v2") == "dlite_v1" else 1
        self.w = mx.load(str(path / "model.safetensors"))
        self.embed = embed
        self.depth = self.w["layer_depth_embedding.weight"][mx.array(self.ids)]
        self.weight_dtypes = {str(v.dtype).split(".")[-1] for v in self.w.values()}
        # Weight-only quantized draft output head (candidate dlite-head-quant): the 7 serial
        # [248320, 320] head GEMVs are the whole sequential-head cost (~1.11 GB BF16 reads per
        # round, bandwidth-bound at 89-94 GB/s effective). Quantizing only this projection to
        # 4-bit group-32 affine cuts its weight reads to ~178 MB (bytes ratio 0.160) while the
        # probe measured the quantized GEMV at 0.79 ms vs 1.78 ms bf16 (2.25x) and top-1
        # proposal agreement 1.0000 on 5 real cases x 25 rounds. The draft head only proposes;
        # the target verifies every token, so accepted tokens stay target-gated.
        self._qhead = None
        qmode = os.environ.get("ENGINETAILOR_DLITE_HEAD_QUANT", "w4g32")
        if qmode:
            bits = int(qmode[1])
            group = int(qmode.split("g")[1])
            if self.w["sequential_head.output_proj.weight"].shape[-1] % group:
                raise ValueError(f"head group {group} does not divide the head input width")
            qw, s, b = mx.quantize(self.w["sequential_head.output_proj.weight"],
                                   group_size=group, bits=bits)
            self._qhead = (qw, s, b, group, bits)
            mx.eval(qw, s, b)
            # drop the BF16 original so only one copy of the 159 MB weight stays resident
            del self.w["sequential_head.output_proj.weight"]

    def lin(self, x, name, bias=False):
        y = x @ self.w[name + ".weight"].T
        return y + self.w[name + ".bias"] if bias else y

    def propose(self, chs, anchor):
        """chs: (12, H) target hidden states at the anchor's pivot; anchor: () int32. Returns 7 ids."""
        w, eps, L = self.w, self.eps, self.block
        ctx = rms(chs[None] + self.depth[None], w["context_norm.weight"], eps)
        toks = mx.concatenate([anchor.reshape(1), mx.full((L - 1,), self.mask_id, mx.int32)])
        x = self.embed(toks)[None]
        n_ctx = ctx.shape[1]
        for i in range(self.n_layers):
            p = f"layers.{i}."
            xn = rms(x, w[p + "input_layernorm.weight"], eps)
            q = rms(self.lin(xn, p + "self_attn.q_proj").reshape(1, L, self.heads, self.hd),
                    w[p + "self_attn.q_norm.weight"], eps).transpose(0, 2, 1, 3)
            k = mx.concatenate([self.lin(ctx, p + "self_attn.k_proj"), self.lin(xn, p + "self_attn.k_proj")], axis=1)
            v = mx.concatenate([self.lin(ctx, p + "self_attn.v_proj"), self.lin(xn, p + "self_attn.v_proj")], axis=1)
            k = rms(k.reshape(1, -1, self.kv_heads, self.hd), w[p + "self_attn.k_norm.weight"], eps).transpose(0, 2, 1, 3)
            v = v.reshape(1, -1, self.kv_heads, self.hd).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, self.hd, traditional=False, base=self.theta, scale=1.0, offset=self.offset)
            kb = mx.fast.rope(k[:, :, n_ctx:], self.hd, traditional=False, base=self.theta, scale=1.0, offset=self.offset)
            k = mx.concatenate([k[:, :, :n_ctx], kb], axis=2)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5, mask=None)
            x = x + self.lin(o.transpose(0, 2, 1, 3).reshape(1, L, -1), p + "self_attn.o_proj")
            h = rms(x, w[p + "post_attention_layernorm.weight"], eps)
            g = self.lin(h, p + "mlp.gate_proj")
            x = x + self.lin(mx.sigmoid(g) * g * self.lin(h, p + "mlp.up_proj"), p + "mlp.down_proj")
        x = rms(x, w["norm.weight"], eps)[0, 1:]
        state = mx.zeros((w["sequential_head.state_proj.bias"].shape[0] // 2,), dtype=x.dtype)
        prev, out = anchor, []
        for t in range(L - 1):
            e = w["sequential_head.prev_token_embedding.weight"][prev]
            gate, cand = mx.split(self.lin(mx.concatenate([state, e]), "sequential_head.state_proj", bias=True), 2)
            gate = mx.sigmoid(gate)
            state = gate * state + (1.0 - gate) * mx.tanh(cand)
            lat = self.lin(mx.concatenate([state, x[t]]), "sequential_head.state_hidden_mlp", bias=True)
            if self._qhead is not None:
                qw, s, b, group, bits = self._qhead
                logits = mx.quantized_matmul(lat, qw, scales=s, biases=b, transpose=True,
                                             group_size=group, bits=bits)
            else:
                logits = lat @ w["sequential_head.output_proj.weight"].T
            prev = mx.argmax(logits).astype(mx.int32)
            out.append(prev)
        return mx.stack(out)


class Target:
    def __init__(self, model, capture_ids):
        self.lm = model.language_model
        self.inner = self.lm.model
        self.layers = self.inner.layers
        self.order = list(capture_ids)
        self.want = set(capture_ids)

    def make_cache(self):
        return self.lm.make_cache()

    def forward(self, toks, cache, capture, last_only=False):
        """Logits (and the 12 captured hidden states) for every row, or only the last row."""
        h = self.inner.embed_tokens(toks[None])
        fa = create_attention_mask(h, cache[self.inner.fa_idx])
        ssm = create_ssm_mask(h, cache[self.inner.ssm_idx])
        caps, last = {}, len(self.layers) - 1
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            h = layer(h, mask=ssm if layer.is_linear else fa, cache=c)
            if capture and i in self.want and i != last:
                caps[i] = h[0]
        if last_only:
            h = h[:, -1:]
            caps = {i: v[-1:] for i, v in caps.items()}
        out = self.inner.norm(h)
        if capture and last in self.want:
            caps[last] = out[0]          # transformers ties the last hidden state to the normed output
        logits = self.inner.embed_tokens.as_linear(out)[0]
        return logits, (mx.stack([caps[i] for i in self.order], axis=1) if capture else None)

    def prefill(self, toks, cache, capture=True):
        for s in range(0, toks.size - 1, PREFILL_STEP):
            self.forward(toks[s:min(s + PREFILL_STEP, toks.size - 1)], cache, capture=False, last_only=True)
            mx.eval([x for c in cache for x in c.state if isinstance(x, mx.array)])
        return self.forward(toks[-1:], cache, capture=capture, last_only=True)


def _snapshot(cache):
    return [list(c.cache) if isinstance(getattr(c, "cache", None), list) else None for c in cache]


def _restore(cache, snap, kv_trim):
    for c, s in zip(cache, snap):
        if s is not None:
            c.cache = list(s)
        else:
            c.trim(kv_trim)


class _GdnTaps:
    """Passive operand taps on the model's GDN layers, kept for the engine's lifetime.

    The stock GatedDeltaNet keeps only the final row's recurrent state, so partial
    acceptance used to force a kept-rows re-run through all 32 layers. Instead the verify
    forward's own operands are recorded: `conv_taps[i]` gets layer i's `conv_input` (the
    [conv_state, qkv] concatenate) and `rec_taps[i]` gets (q, k, v, a, b) as passed to the
    recurrence after normalize_qk — exactly what the stock kernels consume. A_log/dt_bias
    are layer weights read at rebuild time. `gated_delta_update` is looked up as a module
    global by GatedDeltaNet.__call__, so one symbol swap covers every layer; the calling
    layer is identified by the conv tap that fires earlier in the same layer call.
    """

    def __init__(self, layers):
        self.gdns = [l.linear_attn if l.is_linear else None for l in layers]
        self.conv_taps = [None] * len(self.gdns)
        self.rec_taps = [None] * len(self.gdns)
        self._current = None
        for i, gdn in enumerate(self.gdns):
            if gdn is not None:
                gdn.conv1d = self._wrap_conv(i, gdn.conv1d)
        self._stock_update = qwen3_5.gated_delta_update
        qwen3_5.gated_delta_update = self._update

    def close(self):
        for gdn in self.gdns:
            if gdn is not None:
                gdn.conv1d = gdn.conv1d.__wrapped__
        qwen3_5.gated_delta_update = self._stock_update

    def _wrap_conv(self, i, stock):
        def conv1d(x):
            self._current = i
            self.conv_taps[i] = x
            return stock(x)

        conv1d.__wrapped__ = stock
        return conv1d

    def _update(self, q, k, v, a, b, A_log, dt_bias, state=None, mask=None, **kw):
        if self._current is not None:
            self.rec_taps[self._current] = (q, k, v, a, b)
        return self._stock_update(q, k, v, a, b, A_log, dt_bias, state, mask, **kw)


def _rollback(cache, snap, taps, kept, block):
    """Rebuild the caches for the kept prefix without re-running the target layers.

    Full-attention layers hold every row's KV, so the accepted rows' context is already
    there: trim the `block - kept` rows the verify pass appended but did not accept. GDN
    layers keep only the last row's state; rebuild the accepted row's conv and recurrent
    state from the verify pass's own operands (the taps). The conv state is the stock
    next-state slice of the tapped conv_input — `conv_input[:, kept:kept+3, :]`, exactly
    the slice the stock T=kept re-run's concatenate ended on. The recurrent state is the
    pre-verify snapshot advanced over rows 0..kept-1 by one T=kept call of the same Metal
    kernel the verify pass used: the kernel is token-sequential, its per-row operands are
    the tapped ones, and beta/g are elementwise, so the arithmetic per row is the stock
    pass's step at that row.
    """
    n_keep = 3                                  # conv_kernel_size - 1
    trimmed = block - kept
    for c, s, gdn, conv, rec in zip(cache, snap, taps.gdns, taps.conv_taps, taps.rec_taps):
        if s is None:
            c.trim(trimmed)
            continue
        q, k, v, a, b = rec
        beta = mx.sigmoid(b[:, :kept])
        g = compute_g(gdn.A_log, a[:, :kept], gdn.dt_bias)
        _, state = gated_delta_kernel(q[:, :kept], k[:, :kept], v[:, :kept], g, beta, s[1])
        c.cache = [mx.contiguous(conv[:, kept:kept + n_keep, :]), state]


class Session:
    """Teacher-forcing access to the production prefill and 8-row verification paths."""

    def __init__(self, engine):
        self.target = engine.target
        self.cache = self.target.make_cache()

    def prefill_top1(self, prompt_ids):
        logits, _ = self.target.prefill(mx.array(prompt_ids, dtype=mx.int32), self.cache, capture=False)
        return int(mx.argmax(logits[-1]).item())

    def verify_top1(self, tokens):
        logits, chs = self.target.forward(mx.array(tokens, dtype=mx.int32), self.cache, capture=True)
        top = mx.argmax(logits, axis=-1)
        mx.eval(top, chs)
        return [int(t) for t in top.tolist()]


class Engine:
    def __init__(self, model_dir, draft_dir):
        mx.set_cache_limit(CACHE_LIMIT)
        self.mx = mx
        model, self.tokenizer = load(str(model_dir))
        self.model = model
        draft_dir = Path(draft_dir)
        ids = json.loads((draft_dir / "config.json").read_text())["dlite_config"]["target_layer_ids"]
        self.target = Target(model, ids)
        self.draft = Draft(draft_dir, self.target.inner.embed_tokens)
        self.weight_dtypes = {str(v.dtype).split(".")[-1] for _, v in _leaves(model.parameters())}
        self.block = self.draft.block
        self.taps = _GdnTaps(self.target.layers)

    def new_session(self):
        return Session(self)

    def synchronize(self):
        mx.synchronize()

    def close(self):
        mx.clear_cache()

    def generate(self, prompt_ids, max_new_tokens, eos_token_ids):
        """Greedy speculative generation. Returns token ids (EOS-inclusive, <= budget) and stats."""
        eos = set(eos_token_ids)
        cache = self.target.make_cache()
        logits, chs = self.target.prefill(mx.array(prompt_ids, dtype=mx.int32), cache)
        anchor = mx.argmax(logits[-1]).astype(mx.int32)
        pivot = chs[-1]
        mx.eval(anchor, pivot)
        t0 = time.perf_counter()
        first = time.perf_counter()
        out = [int(anchor.item())]
        stats = {"rounds": 0, "proposed": 0, "accepted": 0, "reruns": 0, "rerun_ms": 0.0}
        B = self.block
        while len(out) < max_new_tokens and out[-1] not in eos:
            props = self.draft.propose(pivot, anchor)
            verify = mx.concatenate([anchor.reshape(1), props])
            snap = _snapshot(cache)
            logits, chs = self.target.forward(verify, cache, capture=True)
            post = mx.argmax(logits, axis=-1).astype(mx.int32)
            mx.eval(post, props, chs)
            p, d = post.tolist(), props.tolist()
            acc = 0
            while acc < B - 1 and d[acc] == p[acc]:
                acc += 1
            kept = acc + 1
            if kept < B:
                r0 = time.perf_counter()
                _rollback(cache, snap, self.taps, kept, B)
                mx.eval([x for c in cache for x in c.state if isinstance(x, mx.array)])
                stats["reruns"] += 1
                stats["rerun_ms"] += 1e3 * (time.perf_counter() - r0)
            out.extend(d[:acc])
            out.append(p[acc])
            stats["rounds"] += 1
            stats["proposed"] += B - 1
            stats["accepted"] += acc
            anchor, pivot = post[acc], chs[acc]
        stats["decode_ms"] = 1e3 * (time.perf_counter() - t0)
        stats["first_token_ms"] = 1e3 * (first - t0)
        for i, tok in enumerate(out):
            if tok in eos:
                out = out[:i + 1]
                break
        return {"token_ids": out[:max_new_tokens], "stats": stats}


def _leaves(tree, prefix=""):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from _leaves(v, f"{prefix}{k}.")
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            yield from _leaves(v, f"{prefix}{i}.")
    else:
        yield prefix[:-1], tree
