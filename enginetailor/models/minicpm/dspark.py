"""Official BF16 MiniCPM5 DSpark, manually selected native MLX execution.

Selective adaptation of mlx-dspark model.py/sample_block and the dense
generate.py verification schedule, revision d6042f38f0aa7dd3e03a2a406111d725056d45a3.
Copyright (c) 2026 erahim3. MIT License:
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

NOTICE: mlx-dspark is an independent MLX port of DeepSeek/DeepSpec's DSpark
inference algorithm (MIT). DSpark architecture/training belongs to DeepSpec's
authors. This selective MiniCPM adaptation contains no DeepSpec source code,
DFlash, quantized kernels, lookup proposals or other model implementations.
Official openbmb/MiniCPM5-2B-DSpark weights are Apache-2.0 and are not bundled.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from .dspark_contract import (BLOCK_SIZE, DEFAULT_MARKOV_W2_PRECISION, DEFAULT_PROPOSALS,
                              MARKOV_W2_GROUP_SIZE, SUPPORTED_MARKOV_W2_PRECISIONS,
                              SUPPORTED_PROPOSALS)
from .engine import Engine


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_shapes():
    shapes = {"fc.weight": (2048, 10240), "hidden_norm.weight": (2048,),
              "norm.weight": (2048,), "confidence_head.proj.weight": (1, 2304),
              "confidence_head.proj.bias": (1,),
              "markov_head.markov_w1.weight": (130560, 256),
              "markov_head.markov_w2.weight": (130560, 256)}
    layer = {"input_layernorm.weight": (2048,), "post_attention_layernorm.weight": (2048,),
             "self_attn.q_norm.weight": (128,), "self_attn.k_norm.weight": (128,),
             "self_attn.q_proj.weight": (2048, 2048), "self_attn.k_proj.weight": (256, 2048),
             "self_attn.v_proj.weight": (256, 2048), "self_attn.o_proj.weight": (2048, 2048),
             "mlp.gate_proj.weight": (6144, 2048), "mlp.up_proj.weight": (6144, 2048),
             "mlp.down_proj.weight": (2048, 6144)}
    for i in range(5):
        shapes.update({f"layers.{i}.{name}": shape for name, shape in layer.items()})
    return shapes


def _network(mx, nn):
    """Only the official five Qwen3 GQA layers, using installed public APIs."""
    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(2048, 2048, bias=False)
            self.k_proj = nn.Linear(2048, 256, bias=False)
            self.v_proj = nn.Linear(2048, 256, bias=False)
            self.o_proj = nn.Linear(2048, 2048, bias=False)
            self.q_norm = nn.RMSNorm(128, eps=1e-6)
            self.k_norm = nn.RMSNorm(128, eps=1e-6)
            self.rope = nn.RoPE(128, traditional=False, base=5000000)

        def kv(self, h):
            n = h.shape[1]
            k = self.k_norm(self.k_proj(h).reshape(1, n, 2, 128)).transpose(0, 2, 1, 3)
            v = self.v_proj(h).reshape(1, n, 2, 128).transpose(0, 2, 1, 3)
            return k, v

        def __call__(self, h, context, cache):
            before, n = cache.offset, context.shape[1]
            q = self.q_norm(self.q_proj(h).reshape(1, 7, 16, 128)).transpose(0, 2, 1, 3)
            q = self.rope(q, offset=before + n)
            kc, vc = self.kv(context)
            kb, vb = self.kv(h)
            kc = self.rope(kc, offset=before)
            kb = self.rope(kb, offset=before + n)
            k, v = cache.update_and_fetch(mx.concatenate((kc, kb), axis=2),
                                          mx.concatenate((vc, vb), axis=2))
            # Context is strictly before the anchor; all seven block positions
            # attend each other. GQA is native; no KV head tiling or causal mask.
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -0.5)
            return self.o_proj(y.transpose(0, 2, 1, 3).reshape(1, 7, 2048))

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(2048, 6144, bias=False)
            self.up_proj = nn.Linear(2048, 6144, bias=False)
            self.down_proj = nn.Linear(6144, 2048, bias=False)

        def __call__(self, h):
            return self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()
            self.mlp = MLP()
            self.input_layernorm = nn.RMSNorm(2048, eps=1e-6)
            self.post_attention_layernorm = nn.RMSNorm(2048, eps=1e-6)

        def __call__(self, h, context, cache):
            h = h + self.self_attn(self.input_layernorm(h), context, cache)
            return h + self.mlp(self.post_attention_layernorm(h))

    class Markov(nn.Module):
        def __init__(self):
            super().__init__()
            self.markov_w1 = nn.Embedding(130560, 256)
            self.markov_w2 = nn.Linear(256, 130560, bias=False)

    class Confidence(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2304, 1)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10240, 2048, bias=False)
            self.hidden_norm = nn.RMSNorm(2048, eps=1e-6)
            self.layers = [Layer() for _ in range(5)]
            self.norm = nn.RMSNorm(2048, eps=1e-6)
            self.markov_head = Markov()
            # Loaded strictly, but confidence/parking never truncate this task.
            self.confidence_head = Confidence()

    return Network()


def apply_markov_w2_precision(network, nn, precision):
    """Carry the Markov output projection at `precision`; return what was applied.

    Called after the strict BF16 load, never before: the pins and
    `loaded_tensors` describe the checkpoint, and quantizing earlier would make
    them describe the kernel instead and report a quantized drafter as a
    quantized download. "bf16" leaves the loaded module untouched.
    """
    if precision not in SUPPORTED_MARKOV_W2_PRECISIONS:
        raise ValueError("unsupported markov_w2 precision")
    if precision == "q8":
        head = network.markov_head
        head.markov_w2 = nn.QuantizedLinear.from_linear(
            head.markov_w2, group_size=MARKOV_W2_GROUP_SIZE, bits=8)
    return precision


class Drafter:
    """VERDICT: official BF16 seven-slot support trial, never default selected.

    Uses shared target embedding/head and all62 official tensors. Strict pins
    reject substituted config, a quantized checkpoint, remote code and alternate
    heads. Those pins are about the file and still hold in full: the weights
    admitted here are the official BF16 ones, hash-checked, and `draft_identity`
    rejects any config carrying quantization metadata.

    What the pins do not govern is how a loaded tensor is then carried at
    runtime. The Markov head's output projection is carried per
    `markov_w2_precision`, defaulting to DEFAULT_MARKOV_W2_PRECISION; pass
    "bf16" to roll back. Registered real-model gate and complete comparisons
    govern admission.
    """
    def __init__(self, target, snapshot, markov_w2_precision=None):
        import mlx.nn as nn
        mx = target.mx
        markov_w2_precision = (DEFAULT_MARKOV_W2_PRECISION if markov_w2_precision is None
                               else markov_w2_precision)
        if markov_w2_precision not in SUPPORTED_MARKOV_W2_PRECISIONS:
            raise ValueError("unsupported markov_w2 precision")
        path = Path(snapshot).expanduser().resolve(strict=True)
        if _sha256(path / "config.json") != "bfbcab77ce2b466928deeb23109e7ff7738639c499d45f2c15941743b475d14b":
            raise ValueError("expected exact official DSpark config")
        self.config = json.loads((path / "config.json").read_text())
        weights = path / "model.safetensors"
        if (weights.stat().st_size != 647558522 or
                _sha256(weights) != "ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97"):
            raise ValueError("expected exact official BF16 DSpark weights")
        self.loaded_tensors = mx.load(str(weights))
        shapes = _tensor_shapes()
        if set(self.loaded_tensors) != set(shapes) or any(
                v.shape != shapes[k] or v.dtype != mx.bfloat16 for k, v in self.loaded_tensors.items()):
            raise ValueError("official62 BF16 tensor inventory mismatch")
        self.weight_dtypes = {str(v.dtype).split(".")[-1] for v in self.loaded_tensors.values()}
        self.network = _network(mx, nn)
        self.network.load_weights(list(self.loaded_tensors.items()), strict=True)
        self.markov_w2_precision = apply_markov_w2_precision(
            self.network, nn, markov_w2_precision)
        self.target = target
        self.mx = mx
        self.forward_calls = 0
        mx.eval(self.network.parameters())

    def forward_block(self, context_hidden, block_tokens, cache):
        mx, net = self.mx, self.network
        if (context_hidden.shape[0] != 1 or context_hidden.shape[2] != 10240
                or context_hidden.dtype != mx.bfloat16 or block_tokens.shape != (1, 7)
                or len(cache) != 5 or len({c.offset for c in cache}) != 1):
            raise ValueError("unsupported official draft geometry/state")
        context = net.hidden_norm(net.fc(context_hidden))
        h = self.target.model.model.embed_tokens(block_tokens)
        for layer, c in zip(net.layers, cache):
            h = layer(h, context, c)
        self.forward_calls += 1
        return self.target.model.lm_head(net.norm(h))

    def propose(self, context_hidden, pending, cache, proposals_wanted=DEFAULT_PROPOSALS):
        """Bias the first `proposals_wanted` of the block's seven logit rows.

        The drafter's forward stays at its trained seven rows whatever the
        caller asks for; only the Markov head's dependent loop shortens, and
        each of its iterations reads a full [vocab, 256] projection.
        """
        mx, net = self.mx, self.network
        if proposals_wanted not in SUPPORTED_PROPOSALS:
            raise ValueError("unsupported proposal count")
        logits = self.forward_block(context_hidden, mx.array([[pending] + [75982] * 6], mx.int32), cache)
        previous = mx.array([pending], mx.int32)
        proposals = []
        for i in range(proposals_wanted):
            bias = net.markov_head.markov_w2(net.markov_head.markov_w1(previous))[0]
            previous = mx.argmax(logits[0, i] + bias, keepdims=True)
            proposals.append(previous)
        tokens = mx.concatenate(proposals)
        mx.eval(tokens, [c.state for c in cache])
        for c in cache:
            c.trim(7)
        return [int(t) for t in tokens.tolist()]


class DSparkEngine:
    """VERDICT: explicit default-OFF official DSpark support candidate.

    Genuine proposals -> causal target rows -> contiguous acceptance ->
    replacement/bonus -> bounded emission and exact consumed-prefix trim.
    No lookup, confidence parking or silent no-draft fallback.
    Support admission requires registered gate/control and complete cost/review.

    The drafter's Markov output projection is carried at `markov_w2_precision`
    (default DEFAULT_MARKOV_W2_PRECISION, "bf16" to roll back). It is a drafting
    hint only: every published token is one the target verified, so this choice
    can move acceptance rate and speed, never which tokens come out.

    `proposals` selects how many of the drafter's seven trained block rows are
    offered per round, so the target verifies `proposals + 1` rows. It defaults
    to DEFAULT_PROPOSALS, which is the count the registered gate certifies;
    the other supported counts remain selectable for measurement and carry no
    admission of their own.
    """
    def __init__(self, snapshot, draft_snapshot, variant="candidate", block_size=BLOCK_SIZE,
                 lookup=False, proposals=None, markov_w2_precision=None):
        if variant != "candidate" or block_size != BLOCK_SIZE or lookup is not False:
            raise ValueError("only selected BF16/block7/lookup-OFF is supported")
        proposals = DEFAULT_PROPOSALS if proposals is None else proposals
        if proposals not in SUPPORTED_PROPOSALS:
            raise ValueError("unsupported proposal count")
        started = time.perf_counter()
        self.block_size, self.lookup, self.proposals = block_size, lookup, proposals
        self.target_engine = Engine(snapshot, variant=variant, capture_hidden_taps=True)
        try:
            self.draft = Drafter(self.target_engine, draft_snapshot,
                                 markov_w2_precision=markov_w2_precision)
            self.target_engine.synchronize()
        except BaseException:
            self.target_engine.close()
            raise
        self.preparation_ms = (time.perf_counter() - started) * 1000
        self.markov_w2_precision = self.draft.markov_w2_precision
        self.last_session = None

    def generate(self, prompt_ids, max_new_tokens, eos_token_ids, proposal_override=None):
        from mlx_lm.models.cache import KVCache
        if (not prompt_ids or any(type(t) is not int or not 0 <= t < 130560 for t in prompt_ids)
                or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 256
                or len(prompt_ids) + max_new_tokens > 4096):
            raise ValueError("unsupported B1 context/output span")
        if proposal_override is not None and (len(proposal_override) != self.proposals or
                any(type(t) is not int or not 0 <= t < 130560 for t in proposal_override)):
            raise ValueError("judge fixture must match the selected proposal count")
        mx = self.target_engine.mx
        started = phase = time.perf_counter()
        target = self.target_engine.new_session()
        pending = target.prefill_top1(prompt_ids)
        ttft = (time.perf_counter() - phase) * 1000
        state = SimpleNamespace(target_session=target, draft_cache=[KVCache() for _ in range(5)],
                                pending_context=target.last_hidden_taps,
                                pending_context_tokens=len(prompt_ids))
        self.last_session = state
        tokens = [pending]
        eos = set(eos_token_ids)
        stats = {"proposal_calls": 0, "proposed_tokens": 0, "verify_calls": 0,
                 "accepted_proposals": 0, "fallback_calls": 0, "ttft_ms": ttft,
                 "timing_ms": {"prefill": ttft, "draft": 0.0, "verify": 0.0, "emit": 0.0},
                 "preparation_ms": self.preparation_ms}
        while len(tokens) < max_new_tokens and tokens[-1] not in eos:
            phase = time.perf_counter()
            proposals = self.draft.propose(state.pending_context, tokens[-1], state.draft_cache,
                                           self.proposals)
            stats["timing_ms"]["draft"] += (time.perf_counter() - phase) * 1000
            if proposal_override is not None and stats["proposal_calls"] == 0:
                proposals = list(proposal_override)
            stats["proposal_calls"] += 1
            stats["proposed_tokens"] += self.proposals
            phase = time.perf_counter()
            before = target.offset
            width = min(self.proposals + 1, 4096 - before)
            predictions = target.verify_top1([tokens[-1], *proposals][:width])
            stats["timing_ms"]["verify"] += (time.perf_counter() - phase) * 1000
            stats["verify_calls"] += 1
            accepted = 0
            for proposal, prediction in zip(proposals[:width - 1], predictions):
                if proposal != prediction:
                    break
                accepted += 1
            stats["accepted_proposals"] += accepted
            phase = time.perf_counter()
            published = proposals[:accepted] + [predictions[accepted]]
            published = published[:max_new_tokens - len(tokens)]
            for i, token in enumerate(published):
                if token in eos:
                    published = published[:i + 1]
                    break
            # Existing pending + all new emitted tokens except the final pending
            # occupy exactly len(published) rows of this computed verification.
            target.trim_to(before + len(published))
            state.pending_context = target.last_hidden_taps[:, :len(published), :]
            state.pending_context_tokens = len(published)
            tokens.extend(published)
            stats["timing_ms"]["emit"] += (time.perf_counter() - phase) * 1000
        stats["total_ms"] = (time.perf_counter() - started) * 1000
        return {"token_ids": tokens, "finish_reason": "eos" if tokens[-1] in eos else "length", "stats": stats}

    def close(self):
        self.last_session = None
        if getattr(self, "draft", None) is not None:
            self.draft.network = None
            self.draft.loaded_tensors.clear()
            self.draft.target = None
            self.draft = None
        self.target_engine.close()
