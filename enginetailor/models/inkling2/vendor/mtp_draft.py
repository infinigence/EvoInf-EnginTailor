# SPDX-License-Identifier: Apache-2.0
"""DSpark MTP draft for Inkling-2-Mini (``mtp.safetensors``), batch 1, greedy.

Ported from oMLX 0.8.2 (Apache-2.0):

* ``omlx/patches/inkling2/dspark.py`` -- the draft network (``Inkling2DSparkConfig``,
  ``mix_rmsnorm``, ``DraftAttention``, ``DraftMLP``, ``DraftLayer``,
  ``Inkling2MarkovHead``, ``Inkling2DSparkModel``, ``load_inkling2_dspark_model``,
  ``bind``), copied module-for-module so the checkpoint keys load ``strict``;
* ``omlx/speculative/dflash/drafter.py`` (``DFlashDrafter._draft_batched``) with
  ``variants.project_context``/``project_qkv``/``gated_mlp``/``gate_output`` and
  ``selection.select_markov`` -- the block forward, restricted to what Inkling-2 uses
  at batch 1, greedy: raw-context taps, non-causal block attention, no
  ``query_windows``, no restored prefix-cache context, no predraft, no sampler.

No ``omlx`` import: the engine never imports oMLX. Draft-parity evidence against
oMLX's own drafter is an offline capture (``runs/native-mtp-port-a/draft-parity.json``).

Algorithm (one draft block per verify cycle):

* Context = the target's raw taps for every committed position: the partial block
  sums entering layer visits ``target_layer_ids[:-1]`` = (5, 23, 41) and the
  final-norm output (feature id 48 = number of visits), concatenated ``[1, n, 4*H]``.
  Each draft layer mixes them with its own ``softmax(fuse_weight)`` row, RMS-normalizes
  (``dflare_norm``) and projects context K/V (``k_proj_ctx``/``v_proj_ctx``,
  ``k_norm_ctx``), RoPE at the absolute position, into a ring of
  ``sliding_window - 1 + block`` slots; only the newest ``sliding_window - 1`` = 1023
  committed positions are attended, by every layer.
* Block = [anchor, 7 x mask]: the anchor is the newest committed token (normalized
  target embedding), the masks are the trained ``mask_embed`` vector. Block positions
  start at the anchor's absolute position. The block attends to the context and to
  itself in both directions (non-causal).
* The 7 mask rows -> draft ``norm`` -> the target's ``lm_head`` -> plus a recurrent
  (RNN) Markov bias chained left to right from the previous proposal (``fold`` of
  ``lm_head @ hidden_out`` into a ``[V, 256]`` matrix), softcap 30, padded-vocab
  mask -> greedy argmax. 7 proposals per block.

VERDICT candidate (TASK native-mtp-port-a, unit 1): the draft behind
``native.RUNTIME_MTP`` (default OFF). The draft layers' linears are 8-bit affine
(group 64) exactly as oMLX quantizes them at load (``_DRAFT_QUANT``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from . import kernels
from . import model_impl as _mi

DRAFT_FILENAME = "mtp.safetensors"


@dataclass
class Inkling2DSparkConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    local_layer_ids: list
    sliding_window: int
    block_size: int
    markov_rank: int
    target_layer_ids: list
    vocab_size: int
    unpadded_vocab_size: int
    final_logit_softcapping: float
    mask_token_id: int = 0
    sample_from_anchor: bool = False

    @classmethod
    def from_target_config(cls, config: dict) -> "Inkling2DSparkConfig":
        text = config["text_config"]
        mtp = config["mtp_config"]
        if mtp.get("q_bias") or mtp.get("o_bias"):
            raise ValueError("Inkling 2 DSpark does not support projection biases")
        if mtp.get("markov_head_type") != "rnn_hidden":
            raise ValueError("Inkling 2 DSpark expects the rnn_hidden Markov head")
        return cls(
            hidden_size=int(mtp["hidden_size"]),
            num_hidden_layers=int(mtp["num_hidden_layers"]),
            num_attention_heads=int(mtp["num_attention_heads"]),
            num_key_value_heads=int(mtp["num_key_value_heads"]),
            head_dim=int(mtp["head_dim"]),
            intermediate_size=int(mtp["intermediate_size"]),
            rms_norm_eps=float(mtp.get("rms_norm_eps", 1e-6)),
            rope_theta=float(mtp.get("rope_theta", 1e6)),
            local_layer_ids=list(mtp.get("local_layer_ids") or []),
            sliding_window=int(mtp["sliding_window_size"]),
            block_size=int(mtp["block_size"]),
            markov_rank=int(mtp["markov_rank"]),
            target_layer_ids=[int(i) for i in mtp["target_layer_ids"]],
            vocab_size=int(text["vocab_size"]),
            unpadded_vocab_size=int(text.get("unpadded_vocab_size") or text["vocab_size"]),
            final_logit_softcapping=float(text.get("final_logit_softcapping") or 0),
        )


def mix_rmsnorm(context: mx.array, alpha: mx.array, weight: mx.array, eps: float):
    """Softmax-weighted sum of the context taps, RMS-normalized.

    ``context`` is ``[B, n, T * H]`` (taps concatenated in feature order).
    """
    b, n, width = context.shape
    taps = alpha.shape[0]
    x = context.reshape(b, n, taps, width // taps).astype(mx.float32)
    mixed = mx.sum(x * alpha.astype(mx.float32)[:, None], axis=2)
    return mx.fast.rms_norm(mixed, weight.astype(mx.float32), eps).astype(context.dtype)


class DraftAttention(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        h = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        dq = self.n_heads * self.head_dim
        dkv = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(h, dq, bias=False)
        self.k_proj = nn.Linear(h, dkv, bias=False)
        self.v_proj = nn.Linear(h, dkv, bias=False)
        self.o_proj = nn.Linear(dq, h, bias=False)
        self.k_proj_ctx = nn.Linear(h, dkv, bias=False)
        self.v_proj_ctx = nn.Linear(h, dkv, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm_ctx = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._eps = config.rms_norm_eps
        # Bound after loading: this layer's tap mixture and its dflare_norm weight.
        self._alpha = None
        self._mix_weight = None

    def project_context_kv(self, context: mx.array):
        mixed = mix_rmsnorm(context, self._alpha, self._mix_weight, self._eps)
        return self.k_proj_ctx(mixed), self.v_proj_ctx(mixed)


class DraftMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftLayer(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        h = config.hidden_size
        self.self_attn = DraftAttention(config)
        self.mlp = DraftMLP(h, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.dflare_norm = nn.RMSNorm(h, eps=config.rms_norm_eps)


class Inkling2MarkovHead(nn.Module):
    """RNN Markov head: per-step bias over the vocabulary.

    The bias is ``lm_head(hidden_out(latent))``; ``lm_head @ hidden_out`` is folded
    once at bind time so a step reads a ``[V, rank]`` matrix instead of the full LM
    head. Per-request recurrent state lives in ``DraftState`` (not here), so nothing
    outlives a request.
    """

    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        r, h = config.markov_rank, config.hidden_size
        self.rank = r
        self.markov_w1 = nn.Embedding(config.vocab_size, r)
        self.rnn_proj = nn.Linear(2 * r + 2 * h, 3 * r, bias=True)
        self.hidden_out = nn.Linear(r, h, bias=True)
        self.dflare_norm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self._eps = config.rms_norm_eps
        self._softcap = config.final_logit_softcapping
        self._vocab_bias = None
        if config.unpadded_vocab_size < config.vocab_size:
            self._vocab_bias = mx.where(
                mx.arange(config.vocab_size) < config.unpadded_vocab_size, 0.0, -mx.inf
            ).astype(mx.float32)
        self._fold_weight = None
        self._fold_bias = None
        self._alpha = None

    def fold(self, lm_head: nn.Module) -> None:
        """Fold the target LM head into the latent projection (oMLX ``fold``)."""
        if isinstance(lm_head, nn.QuantizedLinear):
            weight = mx.dequantize(
                lm_head.weight,
                lm_head.scales,
                lm_head.get("biases"),
                lm_head.group_size,
                lm_head.bits,
                mode=getattr(lm_head, "mode", "affine"),
            )
        else:
            weight = lm_head.weight
        proj = self.hidden_out.weight.astype(mx.float32)
        bias = self.hidden_out.bias.astype(mx.float32)
        rows, biases = [], []
        for start in range(0, weight.shape[0], 16384):
            head = weight[start : start + 16384].astype(mx.float32)
            rows.append((head @ proj).astype(mx.bfloat16))
            biases.append((head @ bias).astype(mx.bfloat16))
            mx.eval(rows[-1], biases[-1])
        self._fold_weight = mx.concatenate(rows, axis=0)
        self._fold_bias = mx.concatenate(biases, axis=0)
        mx.eval(self._fold_weight, self._fold_bias)
        self._fold_q = {}

    def fold_matvec(self, latent: mx.array, bits: int = 0) -> mx.array:
        """``latent @ _fold_weight.T`` (BF16), or through the draft-only ``bits`` copy."""
        if not bits:
            return latent @ self._fold_weight.T
        q = self._fold_q.get(bits)
        if q is None:
            q = mx.quantize(self._fold_weight, group_size=_D_HEAD_GROUP, bits=bits)
            mx.eval(q)
            self._fold_q[bits] = q
        wq, sc, bi = q
        return mx.quantized_matmul(latent, wq, sc, bi, transpose=True, group_size=_D_HEAD_GROUP, bits=bits)

    def committed_row(self, last: mx.array) -> mx.array:
        """``prepare_block``'s refresh: the newest committed context row, mixed."""
        return mix_rmsnorm(last, self._alpha, self.dflare_norm.weight, self._eps)[0]

    def step_logits(self, base_logits, prev_tokens, state, hidden_row, rows_f, bits: int = 0):
        """``apply_step_logits`` with the recurrent state passed explicitly.

        Returns ``(logits, new_state)``; same ops, same order, same dtypes. ``bits`` selects
        the draft-only folded-head copy (``RUNTIME_D_HEAD_BITS``; 0 = BF16, unchanged).
        """
        dtype = state.dtype
        inputs = mx.concatenate(
            [
                state,
                self.markov_w1(prev_tokens.reshape(-1)).astype(dtype),
                hidden_row.astype(dtype),
                rows_f.astype(dtype),
            ],
            axis=-1,
        )
        proj = self.rnn_proj(inputs).astype(mx.float32)
        r = self.rank
        gate = mx.sigmoid(proj[:, :r]).astype(dtype)
        kept = (gate * state).astype(dtype)
        blend = ((1.0 - gate) * mx.tanh(proj[:, r : 2 * r]).astype(dtype)).astype(dtype)
        new_state = kept + blend
        latent = mx.tanh(proj[:, 2 * r :]).astype(dtype)
        bias = self.fold_matvec(latent, bits) + self._fold_bias
        logits = base_logits.astype(mx.float32) + bias.astype(mx.float32)
        if self._softcap:
            logits = mx.tanh(logits / self._softcap) * self._softcap
        if self._vocab_bias is not None:
            logits = logits + self._vocab_bias
        return logits, new_state


class Inkling2DSparkModel(nn.Module):
    """The draft network; parameter tree identical to ``mtp.safetensors``."""

    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        self.config = config
        self.layers = [DraftLayer(config) for _ in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mask_embed = mx.zeros((config.hidden_size,))
        self.fuse_weight = mx.zeros((config.num_hidden_layers + 1, len(config.target_layer_ids)))
        self.markov_head = Inkling2MarkovHead(config)
        self.rope = nn.RoPE(config.head_dim, traditional=False, base=config.rope_theta)
        self.context_dtype = mx.bfloat16
        self._embed_fn = None
        self._lm_head_fn = None

    def bind(self, target: nn.Module) -> "Inkling2DSparkModel":
        """Share the target's normalized embedding and LM head (oMLX ``bind``)."""
        text = target.model
        self._embed_fn = lambda tokens: text.embed_norm(text.embed(tokens))
        lm_head = target.lm_head
        self._lm_head_fn = lambda hidden: lm_head(hidden)
        self._lm_head_ref = lm_head
        self._head_q = {}
        alpha = mx.softmax(self.fuse_weight.astype(mx.float32), axis=-1).astype(mx.bfloat16)
        for index, layer in enumerate(self.layers):
            layer.self_attn._alpha = alpha[index]
            layer.self_attn._mix_weight = layer.dflare_norm.weight
        self.markov_head._alpha = alpha[-1]
        self.markov_head.fold(lm_head)
        lazy = [layer.self_attn._alpha for layer in self.layers]
        lazy.append(self.markov_head._alpha)
        if self.markov_head._vocab_bias is not None:
            lazy.append(self.markov_head._vocab_bias)
        mx.eval(lazy)
        return self

    def prepare_draft_head(self, bits: int) -> None:
        """Build (once) the draft-only ``bits`` copies of the lm_head and the folded head."""
        if bits and bits not in self._head_q:
            if isinstance(self._lm_head_ref, nn.QuantizedLinear):
                raise ValueError("draft-only head copy expects the BF16 target lm_head")
            q = mx.quantize(self._lm_head_ref.weight, group_size=_D_HEAD_GROUP, bits=bits)
            mx.eval(q)
            self._head_q[bits] = q
            self.markov_head.fold_matvec(mx.zeros((1, self.markov_head.rank), dtype=mx.bfloat16), bits)

    def draft_logits(self, hidden: mx.array, bits: int = 0) -> mx.array:
        """The draft's base logits: the shared target lm_head, or its draft-only copy."""
        if not bits:
            return self._lm_head_fn(hidden)
        self.prepare_draft_head(bits)
        wq, sc, bi = self._head_q[bits]
        return mx.quantized_matmul(hidden, wq, sc, bi, transpose=True, group_size=_D_HEAD_GROUP, bits=bits)


# Draft layer projections run as 8-bit affine (oMLX ``_DRAFT_QUANT``): every cycle
# reads them all, and the target verifies every proposal, so only proposal quality
# is affected.
_DRAFT_QUANT = {"group_size": 64, "bits": 8}

# TASK native-mtp-draft-cost-a (Stage 3, unit 6).
# VERDICT REJECTED, R1 (a) "BF16 draft lm_head on only the k rows the Markov chain reads": no
# switch kept. R0 (runs/native-mtp-draft-cost-a/r0/price.json): the shared BF16 lm_head
# (V = 201024 x H = 2304, 926 MB) is one weight pass per call, so its time is flat in the row
# count (one-buffer GPU e1k 7 rows 1.045 ms, 2 rows 0.963, 1 row 0.969), the production cycle did
# not move (17.18 -> 17.22 ms), and MLX's M = 2 call is not bit-equal to rows 0..1 of the M = 7
# call (a different kernel).
# VERDICT candidate, R2 (b) ``RUNTIME_D_HEAD_BITS``: a draft-only affine copy (group 64) of the
# lm_head and of the folded Markov head ``_fold_weight`` [V, rank], prepared once per bit width
# (``Inkling2DSparkModel.prepare_draft_head``, called by ``native.attach_draft``). The quantized
# head runs on the k used rows only (MLX's qmv reads the weights once per row: R0 q4 7 rows
# 0.69 ms vs 2 rows 0.37 ms). 0 = the shared BF16 heads on all 7 rows, byte-for-byte the
# 107012cb path. Proposals may change (acceptance may move); emitted tokens cannot, because the
# exact verify keeps the target's BF16 lm_head and argmax. Only ``DSparkDraft.propose`` reads it;
# the target never does.
# Pre-registered paired protocol AB BA AB BA AB vs 0 (runs/native-mtp-draft-cost-a/r2/q{8,4}/
# paired-ab.json; tokens identical in every request): q8 TPOT e1k/256 9.37 -> 9.20 ms (+1.92 %,
# 5/5), e100k/128 +1.70 %, e1k TTFT +0.20 %; q4 TPOT e1k/256 9.38 -> 9.08 ms (+3.15 %, 5/5),
# e100k/128 +4.54 % (5/5), e1k TTFT -0.05 %; tokens per cycle e1k 1.846 -> 1.832 (both),
# e100k 2.000 -> 2.000 (q8) / 2.033 (q4). Both pass; the pre-registered tie rule (larger e1k
# median) picks q4 as the default. Peak memory +0.26 GB (q4 copies).
RUNTIME_D_HEAD_BITS = 4
_D_HEAD_GROUP = 64


def set_draft_cost(head_bits: int) -> None:
    """Set ``RUNTIME_D_HEAD_BITS`` (eager; no compiled trace depends on it). The copy for a
    width is built on first use if ``prepare_draft_head`` has not built it."""
    global RUNTIME_D_HEAD_BITS
    if int(head_bits) not in (0, 4, 8):
        raise ValueError("draft head bits must be 0 (BF16 shared), 8 or 4")
    RUNTIME_D_HEAD_BITS = int(head_bits)


def load_draft_model(model_dir: str | Path, target: nn.Module) -> Inkling2DSparkModel:
    """Load ``<model_dir>/mtp.safetensors`` and bind it to ``target`` (oMLX
    ``load_inkling2_dspark_model(...).bind(target)``)."""
    path = Path(model_dir)
    config = Inkling2DSparkConfig.from_target_config(json.loads((path / "config.json").read_text()))
    model = Inkling2DSparkModel(config)
    weights = mx.load(str(path / DRAFT_FILENAME))
    model.load_weights(list(weights.items()), strict=True)
    nn.quantize(
        model,
        **_DRAFT_QUANT,
        class_predicate=lambda p, m: isinstance(m, nn.Linear) and p.startswith("layers."),
    )
    mx.eval(model.parameters())
    return model.bind(target)


@dataclass
class DraftState:
    """Per-request draft state (oMLX ``_RowContext`` + its cohort ring, batch 1).

    ``keys``/``values`` hold one ``[1, n_kv, C, D]`` ring per draft layer with RoPE
    already applied; ``pos`` ``[1, C]`` holds each slot's absolute position (-1 =
    unwritten). ``fed`` counts every context position seen (absolute position of the
    next one). ``pending`` are raw tap rows not yet projected. ``f_rnn`` is the Markov
    head's mixed newest committed row.
    """

    keys: list = field(default_factory=list)
    values: list = field(default_factory=list)
    pos: Any = None
    fed: int = 0
    pending: list = field(default_factory=list)
    pending_len: int = 0
    f_rnn: Any = None


class DSparkDraft:
    """Batch-1 greedy drafter over ``Inkling2DSparkModel`` (oMLX ``DFlashDrafter``)."""

    def __init__(self, model: Inkling2DSparkModel):
        self.model = model
        cfg = model.config
        self.target_layer_ids = [int(i) for i in cfg.target_layer_ids]
        self.block_size = int(cfg.block_size)
        self.depth = self.block_size - 1
        self.window = int(cfg.sliding_window)
        self.ring_slots = self.window - 1
        self.capacity = self.ring_slots + self.block_size
        attn = model.layers[0].self_attn
        self._kv_shape = (1, attn.n_kv_heads, self.capacity, attn.head_dim)

    @classmethod
    def load(cls, model_dir: str | Path, target: nn.Module) -> "DSparkDraft":
        return cls(load_draft_model(model_dir, target))

    def new_state(self, start: int = 0) -> DraftState:
        """A fresh per-request state; ``start`` = absolute position of the first
        context row that will be queued (earlier positions were never captured)."""
        dtype = self.model.context_dtype
        n = len(self.model.layers)
        return DraftState(
            keys=[mx.zeros(self._kv_shape[1:], dtype=dtype)[None] for _ in range(n)],
            values=[mx.zeros(self._kv_shape[1:], dtype=dtype)[None] for _ in range(n)],
            pos=mx.stack([mx.full((self.capacity,), -1, dtype=mx.int32)]),
            fed=int(start),
        )

    def queue(self, state: DraftState, rows: mx.array) -> None:
        """Queue committed raw tap rows ``[1, n, T*H]`` (oMLX ``_queue`` +
        ``_bound_pending``: rows older than the attended window are dropped, ``fed``
        still counts them)."""
        state.pending.append(rows)
        state.pending_len += int(rows.shape[1])
        drop = state.pending_len - self.ring_slots
        if drop <= 0:
            return
        state.fed += drop
        state.pending_len -= drop
        while drop > 0:
            head = state.pending[0]
            if int(head.shape[1]) <= drop:
                drop -= int(head.shape[1])
                state.pending.pop(0)
            else:
                state.pending[0] = head[:, drop:]
                drop = 0

    def propose(self, state: DraftState, anchor: mx.array, *, return_logits: bool = False,
                steps: int | None = None):
        """Draft one block anchored on ``anchor`` (``[1]`` int32, the newest committed
        token, at absolute position ``state.fed + pending``). Consumes the pending
        context. Returns ``[depth]`` lazy proposal tokens (and the per-position draft
        logits ``[depth, V]`` FP32 when ``return_logits``).

        Mirrors ``DFlashDrafter._draft_batched`` at batch 1 with ``commit=True``.

        ``steps`` (TASK native-mtp-verify-envelope-a, R2; VERDICT candidate): stop the
        Markov chain after ``steps`` proposals when the verify uses fewer than
        ``depth``. The block forward (8 rows, non-causal) and the base logits are
        unchanged and step j reads only steps < j, so the first ``steps`` proposals
        (and their logits) are bit-identical to the full chain's; the skipped steps
        each cost a [V, rank] matvec, softcap, vocab mask and a full-vocab argmax.
        """
        model = self.model
        slots = self.ring_slots
        capacity = self.capacity
        block = self.block_size
        if not state.pending:
            raise RuntimeError("DSpark draft has no context")
        pending, state.pending, state.pending_len = state.pending, [], 0
        context = pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
        skip = max(0, int(context.shape[1]) - slots)
        if skip:
            context = context[:, skip:]
        n = int(context.shape[1])
        base = state.fed + skip
        width = n
        # Inkling 2 mixes the raw captures per layer (project_context is identity).
        h_ctx = context

        anchors = anchor.reshape(-1)[-1:].astype(mx.int32)
        # The anchor row is the normalized target embedding; the mask rows are the
        # trained mask vector (oMLX embeds [anchor, mask x 7] and then overwrites the
        # mask rows; the per-row norm and gather make the anchor row identical).
        h0 = model._embed_fn(anchors[:, None])
        fill = model.mask_embed.astype(h0.dtype)
        h = mx.concatenate([h0, mx.broadcast_to(fill, (1, block - 1, h0.shape[-1]))], axis=1)

        base_arr = mx.array([base], dtype=mx.int32)
        totals = mx.array([base + n], dtype=mx.int32)
        query_offsets = totals
        write_slots = mx.array([(base + j) % capacity for j in range(n)], dtype=mx.int32)
        pos = mx.stop_gradient(state.pos)
        pos[0, write_slots] = mx.arange(base, base + n, dtype=mx.int32)
        ring_valid = (pos >= 0) & (pos >= (totals - slots)[:, None]) & (pos < totals[:, None])
        mask = mx.concatenate([ring_valid, mx.ones((1, block), dtype=mx.bool_)], axis=1)[:, None, None, :]

        new_keys, new_values = [], []
        for layer_index, layer in enumerate(model.layers):
            attn = layer.self_attn
            residual = h
            x = layer.input_layernorm(h)
            queries = attn.q_proj(x)
            ctx_keys, ctx_values = attn.project_context_kv(h_ctx)
            prop_keys = attn.k_proj(x)
            prop_values = attn.v_proj(x)
            ctx_keys = attn.k_norm_ctx(
                ctx_keys.reshape(1, width, attn.n_kv_heads, attn.head_dim)
            ).transpose(0, 2, 1, 3)
            ctx_values = ctx_values.reshape(1, width, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
            ctx_keys = model.rope(ctx_keys, offset=base_arr)

            ring_keys = mx.stop_gradient(state.keys[layer_index])
            ring_values = mx.stop_gradient(state.values[layer_index])
            ring_keys[0, :, write_slots, :] = ctx_keys[0, :, :n, :]
            ring_values[0, :, write_slots, :] = ctx_values[0, :, :n, :]
            new_keys.append(ring_keys)
            new_values.append(ring_values)

            queries = attn.q_norm(queries.reshape(1, block, attn.n_heads, -1)).transpose(0, 2, 1, 3)
            prop_keys = attn.k_norm(prop_keys.reshape(1, block, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
            prop_values = prop_values.reshape(1, block, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            queries = model.rope(queries, offset=query_offsets)
            prop_keys = model.rope(prop_keys, offset=query_offsets)
            keys = mx.concatenate([ring_keys, prop_keys], axis=2)
            values = mx.concatenate([ring_values, prop_values], axis=2)
            attended = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=attn.scale, mask=mask
            )
            attended = attended.transpose(0, 2, 1, 3).reshape(1, block, -1)
            attended = attn.o_proj(attended)
            h = residual + attended

            residual = h
            x = layer.post_attention_layernorm(h)
            x = layer.mlp(x)
            h = residual + x

        state.keys, state.values, state.pos = new_keys, new_values, pos
        state.fed = base + n

        draft_hidden = model.norm(h)[:, 1:]
        depth = int(draft_hidden.shape[1])
        n_steps = depth if steps is None else max(1, min(int(steps), depth))
        bits = RUNTIME_D_HEAD_BITS
        if bits:
            # R2: the draft-only quantized head, only on the rows the chain reads.
            logits = model.draft_logits(draft_hidden[:, :n_steps], bits)
        else:
            logits = model._lm_head_fn(draft_hidden)
        markov = model.markov_head
        # prepare_block: refresh the newest committed context row; reset the RNN.
        state.f_rnn = markov.committed_row(h_ctx[0:1, n - 1 : n])
        rows_f = mx.concatenate([state.f_rnn], axis=0)
        rnn = mx.zeros((1, markov.rank), dtype=draft_hidden.dtype)
        prev = anchors.reshape(-1)
        tokens, step_logits_all = [], []
        for step in range(n_steps):
            step_logits, rnn = markov.step_logits(
                logits[:, step], prev, rnn, draft_hidden[:, step], rows_f, bits
            )
            # TASK native-verify-lmhead-screen-a, rung 0 (``model_impl.RUNTIME_V_ARGMAX_PAR``):
            # the same first-index argmax as two parallel passes (array_equal, uint32).
            if _mi.RUNTIME_V_ARGMAX_PAR and step_logits.ndim == 2:
                prev = kernels.argmax_rows(step_logits)
            else:
                prev = mx.argmax(step_logits, axis=-1)
            tokens.append(prev)
            if return_logits:
                step_logits_all.append(step_logits)
        proposals = mx.concatenate(tokens)
        if return_logits:
            return proposals, mx.concatenate(step_logits_all, axis=0)
        return proposals
