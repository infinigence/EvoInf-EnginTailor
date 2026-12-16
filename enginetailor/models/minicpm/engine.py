"""MiniCPM5-2B selected MLX execution, session state and generation boundary.

Bring-up reuses upstream Llama with explicit Transformers BF16 cast boundaries.
Optimization workers own the candidate selection; the original remains public.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path


def _reference_order_norm(self, x):
    """Transformers Llama: cast normalized values before the weight multiply."""
    import mlx.core as mx
    f = x.astype(mx.float32)
    variance = mx.mean(mx.square(f), axis=-1, keepdims=True)
    normalized = f * mx.rsqrt(variance + self.eps)
    return self.weight * normalized.astype(x.dtype)


def _reference_order_rope(self, x, offset=0):
    """Transformers NeoX rotation with separately rounded BF16 products/add."""
    import mlx.core as mx
    dims = int(self.dims)
    positions = mx.arange(offset, offset + x.shape[-2], dtype=mx.float32)
    inv_freq = 1.0 / (float(self.base) **
                      (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
    frequencies = positions[:, None] * inv_freq[None, :]
    angles = mx.concatenate((frequencies, frequencies), axis=-1)
    cos = mx.cos(angles).astype(x.dtype)[None, None, :, :]
    sin = mx.sin(angles).astype(x.dtype)[None, None, :, :]
    rotated = mx.concatenate((-x[..., dims // 2:], x[..., :dims // 2]), axis=-1)
    return x * cos + rotated * sin


def _private_call(instance, function):
    # Instance-owned subclasses avoid changing upstream behavior in other engines.
    instance.__class__ = type("MiniCPM" + type(instance).__name__,
                              (type(instance),), {"__call__": function})


def _install_reference_boundaries(model):
    _private_call(model.model.norm, _reference_order_norm)
    for layer in model.layers:
        _private_call(layer.input_layernorm, _reference_order_norm)
        _private_call(layer.post_attention_layernorm, _reference_order_norm)
        _private_call(layer.self_attn.rope, _reference_order_rope)


class Session:
    def __init__(self, engine):
        from mlx_lm.models.cache import make_prompt_cache
        self.engine = engine
        self.cache = make_prompt_cache(engine.model)
        self.offset = 0
        self.last_hidden_taps = None
        self.last_logits = None
        # One queued row is outside every cache's public logical offset.
        self._pending = None
        self._pending_input = None
        self._pending_capacity = None

    def prefill_top1(self, prompt_ids):
        if self.offset or not prompt_ids:
            raise ValueError("prefill requires a fresh session and a nonempty prompt")
        wf = self.engine.wavefront_for(len(prompt_ids))
        if wf is not None:
            return wf.prefill(self, prompt_ids)
        return self._step(prompt_ids)

    def decode_top1(self, token):
        if not self.offset:
            raise ValueError("decode requires prefill")
        if self.engine.pipeline_decode:
            return self._decode_pipelined(int(token))
        return self._step([int(token)])

    def _decode_pipelined(self, token):
        """VERDICT: overlap one device-feedback step with host retirement.

        The registered six-cell TPOT bench and exact-source quality receipts
        decide admission (RESULT.md). Public/tapped sessions and the env-OFF
        candidate retain synchronous retirement as the required rollback.
        """
        mx = self.engine.mx
        if self._pending is not None and token == self._pending_input:
            top = self._pending
            # The pending row has now been consumed by the caller.
            for cache in self.cache:
                cache.offset += 1
        else:
            # Teacher forcing or another continuation invalidates lookahead.
            # It never consumed a row in the logical cache.
            self._discard_pending()
            logits = self.engine.model(mx.array([[token]], dtype=mx.int32), cache=self.cache)
            top = mx.argmax(logits[:, -1, :], axis=-1)
            mx.async_eval(top, [c.state for c in self.cache])
        self._pending = None

        # Only the next unused row changes. Do not retain old array handles:
        # that would prevent MLX from donating the live KV buffers in place.
        self._pending_capacity = [(c.keys.shape[2], c.values.shape[2]) for c in self.cache]
        logits = self.engine.model(top.astype(mx.int32).reshape(1, 1), cache=self.cache)
        next_top = mx.argmax(logits[:, -1, :], axis=-1)
        # Reuse mlx_lm.generate_step's ordering: submit t+1 before reading t.
        mx.async_eval(next_top, [c.state for c in self.cache])
        value = int(top.item())
        self.offset += 1
        for cache in self.cache:
            cache.offset = self.offset
        self._pending = next_top
        self._pending_input = value
        return value

    def _discard_pending(self):
        if self._pending is not None:
            # Undo speculative native growth too: capacity participates in
            # the accepted compiled/eager selection at the 4096 boundary.
            for cache, (keys, values) in zip(self.cache, self._pending_capacity):
                cache.keys = cache.keys[..., :keys, :]
                cache.values = cache.values[..., :values, :]
        self._pending = None
        self._pending_input = None
        self._pending_capacity = None

    def _step(self, tokens):
        mx = self.engine.mx
        if self.engine.capture_hidden_taps:
            # Prefill/decode are distinct public operations. Calling the class
            # implementation avoids reporting their internal compute as a new
            # public block-verification call to runtime observers.
            rows = Session.verify_top1(self, tokens)
            return rows[-1]
        logits = self.engine.model(mx.array([tokens], dtype=mx.int32), cache=self.cache)
        top = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(top, [item.state for item in self.cache])
        self.offset += len(tokens)
        return int(top.item())

    def verify_top1(self, tokens):
        """Consume every causal row; retain actual logits, taps and native KV."""
        if not self.engine.capture_hidden_taps or not tokens:
            raise ValueError("verification requires a tapped target and nonempty rows")
        if self.offset + len(tokens) > 4096:
            raise ValueError("target verification exceeds4096")
        mx = self.engine.mx
        inputs = mx.array([tokens], dtype=mx.int32)
        if self.offset == 0:
            from mlx_lm.models.base import create_attention_mask
            model = self.engine.model
            h = model.model.embed_tokens(inputs)
            mask = create_attention_mask(h, self.cache[0])
            taps = []
            for index, (layer, cache) in enumerate(zip(model.layers, self.cache)):
                h = layer(h, mask, cache=cache)
                if index in (1, 10, 20, 30, 39):
                    taps.append(h)
            self.last_hidden_taps = mx.concatenate(taps, axis=-1)
            # Preserve the qualified fresh-prefill final-row output head.
            self.last_logits = model.lm_head(model.model.norm(h)[:, -1:, :])
            self.engine.local_seams.prefill_head_hits += 1
        else:
            self.last_logits, self.last_hidden_taps = self.engine.local_seams.verify(inputs, self.cache)
        top = mx.argmax(self.last_logits, axis=-1)
        mx.eval(top, self.last_hidden_taps, self.last_logits, [c.state for c in self.cache])
        self.offset += len(tokens)
        return [int(t) for t in top.reshape(-1).tolist()]

    def trim_to(self, offset):
        if not 0 <= offset <= self.offset:
            raise ValueError("invalid target rollback")
        self._discard_pending()
        for cache in self.cache:
            cache.trim(self.offset - offset)
        self.offset = offset


class Engine:
    """VERDICT: candidate selects explicit-state decode with packed residual/norm.

    One BF16 native output keeps both rounded residual and normalized consumers.
    The original public selection and fresh last-row prefill head remain; source
    admission needs the registered exact-commit quality and both timing sets.

    Public explicitly selects the unchanged original, including after cleanup.
    Fresh B1 prefill retains every decoder position and all42 native KV pairs.
    Final quality and paired timing disposition is bound to this commit in RESULT.
    """

    def __init__(self, snapshot_path: str | Path, variant: str = "candidate", *, capture_hidden_taps=False):
        if variant not in {"public", "candidate"}:
            raise ValueError("expected public or candidate selection")
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from mlx.utils import tree_flatten
        self.mx = mx
        self.variant = variant
        self.capture_hidden_taps = bool(capture_hidden_taps)
        self.pipeline_decode = (variant == "candidate" and not self.capture_hidden_taps
                                and os.environ.get("ENGINETAILOR_MINICPM_PIPELINE", "1") != "0")
        if self.capture_hidden_taps and variant != "candidate":
            raise ValueError("tapped verification requires the qualified candidate selection")
        self.snapshot_path = Path(snapshot_path)
        self.model, config = load_model(Path(snapshot_path), lazy=False)
        if (config.get("model_type"), config.get("hidden_size"),
                config.get("num_hidden_layers"), config.get("vocab_size")) != (
                    "llama", 2048, 42, 130560):
            raise ValueError("expected MiniCPM5-2B geometry")
        self.weight_dtypes = {str(v.dtype).split(".")[-1]
                              for _, v in tree_flatten(self.model.parameters())}
        if self.weight_dtypes != {"bfloat16"}:
            raise ValueError(f"BF16 weights required: {self.weight_dtypes}")
        _install_reference_boundaries(self.model)
        mx.eval(self.model.parameters())
        mx.synchronize()
        self.local_seams = None
        if variant == "candidate":
            from .candidate import LocalSeams
            self.local_seams = LocalSeams(self)
        # VERDICT: public retains the original cast ordering as rollback;
        # candidate keeps full-step decode and bounds the fresh prefill head.
        # fp16 ANE wavefront prefill (issue #252): K configurable, default 34
        # (round 36, issue #290), fp16 only, census-gated, production prefill
        # as rollback.
        from . import wavefront as _wavefront
        self._wavefront_module = _wavefront
        self._wavefront_enabled, self._wavefront_k = _wavefront.wavefront_config()
        self.wavefront = None
        self._wavefront_disabled_reason = None

    def wavefront_for(self, n_tokens):
        """The active wavefront for a prefill of n_tokens, or None.

        Rolls back to the production prefill when disabled, below the split
        floor, or when activation failed once (program provisioning, the
        paced-load swapout guard, or the per-layer census)."""
        if (not self._wavefront_enabled or self.capture_hidden_taps
                or n_tokens < self._wavefront_module.FLOOR):
            return None
        if self._wavefront_disabled_reason is not None:
            return None
        if self.wavefront is None:
            try:
                self.wavefront = self._wavefront_module.Wavefront.activate(
                    self, self._wavefront_k)
            except Exception as exc:  # fallback is the production prefill
                self._wavefront_disabled_reason = f"{type(exc).__name__}: {exc}"
                if self.wavefront is not None:
                    self.wavefront.close()
                    self.wavefront = None
            if self.wavefront is None and self._wavefront_disabled_reason is None:
                self._wavefront_disabled_reason = "activation declined (see log)"
        return self.wavefront

    def new_session(self):
        return Session(self)

    def synchronize(self):
        self.mx.synchronize()

    def close(self):
        if self.wavefront is not None:
            self.wavefront.close()
            self.wavefront = None
        if self.local_seams is not None:
            self.local_seams.close()
            self.local_seams = None
        self.model = None
        gc.collect()
        self.mx.synchronize()
        self.mx.clear_cache()
