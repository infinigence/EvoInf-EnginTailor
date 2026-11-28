# SPDX-License-Identifier: Apache-2.0
"""Exact fused decode-visit envelopes for Inkling 2 (TASK native-decode-dispatch-fusion-a, Rung 2).

Rung 2a — the output side of the single-token decode visit in one compiled
region: the dynamic K/V window slice, the rel-band mask, the banded-sink
SDPA and ``_step_post``. Rung A ran this glue eagerly between the two
envelopes: the per-step ``keys[:, :, lo:s]`` slice, the rel tail reversal
plus zero-fill (``Arange`` + ``Concatenate`` + casts), the SDPA boundary and
the conv-state re-cuts — ~35 dispatches per visit on the host critical path.

The KV publish itself stays EAGER and in place, exactly Rung A's
``update_and_fetch`` on the presized buffer: an in-envelope
``slice_update`` that returns the buffer exposes it to MLX output donation
and mis-orders the read — measured on a minimal probe (the compiled
attention read a row the same graph's update had written as stale, and the
input buffer was never updated). The publish is two SliceUpdates, eager,
before the envelope; the envelope then sees the updated buffer contents.

The offset enters as a traced [1] int32 input; the window read is a dynamic
``mx.slice`` with a static size (1024 keys for sliding visits, the presized
capacity for full visits), so every input shape is step-stable and one trace
serves a whole bucket of offsets. Rows past the current token are
stale-buffer reads masked with ``-inf``.

Numerics: the mask value per key is exactly the eager ``_decode_attention``
mask — the ``rel`` bias for distances ``d < r`` in key order, zeros for
unmasked keys beyond the band, ``-inf`` only where the eager path has no key
at all. Verified bit-identical (0.0 max abs diff) to the eager path for
sliding and full windows over s in {1, 2, 3, 6, 7, 12, 16}, eager and
compiled, before wiring (probe history in the git log of this file).

Trace key: (visit signature, offset bucket). The bucket rounds the offset up
to ``_BUCKET``; the traced graph takes the offset as an input, so one trace
covers ``_BUCKET`` consecutive steps (~16 traces per visit class per
1024-token request, paid once per process and shared across requests).
"""

from __future__ import annotations

import weakref

import mlx.core as mx

from . import kernels

# TASK native-decode-dispatch-fusion-a, Rung 2a kill switch.
# VERDICT REJECTED (measured 2026-11-24): default OFF. (1) Exactness — the
# fixed-size attention window reads a different key count than the eager
# ``sv``-wide window whenever ``sv < window``, and bf16 SDPA rounds the
# splits differently (max abs diff 3.9e-3 at s=300, 0 at s>=window); greedy
# gate-prompt decode diverged from Rung A at token 18. (2) Speed — e1k TPOT
# 20.8-21.2 ms vs Rung A 19.8-19.95. See the module docstring and the
# ``Inkling2Layer._decode_step`` VERDICT note. A reopening variant needs a
# shape-stable variable-width (exact-``sv``) SDPA.
RUNTIME_FUSED_VISIT = False

# Offset bucket for the envelope trace key (the traced graph takes the
# offset as an input; one trace covers _BUCKET consecutive steps).
_BUCKET = 64

_envelopes: dict = {}


def _attention_region(q, k_all, v_all, rel, sink, scale, window, offset):
    """``kernels._decode_attention`` against the presized buffer, offset traced.

    ``window`` > 0: read the last ``window`` keys ending at the current token
    (dynamic ``mx.slice``, static size; rows past the token are stale buffer
    reads, masked ``-inf``). ``window`` == 0: read the whole buffer. The mask
    is built directly from distances ``d = offset - key_pos`` — verified
    bit-identical to the eager mask (module docstring).
    """
    s = offset + 1
    capacity = k_all.shape[2]
    size = min(window, capacity) if window else capacity
    if window:
        lo = mx.maximum(s - size, 0)
    else:
        lo = mx.zeros((1,), mx.int32)
    if lo.ndim == 0:
        lo = lo.reshape(1)
    start = mx.concatenate([mx.zeros((2,), mx.int32), lo])
    k = mx.slice(k_all, start, axes=(0, 1, 2),
                 slice_size=k_all.shape[:2] + (size, k_all.shape[3]))
    v = mx.slice(v_all, start, axes=(0, 1, 2),
                 slice_size=v_all.shape[:2] + (size, v_all.shape[3]))
    r = rel.shape[-1]
    d = s - 1 - (mx.arange(size, dtype=mx.int32) + lo)
    relv = mx.where(d < r, mx.take(rel[0, 0], mx.clip(d, 0, r - 1), axis=-1), 0.0)
    mask = mx.where(d >= 0, relv, -mx.inf)
    mask = mask.reshape(1, q.shape[1], 1, size).astype(q.dtype)
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=mask, sinks=sink[0, 0].astype(q.dtype)
    )


def _post_fused(self, gate, h, blocks, s2, s3, messages,
                q, rel, sink, keys_buf, values_buf, offset):
    out = _attention_region(
        q, keys_buf, values_buf, rel, sink, self.attn.scale,
        self.attn.window, offset,
    )
    return self._step_post(out, gate, h, blocks, s2, s3, messages)


def envelope(self, bucket: int):
    """The compiled post-side envelope for one (visit signature, bucket)."""
    key = (id(self), bucket)
    fn = _envelopes.get(key)
    if fn is None:
        layer = weakref.proxy(self)
        fn = mx.compile(lambda *a: _post_fused(layer, *a), shapeless=False)
        _envelopes[key] = fn
    return fn


def decode_visit_fused(self, h, blocks, cache, bank):
    """Fused decode step; same contract as ``Inkling2Layer._decode_step``.

    ``_step_pre`` (Rung A envelope) -> eager in-place KV publish -> one
    compiled region for the window slice, mask, SDPA and ``_step_post``.
    Returns ``(h_new, h_n, ks_s, vs_s, s2_s, s3_s)``; the caller owns the
    blocks-append and conv-slot assignment, exactly as Rung A.
    """
    kv, conv = cache[0], cache[1]
    states = []
    for slot, width in ((0, self.attn.dkv), (1, self.attn.dkv),
                        (2, h.shape[-1]), (3, h.shape[-1])):
        s = conv[slot]
        if s is None:
            s = mx.zeros((1, self._conv_k - 1, width), dtype=mx.float32)
        states.append(s)
    tau = self.attn.log_tau(kv, 1)
    messages = self.loop_message(*bank) if bank is not None else None
    q, k, v, rel, gate, sink, h_n, ks_s, vs_s = self._step_pre_compiled(
        h, blocks, states[0], states[1], tau, messages
    )
    # Eager in-place publish (donation-safe, Rung A semantics).
    p = kv.offset
    kv.keys[:, :, p : p + 1, :] = k
    kv.values[:, :, p : p + 1, :] = v
    kv.offset = p + 1
    bucket = (p // _BUCKET) + 1
    fn = envelope(self, bucket)
    off_arr = mx.array([p], dtype=mx.int32)
    h_new, s2_s, s3_s = fn(
        gate, h, blocks, states[2], states[3], messages,
        q, rel, sink, kv.keys, kv.values, off_arr,
    )
    return h_new, h_n, ks_s, vs_s, s2_s, s3_s
