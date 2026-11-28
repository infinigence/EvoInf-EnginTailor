"""Split-K flash-decode attention for Qwen3.5 full-attention layers (graph-only).

Why this exists (measured): the explicit-scores manual-GQA path in
`_full_attn_static` `.float()`s the ENTIRE bf16 KV buffer every step and writes
a full scores tensor for the softmax. That traffic scales with max_len -- 6
full-attn layers cost 1.44 ms @4k but 2.30 ms @8k (240->383 us/layer), which is
~0.85 ms of the ~1.24 ms/tok that enginetailor's decode grows 4k->8k while ollama's
flash-attn stays flat.

A one-query flash-attention decode is MEMORY-bound: it need only read the bf16
KV once (~52 MB @4k / 102 MB @6 layers @8k) with an online softmax, no fp32
materialization -- a ~0.3 ms floor. A naive single-program-per-head kernel
(the earlier REJECTED attempt) is occupancy-bound: only H=8 programs serialize
the whole buffer and lose to cuBLAS. This version splits the KV length across
`n_splits` programs per head (grid = H * n_splits), each does an online softmax
over its slice, then a tiny combine kernel merges the per-split partials with a
log-sum-exp reduction. fp32 accumulation throughout (matches the explicit fp32
path the gate accepts). Fixed shapes + fixed grid over max_len -> CUDA-graph
capturable; masking is `key_pos <= idx`.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _flash_decode_splitk_kernel(
        q_ptr,  # (H, D) fp32, rope-applied
        k_ptr,  # (MAXLEN, NKV, D) bf16
        v_ptr,  # (MAXLEN, NKV, D) bf16
        kp_ptr,  # (MAXLEN,) int; key position per buffer row
        m_ptr,  # (H, NSPLITS) fp32 partial max
        l_ptr,  # (H, NSPLITS) fp32 partial denom
        acc_ptr,  # (H, NSPLITS, D) fp32 partial numerator
        idx,  # current position (scalar int tensor); key_pos <= idx valid
        scale,
        MAXLEN: tl.constexpr,
        NKV: tl.constexpr,
        REP: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILES_PER_SPLIT: tl.constexpr,
        NSPLITS: tl.constexpr,
    ):
        h = tl.program_id(0)  # query head
        sp = tl.program_id(1)  # split index
        kvh = h // REP
        d = tl.arange(0, D)
        q = tl.load(q_ptr + h * D + d).to(tl.float32)  # (D,)
        cur = tl.load(idx)

        # Empty splits (all key_pos > idx, or past MAXLEN) used to leave
        # m_i=-inf then hit exp(-inf-(-inf))=NaN in the online-softmax update.
        # Guard every update so empty tiles/splits stay (m=-inf, l=0, acc=0).
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)

        tile0 = sp * TILES_PER_SPLIT
        for t in range(TILES_PER_SPLIT):
            start = (tile0 + t) * BLOCK_N
            offs = start + tl.arange(0, BLOCK_N)  # (BLOCK_N,)
            in_range = offs < MAXLEN
            kp = tl.load(kp_ptr + offs, mask=in_range, other=MAXLEN)
            valid = in_range & (kp <= cur)
            kv_row = offs[:, None] * (NKV * D) + kvh * D + d[None, :]
            k = tl.load(k_ptr + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            s = tl.sum(q[None, :] * k, axis=1) * scale  # (BLOCK_N,)
            s = tl.where(valid, s, -float("inf"))

            row_max = tl.max(s, axis=0)
            m_new = tl.maximum(m_i, row_max)
            # If the tile has no valid keys, m_new stays -inf — skip exp.
            has_any = m_new > float("-inf")
            alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - m_new), 0.0)
            # Masked positions contribute 0; never exp(-inf - -inf).
            s_shift = tl.where(valid, s - m_new, float("-inf"))
            p = tl.where(has_any, tl.exp(s_shift), 0.0)
            l_i = tl.where(has_any, l_i * alpha + tl.sum(p, axis=0), l_i)
            v = tl.load(v_ptr + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            acc = tl.where(
                has_any,
                acc * alpha + tl.sum(p[:, None] * v, axis=0),
                acc,
            )
            m_i = m_new

        tl.store(m_ptr + h * NSPLITS + sp, m_i)
        tl.store(l_ptr + h * NSPLITS + sp, l_i)
        tl.store(acc_ptr + (h * NSPLITS + sp) * D + d, acc)

    @triton.jit
    def _flash_combine_kernel(
        m_ptr,  # (H, NSPLITS)
        l_ptr,  # (H, NSPLITS)
        acc_ptr,  # (H, NSPLITS, D)
        out_ptr,  # (H, D) fp32
        D: tl.constexpr,
        NSPLITS: tl.constexpr,
    ):
        h = tl.program_id(0)
        d = tl.arange(0, D)
        m_g = -float("inf")
        l_g = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        for sp in range(NSPLITS):
            m_sp = tl.load(m_ptr + h * NSPLITS + sp)
            l_sp = tl.load(l_ptr + h * NSPLITS + sp)
            a_sp = tl.load(acc_ptr + (h * NSPLITS + sp) * D + d)
            # Empty split (m_sp=-inf, l_sp=0): beta=0, no contribution.
            m_new = tl.maximum(m_g, m_sp)
            alpha = tl.where(m_g > float("-inf"), tl.exp(m_g - m_new), 0.0)
            beta = tl.where(m_sp > float("-inf"), tl.exp(m_sp - m_new), 0.0)
            l_g = l_g * alpha + l_sp * beta
            acc = acc * alpha + a_sp * beta
            m_g = m_new
        # At least the current token is valid in decode; guard anyway.
        tl.store(out_ptr + h * D + d, acc / tl.maximum(l_g, 1e-20))


def _n_splits_for(maxlen, block_n, tiles_per_split=2):
    total_tiles = (maxlen + block_n - 1) // block_n
    return (total_tiles + tiles_per_split - 1) // tiles_per_split


def flash_decode(q, k_buf, v_buf, key_pos, idx, scale, n_kv, rep, block_n=128,
                 tiles_per_split=2, scratch=None):
    """Split-K one-token flash-decode attention. q: (H, D) fp32 (rope-applied).
    k_buf/v_buf: (MAXLEN, NKV, D) bf16. key_pos: (MAXLEN,) int. idx: (1,) int
    (rows with key_pos <= idx valid). Returns (H, D) fp32.

    `scratch` optionally supplies (m, l, acc, out) fp32 buffers to reuse across
    graph replays (fixed shapes); if None they are allocated."""
    H, D = q.shape
    MAXLEN = k_buf.shape[0]
    n_splits = _n_splits_for(MAXLEN, block_n, tiles_per_split)
    if scratch is None:
        m = torch.empty(H, n_splits, device=q.device, dtype=torch.float32)
        l = torch.empty(H, n_splits, device=q.device, dtype=torch.float32)
        acc = torch.empty(H, n_splits, D, device=q.device, dtype=torch.float32)
        out = torch.empty(H, D, device=q.device, dtype=torch.float32)
    else:
        m, l, acc, out = scratch
    _flash_decode_splitk_kernel[(H, n_splits)](
        q.contiguous(), k_buf, v_buf, key_pos, m, l, acc, idx, scale,
        MAXLEN=MAXLEN, NKV=n_kv, REP=rep, D=D, BLOCK_N=block_n,
        TILES_PER_SPLIT=tiles_per_split, NSPLITS=n_splits,
    )
    _flash_combine_kernel[(H,)](m, l, acc, out, D=D, NSPLITS=n_splits)
    return out
