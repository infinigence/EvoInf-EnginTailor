"""Fused GDN recurrent decode step (Triton) — graph-only fast path.

The oracle decode recurrence (`torch_recurrent_gated_delta_rule`, T==1) steps a
per-head SSM state `S: (Dk, Dv)` with a handful of tiny elementwise/reduction
ops. On this box those launch as ~5 kernels *per GDN layer per token* (18 GDN
layers) — pure launch/overhead, ~1 ms/token that the memory roofline does not
explain. This kernel collapses one head's whole state step into a single
program, so the entire per-token GDN recurrence is one launch.

Math per head (matches the oracle rule exactly, all in fp32):

    S   = S * exp(g)                      # g scalar/head
    kv  = sum_dk S[dk,dv] * k[dk]         # over Dk  -> (Dv,)
    d   = (v[dv] - kv) * beta             # beta scalar/head
    S  += k[dk] * d[dv]                   # outer add
    out = sum_dk S[dk,dv] * q[dk]         # over Dk  -> (Dv,)

Precision-sensitive prep (l2norm of q/k in the input dtype, fp32 scale, g.exp())
stays in torch so this path is byte-comparable with the oracle where it matters;
only the reducible sequential state math is fused. State `S` is updated IN PLACE
(it IS `cache.recurrent[layer]`), so one replay = one token advance, identical to
the oracle's `cache.recurrent[layer].copy_(last)`.

Graph-capturable: plain `@triton.jit` (no autotune host callbacks), fixed shapes,
no host sync. Compilation happens during GraphDecoder warmup, before capture.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # keep CPU smoke import-clean
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _gdn_recurrent_step_kernel(
        S_ptr,  # (H, DK, DV) fp32, updated in place
        q_ptr,  # (H, DK) fp32 (already l2-normed and scaled)
        k_ptr,  # (H, DK) fp32 (already l2-normed)
        v_ptr,  # (H, DV) fp32
        gexp_ptr,  # (H,) fp32, = exp(g)
        beta_ptr,  # (H,) fp32
        out_ptr,  # (H, DV) fp32
        DK: tl.constexpr,
        DV: tl.constexpr,
    ):
        # One program owns output column (h, dv) and state column S[h, :, dv].
        pid = tl.program_id(0)
        h = pid // DV
        dv = pid % DV

        dk = tl.arange(0, DK)
        s_off = h * DK * DV + dk * DV + dv  # S[h, dk, dv], strided by DV
        vk_off = h * DK + dk

        Scol = tl.load(S_ptr + s_off)  # (DK,)
        k = tl.load(k_ptr + vk_off)
        q = tl.load(q_ptr + vk_off)
        v = tl.load(v_ptr + h * DV + dv)  # scalar
        g = tl.load(gexp_ptr + h)  # scalar
        beta = tl.load(beta_ptr + h)  # scalar

        Sg = Scol * g
        kv = tl.sum(Sg * k)  # scalar reduction over DK
        delta = (v - kv) * beta  # scalar
        Snew = Sg + k * delta  # (DK,)
        out = tl.sum(Snew * q)  # scalar

        tl.store(S_ptr + s_off, Snew)
        tl.store(out_ptr + h * DV + dv, out)


    @triton.jit
    def _rmsnorm_gated_kernel(
        x_ptr,  # (H, D) fp32
        w_ptr,  # (D,)
        g_ptr,  # (H, D) gate, fp32
        out_ptr,  # (H, D) output dtype handled by caller (fp32 here)
        eps,
        D: tl.constexpr,
    ):
        # One program per row (head): RMSNorm over D, scale by weight, gate by
        # silu(gate). Matches `rmsnorm_gated` (fp32 math).
        row = tl.program_id(0)
        cols = tl.arange(0, D)
        off = row * D + cols
        x = tl.load(x_ptr + off)
        ms = tl.sum(x * x) / D
        xn = x * tl.rsqrt(ms + eps)
        wv = tl.load(w_ptr + cols)
        gt = tl.load(g_ptr + off)
        silu = gt * tl.sigmoid(gt)
        tl.store(out_ptr + off, xn * wv * silu)


def _l2norm(x, eps=1e-6):
    inv = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)
    return x * inv


def fused_rmsnorm_gated(x, weight, gate, eps):
    """Gated RMSNorm, fused: (rmsnorm(x) * weight) * silu(gate). Matches
    `model_qwen35.rmsnorm_gated` (fp32 math, eps hardcoded 1e-6 == self.eps).
    x/gate: (H, D); weight: (D,). Returns (H, D) in x's original dtype."""
    H, D = x.shape
    dtype = x.dtype
    xf = x.float().contiguous()
    gf = gate.float().contiguous()
    wf = weight.float().contiguous()
    out = torch.empty(H, D, device=x.device, dtype=torch.float32)
    _rmsnorm_gated_kernel[(H,)](xf, wf, gf, out, eps, D=D)
    return out.to(dtype)


def fused_gdn_recurrent_step(state, query, key, value, g, beta):
    """One-token GDN recurrence, fused. Matches `torch_recurrent_gated_delta_rule`
    with `use_qk_l2norm_in_kernel=True`, T==1.

    state: (1, H, DK, DV) fp32, mutated in place (== cache.recurrent[layer]).
    query/key/value: (1, 1, H, D) in model dtype. g/beta: (1, 1, H).
    Returns core_attn_out (1, 1, H, DV) in the query's original dtype.
    """
    H = state.shape[1]
    DK = state.shape[2]
    DV = state.shape[3]
    dtype = query.dtype
    scale = 1.0 / (DK ** 0.5)

    # l2norm in the input dtype (as the oracle does), then fp32.
    q = _l2norm(query, 1e-6).reshape(H, DK).float() * scale
    k = _l2norm(key, 1e-6).reshape(H, DK).float()
    v = value.reshape(H, DV).float()
    gexp = g.reshape(H).float().exp()
    bet = beta.reshape(H).float()

    out = torch.empty(H, DV, device=state.device, dtype=torch.float32)
    _gdn_recurrent_step_kernel[(H * DV,)](
        state, q, k, v, gexp, bet, out, DK=DK, DV=DV
    )
    return out.reshape(1, 1, H, DV).to(dtype)
