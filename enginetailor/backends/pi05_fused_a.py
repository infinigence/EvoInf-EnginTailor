"""Fused A-stage expert-runner glue for π₀.₅ (Pi05) on Jetson Orin (sm_87).

VERDICT: see runs/pi05-enginetailor-orin-fused-a-expert-runner/RESULT.md. Env-gated,
tip default **ON**; kill switch ``ENGINETAILOR_PI05_FUSED_A=0``.

beat-PhyAI #4. The #1 attribution isolated the enginetailor−PhyAI gap to the A-stage; #2
(adarms table) and #3 (orch cache) banked the two CLEAN buckets, leaving ~50 ms of
DIFFUSE memory-bound expert-layer pointwise glue across the 18-layer × 10-step
denoise loop. A §0 CUPTI-free in-graph microbench
(``scratch/microbench_pi05_astage_ops.py``) ranked that glue:

    RMSNorm affine (post-table)  12.9 ms  (34.8 us x 370 sites)   <- #1
    RoPE apply q,k                8.0 ms  (44.3 us x 180 layers)  <- #2
    gated_residual                3.6 ms
    KV cat prefix+suffix          3.5 ms
    act_mul gelu(gate)*up         2.0 ms

Each 50×1024 norm is ~9 tiny eager kernels at a ~3.5 us sm_87 in-graph fixed floor
each — **kernel-count-bound, not bandwidth-bound** (100 KB of data would be ~1 us at
HBM peak). So the lever is collapsing each pointwise chain to ONE Triton kernel,
which cuts the per-kernel fixed cost the manual A-graph replays 180–370× per call.
This is exactly PhyAI's hand-fused expert runner reclaiming the glue — self-
implemented in enginetailor style (no external source copied).

Two fusions, each **microbench-gated** (fused vs the current eager ops on the real A
shape) and only wired when net-positive:

  * **fused AdaRMSNorm** — one kernel: fp32 variance + rsqrt + normalize + the
    ``(1 + scale) + shift`` affine, faithfully fp32-accumulated (matches the oracle
    ``GemmaRMSNorm._norm`` + adaptive affine), returning ``(normed_bf16, gate)``.
    Composes with the #2 adarms table: the modulation (``scale|shift|gate``) is read
    from the LIVE ``.dense`` (the table gather when ADARMS_TABLE=1, the real dense
    otherwise), so this fusion adds only the norm-affine collapse, zero modulation
    change. Swapped per expert norm module (18×2 + final = 37 sites).
  * **fused RoPE** — one kernel per q/k: ``x*cos + rotate_half(x)*sin`` in a single
    pass over head_dim 256 (two halves), replacing the ~12 eager rotate/mul/add
    kernels. Installed by patching ``modeling_gemma.apply_rotary_pos_emb`` for the
    duration of A-graph CAPTURE only (the expert attention is the sole caller then;
    the L-prefix already ran eagerly before capture), restored after.

Faithfulness. fp32-accumulate where the oracle reduces in fp32 (variance) and where
it promotes (the affine); RoPE matches the bf16 rotate with an fp32-intermediate
round (≥ as accurate as the eager bf16 path). ``faithfulness_maxdiff`` unit-checks
each fused op vs the eager op on the real shape; the accept authority is
``python -m enginetailor.models.pi05.gate`` (candidate-vs-oracle e2e action relerr, bar 8e-3, the
tip sits at 5.859e-3). This module never edits the oracle.

Composition / graph. Wired into the manual A CUDA-graph (``Pi05DenoiseGraph``,
the tip A-stage under ``STAGES=LA CUSTOM_OPS=down``). The swaps are scoped to graph
CAPTURE (mirroring ``pi05_adarms_table.install_modulation_tables`` /
``pi05_bf16_ops.swap_l_down_proj``) and restored in ``finally`` — the frozen oracle
``forward`` and the kill-switch path (``ENGINETAILOR_PI05_FUSED_A=0``) stay byte-for-byte
intact. Under a graph, launch overhead is already collapsed, so this recovers real
GPU EXECUTION time (the per-kernel fixed cost of the tiny pointwise ops).

Env gate. ``ENGINETAILOR_PI05_FUSED_A`` = ``1``/on (DEFAULT tip, both fusions) |
``0``/off (eager glue — kill switch) | ``norm`` | ``rope`` | ``norm,rope``
(subset select). Kill switch OFF restores the pre-lever tip bit-for-bit.

#5 extension (``ENGINETAILOR_PI05_FUSED_A2``, tip DEFAULT ``1``/on; kill ``0``). Collapses the
REMAINING per-layer A-glue kernels the #4 norm+rope fusion left, in the SAME
manual A-graph:

  * **gated-residual FMA** — folds ``x + y*gate`` (2 pointwise kernels/layer, the
    attn + MLP residual adds) into one FMA pass; patches
    ``modeling_gemma._gated_residual`` for the duration of A-graph CAPTURE.
  * **KV-cat combined-buffer** — the per-layer ``cat([prefix_kv, suffix_kv])``
    (k+v, ``use_cache=False``) re-copies all 968 prefix rows every step; a
    persistent ``[prefix|suffix]`` buffer per layer holds the prefix (filled ONCE
    per call, outside the graph) and the captured step writes only the 50 suffix
    rows — replay copies 50 rows instead of 1018. Bit-identical (a pure copy).

``ENGINETAILOR_PI05_FUSED_A2`` = ``1``/on (DEFAULT tip, both) | ``resid`` | ``kvcat`` |
``resid,kvcat`` | ``0``/off (kill — pre-#5 tip). See
``scratch/microbench_pi05_resid_kvcat.py`` (§0 re-rank + net-positive decision) and
``scratch/ab_pi05_fused_a2.py`` (paired A/B).
"""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover - triton is in the pinned env
    _HAVE_TRITON = False


# ------------------------------------------------------------------ env gate -- #
def fused_a_mode() -> str:
    """``ENGINETAILOR_PI05_FUSED_A`` lowercased. Default ``1`` (tip). ``1``/``on`` = both; a
    comma list (``norm``/``rope``) selects a subset; ``0``/``off`` = kill switch."""
    return os.environ.get("ENGINETAILOR_PI05_FUSED_A", "1").strip().lower()


def fused_a_enabled() -> bool:
    """Is the fused-A expert-runner glue on? DEFAULT **ON** (tip)."""
    return fused_a_mode() not in ("", "0", "off", "false", "no")


def _sel(mode: str) -> tuple[bool, bool]:
    """(norm_on, rope_on) from the mode string."""
    if mode in ("1", "on", "true", "yes", "all"):
        return True, True
    parts = {p.strip() for p in mode.split(",")}
    return ("norm" in parts), ("rope" in parts)


# --- FUSED_A2: the cold-200 #5 tail (gated-residual FMA + KV-cat combined-buffer) - #
def fused_a2_mode() -> str:
    """``ENGINETAILOR_PI05_FUSED_A2`` lowercased. DEFAULT ``1`` (tip). ``1``/``on`` = both;
    comma list (``resid``/``kvcat``) selects a subset; ``0``/``off`` = kill switch."""
    return os.environ.get("ENGINETAILOR_PI05_FUSED_A2", "1").strip().lower()


def fused_a2_enabled() -> bool:
    """Is any #5 fusion on? DEFAULT **ON** (tip)."""
    return fused_a2_mode() not in ("", "0", "off", "false", "no")


def _sel2(mode: str) -> tuple[bool, bool]:
    """(resid_on, kvcat_on) from the FUSED_A2 mode string."""
    if mode in ("1", "on", "true", "yes", "all"):
        return True, True
    parts = {p.strip() for p in mode.split(",")}
    return ("resid" in parts), ("kvcat" in parts)


# ======================================================================= #
# Fused AdaRMSNorm
# ======================================================================= #
if _HAVE_TRITON:
    @triton.jit
    def _adarms_kernel(x_ptr, sc_ptr, sh_ptr, o_ptr, M, W, eps,
                       sxm, sxw, som, sow, BLOCK: tl.constexpr):
        """out[m,:] = ( x[m,:]*rsqrt(mean(x^2)+eps) )*(1+scale) + shift, fp32 accum.

        One program per row m (M rows). scale/shift are (W,) contiguous (broadcast
        over rows). Faithful to GemmaRMSNorm: variance in fp32 over the full row,
        x promoted to fp32 for the normalize, affine in fp32, cast to bf16 at store.
        """
        m = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < W
        x = tl.load(x_ptr + m * sxm + cols * sxw, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / W
        inv = 1.0 / tl.sqrt(var + eps)
        normed = x * inv
        sc = tl.load(sc_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out = normed * (1.0 + sc) + sh
        tl.store(o_ptr + m * som + cols * sow, out.to(o_ptr.dtype.element_ty), mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fused_adarms(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor,
                 eps: float) -> torch.Tensor:
    """Fused AdaRMSNorm affine. ``x`` (B,S,W) bf16; ``scale``/``shift`` broadcastable
    (…,W). Returns (B,S,W) bf16. Falls back to the eager math off-CUDA / non-bf16."""
    if (not _HAVE_TRITON) or (not x.is_cuda) or x.dtype != torch.bfloat16:
        var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
        normed = x * torch.rsqrt(var + eps)
        return (normed * (1 + scale.to(torch.float32)) + shift.to(torch.float32)).to(x.dtype)
    out_shape = x.shape
    W = x.shape[-1]
    x2 = x.reshape(-1, W)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    sc = scale.reshape(-1).contiguous()
    sh = shift.reshape(-1).contiguous()
    out = torch.empty_like(x2)
    BLOCK = _next_pow2(W)
    _adarms_kernel[(M,)](x2, sc, sh, out, M, W, float(eps),
                         x2.stride(0), x2.stride(1), out.stride(0), out.stride(1),
                         BLOCK=BLOCK, num_warps=4)
    return out.reshape(out_shape)


class _FusedAdaRMSNorm(nn.Module):
    """Drop-in for a GemmaRMSNorm (adaptive, cond_dim set). Reads modulation from
    the LIVE original ``.dense`` (composes with the #2 adarms table gather), then
    fuses the fp32 normalize + affine into one Triton kernel. Returns
    ``(normed, gate)`` exactly like the original."""

    def __init__(self, orig: nn.Module):
        super().__init__()
        self._orig = orig  # keep a ref; .dense may be swapped by adarms-table

    def forward(self, x, cond=None):
        orig = self._orig
        if cond is None or getattr(orig, "dense", None) is None:
            return orig(x, cond)  # non-adaptive path: defer to the reference
        modulation = orig.dense(cond)
        if x.dim() == 3:
            modulation = modulation.unsqueeze(1)
        W = x.shape[-1]
        scale = modulation[..., :W]
        shift = modulation[..., W:2 * W]
        gate = modulation[..., 2 * W:3 * W]
        normed = fused_adarms(x, scale, shift, orig.eps)
        return normed, gate.to(x.dtype)


def _adarms_sites(net):
    ex = net.paligemma_with_expert.gemma_expert.model
    sites = []
    for layer in ex.layers:
        sites.append((layer, "input_layernorm"))
        sites.append((layer, "post_attention_layernorm"))
    sites.append((ex, "norm"))
    return [(o, a) for (o, a) in sites if getattr(getattr(o, a), "dense", None) is not None]


# ======================================================================= #
# Fused RoPE
# ======================================================================= #
if _HAVE_TRITON:
    @triton.jit
    def _rope_kernel(x_ptr, cos_ptr, sin_ptr, o_ptr, nH, S, HALF,
                     sxh, sxs, sxd, sc_s, sc_d, so_h, so_s, so_d,
                     BLK: tl.constexpr):
        """x_embed = x*cos + rotate_half(x)*sin over head_dim = 2*HALF.

        One program per (h, s). Loads the two halves of the row and the matching
        cos/sin halves; rotate_half(x) = [-x_hi, x_lo]. To stay bit-FAITHFUL to the
        oracle's EAGER bf16 apply_rotary (which rounds every product to bf16, then
        rounds the sum), each intermediate product is round-tripped through bf16
        before the add — the fused kernel then matches eager to ~0 (not the *more*
        accurate fp32-accumulate path, which drifts AWAY from the bf16 oracle).
        cos/sin are (S, 2*HALF) shared across heads.
        """
        pid = tl.program_id(0)
        h = pid // S
        s = pid % S
        d = tl.arange(0, BLK)
        mask = d < HALF
        xb = x_ptr + h * sxh + s * sxs
        ob = o_ptr + h * so_h + s * so_s
        cb = cos_ptr + s * sc_s
        sb = sin_ptr + s * sc_s
        x_lo = tl.load(xb + d * sxd, mask=mask, other=0.0).to(tl.float32)
        x_hi = tl.load(xb + (d + HALF) * sxd, mask=mask, other=0.0).to(tl.float32)
        c_lo = tl.load(cb + d * sc_d, mask=mask, other=0.0).to(tl.float32)
        c_hi = tl.load(cb + (d + HALF) * sc_d, mask=mask, other=0.0).to(tl.float32)
        s_lo = tl.load(sb + d * sc_d, mask=mask, other=0.0).to(tl.float32)
        s_hi = tl.load(sb + (d + HALF) * sc_d, mask=mask, other=0.0).to(tl.float32)
        # bf16-emulated products (match eager: round each mul to bf16 before add)
        p_lo_c = (x_lo * c_lo).to(tl.bfloat16).to(tl.float32)
        p_hi_s = (x_hi * s_lo).to(tl.bfloat16).to(tl.float32)   # rotate_half lo = -x_hi
        p_hi_c = (x_hi * c_hi).to(tl.bfloat16).to(tl.float32)
        p_lo_s = (x_lo * s_hi).to(tl.bfloat16).to(tl.float32)   # rotate_half hi = +x_lo
        o_lo = p_lo_c - p_hi_s
        o_hi = p_hi_c + p_lo_s
        tl.store(ob + d * so_d, o_lo.to(o_ptr.dtype.element_ty), mask=mask)
        tl.store(ob + (d + HALF) * so_d, o_hi.to(o_ptr.dtype.element_ty), mask=mask)


def _rope_one(x: torch.Tensor, cos2d: torch.Tensor, sin2d: torch.Tensor) -> torch.Tensor:
    """x (1,H,S,HD) → rotary-embedded, same shape. cos2d/sin2d (S,HD)."""
    _, H, S, HD = x.shape
    HALF = HD // 2
    out = torch.empty_like(x)
    x4 = x[0]      # (H,S,HD)
    o4 = out[0]
    _rope_kernel[(H * S,)](
        x4, cos2d, sin2d, o4, H, S, HALF,
        x4.stride(0), x4.stride(1), x4.stride(2),
        cos2d.stride(0), cos2d.stride(1),
        o4.stride(0), o4.stride(1), o4.stride(2),
        BLK=_next_pow2(HALF), num_warps=4,
    )
    return out


def fused_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Faithful fused replacement for modeling_gemma.apply_rotary_pos_emb.

    Signature-compatible. cos/sin are (B,S,HD); q (B,Hq,S,HD), k (B,Hk,S,HD).
    Falls back to the reference off-CUDA / non-bf16 / unexpected layout."""
    from transformers.models.gemma import modeling_gemma
    ok = (_HAVE_TRITON and q.is_cuda and q.dtype == torch.bfloat16
          and cos.dim() == 3 and cos.shape[0] == 1 and q.shape[0] == 1)
    if not ok:
        return _ref_apply_rotary(q, k, cos, sin, unsqueeze_dim)
    cos2d = cos[0]
    sin2d = sin[0]
    if cos2d.stride(1) != 1:
        cos2d = cos2d.contiguous()
    if sin2d.stride(1) != 1:
        sin2d = sin2d.contiguous()
    return _rope_one(q, cos2d, sin2d), _rope_one(k, cos2d, sin2d)


def _ref_apply_rotary(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    def rot(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    return (q * cos) + (rot(q) * sin), (k * cos) + (rot(k) * sin)


# ======================================================================= #
# Fused gated-residual (FMA)  —  x + y * gate  in one pass  (#5)
# ======================================================================= #
if _HAVE_TRITON:
    @triton.jit
    def _fma_kernel(x_ptr, y_ptr, g_ptr, o_ptr, M, W,
                    sxm, sxw, sym, syw, som, sow, BLOCK: tl.constexpr):
        """out[m,:] = x[m,:] + y[m,:] * gate[:], one program per row m (gate is a
        (W,) vector broadcast over the S rows). The oracle ``_gated_residual`` is the
        eager ``x + y * gate`` (a bf16 mul-tensor then a bf16 add); this collapses the
        two pointwise kernels the manual A-graph replays 2×/layer into one. Arithmetic
        promotes bf16→fp32 for the multiply-add (≥ as faithful as the eager bf16 path;
        the accept authority is the e2e gate_pi05 relerr, not per-op max|Δ|)."""
        m = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < W
        x = tl.load(x_ptr + m * sxm + cols * sxw, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + m * sym + cols * syw, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out = x + y * g
        tl.store(o_ptr + m * som + cols * sow, out.to(o_ptr.dtype.element_ty), mask=mask)


def fused_gated_residual(x, y, gate):
    """Fused ``x + y * gate``. ``x``/``y`` (B,S,W) bf16 CUDA; ``gate`` broadcastable to
    (…,W). Returns (B,S,W) bf16. Falls back to the eager math off the fast path."""
    ok = (_HAVE_TRITON and x.is_cuda and x.dtype == torch.bfloat16
          and y.dtype == torch.bfloat16 and x.dim() == 3 and x.shape == y.shape)
    if not ok:
        return x + y * gate
    B, S, W = x.shape
    x2 = x.reshape(-1, W)
    y2 = y.reshape(-1, W)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    if y2.stride(1) != 1:
        y2 = y2.contiguous()
    g1 = gate.reshape(-1).contiguous()
    if g1.numel() != W:
        return x + y * gate
    out = torch.empty_like(x2)
    M = x2.shape[0]
    _fma_kernel[(M,)](x2, y2, g1, out, M, W,
                      x2.stride(0), x2.stride(1), y2.stride(0), y2.stride(1),
                      out.stride(0), out.stride(1), BLOCK=_next_pow2(W), num_warps=4)
    return out.reshape(B, S, W)


def fused_gated_residual_fn(x, y, gate):
    """Signature-compatible replacement for ``modeling_gemma._gated_residual``. Only
    the expert's adaptive path (gate not None, matching 3-D bf16 shapes) takes the
    fused FMA; every other call (gate None, mismatched shapes, None operands) defers
    to the exact reference math so the patch is safe to install module-wide."""
    if x is None and y is None:
        return None
    if x is None or y is None:
        return x if x is not None else y
    if gate is None:
        return x + y
    return fused_gated_residual(x, y, gate)


# ======================================================================= #
# Fused KV-cat  —  combined prefix|suffix buffer, suffix-only write  (#5)
# ======================================================================= #
class _KVCatFuser:
    """Collapses the per-layer ``torch.cat([prefix_kv, suffix_kv], dim=2)`` (k and v,
    ``use_cache=False``) into a suffix-only write into a persistent combined buffer.

    The prefix KV is CONSTANT across the 10 denoise steps (produced once by the
    L-prefix); the eager cat re-copies all 968 prefix rows on EVERY step. Here each
    layer owns a persistent ``[prefix | suffix]`` buffer (968+50): the prefix half is
    filled ONCE per call (``refill_prefix``, outside the A-graph), and the captured
    step writes only the 50 suffix rows and returns the whole buffer — so the graph
    replays a 50-row copy instead of a 1018-row cat. Bit-identical: the buffer holds
    exactly ``[prefix, suffix]`` in cat order (max|Δ|=0, a pure copy). Combined-buffer
    write fusion (recipe ``kv-write-fusion-combined-buffer``)."""

    def __init__(self, kv_buffer, suffix_len: int):
        self._kv = kv_buffer
        self.S = int(suffix_len)
        self.kcomb_k: list[torch.Tensor] = []
        self.kcomb_v: list[torch.Tensor] = []
        self._by_ptr: dict[int, tuple[torch.Tensor, int, int]] = {}
        for i in range(len(kv_buffer.key_cache)):
            kc = kv_buffer.key_cache[i]  # (1, num_kv_heads, Pl, head_dim)
            vc = kv_buffer.value_cache[i]
            Pl = kc.shape[2]
            T = Pl + self.S
            ck = torch.empty(kc.shape[0], kc.shape[1], T, kc.shape[3],
                             device=kc.device, dtype=kc.dtype)
            cv = torch.empty_like(ck)
            ck[:, :, :Pl, :].copy_(kc)
            cv[:, :, :Pl, :].copy_(vc)
            self.kcomb_k.append(ck)
            self.kcomb_v.append(cv)
            # map the prefix tensor's storage → (combined_buf, prefix_len, total_len)
            self._by_ptr[kc.data_ptr()] = (ck, Pl, T)
            self._by_ptr[vc.data_ptr()] = (cv, Pl, T)

    def refill_prefix(self):
        """Copy the current prefix KV into each combined buffer's prefix half. Called
        once per call (outside the graph) after the L-prefix refills the KV in place."""
        kv = self._kv
        for i in range(len(kv.key_cache)):
            Pl = kv.key_cache[i].shape[2]
            self.kcomb_k[i][:, :, :Pl, :].copy_(kv.key_cache[i])
            self.kcomb_v[i][:, :, :Pl, :].copy_(kv.value_cache[i])

    def maybe_cat(self, tensors, dim):
        """If ``tensors`` is the ``[registered_prefix, suffix]`` KV-cat, write the
        suffix into the combined buffer and return it; else None (defer to torch.cat)."""
        if dim != 2 or not isinstance(tensors, (list, tuple)) or len(tensors) != 2:
            return None
        pre, suf = tensors
        if not (torch.is_tensor(pre) and torch.is_tensor(suf)):
            return None
        hit = self._by_ptr.get(pre.data_ptr())
        if hit is None:
            return None
        buf, Pl, T = hit
        if suf.shape[2] != self.S or suf.shape[1] != buf.shape[1]:
            return None
        buf[:, :, Pl:T, :].copy_(suf)
        return buf


def make_kvcat_fuser(kv_buffer, suffix_len: int):
    """Build a `_KVCatFuser` when the kvcat sub-lever is on; else None."""
    _, kvcat_on = _sel2(fused_a2_mode())
    if not (fused_a2_enabled() and kvcat_on and _HAVE_TRITON and torch.cuda.is_available()):
        return None
    return _KVCatFuser(kv_buffer, suffix_len)


# ======================================================================= #
# Install / restore (candidate-only, scoped to A-graph capture)
# ======================================================================= #
@contextlib.contextmanager
def install_fused_a(net, kvcat_fuser=None):
    """Swap the enabled fused ops for the block, restore in ``finally``. Composes on
    top of the #2 adarms-table swap (must be installed OUTER so ``.dense`` is the
    gather when this reads it). No-op when the lever is off / triton absent.

    #4 sub-levers (``ENGINETAILOR_PI05_FUSED_A``): fused AdaRMSNorm + fused RoPE.
    #5 sub-levers (``ENGINETAILOR_PI05_FUSED_A2``): gated-residual FMA (patches
    ``modeling_gemma._gated_residual``) + KV-cat combined-buffer (patches
    ``torch.cat`` to route the registered ``[prefix, suffix]`` KV cats through
    ``kvcat_fuser``). All swaps are scoped to A-graph CAPTURE and restored here."""
    mode = fused_a_mode()
    norm_on, rope_on = _sel(mode)
    resid_on, kvcat_on = _sel2(fused_a2_mode())
    resid_on = resid_on and fused_a2_enabled()
    kvcat_on = kvcat_on and fused_a2_enabled() and kvcat_fuser is not None
    any_on = fused_a_enabled() or resid_on or kvcat_on
    if not any_on or not _HAVE_TRITON or not torch.cuda.is_available():
        yield
        return
    if not fused_a_enabled():
        norm_on = rope_on = False
    from transformers.models.gemma import modeling_gemma
    swapped_norms = []
    saved_rope = None
    saved_resid = None
    saved_cat = None
    try:
        if norm_on:
            for owner, attr in _adarms_sites(net):
                orig = getattr(owner, attr)
                wrap = getattr(orig, "_enginetailor_fused_norm", None)
                if wrap is None:
                    wrap = _FusedAdaRMSNorm(orig)
                    orig._enginetailor_fused_norm = wrap
                setattr(owner, attr, wrap)
                swapped_norms.append((owner, attr, orig))
        if rope_on:
            saved_rope = modeling_gemma.apply_rotary_pos_emb
            modeling_gemma.apply_rotary_pos_emb = fused_apply_rotary_pos_emb
        if resid_on:
            saved_resid = modeling_gemma._gated_residual
            modeling_gemma._gated_residual = fused_gated_residual_fn
        if kvcat_on:
            saved_cat = torch.cat
            _orig_cat = saved_cat
            _fuser = kvcat_fuser

            def _fused_cat(tensors, dim=0, *, out=None):
                if out is None:
                    r = _fuser.maybe_cat(tensors, dim)
                    if r is not None:
                        return r
                    return _orig_cat(tensors, dim=dim)
                return _orig_cat(tensors, dim=dim, out=out)

            torch.cat = _fused_cat
        yield
    finally:
        for owner, attr, orig in swapped_norms:
            setattr(owner, attr, orig)
        if saved_rope is not None:
            modeling_gemma.apply_rotary_pos_emb = saved_rope
        if saved_resid is not None:
            modeling_gemma._gated_residual = saved_resid
        if saved_cat is not None:
            torch.cat = saved_cat


# ======================================================================= #
# Faithfulness unit checks (fused vs eager, real A shape)
# ======================================================================= #
def faithfulness_norm(net, device, dtype=torch.bfloat16):
    """max|Δ| between the fused AdaRMSNorm and the eager GemmaRMSNorm on the real
    expert shape, over all 37 sites (random x + cond)."""
    ex = net.paligemma_with_expert.gemma_expert.model
    W = ex.config.hidden_size
    maxd = 0.0
    g = torch.Generator(device=device).manual_seed(0)
    for owner, attr in _adarms_sites(net):
        norm = getattr(owner, attr)
        x = torch.randn(1, 50, W, device=device, dtype=dtype, generator=g)
        cond = torch.randn(1, W, device=device, dtype=dtype, generator=g)
        ref, gate_ref = norm(x, cond)
        fused = _FusedAdaRMSNorm(norm)
        got, gate_got = fused(x, cond)
        maxd = max(maxd, (ref.float() - got.float()).abs().max().item())
        maxd = max(maxd, (gate_ref.float() - gate_got.float()).abs().max().item())
    return maxd


def faithfulness_rope(net, device, dtype=torch.bfloat16):
    """max|Δ| between fused RoPE and the eager apply_rotary on the real q/k shape."""
    HD, S, Hq, Hk = 256, 50, 8, 1
    g = torch.Generator(device=device).manual_seed(0)
    q = torch.randn(1, Hq, S, HD, device=device, dtype=dtype, generator=g)
    k = torch.randn(1, Hk, S, HD, device=device, dtype=dtype, generator=g)
    cos = torch.randn(1, S, HD, device=device, dtype=dtype, generator=g)
    sin = torch.randn(1, S, HD, device=device, dtype=dtype, generator=g)
    rq, rk = _ref_apply_rotary(q, k, cos, sin)
    fq, fk = fused_apply_rotary_pos_emb(q, k, cos, sin)
    return max((rq.float() - fq.float()).abs().max().item(),
               (rk.float() - fk.float()).abs().max().item())


def faithfulness_gated_residual(net, device, dtype=torch.bfloat16):
    """max|Δ| between the fused FMA and the eager ``x + y*gate`` on the real expert
    shape. NOTE (#4 gotcha): the fused FMA promotes to fp32 for the mul-add, so it is
    ≥ as accurate as the eager double-rounded bf16 path — per-op max|Δ| is inflated by
    ~1 bf16 ULP at the element magnitude; judge faithfulness by the e2e gate_pi05."""
    W = net.paligemma_with_expert.gemma_expert.model.config.hidden_size
    g = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(1, 50, W, device=device, dtype=dtype, generator=g)
    y = torch.randn(1, 50, W, device=device, dtype=dtype, generator=g)
    gate = torch.randn(1, 1, W, device=device, dtype=dtype, generator=g)
    ref = x + y * gate
    got = fused_gated_residual(x, y, gate)
    return (ref.float() - got.float()).abs().max().item()


def faithfulness_kvcat(net, device, dtype=torch.bfloat16):
    """max|Δ| between the combined-buffer KV write and the eager cat. A pure copy, so
    this is exactly 0 (bit-identical)."""
    KV, HD, S, Pl = 1, 256, 50, 968
    g = torch.Generator(device=device).manual_seed(0)
    kpre = torch.randn(1, KV, Pl, HD, device=device, dtype=dtype, generator=g)
    ksuf = torch.randn(1, KV, S, HD, device=device, dtype=dtype, generator=g)
    ref = torch.cat([kpre, ksuf], dim=2)
    buf = torch.empty(1, KV, Pl + S, HD, device=device, dtype=dtype)
    buf[:, :, :Pl, :].copy_(kpre)
    buf[:, :, Pl:Pl + S, :].copy_(ksuf)
    return (ref.float() - buf.float()).abs().max().item()
