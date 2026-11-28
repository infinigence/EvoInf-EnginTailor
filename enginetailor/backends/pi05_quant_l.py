"""L-stage W8A8 (INT8 activation+weight) SmoothQuant for π₀.₅ (Pi05) on Orin sm_87.

VERDICT: see runs/pi05-enginetailor-orin-l-w8a8/RESULT.md. Env-gated ``ENGINETAILOR_PI05_QUANT_L``
(**default OFF** — kill-switch ``=off`` restores the pre-lever bf16 L byte-for-
byte). Clean-room owner lever — mechanism inspiration only, self-implemented in
enginetailor style. This is the **razor** lever: L feeds all 10 denoise steps, so the
2e-2 quant-ON faithfulness bar (``ENGINETAILOR_PI05_QUANT_RELERR_BAR``) is the gate.

Why W8A8 (not weight-only) for the L GEMMs
------------------------------------------
The first real nsys timeline (cold-200 #6) proved the L-prefill (Gemma-2B) GEMMs
are **compute-bound** at the sm_87 bf16 ceiling (~54 % of GPU-busy). Unlike the
A-stage (HBM weight-reload bound → weight-only int8 won, ``pi05_quant_a``), a
weight byte-cut does NOT cut L *compute*. To cut L compute you must run the GEMM
on the **Ampere INT8 tensor cores**, which needs BOTH operands int8 (W8A8, int32
accumulate). Ampere sm_87 has INT8 TC (no FP8 TC), and ``torch._int_mm`` is
``CUBLAS_STATUS_NOT_SUPPORTED`` on this Orin cuBLASLt build, so the only INT8-TC
route is a **self-written Triton** ``tl.dot(..., out_dtype=tl.int32)`` GEMM with
a fused dequant epilogue (no naive ``_int_mm``).

The razor + SmoothQuant recovery (microbench, real M=968 L shapes)
-----------------------------------------------------------------
Naive per-token W8A8 blows the 2e-2 bar on exactly the net-positive roles
(gate 9.2e-2, up 9.0e-2, down 3.6e-2). The error is **all in the activation**
(weight-only int8 floor is <1e-2); Gemma hidden states have large per-channel
outliers that crush per-token int8 resolution. **SmoothQuant** (alpha=0.5)
migrates the activation outliers into the weight via a per-input-channel scale
``s`` (``x' = x/s``, ``W' = W*s``; ``x'@W'.T == x@W.T`` in full precision),
folded into the preceding norm so gate & up (shared input) use ONE ``s`` and ONE
act-quant. That recovers per-GEMM relerr to gate<=1.6e-2 / up<=1.5e-2 /
down<=1.1e-2 across layers, and the fused path is net-positive:

    role   bf16_ms  int8_full_ms  speedup  relerr   (M=968, layer-0, fused)
    gate    2.07      1.78         1.17x    1.15e-2
    up      2.08      1.77         1.17x    4.6e-3
    down    2.89*     2.32         1.25x    6.1e-3   (*vs tip custom-bf16 down)

Selective mask: only ``gate``/``up``/``down`` (the compute-bound MLP GEMMs) are
quantized. q/o are net-neutral (small-K, cuBLAS already ~peak) and k/v (N=256)
are int8-overhead-negative, exactly as the A-stage k/v/o finding — left bf16.

Composition / graph
-------------------
The 18 Gemma-2B ``mlp`` modules are swapped for ``_QuantMLP`` (stable identity,
cached on the layer) for the duration of ``forward_candidate``, so they trace
inside the ``STAGES=LA`` inductor compile of the L-prefix (same seam as
``pi05_bf16_ops.swap_l_down_proj``) and are restored in ``finally`` — the frozen
oracle ``forward`` and the kill-switch path stay byte-for-byte intact. The two
Triton kernels are ``torch.library.custom_op``s (opaque-but-traceable nodes).
Pre-quantised int8 weights + fp32 scales + smoothing recips live as fixed-address
buffers the compiled graph re-reads across calls. ``quant_l_mode()`` joins the
``Pi05Compiled`` signature so toggling the lever rebuilds the compiled L-prefix.

Calibration
-----------
SmoothQuant needs per-input-channel activation maxima. These are gathered ONCE
per session by ``ensure_l_quant_calibrated`` — a single eager L-prefix on the
first candidate forward with pre-hooks on ``mlp`` (gate/up shared input) and
``down_proj`` (the SwiGLU product). The scales + quantised weights are then cached
on each MLP; subsequent calls reuse them. Non-CUDA / non-bf16 / kill-switch OFF
fall through to the original bf16 ``mlp`` (reference math); this module never
edits the oracle.

Env gate
--------
``ENGINETAILOR_PI05_QUANT_L`` (default ``off``):
  * ``off`` / ``0`` / unset — disabled; bf16 L path byte-identical to the tip.
  * ``on`` / ``1`` / ``mlp`` — the default win set (gate, up, down).
  * a comma list — explicit subset of {gate, up, down}.
``ENGINETAILOR_PI05_QUANT_L_LAYERS`` (default ``skip2``) — selective-layer razor recovery
(skip the 2 depth-extreme layers each end). ``all`` quantizes every layer.
``ENGINETAILOR_PI05_QUANT_L_ALPHA`` (default ``0.5``) — the SmoothQuant migration strength.
``ENGINETAILOR_PI05_QUANT_RELERR_BAR`` (default ``2e-2``, shared with the A-quant) — the
documented quant-ON faithfulness bar for RESULT reporting.

Measured (cold-200 #8, RESULT.md): VERDICT **ENABLE, default-OFF**. Every masked
config is net-positive (−33 to −54 ms / −11 to −18 % e2e); the recommended opt-in
``on`` (gate,up,down + skip2) is **e2e 304.4 → 260.8 ms (−44 ms / −14.5 %)** at
action relerr **1.37e-2 ≤ the 2e-2 owner bar**. NO quant-ON config reaches the
STOCK gate's hardcoded 8e-3 (best gate,up = 1.07e-2), so the lever cannot flip
default-ON without a tip gate regression — it ships env-gated OFF. The default
(OFF) path passes ``enginetailor.models.pi05.gate`` byte-identical (3.906e-3).

Rung C (cold-200 #11, role subsets — this branch): STILL STOP for the WIN. Two
walls now close the 8e-3 box for EVERY role subset: (1) the CURRENT tip already
sits at **7.812e-3** (A-quant int8 is now default-ON, vs #8's bf16-A ≈3.9e-3) —
<0.19e-3 of headroom under the un-loosened 8e-3 gate; (2) ``down`` is the razor
(down-only 2.5–3.7e-2) yet carries only −8…−11 ms, while the speed-carrying wide-N
``gate/up`` floor at 0.98–1.56e-2. The frontier (compile-ON paired A/B): the
down-free ``gate,up`` α0.6 skip2 = **9.766e-3 (one bf16 bucket over 8e-3), −25.7 ms
/ −8.5 %** is the best fast cell and the ONLY subset still ≤2e-2 at the current tip
(the #8 full set now overshoots → 2.539e-2); reducing layers is non-monotonic
(skip6 1.172e-2 > skip2 9.766e-3). This module now quantizes ``gate``/``up``
INDEPENDENTLY (Rung C ``up,down``/``gate,down`` were previously aliased to the full
set by the shared-scale path). Reopens if the gate relaxes to 2e-2 (``gate,up``
α0.6 is then the down-free default-ON WIN) or the tip baseline drops below 7.8e-3."""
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


_MLP_ROLES = ("gate", "up", "down")


# ------------------------------------------------------------------ env gate -- #
def quant_l_mode() -> str:
    """``ENGINETAILOR_PI05_QUANT_L`` lowercased+stripped. Default ``off`` (kill switch)."""
    return os.environ.get("ENGINETAILOR_PI05_QUANT_L", "off").strip().lower()


def quant_l_roles() -> frozenset[str]:
    """Parse the mode → role set drawn from {gate, up, down}. ``off`` ⇒ ∅."""
    raw = quant_l_mode()
    if raw in ("", "0", "off", "false", "no"):
        return frozenset()
    if raw in ("1", "on", "true", "yes", "mlp", "all"):
        return frozenset(_MLP_ROLES)
    out = set()
    for p in (q.strip() for q in raw.split(",")):
        if p in _MLP_ROLES:
            out.add(p)
        elif p:
            raise ValueError(f"ENGINETAILOR_PI05_QUANT_L unknown role {p!r}")
    return frozenset(out)


def quant_l_enabled() -> bool:
    return bool(quant_l_roles()) and _HAVE_TRITON and torch.cuda.is_available()


def quant_l_alpha() -> float:
    try:
        return float(os.environ.get("ENGINETAILOR_PI05_QUANT_L_ALPHA", "0.5"))
    except ValueError:
        return 0.5


def quant_l_layer_mask(num_layers: int) -> frozenset[int]:
    """Which L layer indices to quantize (selective-layer razor recovery).

    ``ENGINETAILOR_PI05_QUANT_L_LAYERS`` (default ``skip2`` — the recommended faithful
    opt-in: quantizing every layer is −54 ms but e2e relerr 2.54e-2 is OVER the
    2e-2 owner quant-ON bar; skipping the 2 depth-extreme layers each end brings
    gate,up,down back to 1.37e-2 ≤ 2e-2 at −44 ms):
      * ``all`` — every layer (max speed; OVER the owner bar for gate,up,down —
        exploration only).
      * ``skipN`` — skip the first N and last N layers (the depth-extreme layers
        whose composed activation-quant error tends to dominate the razor).
      * an explicit comma list of indices — quantize exactly those.
    """
    raw = os.environ.get("ENGINETAILOR_PI05_QUANT_L_LAYERS", "skip2").strip().lower()
    if raw in ("", "all"):
        return frozenset(range(num_layers))
    if raw.startswith("skip"):
        try:
            n = int(raw[4:])
        except ValueError:
            n = 0
        return frozenset(range(n, max(n, num_layers - n)))
    out = set()
    for p in (q.strip() for q in raw.split(",")):
        if p.isdigit():
            i = int(p)
            if 0 <= i < num_layers:
                out.add(i)
    return frozenset(out)


def quant_relerr_bar() -> float:
    try:
        return float(os.environ.get("ENGINETAILOR_PI05_QUANT_RELERR_BAR", "2e-2"))
    except ValueError:
        return 2e-2


# ----------------------------------------------------------- Triton kernels --- #
if _HAVE_TRITON:
    @triton.jit
    def _actquant_kernel(x_ptr, sm_ptr, xq_ptr, sa_ptr, M, K,
                         sxm, sxk, BK: tl.constexpr):
        """Fused per-token symmetric int8 activation quant with the SmoothQuant
        per-input-channel pre-scale ``1/s`` folded in (2-pass row reduction):

            x'  = x * (1/s)                         (migrate outliers → weight)
            s_a = max_k|x'| / 127                   (per-token scale)
            x_q = round(x' / s_a) ∈ [-127,127]      (int8)
        """
        row = tl.program_id(0)
        amax = 0.0
        for k in range(0, tl.cdiv(K, BK)):
            cols = k * BK + tl.arange(0, BK)
            m = cols < K
            xv = tl.load(x_ptr + row * sxm + cols * sxk, mask=m, other=0.0).to(tl.float32)
            sm = tl.load(sm_ptr + cols, mask=m, other=1.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(xv * sm)))
        sa = amax / 127.0
        sa = tl.where(sa > 0, sa, 1e-12)
        tl.store(sa_ptr + row, sa)
        for k in range(0, tl.cdiv(K, BK)):
            cols = k * BK + tl.arange(0, BK)
            m = cols < K
            xv = tl.load(x_ptr + row * sxm + cols * sxk, mask=m, other=0.0).to(tl.float32)
            sm = tl.load(sm_ptr + cols, mask=m, other=1.0).to(tl.float32)
            xq = tl.extra.cuda.libdevice.round((xv * sm) / sa)
            xq = tl.minimum(tl.maximum(xq, -127.0), 127.0)
            tl.store(xq_ptr + row * K + cols, xq.to(tl.int8), mask=m)

    @triton.jit
    def _w8a8_kernel(a_ptr, w_ptr, sa_ptr, sw_ptr, c_ptr, M, N, K,
                     sam, sak, swn, swk, scm, scn,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GM: tl.constexpr):
        """C[M,N] = (A_q[M,K] @ W_q[N,K].T).int32 * s_a[M] * s_w[N].

        int8 × int8 → int32 accumulate on the Ampere INT8 tensor cores
        (``tl.dot(out_dtype=tl.int32)`` → mma.m16n8k32.s8). The per-token act
        scale and per-out-channel weight scale are folded in the fp32 epilogue
        (fused dequant — no re-materialised bf16 weight, no naive _int_mm)."""
        pid = tl.program_id(0)
        n_m = tl.cdiv(M, BM)
        n_n = tl.cdiv(N, BN)
        n_in_group = GM * n_n
        gid = pid // n_in_group
        first_m = gid * GM
        gsize = min(n_m - first_m, GM)
        pid_m = first_m + (pid % gsize)
        pid_n = (pid % n_in_group) // gsize
        offm = (pid_m * BM + tl.arange(0, BM)) % M
        offn = (pid_n * BN + tl.arange(0, BN)) % N
        offk = tl.arange(0, BK)
        a_ptrs = a_ptr + offm[:, None] * sam + offk[None, :] * sak
        w_ptrs = w_ptr + offn[:, None] * swn + offk[None, :] * swk
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, tl.cdiv(K, BK)):
            kmask = offk[None, :] < K - k * BK
            a = tl.load(a_ptrs, mask=kmask, other=0)
            w = tl.load(w_ptrs, mask=kmask, other=0)
            acc += tl.dot(a, w.T, out_dtype=tl.int32)
            a_ptrs += BK * sak
            w_ptrs += BK * swk
        sa = tl.load(sa_ptr + offm).to(tl.float32)
        sw = tl.load(sw_ptr + offn).to(tl.float32)
        out = acc.to(tl.float32) * sa[:, None] * sw[None, :]
        cm = pid_m * BM + tl.arange(0, BM)
        cn = pid_n * BN + tl.arange(0, BN)
        c_ptrs = c_ptr + cm[:, None] * scm + cn[None, :] * scn
        tl.store(c_ptrs, out.to(c_ptr.dtype.element_ty),
                 mask=(cm[:, None] < M) & (cn[None, :] < N))


# Fixed launch configs (capture/replay-safe; no runtime autotune). Wide-N GEMMs
# (gate/up, N=16384) and square (nothing here); large-K narrow-N (down, N=2048,
# K=16384) like BK128. Picked by the fused microbench on the real M=968 shapes.
_CFG_WIDE_N = dict(BM=128, BN=128, BK=64, GM=8, num_warps=8, num_stages=3)
_CFG_DEEP_K = dict(BM=64, BN=128, BK=128, GM=8, num_warps=4, num_stages=3)
_CFG_FALLBACK = dict(BM=64, BN=64, BK=64, GM=1, num_warps=4, num_stages=2)


def _pick_cfg(N: int, K: int) -> dict:
    return _CFG_DEEP_K if K >= 8192 else _CFG_WIDE_N


def _launch_actquant(x2d, smooth_recip):
    M, K = x2d.shape
    xq = torch.empty((M, K), device=x2d.device, dtype=torch.int8)
    sa = torch.empty((M,), device=x2d.device, dtype=torch.float32)
    BK = 1024 if K >= 1024 else triton.next_power_of_2(K)
    _actquant_kernel[(M,)](x2d, smooth_recip, xq, sa, M, K,
                           x2d.stride(0), x2d.stride(1), BK=BK, num_warps=8)
    return xq, sa


def _launch_w8a8(a_q, w_q, s_a, s_w, cfg):
    M, K = a_q.shape
    N = w_q.shape[0]
    c = torch.empty((M, N), device=a_q.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, cfg["BM"]) * triton.cdiv(N, cfg["BN"]),)
    _w8a8_kernel[grid](a_q, w_q, s_a, s_w, c, M, N, K,
                       a_q.stride(0), a_q.stride(1), w_q.stride(0), w_q.stride(1),
                       c.stride(0), c.stride(1),
                       BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], GM=cfg["GM"],
                       num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return c


# --------------------------------------------------- torch.library custom ops - #
@torch.library.custom_op("enginetailor_pi05::smooth_actquant", mutates_args=())
def smooth_actquant(x: torch.Tensor, smooth_recip: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-token int8 act-quant + SmoothQuant pre-scale. x (M,K) bf16 ->
    (xq (M,K) int8, sa (M,) fp32). Falls back to a torch reference off the fast
    path (non-CUDA/non-bf16/triton absent) so the graph never regresses."""
    x2d = x if x.stride(-1) == 1 else x.contiguous()
    if (not x.is_cuda) or x.dtype != torch.bfloat16 or not _HAVE_TRITON:
        xf = (x2d.float() * smooth_recip)
        sa = xf.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
        xq = torch.clamp(torch.round(xf / sa[:, None]), -127, 127).to(torch.int8)
        return xq.contiguous(), sa.contiguous()
    try:
        return _launch_actquant(x2d, smooth_recip)
    except Exception:
        xf = (x2d.float() * smooth_recip)
        sa = xf.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
        xq = torch.clamp(torch.round(xf / sa[:, None]), -127, 127).to(torch.int8)
        return xq.contiguous(), sa.contiguous()


@smooth_actquant.register_fake
def _(x, smooth_recip):
    M = x.reshape(-1, x.shape[-1]).shape[0]
    return (x.new_empty((M, x.shape[-1]), dtype=torch.int8),
            x.new_empty((M,), dtype=torch.float32))


@torch.library.custom_op("enginetailor_pi05::w8a8_linear", mutates_args=())
def w8a8_linear(x_q: torch.Tensor, w_q: torch.Tensor,
                s_a: torch.Tensor, s_w: torch.Tensor) -> torch.Tensor:
    """int8 W8A8 GEMM: (x_q @ w_q.T).int32 dequantised by s_a[:,None]*s_w[None,:]
    -> bf16 (M,N). Config ladder → cuBLAS-dequant fallback (never regresses)."""
    cfg = _pick_cfg(w_q.shape[0], w_q.shape[1])
    if _HAVE_TRITON and x_q.is_cuda:
        try:
            return _launch_w8a8(x_q, w_q, s_a, s_w, cfg)
        except Exception:
            try:
                return _launch_w8a8(x_q, w_q, s_a, s_w, _CFG_FALLBACK)
            except Exception:
                pass
    w = (w_q.float() * s_w[:, None])
    out = (x_q.float() @ w.T) * s_a[:, None]
    return out.to(torch.bfloat16)


@w8a8_linear.register_fake
def _(x_q, w_q, s_a, s_w):
    return x_q.new_empty((x_q.shape[0], w_q.shape[0]), dtype=torch.bfloat16)


# ---------------------------------------------------------------- quantiser --- #
def _quant_w_perchan(w_smoothed: torch.Tensor):
    """Symmetric per-output-channel int8 quant of the SmoothQuant-scaled weight.
    Returns (w_q (N,K) int8, scale (N,) fp32)."""
    wf = w_smoothed.detach().float()
    s = wf.abs().amax(dim=1).clamp_min(1e-12) / 127.0
    wq = torch.clamp(torch.round(wf / s[:, None]), -127, 127).to(torch.int8)
    return wq.contiguous(), s.contiguous()


def _smooth_scale(act_amax: torch.Tensor, w_amax: torch.Tensor, alpha: float):
    """SmoothQuant per-input-channel scale s (K,): x'=x/s, W'=W*s (exact)."""
    aj = act_amax.float().clamp_min(1e-8)
    wj = w_amax.float().clamp_min(1e-8)
    return (aj.pow(alpha) / wj.pow(1.0 - alpha)).clamp_min(1e-6)


# --------------------------------------------------------- _QuantMLP wrapper -- #
class _QuantMLP(nn.Module):
    """Drop-in for a frozen Gemma ``GemmaMLP`` (gate/up/down, no bias). Holds the
    pre-quantised SmoothQuant weights + smoothing recips as fixed-address buffers
    and forwards through the fused int8 W8A8 path. When BOTH gate & up are
    quantized (shared input) they use ONE smoothing scale and ONE act-quant (the
    shared-scale win); a Rung-C role subset that quantizes only ONE of gate/up
    runs that role int8 and the sibling as a bf16 ``F.linear`` on the original
    input. Falls back to the original bf16 ``mlp`` off the fast path (kill switch /
    non-CUDA / a role that is not quantised)."""

    def __init__(self, orig_mlp: nn.Module, roles: frozenset[str],
                 mlp_in_amax: torch.Tensor, down_in_amax: torch.Tensor,
                 alpha: float):
        super().__init__()
        self._orig = orig_mlp
        self.roles = roles
        self._act = orig_mlp.act_fn  # PytorchGELUTanh (gelu_pytorch_tanh)
        Wg = orig_mlp.gate_proj.weight
        Wu = orig_mlp.up_proj.weight
        Wd = orig_mlp.down_proj.weight
        self._wgate = Wg  # keep refs so the kill-switch restores exact modules
        self._wup = Wu
        self._wdown = Wd
        # Rung C role subsets: gate and up may be quantized INDEPENDENTLY. When
        # BOTH are quantized (the #8 win set) they share ONE SmoothQuant scale +
        # ONE act-quant of the shared input (the shared-scale fast path). A subset
        # that quantizes only ONE of them (C3a up,down / C3b gate,down) smooths
        # against that role's weight alone and leaves the sibling a bf16 F.linear
        # on the ORIGINAL input — SmoothQuant is exact per role, so the
        # un-quantized sibling is byte-untouched.
        self._quant_gate = "gate" in roles
        self._quant_up = "up" in roles
        self._quant_gu_both = self._quant_gate and self._quant_up
        self._quant_gu = self._quant_gate or self._quant_up  # any of gate/up
        self._quant_down = "down" in roles

        if self._quant_gu:
            # SmoothQuant scale for the (shared) gate/up input, folded into the
            # norm: balance the activation outliers against the quantized role(s)'
            # per-input-channel weight max.
            if self._quant_gu_both:
                w_amax_gu = torch.maximum(Wg.detach().float().abs().amax(0),
                                          Wu.detach().float().abs().amax(0))
            elif self._quant_gate:
                w_amax_gu = Wg.detach().float().abs().amax(0)
            else:  # up only
                w_amax_gu = Wu.detach().float().abs().amax(0)
            s_gu = _smooth_scale(mlp_in_amax, w_amax_gu, alpha)
            self.register_buffer("recip_gu", (1.0 / s_gu).to(torch.float32).contiguous(),
                                 persistent=False)
            if self._quant_gate:
                wqg, swg = _quant_w_perchan(Wg.detach().float() * s_gu[None, :])
                self.register_buffer("wqg", wqg, persistent=False)
                self.register_buffer("swg", swg, persistent=False)
            if self._quant_up:
                wqu, swu = _quant_w_perchan(Wu.detach().float() * s_gu[None, :])
                self.register_buffer("wqu", wqu, persistent=False)
                self.register_buffer("swu", swu, persistent=False)
        if self._quant_down:
            w_amax_d = Wd.detach().float().abs().amax(0)
            s_d = _smooth_scale(down_in_amax, w_amax_d, alpha)
            self.register_buffer("recip_d", (1.0 / s_d).to(torch.float32).contiguous(),
                                 persistent=False)
            wqd, swd = _quant_w_perchan(Wd.detach().float() * s_d[None, :])
            self.register_buffer("wqd", wqd, persistent=False)
            self.register_buffer("swd", swd, persistent=False)

    def _gate_up(self, x2d):
        if self._quant_gu:
            xq, sa = smooth_actquant(x2d, self.recip_gu)
            g = (w8a8_linear(xq, self.wqg, sa, self.swg) if self._quant_gate
                 else F.linear(x2d, self._wgate))
            u = (w8a8_linear(xq, self.wqu, sa, self.swu) if self._quant_up
                 else F.linear(x2d, self._wup))
            return g, u
        return F.linear(x2d, self._wgate), F.linear(x2d, self._wup)

    def forward(self, x):
        if (not x.is_cuda) or x.dtype != torch.bfloat16 or not _HAVE_TRITON:
            return self._orig(x)
        out_shape = x.shape
        x2d = x.reshape(-1, x.shape[-1])
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        g, u = self._gate_up(x2d)
        h = self._act(g) * u
        if self._quant_down:
            xqd, sad = smooth_actquant(h, self.recip_d)
            o = w8a8_linear(xqd, self.wqd, sad, self.swd)
        else:
            # NOT quantizing down: replicate the tip default (ENGINETAILOR_PI05_CUSTOM_OPS=
            # down → the custom Triton fp32-accum down, 2.75× cuBLAS). Swapping the
            # whole mlp bypasses swap_l_down_proj, so we must call it here or the
            # non-quant-down path REGRESSES to slow cuBLAS F.linear.
            from .pi05_bf16_ops import down_linear as _tip_down, custom_ops_mode
            if custom_ops_mode() == "down":
                o = _tip_down(h, self._wdown)
            else:
                o = F.linear(h, self._wdown)
        return o.reshape(*out_shape[:-1], o.shape[-1])


# ------------------------------------------------------- calibration + swap --- #
def _l_layers(net):
    return net.paligemma_with_expert.paligemma.language_model.layers


def ensure_l_quant_calibrated(net, prefix_embs, prefix_mask_4d, prefix_position_ids,
                              prefix_len, device):
    """Gather per-input-channel activation maxima ONCE per session (an eager
    L-prefix on a throwaway KV, with pre-hooks on each ``mlp`` and ``down_proj``),
    then build + cache a ``_QuantMLP`` on every layer. No-op if already done for
    this (roles, alpha) signature."""
    roles = quant_l_roles()
    if not roles:
        return
    alpha = quant_l_alpha()
    layers = _l_layers(net)
    layer_mask = quant_l_layer_mask(len(layers))
    sig = (frozenset(roles), round(alpha, 4), int(prefix_len), layer_mask)
    if getattr(net, "_l_quant_calib_sig", None) == sig:
        return

    mlp_in = {}   # layer idx -> per-channel amax of the mlp input (gate/up shared)
    down_in = {}  # layer idx -> per-channel amax of the down_proj input (SwiGLU)
    hooks = []
    for i, layer in enumerate(layers):
        def mk_mlp(idx):
            def h(m, args):
                a = args[0].detach().reshape(-1, args[0].shape[-1])
                v = a.float().abs().amax(0)
                mlp_in[idx] = torch.maximum(mlp_in[idx], v) if idx in mlp_in else v
            return h

        def mk_down(idx):
            def h(m, args):
                a = args[0].detach().reshape(-1, args[0].shape[-1])
                v = a.float().abs().amax(0)
                down_in[idx] = torch.maximum(down_in[idx], v) if idx in down_in else v
            return h
        # hook the ORIGINAL modules (calibration runs before the swap)
        orig_mlp = getattr(layer, "_enginetailor_quant_l_orig", layer.mlp)
        hooks.append(orig_mlp.register_forward_pre_hook(mk_mlp(i)))
        hooks.append(orig_mlp.down_proj.register_forward_pre_hook(mk_down(i)))

    from ..models.pi05.model import _KVBuffer, _get_gemma_config
    expert_cfg = _get_gemma_config(net.action_expert_variant)
    tmp_kv = _KVBuffer(num_layers=expert_cfg.depth, num_kv_heads=expert_cfg.num_kv_heads,
                       head_dim=expert_cfg.head_dim, max_seq_len=prefix_len,
                       device=device, dtype=net._torch_dtype)
    with torch.inference_mode():
        net.run_language_model_prefix(prefix_embs, prefix_mask_4d,
                                      prefix_position_ids, tmp_kv)
    for hk in hooks:
        hk.remove()

    for i, layer in enumerate(layers):
        orig_mlp = getattr(layer, "_enginetailor_quant_l_orig", layer.mlp)
        layer._enginetailor_quant_l_orig = orig_mlp
        if i in layer_mask:
            wrap = _QuantMLP(orig_mlp, roles, mlp_in[i], down_in[i], alpha)
            layer._enginetailor_quant_l_wrap = wrap.to(device)
        else:  # selective-layer mask: this layer stays bf16 (no wrap → no swap)
            layer._enginetailor_quant_l_wrap = None
    net._l_quant_calib_sig = sig


@contextlib.contextmanager
def install_quant_l(net):
    """Swap the 18 Gemma-2B ``mlp`` modules for their cached ``_QuantMLP`` for the
    block, restore the frozen originals in ``finally``. No-op when the lever is
    off / not calibrated. The wrapper has a stable identity (cached on the layer),
    so re-entry across calls does NOT retrigger a torch.compile recompile."""
    if not quant_l_enabled():
        yield
        return
    saved = []
    try:
        for layer in _l_layers(net):
            wrap = getattr(layer, "_enginetailor_quant_l_wrap", None)
            if wrap is None or isinstance(layer.mlp, _QuantMLP):
                continue
            saved.append((layer, layer.mlp))
            layer._enginetailor_quant_l_orig = layer.mlp
            layer.mlp = wrap
        yield
    finally:
        for layer, orig in saved:
            layer.mlp = orig
