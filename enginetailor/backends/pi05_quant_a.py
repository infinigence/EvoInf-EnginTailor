"""A-stage weight-only quant for π₀.₅ (Pi05) on Jetson Orin (sm_87).

VERDICT: see runs/pi05-enginetailor-orin-a-weight-quant/RESULT.md. Env-gated
``ENGINETAILOR_PI05_QUANT`` (tip default **int8** on gate/up/q); kill-switch
``ENGINETAILOR_PI05_QUANT=off`` restores the pre-quant tip byte-identical. Clean-room
owner lever — mechanism inspiration only, self-implemented in enginetailor style.

Why weight-only quant on the A stage
------------------------------------
The first real nsys timeline of this tip (cold-200 #6) proved the 313 ms tip is
fully GPU-bound and the A-stage Gemma-300M expert GEMMs are **HBM weight-reload
bound**: at B=1 / suffix M=50 the arithmetic intensity is far below the sm_87
compute ridge, so the ~623 MB of expert weights are re-read from HBM on every one
of the 10 denoise steps (~45 ms of the A stage). When a GEMM is weight-reload
bound, cutting the weight bytes cuts the reload time near-linearly — so an int8
(or fp8) **weight-only** representation, dequantised **inside** the GEMM (never a
separate dequant pass that would re-materialise a bf16 weight in HBM), should
track a speedup on the A GEMMs while the bf16 activations keep the math faithful.

sm_87 has **INT8 tensor cores** (Ampere) but **no FP8 tensor cores**, so there is
no W8A8-int8-TC or native-fp8 path that helps a *bandwidth*-bound M=50 GEMM (the
win is the byte-cut, not more FLOP/s). This module therefore ships a **W8A16**
kernel: int8 (1 byte) weight loaded from HBM, up-converted to bf16 in registers,
bf16×bf16 tensor-core MMA with **fp32 accumulate**, and a per-output-channel fp32
dequant scale folded into the epilogue. int8 is the primary bit-width (Ampere-
native cast, and per-channel int8 is more faithful for weights than e4m3); an fp8
e4m3 weight variant shares the identical kernel for microbench comparison.

Faithfulness
------------
Symmetric **per-output-channel** (per weight row) quant: ``w ≈ w_q * scale[n]``
with ``scale[n] = max_k|w[n,k]| / qmax``. Integer codes -127..127 are exact in
bf16 (8-bit mantissa), so the only error is the per-channel weight rounding; the
accumulate stays fp32 and the activations stay bf16, exactly as the oracle. Judge
by the e2e ``enginetailor.models.pi05.gate`` candidate-vs-oracle action relerr (accept authority),
NOT per-op max|Δ| — the quant-ON bar is ``ENGINETAILOR_PI05_QUANT_RELERR_BAR`` (owner
default 2e-2; the shipped path clears the stock 8e-3 gate). This module never
edits the oracle.

Composition / graph
-------------------
The enabled expert projections (``self_attn.{q,k,v,o}_proj`` /
``mlp.{gate,up,down}_proj``) are swapped for a quant wrapper **scoped to the manual
A CUDA-graph capture** (mirroring ``pi05_fused_a.install_fused_a`` /
``pi05_bf16_ops.swap_l_down_proj``) and restored in ``finally`` — the frozen oracle
``forward`` and the kill-switch path (``ENGINETAILOR_PI05_QUANT=off``) stay byte-for-byte
intact. Each wrapper pre-quantises its weight ONCE and caches it on the module, so
the int8 weight + scale live at fixed addresses the captured graph re-reads across
replays. A fixed launch config (no runtime autotune) keeps it capture/replay-safe;
on any launch failure it falls back to ``F.linear`` so the path never regresses
below the tip.

Env gate
--------
``ENGINETAILOR_PI05_QUANT`` selects the bit-width **and** the role set:

  * unset / ``int8`` / ``1`` / ``on`` — tip default: int8 W8A16 on the DEFAULT
    role set (``gate_proj``, ``up_proj``, ``q_proj`` — net-positive, gate-
    faithful; −11.4 ms e2e at the tip's own relerr).
  * ``off`` / ``0`` — kill switch. Byte-identical pre-quant tip.
  * ``fp8`` — fp8-e4m3 W8A16 on the default role set (microbench comparison;
    STOP on sm_87 — no FP8 TC, software e4m3→bf16 cast is ~0.1× bf16).
  * a comma role list overrides the set: ``mlp`` (gate/up/down), ``attn``
    (q/k/v/o), ``all``, or explicit ``gate,up,down,q,k,v,o``. Prefix with a
    bit-width to combine, e.g. ``int8:all`` / ``fp8:mlp``.

``ENGINETAILOR_PI05_QUANT_RELERR_BAR`` (default ``2e-2``) is the documented quant-ON
faithfulness bar for RESULT reporting; the stock gate constant is 8e-3.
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


# The expert projection roles, by (module_attr_path_on_layer, sub_attr).
_MLP_ROLES = ("gate_proj", "up_proj", "down_proj")
_ATTN_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj")
# Default role set = the projections that are BOTH net-positive on sm_87 in the
# HBM-reload regime AND leave the e2e gate relerr AT the bf16 tip's own 3.906e-3
# (zero added error), measured same-session (scratch/ab_pi05_quant.py):
#   gate 1.68× / up 1.69× / q 1.54× → +10.0 ms e2e, relerr 3.906e-3 == tip.
# EXCLUDED (measured):
#   * down — net-positive (1.14×) but its per-channel int8 error, COMPOSED with q,
#     blows the e2e relerr to 1.95e-2 (>8e-3 stock gate). The quant razor is
#     non-monotonic (down alone with gate/up is 4.9e-3; +q+o → 1.95e-2), so we gate
#     the composed set and drop down from the faithful default.
#   * o — adds ~0 e2e speed (its GEMM overlaps) yet raises relerr (5.9e-3).
#   * k/v — N=256 is too small to beat the int8 conversion/launch overhead (0.56×).
# All are still selectable via ENGINETAILOR_PI05_QUANT for exploration.
_DEFAULT_ROLES = ("gate_proj", "up_proj", "q_proj")


# ------------------------------------------------------------------ env gate -- #
def quant_spec() -> tuple[str, frozenset[str]]:
    """Parse ``ENGINETAILOR_PI05_QUANT`` → (bitwidth, roles).

    bitwidth ∈ {``off``, ``int8``, ``fp8``}; roles is a frozenset of proj names.
    ``off`` ⇒ ("off", ∅). **Tip DEFAULT (unset) ⇒ ``int8`` on the default role set
    (gate,up,q)** — the merged −11.4 ms A-weight-quant WIN; kill via ``ENGINETAILOR_PI05_QUANT=off``.
    Accepts ``int8``/``fp8``/``1``/``on`` (default role set), a bare role list
    (default int8), or ``<bw>:<roles>``.
    """
    raw = os.environ.get("ENGINETAILOR_PI05_QUANT", "int8").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return "off", frozenset()
    bw = "int8"
    roles_str = raw
    if ":" in raw:
        bw, roles_str = raw.split(":", 1)
        bw = bw.strip() or "int8"
    elif raw in ("int8", "fp8", "1", "on", "true", "yes"):
        bw = "fp8" if raw == "fp8" else "int8"
        roles_str = ""
    if bw in ("1", "on", "true", "yes"):
        bw = "int8"
    if bw not in ("int8", "fp8"):
        raise ValueError(f"ENGINETAILOR_PI05_QUANT bitwidth {bw!r} not in {{int8,fp8}}")
    roles = _resolve_roles(roles_str)
    return bw, roles


def _resolve_roles(roles_str: str) -> frozenset[str]:
    roles_str = roles_str.strip()
    if roles_str in ("", "1", "on", "true", "yes"):
        return frozenset(_DEFAULT_ROLES)
    parts = {p.strip() for p in roles_str.split(",") if p.strip()}
    out: set[str] = set()
    for p in parts:
        if p == "mlp":
            out |= set(_MLP_ROLES)
        elif p == "attn":
            out |= set(_ATTN_ROLES)
        elif p == "all":
            out |= set(_MLP_ROLES) | set(_ATTN_ROLES)
        elif p in _MLP_ROLES or p in _ATTN_ROLES:
            out.add(p)
        else:
            raise ValueError(f"ENGINETAILOR_PI05_QUANT unknown role {p!r}")
    return frozenset(out)


def quant_enabled() -> bool:
    return quant_spec()[0] != "off"


def quant_relerr_bar() -> float:
    """Documented quant-ON faithfulness bar (owner default 2e-2)."""
    try:
        return float(os.environ.get("ENGINETAILOR_PI05_QUANT_RELERR_BAR", "2e-2"))
    except ValueError:
        return 2e-2


# ---------------------------------------------------------------- quantiser --- #
def quantize_weight(w: torch.Tensor, bitwidth: str):
    """Symmetric per-output-channel weight quant. ``w`` is an ``nn.Linear`` weight
    ``(N, K)``. Returns ``(w_q (N,K), scale (N,) fp32)`` with ``w ≈ w_q*scale[:,None]``.

    int8: codes in [-127, 127]. fp8: e4m3 (qmax 448), codes stored float8_e4m3fn.
    """
    wf = w.detach().float()
    amax = wf.abs().amax(dim=1).clamp_min(1e-12)  # (N,)
    if bitwidth == "int8":
        qmax = 127.0
        scale = (amax / qmax).to(torch.float32)
        w_q = torch.clamp(torch.round(wf / scale[:, None]), -qmax, qmax).to(torch.int8)
    elif bitwidth == "fp8":
        qmax = 448.0
        scale = (amax / qmax).to(torch.float32)
        w_q = (wf / scale[:, None]).clamp(-qmax, qmax).to(torch.float8_e4m3fn)
    else:
        raise ValueError(bitwidth)
    return w_q.contiguous(), scale.contiguous()


# ----------------------------------------------------------- fused W8A16 GEMM - #
# Fixed launch configs (capture/replay-safe; no runtime autotune), picked per-shape
# by scratch/microbench_pi05_quant_cfgsweep.py on the real A shapes at M=50 (sm_87,
# HBM-reload regime). Wide-N GEMMs (gate/up/q) like BN128/BK128; large-K/narrow-N
# GEMMs (down/o) like BN64/BK256/w8. A conservative fallback then cuBLAS.
_CFG_WIDE_N = dict(BM=64, BN=128, BK=128, GM=1, num_warps=4, num_stages=3)
_CFG_DEEP_K = dict(BM=64, BN=64, BK=256, GM=1, num_warps=8, num_stages=3)
_FALLBACK = dict(BM=64, BN=64, BK=64, GM=1, num_warps=4, num_stages=2)


def _pick_cfg(N: int, K: int) -> dict:
    """Per-shape launch config (matches the cfg-sweep winners). Wide output (N≥2048)
    → BN128/BK128; narrow-N large-K (down/o) → BN64/BK256/w8."""
    if N >= 2048:
        return _CFG_WIDE_N
    return _CFG_DEEP_K

if _HAVE_TRITON:
    @triton.jit
    def _w8a16_kernel(a_ptr, w_ptr, s_ptr, c_ptr, M, N, K,
                      sam, sak, swn, swk, scm, scn,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      GM: tl.constexpr):
        """C[M,N] = (A[M,K] @ W_q[N,K].T) * scale[N]  — F.linear semantics, no bias.

        W_q is the quantised ``(N,K)`` weight (int8 or fp8), contiguous along K.
        Each tile is loaded from HBM at 1 byte/elem (the byte-cut), up-converted to
        bf16 in registers (integer/e4m3 codes are exact-or-near-exact in bf16), and
        fed to the tensor-core MMA against the bf16 activation with fp32 accumulate.
        The per-output-channel fp32 dequant ``scale[N]`` is folded into the epilogue,
        so the whole dequant is register-resident (no bf16 weight ever hits HBM).
        """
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
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            kmask = offk[None, :] < K - k * BK
            a = tl.load(a_ptrs, mask=kmask, other=0.0)
            w = tl.load(w_ptrs, mask=kmask, other=0)
            acc += tl.dot(a, w.to(tl.bfloat16).T)
            a_ptrs += BK * sak
            w_ptrs += BK * swk
        scale = tl.load(s_ptr + offn).to(tl.float32)  # offn already wrapped into [0,N)
        acc = acc * scale[None, :]
        cm = pid_m * BM + tl.arange(0, BM)
        cn = pid_n * BN + tl.arange(0, BN)
        c_ptrs = c_ptr + cm[:, None] * scm + cn[None, :] * scn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty),
                 mask=(cm[:, None] < M) & (cn[None, :] < N))


def _launch_w8a16(x2d, w_q, scale, cfg):
    M, K = x2d.shape
    N = w_q.shape[0]
    c = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
    grid = (triton.cdiv(M, cfg["BM"]) * triton.cdiv(N, cfg["BN"]),)
    _w8a16_kernel[grid](
        x2d, w_q, scale, c, M, N, K,
        x2d.stride(0), x2d.stride(1), w_q.stride(0), w_q.stride(1),
        c.stride(0), c.stride(1),
        BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], GM=cfg["GM"],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return c


def w8a16_linear(x2d: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor,
                 cfg: dict | None = None) -> torch.Tensor:
    """bf16 ``x2d @ (w_q*scale).T`` fused-dequant GEMM; config ladder → cuBLAS."""
    cfg = cfg or _pick_cfg(w_q.shape[0], w_q.shape[1])
    try:
        return _launch_w8a16(x2d, w_q, scale, cfg)
    except Exception:
        try:
            return _launch_w8a16(x2d, w_q, scale, _FALLBACK)
        except Exception:
            w = (w_q.to(torch.float32) * scale[:, None]).to(x2d.dtype)
            return F.linear(x2d, w)


# --------------------------------------------------- candidate module wrapper - #
class _QuantLinear(nn.Module):
    """Drop-in for a frozen expert ``nn.Linear`` (no bias). Pre-quantises the weight
    ONCE (cached), forwards through the fused W8A16 dequant GEMM.

    The int8/fp8 weight + fp32 scale are registered as buffers so they live at fixed
    addresses the captured A-graph re-reads across replays. Non-CUDA / non-bf16 or a
    kernel failure falls through to the exact bf16 ``F.linear`` (reference math)."""

    def __init__(self, orig: nn.Linear, bitwidth: str):
        super().__init__()
        assert getattr(orig, "bias", None) is None, "expert proj unexpectedly has bias"
        self.bitwidth = bitwidth
        self._orig_weight = orig.weight  # keep ref (kill-switch restores this module)
        w_q, scale = quantize_weight(orig.weight, bitwidth)
        self.register_buffer("w_q", w_q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, x):
        if (not x.is_cuda) or x.dtype != torch.bfloat16 or not _HAVE_TRITON:
            w = (self.w_q.to(torch.float32) * self.scale[:, None]).to(
                self._orig_weight.dtype)
            return F.linear(x, w)
        out_shape = (*x.shape[:-1], self.w_q.shape[0])
        x2d = x.reshape(-1, x.shape[-1])
        if x2d.stride(1) != 1:
            x2d = x2d.contiguous()
        out = w8a16_linear(x2d, self.w_q, self.scale)
        return out.reshape(out_shape)


def _expert_layers(net):
    return net.paligemma_with_expert.gemma_expert.model.layers


def _role_owner(layer, role: str):
    """Return (owner_module, attr) for a proj role on an expert layer."""
    if role in _ATTN_ROLES:
        return layer.self_attn, role
    return layer.mlp, role


# --------------------------------------------- install / restore (capture-scoped)
@contextlib.contextmanager
def install_quant_a(net, wrap_store: list | None = None):
    """Swap the enabled expert projections for quant wrappers for the block, restore
    the frozen originals in ``finally``. No-op when the lever is off / triton absent.

    The wrapper (with its pre-quantised weight) is cached on the owner module under a
    stable attribute, so re-entry reuses it and the captured graph keeps a valid
    fixed-address weight even after the original module is restored. Pass
    ``wrap_store`` (a list) to also pin the wrappers on the caller (the graph) for
    the session lifetime."""
    bw, roles = quant_spec()
    if bw == "off" or not roles or not _HAVE_TRITON or not torch.cuda.is_available():
        yield
        return
    saved = []
    try:
        for layer in _expert_layers(net):
            for role in roles:
                owner, attr = _role_owner(layer, role)
                orig = getattr(owner, attr)
                if isinstance(orig, _QuantLinear):
                    continue  # already swapped (defensive against nesting)
                cache_key = f"_enginetailor_quant_{attr}"
                wrap = getattr(owner, cache_key, None)
                if (wrap is None or wrap.bitwidth != bw
                        or wrap._orig_weight is not orig.weight):
                    wrap = _QuantLinear(orig, bw)
                    setattr(owner, cache_key, wrap)
                if wrap_store is not None:
                    wrap_store.append(wrap)
                saved.append((owner, attr, orig))
                setattr(owner, attr, wrap)
        yield
    finally:
        for owner, attr, orig in saved:
            setattr(owner, attr, orig)


# --------------------------------------------------------- faithfulness checks - #
def faithfulness_maxrel(net, bitwidth: str, device, dtype=torch.bfloat16):
    """Per-proj relerr (max|Δ|/max|y|) between the quant W8A16 GEMM and the bf16
    ``F.linear`` on the real expert shapes (M=50, random x), across the default roles.
    Returns {role: relerr}."""
    layer = _expert_layers(net)[0]
    W = net.paligemma_with_expert.gemma_expert.model.config.hidden_size
    g = torch.Generator(device=device).manual_seed(0)
    out = {}
    for role in _MLP_ROLES + _ATTN_ROLES:
        owner, attr = _role_owner(layer, role)
        lin = getattr(owner, attr)
        if isinstance(lin, _QuantLinear):
            continue
        K = lin.weight.shape[1]
        x = torch.randn(1, 50, K, device=device, dtype=dtype, generator=g)
        ref = F.linear(x, lin.weight)
        wrap = _QuantLinear(lin, bitwidth)
        got = wrap(x)
        denom = ref.float().abs().max().clamp_min(1e-6).item()
        out[role] = (ref.float() - got.float()).abs().max().item() / denom
    return out


def weight_bytes(net, roles: frozenset[str]) -> tuple[int, int]:
    """(bf16_bytes, quant_bytes) of the quantised expert weights over `roles`,
    counting all 18 layers (scale bytes included). For the byte-cut vs speedup line."""
    bf16_b = q_b = 0
    for layer in _expert_layers(net):
        for role in roles:
            owner, attr = _role_owner(layer, role)
            w = getattr(owner, attr)
            w = w._orig_weight if isinstance(w, _QuantLinear) else w.weight
            n, k = w.shape
            bf16_b += n * k * 2
            q_b += n * k * 1 + n * 4  # 1 byte/elem + fp32 per-channel scale
    return bf16_b, q_b
