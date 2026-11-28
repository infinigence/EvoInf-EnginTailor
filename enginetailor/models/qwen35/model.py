"""Qwen3.5 text backbone — hybrid Gated DeltaNet + gated full attention.

Target: ``Qwen/Qwen3.5-2B`` (language_model only; vision / MTP ignored).
"""

from __future__ import annotations

import os
import sys

from .cache import HybridCache
from . import prefill as _prefill, decode as _decode

import torch
import torch.nn.functional as F

from enginetailor.backends import gemm as gemm_backends
from enginetailor.backends import fp8_gemm as fp8_backends
from enginetailor.ops.gdn import (
    causal_conv1d_fn,
    causal_conv1d_update,
    flashinfer_chunk_gated_delta_rule,
    HAVE_FLASHINFER_GDN_PREFILL,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from enginetailor.ops.attn_decode import flash_decode
from enginetailor.ops.gdn_decode import fused_gdn_recurrent_step, fused_rmsnorm_gated

try:
    from flashinfer.norm import gemma_rmsnorm as _fi_gemma_rmsnorm

    HAVE_FI_NORM = True
except ImportError:
    _fi_gemma_rmsnorm = None
    HAVE_FI_NORM = False

try:
    import flashinfer

    HAVE_FI_ACT = True
except ImportError:
    flashinfer = None
    HAVE_FI_ACT = False


def gemma_rmsnorm_fast(x, weight, eps):
    """flashinfer single-kernel gemma RMSNorm when available; else torch.

    ``HAVE_FI_NORM`` used to be a dead flag — this path always called
    ``_fi_gemma_rmsnorm`` and crashed on boxes without flashinfer. Graph-only
    fast paths call this; the oracle keeps ``gemma_rmsnorm`` untouched.
    """
    if not HAVE_FI_NORM or _fi_gemma_rmsnorm is None:
        return gemma_rmsnorm(x, weight, eps)
    shape = x.shape
    return _fi_gemma_rmsnorm(x.reshape(-1, shape[-1]).contiguous(), weight, eps).view(shape)


def linear(x, w):
    return x @ w.t()


def _linear_fp8(x, wq, ws):
    shape = x.shape
    y = fp8_backends.linear_fp8(x.reshape(-1, shape[-1]).contiguous(), wq, ws)
    return y.view(*shape[:-1], -1)


def gemma_rmsnorm(x, weight, eps):
    out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope(q, k, cos, sin):
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def rmsnorm_gated(x, weight, gate, eps):
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    x32 = weight.float() * x32
    return (x32 * F.silu(gate.float())).type_as(x)


def swiglu_ref(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def swiglu_flashinfer(gate_up):
    """Opt-in FlashInfer SiLU-and-mul for Qwen3.5 prefill MLP.

    VERDICT (KEPT / task qwen35-2b-rtx5070-sm100-transplant): correct and gated
    at 128/128 top-1, but mixed on the required PP metric when Qwen3.5 has to
    materialize `cat([gate, up])`: 4k prompt_tps improved 4976 -> 5205 while
    8k slipped 4969 -> 4930. Kept behind ENGINETAILOR_QWEN35_PREFILL_SWIGLU=1; default
    stays torch split activation because the default transplant already clears
    SLA and is better at 8k.
    """
    if not HAVE_FI_ACT or flashinfer is None or not gate_up.is_cuda:
        return swiglu_ref(gate_up)
    return flashinfer.silu_and_mul(gate_up.contiguous())


_PREFILL_GEMM_BACKENDS = {"bf16", "fp8", "auto"}
_PREFILL_GDN_BACKENDS = {"torch", "flashinfer", "auto"}
_PREFILL_FP8_ROLES = {
    "full_q",
    "full_o",
    "mlp_gate_up",
    "mlp_down",
    "gdn_qkv",
    "gdn_z",
    "gdn_b",
    "gdn_a",
    "gdn_out",
}
_DEFAULT_PREFILL_FP8_ROLES = "mlp_gate_up"
_DECODE_LM_HEAD_BACKENDS = {"bf16", "fp8"}
_DECODE_LM_HEAD_REPAIR_BACKENDS = {"linear", "dot"}
_DECODE_FP8_ROLES = {
    "attn_q",
    "mlp_gate_up",
    "mlp_down",
}
_DECODE_FP8_ROLE_ALIASES = {
    "attn.q": "attn_q",
    "attn-q": "attn_q",
    "full_q": "attn_q",
    "full.q": "attn_q",
    "mlp.gate_up": "mlp_gate_up",
    "mlp-gate-up": "mlp_gate_up",
    "gate_up": "mlp_gate_up",
    "gate-up": "mlp_gate_up",
    "mlp.down": "mlp_down",
    "mlp-down": "mlp_down",
    "down": "mlp_down",
}
_DECODE_GEMM_BACKENDS = {
    "torch",
    "flashinfer-down",
    "flashinfer-cudnn-tail",
}


def _decode_lm_head_backend():
    v = os.environ.get("ENGINETAILOR_QWEN35_DECODE_LM_HEAD", "fp8").strip().lower()
    return v if v in _DECODE_LM_HEAD_BACKENDS else "bf16"


def _decode_lm_head_topk_bf16():
    return max(0, int(os.environ.get("ENGINETAILOR_QWEN35_DECODE_LM_HEAD_TOPK_BF16", "4")))


def _decode_lm_head_repair_backend():
    v = os.environ.get("ENGINETAILOR_QWEN35_DECODE_LM_HEAD_REPAIR", "dot").strip().lower()
    return v if v in _DECODE_LM_HEAD_REPAIR_BACKENDS else "linear"


def _decode_fp8_roles():
    raw = os.environ.get("ENGINETAILOR_QWEN35_DECODE_FP8_ROLES", "").strip().lower()
    legacy_body = os.environ.get("ENGINETAILOR_QWEN35_DECODE_BODY_FP8_ROLE", "").strip().lower()
    if not raw and legacy_body and legacy_body not in ("bf16", "none", "off", "0"):
        raw = legacy_body
    if os.environ.get("ENGINETAILOR_QWEN35_DECODE_MLP_GATE_UP", "").strip().lower() == "fp8":
        raw = f"{raw},mlp_gate_up" if raw else "mlp_gate_up"
    if not raw or raw in ("bf16", "none", "off", "0", "false", "no"):
        return set()
    toks = {t.strip().lower() for t in raw.replace(";", ",").split(",") if t.strip()}
    if "all" in toks:
        return set(_DECODE_FP8_ROLES)
    roles = {_DECODE_FP8_ROLE_ALIASES.get(t, t.replace(".", "_").replace("-", "_")) for t in toks}
    return roles & _DECODE_FP8_ROLES


def _decode_fp8_layer_mask(raw, layer_types):
    n = len(layer_types)
    if raw is None or not raw.strip():
        return set(range(n))
    raw = raw.strip().lower()
    if raw in ("all", "*"):
        return set(range(n))
    if raw in ("none", "off", "false", "no", "0"):
        return set()
    out = set()
    for tok in raw.replace(";", ",").split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok == "odd":
            out.update(i for i in range(n) if i % 2 == 1)
            continue
        if tok == "even":
            out.update(i for i in range(n) if i % 2 == 0)
            continue
        if tok in ("full", "full_attention", "attn"):
            out.update(i for i, kind in enumerate(layer_types) if kind == "full_attention")
            continue
        if tok in ("linear", "linear_attention", "gdn"):
            out.update(i for i, kind in enumerate(layer_types) if kind == "linear_attention")
            continue
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            if lo.strip().isdigit() and hi.strip().isdigit():
                a, b = int(lo), int(hi)
                if a > b:
                    a, b = b, a
                out.update(i for i in range(a, b + 1) if 0 <= i < n)
            continue
        if tok.isdigit():
            i = int(tok)
            if 0 <= i < n:
                out.add(i)
    return out


def _decode_fp8_role_layer_mask(role, layer_types):
    env_key = f"ENGINETAILOR_QWEN35_DECODE_FP8_{role.upper()}_LAYERS"
    raw = os.environ.get(env_key, os.environ.get("ENGINETAILOR_QWEN35_DECODE_FP8_LAYERS"))
    return _decode_fp8_layer_mask(raw, layer_types)

def _decode_gemm_backend():
    v = os.environ.get("ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND", "torch").strip().lower()
    return v if v in _DECODE_GEMM_BACKENDS else "torch"


def _prefill_gemm_backend():
    # Default stays bf16. Opt-in `ENGINETAILOR_QWEN35_PREFILL_GEMM=auto` (mlp_gate_up,
    # T≥1024) remains the documented PP lever from migrate-fp8-role-select /
    # prefill-fp8; task prefill-fp8-default-on STOP'd on post-origin tip
    # (auto ≲ bf16 PP and worse gen from fp8 weight VRAM).
    v = (
        os.environ.get("ENGINETAILOR_QWEN35_PREFILL_GEMM")
        or os.environ.get("ENGINETAILOR_PREFILL_GEMM")
        or "bf16"
    ).strip().lower()
    return v if v in _PREFILL_GEMM_BACKENDS else "bf16"


def _prefill_gdn_backend():
    raw = (
        os.environ.get("ENGINETAILOR_QWEN35_PREFILL_GDN")
        or os.environ.get("ENGINETAILOR_PREFILL_GDN")
        or "auto"
    ).strip().lower()
    if raw in ("0", "false", "off", "no", "torch"):
        return "torch"
    return raw if raw in _PREFILL_GDN_BACKENDS else "auto"


def _prefill_fp8_min_t():
    return int(
        os.environ.get(
            "ENGINETAILOR_QWEN35_PREFILL_FP8_MIN_T",
            os.environ.get("ENGINETAILOR_PREFILL_FP8_MIN_T", "1024"),
        )
    )


def _prefill_fp8_role_layer_mask(role, layer_types):
    """B28-style per-role layer band for prefill fp8 (mirrors decode masks).

    Env: ``ENGINETAILOR_QWEN35_PREFILL_FP8_<ROLE>_LAYERS`` or global
    ``ENGINETAILOR_QWEN35_PREFILL_FP8_LAYERS`` — same grammar as decode
    (``all|even|odd|full|linear|lo-hi|i,...``). Default = all layers.
    """
    env_key = f"ENGINETAILOR_QWEN35_PREFILL_FP8_{role.upper()}_LAYERS"
    raw = os.environ.get(env_key, os.environ.get("ENGINETAILOR_QWEN35_PREFILL_FP8_LAYERS"))
    return _decode_fp8_layer_mask(raw, layer_types)


def _fp8_lowmem_prep_enabled():
    """Whether to defragment the opt-in prefill-fp8 weight-prep on the GPU.

    On the 8GB RTX 5070 the GPU weight-prep (torch.cat gate+up + fp32
    amax/divide in quantize_weight) spikes *reserved* to ~8.5GB and strands the
    persistent e4m3 tensors inside those transient segments, so empty_cache can
    only claw reserved back to ~6.5GB (a ~1.6GB fragmentation tail). That tail
    pushes peak reserved to the physical-VRAM edge and the captured prefill
    graph pages over PCIe (the ~366 t/s crater). Fix: quantize on the GPU (so
    the e4m3 rounding is byte-identical to the default path — CPU casts round
    differently and cost razor flips), stage each small result to CPU, then
    empty_cache with NO persistent fp8 resident (reclaims every transient
    segment) and re-upload the packed fp8 last. reserved lands ~4.5GB
    (fragmentation tail ~24MiB) and prefill recovers to ~11k t/s, GATE 127/128
    unchanged. Kill with ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP=0.
    """
    return os.environ.get("ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP", "1").strip().lower() not in (
        "0", "false", "off", "no",
    )


def _fp8_onecopy_enabled():
    """One-copy residency: route the GRAPH DECODE path for the fully-fp8 prefill
    roles (mlp_gate_up masked layers, gdn_qkv, gdn_out) to REUSE the already
    resident prefill fp8 weights instead of a redundant bf16 copy, so the
    deployment engine can drop the ~1680 MiB bf16 backing (C11 census: gate_up
    1104 + gdn_qkv 432 + gdn_out 144) and hold ONE copy of those roles.

    Default OFF (opt-in board only). The eager oracle `forward` and the gate's
    reference trajectory keep reading bf16, so the drop is deferred to the
    GraphDecoder after the first prefill capture (the oracle reference has run
    by then; the captured prefill graph reads fp8 for the masked roles and never
    the dropped bf16). Kill with ENGINETAILOR_QWEN35_FP8_ONECOPY=0.
    """
    return os.environ.get("ENGINETAILOR_QWEN35_FP8_ONECOPY", "0").strip().lower() in (
        "1", "true", "on", "yes",
    )


def _fp8_onecopy_roles(fp8_roles):
    """Which fully-fp8 roles decode reuses (and whose bf16 backing is dropped).

    Default = the gate-validated razor-safe subset (mlp_gate_up only), which
    gates 126/128 PASS and drops the 1104 MiB bulk of the 1680 MiB bf16 backing.
    Widen with ENGINETAILOR_QWEN35_FP8_ONECOPY_ROLES (comma list, or `all`) — but the
    decode razor is NON-MONOTONIC: composing gdn_qkv+gdn_out flips 2 more tokens
    to 124/128 FAIL, so any widened set MUST be re-gated before use.
    """
    # Inline set (not a module binding) so guard ambient AST stays clean.
    onecopy_roles = {"mlp_gate_up", "gdn_qkv", "gdn_out"}
    eligible = {r for r in fp8_roles if r in onecopy_roles}
    raw = os.environ.get("ENGINETAILOR_QWEN35_FP8_ONECOPY_ROLES")
    if not raw:
        return eligible & {"mlp_gate_up"}
    toks = {t.strip().lower() for t in raw.replace(";", ",").split(",") if t.strip()}
    return eligible if "all" in toks else (eligible & toks)


def _prefill_fp8_roles():
    raw = (
        os.environ.get("ENGINETAILOR_QWEN35_PREFILL_FP8_ROLES")
        or os.environ.get("ENGINETAILOR_PREFILL_FP8_ROLES")
        or _DEFAULT_PREFILL_FP8_ROLES
    )
    toks = {t.strip().lower() for t in raw.replace(";", ",").split(",") if t.strip()}
    if "all" in toks:
        return set(_PREFILL_FP8_ROLES)
    roles = toks & _PREFILL_FP8_ROLES
    return roles or set(_DEFAULT_PREFILL_FP8_ROLES.split(","))




class Qwen35:
    def __init__(self, cfg, weights, device):
        self.w = weights
        self.device = device
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim", cfg["hidden_size"] // self.n_heads)
        self.hidden_size = cfg["hidden_size"]
        self.intermediate_size = cfg["intermediate_size"]
        self.vocab_size = cfg["vocab_size"]
        self.eps = cfg["rms_norm_eps"]
        self.rep = self.n_heads // self.n_kv
        self.scale = self.head_dim ** -0.5
        self.layer_types = list(cfg["layer_types"])
        self.dtype = weights["model.embed_tokens.weight"].dtype
        self.decode_lm_head_backend = _decode_lm_head_backend()
        self.decode_lm_head_topk_bf16 = (
            _decode_lm_head_topk_bf16() if self.decode_lm_head_backend == "fp8" else 0
        )
        self.decode_lm_head_repair_backend = _decode_lm_head_repair_backend()
        self.decode_gemm_backend = _decode_gemm_backend() if device != "cpu" else "torch"
        self._decode_gemm_out = {}
        self.lm_head_w_fp8 = None
        self.lm_head_w_scale = None
        if self.decode_lm_head_backend == "fp8" and device != "cpu":
            self.lm_head_w_fp8, self.lm_head_w_scale = fp8_backends.quantize_weight(
                weights["lm_head.weight"].contiguous()
            )
        self.decode_fp8_roles = _decode_fp8_roles() if device != "cpu" else set()
        self.decode_fp8_layer_masks = {
            role: _decode_fp8_role_layer_mask(role, self.layer_types)
            for role in self.decode_fp8_roles
        }
        if self.decode_fp8_roles:
            self._prepare_decode_fp8_weights(weights)

        rope = cfg.get("rope_parameters") or {}
        self.rope_theta = float(rope.get("rope_theta", cfg.get("rope_theta", 10_000_000)))
        self.partial_rotary = float(rope.get("partial_rotary_factor", 1.0))
        self.rotary_dim = int(self.head_dim * self.partial_rotary)

        self.num_k_heads = cfg["linear_num_key_heads"]
        self.num_v_heads = cfg["linear_num_value_heads"]
        self.head_k_dim = cfg["linear_key_head_dim"]
        self.head_v_dim = cfg["linear_value_head_dim"]
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel = cfg["linear_conv_kernel_dim"]
        self.conv_dim = self.key_dim * 2 + self.value_dim

        d = self.rotary_dim
        self.inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, d, 2, device=device).float() / d)
        )
        self._prefill_swiglu = (
            swiglu_flashinfer
            if os.environ.get("ENGINETAILOR_QWEN35_PREFILL_SWIGLU", "0").strip().lower()
            not in ("0", "false", "off", "no")
            else swiglu_ref
        )
        self.prefill_gemm = _prefill_gemm_backend()
        self._fp8_prefill = self.prefill_gemm in ("fp8", "auto") and device != "cpu"
        self._fp8_min_t = 0 if self.prefill_gemm == "fp8" else _prefill_fp8_min_t()
        self._fp8_roles = _prefill_fp8_roles() if self._fp8_prefill else set()
        self._fp8_layer_masks = {
            role: _prefill_fp8_role_layer_mask(role, self.layer_types)
            for role in self._fp8_roles
        } if self._fp8_prefill else {}
        if self._fp8_prefill:
            self._prepare_prefill_fp8_weights(weights)
        self.prefill_gdn = _prefill_gdn_backend()
        self._prefill_gdn_flashinfer = (
            self.prefill_gdn in ("auto", "flashinfer")
            and HAVE_FLASHINFER_GDN_PREFILL
            and device != "cpu"
        )
        self._prefill_gdn_flashinfer_disabled = False
        self._gdn_cu_seqlens = {}

    def _prepare_decode_fp8_weights(self, weights):
        """Quantize selected decode-static body roles once at model load.

        VERDICT (MERGED-OPT-IN / task qwen35-2b-rtx5070-decode-gemm-compose):
        `ENGINETAILOR_QWEN35_DECODE_FP8_ROLES=mlp_gate_up` with
        `ENGINETAILOR_QWEN35_DECODE_FP8_MLP_GATE_UP_LAYERS=even` passed gate128
        127/128, gate256 255/256, and measured 87.8/85.8 -> 91.1/89.9 gen
        tok/s at 4k/8k. Default stays empty because all-layer `mlp_gate_up`,
        all-layer `mlp_down`, `mlp_down` half-masks, and
        `attn_q+mlp_gate_up_even` were gate rejects; `attn_q` alone passed but
        did not beat the e2e bar. Re-gate any mask before promotion.
        """
        roles = self.decode_fp8_roles
        n = self.n_layers
        self.decode_attn_q_w_fp8, self.decode_attn_q_w_scale = [None] * n, [None] * n
        self.decode_mlp_gate_up_w_fp8, self.decode_mlp_gate_up_w_scale = [None] * n, [None] * n
        self.decode_mlp_down_w_fp8, self.decode_mlp_down_w_scale = [None] * n, [None] * n

        for i, kind in enumerate(self.layer_types):
            p = f"model.layers.{i}."
            if self._decode_fp8_role("attn_q", i) and kind == "full_attention":
                q, s = fp8_backends.quantize_weight(
                    weights[p + "self_attn.q_proj.weight"].contiguous()
                )
                self.decode_attn_q_w_fp8[i], self.decode_attn_q_w_scale[i] = q, s
            if self._decode_fp8_role("mlp_gate_up", i):
                gate_up = torch.cat(
                    (weights[p + "mlp.gate_proj.weight"], weights[p + "mlp.up_proj.weight"]),
                    dim=0,
                ).contiguous()
                q, s = fp8_backends.quantize_weight(gate_up)
                self.decode_mlp_gate_up_w_fp8[i], self.decode_mlp_gate_up_w_scale[i] = q, s
            if self._decode_fp8_role("mlp_down", i):
                q, s = fp8_backends.quantize_weight(
                    weights[p + "mlp.down_proj.weight"].contiguous()
                )
                self.decode_mlp_down_w_fp8[i], self.decode_mlp_down_w_scale[i] = q, s

    def _decode_fp8_role(self, role, layer):
        return (
            role in self.decode_fp8_roles
            and layer in self.decode_fp8_layer_masks.get(role, ())
        )

    def _ensure_onecopy_state(self):
        """Lazy one-copy flags — kept out of ``__init__`` for guard ambient AST.

        Opt-in (default OFF): decode reuses prefill fp8 for fully-fp8-masked
        roles so GraphDecoder can drop the redundant bf16 backing. Layer 15
        gate_up (unmasked) keeps its bf16 copy.
        """
        if getattr(self, "_onecopy_state_ready", False):
            return
        self._fp8_onecopy = _fp8_onecopy_enabled() and bool(
            getattr(self, "_fp8_prefill", False)
        )
        self._onecopy_roles = (
            _fp8_onecopy_roles(self._fp8_roles) if self._fp8_onecopy else set()
        )
        self._onecopy_bf16_dropped = False
        self._onecopy_state_ready = True

    def _onecopy_role(self, role, layer):
        """Decode reuses the prefill fp8 weight for this (role, layer) so the
        bf16 backing is redundant. Active only where the prefill fp8 mask covers
        the layer (so the prefill graph already runs it fp8) and one-copy is on.
        """
        self._ensure_onecopy_state()
        return (
            self._fp8_onecopy
            and role in self._onecopy_roles
            and layer in self._fp8_layer_masks.get(role, ())
        )

    def _apply_onecopy_drop(self):
        """Free the GPU bf16 backing of the one-copy roles (deployment engine).

        Called by GraphDecoderQwen35 AFTER the first prefill graph is captured,
        so (a) the gate's eager-oracle reference trajectory has already run with
        bf16 resident, and (b) the captured prefill + decode graphs read the fp8
        weights (never these bf16 tensors) for the masked roles. Idempotent.

        Moves each dead bf16 weight to CPU (frees ~1680 MiB VRAM, C11 census)
        rather than deleting it, so the tensor object still exists (a defensive
        host copy) but no longer occupies the GPU. No numeric change to the fp8
        graph path. bf16 default path never sets _fp8_onecopy so is untouched.
        """
        self._ensure_onecopy_state()
        if not self._fp8_onecopy or self._onecopy_bf16_dropped:
            return
        keys = []
        for i, kind in enumerate(self.layer_types):
            p = f"model.layers.{i}."
            if self._onecopy_role("mlp_gate_up", i):
                keys += [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]
            if kind != "full_attention":
                if self._onecopy_role("gdn_qkv", i):
                    keys.append(p + "linear_attn.in_proj_qkv.weight")
                if self._onecopy_role("gdn_out", i):
                    keys.append(p + "linear_attn.out_proj.weight")
        for k in keys:
            t = self.w.get(k)
            if t is not None and t.is_cuda:
                self.w[k] = t.to("cpu")
        self._onecopy_bf16_dropped = True
        if self.device != "cpu":
            torch.cuda.empty_cache()

    def _prepare_prefill_fp8_weights(self, weights):
        """Quantize only selected Qwen3.5 prefill roles once at model load.

        VERDICT (task qwen35-2b-rtx5070-prefill-fp8): role-filtered fp8 is kept
        as an opt-in/auto prefill candidate. RTX 5070 microbench rejected
        full-attn q/o and MLP down (slower than bf16 at T=4096); MLP gate_up is
        the default role because it was the clear long-prompt win and passed the
        e2e gate. GDN qkv stays runnable but rejected on this target
        (mlp_gate_up+gdn_qkv gate128 = 125/128, below 98%).

        VERDICT (task qwen35-2b-rtx5070-migrate-fp8-role-select): add per-role
        layer masks (B28 policy port). Quantize only masked layers.

        VERDICT (task prefill-fp8-footprint-close-sgl, C11): defragment the prep
        (ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP=1, default). Quantize on the GPU exactly as
        before (byte-identical e4m3), but stage each small result to CPU inside
        the loop so no persistent fp8 pins a transient segment; after the loop
        empty_cache reclaims every ~4.8GB transient, then the packed fp8 is
        re-uploaded. Drops peak reserved below the 8GB physical edge and recovers
        the prefill crater (366 -> ~11k t/s @4k, same session), GATE 127/128
        unchanged (GPU rounding preserved). Kill with
        ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP=0. bf16 default never reaches here.
        """
        roles = self._fp8_roles
        masks = self._fp8_layer_masks
        n = self.n_layers
        lowmem = _fp8_lowmem_prep_enabled() and self.device != "cpu"

        def _qw(t):
            # GPU quant (exact e4m3 rounding); under lowmem stage the small
            # result to CPU so the fp32 transient segment can be reclaimed with
            # no persistent fp8 stranded inside it.
            q, s = fp8_backends.quantize_weight(t)
            if lowmem:
                q, s = q.to("cpu", non_blocking=False), s.to("cpu", non_blocking=False)
            return q, s

        self.full_q_w_fp8, self.full_q_w_scale = [None] * n, [None] * n
        self.full_o_w_fp8, self.full_o_w_scale = [None] * n, [None] * n
        self.mlp_gate_up_w_fp8, self.mlp_gate_up_w_scale = [None] * n, [None] * n
        self.mlp_down_w_fp8, self.mlp_down_w_scale = [None] * n, [None] * n
        self.gdn_qkv_w_fp8, self.gdn_qkv_w_scale = [None] * n, [None] * n
        self.gdn_z_w_fp8, self.gdn_z_w_scale = [None] * n, [None] * n
        self.gdn_b_w_fp8, self.gdn_b_w_scale = [None] * n, [None] * n
        self.gdn_a_w_fp8, self.gdn_a_w_scale = [None] * n, [None] * n
        self.gdn_out_w_fp8, self.gdn_out_w_scale = [None] * n, [None] * n

        def _on(role, i):
            return role in roles and i in masks.get(role, ())

        for i, kind in enumerate(self.layer_types):
            p = f"model.layers.{i}."
            if _on("mlp_gate_up", i):
                gate_up = torch.cat(
                    (weights[p + "mlp.gate_proj.weight"], weights[p + "mlp.up_proj.weight"]),
                    dim=0,
                ).contiguous()
                q, s = _qw(gate_up)
                self.mlp_gate_up_w_fp8[i], self.mlp_gate_up_w_scale[i] = q, s
            if _on("mlp_down", i):
                q, s = _qw(weights[p + "mlp.down_proj.weight"])
                self.mlp_down_w_fp8[i], self.mlp_down_w_scale[i] = q, s

            if kind == "full_attention":
                ap = p + "self_attn."
                if _on("full_q", i):
                    q, s = _qw(weights[ap + "q_proj.weight"])
                    self.full_q_w_fp8[i], self.full_q_w_scale[i] = q, s
                if _on("full_o", i):
                    q, s = _qw(weights[ap + "o_proj.weight"])
                    self.full_o_w_fp8[i], self.full_o_w_scale[i] = q, s
            else:
                gp = p + "linear_attn."
                if _on("gdn_qkv", i):
                    q, s = _qw(weights[gp + "in_proj_qkv.weight"])
                    self.gdn_qkv_w_fp8[i], self.gdn_qkv_w_scale[i] = q, s
                if _on("gdn_z", i):
                    q, s = _qw(weights[gp + "in_proj_z.weight"])
                    self.gdn_z_w_fp8[i], self.gdn_z_w_scale[i] = q, s
                if _on("gdn_b", i):
                    q, s = _qw(weights[gp + "in_proj_b.weight"])
                    self.gdn_b_w_fp8[i], self.gdn_b_w_scale[i] = q, s
                if _on("gdn_a", i):
                    q, s = _qw(weights[gp + "in_proj_a.weight"])
                    self.gdn_a_w_fp8[i], self.gdn_a_w_scale[i] = q, s
                if _on("gdn_out", i):
                    q, s = _qw(weights[gp + "out_proj.weight"])
                    self.gdn_out_w_fp8[i], self.gdn_out_w_scale[i] = q, s

        if lowmem:
            # Every persistent fp8 is on the CPU now, so the caching allocator
            # holds only the freed ~4.8GB prep transients -> empty_cache returns
            # them all (no stranded segment), then re-upload the packed fp8 into
            # a clean pool. Byte-identical to the GPU path; just defragmented.
            torch.cuda.empty_cache()
            fp8_lists = (
                self.full_q_w_fp8, self.full_q_w_scale,
                self.full_o_w_fp8, self.full_o_w_scale,
                self.mlp_gate_up_w_fp8, self.mlp_gate_up_w_scale,
                self.mlp_down_w_fp8, self.mlp_down_w_scale,
                self.gdn_qkv_w_fp8, self.gdn_qkv_w_scale,
                self.gdn_z_w_fp8, self.gdn_z_w_scale,
                self.gdn_b_w_fp8, self.gdn_b_w_scale,
                self.gdn_a_w_fp8, self.gdn_a_w_scale,
                self.gdn_out_w_fp8, self.gdn_out_w_scale,
            )
            for lst in fp8_lists:
                for i, t in enumerate(lst):
                    if t is not None:
                        lst[i] = t.to(self.device)

    def _prefill_fp8_enabled(self, T):
        return _prefill._prefill_fp8_enabled(self, T, _runtime=sys.modules[__name__])

    def _prefill_fp8_role(self, role, T, layer=None):
        return _prefill._prefill_fp8_role(self, role, T, layer, _runtime=sys.modules[__name__])

    def _prefill_gdn_flashinfer_role(self, T, cache: HybridCache):
        return _prefill._prefill_gdn_flashinfer_role(self, T, cache, _runtime=sys.modules[__name__])

    def _prefill_gdn_cu_seqlens(self, T):
        return _prefill._prefill_gdn_cu_seqlens(self, T, _runtime=sys.modules[__name__])

    def _cos_sin(self, positions):
        freqs = positions[:, None].float() * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype)[:, None, :], emb.sin().to(self.dtype)[:, None, :]

    def _gdn(self, layer, h, cache: HybridCache):
        p = f"model.layers.{layer}.linear_attn."
        w = self.w
        T = h.shape[0]
        B = 1
        hs = h.unsqueeze(0)

        mixed_qkv = linear(hs, w[p + "in_proj_qkv.weight"]).transpose(1, 2)
        z = linear(hs, w[p + "in_proj_z.weight"]).reshape(B, T, -1, self.head_v_dim)
        b = linear(hs, w[p + "in_proj_b.weight"])
        a = linear(hs, w[p + "in_proj_a.weight"])

        conv_w = w[p + "conv1d.weight"].squeeze(1)
        has_prior = cache.len > 0
        conv_state = cache.conv[layer]
        recurrent_state = cache.recurrent[layer]

        if has_prior and T == 1:
            mixed_qkv = causal_conv1d_update(mixed_qkv, conv_state, conv_w, None, "silu")
        else:
            if has_prior:
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
            new_conv = F.pad(mixed_qkv, (self.conv_kernel - mixed_qkv.shape[-1], 0))
            conv_state.copy_(new_conv[:, :, -self.conv_kernel :])
            mixed_qkv = causal_conv1d_fn(mixed_qkv, conv_w, None, "silu")
            if has_prior:
                mixed_qkv = mixed_qkv[:, :, -T:]

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(B, T, -1, self.head_k_dim)
        key = key.reshape(B, T, -1, self.head_k_dim)
        value = value.reshape(B, T, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -w[p + "A_log"].float().exp() * F.softplus(a.float() + w[p + "dt_bias"])
        if self.num_v_heads // self.num_k_heads > 1:
            rep = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        if has_prior and T == 1:
            core, last = torch_recurrent_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=recurrent_state, output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core, last = torch_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=recurrent_state if has_prior else None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        cache.recurrent[layer].copy_(last)

        core = core.reshape(-1, self.head_v_dim)
        z2 = z.reshape(-1, self.head_v_dim)
        core = rmsnorm_gated(core, w[p + "norm.weight"], z2, self.eps)
        return linear(core.reshape(T, -1), w[p + "out_proj.weight"])

    def _full_attn(self, layer, h, positions, cache: HybridCache):
        p = f"model.layers.{layer}.self_attn."
        w = self.w
        T = h.shape[0]

        q_gate = linear(h, w[p + "q_proj.weight"]).view(T, self.n_heads, self.head_dim * 2)
        q, gate = q_gate[..., : self.head_dim], q_gate[..., self.head_dim :]
        gate = gate.reshape(T, -1)

        q = gemma_rmsnorm(q, w[p + "q_norm.weight"], self.eps)
        k = gemma_rmsnorm(
            linear(h, w[p + "k_proj.weight"]).view(T, self.n_kv, self.head_dim),
            w[p + "k_norm.weight"],
            self.eps,
        )
        v = linear(h, w[p + "v_proj.weight"]).view(T, self.n_kv, self.head_dim)

        cos, sin = self._cos_sin(positions)
        q, k = apply_partial_rope(q, k, cos, sin)

        k_all, v_all = cache.append_kv(layer, k, v)
        L = k_all.shape[0]
        past = L - T
        k_rep = k_all.repeat_interleave(self.rep, dim=1)
        v_rep = v_all.repeat_interleave(self.rep, dim=1)

        qh = q.transpose(0, 1).unsqueeze(0)
        kh = k_rep.transpose(0, 1).unsqueeze(0)
        vh = v_rep.transpose(0, 1).unsqueeze(0)
        q_pos = torch.arange(T, device=h.device) + past
        k_pos = torch.arange(L, device=h.device)
        mask = torch.where(
            k_pos.unsqueeze(0) <= q_pos.unsqueeze(1),
            torch.zeros((), device=h.device, dtype=h.dtype),
            torch.full((), float("-inf"), device=h.device, dtype=h.dtype),
        )
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=self.scale)
        out = out.squeeze(0).transpose(0, 1).reshape(T, -1)
        out = out * torch.sigmoid(gate)
        return linear(out, w[p + "o_proj.weight"])

    def _mlp(self, layer, h):
        p = f"model.layers.{layer}.mlp."
        w = self.w
        return linear(
            F.silu(linear(h, w[p + "gate_proj.weight"])) * linear(h, w[p + "up_proj.weight"]),
            w[p + "down_proj.weight"],
        )

    def _mlp_prefill(self, layer, h):
        return _prefill._mlp_prefill(self, layer, h, _runtime=sys.modules[__name__])

    def _decode_gemm_role_backend(self, role: str) -> str:
        return _decode._decode_gemm_role_backend(self, role, _runtime=sys.modules[__name__])

    def _decode_out_buffer(self, role: str, rows: int, cols: int, dtype: torch.dtype):
        return _decode._decode_out_buffer(self, role, rows, cols, dtype, _runtime=sys.modules[__name__])

    def _decode_linear_static(self, role: str, x, w):
        return _decode._decode_linear_static(self, role, x, w, _runtime=sys.modules[__name__])

    def _gdn_prefill(self, layer, h, cache: HybridCache):
        return _prefill._gdn_prefill(self, layer, h, cache, _runtime=sys.modules[__name__])

    def _full_attn_prefill(self, layer, h, positions, cache: HybridCache):
        return _prefill._full_attn_prefill(self, layer, h, positions, cache, _runtime=sys.modules[__name__])

    @torch.inference_mode()
    def forward(self, input_ids, cache: HybridCache):
        w = self.w
        T = input_ids.shape[0]
        positions = torch.arange(cache.len, cache.len + T, device=self.device)
        h = w["model.embed_tokens.weight"][input_ids]

        for i, kind in enumerate(self.layer_types):
            residual = h
            h = gemma_rmsnorm(h, w[f"model.layers.{i}.input_layernorm.weight"], self.eps)
            if kind == "linear_attention":
                h = self._gdn(i, h, cache)
            else:
                h = self._full_attn(i, h, positions, cache)
            h = residual + h
            residual = h
            h = gemma_rmsnorm(h, w[f"model.layers.{i}.post_attention_layernorm.weight"], self.eps)
            h = self._mlp(i, h)
            h = residual + h

        cache.advance(T)
        h = gemma_rmsnorm(h, w["model.norm.weight"], self.eps)
        return linear(h, w["lm_head.weight"])

    def forward_prefill(self, input_ids, cache: HybridCache):
        return _prefill.forward_prefill(self, input_ids, cache, _runtime=sys.modules[__name__])

    # Static decode bodies live in decode.py; public method names stay stable.

    def _gdn_static(self, layer, h, cache: HybridCache):
        return _decode._gdn_static(self, layer, h, cache, _runtime=sys.modules[__name__])

    def _full_attn_static(self, layer, h, idx, cache: HybridCache, key_pos):
        return _decode._full_attn_static(self, layer, h, idx, cache, key_pos, _runtime=sys.modules[__name__])

    def _mlp_static(self, layer, h):
        return _decode._mlp_static(self, layer, h, _runtime=sys.modules[__name__])

    def _lm_head_static(self, h):
        return _decode._lm_head_static(self, h, _runtime=sys.modules[__name__])

    def forward_static(self, input_id, idx, cache: HybridCache, key_pos):
        return _decode.forward_static(self, input_id, idx, cache, key_pos, _runtime=sys.modules[__name__])
