# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 model (mlx-lm module registered as ``inkling2``).

- Attention residuals: layers exchange a partial block sum, which becomes a
  completed block every ``n_layers_per_attn_res_block`` layers. Attention and
  MLP inputs are learned softmax mixtures over the RMS-normalized blocks.
- No RoPE: position comes from short causal convolutions and a relative bias
  over the last ``rel_extent`` keys. Every attention row has a sink logit.
- Routed experts keep the checkpoint's NVFP4 and MXFP8 codes in MLX's native
  carriers; the NVFP4 tensor scale is applied after the matmul.
- Looped checkpoints (``loop_config``) run the core layers several times per
  token. Every later pass restarts from the prelude output and reads the
  previous pass's blocks only through gated messages. Each layer visit owns
  its cache entry, so caches and draft taps count visits, not layers.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from . import fused_glue, kernels
from .loader import sanitize_weights
from .vision import VisionArgs, VisionTower

_NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
_MXFP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
# ModelOpt NVFP4 tensor scale: amax / (FP8 E4M3 max * FP4 E2M1 max).
_NVFP4_DENOMINATOR = 448.0 * 6.0
# The f32 value ``post_scale``'s Python-float multiply uses (TASK native-verify-glue-fusion-exact-a, R2).
_NVFP4_INV = mx.array([1.0 / _NVFP4_DENOMINATOR], dtype=mx.float32)


@dataclass
class TextArgs:
    hidden_size: int = 4608
    num_hidden_layers: int = 48
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 48
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 128000
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    local_layer_ids: list | None = None
    layer_types: list | None = None
    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 384
    num_experts_per_tok: int = 8
    intermediate_size: int = 2304
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    final_logit_softcapping: float = 30.0
    # Per-layer expert carrier: "nvfp4", "mxfp8" or "affine" (oQ output).
    expert_formats: list | None = None
    loop_config: dict | None = None

    @classmethod
    def from_dict(cls, params: dict) -> TextArgs:
        names = cls.__dataclass_fields__
        args = cls(**{k: v for k, v in params.items() if k in names})
        if "moe_intermediate_size" in params:
            args.intermediate_size = int(params["moe_intermediate_size"])
        if "conv_kernel_size" in params:
            args.sconv_kernel_size = int(params["conv_kernel_size"])
        return args

    def is_sliding(self, i: int) -> bool:
        if self.layer_types is not None:
            return self.layer_types[i] == "hybrid_sliding"
        if self.local_layer_ids is not None:
            return i in set(self.local_layer_ids)
        return bool((i + 1) % 6)

    @property
    def loop_core(self) -> range:
        loop = self.loop_config
        return range(loop["core_start"], loop["core_end"]) if loop else range(0)

    def layer_schedule(self) -> list[tuple[int, int]]:
        """``(layer, pass)`` for every layer visit in execution order."""
        n = self.num_hidden_layers
        if not self.loop_config:
            return [(i, 0) for i in range(n)]
        core = self.loop_core
        block = self.n_layers_per_attn_res_block
        passes = int(self.loop_config["num_passes"])
        if (
            not 0 < core.start < core.stop <= n
            or core.start % block
            or core.stop % block
            or passes < 2
        ):
            # The message bank is the blocks one pass writes, so the core must
            # start and end on attention-residual block boundaries.
            raise ValueError(f"Unsupported Inkling 2 loop_config: {self.loop_config}")
        return (
            [(i, 0) for i in range(core.start)]
            + [(i, p) for p in range(passes) for i in core]
            + [(i, 0) for i in range(core.stop, n)]
        )


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "inkling2"
    text_config: dict = field(default_factory=dict)
    vision_config: dict | None = None
    mtp_config: dict | None = None
    eos_token_id: Any = 200006
    image_token_id: int = 200054
    quantization: dict | None = None

    def __post_init__(self):
        self.text = TextArgs.from_dict(self.text_config or {})
        self.vision = (
            VisionArgs.from_dict(self.vision_config) if self.vision_config else None
        )


def _unit_rms(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


def _softcap(x: mx.array, cap: float) -> mx.array:
    return mx.tanh(x / cap) * cap


@mx.compile
def _l2_clip(x: mx.array, scale: mx.array, threshold: mx.array) -> mx.array:
    xf = x.astype(mx.float32) * scale
    norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
    return (xf * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(x.dtype)


@mx.compile
def _softcapped_swiglu(gate: mx.array, up: mx.array, gcap: mx.array, ucap: mx.array):
    dtype = gate.dtype
    gate = gate.astype(mx.float32)
    up = up.astype(mx.float32)
    out = mx.tanh(gate / gcap) * gcap * mx.sigmoid(gate) * (mx.tanh(up / ucap) * ucap)
    return out.astype(dtype)


def _gather_sort(x, indices):
    *_, m = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], indices[order], inv_order


def _scatter_unsort(x, inv_order, shape):
    return mx.unflatten(x[inv_order], 0, shape)


def expert_quant_spec(fmt) -> dict:
    """Normalize an expert carrier spec ("nvfp4", "mxfp8" or an oQ dict)."""
    if isinstance(fmt, dict):
        mode = fmt.get("mode", "affine")
        if mode in ("nvfp4", "mxfp8"):
            return expert_quant_spec(mode)
        return {
            "mode": mode,
            "group_size": int(fmt.get("group_size", 64)),
            "bits": int(fmt.get("bits", 4)),
        }
    if fmt == "nvfp4":
        return dict(_NVFP4)
    if fmt == "mxfp8":
        return dict(_MXFP8)
    raise ValueError(f"Unsupported Inkling 2 expert format: {fmt!r}")


def _expert_specs(args: TextArgs, quantization: dict | None, idx: int):
    """Carrier specs for layer ``idx``'s (w13, w2).

    A converted (oQ) checkpoint declares them in ``quantization``; the source
    checkpoint is NVFP4 except the last MXFP8 layers, and ``sanitize``
    re-checks that against the tensors it receives.
    """
    if quantization:
        default = {
            k: quantization[k]
            for k in ("group_size", "bits", "mode")
            if k in quantization
        }
        specs = []
        for which in ("w13", "w2"):
            entry = quantization.get(f"model.layers.{idx}.mlp.experts.{which}")
            specs.append(
                expert_quant_spec(entry if isinstance(entry, dict) else default)
            )
        return tuple(specs)
    if args.expert_formats:
        fmt = args.expert_formats[idx]
    else:
        fmt = "mxfp8" if idx >= args.num_hidden_layers - 8 else "nvfp4"
    return expert_quant_spec(fmt), expert_quant_spec(fmt)


class ExpertProj(nn.Module):
    """Stacked expert projection on an MLX quantized carrier.

    ``global_scale`` (NVFP4 only) is the per-expert tensor amax in MLX's
    convention; the source scale ``global_scale / (6 * 448)`` is applied after
    the matmul so the packed codes and E4M3 block scales stay unchanged.
    """

    def __init__(self, experts: int, out_dims: int, in_dims: int, spec: dict):
        super().__init__()
        self.mode = spec["mode"]
        self.bits = spec["bits"]
        self.group_size = spec["group_size"]
        packed_dims = in_dims * self.bits // 32
        groups = in_dims // self.group_size
        self.weight = mx.zeros((experts, out_dims, packed_dims), dtype=mx.uint32)
        if self.mode == "affine":
            self.scales = mx.zeros((experts, out_dims, groups), dtype=mx.bfloat16)
            self.biases = mx.zeros((experts, out_dims, groups), dtype=mx.bfloat16)
        else:
            self.scales = mx.zeros((experts, out_dims, groups), dtype=mx.uint8)
        if self.mode == "nvfp4":
            self.global_scale = mx.full((experts,), _NVFP4_DENOMINATOR, mx.float32)

    def to_quantized(self, **kwargs):
        # Already a quantized carrier; mlx-lm offers the per-path spec of a
        # converted checkpoint here, which __init__ has applied.
        return self

    def post_scale(self, idx):
        if self.mode != "nvfp4":
            return None
        return self.global_scale[idx] * (1.0 / _NVFP4_DENOMINATOR)

    def __call__(self, x, idx, sorted_indices, lhs_indices=None):
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.get("biases"),
            lhs_indices=lhs_indices,
            rhs_indices=idx,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )


class Inkling2Experts(nn.Module):
    """Routed experts. ``w13`` keeps the checkpoint's interleaved
    [gate0, up0, gate1, up1, ...] rows; the activation reads the even and odd
    columns."""

    def __init__(self, args: TextArgs, w13_spec: dict, w2_spec: dict):
        super().__init__()
        e, h, i = args.n_routed_experts, args.hidden_size, args.intermediate_size
        self.w13 = ExpertProj(e, 2 * i, h, w13_spec)
        self.w2 = ExpertProj(e, h, i, w2_spec)
        self._gcap = mx.array(args.mlp_gate_softcap, dtype=mx.float32)
        self._ucap = mx.array(args.mlp_up_softcap, dtype=mx.float32)

    def __call__(
        self, x: mx.array, inds: mx.array, weights: mx.array, verify: bool = False
    ) -> mx.array:
        xe = mx.expand_dims(x, (-2, -3))
        # ``verify`` (TASK native-mtp-verify-envelope-a, R1; the MTP verify
        # envelope only, L <= 8 rows): never sort. The sorted route switches
        # GatherQMM to a different (rhs-sorted) kernel at L * K >= 64 and adds
        # 2 ArgSort + 3 Gather per visit; unsorted, every (row, expert) pair is
        # the same per-row product the single-token decode step computes.
        do_sort = inds.size >= 64 and (not verify or _V_DEBUG_SORT)
        idx = inds
        inv = None
        if do_sort:
            xe, idx, inv = _gather_sort(xe, inds)
        lhs13 = lhs2 = None
        if (
            RUNTIME_PC_CUTS
            and RUNTIME_PC_CONST
            and not do_sort
            and (inds.shape[0] == 1 or verify)
        ):
            # Exact cut (TASK native-decode-primitive-cut-a, class "const"):
            # gather_qmm without lhs indices builds ``arange(prod(batch))
            # .reshape(batch)`` (uint32) on every call -- an Arange kernel per
            # projection, 96 per decode step. Pass the same values as an
            # evaluated constant instead: identical indices and dtype, so the
            # GatherQMM primitive and its result are unchanged.
            # Verify rows: ``arange(N).reshape(N, 1)`` / ``arange(N * K)
            # .reshape(N, K)``, the same values gather_qmm would build.
            lhs13 = _pc_lhs_indices(inds.shape[0], 1)
            lhs2 = _pc_lhs_indices(inds.shape[0], inds.shape[1])
        # Exact verify (TASK native-mtp-verify-bytes-a, R1): rows that picked the same
        # expert share one weight pass; every pair bit-equal to its gather_qmm product.
        dedup = (
            RUNTIME_V_DEDUP_EXPERTS
            and verify == "exact"
            and not do_sort
            and 1 < inds.shape[0] <= _VERIFY_MAX_ROWS
            and kernels.dedup_qmv_supported(self.w13, x)
            and kernels.dedup_qmv_supported(self.w2, x)
        )
        # TASK native-verify-gpu-residual-a, rung 2 / M1 (``RUNTIME_R2_SWIGLU_EPI``): the w13 qmv
        # and the swiglu in one launch on the single-token decode and the exact verify; it
        # implies ``g_moe`` below (bf16 x, N % 8 == 0, top_k <= 32, GPU). Prefill never gets here.
        r2_epi = (
            RUNTIME_R2_SWIGLU_EPI
            and RUNTIME_G_MOE
            and not do_sort
            and (dedup or (inds.shape[0] == 1 and not verify))
            and kernels.qmv_swiglu_supported(self.w13, x, inds.shape[1])
            and (self.w13.mode == "nvfp4" or RUNTIME_R2_SWIGLU_MXFP8)
        )
        if r2_epi:
            nv13 = self.w13.mode == "nvfp4"
            act = kernels.gather_qmv_swiglu(
                x, self.w13, idx, self.w13.global_scale if nv13 else None,
                _NVFP4_INV if nv13 else None, self._gcap, self._ucap,
            )
            g_moe = True
        else:
            if dedup:
                y = kernels.gather_qmv_dedup(x, self.w13, idx, x_per_pair=False)
            else:
                y = self.w13(xe, idx, do_sort, lhs13)
            # TASK native-verify-glue-fusion-exact-a, R2 (``RUNTIME_G_MOE``): single-token decode
            # and exact verify only (unsorted route); prefill and the generic verify keep stock.
            g_moe = (
                RUNTIME_G_MOE
                and not do_sort
                and (inds.shape[0] == 1 or verify == "exact")
                and kernels.moe_epi_supported(y, inds.shape[1])
            )
            if g_moe and self.w13.mode == "nvfp4":
                act = kernels.moe_swiglu_scaled(
                    y, idx, self.w13.global_scale, _NVFP4_INV, self._gcap, self._ucap
                )
            elif (
                RUNTIME_P_SWIGLU_V4
                and do_sort
                and not verify
                and inds.shape[0] > _COMPILED_MAX_TOKENS
                and kernels.prefill_moe_swiglu_v4_supported(y)
            ):
                # TASK native-prefill-glue-r2-c, R1 (``RUNTIME_P_SWIGLU_V4``): vectorized
                # uint4/uint2 fused post-scale + softcapped swiglu for sorted prefill MoE
                # (NVFP4 and MXFP8). Decode and verify never sort.
                nv13 = self.w13.mode == "nvfp4"
                act = kernels.prefill_moe_swiglu_v4(
                    y,
                    idx,
                    self.w13.global_scale if nv13 else None,
                    _NVFP4_INV if nv13 else None,
                    self._gcap,
                    self._ucap,
                )
            else:
                s13 = self.w13.post_scale(idx)
                if s13 is not None:
                    y = y * s13[..., None, None].astype(y.dtype)
                act = _softcapped_swiglu(y[..., 0::2], y[..., 1::2], self._gcap, self._ucap)
        if dedup:
            z = kernels.gather_qmv_dedup(
                act.reshape(-1, act.shape[-1]), self.w2, idx, x_per_pair=True
            )
        else:
            z = self.w2(act, idx, do_sort, lhs2)
        if (
            RUNTIME_P_FUSED_COMBINE
            and do_sort
            and not verify
            and inds.shape[0] > _COMPILED_MAX_TOKENS
            and kernels.moe_combine_supported(z, inds.shape[1])
        ):
            # Prefill combine (TASK native-prefill-moe-a, R1): un-sort + weighted top-k
            # sum in one kernel; see RUNTIME_P_FUSED_COMBINE. Decode and verify never sort.
            out = kernels.moe_combine_sorted(z, inv, weights, self.w2.post_scale(inds))
            return out if out.dtype == x.dtype else out.astype(x.dtype)
        if g_moe and z.dtype == x.dtype:
            nv = self.w2.mode == "nvfp4"
            return kernels.moe_combine_rows(
                z, weights, inds, self.w2.global_scale if nv else None,
                _NVFP4_INV if nv else None, x.dtype,
            )
        if do_sort:
            z = _scatter_unsort(z, inv, inds.shape)
        z = z.squeeze(-2)
        s2 = self.w2.post_scale(inds)
        if s2 is not None:
            weights = weights * s2
        out = mx.sum(z.astype(mx.float32) * weights[..., None], axis=-2)
        return out.astype(x.dtype)


class Inkling2MoE(nn.Module):
    def __init__(self, args: TextArgs, w13_spec: dict, w2_spec: dict):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.route_scale = args.route_scale
        self.router_weight = mx.zeros(
            (args.n_routed_experts, args.hidden_size), dtype=mx.float32
        )
        self.router_bias = mx.zeros((args.n_routed_experts,), dtype=mx.float32)
        self.experts = Inkling2Experts(args, w13_spec, w2_spec)

    def _router_prepare(self):
        """TASK native-verify-small-kernel-latency-a, R3: the router weight's BF16 copy, once, eagerly
        (outside any compiled trace), kept only when it is exactly the FP32 weight."""
        w = self.router_weight
        ent = _RW16.get(id(w))
        if ent is not None and ent[0] is w:
            return
        w16 = w.astype(mx.bfloat16)
        exact = mx.array_equal(w16.astype(mx.float32), w)
        mx.eval(exact, w16)
        _RW16[id(w)] = (w, w16 if bool(exact.item()) else None)

    def route(self, x: mx.array, exact: bool = False):
        if exact and x.shape[0] > 1:
            # Exact MTP verify (TASK native-mtp-exact-verify-a): each row's router logits
            # are the 1-row FP32 gemv's (an M = L gemm is not bit-equal to it).
            ent = _RW16.get(id(self.router_weight)) if RUNTIME_V_ROUTER_W16 else None
            if (
                ent is not None and ent[0] is self.router_weight and ent[1] is not None
                and mx.issubdtype(x.dtype, mx.floating)
            ):
                # TASK native-verify-small-kernel-latency-a, R3 (``RUNTIME_V_ROUTER_W16``).
                logits = kernels.multirow_gemv_router16(self.router_weight, ent[1], x)
            elif RUNTIME_G_FOLD and mx.issubdtype(x.dtype, mx.floating):
                # TASK native-verify-glue-fusion-exact-a, R4: the kernel widens the bf16 rows
                # in registers (exact, the AsType's values) instead of an AsType launch.
                logits = kernels.multirow_gemv(self.router_weight, x, widen=True)
            else:
                logits = kernels.multirow_gemv(self.router_weight, x.astype(mx.float32))
        else:
            logits = x.astype(mx.float32) @ self.router_weight.T
        return kernels.route_topk(
            logits, self.router_bias, self.top_k, self.route_scale
        )

    def __call__(self, x: mx.array, verify: bool = False) -> mx.array:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        inds, w = self.route(flat, verify == "exact")
        return self.experts(flat, inds, w, verify).reshape(shape)


class AttnResQuery(nn.Module):
    """Softmax over depth sources with learned queries (attention residual)."""

    def __init__(self, hidden: int, num_queries: int = 1):
        super().__init__()
        self.query = mx.zeros((num_queries, hidden), dtype=mx.float32)
        self.scale = hidden**-0.5

    def __call__(self, blocks: list, partial_n: mx.array) -> mx.array:
        """``blocks``/``partial_n`` are unit-RMS FP32 sources [B, L, H].

        Returns [B, L, Q, H] FP32 mixtures.
        """
        return kernels.attn_res_mix(blocks, partial_n, self.query, self.scale,
                                    regs=RUNTIME_V_ATTNRES_REGS)


def _loopmix_down(z, w16):
    """The fused down product of ``_mix_messages`` (R1 ``RUNTIME_V_LM_PERM``: the permuted copy)."""
    if RUNTIME_V_LM_PERM and len(w16) > 2 and w16[2] is not None:
        return kernels.loopmix_down_pair_perm(z, w16[0], w16[2])
    return kernels.loopmix_down_pair(z, w16[0])


def _gates_sgs():
    return 8 if RUNTIME_V_GATES_SGS8 else None


def _mix_messages(
    x, message, down, gain_forget, rows_cut=False, w16=None, rms_norm=None, dedup_x=False
):
    """Loop controllers: ``(1 - tanh(forget)) * x + tanh(gain) * message``.

    ``x`` and ``message`` are [N, B, L, H] FP32, one row per controlled input.
    ``down`` is [N, 2, H, r] (the x and message halves) and ``gain_forget``
    [N, r, 2H], both FP32 copies of BF16 weights. ``w16`` (TASK
    native-verify-loop-mix-exact-a, ``RUNTIME_V_MIX_BF16``): their BF16 copies
    ``([2N, H, r], [N, r, 2H])``, checked equal to them at preparation; the
    single-row decode and the exact verify then run both products through
    ``kernels.loopmix_gemv_t`` (bit-equal per row to MLX's FP32 gemv_t).
    """
    n, b, length, hidden = x.shape
    rows = b * length
    # TASK native-prefill-glue-b, R2: a prefill chunk (never decode / verify), see
    # ``RUNTIME_P_FUSED_MIX``.
    pf = (
        RUNTIME_P_FUSED_MIX
        and not rows_cut
        and length > _COMPILED_MAX_TOKENS
        and kernels.prefill_mix_supported(x, message)
    )
    # TASK native-verify-loop-mix-exact-a, R1: decode (one row) and exact verify only; the
    # prefill branch and the generic L-row verify (an M = L gemm) keep MLX's products.
    use16 = (
        RUNTIME_V_MIX_BF16
        and w16 is not None
        and not pf
        and (rows == 1 or rows_cut == "exact")
    )
    # Like the reference, the down projection takes BF16-rounded inputs,
    # accumulates in FP32 and rounds once. It runs as a batched matmul over
    # the halves: a single [rows, 2H] x [2H, r] matmul gets a row-count
    # dependent kernel, so prefill chunking would change the result.
    # TASK native-verify-glue-fusion-exact-a, R4 (``RUNTIME_G_FOLD``): the decode / exact verify
    # head (Concatenate + RMSNorm + AsType pair) as the prefill head kernel, one launch.
    g_head = (
        RUNTIME_G_FOLD
        and not pf
        and RUNTIME_PC_CUTS
        and RUNTIME_PC_RMS
        and (rows == 1 or rows_cut == "exact")
        and kernels.prefill_mix_supported(x, message)
    )
    if pf and RUNTIME_P_MIX_HEAD_OPT and kernels.prefill_mix_head_opt_supported(x, message):
        # TASK native-prefill-glue-r2-c, R4: vectorized float4 load/store + sliding x dedup
        # (prefill chunks only; decode and exact verify keep ``prefill_mix_head`` unchanged).
        z = kernels.prefill_mix_head_opt(x, message, dedup_x=dedup_x)
    elif pf or g_head:
        # Already BF16-rounded and laid out as the stock [2n, rows, H] stack.
        z = kernels.prefill_mix_head(x, message)
    elif RUNTIME_PC_CUTS and RUNTIME_PC_RMS and (length == 1 or rows_cut):
        # Exact cut (class "rms", single-token decode and, ``rows_cut``, the
        # L-row MTP verify envelope): rms_norm is per row,
        # so normalizing the stacked rows once equals stacking the two
        # normalized halves (2 RMSNorm -> 1).
        z = _unit_rms(mx.stack([x, message], axis=1))
    else:
        z = mx.stack([_unit_rms(x), _unit_rms(message)], axis=1)
    if rows_cut == "exact" and rows > 1:
        # Exact MTP verify (TASK native-mtp-exact-verify-a): every row runs the 1-row
        # decode's batched M = 1 products. ``[2n, L, 1, H] @ [2n, 1, H, r]`` keeps the
        # per-row gemv while the batch has two non-mergeable dims (n > 1); for n == 1
        # MLX folds the rows into one M = L gemm (not bit-equal), so those rows are
        # separate calls (R0: runs/native-mtp-exact-verify-a/r0/dense-probe2.json).
        if not g_head:
            z = z.astype(mx.bfloat16).astype(mx.float32)
        z = z.reshape(2 * n, rows, 1, hidden)
        if (
            use16
            and RUNTIME_G_LTAIL
            and kernels.loopmix_tail_supported(
                z.reshape(2 * n, rows, hidden), w16[0], w16[1], x, message
            )
        ):
            # TASK native-verify-glue-fusion-exact-b, R2 (``RUNTIME_G_LTAIL``): the tail in two
            # launches (down + half Sum + bf16 round trip; gain/forget + tanh mix).
            low = _loopmix_down(z.reshape(2 * n, rows, hidden), w16)
            return kernels.loopmix_gates_mix(low, w16[1], x, message, sgs=_gates_sgs())
        if use16:
            low = kernels.loopmix_gemv_t(z.reshape(2 * n, rows, hidden), w16[0])
        else:
            low = z @ down.reshape(2 * n, 1, hidden, -1)
        low = low.reshape(n, 2, rows, -1).sum(axis=1)
        low = low.astype(mx.bfloat16).astype(mx.float32)
        if use16:
            # Every row (and for n == 1 every per-row call) in one dispatch.
            gates = kernels.loopmix_gemv_t(low, w16[1])
        elif n > 1:
            gates = low.reshape(n, rows, 1, -1) @ gain_forget[:, None]
        else:
            gates = mx.concatenate(
                [mx.contiguous(low[:, r : r + 1]) @ gain_forget for r in range(rows)], axis=1
            )
        gates = gates.reshape(n, b, length, 2 * hidden)
        gain = mx.tanh(gates[..., :hidden])
        forget = mx.tanh(gates[..., hidden:])
        return (1.0 - forget) * x + gain * message
    if not (pf or g_head):
        z = z.astype(mx.bfloat16).astype(mx.float32).reshape(2 * n, rows, hidden)
    if use16 and RUNTIME_G_LTAIL and kernels.loopmix_tail_supported(z, w16[0], w16[1], x, message):
        # TASK native-verify-glue-fusion-exact-b, R2 (``RUNTIME_G_LTAIL``): single-token decode.
        low = _loopmix_down(z, w16)
        return kernels.loopmix_gates_mix(low, w16[1], x, message, sgs=_gates_sgs())
    if use16:
        low = kernels.loopmix_gemv_t(z, w16[0])
    else:
        low = z @ down.reshape(2 * n, hidden, -1)
    low = low.reshape(n, 2, rows, -1).sum(axis=1)
    low = low.astype(mx.bfloat16).astype(mx.float32)
    if pf:
        gates = low @ gain_forget
        if rms_norm is not None:
            w0, w1, w2, eps, out_dtype = rms_norm
            return kernels.prefill_mix_tail_rms(gates, x, message, w0, eps, out_dtype, w1, w2)
        return kernels.prefill_mix_tail(gates, x, message)
    if use16:
        gates = kernels.loopmix_gemv_t(low, w16[1]).reshape(n, b, length, 2 * hidden)
    else:
        gates = (low @ gain_forget).reshape(n, b, length, 2 * hidden)
    gain = mx.tanh(gates[..., :hidden])
    forget = mx.tanh(gates[..., hidden:])
    return (1.0 - forget) * x + gain * message


def _static_conv(x, w, state, scale, fuse=False, prefill=False):
    """Depthwise causal conv (taps: ``w[:, K-1]`` is the current token).

    Returns the output and the padded input window ``[state, x]``; its last
    ``K - 1`` rows are the next state.

    A tuple ``state`` (single-token decode, ``RUNTIME_PC_CUTS``) holds the
    ``K - 1`` previous rows as separate [B, 1, C] FP32 arrays; see
    ``_static_conv_rows``.

    ``prefill`` (a prefill chunk, T > ``_COMPILED_MAX_TOKENS``, never decode or verify):
    with ``RUNTIME_P_FUSED_CONV`` the conv is one ``kernels.prefill_static_conv`` pass and
    the returned "window" is only its last ``K - 1`` rows (the prefill caller's state cut).
    """
    if isinstance(state, tuple):
        if x.shape[1] > 1:
            return _static_conv_window(x, w, state, scale, fuse)
        return _static_conv_rows(x, w, state, scale)
    if (
        prefill
        and RUNTIME_P_FUSED_CONV
        and x.shape[1] > _COMPILED_MAX_TOKENS
        and kernels.prefill_conv_supported(x, state, w.shape[-1])
    ):
        out, nstate = kernels.prefill_static_conv(x, w, state, scale)
        return out, nstate
    xf = x.astype(mx.float32)
    k = w.shape[-1]
    xp = mx.concatenate([state, xf], axis=1)
    length = xf.shape[1]
    out = w[:, 0] * xp[:, 0:length]
    for j in range(1, k):
        out = out + w[:, j] * xp[:, j : j + length]
    # The reference rounds the depthwise conv to the weight dtype before the
    # residual add.
    out = (out.astype(w.dtype).astype(mx.float32) + xf) * scale
    return out.astype(x.dtype), xp


def _static_conv_rows(x, w, state, scale):
    """``_static_conv`` at one token over a row-tuple state.

    VERDICT candidate (TASK native-decode-primitive-cut-a, class "conv",
    default ON under ``RUNTIME_PC_CUTS``): the window ``[state, x]`` was a
    Concatenate kernel, the FP32 cast of ``x`` a standalone AsType (its result
    fed the concat), and the next state a ``[:, -3:] * 1.0`` copy kernel -- 3
    launches per conv, 192 convs per decode step. Here row ``j`` of the window
    is ``state[j]`` (``j < K - 1``) or ``xf``, so the same products are summed
    in the same order and dtype (bit-identical), the cast fuses into the conv
    kernel, and the next state is the tuple ``(*state[1:], xf)`` -- no concat,
    no copy (``xf`` is written as one more output of the fused kernel).
    """
    if RUNTIME_G_CONVF and kernels.conv_fused_supported(x, state, w.shape[-1]):
        # TASK native-verify-glue-fusion-exact-a, R3 (``RUNTIME_G_CONVF``).
        y, xp = kernels.conv_fused(x, w, state, scale)
        return y, tuple(xp[:, j : j + 1] for j in range(1, w.shape[-1]))
    xf = x.astype(mx.float32)
    rows = (*state, xf)
    k = w.shape[-1]
    wt = _pc_f32(w)
    out = wt[:, 0] * rows[0]
    for j in range(1, k):
        out = out + wt[:, j] * rows[j]
    out = (out.astype(w.dtype).astype(mx.float32) + xf) * scale
    return out.astype(x.dtype), rows[1:]


def _static_conv_window(x, w, state, scale, fuse=False):
    """``_static_conv`` for an L-row verify (L > 1) over a row-tuple state.

    VERDICT candidate (TASK native-mtp-verify-envelope-a, R1; only the MTP verify
    envelope reaches it): the window ``[state rows, x]`` is one Concatenate of the
    ``K - 1`` state rows and the FP32 ``x`` (the generic path concatenated a
    [1, K-1, C] state that the caller had first concatenated from the rows), and
    the taps are the once-made FP32 copies (``_pc_f32``; BF16 -> FP32 is exact).
    Same products, same order, same rounding point as ``_static_conv``, so the
    output is bit-identical to it. Returns the window itself: the caller keeps
    row views of it as the next state and as the rollback source (no copies).
    """
    k = w.shape[-1]
    length = x.shape[1]
    if fuse and RUNTIME_G_CONVF and kernels.conv_fused_supported(x, state, k):
        # TASK native-verify-glue-fusion-exact-a, R3 (``RUNTIME_G_CONVF``).
        return kernels.conv_fused(x, w, state, scale)
    if fuse and RUNTIME_G_CONV and kernels.conv_window_supported(x, state):
        # TASK native-decode-glue-fusion-exact-a, R3 (``RUNTIME_G_CONV``): the window in one
        # copy launch; ``xf`` is its last L rows (the same FP32 values the AsType made).
        xp = kernels.conv_window(x, state)
        xf = xp[:, k - 1 :]
    else:
        xf = x.astype(mx.float32)
        xp = mx.concatenate([*state, xf], axis=1)
    wt = _pc_f32(w)
    out = wt[:, 0] * xp[:, 0:length]
    for j in range(1, k):
        out = out + wt[:, j] * xp[:, j : j + length]
    out = (out.astype(w.dtype).astype(mx.float32) + xf) * scale
    return out.astype(x.dtype), xp


def _dynamic_conv_window(x, dyn, static_w, state, heads, scale, fuse=False):
    """``_dynamic_conv`` for an L-row verify over a row-tuple state (exact; see
    ``_static_conv_window``). Returns the output and the window."""
    b, length, c = x.shape
    k = static_w.shape[0]
    if fuse and RUNTIME_G_CONVF and kernels.conv_fused_supported(x, state, k):
        # TASK native-verify-glue-fusion-exact-a, R3 (``RUNTIME_G_CONVF``).
        return kernels.conv_fused(x, static_w, state, scale, dyn=dyn, heads=heads)
    if fuse and RUNTIME_G_CONV and kernels.conv_window_supported(x, state):
        # TASK native-decode-glue-fusion-exact-a, R3 (``RUNTIME_G_CONV``).
        xp = kernels.conv_window(x, state)
        xf = xp[:, k - 1 :]
    else:
        xf = x.astype(mx.float32)
        xp = mx.concatenate([*state, xf], axis=1)
    dyn = dyn.astype(mx.float32).reshape(b, length, heads, 1, k)
    sw = _pc_f32(static_w)
    out = None
    for lag in range(k):
        start = k - 1 - lag
        window = xp[:, start : start + length].reshape(b, length, heads, c // heads)
        sw_lag = sw[lag : lag + 1] if RUNTIME_G_VIEWS else sw[lag]  # R1: view, not Gather
        tap = sw_lag.reshape(heads, c // heads) + dyn[..., lag]
        term = window * tap
        out = term if out is None else out + term
    out = (out.reshape(b, length, c) + xf) * scale
    return out.astype(x.dtype), xp


def _dynamic_conv_rows(x, dyn, static_w, state, heads, scale):
    """``_dynamic_conv`` at one token over a row-tuple state (exact; see
    ``_static_conv_rows``): the lag-``lag`` window row is ``rows[K-1-lag]``."""
    k = static_w.shape[0]
    if RUNTIME_G_CONVF and kernels.conv_fused_supported(x, state, k):
        # TASK native-verify-glue-fusion-exact-a, R3 (``RUNTIME_G_CONVF``).
        y, xp = kernels.conv_fused(x, static_w, state, scale, dyn=dyn, heads=heads)
        return y, tuple(xp[:, j : j + 1] for j in range(1, k))
    xf = x.astype(mx.float32)
    b, length, c = xf.shape
    rows = (*state, xf)
    dyn = dyn.astype(mx.float32).reshape(b, length, heads, 1, k)
    sw = _pc_f32(static_w)
    out = None
    for lag in range(k):
        window = rows[k - 1 - lag].reshape(b, length, heads, c // heads)
        sw_lag = sw[lag : lag + 1] if RUNTIME_G_VIEWS else sw[lag]  # R1: view, not Gather
        tap = sw_lag.reshape(heads, c // heads) + dyn[..., lag]
        term = window * tap
        out = term if out is None else out + term
    out = (out.reshape(b, length, c) + xf) * scale
    return out.astype(x.dtype), rows[1:]


def _dynamic_conv(x, dyn, static_w, state, heads, scale, fuse=False, prefill=False):
    """Per-token taps ``static_w[lag] + dyn[head, lag]`` over k/v channels.
    ``prefill``: see ``_static_conv`` (one ``kernels.prefill_dynamic_conv`` pass)."""
    if isinstance(state, tuple):
        if x.shape[1] > 1:
            return _dynamic_conv_window(x, dyn, static_w, state, heads, scale, fuse)
        return _dynamic_conv_rows(x, dyn, static_w, state, heads, scale)
    if (
        prefill
        and RUNTIME_P_FUSED_CONV
        and x.shape[1] > _COMPILED_MAX_TOKENS
        and kernels.prefill_conv_supported(x, state, static_w.shape[0])
    ):
        out, nstate = kernels.prefill_dynamic_conv(x, dyn, static_w, state, heads, scale)
        return out, nstate
    xf = x.astype(mx.float32)
    b, length, c = xf.shape
    k = static_w.shape[0]
    xp = mx.concatenate([state, xf], axis=1)
    dyn = dyn.astype(mx.float32).reshape(b, length, heads, 1, k)
    out = None
    for lag in range(k):
        start = k - 1 - lag
        window = xp[:, start : start + length].reshape(b, length, heads, c // heads)
        tap = static_w[lag].reshape(heads, c // heads) + dyn[..., lag]
        term = window * tap
        out = term if out is None else out + term
    out = (out.reshape(b, length, c) + xf) * scale
    return out.astype(x.dtype), xp


class Inkling2Attention(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        self.sliding = args.is_sliding(layer_idx)
        self.head_dim = args.swa_head_dim if self.sliding else args.head_dim
        self.n_heads = (
            args.swa_num_attention_heads if self.sliding else args.num_attention_heads
        )
        self.n_kv = (
            args.swa_num_key_value_heads if self.sliding else args.num_key_value_heads
        )
        self.window = args.sliding_window_size if self.sliding else 0
        self.rel_extent = args.sliding_window_size if self.sliding else args.rel_extent
        self.d_rel = args.d_rel
        self.scale = self.head_dim**-0.5
        self.log_floor = None if self.sliding else args.log_scaling_n_floor
        self.log_alpha = args.log_scaling_alpha
        self.conv_k = args.sconv_kernel_size
        h = args.hidden_size
        dq = self.n_heads * self.head_dim
        self.dkv = self.n_kv * self.head_dim
        dr = self.n_heads * self.d_rel
        if self.sliding:
            # q | k | v | r | gate | sink share one input.
            splits = (dq, self.dkv, self.dkv, dr, dq, self.n_heads)
            self.in_proj = nn.Linear(h, sum(splits), bias=False)
            self.k_conv = mx.zeros((self.dkv, self.conv_k))
            self.v_conv = mx.zeros((self.dkv, self.conv_k))
        else:
            # q | r | gate | sink from the q input; k and v (plus their dynamic
            # conv taps) from their own attention-residual inputs.
            splits = (dq, dr, dq, self.n_heads)
            self.q_proj = nn.Linear(h, sum(splits), bias=False)
            self.k_proj = nn.Linear(h, self.dkv + self.n_kv * self.conv_k, bias=False)
            self.v_proj = nn.Linear(h, self.dkv + self.n_kv * self.conv_k, bias=False)
            self.k_static = mx.zeros((self.conv_k, self.dkv))
            self.v_static = mx.zeros((self.conv_k, self.dkv))
        self._cuts = list(_cumsum(splits[:-1]))
        self.o_proj = nn.Linear(dq, h, bias=False)
        self.q_scale = mx.ones((self.n_heads, self.head_dim))
        self.r_scale = mx.ones((self.n_heads, self.d_rel))
        self.rel_proj = mx.zeros((self.d_rel, self.rel_extent))
        self._qk_clip = mx.array(args.qk_l2_clip_threshold, dtype=mx.float32)
        self._r_clip = mx.array(args.rel_l2_clip_threshold, dtype=mx.float32)
        self._one = mx.array(1.0, dtype=mx.float32)
        self._sconv_scale = 1.0 / math.sqrt(self.conv_k + 1)
        self._dconv_scale = 1.0 / math.sqrt(2 * self.conv_k + 1)

    def log_tau(self, kv, length: int):
        """Query/relative-state log scaling for long positions (full layers)."""
        if self.log_floor is None:
            return None
        offset = kv.offset if kv is not None else 0
        if isinstance(offset, mx.array):
            offset = offset.reshape(-1, 1)
        pos = mx.arange(length) + offset
        tau = 1.0 + self.log_alpha * mx.log(
            mx.maximum((pos + 1).astype(mx.float32) / self.log_floor, 1.0)
        )
        return tau.reshape(-1, length, 1, 1)

    def _lin(self, mod, x, exact):
        """``mod(x)``; the exact MTP verify (``exact``, b == 1, L > 1 rows) takes the
        multi-row gemv, bit-equal per row to the 1-row decode's gemv."""
        if exact and x.shape[0] == 1 and x.shape[1] > 1:
            return kernels.multirow_gemv(mod.weight, _first(x))[None]
        return mod(x)

    def project(self, xq, xk, xv, ks, vs, tau, x3=None, exact=False):
        """Projections, short convs and clips. Returns head-major q/k/v, the
        relative bias [B, L, H, R], gate, sink and the next conv states.
        ``exact``: the exact MTP verify (TASK native-mtp-exact-verify-a)."""
        b, length, _ = xq.shape
        dkv = self.dkv
        # TASK native-prefill-glue-a, R1: a prefill chunk (never decode / verify, <= 8 rows).
        pf = length > _COMPILED_MAX_TOKENS and not exact
        if self.sliding:
            if xk is None:
                q, k, v, r, gate, sink = mx.split(
                    self._lin(self.in_proj, xq, exact), self._cuts, axis=-1
                )
            else:
                # Looped passes give q, k and v their own inputs; one stacked
                # projection serves all three.
                # ``x3`` (class "rms") is that concatenation, already built.
                xs = x3 if x3 is not None else mx.concatenate([xq, xk, xv], axis=0)
                w_in = self.in_proj.weight
                if (
                    RUNTIME_V_INPROJ_WIDE
                    and b == 1
                    and (length == 1 or exact)
                    and kernels.wide_gemv_supported(w_in, xs.reshape(3 * length, -1))
                ):
                    # TASK native-verify-loop-mix-exact-a, R2: the decode's M = 3 call
                    # (MLX gemv_wide kl32) and the exact verify's per-row copies of it as
                    # one dispatch over all 3L vectors, each bit-equal to that call.
                    proj = kernels.wide_gemv(w_in, xs.reshape(3 * length, -1)).reshape(
                        3, length, -1
                    )
                elif exact and length > 1:
                    # The decode's [3, 1, H] @ W.T is an M = 3 gemm; only the same
                    # call per row reproduces it (R0: dense-probe3.json).
                    # Contiguous [3, 1, H] per row, so MLX folds it into the same M = 3
                    # gemm as the decode (a strided slice would take a batched gemv).
                    proj = mx.concatenate(
                        [self.in_proj(mx.contiguous(xs[:, t : t + 1])) for t in range(length)],
                        axis=1,
                    )
                else:
                    proj = self.in_proj(xs)
                pq, pk, pv = mx.split(proj, 3, axis=0)
                q, _, _, r, gate, sink = mx.split(pq, self._cuts, axis=-1)
                k = pk[..., self._cuts[0] : self._cuts[1]]
                v = pv[..., self._cuts[1] : self._cuts[2]]
            k, ks = _static_conv(k, self.k_conv, ks, self._sconv_scale, exact, pf)
            v, vs = _static_conv(v, self.v_conv, vs, self._sconv_scale, exact, pf)
        else:
            q, r, gate, sink = mx.split(self._lin(self.q_proj, xq, exact), self._cuts, axis=-1)
            kp = self._lin(self.k_proj, xk, exact)
            vp = self._lin(self.v_proj, xv, exact)
            k, ks = _dynamic_conv(
                kp[..., :dkv],
                kp[..., dkv:],
                self.k_static,
                ks,
                self.n_kv,
                self._dconv_scale,
                exact,
                pf,
            )
            v, vs = _dynamic_conv(
                vp[..., :dkv],
                vp[..., dkv:],
                self.v_static,
                vs,
                self.n_kv,
                self._dconv_scale,
                exact,
                pf,
            )
        q = q.reshape(b, length, self.n_heads, self.head_dim)
        k = k.reshape(b, length, self.n_kv, self.head_dim)
        r = r.reshape(b, length, self.n_heads, self.d_rel)
        # TASK native-prefill-glue-b, R3: the same exact clips / v norm on a prefill chunk
        # (``RUNTIME_P_FUSED_EPI``).
        p_epi = RUNTIME_P_FUSED_EPI and pf
        if (
            ((RUNTIME_G_CLIP and (length == 1 or exact)) or p_epi)
            and (tau is None or tau.size == length)
            and kernels.l2_clip_fused_supported(q, self.q_scale)
            and kernels.l2_clip_fused_supported(k, self._one)
            and kernels.l2_clip_fused_supported(r, self.r_scale)
        ):
            # TASK native-decode-glue-fusion-exact-a, R1: each clip (and the full layers'
            # tau epilogue) in one exact launch instead of four (see ``RUNTIME_G_CLIP``).
            q = kernels.l2_clip_fused(q, self.q_scale, self._qk_clip, tau)
            k = kernels.l2_clip_fused(k, self._one, self._qk_clip)
            r = kernels.l2_clip_fused(r, self.r_scale, self._r_clip, tau)
            tau = None
        else:
            q = _l2_clip(q, self.q_scale, self._qk_clip)
            k = _l2_clip(k, self._one, self._qk_clip)
            r = _l2_clip(r, self.r_scale, self._r_clip)
        if (RUNTIME_G_RMS and (length == 1 or exact)) or p_epi:
            # TASK native-decode-glue-fusion-exact-a, R2 (``RUNTIME_G_RMS``).
            v = kernels.rms_norm_fused(
                v.reshape(b, length, self.n_kv, self.head_dim), None, 1e-6, xq.dtype, mx.float32
            )
        else:
            v = _unit_rms(v.reshape(b, length, self.n_kv, self.head_dim).astype(mx.float32))
            v = v.astype(xq.dtype)
        if tau is not None:
            q = (q.astype(mx.float32) * tau).astype(q.dtype)
            r = (r.astype(mx.float32) * tau).astype(r.dtype)
        rel = r @ self.rel_proj.astype(r.dtype)
        return (
            q.transpose(0, 2, 1, 3),
            k.transpose(0, 2, 1, 3),
            v.transpose(0, 2, 1, 3),
            rel,
            gate,
            sink,
            ks,
            vs,
        )

    def attend(self, q, k, v, rel, sink, kv):
        if kv is not None:
            k, v = kv.update_and_fetch(k, v)
        left_padding = getattr(kv, "left_padding", None) if kv is not None else None
        return kernels.banded_sink_attention(
            q,
            k,
            v,
            rel,
            sink,
            scale=self.scale,
            window=self.window,
            left_padding=left_padding,
        )

    def output(self, out, gate, exact=False, prefill=False):
        if exact and out.ndim == 3:
            # TASK native-verify-glue-fusion-exact-b, R1a (``RUNTIME_G_XGATE``): the exact verify's
            # attention pass 2 already applied the gate below ([1, L, Hq * D], gate dtype).
            return self._lin(self.o_proj, out, exact)
        b, _, length, _ = out.shape
        if prefill and RUNTIME_P_FUSED_EPI and kernels.prefill_gate_out_supported(out, gate):
            # TASK native-prefill-glue-b, R3: transpose copy + sigmoid gate + casts in one pass.
            return self._lin(self.o_proj, kernels.prefill_gate_out(out, gate), exact)
        out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        out = (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(
            gate.dtype
        )
        return self._lin(self.o_proj, out, exact)


def _cumsum(xs):
    total = 0
    for x in xs:
        total += x
        yield total


# Inputs up to this many tokens per row (decode and speculative verify) run
# the layer through compiled stages; longer prefill chunks stay eager, since
# every new chunk length would otherwise retrace all layers.
_COMPILED_MAX_TOKENS = 16

# TASK native-decode-graph-scope-c, Rung A (VERDICT candidate): wrap one
# single-token decode visit in two compiled envelopes — projections, short
# convs and clips plus the fixed-capacity KV publish on the query side, and
# o-proj, residuals, the MoE and the loop messages on the output side — with
# attention itself still eager (its mask shapes depend on the valid prefix
# length; compiling it is Rung B). Off restores the tip compiled-_pre/_post
# path for the paired A/B. The judge passes no flag, so the default ships ON.
RUNTIME_S_COMPILED_DECODE = True
# Rung B (VERDICT REJECTED, measured 2026-11-24): whole-visit compiled
# envelope for the sliding layers (attention inside, fixed 1024-key eager
# window read). Measured SLOWER than Rung A and tip — construct 2.37 ms and
# eval 18.58 ms vs tip 2.19/17.79 — because the eager per-visit 8 MB window
# materialization plus re-deriving ``_pre`` inside the envelope (the KV
# publish needs its k/v first) costs more than the glue fusion saves. Kept
# behind a default-OFF switch for the record; Rung A is the candidate.
RUNTIME_T_WHOLE_VISIT = False
# Diagnostic toggle for the Rung A bisection harness (default: the candidate
# path). "full" (both envelopes), "pre" (compiled pre, tip attend+post),
# "post" (tip pre+attend, compiled post).
_S_DEBUG_MODE = "full"
# TASK native-decode-primitive-cut-a: exact per-step primitive cuts on the
# single-token decode path (VERDICT docstrings at each site). Off restores the
# ba43d049 decode graph byte-for-byte; prefill (length > 1) never reads it.
# VERDICT candidate (measured 2026-11-24, M5 Ultra, e1k mid-decode step):
# kernel-launching primitives 4296 -> 3197 (-25.6%; conv -560, const -159,
# wcast -232, rms -148), host async_eval 16.25 -> 15.01 ms; full-vocab logits
# bit-equal over 24 steps (p1024, e1k); tokens identical on p1024/p4096/
# p16384 x128, e1k x256, e100k x64; paired AB BA AB BA AB TPOT -7.37% e1k /
# -4.65% e100k, every pair positive, e1k TTFT +0.42% faster.
RUNTIME_PC_CUTS = True
# Per-class switches under the master (census attribution only).
# "conv": row-tuple conv states (``_static_conv_rows``/``_dynamic_conv_rows``).
# "const": per-step constants -- gather_qmm lhs indices and ``log_tau``.
RUNTIME_PC_CONV = True
RUNTIME_PC_CONST = True
# "rms": one per-row norm over already-stacked looped inputs (``_pre``,
# ``_mix_messages``) instead of a norm per input plus a concat.
RUNTIME_PC_RMS = True

# TASK native-mtp-verify-envelope-a, R1: the L-row MTP verify envelope
# (``Inkling2Layer._verify_step``). Reached only when the MTP loop calls the
# forward with ``verify=True``; off (or ``native`` runtime
# ``{"mtp_envelope": False}``) restores the unit-1 generic L > 1 verify.
RUNTIME_V_VERIFY_ENVELOPE = True
_VERIFY_MAX_ROWS = 8
# TASK native-verify-build-pipeline-a, R1: split submission of the exact MTP verify. After every
# ``_V_SPLIT_VISITS`` layer visits of an exact verify forward (``verify == "exact"``, one batch row,
# L > 1 rows) the running hidden state is submitted with ``mx.async_eval``, so the GPU runs the
# verify's first visits right behind the draft while the host is still building the later ones
# (R0: about 1.3 ms of GPU idle per e1k cycle between the draft and the verify, measured by a
# reorder oracle, runs/native-verify-build-pipeline-a/r0/price.json). Same graph, same kernels;
# only command-buffer boundaries move. Split points sit between layer calls, so no ``mx.compile``
# region spans one. Prefill (``verify`` False), the single-token decode and the generic verify
# never reach it. Eager: flipping it takes effect on the next verify (``set_verify_split``).
# VERDICT candidate default ON (R1, measured 2026-11-25, M5 Ultra, MLX 0.32.4,
# runs/native-verify-build-pipeline-a/r1/): 26 verify cycles (e1k, e100k) x N in {4, 8, 12, 24} x 677
# arrays (logits, taps, every visit's K/V rows, every conv-state row) array_equal to the switch off;
# 36 decode steps array_equal; tokens x128 identical (MTP off, MTP on off/on). Pre-registered sweep,
# paired AB BA AB BA AB, e1k TPOT/256 median gain (all 5/5 pairs positive, guards held):
# N = 4 +7.56 % (10.157 -> 9.392 ms; e100k TPOT/128 +5.75 %; TTFT -0.24 %), N = 8 +7.37 %,
# N = 12 +7.07 %, N = 24 +5.44 %. Picked N = 4: e1k cycle 18.70 -> 17.30 ms (the R0 oracle's
# perfect-overlap price was 1.31 ms). Kill switch: ``set_verify_split(False)``.
RUNTIME_V_SPLIT_SUBMIT = True
_V_SPLIT_VISITS = 4
# TASK native-mtp-exact-verify-a, R1b: the exact verify's attention through
# ``kernels.verify_attention_exact`` (copies of MLX's 2-pass decode SDPA, per-row sinks,
# key counts and masks). MLX 0.32.4 on this host runs the single-token decode SDPA (24 q
# heads, 8 KV heads) as 2-pass with 128 blocks once a row has >= 1024 keys and as 1-pass
# below; measured bit-equal for every N in 1024..110000, full and sliding, 3 rows
# (runs/native-mtp-exact-verify-a/r1b/attn-blocks*.json). Rows below 1024 keys (never in
# the frozen workload, whose prompts are >= 1024 tokens) keep the per-row decode call.
# VERDICT candidate (R1b).
RUNTIME_V_XATTN = True
_XATTN_MIN_KEYS = 1024
_XATTN_BLOCKS = 128
# TASK native-verify-attention-exact-a, R1: pass 1 of ``kernels.verify_attention_exact`` with the
# L verify rows of one (KV head, block) in one threadgroup (GQA * L simdgroups) instead of L
# threadgroups, so a full layer's K/V block is streamed once per verify, not once per row. Same
# per-simdgroup code, keys, block mapping and pass 2: bit-identical output
# (runs/native-verify-attention-exact-a/r1/). Off restores the unit-3 grid. Eager (outside the
# compiled closures), so flipping it takes effect on the next verify. VERDICT candidate (R1).
RUNTIME_V_XATTN_ROWS = True
# TASK native-verify-attention-e100k-a, R1: the full-attention (window 0) verify visits run pass 1 of
# ``kernels.verify_attention_exact`` as ``_XATTN_PASS1_ROWS_XR`` -- TK = 8 keys per register tile and
# their ``simd_sum``s as one transpose-reduce on ``simd_sum``'s own xor 1, 2, 4, 8, 16 tree (probed on
# the device: ``kernels.xattn_xr_supported``). Every per-key arithmetic step, the key order, the block
# mapping and pass 2 are unchanged: bit-identical (runs/native-verify-attention-e100k-a/r0/, r1/). The
# TASK's name is kept: its threadgroup-staging variants were exact but slower (R0), the winning lever
# is the reduction. Sliding visits, prefill, the 1-row decode and the draft are untouched. Off restores
# the R1 kernel of TASK native-verify-attention-exact-a. Eager, read per call. VERDICT candidate (R1).
RUNTIME_V_XATTN_STAGE = True
# TASK native-mtp-verify-bytes-a, R1: the exact verify's routed experts through
# ``kernels.gather_qmv_dedup`` ("tile": MLX 0.32.4's per-pair fp gather qmv body, tile-major
# dispatch, so the 30-32% of (row, expert) pairs that repeat an expert another verify row
# already picked re-read its weight tiles from cache; R0 unique fractions 0.70 / 0.68 at e1k /
# e100k, depth 2). Every pair array_equal to its own ``gather_qmm`` product (864 real visits,
# L = 2/3/4); verify logits/KV/conv/rollback array_equal to sequential decode (18 cycles,
# e1k/e10k/e100k). One recorded L = 3 cycle's 48 expert blocks 6.36 -> 5.28 ms.
# VERDICT candidate default ON (R1, paired AB BA AB BA AB, runs/native-mtp-verify-bytes-a/r1/
# paired-ab.json): TPOT e1k/256 14.35 -> 13.73 ms (+4.29% median, 5/5 pairs positive), e100k/128
# 18.50 -> 17.98 ms (+2.78%, 5/5), e1k TTFT/64 -0.40%; tokens identical in every run.
# Kill switch: ``set_verify_dedup(model, False)`` (drops the compiled verify traces).
RUNTIME_V_DEDUP_EXPERTS = True
# Attribution toggle (R1 harness only; the shipped envelope never sorts):
# sorted MoE route inside the verify envelope. Flipping it needs
# ``layer._build_compiled()`` (the choice is traced into the envelope).
_V_DEBUG_SORT = False
# TASK native-prefill-moe-a, R1: the sorted prefill route's combine (``_scatter_unsort``
# gather + FP32 weighted top-k sum + cast, five kernels) through one
# ``kernels.moe_combine_sorted`` kernel. Reached only when the experts sort (prefill,
# rows * top_k >= 64), ``verify`` is false and rows > ``_COMPILED_MAX_TOKENS``; decode,
# MTP verify and short compiled chunks keep the stock ops byte for byte.
# VERDICT candidate default ON (R1, measured 2026-11-24, M5 Ultra, MLX 0.32.4): expert output
# array_equal to stock on all 48 real visits at S = 10k and 98k (e100k chunks), so error vs an
# FP32 reference of the dequantized expert product is 1.0x stock; combine 63-69 -> 4.4-5.1 ms
# and expert path 209-210 -> 163 ms per 2048-token chunk (-21.7/-22.5%; r1/exact-op.json);
# tokens identical on p1024/p4096/p16384 x128, e10k x64, e100k x32, MTP-on == MTP-off on
# e1k/o1024; native_semantic 7/7; paired AB BA AB BA AB TTFT e100k 31.27 -> 29.36 s (-6.12%,
# 5/5 pairs), e10k -7.42%, e1k -5.15%, e1k TPOT/128 flat (r1/paired-ab.json). Kill switch: False.
RUNTIME_P_FUSED_COMBINE = True

# TASK native-decode-glue-fusion-exact-a, R1: the L2 clips of q, k and r (and the full layers'
# tau scaling of q and r) through ``kernels.l2_clip_fused``: one launch per clip instead of four
# (Compiled cast*scale, Multiply, Sum, Compiled epilogue), 144 clips per decode step / exact
# verify. Reached only by the single-token decode (length == 1) and the exact MTP verify
# (``project(..., exact=True)``); prefill chunks and the generic verify keep the stock ops.
# The kernel copies MLX 0.32.4's per-element math and row-reduction order (row_reduce_simple
# for D = 128, row_reduce_small for D = 16), so every output is array_equal to stock (R1 probe:
# 480/480 synthetic cases incl. strided views and the tau epilogue,
# runs/native-decode-glue-fusion-exact-a/r1/clip-probe.json). Kill switch: False (then rebuild
# the compiled traces, ``set_glue_fusion``).
# VERDICT (R1 v1, REJECTED 2026-11-25): the first kernel addressed every element through
# ``elem_to_loc`` (64-bit div/mod per element); verify GPU time rose 20.31 -> 20.63 ms
# (one-command-buffer timing, r1/gpu1cb-clip-*.json) and the paired protocol failed (TPOT
# e1k -0.23% / e100k -0.64% median, r1/paired-ab.json). R1b (shipped): 32-bit row base from
# the view's strides; GPU 20.35 -> 20.05 ms, still 480/480 array_equal (r1/clip-probe-v2.json).
# VERDICT candidate default ON with ``RUNTIME_G_RMS`` (R1b + R2 batch, measured 2026-11-25,
# M5 Ultra, MLX 0.32.4): exact verify 4098 -> 3300 kernel primitives; one-command-buffer GPU time
# per depth-2 verify 20.33 -> 19.56 ms (e1k); logits, taps, KV rows and all conv-state rows
# array_equal over 26 verify cycles (e1k + e100k), MTP-off tokens identical
# (r1/check-clip-rms.json); paired AB BA AB BA AB (r2/paired-ab.json): TPOT e1k/256
# 13.80 -> 13.18 ms (+4.56% median, 5/5 pairs), e100k/128 17.98 -> 17.46 ms (+2.90%, 5/5),
# e1k TTFT/64 +0.62% faster; tokens identical in every run.
RUNTIME_G_CLIP = True
# TASK native-decode-glue-fusion-exact-a, R2: every per-visit RMSNorm that carries a cast (h_n's
# bf16 -> f32 input cast; the attention-input and MLP norms' BF16-weight AsType and bf16 output
# cast; the value norm's cast pair) through ``kernels.rms_norm_fused``, a copy of MLX 0.32.4's
# ``rms_single_row`` with the casts in registers: 1 launch instead of 2-3. Same reach as
# ``RUNTIME_G_CLIP`` (single-token decode and exact verify; prefill and the generic verify keep
# the stock ops). Every output array_equal to stock (R2 probe: 480/480 call-site cases, eager and
# compiled, runs/native-decode-glue-fusion-exact-a/r1/rms-probe.json). Kill switch: False (then
# rebuild the compiled traces, ``set_glue_fusion``). VERDICT candidate default ON: measured as the
# R1b + R2 batch, see ``RUNTIME_G_CLIP``.
RUNTIME_G_RMS = True
# TASK native-decode-glue-fusion-exact-a, R3: the exact verify's four short-conv windows per visit
# (``_static_conv_window``/``_dynamic_conv_window``: AsType x -> f32 + Concatenate of the three
# state rows and xf) through ``kernels.conv_window``, one copy launch instead of two (192 per
# depth-2 verify). Only the exact verify reaches it (``fuse`` is ``exact``); the single-token decode
# has no window (row-tuple states) and prefill keeps array states. Pure copies plus the exact
# bf16 -> f32 widening, so window, conv output and next state are array_equal to stock.
# Kill switch: False (then rebuild the compiled traces, ``set_glue_fusion``).
# VERDICT candidate default ON (R3, measured 2026-11-25, M5 Ultra, MLX 0.32.4, on top of R1b + R2):
# window array_equal to stock 240/240 (r3/window-probe.json); logits, taps, KV rows and conv-state
# rows array_equal over 26 verify cycles, MTP-off tokens identical, exact verify 3300 -> 3108
# primitives (r3/check-conv.json); one-command-buffer GPU per depth-2 verify 19.54 -> 19.16 ms
# (e1k, r3/gpu1cb-conv-*.json); paired AB BA AB BA AB (r3/paired-ab.json): TPOT e1k/256
# 13.25 -> 13.04 ms (+1.51% median, 5/5 pairs), e100k/128 17.51 -> 17.35 ms (+0.87%, 5/5), e1k
# TTFT/64 +0.34% faster (median); tokens identical in every run.
RUNTIME_G_CONV = True
# TASK native-prefill-glue-a, R1: the prefill chunk's short causal convs (the sliding layers'
# k/v ``_static_conv``, the full layers' k/v ``_dynamic_conv`` and the h-width attention / MLP
# ``_static_conv``) through ``kernels.prefill_static_conv`` / ``prefill_dynamic_conv``: one pass
# per conv instead of ~14 eager full-tensor passes (AsType, Concatenate, K Multiply + K-1 Add,
# the rounding casts, residual add, scale, output cast). Reached only by prefill chunks
# (T > ``_COMPILED_MAX_TOKENS``, array conv states, ``verify`` false): the single-token decode,
# the MTP verify (<= 8 rows) and short compiled chunks keep their ops byte for byte. Same
# products, order, types and rounding points as stock (FP contraction off), so outputs and
# next states are array_equal to stock. Kill switch: False (eager prefill reads it per call).
RUNTIME_P_FUSED_CONV = True
# TASK native-prefill-glue-b, R2: the prefill chunk's loop-message glue (``_mix_messages``
# with ``rows_cut`` false, T > ``_COMPILED_MAX_TOKENS`` rows: the looped visits' mix3 in
# ``_pre`` and mix1 in ``_post``) through ``kernels.prefill_mix_head`` / ``prefill_mix_tail``:
# the head (two unit-RMS, the strided message copy, the stack, the bf16 round trip) and the
# tanh-gate tail (two tanh, 1 - f, two Multiply, Add) are one pass each. The down / gain-forget
# projections between them are unchanged. Same per-row reduction order (MLX
# ``rms_single_row``), types and rounding points as stock (FP contraction off), so the result is
# array_equal to stock. Decode (1 row) and the MTP verify (``rows_cut`` set) never reach it.
# Kill switch: False (eager prefill reads it per call).
RUNTIME_P_FUSED_MIX = True
# TASK native-prefill-glue-b, R3: the prefill chunk's remaining eager glue chains (T >
# ``_COMPILED_MAX_TOKENS`` rows, ``verify`` false) as one pass each: the norms with their casts
# (h_n, the attention input norms, the v norm, the MLP norm; unit 6's ``kernels.rms_norm_fused``,
# and on the looped sliding visits one norm over the stacked q/k/v inputs that ``project`` reads
# as its concatenation, as the decode's class "rms" cut), the q/k/r L2 clips with the full
# layers' tau (unit 6's ``kernels.l2_clip_fused``), gate_out (``kernels.prefill_gate_out``), the
# residual + unit-RMS (``kernels.prefill_residual_rms``) and the post residual
# (``kernels.prefill_residual_out``). Same per-row reduction orders (MLX ``rms_single_row`` /
# ``row_reduce_simple`` / ``row_reduce_small`` are per row, so independent of the row count),
# types and rounding points as stock, so every visit's outputs are array_equal to stock. The
# single-token decode, the MTP verify and short compiled chunks keep their ops byte for byte.
# Kill switch: False (eager prefill reads it per call).
RUNTIME_P_FUSED_EPI = True
# TASK native-prefill-glue-r2-c, R1: the sorted prefill route's MoE post-scale + softcapped
# swiglu (NVFP4 ``y * s13`` + ``_softcapped_swiglu`` and MXFP8 ``_softcapped_swiglu``) through
# ``kernels.prefill_moe_swiglu_v4`` (vectorized 16B uint4 load / 8B uint2 store, 4 gate/up pairs
# per thread, FP contraction off). Eliminates the full-tensor ``y * s13`` BF16 round trip on
# NVFP4 layers (2203 calls/e100k) and coalesces strided ``0::2``/``1::2`` reads on NVFP4 + MXFP8.
# Reached only when experts sort (prefill, ``inds.size >= 64``), ``verify`` is false and
# ``inds.shape[0] > _COMPILED_MAX_TOKENS``; decode, MTP verify and short compiled chunks keep
# their ops byte for byte. Kill switch: False (eager prefill reads it per call).
# VERDICT candidate default ON (measured 2026-11-26, M5 Ultra, runs/native-prefill-glue-r2-c/r1):
# synthetic 20/20 array_equal (rows 17/64/1023/2047/2048, bf16/fp16, HAS_S True/False); real
# prefill per-call 308/308 NVFP4 + 28/28 MXFP8 array_equal (e1k c0, e10k c0/c2/c4, e100k
# c0/c24/c49); whole-prefill logits/last-64-KV/576-conv array_equal on e1k/e10k/e100k; 0 calls
# during decode + exact verify; paired AB BA AB BA AB (MTP on, 0 swapouts): e100k TTFT
# 25.2553 -> 24.9957 s (+0.2413 s / +0.96% median, 5/5 positive, peak 39.66 -> 39.66 GB), e10k
# TTFT 2.0096 -> 1.9819 s (+0.0287 s / +1.43%, 5/5 positive, peak 22.79 -> 22.79 GB), e1k TTFT
# 0.2495 -> 0.2478 s (+1.03%, peak 20.92 -> 20.92 GB), e1k TPOT/256 8.685 -> 8.683 ms (-0.013%),
# tokens identical in all 30 generations.
RUNTIME_P_SWIGLU_V4 = True
# TASK native-prefill-glue-r2-c, R2: fuse ``prefill_mix_tail`` + ``rms_norm_fused`` into one
# pass (``kernels.prefill_mix_tail_rms``) on looped prefill visits (``_pre`` sliding/full and
# ``_post`` MLP input; T > ``_COMPILED_MAX_TOKENS``, ``verify`` false). Eliminates the [N, B, L, H]
# FP32 intermediate round-trip and separate RMSNorm launch across 2400 calls/e100k while keeping
# exact FP contraction split (contract(off) in mix, default contraction in RMS) -> array_equal.
# Decode, MTP verify and short compiled chunks keep their ops byte for byte. Kill switch: False.
# VERDICT candidate default ON (measured 2026-11-26, M5 Ultra, runs/native-prefill-glue-r2-c/r2):
# synthetic 48/48 array_equal (D=2304 vec4 and D=2306 scalar fallback, rows 17/64/1023/2048,
# bf16/fp16, N=3 shared/multi & N=1 strided); real prefill per-call 140/140 mix_pre_sw + 28/28
# mix_pre_fu + 168/168 mix_post array_equal (e1k c0, e10k c0/c2/c4, e100k c0/c24/c49);
# whole-prefill logits/last-64-KV/576-conv array_equal on e1k/e10k/e100k; 0 calls during decode +
# exact verify; paired AB BA AB BA AB (MTP on, 0 swapouts): e100k TTFT 24.8686 -> 24.6881 s
# (+0.1864 s / +0.75% median, 5/5 positive, peak 39.66 -> 39.63 GB), e10k TTFT 1.9670 -> 1.9464 s
# (+0.0223 s / +1.14%, 5/5 positive, peak 22.79 -> 22.76 GB), e1k TTFT 0.2443 -> 0.2418 s (+0.79%,
# peak 20.92 -> 20.95 GB), e1k TPOT/256 8.595 -> 8.591 ms (-0.041%), tokens identical in all 30
# generations.
RUNTIME_P_MIX_TAIL_RMS = True
# TASK native-prefill-glue-r2-c, R4: eliminate the [3, B, L, H] FP32 ``mx.stack`` copy in
# ``Inkling2Layer._pre`` on looped prefill visits (pass ``x_in`` as a broadcast/strided view of
# ``mixed``) and route prefill ``_mix_messages`` head through ``kernels.prefill_mix_head_opt``
# (``float4`` loads/stores + single-RMS deduplication for broadcast sliding ``x``). Prefill chunks
# only (T > ``_COMPILED_MAX_TOKENS``, ``verify`` false); decode and exact MTP verify keep
# ``prefill_mix_head`` byte for byte. Kill switch: False.
# VERDICT candidate default ON (measured 2026-11-26, M5 Ultra, runs/native-prefill-glue-r2-c/r4):
# synthetic 32/32 array_equal (D=2304 vec4 and D=2306 scalar fallback, rows 17/64/1023/2048,
# sliding broadcast dedup, full strided, post N=1, es=2 scalar fallback); real prefill per-call
# 140/140 mix_pre_sw + 28/28 mix_pre_fu + 168/168 mix_post array_equal (e1k c0, e10k c0/c2/c4,
# e100k c0/c24/c49); whole-prefill logits/last-64-KV/576-conv array_equal on e1k/e10k/e100k; 0
# calls during decode + exact verify; paired AB BA AB BA AB (MTP on, 0 swapouts): e100k TTFT
# 24.6725 -> 24.5690 s (+0.1334 s / +0.54% median, 5/5 positive, peak 39.63 -> 39.61 GB [39.57 GB
# in 4/5 pairs]), e10k TTFT 1.9465 -> 1.9357 s (+0.0093 s / +0.48%, 5/5 positive, peak 22.76 ->
# 22.71 GB), e1k TTFT 0.2416 -> 0.2393 s (+0.86%, peak 20.95 -> 20.89 GB), e1k TPOT/256 8.572 ->
# 8.573 ms (+0.011%), tokens identical in all 30 generations.
RUNTIME_P_MIX_HEAD_OPT = True

# gather_qmm lhs-index constants, keyed by (rows, per-row count). Pure shape
# constants (no request data), built from a Python list so they carry no
# primitive and are graph leaves inside a compiled trace, like a weight.
_PC_LHS: dict = {}
# ``log_tau`` of the current forward step, keyed by (offset, floor, alpha):
# every full-attention visit of one decode step sees the same offset.
# Cleared at the start of every ``Inkling2TextModel.__call__``, so a value
# never outlives its step (nor its request).
_PC_STEP_TAU: dict = {}


# TASK native-verify-loop-mix-exact-a, R1: the loop-message mixing products of the single-row
# decode and the exact MTP verify (``_mix_messages``) read BF16 copies of the FP32
# ``loop_down`` / ``loop_gain_forget`` (the checkpoint stores them in BF16; the loader widens)
# through ``kernels.loopmix_gemv_t``, MLX's FP32 gemv_t per-column reduction order with every
# row of a call in one dispatch. Prefill and the generic verify keep MLX's products.
# Keyed by ``id(loop_down)`` (identity checked); ``_LM16_CHECK`` holds the per-layer
# ``array_equal(bf16 copy, fp32 weight)`` result made at preparation.
# VERDICT candidate default ON (measured 2026-11-25, M5 Ultra, runs/native-verify-loop-mix-exact-a):
# all 96 controller tensors BF16-exact; 1344/1344 real decode/verify calls array_equal (e1k,
# e100k); verify logits/taps/KV/conv and decode steps array_equal; verify exact kernel census
# 3108 -> 2964 primitives; one-command-buffer GPU e1k verify 19.06 -> 17.80 ms, decode step
# 15.30 -> 14.13 ms; paired AB BA AB BA AB TPOT e1k/256 13.24 -> 12.46 ms (+5.93 % median,
# 5/5), e100k/128 14.88 -> 14.13 ms (+5.06 %, 5/5), e1k TTFT/64 within noise.
RUNTIME_V_MIX_BF16 = True
_LM16: dict = {}
_LM16_CHECK: dict = {}


def set_loop_mix_bf16(model, on: bool) -> None:
    """Flip ``RUNTIME_V_MIX_BF16`` and drop every compiled trace (the choice is traced into
    the decode and exact-verify envelopes). Paired A/B harness and identity runs only."""
    global RUNTIME_V_MIX_BF16
    RUNTIME_V_MIX_BF16 = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-loop-mix-exact-a, R2: the looped passes' stacked in_proj (sliding layers,
# ``Attention.project`` with ``x3``) on the single-token decode (one M = 3 call, MLX
# ``gemv_wide_bfloat16_nv3_kl32``) and the exact verify (that call once per row plus a
# Concatenate) runs as ``kernels.wide_gemv``: GemvWide's k_lanes-32 per-vector sequence over all
# 3L vectors in one weight pass. Prefill (L > 1, not exact) and batch > 1 keep MLX's call.
# VERDICT candidate default ON (measured 2026-11-25, M5 Ultra, runs/native-verify-loop-mix-exact-a/r2):
# kernel probe 84/84 array_equal (4 seeds, L 1-3, 7 launch shapes; MLX's own folded M = 3L call
# is not equal at L >= 2); 560/560 real decode/verify calls array_equal (e1k, e100k; 20 calls per
# verify and per decode step); verify logits/taps/KV/conv (26 cycles) and decode steps (36)
# array_equal; tokens identical x128; verify census 2964 -> 2844 primitives; one-command-buffer
# GPU verify e1k 17.86 -> 17.33 ms, e10k 18.22 -> 17.69 ms, decode step neutral (+-0.02 ms);
# paired AB BA AB BA AB (vs R1): TPOT e1k/256 12.32 -> 12.00 ms (+2.66 % median, 5/5), e100k/128
# 14.13 -> 13.82 ms (+2.33 %, 5/5), e1k TTFT/64 within noise.
RUNTIME_V_INPROJ_WIDE = True


def set_inproj_wide(model, on: bool) -> None:
    """Flip ``RUNTIME_V_INPROJ_WIDE`` and drop every compiled trace. A/B harness only."""
    global RUNTIME_V_INPROJ_WIDE
    RUNTIME_V_INPROJ_WIDE = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# FP32 copies of the BF16 conv taps, keyed by ``id(weight)`` (identity
# checked). Class "wcast": a BF16 tap times an FP32 row makes MLX insert an
# AsType of the weight slice into every decode step (232 launches per step);
# BF16 -> FP32 is exact, so multiplying by a once-made FP32 copy gives the
# same products. Filled eagerly by ``Inkling2Layer._pc_prepare`` (outside any
# compiled trace, so the copies are evaluated leaves); the conv's own rounding
# point still uses the weight's dtype.
_PC_W32: dict = {}
RUNTIME_PC_WCAST = True


def _pc_f32(w: mx.array) -> mx.array:
    ent = _PC_W32.get(id(w))
    if RUNTIME_PC_WCAST and ent is not None and ent[0] is w:
        return ent[1]
    return w


def _pc_lhs_indices(rows: int, per_row: int) -> mx.array:
    """``arange(rows * per_row, uint32).reshape(rows, per_row)`` as a leaf."""
    key = (rows, per_row)
    a = _PC_LHS.get(key)
    if a is None:
        a = mx.array(
            [[r * per_row + j for j in range(per_row)] for r in range(rows)],
            dtype=mx.uint32,
        )
        _PC_LHS[key] = a
    return a


def set_primitive_cuts(
    model,
    on: bool,
    conv: bool = True,
    const: bool = True,
    wcast: bool = True,
    rms: bool = True,
) -> None:
    """Flip ``RUNTIME_PC_CUTS`` (and the per-class switches) and drop every
    compiled decode trace (the paired A/B harness; the judge never calls
    this)."""
    global RUNTIME_PC_CUTS, RUNTIME_PC_CONV, RUNTIME_PC_CONST, RUNTIME_PC_WCAST
    global RUNTIME_PC_RMS
    RUNTIME_PC_CUTS = bool(on)
    RUNTIME_PC_RMS = bool(rms)
    RUNTIME_PC_CONV = bool(conv)
    RUNTIME_PC_CONST = bool(const)
    RUNTIME_PC_WCAST = bool(wcast)
    for layer in model.layers:
        layer._build_compiled()
    _PC_STEP_TAU.clear()


def set_glue_fusion(model, clip: bool | None = None, rms: bool | None = None,
                    conv: bool | None = None) -> None:
    """Flip the TASK native-decode-glue-fusion-exact-a switches and drop every compiled trace
    (the choice is traced into the decode and exact-verify envelopes). Paired A/B harness and
    identity runs only; the judge never calls this."""
    global RUNTIME_G_CLIP, RUNTIME_G_RMS, RUNTIME_G_CONV
    if clip is not None:
        RUNTIME_G_CLIP = bool(clip)
    if rms is not None:
        RUNTIME_G_RMS = bool(rms)
    if conv is not None:
        RUNTIME_G_CONV = bool(conv)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-glue-fusion-exact-a, R1: integer indexing on a leading axis (``x[0]``,
# ``sw[lag]``, unpacking ``xq, xk, xv = mixed3``) is a Gather primitive in MLX 0.32.4 (a
# ``gather_front`` copy kernel per use), while the equivalent slice/squeeze is a view. On the
# single-token decode and the exact verify only, these sites take the view: the consumers read the
# identical values (same dtype, contiguous), so every output is bit-identical by construction and
# the copy launches disappear: the exact multirow gemvs' ``x[0]`` (o_proj per visit, the sliding
# in_proj and full q/k/v projections, lm_head), the full layers' static conv taps ``sw[lag]`` (8 per
# full visit, verify and decode), the looped full visits' q/k/v unpack and the MLP message mix's
# ``[0]``. Prefill chunks and the generic verify keep the stock indexing byte for byte. Kill switch:
# False (then rebuild the compiled traces, ``set_glue_views``).
# VERDICT candidate default ON (R1, measured 2026-11-25, M5 Ultra, MLX 0.32.4, base e90c4137):
# exact depth-2 verify 2844 -> 2663 kernel primitives (-181, all Gather); logits, taps, KV rows and
# conv-state rows array_equal over 26 verify cycles (e1k 17, e100k 9) and 36 MTP-off decode steps,
# MTP-off tokens identical x128 (runs/native-verify-glue-fusion-exact-a/r1/check.json); paired
# AB BA AB BA AB (r1/paired-ab.json): TPOT e1k/256 12.00 -> 11.78 ms (+1.92% median, 5/5 pairs;
# 0.43 ms per verify cycle = 2.38 us per removed dispatch), e100k/128 +1.27% (5/5), e1k TTFT/64
# -0.48% (faster, median); tokens identical in every run.
RUNTIME_G_VIEWS = True


# TASK native-verify-glue-fusion-exact-a, R4: two casts/norms folded into their consumer. (a) The
# loop-message head of ``_mix_messages`` on the single-token decode and the exact verify (the
# stacked [x, message] Concatenate, its per-row RMSNorm and the bf16 round trip) runs as
# ``kernels.prefill_mix_head`` (prefill R2's copy of ``rms_single_row``, array_equal to that
# composition; per-row, so row-count independent). (b) The exact verify's FP32 router gemv reads
# the bf16 rows and widens them in registers (``multirow_gemv(widen=True)``), so the AsType
# launch goes; the widened values are the AsType's. Prefill and the generic verify keep stock.
# Kill switch: False (then rebuild the compiled traces, ``set_glue_fold``).
# VERDICT candidate default ON (R4, measured 2026-11-25, M5 Ultra, MLX 0.32.4, on top of R1-R3):
# every ``_pre`` / ``_post`` output array_equal per call 2688/2688 (e1k 1440, e100k 1248); logits,
# taps, KV rows and conv-state rows array_equal over 26 verify cycles and 36 decode steps, MTP-off
# tokens identical x128; exact verify 2027 -> 1883 primitives (runs/native-verify-glue-fusion-
# exact-a/r4/check.json); paired AB BA AB BA AB (r4/paired-ab.json): TPOT e1k/256 10.80 -> 10.56
# ms (+2.22% median, 5/5; 0.45 ms per verify cycle = 3.1 us per removed dispatch), e100k/128
# +1.40% (5/5), e1k TTFT/64 +0.27% (median, inside the 2% guard); tokens identical in every run.
RUNTIME_G_FOLD = True


def set_glue_fold(model, on: bool) -> None:
    """Flip ``RUNTIME_G_FOLD`` and drop every compiled trace (A/B harness and identity runs)."""
    global RUNTIME_G_FOLD
    RUNTIME_G_FOLD = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-glue-fusion-exact-a, R3: every short conv of the single-token decode and the
# exact verify (row-tuple states: the sliding k/v static convs, the full k/v dynamic convs, the
# h-width attention and MLP convs) as one ``kernels.conv_fused`` launch: window + taps + rounding +
# residual add / scale, with the attention conv's residual and the MLP conv's residual output
# folded in. Same f32 ops in the stock order, FP contraction off; the FP32 window (next state,
# rollback source) is written by the same launch. Prefill (array states) and the generic verify keep
# stock. Kill switch: False (then rebuild the compiled traces, ``set_glue_convf``).
# VERDICT candidate default ON (R3, measured 2026-11-25, M5 Ultra, MLX 0.32.4, on top of R1 + R2):
# every ``_pre`` / ``_post`` output (q/k/v/rel/gate/sink, h, h_n, all conv windows and states)
# array_equal per call 2688/2688 (e1k 1440, e100k 1248; decode and exact verify, every visit type);
# logits, taps, KV rows and conv-state rows array_equal over 26 verify cycles and 36 decode steps,
# MTP-off tokens identical x128; exact verify 2347 -> 2027 primitives (runs/native-verify-glue-
# fusion-exact-a/r3/check.json); paired AB BA AB BA AB (r3/paired-ab.json): TPOT e1k/256 11.42 ->
# 10.72 ms (+6.24% median, 5/5; 1.34 ms per verify cycle = 4.2 us per removed dispatch: the
# compiled conv chains' own passes go too), e100k/128 +4.39% (5/5), e1k TTFT/64 -0.37% (faster,
# median); tokens identical in every run.
RUNTIME_G_CONVF = True


def set_glue_convf(model, on: bool) -> None:
    """Flip ``RUNTIME_G_CONVF`` and drop every compiled trace (A/B harness and identity runs)."""
    global RUNTIME_G_CONVF
    RUNTIME_G_CONVF = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-glue-fusion-exact-a, R2: the routed-expert epilogue on the single-token decode
# and the exact verify (unsorted route): the NVFP4 w13 post-scale gather + multiply + bf16 scale
# product folded into one swiglu launch (``kernels.moe_swiglu_scaled``), and the w2 post-scale
# gather + routing-weight multiply + f32 product + top-k Sum + cast as one combine launch
# (``kernels.moe_combine_rows``, MXFP8 layers too). Same f32 / bf16 ops in the stock order, FP
# contraction off. Prefill (sorted route) and the generic verify keep stock. Kill switch: False
# (then rebuild the compiled traces, ``set_glue_moe``).
# VERDICT candidate default ON (R2, measured 2026-11-25, M5 Ultra, MLX 0.32.4, on top of R1): per
# call array_equal 1344/1344 (e1k 720, e100k 624; decode and exact verify, NVFP4 and MXFP8); logits,
# taps, KV rows and conv-state rows array_equal over 26 verify cycles and 36 decode steps, MTP-off
# tokens identical x128; exact verify 2663 -> 2347 primitives (runs/native-verify-glue-fusion-exact-a/
# r2/check.json); paired AB BA AB BA AB (r2/paired-ab.json): TPOT e1k/256 11.84 -> 11.43 ms (+3.45%
# median, 5/5; 0.77 ms per verify cycle = 2.42 us per removed dispatch), e100k/128 +2.84% (5/5),
# e1k TTFT/64 -0.81% (faster, median); tokens identical in every run.
RUNTIME_G_MOE = True


def set_glue_moe(model, on: bool) -> None:
    """Flip ``RUNTIME_G_MOE`` and drop every compiled trace (A/B harness and identity runs)."""
    global RUNTIME_G_MOE
    RUNTIME_G_MOE = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-gpu-residual-a, rung 2 / merge M1: on the single-token decode and the exact
# verify (unsorted route, ``RUNTIME_G_MOE`` on), the w13 expert qmv and the routed swiglu run as
# one launch (``kernels.gather_qmv_swiglu``: the tile qmv body unchanged, the swiglu's per-element
# sequence as its epilogue on the simdgroup's own (gate, up) rows). Decode rows (L = 1) move from
# MLX's gather_qmm to the same per-pair tile qmv body. ``RUNTIME_R2_SWIGLU_MXFP8`` extends it to the
# MXFP8 layers (no post-scale; stock there is the compiled ``_softcapped_swiglu``). Prefill
# (sorted route) and the generic verify keep stock. Kill switch: False (then rebuild the compiled
# traces, ``set_r2_swiglu_epi``).
# VERDICT candidate default ON (rung 2 / M1, measured 2026-11-25, M5 Ultra, MLX 0.32.4, base d2c96a76):
# fused act array_equal to the two-launch sequence on 576/576 real e1k calls (decode L = 1 and verify
# L = 2/3, NVFP4 and MXFP8; runs/native-verify-gpu-residual-a/r2/epi-bench.json); MoE output per call
# 720/720 (e1k) + 624/624 (e100k); logits, taps, KV and conv-state rows array_equal over 17 + 9 verify
# cycles and 36 decode steps, MTP-off tokens identical x128 (r2/check-swepi.json); 48 launches fewer
# per verify forward and per decode step. Paired AB BA AB BA AB (r2/m1/paired-ab.json): TPOT e1k/256
# 9.0996 -> 9.0743 ms (+0.287 % median, 5/5), e100k/128 +0.26 % (guard), e1k TTFT/64 -0.46 %; tokens
# identical. ~0.048 ms per e1k cycle (~1.1 us per removed launch on this dependent chain, ~5x below the
# R0 price of 2.5 us per dispatch + the 3.1 us swiglu kernel).
RUNTIME_R2_SWIGLU_EPI = True
RUNTIME_R2_SWIGLU_MXFP8 = True


def set_r2_swiglu_epi(model, on: bool) -> None:
    """Flip ``RUNTIME_R2_SWIGLU_EPI`` and drop every compiled trace (A/B harness and identity)."""
    global RUNTIME_R2_SWIGLU_EPI
    RUNTIME_R2_SWIGLU_EPI = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-glue-fusion-exact-b, R1a: the exact verify's attention output gate in pass 2 of
# ``kernels.verify_attention_exact``: ``Inkling2Attention.output``'s gate (bf16 round of the attention
# value, f32 widen, stock Sigmoid, f32 multiply, cast to the gate dtype) runs as pass 2's epilogue,
# which writes the [1, L, Hq * D] rows ``o_proj`` reads, so the compiled gate kernel
# (``CompiledAsTypeAsTypeSigmoidMultiplyAsType``, on the attention -> o_proj dependency chain) goes.
# Exact verify only: the single-token decode attention is MLX's SDPA (``_decode_attention``), which
# this engine does not own; exactness to the decode holds because the epilogue is array_equal to the
# stock gate it replaces. Prefill and the generic verify keep stock. Kill switch: False (then
# rebuild the compiled traces, ``set_glue_xgate``).
# VERDICT candidate default ON (R1a, measured 2026-11-25, M5 Ultra, MLX 0.32.4, base a0d621d8):
# every exact-verify attention call array_equal to the compiled stock gate 336/336 (e1k 240, e100k
# 96); logits, taps, KV rows and conv-state rows array_equal over 26 verify cycles and 36 decode
# steps, MTP-off tokens identical x128; exact verify 1883 -> 1835 primitives (runs/native-verify-
# glue-fusion-exact-b/r1a/check.json); paired AB BA AB BA AB (r1a/paired-ab.json): TPOT e1k/256
# 10.56 -> 10.44 ms (+1.12 % median, 5/5; 0.222 ms per verify cycle = 4.6 us per removed dispatch),
# e100k/128 +0.55 % (5/5), e1k TTFT/64 +0.10 % (median, inside the 2 % guard); tokens identical.
RUNTIME_G_XGATE = True


def set_glue_xgate(model, on: bool) -> None:
    """Flip ``RUNTIME_G_XGATE`` and drop every compiled trace (A/B harness and identity runs)."""
    global RUNTIME_G_XGATE
    RUNTIME_G_XGATE = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-glue-fusion-exact-b, R2: the loop-message tail of ``_mix_messages`` on the
# single-token decode and the exact verify (``w16`` products only) in two launches instead of five:
# ``kernels.loopmix_down_pair`` (the down ``gemv_t`` of both halves + the half Sum + the bf16 round
# trip) and ``kernels.loopmix_gates_mix`` (the gain/forget ``gemv_t`` + the compiled tanh mix). Each
# column keeps unit 2's exact ``gemv_t`` sequence (the same kernel text); the epilogues are the stock
# per-element ops in the stock order. Prefill and the generic verify keep stock. Kill switch: False
# (then rebuild the compiled traces, ``set_glue_ltail``).
# VERDICT candidate default ON (R2, measured 2026-11-25, M5 Ultra, MLX 0.32.4, base 97cdec70):
# every ``_mix_messages`` call array_equal fused vs stock 2688/2688 (e1k 1440, e100k 1248; decode
# rows 1 and exact verify rows 3, n 1 and 3), every ``_pre`` / ``_post`` output 2688/2688; logits,
# taps, KV rows and conv-state rows array_equal over 26 verify cycles and 36 decode steps, MTP-off
# tokens identical x128; exact verify 1835 -> 1691 primitives (runs/native-verify-glue-fusion-
# exact-b/r2/check.json); paired AB BA AB BA AB (r2/paired-ab.json): TPOT e1k/256 10.48 -> 10.17 ms
# (+2.95 % median, 5/5; 0.581 ms per verify cycle = 4.0 us per removed dispatch), e100k/128 +2.38 %
# (5/5), e1k TTFT/64 -0.03 % (median, inside the 2 % guard); tokens identical in every run.
RUNTIME_G_LTAIL = True


def set_glue_ltail(model, on: bool) -> None:
    """Flip ``RUNTIME_G_LTAIL`` and drop every compiled trace (A/B harness and identity runs)."""
    global RUNTIME_G_LTAIL
    RUNTIME_G_LTAIL = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-small-kernel-latency-a: four exact restructurings of the latency-bound small
# kernels of the decode step and the exact verify (R0: runs/native-verify-small-kernel-latency-a/r0/
# price.json, GPU time per call from GPU-ahead dependent chains of real recorded calls). Each output
# keeps its arithmetic sequence; prefill never reaches them. The choices are traced into the decode
# and exact-verify envelopes, so flip them with ``set_small_kernels`` (drops every compiled trace).
# * R1 ``RUNTIME_V_LM_PERM``: the loop-mix down product reads a once-permuted BF16 copy
#   (``kernels.loopmix_down_pair_perm``; 16-byte coalesced chunks of each lane's K sequence).
#   VERDICT PASS, default ON (task native-verify-small-kernel-latency-b, paired R1 from scratch: e1k TPOT/256
#   median +1.801 %, 5/5 pairs positive; e100k TPOT/128 -1.250 %; e1k TTFT -1.724 %; tokens identical).
# * R2 ``RUNTIME_V_ATTNRES_REGS``: attn_res issues every phase-1 load before the first accumulate
#   and reuses the registers in phase 2 (``kernels._attn_res_kernel(regs=True)``).
#   VERDICT PASS, default ON (task native-verify-small-kernel-latency-b, paired R2 with R1 on in both arms:
#   e1k TPOT/256 median +1.462 %, 5/5 pairs positive; e100k TPOT/128 -0.090 %; e1k TTFT -0.177 %).
# * R3 ``RUNTIME_V_ROUTER_W16``: the exact verify's FP32 router gemv from its exact BF16 copy, TM 1
#   (``kernels.multirow_gemv_router16``).
#   VERDICT PASS, default ON (task native-verify-small-kernel-latency-b, paired R3 with R1 + R2 on in both
#   arms: e1k TPOT/256 median +1.078 %, 5/5 pairs positive; e100k TPOT/128 -0.287 %; e1k TTFT +0.080 %).
# * R4 ``RUNTIME_V_GATES_SGS8``: the loop-mix gates kernel with 8 simdgroups per half. VERDICT NOT RUN,
#   default OFF: exact (288/288 R0 calls, 1776/1776 audited calls) but its R0 price, -0.049 ms per verify
#   cycle (~0.22 % of an e1k cycle), is inside the paired protocol's e1k pair spread; dropped from the
#   paired plan before any run (runs/native-verify-small-kernel-latency-a/r1/PREREGISTRATION.md).
# VERDICTs: see each kernel's docstring and the rung records in the task's RESULT.md.
RUNTIME_V_LM_PERM = True
RUNTIME_V_ATTNRES_REGS = True
RUNTIME_V_ROUTER_W16 = True
RUNTIME_V_GATES_SGS8 = False
_RW16: dict = {}


def set_small_kernels(model, perm: bool | None = None, regs: bool | None = None,
                      router: bool | None = None, gates: bool | None = None) -> None:
    """Flip the R1-R4 switches above and drop every compiled trace (A/B harness, identity runs)."""
    global RUNTIME_V_LM_PERM, RUNTIME_V_ATTNRES_REGS, RUNTIME_V_ROUTER_W16, RUNTIME_V_GATES_SGS8
    if perm is not None:
        RUNTIME_V_LM_PERM = bool(perm)
    if regs is not None:
        RUNTIME_V_ATTNRES_REGS = bool(regs)
    if router is not None:
        RUNTIME_V_ROUTER_W16 = bool(router)
    if gates is not None:
        RUNTIME_V_GATES_SGS8 = bool(gates)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-glue-fusion-exact-b, R3: ``Inkling2Layer._pre`` on the single-token decode and
# the exact verify passes the loop controllers' [3, B, L, H] input as a view of the attn_res
# mixture (full-attention visits: ``mixed[:, :, :3].transpose(2, 0, 1, 3)``; sliding visits: the one
# column broadcast 3x) instead of ``mx.stack([xq, xk, xv])`` (a Concatenate, one copy per input in
# MLX 0.32.4's ``concatenate_gpu``). Every consumer reads ``x`` through its strides
# (``kernels.prefill_mix_head``, ``kernels.loopmix_gates_mix``) or is a stock op on a view, so only
# load addresses change. Prefill and the generic verify keep the stack. Kill switch: False (then
# rebuild the compiled traces, ``set_glue_xstack``).
# VERDICT REJECTED default OFF (R3, measured 2026-11-25, M5 Ultra, MLX 0.32.4, base efb33a73,
# runs/native-verify-glue-fusion-exact-b/r3/): exact -- synthetic 32/32, every ``_pre`` call 1344/1344
# (e1k 720, e100k 624), 26 verify cycles and 36 decode steps array_equal, MTP-off tokens x128
# identical, exact verify 1691 -> 1667 primitives -- but the paired AB BA AB BA AB e1k TPOT/256 gains
# were +0.533 / +0.308 / +0.446 / -0.137 / +0.383 % (median +0.38 %, 0.074 ms per cycle = 3.1 us per
# removed label), so "every pair positive" failed; e100k TPOT/128 median -0.03 %. The stack sat inside
# a chain whose neighbours dominate; reopen only bundled with another removal on the same
# attn_res -> head-kernel edge (e.g. the mixture written straight in the head kernel's layout).
RUNTIME_G_XSTACK = False


def set_glue_xstack(model, on: bool) -> None:
    """Flip ``RUNTIME_G_XSTACK`` and drop every compiled trace (A/B harness and identity runs)."""
    global RUNTIME_G_XSTACK
    RUNTIME_G_XSTACK = bool(on)
    for layer in model.layers:
        layer._build_compiled()


# TASK native-verify-glue-fusion-exact-b, R1 (with R1a's gate): pass 1 of
# ``kernels.verify_attention_exact`` reads q, rel and the sinks through their strides, so the three
# ``mx.contiguous`` copies before it go (q is a head-major transpose view, the sinks a column slice
# of the projection); only load addresses change, array_equal per call.
# VERDICT REJECTED default OFF (R1, measured 2026-11-25, M5 Ultra, MLX 0.32.4, base a0d621d8,
# runs/native-verify-glue-fusion-exact-b/r1/): R1 + R1a cut the exact verify 1883 -> 1691 primitives
# (-192) with every call, 26 verify cycles, 36 decode steps and tokens x128 array_equal, but the
# paired AB BA AB BA AB e1k TPOT/256 gain was only +0.55 % (~0.11 ms per verify cycle, 0.56 us per
# removed primitive vs the 1.5 us bar) and e100k TPOT/128 was 0.83 % SLOWER (median): the copies run
# concurrently with the two KV-publish SliceUpdates that still precede pass 1 (no critical-path
# saving) and the strided pass 1 is slower on long KV. Reopen only together with a KV publish that
# no longer precedes pass 1 as separate dispatches.
RUNTIME_G_XSTRIDE = False


def set_glue_xstride(model, on: bool) -> None:
    """Flip ``RUNTIME_G_XSTRIDE`` and drop every compiled trace (A/B harness only)."""
    global RUNTIME_G_XSTRIDE
    RUNTIME_G_XSTRIDE = bool(on)
    for layer in model.layers:
        layer._build_compiled()


def set_verify_split(on: bool, visits: int | None = None) -> None:
    """Flip ``RUNTIME_V_SPLIT_SUBMIT`` (and optionally set ``_V_SPLIT_VISITS``). Eager, nothing
    to rebuild. Paired A/B harness and identity runs only; the judge never calls this."""
    global RUNTIME_V_SPLIT_SUBMIT, _V_SPLIT_VISITS
    RUNTIME_V_SPLIT_SUBMIT = bool(on)
    if visits is not None:
        _V_SPLIT_VISITS = int(visits)


def _first(x):
    """``x[0]`` as a view (``RUNTIME_G_VIEWS``) or the stock Gather."""
    return x.squeeze(0) if RUNTIME_G_VIEWS else x[0]


def set_glue_views(model, on: bool) -> None:
    """Flip ``RUNTIME_G_VIEWS`` and drop every compiled trace (paired A/B harness and identity
    runs only; the judge never calls this)."""
    global RUNTIME_G_VIEWS
    RUNTIME_G_VIEWS = bool(on)
    for layer in model.layers:
        layer._build_compiled()


def set_verify_dedup(model, on: bool) -> None:
    """Flip ``RUNTIME_V_DEDUP_EXPERTS`` and drop every compiled trace (the choice is traced
    into the exact verify envelope). Paired A/B harness and identity runs only."""
    global RUNTIME_V_DEDUP_EXPERTS
    RUNTIME_V_DEDUP_EXPERTS = bool(on)
    for layer in model.layers:
        layer._build_compiled()


class Inkling2Layer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int, w13_spec: dict, w2_spec: dict):
        super().__init__()
        self.layer_idx = layer_idx
        self.sliding = args.is_sliding(layer_idx)
        self.is_boundary = layer_idx % args.n_layers_per_attn_res_block == 0
        eps = args.rms_norm_eps
        h = args.hidden_size
        if layer_idx > 0:
            self.attn_input = AttnResQuery(h, 1 if self.sliding else 3)
        self.mlp_input = AttnResQuery(h, 1)
        if layer_idx in args.loop_core:
            # Message queries and controllers for the q, k, v and MLP inputs,
            # in that order. Only passes after the first use them.
            rank = int(args.loop_config["gate_rank"])
            self.loop_message = AttnResQuery(h, 4)
            self.loop_down = mx.zeros((4, 2, h, rank), dtype=mx.float32)
            self.loop_gain_forget = mx.zeros((4, rank, 2 * h), dtype=mx.float32)
        self.attn = Inkling2Attention(args, layer_idx)
        self.mlp = Inkling2MoE(args, w13_spec, w2_spec)
        if self.sliding:
            self.attn_norm = nn.RMSNorm(h, eps=eps)
        else:
            self.q_input_norm = nn.RMSNorm(h, eps=eps)
            self.k_input_norm = nn.RMSNorm(h, eps=eps)
            self.v_input_norm = nn.RMSNorm(h, eps=eps)
        self.mlp_norm = nn.RMSNorm(h, eps=eps)
        self.attn_conv = mx.zeros((h, args.sconv_kernel_size))
        self.mlp_conv = mx.zeros((h, args.sconv_kernel_size))
        self._conv_scale = 1.0 / math.sqrt(args.sconv_kernel_size + 1)
        self._conv_k = args.sconv_kernel_size
        self._pc_ready = False
        self._build_compiled()

    def _pc_prepare(self):
        """Make the FP32 conv-tap copies ``_pc_f32`` reads (class "wcast"),
        once, eagerly, before the first row-tuple decode trace."""
        a = self.attn
        ws = [self.attn_conv, self.mlp_conv]
        ws += [a.k_conv, a.v_conv] if a.sliding else [a.k_static, a.v_static]
        made = []
        for w in ws:
            ent = _PC_W32.get(id(w))
            if ent is None or ent[0] is not w:
                w32 = w.astype(mx.float32)
                _PC_W32[id(w)] = (w, w32)
                made.append(w32)
        if made:
            mx.eval(made)
        self._lm_prepare()
        if isinstance(self.mlp, Inkling2MoE):
            self.mlp._router_prepare()
        self._pc_ready = True

    def _lm_prepare(self):
        """TASK native-verify-loop-mix-exact-a, R1: BF16 copies of the FP32 loop-controller
        weights for ``kernels.loopmix_gemv_t``, once, eagerly (outside any compiled trace,
        so they are evaluated leaves). A layer whose FP32 weights are not exactly their BF16
        copies keeps the FP32 products (``_LM16_CHECK`` records the check)."""
        if "loop_down" not in self:
            return
        down, gf = self.loop_down, self.loop_gain_forget
        ent = _LM16.get(id(down))
        if ent is not None and ent[0] is down:
            return
        n, _, h, r = down.shape
        d16 = down.astype(mx.bfloat16)
        g16 = gf.astype(mx.bfloat16)
        exact = mx.array_equal(d16.astype(mx.float32), down) & mx.array_equal(
            g16.astype(mx.float32), gf
        )
        parts = (
            (mx.contiguous(d16[:3].reshape(6, h, r)), mx.contiguous(g16[:3])),
            (mx.contiguous(d16[3:].reshape(2 * (n - 3), h, r)), mx.contiguous(g16[3:])),
        )
        # TASK native-verify-small-kernel-latency-a, R1: the down kernel's permuted copy (a re-layout
        # of the same BF16 values; ``RUNTIME_V_LM_PERM`` picks it at trace time).
        parts = tuple(
            (d, g, kernels.loopmix_perm_weight(d) if kernels.loopmix_perm_supported(d, d) else None)
            for d, g in parts
        )
        mx.eval(exact, [a for part in parts for a in part if a is not None])
        ok = bool(exact.item())
        _LM16_CHECK[self.layer_idx] = ok
        _LM16[id(down)] = (down, parts if ok else None)

    def _lm16(self, part):
        """The prepared BF16 loop-controller copies for ``_mix_messages`` (``part`` 0: the
        q/k/v inputs, 1: the MLP input), or None (switch off, unprepared, or not exact)."""
        if not RUNTIME_V_MIX_BF16:
            return None
        ent = _LM16.get(id(self.loop_down))
        if ent is None or ent[0] is not self.loop_down or ent[1] is None:
            return None
        return ent[1][part]

    def _build_compiled(self):
        """(Re)create the compiled closures. A fresh closure has no traces, so
        a flipped decode kill switch is re-traced (``set_primitive_cuts``)."""
        # A weak proxy: compiled bound methods would make each layer a
        # reference cycle, so a released model would wait for the cyclic GC.
        layer = weakref.proxy(self)
        self._pre_compiled = mx.compile(lambda *a: Inkling2Layer._pre(layer, *a))
        self._post_compiled = mx.compile(lambda *a: Inkling2Layer._post(layer, *a))
        self._step_pre_compiled = mx.compile(
            lambda *a: Inkling2Layer._step_pre(layer, *a), shapeless=False
        )
        self._step_post_compiled = mx.compile(
            lambda *a: Inkling2Layer._step_post(layer, *a), shapeless=False
        )
        self._visit_compiled = mx.compile(
            lambda *a: Inkling2Layer._visit(layer, *a), shapeless=False
        )
        # TASK native-mtp-verify-envelope-a, R1: the L-row verify envelopes
        # (one trace per verify length L; shapes are stable per L).
        self._vstep_pre_compiled = mx.compile(
            lambda *a: Inkling2Layer._vstep_pre(layer, *a), shapeless=False
        )
        self._vstep_post_compiled = mx.compile(
            lambda *a: Inkling2Layer._vstep_post(layer, *a), shapeless=False
        )
        # TASK native-mtp-exact-verify-a, R1: the exact L-row verify envelopes.
        self._xstep_pre_compiled = mx.compile(
            lambda *a: Inkling2Layer._pre(layer, *a, "exact"), shapeless=False
        )
        self._xstep_post_compiled = mx.compile(
            lambda *a: Inkling2Layer._post(layer, *a, "exact"), shapeless=False
        )

    def _pre(self, h, blocks, ks, vs, tau=None, messages=None, verify=False):
        dtype = h.dtype
        rows_cut = h.shape[1] == 1 or verify
        # TASK native-decode-glue-fusion-exact-a, R2: norms + casts as one exact launch on the
        # single-token decode and the exact verify only (``RUNTIME_G_RMS``).
        g_rms = RUNTIME_G_RMS and (h.shape[1] == 1 or verify == "exact")
        # TASK native-prefill-glue-b, R3: the same exact norms on a prefill chunk
        # (``RUNTIME_P_FUSED_EPI``).
        p_epi = RUNTIME_P_FUSED_EPI and h.shape[1] > _COMPILED_MAX_TOKENS and not verify
        g_rms = g_rms or p_epi
        if g_rms:
            h_n = kernels.rms_norm_fused(h, None, 1e-6, mx.float32, mx.float32)
        else:
            h_n = _unit_rms(h.astype(mx.float32))
        if self.layer_idx == 0:
            xq = xk = xv = h
        else:
            mixed = self.attn_input(blocks, h_n)
            if self.sliding:
                xq = xk = xv = mixed[:, :, 0]
            else:
                xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
        x3 = None
        p_tail_rms = False
        if messages is not None:
            p_head_view = (
                RUNTIME_P_MIX_HEAD_OPT
                and RUNTIME_P_FUSED_MIX
                and self.layer_idx != 0
                and h.shape[1] > _COMPILED_MAX_TOKENS
                and not verify
            )
            if (
                RUNTIME_G_XSTACK
                and self.layer_idx != 0
                and (h.shape[1] == 1 or verify == "exact")
            ) or p_head_view:
                # TASK native-verify-glue-fusion-exact-b, R3 (``RUNTIME_G_XSTACK``) &
                # TASK native-prefill-glue-r2-c, R4 (``RUNTIME_P_MIX_HEAD_OPT``): the [3, B, L, H]
                # controlled inputs as a view of the mixture (full: its 3 query columns; sliding:
                # the one column broadcast 3x), not a Concatenate copy; the consumers read strides.
                if self.sliding:
                    x_in = mx.broadcast_to(mixed[:, :, :1].transpose(2, 0, 1, 3), (3, *xq.shape))
                else:
                    x_in = mixed[:, :, :3].transpose(2, 0, 1, 3)
            else:
                x_in = mx.stack([xq, xk, xv])
            msg_in = messages[:, :, :3].transpose(2, 0, 1, 3)
            rms_norm = None
            if p_epi and RUNTIME_P_FUSED_MIX and RUNTIME_P_MIX_TAIL_RMS:
                if self.sliding:
                    w0, w1, w2, eps = self.attn_norm.weight, None, None, self.attn_norm.eps
                    eps_ok = True
                else:
                    w0 = self.q_input_norm.weight
                    w1 = self.k_input_norm.weight
                    w2 = self.v_input_norm.weight
                    eps = self.q_input_norm.eps
                    eps_ok = eps == self.k_input_norm.eps == self.v_input_norm.eps
                if eps_ok and kernels.prefill_mix_tail_rms_supported(x_in, msg_in, w0, w1, w2):
                    p_tail_rms = True
                    rms_norm = (w0, w1, w2, eps, dtype)
            mixed3 = _mix_messages(
                x_in,
                msg_in,
                self.loop_down[:3],
                self.loop_gain_forget[:3],
                rows_cut=verify,
                w16=self._lm16(0),
                rms_norm=rms_norm,
                dedup_x=p_head_view and self.sliding,
            )
            if p_tail_rms:
                if self.sliding:
                    b0 = h.shape[0]
                    x3 = mixed3.reshape(3 * b0, *mixed3.shape[2:])
                    xq, xk, xv = x3[:b0], x3[b0 : 2 * b0], x3[2 * b0 :]
                else:
                    xq, xk, xv = (mixed3[i : i + 1].squeeze(0) for i in range(3))
            elif RUNTIME_G_VIEWS and (h.shape[1] == 1 or verify == "exact"):
                # TASK native-verify-glue-fusion-exact-a, R1: views, not 3 Gathers.
                xq, xk, xv = (mixed3[i : i + 1].squeeze(0) for i in range(3))
            else:
                xq, xk, xv = mixed3
        if not p_tail_rms:
            if g_rms:
                def norm(mod, x):
                    return kernels.rms_norm_fused(x, mod.weight, mod.eps, dtype)
            else:
                def norm(mod, x):
                    return mod(x).astype(dtype)
            if self.sliding and messages is None:
                xq = norm(self.attn_norm, xq)
                xk = xv = None
            elif self.sliding and ((RUNTIME_PC_CUTS and RUNTIME_PC_RMS and rows_cut) or p_epi):
                # Exact cut (class "rms", single-token decode; R3: a prefill chunk): the three looped
                # inputs share ``attn_norm`` and ``project`` re-concatenates them
                # along the batch axis, i.e. ``mixed3`` itself; one per-row norm
                # and one cast replace 3 RMSNorm + 3 AsType + 1 Concatenate.
                b0 = h.shape[0]
                x3 = norm(self.attn_norm, mixed3.reshape(3 * b0, *mixed3.shape[2:]))
                xq, xk, xv = x3[:b0], x3[b0 : 2 * b0], x3[2 * b0 :]
            elif self.sliding:
                xq, xk, xv = (norm(self.attn_norm, x) for x in (xq, xk, xv))
            else:
                xq = norm(self.q_input_norm, xq)
                xk = norm(self.k_input_norm, xk)
                xv = norm(self.v_input_norm, xv)
        return (*self.attn.project(xq, xk, xv, ks, vs, tau, x3, verify == "exact"), h_n)

    def _post(self, out, gate, h, mlp_blocks, s2, s3, messages=None, verify=False):
        # TASK native-prefill-glue-a, R1: a prefill chunk (never decode / verify).
        pf = h.shape[1] > _COMPILED_MAX_TOKENS and not verify
        # TASK native-prefill-glue-b, R3 (``RUNTIME_P_FUSED_EPI``).
        p_epi = RUNTIME_P_FUSED_EPI and pf
        a = self.attn.output(out, gate, verify == "exact", p_epi)
        # TASK native-verify-glue-fusion-exact-a, R3 (``RUNTIME_G_CONVF``): decode / exact verify.
        g_cf = (
            RUNTIME_G_CONVF
            and (h.shape[1] == 1 or verify == "exact")
            and isinstance(s2, tuple)
            and isinstance(s3, tuple)
            and kernels.conv_fused_supported(a, s2, self._conv_k)
        )
        if g_cf:
            residual, s2 = kernels.conv_fused(
                a, self.attn_conv, s2, self._conv_scale, h=h, boundary=self.is_boundary
            )
            if h.shape[1] == 1:
                s2 = tuple(s2[:, j : j + 1] for j in range(1, self._conv_k))
            r_n = _unit_rms(residual)
        else:
            a, s2 = _static_conv(a, self.attn_conv, s2, self._conv_scale, verify == "exact", pf)
        if g_cf:
            pass
        elif p_epi and kernels.prefill_residual_supported(h, a):
            residual, r_n = kernels.prefill_residual_rms(h, a, self.is_boundary)
        else:
            p_epi = False
            if self.is_boundary:
                residual = a.astype(mx.float32)
            else:
                residual = h.astype(mx.float32) + a.astype(mx.float32)
            r_n = _unit_rms(residual)
        y = self.mlp_input(mlp_blocks, r_n)[:, :, 0]
        p_tail_rms = False
        if messages is not None:
            x_in = y[None]
            msg_in = messages[None, :, :, 3]
            rms_norm = None
            if (
                p_epi
                and RUNTIME_P_FUSED_MIX
                and RUNTIME_P_MIX_TAIL_RMS
                and kernels.prefill_mix_tail_rms_supported(x_in, msg_in, self.mlp_norm.weight)
            ):
                p_tail_rms = True
                rms_norm = (self.mlp_norm.weight, None, None, self.mlp_norm.eps, h.dtype)
            y = _mix_messages(
                x_in,
                msg_in,
                self.loop_down[3:],
                self.loop_gain_forget[3:],
                rows_cut=verify,
                w16=self._lm16(1),
                rms_norm=rms_norm,
            )
            # TASK native-verify-glue-fusion-exact-a, R1: a view on decode / exact verify.
            # TASK native-prefill-glue-r2-c, R2: a view when fused tail+rms returns [1, B, L, H].
            if p_tail_rms:
                y = y.squeeze(0)
            else:
                y = _first(y) if (h.shape[1] == 1 or verify == "exact") else y[0]
        if p_tail_rms:
            xm = y
        elif (RUNTIME_G_RMS and (h.shape[1] == 1 or verify == "exact")) or p_epi:
            # TASK native-decode-glue-fusion-exact-a, R2 (``RUNTIME_G_RMS``).
            xm = kernels.rms_norm_fused(y, self.mlp_norm.weight, self.mlp_norm.eps, h.dtype)
        else:
            xm = self.mlp_norm(y).astype(h.dtype)
        m = self.mlp(xm, verify)
        if g_cf and kernels.conv_fused_supported(m, s3, self._conv_k):
            out_h, s3 = kernels.conv_fused(
                m, self.mlp_conv, s3, self._conv_scale, res=residual, out_dtype=h.dtype
            )
            if h.shape[1] == 1:
                s3 = tuple(s3[:, j : j + 1] for j in range(1, self._conv_k))
            return out_h, s2, s3
        m, s3 = _static_conv(m, self.mlp_conv, s3, self._conv_scale, verify == "exact", pf)
        if p_epi and tuple(m.shape) == tuple(residual.shape):
            return kernels.prefill_residual_out(residual, m, h.dtype), s2, s3
        return (residual + m.astype(mx.float32)).astype(h.dtype), s2, s3

    def _step_pre(self, h, blocks, ks, vs, tau, messages):
        """Rung A query-side envelope (single token): ``_pre`` plus the two
        k/v conv-state cuts. The KV publish itself stays OUTSIDE the compiled
        region: it is an in-place SliceUpdate on the request-owned buffer,
        exactly the tip's ``update_and_fetch``, and a compiled region that
        returned the updated buffer exposed it to MLX output donation (the
        eager attention then read stale history rows — measured: the new row
        was exact, older rows wrong)."""
        q, k, v, rel, gate, sink, ks_new, vs_new, h_n = self._pre(
            h, blocks, ks, vs, tau, messages
        )
        if isinstance(ks_new, tuple):
            # Row-tuple states (``_static_conv_rows``): already compact.
            return q, k, v, rel, gate, sink, h_n, ks_new, vs_new
        return q, k, v, rel, gate, sink, h_n, ks_new[:, -3:] * 1.0, vs_new[:, -3:] * 1.0

    def _step_post(self, out, gate, h, mlp_blocks, s2, s3, messages):
        """Rung A output-side envelope (single token): ``_post`` plus the two
        h-width conv-state cuts."""
        h, s2_new, s3_new = self._post(out, gate, h, mlp_blocks, s2, s3, messages)
        if isinstance(s2_new, tuple):
            return h, s2_new, s3_new
        return h, s2_new[:, -3:] * 1.0, s3_new[:, -3:] * 1.0

    def _vstep_pre(self, h, blocks, ks, vs, tau, messages):
        """R1 query-side envelope for an L-row MTP verify (2 <= L <= 8):
        ``_pre`` with the exact per-row norm cuts and the k/v conv windows
        (``_static_conv_window``/``_dynamic_conv_window``); returns the windows
        themselves (rollback source and next state). The KV publish stays
        outside, in place, as in ``_step_pre``."""
        return self._pre(h, blocks, ks, vs, tau, messages, True)

    def _vstep_post(self, out, gate, h, mlp_blocks, s2, s3, messages):
        """R1 output-side envelope for an L-row MTP verify: ``_post`` with the
        exact per-row norm cut, the unsorted MoE with constant lhs indices and
        the two h-width conv windows."""
        return self._post(out, gate, h, mlp_blocks, s2, s3, messages, True)

    def _verify_step(self, h, blocks, cache, bank):
        """One L-row (2 <= L <= 8) MTP verify visit: ``_decode_step``'s
        structure generalized to L rows.

        VERDICT candidate (TASK native-mtp-verify-envelope-a, R1; reached only
        through ``Model.forward(..., verify=True)`` from the MTP loop, so the
        prefill and MTP-off paths never take it). Per visit, vs the generic
        L > 1 path the unit-1 verify took: compiled ``_vstep_pre``/``_vstep_post``
        (exact per-row RMS cuts, FP32 tap copies, unsorted MoE with constant lhs
        indices); row-tuple conv states with no eager ``[:, -K+1:] * 1.0`` cuts
        (the next state and the rollback source are row views of the conv
        window); ``log_tau`` once per forward; attention through
        ``kernels.verify_attention`` (skewed band mask, per-(head, query) sinks
        through SDPA's ``sinks``, no zero-row concat of the KV, every key kept).

        Measured 2026-11-24 (M5 Ultra; runs/native-mtp-verify-envelope-a): an L=8
        verify launches 3744 kernel primitives vs 5371 on the generic path (decode
        step 3197); verify wall e1k 38.3 -> 37.2 ms, e100k 57.4 -> 49.9 ms. With one
        command buffer per eval the verify is GPU-bound (e1k host encode 9.2 ms vs
        GPU 33.6 ms at L=8; decode step 6.8 vs 16.8 ms), and its GPU time grows
        with L (23.7 / 27.5 / 33.6 ms at L = 2 / 4 / 8), mostly MoE expert
        streaming over the distinct experts the rows route to. Argmax vs L
        sequential decode steps: 186/189 rows, all disagreements top-2 near-ties.
        """
        kv, conv = cache[0], cache[1]
        if RUNTIME_PC_WCAST and not self._pc_ready:
            self._pc_prepare()
        keep = self._conv_k - 1
        length = h.shape[1]
        states = []
        for slot, width in ((0, self.attn.dkv), (1, self.attn.dkv), (2, h.shape[-1]), (3, h.shape[-1])):
            s = conv[slot]
            if s is None:
                s = mx.zeros((1, keep, width), dtype=mx.float32)
            if not isinstance(s, tuple):
                s = tuple(s[:, j : j + 1] for j in range(keep))
            states.append(s)
        tau = None
        if self.attn.log_floor is not None:
            tkey = (kv.offset, length, self.attn.log_floor, self.attn.log_alpha)
            tau = _PC_STEP_TAU.get(tkey)
            if tau is None:
                tau = self.attn.log_tau(kv, length)
                _PC_STEP_TAU[tkey] = tau
        messages = self.loop_message(*bank) if bank is not None else None
        q, k, v, rel, gate, sink, xk, xv, h_n = self._vstep_pre_compiled(
            h, blocks, states[0], states[1], tau, messages
        )
        keys, values = kv.update_and_fetch(k, v)
        out = kernels.verify_attention(
            q, keys, values, rel, sink, scale=self.attn.scale, window=self.attn.window
        )
        if self.is_boundary:
            blocks.append(h_n)
        h, x2, x3 = self._vstep_post_compiled(
            out, gate, h, blocks, states[2], states[3], messages
        )
        windows = (xk, xv, x2, x3)
        # Rollback re-cuts the states from these windows (row views, no copy).
        conv._omlx_verify_xp = dict(enumerate(windows))
        conv._et_verify_rows = True
        for slot, xp in enumerate(windows):
            # All rows accepted: the newest K - 1 window rows.
            conv[slot] = tuple(xp[:, length + j : length + j + 1] for j in range(keep))
        return h

    def _verify_step_exact(self, h, blocks, cache, bank):
        """One L-row (2 <= L <= 8) MTP verify visit whose every row is bit-equal to the
        single-token decode step (``_decode_step``) at that row's position.

        VERDICT candidate (TASK native-mtp-exact-verify-a, R1; reached only through
        ``Model.forward(..., verify="exact")`` from the MTP loop). Structure of
        ``_verify_step``; every reduction takes the decode's own kernel per row (R0,
        runs/native-mtp-exact-verify-a/bitexact-ops.json): dense projections, router and
        (in ``Model.forward``) lm_head through ``kernels.multirow_gemv`` (MLX's gemv,
        one weight pass for all rows); the looped q/k/v stack as the decode's M = 3 call
        per row; loop messages through per-row batched gemv; attention as the decode's
        ``_decode_attention`` per row on views of the shared KV (row t sees keys
        ``[0, offset + t]``, the last ``window`` of them on sliding layers). Row-local
        kernels (norms, compiled elementwise, attn_res_mix, top-k, unsorted gather_qmm,
        the K = 16 rel matmul, the conv windows) stay batched: bit-equal across row
        counts.
        """
        kv, conv = cache[0], cache[1]
        if RUNTIME_PC_WCAST and not self._pc_ready:
            self._pc_prepare()
        keep = self._conv_k - 1
        length = h.shape[1]
        states = []
        for slot, width in ((0, self.attn.dkv), (1, self.attn.dkv), (2, h.shape[-1]), (3, h.shape[-1])):
            s = conv[slot]
            if s is None:
                s = mx.zeros((1, keep, width), dtype=mx.float32)
            if not isinstance(s, tuple):
                s = tuple(s[:, j : j + 1] for j in range(keep))
            states.append(s)
        tau = None
        if self.attn.log_floor is not None:
            tkey = (kv.offset, length, self.attn.log_floor, self.attn.log_alpha)
            tau = _PC_STEP_TAU.get(tkey)
            if tau is None:
                tau = self.attn.log_tau(kv, length)
                _PC_STEP_TAU[tkey] = tau
        messages = self.loop_message(*bank) if bank is not None else None
        q, k, v, rel, gate, sink, xk, xv, h_n = self._xstep_pre_compiled(
            h, blocks, states[0], states[1], tau, messages
        )
        keys, values = kv.update_and_fetch(k, v)
        base = keys.shape[2] - length
        window = self.attn.window
        n_first = min(base + 1, window) if window else base + 1
        if RUNTIME_V_XATTN and n_first >= _XATTN_MIN_KEYS:
            # Every row is on MLX's 2-pass decode route (blocks 128): one exact
            # multi-row kernel pair, KV streamed once (R1b).
            # TASK native-verify-glue-fusion-exact-b, R1a (``RUNTIME_G_XGATE``): the output gate
            # in pass 2 (``output`` then skips its gate); R1 (``RUNTIME_G_XSTRIDE``, default OFF):
            # strided q/rel/sink reads.
            out = kernels.verify_attention_exact(
                q, keys, values, rel, sink, scale=self.attn.scale, window=window,
                base=base, blocks=_XATTN_BLOCKS, rows_in_tg=RUNTIME_V_XATTN_ROWS,
                strided=RUNTIME_G_XSTRIDE, xr=RUNTIME_V_XATTN_STAGE,
                gate=gate if RUNTIME_G_XGATE and kernels.xattn_gate_supported(q, gate) else None,
            )
        else:
            outs = []
            for t in range(length):
                s_t = base + t + 1
                outs.append(
                    kernels._decode_attention(
                        q[:, :, t : t + 1],
                        keys[:, :, :s_t],
                        values[:, :, :s_t],
                        rel[:, t : t + 1],
                        sink[:, t : t + 1],
                        self.attn.scale,
                        window,
                    )
                )
            out = mx.concatenate(outs, axis=2)
        if self.is_boundary:
            blocks.append(h_n)
        h, x2, x3 = self._xstep_post_compiled(
            out, gate, h, blocks, states[2], states[3], messages
        )
        windows = (xk, xv, x2, x3)
        conv._omlx_verify_xp = dict(enumerate(windows))
        conv._et_verify_rows = True
        for slot, xp in enumerate(windows):
            conv[slot] = tuple(xp[:, length + j : length + j + 1] for j in range(keep))
        return h

    def _visit(self, h, blocks, ks, vs, tau, messages, k_win, v_win, s2, s3):
        """Rung B whole-visit envelope (single token, sliding layer): ``_pre``,
        the banded-sink attention over the fixed window, and ``_post``, one
        compiled region. ``k_win``/``v_win`` are the eager dynamic read of the
        presized buffer — ``[1, 8, window, 128]`` for the full window, the
        valid prefix (plus zero left-padding by the caller) while it is
        shorter — so every input shape is step-stable. The KV publish stays
        eager and in place (donation-safe; see ``_step_pre``)."""
        q, k, v, rel, gate, sink, ks_new, vs_new, h_n = self._pre(
            h, blocks, ks, vs, tau, messages
        )
        out = kernels._decode_attention(
            q, k_win, v_win, rel, sink, self.attn.scale, self.attn.window
        )
        h, s2_new, s3_new = self._post(out, gate, h, blocks, s2, s3, messages)
        return h, h_n, ks_new[:, -3:] * 1.0, vs_new[:, -3:] * 1.0, s2_new[:, -3:] * 1.0, s3_new[:, -3:] * 1.0

    def _decode_step(self, h, blocks, cache, bank):
        """One-token decode visit: compiled envelopes around eager attention.

        Trace key per visit: (len(blocks), messages on/off, capacity, dtype),
        so a mid-decode step reuses the per-visit-class traces across steps;
        the prefill chunks stay on the eager path below. The eager attention
        sees ``kv.offset`` already advanced and the updated buffers, exactly
        as ``attend`` would after ``update_and_fetch``.

        TASK native-decode-dispatch-fusion-a Rung 2a (VERDICT REJECTED,
        measured 2026-11-24, ``fused_glue.RUNTIME_FUSED_VISIT`` default OFF):
        the whole visit in one compiled region (window slice + mask + SDPA +
        ``_step_post`` around an eager publish). Two independent failures.
        Exactness: the fixed-size attention window (1024 keys sliding, the
        presized capacity for full visits) reads a different key count than
        the eager ``sv``-wide window whenever ``sv < window``, and MLX's
        masked SDPA rounds those splits differently in bf16 — measured max
        abs diff 3.9e-3 at s=300, 2.0e-3 at s=700, 0.0 only once
        ``sv >= window``; greedy decode on the gate prompts diverged from the
        Rung-A token stream at token 18. Speed: even so it was SLOWER
        (e1k TPOT 20.8-21.2 ms vs Rung A 19.8-19.95) — the dynamic-slice and
        wider-SDPA cost more host time than the removed glue. Kept behind the
        default-OFF switch for the record; Rung A is the candidate. A fused
        attention that reads exactly ``sv`` keys needs a shape-stable
        variable-width SDPA, which this engine does not have.
        """
        if fused_glue.RUNTIME_FUSED_VISIT and _S_DEBUG_MODE == "full":
            h_new, h_n, ks_s, vs_s, s2_s, s3_s = fused_glue.decode_visit_fused(
                self, h, blocks, cache, bank
            )
            if self.is_boundary:
                blocks.append(h_n)
            conv = cache[1]
            conv[0], conv[1], conv[2], conv[3] = ks_s, vs_s, s2_s, s3_s
            return h_new
        kv, conv = cache[0], cache[1]
        pc = RUNTIME_PC_CUTS and _S_DEBUG_MODE == "full" and not RUNTIME_T_WHOLE_VISIT
        rows = pc and RUNTIME_PC_CONV
        if rows and RUNTIME_PC_WCAST and not self._pc_ready:
            self._pc_prepare()
        keep = self._conv_k - 1
        states = []
        for slot, width in ((0, self.attn.dkv), (1, self.attn.dkv), (2, h.shape[-1]), (3, h.shape[-1])):
            s = conv[slot]
            if s is None:
                s = mx.zeros((1, keep, width), dtype=mx.float32)
            if rows and not isinstance(s, tuple):
                # First decode visit after prefill: split the [1, K-1, C]
                # state into its rows (views, no kernel).
                s = tuple(s[:, j : j + 1] for j in range(keep))
            elif not rows and isinstance(s, tuple):
                s = mx.concatenate(s, axis=1)
            states.append(s)
        if (
            pc
            and RUNTIME_PC_CONST
            and self.attn.log_floor is not None
            and isinstance(kv.offset, int)
        ):
            # Exact cut (class "const"): the 9-op eager ``log_tau`` chain was
            # rebuilt by each of the 8 full visits of a step at the same
            # offset; build it once per step (same ops, same value).
            tkey = (kv.offset, self.attn.log_floor, self.attn.log_alpha)
            tau = _PC_STEP_TAU.get(tkey)
            if tau is None:
                tau = self.attn.log_tau(kv, 1)
                _PC_STEP_TAU[tkey] = tau
        else:
            tau = self.attn.log_tau(kv, 1)
        messages = self.loop_message(*bank) if bank is not None else None
        if (
            RUNTIME_T_WHOLE_VISIT
            and self.attn.window
            and _S_DEBUG_MODE == "full"
        ):
            # Rung B: whole sliding visit in one compiled region. ``_pre``
            # runs eagerly so the token's k/v can be published in place on
            # the presized buffer BEFORE the window read is built (the read
            # must see the new token as the window's last row). The envelope
            # then re-derives the same q/rel/gate/sink inside the fused
            # region (bit-identical inputs and math) and adds attention +
            # ``_post``. Zero left-padding while the valid prefix is shorter
            # than the window is exact: rel only biases distances < window
            # and the padded keys sit at distance >= window, the band's
            # cutoff.
            window = self.attn.window
            p = kv.offset
            s = p + 1
            q, k, v, rel, gate, sink, h_n, ks_s, vs_s = self._step_pre_compiled(
                h, blocks, states[0], states[1], tau, messages
            )
            kv.keys[:, :, p : p + 1, :] = k
            kv.values[:, :, p : p + 1, :] = v
            kv.offset = s
            if s >= window:
                k_win = kv.keys[:, :, s - window : s]
                v_win = kv.values[:, :, s - window : s]
            else:
                pad = window - s
                z = mx.zeros((1, 8, pad, 128), kv.keys.dtype)
                k_win = mx.concatenate([z, kv.keys[:, :, :s]], axis=2)
                v_win = mx.concatenate([z, kv.values[:, :, :s]], axis=2)
            h_new, h_n2, ks_s, vs_s, s2_s, s3_s = self._visit_compiled(
                h, blocks, states[0], states[1], tau, messages,
                k_win, v_win, states[2], states[3],
            )
            if self.is_boundary:
                blocks.append(h_n2)
            conv[0], conv[1], conv[2], conv[3] = ks_s, vs_s, s2_s, s3_s
            return h_new
        mode = _S_DEBUG_MODE
        if mode in ("full", "pre"):
            q, k, v, rel, gate, sink, h_n, ks_s, vs_s = self._step_pre_compiled(
                h, blocks, states[0], states[1], tau, messages
            )
            out = self.attn.attend(q, k, v, rel, sink, kv)
        if mode == "pre":
            if self.is_boundary:
                blocks.append(h_n)
            h, s2, s3 = self._post(out, gate, h, blocks, states[2], states[3], messages)
            keep = self._conv_k - 1
            conv[0], conv[1] = ks_s, vs_s
            conv[2] = s2[:, -keep:] * 1.0
            conv[3] = s3[:, -keep:] * 1.0
            return h
        if mode == "post":
            q, k, v, rel, gate, sink, ks, vs, h_n = self._pre_compiled(
                h, blocks, states[0], states[1], tau, messages
            )
            out = self.attn.attend(q, k, v, rel, sink, kv)
            if self.is_boundary:
                blocks.append(h_n)
            h, s2_s, s3_s = self._step_post_compiled(
                out, gate, h, blocks, states[2], states[3], messages
            )
            keep = self._conv_k - 1
            conv[0] = ks[:, -keep:] * 1.0
            conv[1] = vs[:, -keep:] * 1.0
            conv[2], conv[3] = s2_s, s3_s
            return h
        if self.is_boundary:
            blocks.append(h_n)
        h, s2_s, s3_s = self._step_post_compiled(
            out, gate, h, blocks, states[2], states[3], messages
        )
        conv[0], conv[1], conv[2], conv[3] = ks_s, vs_s, s2_s, s3_s
        return h

    def __call__(self, h, blocks, cache=None, bank=None, verify=False):
        """``h``: partial block sum [B, L, H] bf16. ``blocks``: list of unit-RMS
        FP32 completed blocks; extended in place at a block boundary.
        ``bank``: the previous loop pass's ``(blocks, partial_n)`` messages.
        ``verify``: an L-row MTP verify forward (``_verify_step``)."""
        kv = cache[0] if cache is not None else None
        conv = cache[1] if cache is not None else None
        b, length, _ = h.shape
        if (
            verify
            and RUNTIME_V_VERIFY_ENVELOPE
            and b == 1
            and 1 < length <= _VERIFY_MAX_ROWS
            and isinstance(kv, KVCache)
            and kv.keys is not None
        ):
            if verify == "exact":
                return self._verify_step_exact(h, blocks, cache, bank)
            return self._verify_step(h, blocks, cache, bank)
        if (
            RUNTIME_S_COMPILED_DECODE
            and b == 1
            and length == 1
            and kv is not None
            and isinstance(kv, KVCache)
            and kv.keys is not None
        ):
            return self._decode_step(h, blocks, cache, bank)
        dkv = self.attn.dkv
        states = []
        for slot, width in ((0, dkv), (1, dkv), (2, h.shape[-1]), (3, h.shape[-1])):
            s = conv[slot] if conv is not None else None
            if s is None:
                s = mx.zeros((b, self._conv_k - 1, width), dtype=mx.float32)
            elif isinstance(s, tuple):
                # A chunk after row-tuple decode visits (verify, rollback).
                s = mx.concatenate(s, axis=1)
            states.append(s)
        tau = self.attn.log_tau(kv, length)
        compiled = length <= _COMPILED_MAX_TOKENS
        pre = self._pre_compiled if compiled else self._pre
        post = self._post_compiled if compiled else self._post
        messages = self.loop_message(*bank) if bank is not None else None
        q, k, v, rel, gate, sink, ks, vs, h_n = pre(
            h, blocks, states[0], states[1], tau, messages
        )
        out = self.attn.attend(q, k, v, rel, sink, kv)
        if self.is_boundary:
            blocks.append(h_n)
        h, s2, s3 = post(out, gate, h, blocks, states[2], states[3], messages)
        if conv is not None:
            windows = (ks, vs, s2, s3)
            if 1 < length <= _COMPILED_MAX_TOKENS:
                # Speculative verify rollback re-cuts the states from these.
                conv._omlx_verify_xp = dict(enumerate(windows))
                conv._et_verify_rows = False
            keep = self._conv_k - 1
            for slot, window in enumerate(windows):
                # A small copy, so the state does not pin the chunk's window.
                conv[slot] = window[:, -keep:] * 1.0
        return h


class Inkling2TextModel(nn.Module):
    def __init__(self, args: TextArgs, quant: dict | None = None):
        super().__init__()
        self.args = args
        self.embed = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [
            Inkling2Layer(args, i, *_expert_specs(args, quant, i))
            for i in range(args.num_hidden_layers)
        ]
        self.final_input = AttnResQuery(args.hidden_size, 1)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self._schedule = tuple(args.layer_schedule())
        self._core_start = args.loop_core.start if args.loop_config else None

    @property
    def num_visits(self) -> int:
        if self._core_start is None:
            # The prefill helper keeps only the first layers of a plain model.
            return len(self.layers)
        return len(self._schedule)

    def __call__(self, inputs, cache=None, input_embeddings=None, capture=None, verify=False):
        """``capture`` maps draft feature ids to fill: ``i`` < num visits is
        the partial block sum entering layer visit ``i``; ``num visits`` is
        the final-norm output. ``verify``: an L-row MTP verify forward."""
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_norm(self.embed(inputs))
        if cache is None:
            cache = [None] * self.num_visits
        elif len(cache) != self.num_visits:
            # A per-layer cache would silently skip the later loop passes.
            raise ValueError(
                f"Inkling 2 needs one cache entry per layer visit "
                f"({self.num_visits}), got {len(cache)}"
            )
        _PC_STEP_TAU.clear()
        blocks: list = []
        prelude = bank = None
        # R1 (``RUNTIME_V_SPLIT_SUBMIT``): submission points of an exact verify, never the last
        # visit (the caller submits the logits and taps).
        split = (
            _V_SPLIT_VISITS
            if RUNTIME_V_SPLIT_SUBMIT
            and verify == "exact"
            and _V_SPLIT_VISITS > 0
            and h.shape[0] == 1
            and 1 < h.shape[1] <= _VERIFY_MAX_ROWS
            else 0
        )
        last = len(self._schedule) - 1
        for visit, ((idx, loop_pass), c) in enumerate(zip(self._schedule, cache)):
            if idx == self._core_start and prelude is None:
                prelude = (h, list(blocks))
            elif idx == self._core_start:
                # The next pass restarts from the prelude output; the blocks
                # the last pass wrote become its message bank.
                bank = (
                    blocks[len(prelude[1]) + 1 :],
                    _unit_rms(h.astype(mx.float32)),
                )
                h, blocks = prelude[0], list(prelude[1])
            if capture is not None and visit in capture:
                capture[visit] = h
            h = self.layers[idx](
                h, blocks, cache=c, bank=bank if loop_pass else None, verify=verify
            )
            if split and visit < last and (visit + 1) % split == 0:
                mx.async_eval(h)
        x = self.final_input(blocks, _unit_rms(h.astype(mx.float32)))[:, :, 0]
        out = self.norm(x).astype(h.dtype)
        if capture is not None and self.num_visits in capture:
            capture[self.num_visits] = out
        return out


# TASK native-verify-lmhead-screen-a (Stage 4, unit 3). Only the exact MTP verify
# (``forward(..., verify="exact")`` with L > 1 rows) reads these; decode, prefill and the
# draft's logits are unchanged, and ``res.logits`` stays the unchanged full pass (lazy: it is
# evaluated only by a caller that reads it, e.g. ``mtp_trace`` or the screen's fallback).
# VERDICT REJECTED (paired rule), rung 0 ``RUNTIME_V_ARGMAX_PAR``: the verify's astype -> softcap
# -> + vocab bias -> ``mx.argmax`` over [L, V] and the draft's Markov-step ``mx.argmax`` become
# ``kernels.argmax_rows`` (two-pass parallel first-index argmax; the verify's compared value is
# read from the per-BF16-pattern table of the same MLX ops, see ``prepare_verify_head``).
# array_equal on 1,709 real verify rows + 1,500 constructed rows (ties, NaN, -inf; r0/price2b.json);
# dependent-chain price: verify epilogue + argmax 81.8 -> 14.5 us, draft [V] argmax 53.8 -> 16.5 us
# (net of the chain op). Paired e1k TPOT/256 (r2/paired-ab-rung0.json, AB BA AB BA AB): +0.62,
# +2.06, +2.48, +1.16, -0.26 % -> median +1.16 % but pair 5 negative, so the pre-registered
# every-pair rule fails; not committed as a default (kept OFF; the screen does not need it).
RUNTIME_V_ARGMAX_PAR = False
# VERDICT candidate, rung c ``RUNTIME_V_HEAD_SCREEN``: the verify's argmax is decided by the
# certified q8 g64 screen (``kernels.screen_argmax``): one q8 pass emits l~ +- B, rows that
# cannot reach the max are excluded rigorously, the rest are recomputed with the production
# gemv's per-row reduction. Certificate failure -> every target -1 -> the caller reads the
# full pass (``res.argmax_full``, else stock ``mx.argmax(res.logits)``). 0 = the full BF16 pass
# decides. R0 census (r0/census.json, 1,709 real e1k/e100k verify rows): q8 |C| median 1, max 25,
# 0 certificate failures at K = 64; dependent-chain price 1092.5 -> 510.5 us per verify head
# (r0/price2b.json). Paired e1k TPOT/256 (r2/paired-ab-rungc.json): +1.59, +1.85, +2.52, +2.27,
# +2.40 % (median +2.27 %), e100k TPOT/128 median +1.64 %, e1k TTFT/64 -0.82 %; tokens identical.
# VERDICT REJECTED (R0, offline), rungs (a)/(b): the draft's q4 g64 copy as the screen, with or
# without the m = 8/16/32 largest-|x| channels exact: bound median ~27 logits, median |C| 11k-27k,
# certificate failure 58-62 % at K = 4096 (real rows have ||x||_1 ~ 7.7e3); no code kept.
RUNTIME_V_HEAD_SCREEN = True


def _bf16_patterns():
    import numpy as np

    return (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)


def _threshold_table(f, t):
    """P[v] for every BF16 pattern v: the BF16 value just below THR(v) = min{u : Tup(u) >= Tdn(v)}
    (Tup = running max of T over BF16 values <= u, Tdn = min of T over values >= v); NaN -> -inf.
    A value a <= P[v] rounds to b <= P[v] < THR(v), so T(b) <= Tup(b) < Tdn(v) (no monotonicity)."""
    import numpy as np

    ok = ~np.isnan(f)
    idx = np.nonzero(ok)[0]
    order = idx[np.argsort(f[idx], kind="stable")]
    fs, ts = f[order], t[order]
    if np.isnan(ts).any():
        raise ValueError("softcap table has NaN for a non-NaN BF16 input")
    tup = np.maximum.accumulate(ts)
    tdn = np.minimum.accumulate(ts[::-1])[::-1]
    thr_pos = np.searchsorted(tup, tdn, side="left")
    first_eq = np.searchsorted(fs, fs, side="left")
    pp = first_eq[thr_pos] - 1
    p_sorted = np.where(pp >= 0, fs[np.maximum(pp, 0)], -np.inf).astype(np.float32)
    ptab = np.full(65536, -np.inf, dtype=np.float32)
    ptab[order] = p_sorted
    return ptab


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        quant = args.quantization
        self.model = Inkling2TextModel(args.text, quant)
        self.lm_head = nn.Linear(
            args.text.hidden_size, args.text.vocab_size, bias=False
        )
        if args.vision is not None:
            self.vision_tower = VisionTower(args.vision, args.text.hidden_size)
        self._softcap = args.text.final_logit_softcapping
        vocab = args.text.vocab_size
        unpadded = args.text.unpadded_vocab_size
        self._vocab_bias = None
        if unpadded and unpadded < vocab:
            self._vocab_bias = mx.where(
                mx.arange(vocab) < unpadded, 0.0, -mx.inf
            ).astype(mx.float32)

    def logits_from_hidden(self, h, verify=False, raw=None):
        if verify == "exact" and h.shape[0] == 1 and h.shape[1] > 1:
            # Exact MTP verify (TASK native-mtp-exact-verify-a): each row's logits are
            # the 1-row lm_head gemv's (one M = L gemm differs by up to 0.125).
            if raw is None:
                raw = kernels.multirow_gemv(self.lm_head.weight, _first(h))[None]
            logits = raw.astype(mx.float32)
        else:
            logits = self.lm_head(h).astype(mx.float32)
        logits = _softcap(logits, self._softcap)
        if self._vocab_bias is not None:
            logits = logits + self._vocab_bias
        return logits

    def prepare_verify_head(self, screen: bool | None = None) -> None:
        """Build (once) the exact verify's head tables (TASK native-verify-lmhead-screen-a):
        ``ttab`` = production T per BF16 pattern (the same MLX ops as ``logits_from_hidden``),
        ``ptab`` (``_threshold_table``), the vocab bias, and with ``screen`` the q8 g64 screen
        copy of the BF16 lm_head (``mx.quantize``, 0.49 GB) with its error bound ``err``."""
        import numpy as np

        vh = getattr(self, "_et_vhead", None)
        if vh is None:
            f = _bf16_patterns()
            vals = mx.array(f).astype(mx.bfloat16)
            ttab = _softcap(vals.astype(mx.float32), self._softcap)
            mx.eval(ttab)
            V = self.lm_head.weight.shape[0]
            bias = self._vocab_bias if self._vocab_bias is not None else mx.zeros((V,), mx.float32)
            ptab = _threshold_table(f, np.array(ttab))
            vh = {"ttab": ttab, "ptab": mx.array(ptab), "bias": bias,
                  "unpadded": int(self.args.text.unpadded_vocab_size or V)}
            mx.eval(vh["ptab"], bias)
            self._et_vhead = vh
        if (RUNTIME_V_HEAD_SCREEN if screen is None else screen) and "wq" not in vh:
            w = self.lm_head.weight
            if w.dtype != mx.bfloat16:
                raise ValueError("verify head screen expects the BF16 lm_head")
            V, H = w.shape
            wq, sc, bi = mx.quantize(w, group_size=64, bits=8)
            mx.eval(wq, sc, bi)
            errs, mmax, wmax = [], 0.0, 0.0
            for r0 in range(0, V, 16384):
                r1 = min(V, r0 + 16384)
                w32 = w[r0:r1].astype(mx.float32)
                s32, b32 = sc[r0:r1].astype(mx.float32), bi[r0:r1].astype(mx.float32)
                deq = mx.dequantize(wq[r0:r1], s32, b32, group_size=64, bits=8)
                e = mx.max(mx.abs(w32 - deq).reshape(r1 - r0, H // 64, 64), axis=-1)
                m_g = 255.0 * mx.abs(s32) + mx.abs(b32)
                # FP32 evaluation margins of s q + b and W - deq (u * M_g), then round UP to BF16
                e = e * (1.0 + 2.0 ** -20) + m_g * 2.0 ** -20
                eb = (e * (1.0 + 2.0 ** -6)).astype(mx.bfloat16)
                if not bool(mx.all(eb.astype(mx.float32) >= e).item()):
                    raise ValueError("screen error bound did not round up")
                errs.append(eb)
                mmax = max(mmax, float(mx.max(m_g).item()))
                wmax = max(wmax, float(mx.max(mx.abs(w32)).item()))
            err = mx.concatenate(errs, axis=0)
            # FP32 accumulation allowance per unit ||x||_1: production gemv 77 u wmax, screen 25 u M
            ca = 2.0 * 2.0 ** -24 * (77.0 * wmax + 25.0 * mmax) * 2.0
            vh.update({"wq": wq, "sc": sc, "bi": bi, "err": err,
                       "ca": mx.array([ca], dtype=mx.float32), "ca_value": ca, "wmax": wmax, "mmax": mmax})
            mx.eval(err, vh["ca"])
            # JIT-compile the screen kernels for the verify's 2- and 3-row shapes here, not inside
            # a request (a zero row fails the certificate: every kernel runs, nothing is used).
            for rows in (2, 3):
                mx.eval(kernels.screen_argmax(w, mx.zeros((rows, H), dtype=w.dtype), vh))

    def verify_head_argmax(self, h, raw):
        """The exact verify's targets (int [L]) and the full-pass argmax (lazy), or ``(None, None)``
        when neither rung is on. ``raw`` = the verify's lazy BF16 multirow_gemv output [1, L, V]."""
        vh = getattr(self, "_et_vhead", None)
        if vh is None or not (RUNTIME_V_ARGMAX_PAR or RUNTIME_V_HEAD_SCREEN):
            return None, None
        if RUNTIME_V_ARGMAX_PAR:
            full = kernels.argmax_rows(raw[0], vh["ttab"], vh["bias"])
        else:
            full = None
        if RUNTIME_V_HEAD_SCREEN and "wq" in vh and h.shape[-1] % 256 == 0 and h.shape[1] <= 8:
            return kernels.screen_argmax(self.lm_head.weight, _first(h), vh), full
        return full, full

    def encode_image(self, pixel_values: mx.array, image_grid_thw) -> mx.array:
        """Image-token embeddings for the processor's pixel blocks."""
        if getattr(self, "vision_tower", None) is None:
            raise ValueError("This Inkling 2 checkpoint has no vision tower.")
        return self.vision_tower(pixel_values, image_grid_thw)

    def embed_inputs(
        self, inputs, pixel_values=None, image_grid_thw=None, features=None
    ):
        """Normalized token embeddings with the image features at the image
        tokens (the features themselves are not normalized)."""
        embeds = self.model.embed_norm(self.model.embed(inputs))
        if pixel_values is None and features is None:
            return embeds
        if features is None:
            features = self.encode_image(pixel_values, image_grid_thw)
        mask = inputs == self.args.image_token_id
        count = int(mask.sum().item())
        if count != features.shape[0]:
            raise ValueError(
                "Image features and image tokens do not match: "
                f"tokens={count}, features={features.shape[0]}"
            )
        # The feature row of an image token: the image tokens before it.
        rows = mx.cumsum(mask.flatten()).reshape(mask.shape) - 1
        rows = features[mx.maximum(rows, 0)].astype(embeds.dtype)
        return mx.where(mask[..., None], rows, embeds)

    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        pixel_values=None,
        image_grid_thw=None,
        **kwargs,
    ):
        if pixel_values is not None:
            input_embeddings = self.embed_inputs(inputs, pixel_values, image_grid_thw)
        return self.forward(
            inputs,
            cache,
            input_embeddings,
            drafter=getattr(self, "_omlx_drafter", None),
            **kwargs,
        )

    def forward(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        *,
        drafter=None,
        return_hidden: bool = False,
        capture_layer_ids=None,
        verify: bool = False,
        **kwargs,
    ):
        """Text forward; ``drafter`` is the block drafter attached to whichever
        object the generator calls (this model or its VLM language model)."""
        scope = getattr(drafter, "scope_uids", None)
        # An ordinary decode step keeps the committed token in the drafter
        # context.
        observe = bool(
            capture_layer_ids is None
            and not return_hidden
            and scope
            and inputs is not None
            and inputs.ndim == 2
            and tuple(inputs.shape) == (len(scope), 1)
        )
        if observe:
            capture_layer_ids = list(drafter.target_layer_ids)
        if not capture_layer_ids and not return_hidden:
            return self.logits_from_hidden(
                self.model(inputs, cache, input_embeddings, verify=verify), verify
            )
        capture = {int(i): None for i in capture_layer_ids or ()}
        h = self.model(inputs, cache, input_embeddings, capture=capture, verify=verify)
        target = full = None
        if verify == "exact" and h.shape[0] == 1 and h.shape[1] > 1 and not observe:
            # TASK native-verify-lmhead-screen-a: the verify's argmax (rung 0 / screen).
            raw = kernels.multirow_gemv(self.lm_head.weight, _first(h))[None]
            logits = self.logits_from_hidden(h, verify, raw=raw)
            target, full = self.verify_head_argmax(h, raw)
        else:
            logits = self.logits_from_hidden(h, verify)
        captures = [capture[int(i)] for i in capture_layer_ids or ()]
        if observe:
            drafter.observe(scope, captures)
            return logits
        if return_hidden:
            return SimpleNamespace(
                logits=logits, hidden_states=captures + [h], gdn_states=None
            )
        if target is not None:
            return SimpleNamespace(logits=logits, hidden_states=captures, argmax=target,
                                   argmax_full=full)
        return SimpleNamespace(logits=logits, hidden_states=captures)

    # Rows that accept different counts would need a ragged conv rollback.
    _omlx_drafter_single_row = True

    def mtp_partial_rollback(self, cache, accepted: int, num_drafts: int) -> bool:
        """Drop the rejected drafts of a ``num_drafts + 1``-token verify."""
        rejected = int(num_drafts) - int(accepted)
        if rejected <= 0:
            return True
        keep = int(accepted) + 1
        width = self.args.text.sconv_kernel_size - 1
        for entry in cache:
            kv, conv = entry[0], entry[1]
            windows = getattr(conv, "_omlx_verify_xp", None)
            if windows is None or kv.trim(rejected) != rejected:
                return False
            if getattr(conv, "_et_verify_rows", False):
                # R1 envelope windows: the kept state is K - 1 row views.
                for slot, window in windows.items():
                    conv[slot] = tuple(
                        window[:, keep + j : keep + j + 1] for j in range(width)
                    )
            else:
                for slot, window in windows.items():
                    conv[slot] = window[:, keep : keep + width] * 1.0
            conv._omlx_verify_xp = None
        return True

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        accepted = int(accepted)
        if not self.mtp_partial_rollback(caches, accepted, int(block_size) - 1):
            raise RuntimeError("Inkling 2 verify rollback found no conv windows")
        return accepted

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        # One entry per layer visit: each loop pass keeps its own KV and conv
        # states.
        return [
            CacheList(KVCache(), ArraysCache(4)) for _ in range(self.model.num_visits)
        ]

    def sanitize(self, weights: dict) -> dict:
        out, formats = sanitize_weights(self, weights)
        args = self.args.text
        hidden, inter = args.hidden_size, args.intermediate_size
        experts = args.n_routed_experts
        for idx, fmt in formats.items():
            mod = self.model.layers[idx].mlp.experts
            spec = expert_quant_spec(fmt)
            if mod.w13.mode != spec["mode"]:
                mod.w13 = ExpertProj(experts, 2 * inter, hidden, spec)
                mod.w2 = ExpertProj(experts, hidden, inter, spec)
        return out

    @property
    def cast_predicate(self):
        def predicate(key: str) -> bool:
            # Attention-residual and loop message queries, router and NVFP4
            # tensor scales are FP32 in the source checkpoint and stay FP32.
            # The loop controller weights are widened to FP32 at load.
            return not (
                key.endswith(".query")
                or key.endswith("router_weight")
                or key.endswith("router_bias")
                or key.endswith(".global_scale")
                or key.endswith("loop_down")
                or key.endswith("loop_gain_forget")
            )

        return predicate
