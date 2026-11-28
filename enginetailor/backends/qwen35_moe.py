"""Narrow public-kernel adapters for Qwen3.5-MoE native block FP8.

Only documented package APIs are used here.  The runtime never imports an
SGLang model, scheduler, cache manager, or server.  Checkpoint scales are
dequantization multipliers (``float ~= fp8 * weight_scale_inv``); they remain
floating scales and are never rounded to UE8M0.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


BLOCK = 128
FP8_DTYPE = torch.float8_e4m3fn


@dataclass(frozen=True)
class DenseFP8Weight:
    data: torch.Tensor
    # FlashInfer MN-major layout: [K/128, N/128], fp32 contiguous.
    scale_mn: torch.Tensor

    @classmethod
    def from_checkpoint(cls, data: torch.Tensor, scale_inv: torch.Tensor):
        if data.ndim != 2 or scale_inv.shape != (
            (data.shape[0] + BLOCK - 1) // BLOCK,
            (data.shape[1] + BLOCK - 1) // BLOCK,
        ):
            raise ValueError(
                f"invalid block-FP8 weight/scale shapes {tuple(data.shape)} / "
                f"{tuple(scale_inv.shape)}"
            )
        if data.dtype != FP8_DTYPE:
            raise TypeError(f"expected E4M3 checkpoint weight, got {data.dtype}")
        return cls(data.contiguous(), scale_inv.T.float().contiguous())

    @property
    def scale_checkpoint(self) -> torch.Tensor:
        return self.scale_mn.T


@dataclass(frozen=True)
class ExpertFP8Weight:
    # w13 is [E,2I,H] ordered [up,gate], matching FlashInfer's X1/X2 contract.
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor


def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token, group-128 E4M3 quantization.

    Returns data plus MN-major scales ``[K/128,M]`` used by both the dense and
    fused-MoE public APIs. The transparent PyTorch expression keeps FlashInfer
    as the one admitted external backend for each GEMM role and preserves
    floating (not UE8M0-rounded) scales.
    """
    shape = x.shape
    flat = x.reshape(-1, shape[-1]).contiguous()
    if flat.shape[1] % BLOCK:
        raise ValueError(f"activation K={flat.shape[1]} is not block-{BLOCK} aligned")
    groups = flat.view(flat.shape[0], -1, BLOCK)
    scale = groups.abs().float().amax(dim=-1).clamp_min(1e-4) / 448.0
    data = (groups * scale.reciprocal().unsqueeze(-1)).to(FP8_DTYPE).view_as(flat)
    return data, scale.T.contiguous()


def dense_fp8_linear(x: torch.Tensor, weight: DenseFP8Weight) -> torch.Tensor:
    """Checkpoint-native E4M3 (1x128 act, 128x128 weight) linear."""
    from flashinfer.gemm import gemm_fp8_nt_groupwise  # noqa: PLC0415

    shape = x.shape
    xq, xscale_mn = quantize_activation(x)
    out = gemm_fp8_nt_groupwise(
        xq,
        weight.data,
        xscale_mn.float(),
        weight.scale_mn,
        scale_major_mode="MN",
        scale_granularity_mnk=(1, BLOCK, BLOCK),
        out_dtype=torch.bfloat16,
        backend="cutlass",
    )
    return out.reshape(*shape[:-1], weight.data.shape[0])


def dequantize_weight(weight: DenseFP8Weight, dtype=torch.bfloat16) -> torch.Tensor:
    """Explicit independent fixture/oracle dequantization, never persisted."""
    scale = weight.scale_checkpoint
    expanded = scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    expanded = expanded[: weight.data.shape[0], : weight.data.shape[1]]
    return (weight.data.float() * expanded).to(dtype)


def reference_linear(x: torch.Tensor, weight: DenseFP8Weight) -> torch.Tensor:
    return F.linear(x, dequantize_weight(weight, dtype=x.dtype))


def route_top8(hidden: torch.Tensor, gate_weight: torch.Tensor):
    flat = hidden.reshape(-1, hidden.shape[-1])
    logits = F.linear(flat, gate_weight).float()
    # Transformers uses the default sorted=True top-k.  Preserve the slot
    # ordering as well as the selected set so routing replay is exact.
    values, indices = torch.topk(logits, 8, dim=-1, largest=True, sorted=True)
    scores = torch.softmax(values, dim=-1).to(hidden.dtype)
    return logits, indices, scores


def fused_moe_fp8(
    hidden: torch.Tensor,
    routing_logits: torch.Tensor,
    weight: ExpertFP8Weight,
    *,
    routing_replay_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FlashInfer SM100 fused MoE with Transformers-equivalent routing."""
    from flashinfer import trtllm_fp8_block_scale_moe  # noqa: PLC0415

    flat = hidden.reshape(-1, hidden.shape[-1])
    xq, xscale_mn = quantize_activation(flat)
    experts = weight.w13.shape[0]
    intermediate = weight.w2.shape[-1]
    out = trtllm_fp8_block_scale_moe(
        routing_logits,
        None,
        xq,
        xscale_mn,
        weight.w13,
        weight.w13_scale,
        weight.w2,
        weight.w2_scale,
        experts,
        8,
        None,
        None,
        intermediate,
        0,
        experts,
        1.0,
        # Transformers Qwen3.5 is Softmax -> TopK -> renormalize.  FlashInfer
        # exposes that exact rounding/order contract as RenormalizeNaive (4).
        routing_method_type=4,
        norm_topk_prob=True,
        routing_replay_out=routing_replay_out,
        tune_max_num_tokens=32768,
    )
    return out.reshape_as(hidden)


def gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_log: torch.Tensor,
    beta: torch.Tensor,
    recurrent_v_k: torch.Tensor,
) -> torch.Tensor:
    """Public FlashInfer SM100 chunk-GDN adapter.

    VERDICT (STAGE-1 REQUIRED): admitted as the sole prefill GDN backend;
    acceptance is contingent on the independent Transformers fixture and the
    model gate.  State is BF16 ``[B,HV,V,K]`` and remains in that layout.
    """
    from flashinfer.gdn_prefill import chunk_gated_delta_rule  # noqa: PLC0415

    batch, tokens = q.shape[:2]
    total = batch * tokens
    cu = torch.arange(0, total + 1, tokens, dtype=torch.int32, device=q.device)
    # The public SM100 chunk kernel's in-kernel norm convention does not match
    # the Transformers oracle (and can become non-finite on ordinary BF16
    # inputs). Normalize explicitly in FP32, then disable its internal path.
    q = (q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)).to(q.dtype)
    k = (k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)).to(k.dtype)
    core, last = chunk_gated_delta_rule(
        q.reshape(total, q.shape[2], q.shape[3]).contiguous(),
        k.reshape(total, k.shape[2], k.shape[3]).contiguous(),
        v.reshape(total, v.shape[2], v.shape[3]).contiguous(),
        g=g_log.reshape(total, v.shape[2]).float().exp().contiguous(),
        beta=beta.reshape(total, v.shape[2]).float().contiguous(),
        initial_state=recurrent_v_k,
        output_final_state=True,
        output_state=torch.empty_like(recurrent_v_k),
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=False,
    )
    recurrent_v_k.copy_(last)
    return core.reshape(batch, tokens, v.shape[2], v.shape[3])


def gdn_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    recurrent_v_k: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """Public FlashInfer BF16-state decode adapter.

    VERDICT (STAGE-1 REQUIRED): admitted as the sole recurrent GDN backend;
    the kernel updates the static V-major/K-last state in place.
    """
    from flashinfer.gdn_decode import (  # noqa: PLC0415
        gated_delta_rule_decode_pretranspose,
    )

    core, _ = gated_delta_rule_decode_pretranspose(
        q,
        k,
        v,
        recurrent_v_k,
        A_log,
        a,
        dt_bias,
        b,
        use_qk_l2norm=True,
    )
    return core


def full_attention(q, k, v, causal_mask):
    """FlashInfer causal GQA over an appended dense KV prefix.

    VERDICT (STAGE-1 REQUIRED): public single-request prefill/decode kernels
    replace SDPA after the exact 32K B16 admission test proved SDPA's growing-
    context workspace exceeds the capacity ledger.  The fixed 128-step
    megagraph bakes one known KV length per step, so the usual dynamic-prefix
    capture objection does not apply. Independent eager attention is the
    oracle.
    """
    from enginetailor.backends.attention import qwen35_full_attention  # noqa: PLC0415

    return qwen35_full_attention(q, k, v, causal_mask)


def reference_moe(
    hidden: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_scores: torch.Tensor,
    weight: ExpertFP8Weight,
) -> torch.Tensor:
    """Explicit selected-expert oracle used by fixtures and the negative control."""
    flat = hidden.reshape(-1, hidden.shape[-1])
    output = torch.zeros_like(flat)
    hit = torch.unique(topk_indices)
    for expert_tensor in hit:
        expert = int(expert_tensor)
        token_slot = (topk_indices == expert).nonzero(as_tuple=False)
        if token_slot.numel() == 0:
            continue
        tokens, slots = token_slot[:, 0], token_slot[:, 1]
        x = flat.index_select(0, tokens)
        w13 = DenseFP8Weight.from_checkpoint(
            weight.w13[expert], weight.w13_scale[expert]
        )
        w2 = DenseFP8Weight.from_checkpoint(weight.w2[expert], weight.w2_scale[expert])
        up, gate = reference_linear(x, w13).chunk(2, dim=-1)
        y = reference_linear(F.silu(gate) * up, w2)
        y = y * topk_scores[tokens, slots, None]
        output.index_add_(0, tokens, y.to(output.dtype))
    return output.reshape_as(hidden)


def rms_norm_offset(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3.5 stores a zero-centered norm weight and applies ``1 + weight``."""
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + weight.float())).to(x.dtype)


def gated_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    # The GDN-local gated norm is the exception: its checkpoint weight is
    # one-centered and is multiplied directly, unlike decoder RMSNorm weights.
    y = weight.float() * y.to(x.dtype)
    return (y * F.silu(gate.float())).to(x.dtype)
