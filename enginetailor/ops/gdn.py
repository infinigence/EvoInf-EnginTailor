"""Gated DeltaNet (GDN) — the linear-attention half of Qwen3.5.

Reference (oracle) implementations of the two recurrence forms:

  * ``chunk``     — parallel prefill over a sequence (chunked delta rule)
  * ``recurrent`` — one-token decode stepping the SSM state

Ported from HuggingFace ``transformers.models.qwen3_5`` torch fallbacks so
the enginetailor harness can treat GDN like any other Op: reference stays sacred;
faster kernels (flashinfer / fla) land as named variants later.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..harness import Op

try:
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as _fi_chunk_gated_delta_rule

    HAVE_FLASHINFER_GDN_PREFILL = True
except ImportError:
    _fi_chunk_gated_delta_rule = None
    HAVE_FLASHINFER_GDN_PREFILL = False


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def causal_conv1d_fn(x, weight, bias=None, activation="silu"):
    """Depthwise causal conv over (B, C, T). ``weight`` is (C, K)."""
    # x: (B, C, T); pad left by K-1 so output length == T
    k = weight.shape[-1]
    x_pad = F.pad(x, (k - 1, 0))
    out = F.conv1d(x_pad, weight.unsqueeze(1), bias, groups=x.shape[1])
    if activation == "silu":
        out = F.silu(out)
    return out


def causal_conv1d_update(x, conv_state, weight, bias=None, activation="silu"):
    """Single/multi-token decode update; mutates ``conv_state`` in place.

    x: (B, C, T); conv_state: (B, C, K); weight: (C, K)
    """
    _, _, seq_len = x.shape
    state_len = conv_state.shape[-1]
    x_new = torch.cat([conv_state, x], dim=-1).to(weight.dtype)
    conv_state.copy_(x_new[:, :, -state_len:])
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=x.shape[1])
    out = out[:, :, -seq_len:]
    if activation == "silu":
        out = F.silu(out)
    return out.to(x.dtype)


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """Prefill GDN. query/key/value: (B, T, H, D); g/beta: (B, T, H)."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def flashinfer_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
):
    """FlashInfer chunked GDN prefill variant with the torch-oracle conventions.

    VERDICT (MERGED / task qwen35-2b-rtx5070-prefill-gdn-flashinfer):
    FlashInfer's SM120 kernel is the accepted chunk-core candidate for fresh
    Qwen3.5 prefill when Q/K are pre-normalized here and the kernel receives
    positive alpha=`exp(g)`. The in-kernel QK norm and raw-g inputs were
    rejected by isolation (NaNs or large drift). Final state is transposed back
    from FlashInfer's [N,H,V,K] layout to the torch cache's [B,H,K,V].
    """
    if not HAVE_FLASHINFER_GDN_PREFILL or _fi_chunk_gated_delta_rule is None:
        raise ImportError("flashinfer.gdn_prefill.chunk_gated_delta_rule unavailable")
    if not query.is_cuda:
        raise ValueError("flashinfer_chunk_gated_delta_rule expects a cuda device")
    if query.ndim != 4 or query.shape[0] != 1:
        raise ValueError(
            "flashinfer_chunk_gated_delta_rule expects query/key/value layout (1,T,H,D)"
        )

    initial_dtype = query.dtype
    batch_size, sequence_length, num_heads, head_dim = query.shape
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    q = query.reshape(sequence_length, num_heads, head_dim).contiguous()
    k = key.reshape(sequence_length, key.shape[2], key.shape[3]).contiguous()
    v = value.reshape(sequence_length, value.shape[2], value.shape[3]).contiguous()
    alpha = g.reshape(sequence_length, -1).float().exp().contiguous()
    beta = beta.reshape(sequence_length, -1).float().contiguous()
    fi_initial = None
    if initial_state is not None:
        fi_initial = initial_state.transpose(-1, -2).contiguous()
    if cu_seqlens is None:
        cu_seqlens = torch.tensor(
            [0, sequence_length], device=query.device, dtype=torch.int64
        )

    out, last = _fi_chunk_gated_delta_rule(
        q,
        k,
        v,
        g=alpha,
        beta=beta,
        initial_state=fi_initial,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
    )
    core_attn_out = out.reshape(batch_size, sequence_length, out.shape[1], out.shape[2])
    core_attn_out = core_attn_out.contiguous().to(initial_dtype)
    last_recurrent_state = last.transpose(-1, -2).contiguous()
    if not output_final_state:
        last_recurrent_state = None
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False
):
    """Token-at-a-time GDN decode. Same layout as chunk form."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def make_inputs(seed=0, B=1, T=32, H=4, Dk=32, Dv=32, dtype=torch.float32, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    return {
        "q": torch.randn(B, T, H, Dk, generator=g, dtype=dtype, device=device),
        "k": torch.randn(B, T, H, Dk, generator=g, dtype=dtype, device=device),
        "v": torch.randn(B, T, H, Dv, generator=g, dtype=dtype, device=device),
        "g": torch.randn(B, T, H, generator=g, dtype=dtype, device=device) * 0.1 - 1.0,
        "beta": torch.rand(B, T, H, generator=g, dtype=dtype, device=device),
    }


def reference(q, k, v, g, beta):
    out, _ = torch_chunk_gated_delta_rule(
        q, k, v, g, beta, output_final_state=False, use_qk_l2norm_in_kernel=True
    )
    return out


def recurrent_path(q, k, v, g, beta):
    out, _ = torch_recurrent_gated_delta_rule(
        q, k, v, g, beta, output_final_state=False, use_qk_l2norm_in_kernel=True
    )
    return out


def flashinfer_path(q, k, v, g, beta):
    out, _ = flashinfer_chunk_gated_delta_rule(
        q, k, v, g, beta, output_final_state=False, use_qk_l2norm_in_kernel=True
    )
    return out


gdn = Op(
    name="gated_delta_net",
    reference=reference,
    variants={
        # Same math, sequential form — must match chunk within fp noise on short T.
        "recurrent": recurrent_path,
        "flashinfer_chunk": flashinfer_path,
    },
    make_inputs=make_inputs,
    atol=1e-3,
    rtol=1e-3,
)


if __name__ == "__main__":
    gdn.report()
