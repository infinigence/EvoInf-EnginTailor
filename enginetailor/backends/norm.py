"""RMSNorm backends. Oracle stays on ops.rmsnorm.reference."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference(x, weight, eps):
    # Same math as ops.rmsnorm.reference — kept here so backends are self-contained.
    x_f = x.float()
    out = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (out * weight.float()).to(x.dtype)


def torch_fused(x, weight, eps):
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)


def flashinfer(x, weight, eps):
    """Fused RMSNorm (flashinfer.norm.rmsnorm). GPU-only."""
    import flashinfer

    if not x.is_cuda:
        raise ValueError("flashinfer norm backend expects a cuda device")
    orig = x.shape
    out = flashinfer.norm.rmsnorm(x.reshape(-1, orig[-1]), weight, eps)
    return out.reshape(orig)


def get(name: str):
    return {
        "reference": reference,
        "torch_fused": torch_fused,
        "flashinfer": flashinfer,
    }[name]
