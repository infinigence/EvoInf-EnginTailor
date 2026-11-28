"""RoPE -- rotary position embedding. The op that tells attention *where* each
token is, by rotating q and k by an angle that grows with position.

RoPE is pure elementwise arithmetic -- no big matmul -- so it is *memory-bound*:
its speed is set by how many times you read/write the tensor, i.e. how many
pointwise CUDA kernels you launch. That makes it a perfect teaching case for a
different kind of optimization than attention/mlp: not "call a fused GEMM" but
"stop bouncing data through memory."

  reference    : the textbook Llama/HF "rotate_half" form. Builds the rotated
                 copy with a cat, then q*cos + rot*sin. Clear, several passes.
  split_halves : the same rotation written directly on the two halves --
                 out1 = q1*c - q2*s ;  out2 = q2*c + q1*s -- which is what a
                 real CUDA RoPE kernel computes, and avoids materializing the
                 full rotate_half copy. Same numbers (check proves it).

(cos and sin are the precomputed position tables, already gathered for these
tokens -- exactly how a serving engine keeps them: computed once, reused.)

Shapes: q is (n_tokens, n_heads, head_dim); cos/sin are (n_tokens, head_dim),
built as cat(freqs, freqs) so their two halves are identical.
"""

from __future__ import annotations

import torch

from ..harness import Op


def _rotate_half(x):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat((-x2, x1), dim=-1)


def reference(q, cos, sin):
    # cos/sin: (T, D) -> (T, 1, D) to broadcast over heads.
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin


def split_halves(q, cos, sin):
    # The kernel-shaped version. Because cos/sin are cat(f, f), their first and
    # second halves are equal, so we only need one half of each.
    d = q.shape[-1] // 2
    c = cos[:, None, :d]  # (T, 1, d)
    s = sin[:, None, :d]
    q1, q2 = q[..., :d], q[..., d:]
    o1 = q1 * c - q2 * s
    o2 = q2 * c + q1 * s
    return torch.cat((o1, o2), dim=-1)


def make_inputs(seed=0, n_tokens=8192, n_heads=32, head_dim=128,
                theta=10000.0, dtype=torch.float32, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(n_tokens, n_heads, head_dim, generator=g, dtype=dtype, device=device)
    # Precompute the position tables, exactly as an engine would (once, reused).
    positions = torch.arange(n_tokens, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = positions[:, None] * inv_freq[None, :]          # (T, D/2)
    emb = torch.cat((freqs, freqs), dim=-1)                 # (T, D)
    return {"q": q, "cos": emb.cos().to(dtype), "sin": emb.sin().to(dtype)}


rope = Op(
    name="rope",
    reference=reference,
    make_inputs=make_inputs,
    variants={"split_halves": split_halves},
)


# --------------------------------------------------------------------------- #
# fused q+k RoPE  (task/qwen3-4b-sm103-rope-qknorm)
#
# The decode graph applies RoPE to q and k every layer as a chain of pointwise
# kernels (mul/rotate_half/mul/add, x2 tensors x 36 layers) — ~22% of decode
# GPU-busy on the SM103, hundreds of tiny launches/token. flashinfer's rope
# rotates BOTH tensors over all heads in ONE fused kernel, collapsing that chain.
# Distinct op (two tensors + positions/theta), kept as its own portfolio so
# report()/rope_selftest re-score it every run.
# --------------------------------------------------------------------------- #

def qk_reference(q, k, cos, sin, positions, theta):
    """Fused-op oracle: the reference rotate_half rotation on BOTH q and k. Returns
    the rotated pair stacked on the head axis so the harness compares one tensor
    (per-tensor equality is what matters; the stack just carries both)."""
    return torch.cat([reference(q, cos, sin), reference(k, cos, sin)], dim=1)


def qk_flashinfer(q, k, cos, sin, positions, theta):
    """Single fused flashinfer.rope kernel over all q AND k heads for one step.

    VERDICT (kept): the WINNER's kernel for the Qwen3-4B/SM103 graph-decode RoPE
    task — replaces the per-tensor reference rope (many pointwise launches/token)
    with one launch. interleave=False is the NeoX / rotate_half form, matching the
    reference; cos/sin are computed inside the kernel from pos_ids + theta. bf16
    numerics (rope_selftest): exact at position 0, else <=1 bf16 ULP (~1.6e-2) on
    ~20% of elements — the same faithful-fusion class the teacher-forced top-1
    gate (>=98%) accepts. GPU-only: report() shows ERR on CPU."""
    import flashinfer
    qr, kr = flashinfer.rope.apply_rope_pos_ids(
        q.contiguous(), k.contiguous(), positions.to(torch.int32),
        interleave=False, rope_theta=float(theta),
    )
    return torch.cat([qr.view_as(q), kr.view_as(k)], dim=1)


def qk_make_inputs(seed=0, n_tokens=1, n_heads=32, n_kv=8, head_dim=128,
                   theta=1000000.0, dtype=torch.float32, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(n_tokens, n_heads, head_dim, generator=g, dtype=dtype, device=device)
    k = torch.randn(n_tokens, n_kv, head_dim, generator=g, dtype=dtype, device=device)
    positions = torch.arange(n_tokens, device=device, dtype=torch.int64)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = positions[:, None].float() * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return {"q": q, "k": k, "cos": emb.cos().to(dtype), "sin": emb.sin().to(dtype),
            "positions": positions, "theta": theta}


rope_qk = Op(
    name="rope_qk",
    reference=qk_reference,
    make_inputs=qk_make_inputs,
    variants={"flashinfer_fused": qk_flashinfer},  # WINNER (GPU-only)
)


def rope_selftest():
    """Proof for the fused flashinfer rope at the REAL decode dtype/shape (bf16,
    (nnz, 32|8, 128), theta 1e6): per-tensor max error and fraction of elements
    differing from the reference, across a few positions. Requires CUDA +
    flashinfer. Mirrors ops.rmsnorm.add_selftest — the honest bf16-ULP evidence
    behind the op-filter's 1e-4 FLAG."""
    if not torch.cuda.is_available():
        print("rope_selftest: needs CUDA; skipped.")
        return
    import flashinfer
    dev, dt, theta = "cuda", torch.bfloat16, 1000000.0
    nh, nkv, d = 32, 8, 128
    for pos_list in [[0], [37], [255], [10, 55, 128, 3]]:
        positions = torch.tensor(pos_list, device=dev, dtype=torch.int64)
        nnz = positions.shape[0]
        torch.manual_seed(0)
        q = torch.randn(nnz, nh, d, device=dev, dtype=dt)
        k = torch.randn(nnz, nkv, d, device=dev, dtype=dt)
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, device=dev).float()[::2] / d))
        freqs = positions[:, None].float() * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(dt), emb.sin().to(dt)
        q_ref, k_ref = reference(q, cos, sin), reference(k, cos, sin)
        q_fi, k_fi = flashinfer.rope.apply_rope_pos_ids(
            q.contiguous(), k.contiguous(), positions.to(torch.int32),
            interleave=False, rope_theta=theta)
        qerr = (q_fi.float() - q_ref.float()).abs().max().item()
        kerr = (k_fi.float() - k_ref.float()).abs().max().item()
        qdiff = (q_fi != q_ref).float().mean().item()
        print(f"  pos={str(pos_list):16}  q_max_err={qerr:.2e}  k_max_err={kerr:.2e}"
              f"  q_frac_diff={qdiff:.1%}")


if __name__ == "__main__":
    rope.report()
    print()
    rope_qk.report()
    print("\n  fused q+k rope decode-shape self-test (bf16 ULP class):")
    rope_selftest()
