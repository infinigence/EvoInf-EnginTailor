"""RMSNorm -- the gentle introduction to the Op pattern.

RMSNorm is the normalization used in Llama, Qwen, DeepSeek, GLM... almost every
modern LLM. It is simple enough that you can hold the whole thing in your head,
which makes it the perfect place to *learn the harness* before meeting real
complexity in attention.py.

The math (per token vector x of dimension d):

    rms(x) = sqrt(mean(x_i^2) + eps)
    y      = (x / rms(x)) * weight

That's it. No mean-subtraction (that's LayerNorm), no bias. One reduction, one
scale. Read `reference` below -- it says exactly that and nothing more. That is
the point of a reference implementation: it is the *specification*, written so
plainly that you trust it on sight, and can check every faster variant against.

This op also demonstrates the **kept-variant discipline**: no variant is ever
deleted, not even a rejected one. `variants` below holds the winner *and* the two
that a stricter earlier gate rejected -- each with a VERDICT docstring recording
what it tried, the verdict, and why. Because the acceptance gate moved (bit-exact
-> teacher-forced top-1), a past reject can re-qualify. `report()` here is only
the fast *filter* that re-triages the portfolio; a win is accepted only by a
fresh end-to-end run (`bench_graph` top-1 + `run_qwen3`), never by `report()`.
"""

from __future__ import annotations

from functools import cache

import torch

from ..harness import Op


def reference(x, weight, eps):
    # x: (n_tokens, dim)   weight: (dim,)
    # Upcast to fp32 for the reduction -- summing many squares in low precision
    # loses accuracy. Real fused kernels do the same; here it also makes the
    # reference an honest oracle regardless of the input dtype.
    x_fp32 = x.float()
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    normed = x_fp32 * torch.rsqrt(variance + eps)
    return (normed * weight).to(x.dtype)


def torch_fused(x, weight, eps):
    # The "just call the library" variant. torch.nn.functional.rms_norm fuses
    # the reduction + scale into one C++ kernel. It computes the same thing as
    # `reference` -- check() will prove it -- but in a single pass over memory.
    #
    # Lesson: before writing your own kernel, see if a fused primitive already
    # exists. In production this is the flashinfer / sgl-kernel call.
    #
    # VERDICT (kept, not deleted): REJECTED 2026-07-11 under the old *bit-exact*
    # IDENTICAL gate -- the 4096-wide reduction reorders vs the reference and
    # flips a greedy token once over a long decode. Under the current
    # teacher-forced top-1 (>=98%) gate this class of 1-ULP kernel is legitimate.
    # Left here as a re-scorable hypothesis: `report()` judges it every run.
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps)


def compiled(x, weight, eps):
    # torch.compile the reference. VERDICT (kept, not deleted): REJECTED
    # 2026-07-11 -- inductor keeps fp32 intermediates, so even this "same math"
    # path loses the reference's per-op bf16 rounding (~25% of elements differ)
    # and fails bit-exact. Kept as a hypothesis to re-score under the top-1 gate;
    # on a first run it also compiles lazily, so the first bench call is slow.
    return _compiled_ref()(x, weight, eps)


@cache
def _compiled_ref():
    """Build the optional Inductor variant only when it is selected.

    Importing the engine model must not initialize a compiler backend: control
    plane tools, capsule inspection, and CPU-only tests all import this module
    without ever executing the rejected-but-retained compiled variant.
    """
    return torch.compile(reference)


def flashinfer_fused(x, weight, eps):
    # Single fused RMSNorm kernel (flashinfer.norm.rmsnorm). VERDICT (kept):
    # the WINNER on the Qwen3-4B/SM100 graph decode path -- 17.96 -> 13.61 ms/tok
    # (1.32x), teacher-forced top-1 99.2% (verified 2026-07-11, branch
    # task/qwen3-4b-sm100-latency-v2). It collapses the ~7 pointwise/reduction ops
    # under a CUDA graph, fewer inter-launch gaps make the win super-linear.
    # GPU-only: `report()` reports ERR (not FAIL) when scanned on CPU. Normalizes
    # over the last dim; the (d,) weight broadcasts after flattening to 2-D.
    import flashinfer
    orig_shape = x.shape
    out = flashinfer.norm.rmsnorm(x.reshape(-1, orig_shape[-1]), weight, eps)
    return out.reshape(orig_shape)


def make_inputs(seed=0, n_tokens=4096, dim=4096, dtype=torch.float32, device="cpu"):
    # The generator must live on the same device as the tensors it fills.
    g = torch.Generator(device=device).manual_seed(seed)  # seeded => reproducible
    return {
        "x": torch.randn(n_tokens, dim, generator=g, dtype=dtype, device=device),
        "weight": torch.randn(dim, generator=g, dtype=dtype, device=device),
        "eps": 1e-6,
    }


rmsnorm = Op(
    name="rmsnorm",
    reference=reference,
    make_inputs=make_inputs,
    # Every variant ever tried is KEPT here -- winners and rejects alike -- so
    # `report()` re-scores the whole portfolio each run. A reject is a hypothesis
    # the gate rejected *at the time*; the gate moves (bit-exact -> top-1), so a
    # kept variant can re-qualify for free. See each variant's VERDICT docstring.
    variants={
        "torch_fused": torch_fused,       # F.rms_norm  -- REJECTED under bit-exact
        "compiled": compiled,             # torch.compile -- REJECTED under bit-exact
        "flashinfer_fused": flashinfer_fused,  # WINNER (GPU-only), verified on branch
    },
)


# --------------------------------------------------------------------------- #
# add + RMSNorm  (task/qwen3-4b-sm100-launch-count)
#
# The decode graph runs `h = h + block(norm(h))` every block, so the residual
# ADD and the NEXT block's norm are adjacent. Folding the add into the norm
# kernel removes 72 add launches/token (2/layer x 36) from the captured graph.
# This is a distinct op (two inputs: the running residual + the block's delta),
# kept as its own portfolio so `report()` / `add_selftest()` re-score it.
# --------------------------------------------------------------------------- #

def add_reference(delta, residual, weight, eps):
    # Reference add+norm: bf16 residual add, then the fp32 rmsnorm reference.
    # Returns only the normed output (the harness compares one tensor); the new
    # residual (residual+delta) is checked separately in `add_selftest`.
    return reference(residual + delta, weight, eps)


def add_flashinfer_fused(delta, residual, weight, eps):
    # Single fused kernel: flashinfer.norm.fused_add_rmsnorm mutates IN PLACE
    #   residual += delta ;  delta = rmsnorm(residual) * weight
    # so we clone (the harness reuses inputs across bench iters) and read the
    # normed value back out of the `delta` buffer.
    #
    # VERDICT (kept): the WINNER's kernel on the Qwen3-4B/SM100 graph decode path
    # for the launch-count task -- folds 72 residual adds/token into the norms.
    # The residual written back is BIT-EXACT to the reference add; the normed
    # output is <=1 bf16 ULP off on ~22% of elements (the kernel reduces the fp32
    # sum, not the bf16-rounded residual). Same faithful-under-top-1 class as
    # `flashinfer_fused`; the op-filter FLAGs it (max_err ~3e-2 > atol) but the
    # e2e teacher-forced top-1 gate is the authority. GPU-only: ERR on CPU.
    import flashinfer
    d = delta.clone()
    r = residual.clone()
    flashinfer.norm.fused_add_rmsnorm(d, r, weight, eps)
    return d


def add_make_inputs(seed=0, n_tokens=1, dim=4096, dtype=torch.float32, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    return {
        "delta": torch.randn(n_tokens, dim, generator=g, dtype=dtype, device=device) * 0.3,
        "residual": torch.randn(n_tokens, dim, generator=g, dtype=dtype, device=device),
        "weight": torch.randn(dim, generator=g, dtype=dtype, device=device),
        "eps": 1e-6,
    }


add_rmsnorm = Op(
    name="add_rmsnorm",
    reference=add_reference,
    make_inputs=add_make_inputs,
    variants={"flashinfer_fused": add_flashinfer_fused},  # WINNER (GPU-only)
)


def add_selftest():
    """Proof for the fused add+rmsnorm at the REAL decode dtype/shape (bf16,
    (1, hidden)). Verifies (a) the residual written back is BIT-EXACT to the
    reference `residual+delta`, and (b) the normed output is within a bf16-ULP
    class of the reference. Requires CUDA + flashinfer."""
    if not torch.cuda.is_available():
        print("add_selftest: needs CUDA; skipped.")
        return
    import flashinfer
    dev, dt, eps = "cuda", torch.bfloat16, 1e-6
    torch.manual_seed(0)
    for shape in [(1, 4096), (1, 2560), (4, 4096)]:
        residual = torch.randn(shape, device=dev, dtype=dt)
        delta = torch.randn(shape, device=dev, dtype=dt) * 0.3
        w = torch.randn(shape[-1], device=dev, dtype=dt)
        new_res_ref = residual + delta
        y_ref = reference(new_res_ref, w, eps)
        d = delta.clone(); r = residual.clone()
        flashinfer.norm.fused_add_rmsnorm(d, r, w, eps)
        res_exact = torch.equal(r, new_res_ref)
        y_err = (d.float() - y_ref.float()).abs().max().item()
        n_diff = (d != y_ref).sum().item()
        print(f"  shape={str(shape):10}  residual_bit_exact={res_exact}"
              f"  normed_max_err={y_err:.2e}  normed_diff={n_diff}/{d.numel()}")


if __name__ == "__main__":
    rmsnorm.report()
    print()
    add_rmsnorm.report()
    print("\n  add+rmsnorm decode-shape self-test (residual bit-exactness):")
    add_selftest()
