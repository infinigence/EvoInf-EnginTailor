"""SwiGLU MLP -- the feed-forward block in Llama, Qwen, DeepSeek, GLM. After
attention mixes tokens, this mixes *features*, and it's where most of the model's
FLOPs and weights live. So its optimization is a matmul lesson.

The math:  out = ( silu(x @ W_gate) * (x @ W_up) ) @ W_down

Two projections up (gate, up), a gated activation, one projection back down.
The classic serving optimization is here:

  reference   : two separate GEMMs for gate and up (the "unfused" form).
  single_gemm : gate and up weights are stored as ONE fused matrix W_gate_up,
                so it's ONE bigger GEMM, then split. A single large matmul keeps
                the tensor cores busier than two smaller ones (less launch
                overhead, better tiling). Same result; check proves it. This is
                exactly the `gate_up_proj` fusion real engines ship.

The win is regime-dependent (measured on a SM100): ~1.28x at decode-batch
(M=8, launch/memory-bound) but only ~1.0x at large prefill M, where the two big
GEMMs already saturate the tensor cores. Lesson: an optimization's payoff
depends on the shape you actually run -- profile decode and prefill separately.

We pass the already-fused W_gate_up as the input (that's how engines store it);
`reference` slices it back into two to *simulate* the unfused two-GEMM path, so
the comparison is fair -- both start from identical weights.

Shapes: x (n_tokens, dim); w_gate_up (dim, 2*inter); w_down (inter, dim).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..harness import Op


def reference(x, w_gate_up, w_down):
    inter = w_gate_up.shape[1] // 2
    gate = x @ w_gate_up[:, :inter]   # GEMM #1
    up = x @ w_gate_up[:, inter:]     # GEMM #2
    h = F.silu(gate) * up
    return h @ w_down


def single_gemm(x, w_gate_up, w_down):
    gate_up = x @ w_gate_up           # ONE fused GEMM
    inter = gate_up.shape[1] // 2
    gate, up = gate_up[:, :inter], gate_up[:, inter:]
    h = F.silu(gate) * up
    return h @ w_down


def make_inputs(seed=0, n_tokens=4096, dim=4096, inter=14336,
                dtype=torch.float32, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    # Scale weights by 1/sqrt(fan_in) so activations stay ~unit -- keeps the
    # reference an honest oracle (no fp overflow inflating the "error").
    return {
        "x": torch.randn(n_tokens, dim, generator=g, dtype=dtype, device=device),
        "w_gate_up": torch.randn(dim, 2 * inter, generator=g, dtype=dtype, device=device) / dim ** 0.5,
        "w_down": torch.randn(inter, dim, generator=g, dtype=dtype, device=device) / inter ** 0.5,
    }


mlp = Op(
    name="mlp (swiglu)",
    reference=reference,
    make_inputs=make_inputs,
    variants={"single_gemm": single_gemm},
)


if __name__ == "__main__":
    mlp.report()
