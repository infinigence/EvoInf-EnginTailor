---
id:          epilogue-transcendental-lowering
op:          gemm.projection
technique:   op-fusion
bottleneck:  compute-bound
hardware:    sm_100 (SM100)
regime:      prefill, batched (B>1), long-prompt; any GEMM with a fused value-epilogue
verdict:     WIN
effect:      fused DeepGEMM gate_up->SwiGLU epilogue cost over the identity store +0.0089 -> -0.0008 ms/layer @M=8192 (the epilogue becomes FREE); fused-vs-two-kernel 1.181x -> 1.200x; bf16 B16x512 wall 50.89 -> 50.27 ms
evidence:    GATE PASS 127/128 = 99.2% all 8 stages on the new default (no env), CONTROL PASS convicts at 14.8%; SASS instruction counts from nvcc -arch=sm_100a + cuobjdump; numbers in runs/qwen3-4b-sm100-deepgemm-body-default-on/RESULT.md
source:      task/qwen3-4b-sm100-deepgemm-body-default-on
date:        2026-07-20
model-scope: any
preconditions: a value-epilogue (activation computed from accumulators inside the GEMM) rather than a standalone pointwise kernel; the activation contains a transcendental or a division; output element count large enough that per-element instruction count matters (M*N >= ~10M)
failure-modes: hardware-approximate transcendentals break BIT-EXACT equality with the standalone kernel (here 99.96% instead of 100.00%, max abs 6.25e-2 = one bf16 ULP) so a --strict A/B must keep the exact formulation as a kill switch; tanh.approx is fp32-only and ~2 ULP, so it is wrong for an fp32-output epilogue that must match a reference bit-for-bit
---

## Mechanism

Once an activation is fused into a GEMM epilogue, it stops being a
**bandwidth** problem and becomes an **instruction-count** problem. The
standalone kernel it replaced was memory-bound — its arithmetic was free
because it was waiting on HBM. Inside the epilogue there is no HBM wait to hide
behind: the epilogue threads also drive the TMA store pipeline, so every extra
instruction per output element lands on the GEMM's critical path.

At Qwen3-4B's hot shape the epilogue runs `M*I = 8192*9728 = 79.7M` times per
layer. At that multiplicity the *lowering* of the activation dominates its
cost, and the naive expression is catastrophically expensive:

| formulation | SASS | SFU ops |
|---|---|---|
| `g / (1 + __expf(-g))` | **~60 instrs** — MUFU.EX2 + a full IEEE fp32 divide expanded to 17 LOP3 + 12 FFMA + **7 BRA** of denormal/overflow fixups | 1 |
| `__fdividef(g, 1 + __expf(-g))` | 4 instrs — MUFU.EX2 + MUFU.RCP + 2 FMUL | 2 |
| `0.5*g*(1 + tanh(0.5*g))` | **3 instrs** — MUFU.TANH + 2 FMUL | **1** |

The third row uses the algebraic identity `silu(g) = g*sigmoid(g) =
0.5*g*(1 + tanh(g/2))`, which Blackwell evaluates with the single hardware
`tanh.approx.f32` instruction. That is ~57 fewer instructions and half the SFU
pressure versus the naive form.

The effect is a **phase change, not a percentage**: measured against the stock
identity store, the SwiGLU epilogue went from costing +0.0089 ms/layer to
*saving* 0.0008 ms/layer — i.e. the halved D write now more than pays for the
activation. A value-epilogue that is free is what makes fusion safe to turn on
by default instead of gating it behind a shape-specific opt-in.

## Steps

1. Write the epilogue with the obvious expression first; get it correct.
2. **Read the SASS before optimizing the GEMM.** Compile the expression alone:
   ```
   nvcc -arch=sm_100a -cubin -o k.cubin k.cu && cuobjdump -sass k.cubin
   ```
   Count instructions per output element. Branches (`BRA`) in a pointwise
   epilogue are a red flag — they are IEEE fixup paths.
3. Eliminate IEEE division entirely. `x / y` in fp32 is never 1 instruction.
4. Look for an algebraic identity that maps onto a single MUFU: `tanh`, `ex2`,
   `rcp`, `rsq`, `sin`, `cos`, `lg2` all have hardware instructions.
5. Keep the exact formulation behind a compile-time switch as the kill switch,
   and re-run the end-to-end gate on the approximate one — the output rounding
   (bf16 here) absorbs most of the ~2 ULP.

## Gotchas

- **Measure the epilogue against the library's own identity store**, not
  against the two-kernel path. Fused-vs-two-kernel moved only 1.181x -> 1.200x
  and reads like noise; epilogue-vs-identity moved +0.0089 -> -0.0008 ms and
  shows the mechanism cleanly. Pick the denominator that isolates your change.
- Do not assume the fused kernel is faster than the identity kernel just
  because it writes half as much. Here it was *slower* until the activation was
  lowered properly — the store saving (~26 us) was being eaten by ~35 us of
  SFU + fixup work.
- `__expf` is already fine (1 FMUL + MUFU.EX2). The divide is the trap.
- This lesson is about lowering, not about the GEMM. The remaining body gap vs
  cuBLAS at this shape is a separate, structural issue — see the
  `## Why the body gap stayed open` section of the run RESULT.
