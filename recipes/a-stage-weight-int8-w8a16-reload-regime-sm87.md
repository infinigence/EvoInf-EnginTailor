---
id:          a-stage-weight-int8-w8a16-reload-regime-sm87
op:          gemm.projection
technique:   weight-only-quantization
bottleneck:  memory-bandwidth
hardware:    jetson_orin (sm_87, Ampere; INT8 TC yes, NO FP8 TC; 4 MB L2)
regime:      pi05 VLA A-stage denoise, B=1, suffix M=50, 18 layers × 10 flow steps
verdict:     CONDITIONAL
effect:      candidate e2e 315.3 -> 303.9 ms (-11.4 ms / -3.6%) fresh-process paired, gate relerr UNCHANGED at the bf16 tip's own 3.906e-3; net-positive faithful substrate below the campaign 5%/20 ms WIN bar (A-GEMM reload is only ~42 ms, so weight-only quant caps ~13 ms faithful)
evidence:    enginetailor.models.pi05.gate PASS quant-ON (relerr 3.906e-3 == tip) AND quant-OFF byte-identical (3.906e-3); negative-control convicts (1.169); default path untouched (env-gated OFF)
source:      runs/pi05-enginetailor-orin-a-weight-quant
date:        2026-07-26
model-scope: dual-expert VLA, gemma-300m action expert, gqa 8:1, head_dim 256
preconditions: the A GEMMs are HBM-weight-reload bound (nsys: working set ≫ L2 across 18 layers × 10 steps); a dequant-FUSED W8A16 kernel exists (int8 weight loaded 1 byte/elem, up-converted to bf16 in-register, fp32 accumulate, per-channel scale in the epilogue — NEVER a separate dequant pass that re-materialises a bf16 weight in HBM); the e2e model gate is the accept authority
failure-modes: trusting the isolated single-weight in-graph microbench (it keeps ONE weight L2-hot, so BOTH bf16 and int8 read from L2 and the byte-cut shows 1.0x — build a distinct-weight sweep to reproduce HBM reload); fp8 on sm_87 (no FP8 TC → software e4m3→bf16 cast runs 0.1-0.6x bf16, DEAD); quantising narrow-N projections (k/v N=256: the int8 conversion/launch overhead beats the byte-cut, 0.56x); reading the quant razor as monotonic (down alone with gate/up = 4.9e-3, but down COMPOSED with q,o = 1.95e-2 — gate the exact composed role set); L-stage weight quant (M=968 is compute-bound, not reload-bound → 1.01x AND unfaithful 2-4e-2)
---

## Mechanism

The π₀.₅ Orin tip (313 ms) is fully GPU-bound; nsys attributed ~45 ms of the
A-stage to the Gemma-300M expert GEMMs, which are **HBM weight-reload bound**: at
B=1 / suffix M=50 the arithmetic intensity is far below the sm_87 compute ridge,
so the ~623 MB of expert weights are re-read from HBM on every one of the 10
denoise steps (18 layers × ~35 MB ≫ 4 MB L2, so nothing stays resident between
reuses). When a GEMM is reload-bound, cutting the weight **bytes** cuts the reload
time — so an int8 (1-byte) weight, dequantised **inside** the GEMM, tracks a
speedup while bf16 activations + fp32 accumulate keep the math faithful.

sm_87 has INT8 tensor cores but **no FP8 tensor cores**, and at M=50 the GEMM is
bandwidth-bound not compute-bound, so the win is purely the byte-cut — a **W8A16**
kernel (int8 weight → bf16 in-register → bf16×bf16 MMA, fp32 accumulate,
per-output-channel fp32 scale folded into the epilogue), not W8A8-INT8-TC.

## The L2-hot microbench trap (the load-bearing methodology point)

The box's CUPTI-free microbench captures ONE op in a tiny CUDA graph and replays
it 200×. For a GEMM that keeps the **same** weight resident in the 4 MB L2 across
all replays — so both bf16 and int8 read the weight from L2, not HBM, and the
byte-cut shows **1.03x** (break-even). That reading is an artifact of the
measurement, not the lever. Reproduce the real regime with a **distinct-weight
sweep** (drive all 18 layers' weights in one graph, 18 × ~8 MB ≫ L2): the same
kernel then shows **gate 1.68× / up 1.69× / q 1.54×**, and the 7-role sum
(4.26 ms/step × 10) recovers nsys's ~45 ms exactly. Byte-cut 2.0× realises as a
~1.6× kernel speedup (~80% realisation; the shortfall is the int8→bf16 cast +
M=50 tensor-core under-fill + non-weight traffic).

## Role selection is faithfulness-limited AND non-monotonic

Same-session e2e gate over role subsets (stock 8e-3 bar):

| roles | e2e relerr | Δwall |
|---|---|---|
| gate,up,q | **3.906e-3 (== tip)** | **+10.0 ms** |
| gate,up,q,o | 5.9e-3 | +10.0 ms (o adds ~0 speed) |
| mlp (gate,up,down) | 4.9e-3 | +9.4 ms |
| gate,up,down,q,o | **1.95e-2 (OVER)** | +11.8 ms |
| all 7 | 2.7e-2 (OVER) | +8.8 ms |

`down` is net-positive (1.14×) but its per-channel int8 error, **composed** with q
and o, blows the e2e relerr to 1.95e-2 — even though `down` alone with gate/up is
4.9e-3. The razor is non-monotonic; gate the composed set. The faithful,
net-positive, zero-added-error default is **gate,up,q** (+11.4 ms fresh-process,
relerr == tip).

## Why not WIN

The whole A-GEMM reload is ~42 ms; the faithful subset (gate,up,q ≈ 58% of it) at
the realised ~1.6× saves ~11-12 ms, and the excluded roles add ≤1.2 ms faithfully.
So weight-only quant on this A-stage caps ~13 ms < the 15.65 ms (5%) WIN bar — a
roofline ceiling, not a tuning gap. It is a durable ENABLE that stacks toward the
~200 ms goal behind an env kill-switch; the next byte-cut lever would need the L
stage (compute-bound, needs INT8-TC W8A8 + a razor-safe activation quant) or a
finer (per-group) weight quant to make `down` faithful for ~1 ms more.

## Applicability

Any reload-bound B=1 projection stack on Ampere-class embedded GPUs. Order:
(1) confirm reload-bound with a DISTINCT-weight sweep, never a single-weight
microbench; (2) fuse the dequant into the GEMM (no bf16 weight in HBM); (3) skip
narrow-N projections (overhead > byte-cut); (4) gate the exact composed role set
against the e2e model gate (non-monotonic); (5) accept the roofline ceiling —
weight-only quant pays only the reload-bound share.
