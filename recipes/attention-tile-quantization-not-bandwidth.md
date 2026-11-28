---
id:          attention-tile-quantization-not-bandwidth
op:          attention.sdpa
technique:   measurement-discipline
bottleneck:  tile-quantization
hardware:    sm_100 (SM100), cuDNN sdpa_sm80 legacy HMMA path; the mechanism is architecture-independent
regime:      attention whose SEQUENCE is far shorter than the selected kernel's tile (here q_len=32 in a 128-row tile), at any batch x heads count
verdict:     ANTI
effect:      A kernel sitting 10x off its DRAM-traffic floor looks like recoverable bandwidth and is not. Oasis-500M temporal SDPA measured 67.55 us/launch at 10.42x its memcpy floor with ncu reporting only 420 GB/s (6.7% of the 6.25 TB/s attainable line) -- but the cost is TILE QUANTIZATION x LOW OCCUPANCY, both properties of the selected kernel binary and neither reachable from the call site. sm__inst_executed_pipe_tensor.sum = 2,359,296 over 2304 CTAs = 1024 tensor instructions per CTA against a 64-instruction minimum for the real 32x32x64 QK^T + 32x64x32 PV at m16n8k16 = 16.0x wasted tensor math; launch__registers_per_thread = 255 (architectural max) forces 1 block/SM = 12.45% occupancy. 13 invocation-only variants were all torch.equal and NONE was faster (best 1.002x)
evidence:    runs/oasis-outofgraph-ddim-region/evidence/{ncu-sdpa.json,sdpa-cells.json,sdpa-sweeps.json}; runs/oasis-tip-roofline-census/evidence/temporal-layout-probe.json; enginetailor.models.oasis.gate 200f GATE PASS rel-L2 0.000e+00
source:      task/oasis-outofgraph-ddim-region
date:        2026-08-02
model-scope: any attention where the sequence dimension is much smaller than the kernel's tile -- diffusion denoisers over a short temporal window, B=1 decode, per-block cross-attention, sliding windows
preconditions: the kernel is a vendor attention binary chosen by a heuristic; achieved DRAM bandwidth is far below the attainable line; useful FLOPs are far below the part's capability
failure-modes: reading "6.7% of peak bandwidth" as headroom (it is a ratio to a line the kernel never touches); quoting the ratio at kernel-NAME level when one name serves several sites; concluding "far from roofline therefore tunable" without checking tile occupancy first
supersedes:
transfer:    sharpens single-launch-bytes-set-the-bandwidth-roofline -- that recipe fixed the DENOMINATOR (measure the attainable line, do not quote the datasheet); this one says that even a correct ratio to a correct line does not imply the gap is bandwidth. Ratio tells you the kernel is inefficient; it does not tell you WHY, and the why decides whether any route exists
---

`single-launch-bytes-set-the-bandwidth-roofline` taught this campaign to stop
quoting datasheet peak and measure the attainable line. This recipe is the next
mistake in the same family: **once you have an honest ratio, it is still not a
lever.** A 10× ratio says the kernel is inefficient. It does not say the
inefficiency is bandwidth, and if it is not, there is nothing at the call site to
recover.

## The three measurements that discriminate, cheapest first

**1. Sweep the sequence and watch for a flat line.** This is the cheapest and it
is nearly conclusive on its own:

| q_len = kv_len | 8 | 16 | **32 (model)** | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| µs | 66.82 | 67.08 | **67.66** | 68.37 | 113.45 | 95.02 |
| useful TFLOP/s | 0.56 | 2.25 | **8.93** | 35.34 | 85.18 | 406.79 |

**Flat from 8 to 64 — +2.3% while the work grows 64×.** A kernel whose cost does
not depend on the work is not doing the work; it is paying for a tile. (At 256 the
heuristic re-dispatches to an `sm100` kernel, which is its own finding.)

**2. Pad the sequence and check the output is unchanged.** Padding Q from 32 to
64 rows cost **+1.6%**, and the first 32 output rows were **`torch.equal`,
max |Δ| 0.000e+00**. The tile was already computing them. That is tile
quantization stated as an experiment rather than a counter.

**3. If you have ncu, read two counters and do one division.**

```
sm__inst_executed_pipe_tensor.sum / CTAs   = tensor instructions per CTA
                                           = 2,359,296 / 2304 = 1024
minimum for the real problem (m16n8k16)    = 64
                                           => 16.0x wasted tensor math
launch__registers_per_thread = 255 (max)   => 1 block/SM => 12.45% occupancy
```

Grid `(1, 16, 144)` = 2304 CTAs = **exactly batch × heads**: one CTA per `(b,h)`
problem, so the entire sequence lives in one tile and the tile is mostly empty.

## Rule out the alternatives, and report the negatives

All of these came back **negative** here, and reporting them is what turns a
number into a mechanism:

| hypothesis | measurement | verdict |
|---|---|---|
| compute-bound | 604 MFLOP useful ⇒ <1 µs on this part | no |
| bandwidth-bound | 420 GB/s = 6.7% of the attainable line | no |
| launch underfill | 2304 CTAs, 15.57 waves | no |
| machine left idle | 2 copies on 2 streams 136.82 µs vs 135.30 µs serial | no — one launch already saturates it |
| split-K / workspace spill | 13,056 B written for a 9.44 MB output | no |
| K/V physical layout | 10 layouts, all `torch.equal`, all the same kernel | no |
| **Q** physical layout | T-major 1.002×, padded pitch 1.008×, same kernel | no |

## The control that proves it is the binary, not the hardware

Find another attention call **in the same forward pass** on the good path. Here
the spatial attention runs `sdpa_sm100…knob_7` on `tcgen05` at **20.05 µs for
4.5× the useful FLOPs** — ~15× more efficient per useful FLOP, **24,576** tensor
instructions against **2,359,296**, 128 registers/thread, 23.94% occupancy. Same
GPU, same forward, same framework. **The gap is which kernel the heuristic
picked.**

## What follows, and it is usually "nothing"

Tile geometry and register footprint are properties of the **selected binary**.
Neither is reachable by changing how you call it. Confirm that by enumerating
invocation-only variants and requiring each to be *both* faster *and*
`torch.equal` — 13 cells here (layout permutations, explicit `scale`, batch/head
folding, head and batch splits ×2/×4/×8/×16, sequence padding) and **zero
qualified**; the best was 1.002×, inside noise. Batch and head sweeps came out
**perfectly linear in the number of `(b,h)` problems**, which is why splitting the
call only adds launch terms.

The one thing that would fill the tile is a longer sequence — and the sequence is
a property of the declared workload, not a tuning knob. So:

> **Changing the tile means changing the kernel.** If kernel substitution is
> already closed on your target (here it was: a *more accurate* Triton
> replacement still failed a 200-frame rollout gate at rel-L2 4.296e-01 because
> error compounds), then the bucket is closed — and you have converted a large,
> tempting, permanently-unreachable number into a measured obituary.

On this target that was **2.8193 ms/frame = 10.49% of tip = 2.10× the WIN bar**,
in two bodies, none of it reachable. Knowing that is worth as much as a lever,
and it costs one read-only task.
