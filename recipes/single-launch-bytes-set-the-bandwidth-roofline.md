---
id:          single-launch-bytes-set-the-bandwidth-roofline
op:          gemm.projection
technique:   measurement-discipline
bottleneck:  memory-bandwidth
hardware:    sm_100 (SM100)
regime:      small-M weight-streaming GEMMs under CUDA graph replay, a few MiB of weight per launch
verdict:     ANTI
effect:      On SM100 a PERFECTLY coalesced single-launch `copy_` reaches 1.53 TB/s at 2 MiB, 3.06 at 6 MiB, 3.49 at 8 MiB and only 6.42 TB/s at 512 MiB -- so "% of ~8 TB/s peak" overstated the Oasis-500M projection headroom by 4-8x. Sized against the transfer-size roofline instead, the four incumbents run at 1.15x-1.97x of a pure memcpy of their own measured DRAM traffic, and the best exact algorithm in a 2,792-point cuBLASLt enumeration recovered 0.248 ms/frame of 1.584 ms/frame theoretical -- +0.63% e2e against a 5% bar
evidence:    runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/{bandwidth-floor.json,gemm-roofline.json,ncu-gemm-incr.txt,cublaslt-sweep.json}; enginetailor.models.oasis.gate 200f GATE PASS rel-L2 0.000e+00
source:      task/oasis-gemm-tile-occupancy-cublaslt-enumeration
date:        2026-08-01
model-scope: any model whose hot GEMMs stream a few MiB of weights per launch — small-batch decode, diffusion denoisers at T=1, per-block projections
preconditions: the headroom claim is "achieved DRAM bandwidth / vendor peak bandwidth"; the kernel's per-launch working set is small relative to the size at which the memory system saturates (here <32 MiB); the part is measured, not quoted from a datasheet
failure-modes: quoting the datasheet peak instead of measuring the attainable one (8.0 vs 6.42 TB/s here, a 25% error before the size effect is even counted); using a multi-stage reduction (`sum()`) as the bandwidth probe — it has a ~10 us fixed floor that swamps every size below 16 MiB and reports 0.21 TB/s for a 2 MiB buffer
supersedes:
transfer:    sm_100 (SM100)/Oasis-500M 2026-08-01 HELD for sizing but the FIXED TERM does not transfer from an isolated launch to an in-graph one: replaying the captured T=1 body and reading ncu DRAM traffic per launch, rope_kernel/residual_kernel/modulate_scale_kernel measure 2.11/2.01/1.95 us against a `2.10 + 0.167 x MiB` prediction of 2.16/2.19/2.20 -- ratios 0.98/0.91/0.89, i.e. BELOW the floor, because back-to-back replay overlaps the launch term an isolated cold-L2 probe pays in full. Use 1.95 us (the cheapest measured in-graph pointwise launch) as the in-graph fixed term and 2.10 as its generous end. This is what closed the campaign's LayerNorm-fusion direction: gross exposure 2.203 ms/frame, but the intermediate is L2-RESIDENT (1.125 MiB of logical fp32 in+out, only 0.585 MiB/launch reaching DRAM), so a fusion recovers the fixed term and nothing else -- 1.139-1.228 ms/frame = 4.06-4.37% of tip against a 1.434 ms / 5% bar, BELOW it | refines vendor-gemm-reshape-problem-not-substitute-kernel — that recipe's adaLN win is real, but its mechanism is bytes-per-launch, not CTA count, and this is the measurement that separates them
---

`vendor-gemm-reshape-problem-not-substitute-kernel` is a WIN and its advice is
right: read achieved bandwidth and grid size, and if the vendor kernel is on the
good instruction path *and* far from roofline, the lever is the problem shape.
The trap is the word **roofline**. On SM100 that recipe wrote "1.35 TB/s, 16.9%
of peak" for a GEMM reading 12.6 MB in one launch, and the next task inherited
"22.8% of the tip, never attacked" as if 8 TB/s were reachable at that size.

It is not, and the control is four lines of code.

## The measurement

One `copy_` per launch, cold L2 (enough distinct buffers that no launch finds
its bytes in the 126 MB L2), timed under CUDA graph replay. Traffic is
`2 x bytes` (read + write).

| bytes per launch | us | achieved | % of 8 TB/s |
|---:|---:|---:|---:|
| 2 MiB | 2.737 | 1.53 TB/s | 19.2% |
| 6 MiB | 4.106 | 3.06 TB/s | 38.3% |
| 8 MiB | 4.812 | 3.49 TB/s | 43.6% |
| 16 MiB | 7.414 | 4.53 TB/s | 56.6% |
| 32 MiB | 12.757 | 5.26 TB/s | 65.8% |
| 128 MiB | 44.457 | 6.04 TB/s | 75.5% |
| 388 MiB | 127.436 | 6.39 TB/s | 79.8% |
| 512 MiB | 167.165 | 6.42 TB/s | 80.3% |

Two separate errors are hiding in "% of peak":

1. **The attainable peak is 6.42 TB/s, not 8.0** — 80% of the quoted figure,
   even at half a gigabyte per launch. Every "% of peak" in this campaign was
   25% pessimistic before transfer size was considered at all.
2. **Below ~32 MiB the curve is a fixed cost plus a slope.** `us ~= 2.10 +
   0.167 x traffic_MiB` fits these points to a few percent. At 4 MiB of traffic
   the fixed 2.10 us IS most of the launch. Nothing a GEMM does to its tiles
   changes that term.

## What it does to the headroom claim

Oasis-500M's `T=1` body, `M=144`, in-graph time and ncu-measured DRAM traffic:

| site | DRAM traffic | memcpy-equivalent | measured | ratio | naive "% of 8 TB/s" |
|---|---:|---:|---:|---:|---:|
| `to_qkv` 1024->3072 | 7.48 MB | 3.29 us | 3.902 us | **1.19x** | 23.9% |
| `to_out` 1024->1024 | 2.71 MB | 2.53 us | 3.282 us | **1.30x** | 10.2% |
| `fc1` 1024->4096 | 9.89 MB | 3.67 us | 4.241 us | **1.15x** | 29.1% |
| `fc2` 4096->1024 | 9.89 MB | 3.67 us | 7.239 us | **1.97x** | 17.0% |

"10.2% of peak" reads as a 10x opportunity. `1.30x of a memcpy that also has to
run a K=1024 MMA pipeline and a bias epilogue` reads as what it is. Summed and
projected through the real call counts (32 launches/forward x 9 forwards/frame),
making all four as fast as a *pure memcpy of their own traffic* — physically
impossible — is worth **1.584 ms/frame, 5.5% of the 28.73 ms tip**, not the
22.8% the bucket's absolute cost suggested.

The measured best: a 2,792-point cuBLASLt enumeration (every algorithm ID, tile,
stages, cluster, split-K and both operand layouts the library reports valid)
found exactly one exact improvement, worth **0.248 ms/frame — 15.7% of an
unattainable ceiling, +0.63% e2e against a 5% bar.**

## Why the adaLN precedent did not transfer

The batched adaLN projection went 1.35 -> 6.05 TB/s, and it is tempting to read
that as "the tiny-M GEMM was 4.5x off and got fixed". Look at what changed: the
grid went 96 -> 1036 CTAs, but the **bytes per launch went 12.6 MB -> 407 MB**.
Against this table, 12.6 MB caps out near 4.2 TB/s and 407 MB near 6.4 — the
batched kernel landed at 6.05, i.e. ~95% of what the memory system will give at
that size, and the incumbent at ~32% of what it will give at *its* size.

So the reshape's mechanism is **bytes per launch**, and it was available only
because 33 sites shared one input. Where no such sharing exists — each of these
projections consumes its own block's activations — the same trick has nothing to
concatenate, and tile selection cannot substitute for it.

## The rule

1. Before quoting "% of peak", **measure the attainable peak on the part**, and
   measure it **at the transfer size the kernel actually uses**. A `copy_`
   ladder over cold buffers costs minutes.
2. Express the gap as **a ratio to that measured line**, not to the datasheet.
   `1.15x of memcpy` and `29% of peak` are the same measurement and only one of
   them will be misread by the next planner.
3. Use a **single-pass** probe. `sum()` is a multi-stage reduction with a ~10 us
   fixed floor: it reports 0.21 TB/s for a 2 MiB buffer and would have "proved"
   the GEMMs were 4x FASTER than the memory system.
4. When the gap is real, ask whether the lever changes **bytes per launch** or
   only which CTA owns which output element. Only the first moves this curve.
