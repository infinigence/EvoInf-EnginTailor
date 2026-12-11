---
id: ane-offload-marginal-trade-and-engine-contention
op: attention.whole-head
technique: accelerator-offload
bottleneck: engine-contention
hardware: Apple M4 16 GB, Core ML FP16 ML programs (CPU_AND_NE) beside MLX GPU, macOS 26.5
regime: Qwen-Image 2.1 DiT, 512x512 (1152-token tile), 32 blocks, one resident Core ML MLP program per block already on the Engine
verdict: ANTI
effect: a second Core ML program in the same block runs at 0.55x its standalone rate (1.88 -> 1.04 TMAC/s) while the MLP program beside it slows 11.3% although untouched; moving one attention head costs the Engine 3.46 ms and returns the GPU 1.1 ms, flat across h=4/8/16, so every head count loses (+11.1%/+20.8%/+373% per-step median); the GPU also returns only ~2/3 of the arithmetic it sheds; residency is 128 MiB per head across 32 blocks, which thrashes a 16 GB host at h=16
evidence: runs/qwen-image21-round25-ane-attn-20261109/RESULT.md (sections 6e, 6f, 8.2); experiments/qwen-image21-round25-ane-attn-20261109/arms/ (5 arms: receipts and step-times.md); diffs in experiments/qwen-image21-round25-ane-attn-20261109/{attn_phase_c,attn_phase_a}.diff; probes in apxinf-metal PR #65 (sdpa_probe.rs, qimage_gpu_roles.rs)
source: issue #242 round 25, 2026-11-09, dual Metal locks on the M4 mini, ABBA paired, fresh process
date: 2026-11-09
model-scope: Apple-silicon compositions that already run one Core ML program per layer and are considering a second one in the same dependency chain
preconditions: per-arm swapouts and step spread recorded; the share's legs read as GPU-blocking vs Engine groups, never a single leg; a rollback arm proves the switch at 0 is byte-identical; the probe that priced the program used the real op list, not a simplified stand-in
failure-modes: carrying a standalone probe rate into a composition without a contention factor; attributing one blocking leg's fall to the offload when a second blocking leg absorbed it (cost 2x here); reading wall-clock Engine idle as capacity a blocking host loop can fill; sizing residency at the sweep's first point instead of its ceiling; quoting e2e wall time when text_cache and VAE legs outside the split absorbed the memory pressure
transfer: strengthens ane-gpu-unit-pricing-shape-regime-flips (unit prices are not composition prices) and ane-resident-mlp-gain-needs-unified-memory-headroom (residency ceiling); the host-serial-critical-path gate is the same fact as makespan = max(GPU, Engine) in request-level scheduling. Confirmed 2026-11-09 (round 25b, runs/qwen-image21-round25b-attn-single-proj-20261109): the to_v contracted-axis split priced at -1..+1% by this rule measured -0.3% denoise, and the same blocking-leg absorption recurred (11.7 of the 21.4 s that left `wait` reappeared in `attn_wait`); new lesson there — the parity risk of an offload depends on where the partial re-enters: a v-path split's FP16 rounding feeds SDPA with no norm/residual dilution and trajectory-amplified to PSNR 36.76 dB (FAIL), while the same arithmetic on to_out passed at 51.09 dB through the residual add
code: apxinf-metal crates/apxinf-coreml/examples/sdpa_probe.rs, crates/apxinf-model/examples/qimage_gpu_roles.rs
---

# An ANE offload is priced by its marginal trade, after the contention tax

Three offload shapes on one model, all implemented, all correct, all slower
than not doing them. The rate each probe promised was real. What the probes
could not show is that the rate does not survive composition.

## The rule

An offload is worth doing only when, per unit of share,

```
GPU wall time recovered  >  work moved / (Engine rate x contention factor)
```

and each term is measured rather than assumed.

- **Engine rate** from a probe of the **real program shape**, every cheap op
  included. A 16-op stand-in read 36% faster than the 57-op program the split
  actually needed.
- **Contention factor**, the penalty for a second program in the same
  dependency chain: **0.55** here. A single-program probe cannot show it, and
  it is not a rounding term.
- **GPU wall time recovered**, summed over **every** blocking leg. Reading one
  leg overstated the recovery by 2x in this round, because 10.1 of the 18.9 ms
  that left `wait` simply reappeared in `attn_wait`.
- **Recovery is lossy.** Removing A arithmetic returns less than `A / GPU
  rate` of wall time, about two thirds here, because part of what you remove
  was overlapping something else.

## Two gates that kill an offload independently of the rate

**Host serial Engine time must stay under the GPU's queue.** Every Core ML
`predict` is a blocking host call. Once the per-stage sum exceeds the GPU work
left queued for that stage, the critical path is the host, and further offload
removes GPU work that was already idle. Check this before sizing a share: past
that point the rate terms stop mattering. Measured here at 25.97 ms per block
at h=4, 34.61 at h=8.

**Price residency at the sweep's ceiling, not its first point.** 128 MiB per
head across 32 blocks looked affordable at h=4 and put a 16 GB host into
thrashing at h=16 (3.18 M swapouts, every leg 4-5x worse).

## The measured trade

| per 960 block calls, ms | h=0 | h=4 | h=8 | marginal per head |
|---|---:|---:|---:|---:|
| GPU-blocking (`wait` + `attn_wait`) | 61.44 | 57.85 | 52.64 | **-0.90 then -1.30** |
| Engine (`predict` + `attn_predict`) | 28.19 | 42.05 | 55.85 | **+3.47 then +3.45** |
| per-step median vs control | — | +11.1% | +20.8% | — |

The ratio is flat, which is what says no head count escapes it and the sweep
can stop at three points.

The contention is visible in a leg that should not have moved at all:
`predict`, the MLP program the offload never touches, went 28.19 -> 28.45 ->
31.37 ms.

## Corollary: wall-clock idle is not capacity

An Engine 68.8% idle on wall clock changed nothing about scheduling four
images, because makespan is `max(GPU, Engine)` and the gaps fall where a
blocking host loop cannot reach them. Same fact, two measurements.

## What passes this test on the same model

| offload | Engine rate | result |
|---|---:|---|
| MLP columns, 6656 of 12288 rows | 5.36 TMAC/s | ships, -30.9% |
| MLP by whole tokens | 3.55 TMAC/s | +4.0%, STOP |
| `to_out` columns of 8 heads | no overlap available | +8.6%, STOP |
| whole attention heads | 1.04 under contention | +11.1%, STOP |
| `to_v` contracted-axis 2048/4096 cols | trade nets zero (-0.3% denoise) | parity FAIL (PSNR 36.76 dB, v error enters SDPA undiluted), STOP |

The one that ships is a constant-weight matmul over many rows and is the only
Core ML program in its block. Every refusal either added a second program to
the block or moved activation-by-activation matmuls plus a long chain of cheap
ops, which ran at 1.88 TMAC/s standalone against 5.36 for the MLP at
comparable weight volume. **Weight volume was never the limiter.**
