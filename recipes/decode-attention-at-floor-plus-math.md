---
id: decode-attention-at-floor-plus-math
op: attention.decode
technique: roofline-measurement
bottleneck: memory-bandwidth
hardware: applegpu_g13s (M1 Pro)
regime: decode, batch=1, L=1, long context (1K-16K), BF16 weights and KV
verdict: ANTI
effect: incumbent mlx SDPA at 123.0 GB/s = 1.21x a flat same-layout read floor (148.8 GB/s); marginal slope 128.8 GB/s = 94.6% of the 136.1 GB/s GEMV ceiling; composable swap bound ~1.2% suite TPOT, inside A/A twin noise — no kernel was written
evidence: runs/m1pro-decode-sdpa-16k (m1/m1_sdpa.json, m1/m1_readfloor.json, m1/m1_fixed_cost.json); direction m1pro-decode-sdpa-16k tested_stop 2026-10-27
source: task m1pro-decode-sdpa-16k (campaign qwen3-m1pro-decode-bw-20261027-glmh)
date: 2026-10-27
model-scope: any GQA decode at L=1 where KV bytes scale with context and the incumbent consumes native GQA
preconditions: run the three floors FIRST whenever a decode-attention swap is proposed at long context: (1) same-layout pure-read floor with a trivial vectorized kernel over the identical live views (vec<T,8>, sweep CTA count — if flat, there is no split-K parallelism gap); (2) never use mx.sum as that floor (its reduction degrades with size: 80 GB/s at 16K vs 148.8 — a 1.9x fabricated gap); (3) platform dispatch floor per dispatch kind (argmax 10.3 us, custom metal_kernel 14.5, mx.sum 18.0, mlx SDPA 20.3 — the fixed term is the platform's, not the kernel's)
failure-modes: judging a kernel by datasheet peak instead of a size-matched single-launch read of its own traffic; a whole-model subtraction to infer the stream rate (understated the incumbent here: implied 95-106 GB/s vs directly measured 123.0); assuming the 16-threadgroup decode grid is bandwidth-starved without sweeping CTA count (it is flat 16-256)
transfer: extends single-launch-bytes-set-the-bandwidth-roofline to the decode-attention case and adds the half-Q-head arithmetic-share measurement (no profiler needed: same bytes, half the QK/softmax/PV work, the delta x2 is the full arithmetic share); the attention-decode-kernel-swap precondition "long context moves attention onto the critical path" (KV 61% of the 16K byte bill) genuinely flipped here and the swap STILL lost — criticality is necessary but not sufficient; the incumbent must also sit meaningfully above its size-matched floor; applegpu_g17d/Inkling-2-Mini 2026-11-25 HELD (same-layout read floor over live K/V decided the L=3 verify task: incumbent at 2.99x floor = rows re-streaming K/V; after the fix the 1.53x residual was arithmetic; runs/native-verify-attention-exact-a)
---

# Decode attention on M1 Pro sits at (same-layout read floor + measured arithmetic + a platform dispatch floor)

**Transferable mechanism, measured 2026-10-27 in `m1pro-decode-sdpa-16k`.**
Evidence: `runs/m1pro-decode-sdpa-16k/m1/m1_sdpa.json`,
`.../m1_readfloor.json`, `.../m1_fixed_cost.json`, `RESULT.md`.

## The reusable measurement, not the conclusion

Deciding whether a decode-attention kernel swap has headroom needs three
size-matched floors, all at the same bytes and the same access layout:

1. **Same-layout pure-read floor.** Read exactly the K/V live view bytes with a
   trivial vectorized Metal kernel (`vec<T,8>`, one accumulator per SIMD group).
   On this workload (28 layers × 8 KV heads × live × 128 × 2 tensors, BF16) it
   reaches **148.8 GB/s at 16 CTAs and 140.8 GB/s at 256 CTAs at 16K live
   tokens** — flat across CTA count, i.e. the 16-threadgroup decode grid is
   *not* bandwidth-starved and split-K over the KV length has nothing to win.
   Re-run the sweep before assuming a parallelism gap at another head count.
2. **Do NOT use `mx.sum` as that floor.** Its reduction kernel degrades with
   size on this box: 80 GB/s at 16K versus the vectorized read kernel's 148.8,
   which would have manufactured a 1.9× "gap". This is the same failure the
   `single-launch-bytes-set-the-bandwidth-roofline` recipe warns about — an
   invalid probe fabricates headroom.
3. **Platform dispatch floor.** Time the same 28-call pass at tiny shapes for
   four dispatch kinds: `mx.argmax` **10.3 µs/call**, custom
   `mx.fast.metal_kernel` **14.5**, `mx.sum` **18.0**, `mx.fast.scaled_dot_product_attention`
   **20.3**. The ~19 µs/call SDPA fixed term is *not* SDPA-specific and is not
   recoverable by substituting a kernel — a custom kernel already pays 14.5.

Then measure the **arithmetic share** without a profiler: run the same pass with
half the Q heads against the same K/V (same bytes, half the QK/softmax/PV
work). At 16K live, q=16 costs **+0.759 ms/token** over q=8, so the full
16-head arithmetic is ≈1.5 ms/token.

## What the numbers looked like here (BF16, M1 Pro, batch 1, L=1)

| tier | KV bytes/token | SDPA ms/token | GB/s | % of 163.2 peak | read floor (16 CTAs) | inc/floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 117.4 MB | 1.446 | 81.2 | 49.8 % | 1.115 | 1.30 |
| 4K | 469.8 MB | 4.172 | 112.6 | 69.0 % | 3.376 | 1.24 |
| 16K | 1.879 GB | 15.277 | 123.0 | 75.4 % | 12.632 | 1.21 |

Marginal (slope) rate **0.9004 µs/KV-token = 128.8 GB/s**, i.e. 94.6 % of the
136.1 GB/s BF16 GEMV ceiling measured on the same box — the KV stream is at
the same ceiling as the weight stream.

Layout is already optimal in `mlx_lm` at L=1: the cache returns live-length
views and `create_attention_mask` returns `None` at N=1, so there is **no
boolean mask, no padding and no copy** to remove. Measured deltas at 16K:
padded view +0.006 ms, boolean mask +0.39 ms, padded+mask +0.50 ms, contiguous
copy +0.00 ms — all ≤3.3 % and all *slower*.

## When to reuse this

Any "swap the decode attention kernel" proposal at long context: run the three
floors first. If the incumbent is within ~20 % of the same-layout read floor and
the measured arithmetic share explains most of that delta, the composable bound
is arithmetic-only and the swap is falsified before writing a kernel.
