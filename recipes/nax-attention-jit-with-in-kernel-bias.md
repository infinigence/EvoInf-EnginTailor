---
id: nax-attention-jit-with-in-kernel-bias
op: attention.prefill
technique: kernel-substitution
bottleneck: mask-materialization
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4, NAX tensor units
regime: prefill, batch 1, 2048-query chunks over up to ~102k keys, full-attention layers, BF16, D 128, GQA 24/8, relative-bias band R 1024, per-query sinks, causal; judged with MTP off
verdict: WIN
effect: Local: 98k-key full-attention visit 138.3 ms stock -> 67.8 ms (re-block under a 2^31 mask cap) -> 27.8 ms (in-kernel bias/sink/causal; unmasked SDPA floor 25.5 ms); paired e100k TTFT 47.53 -> 44.77 s (+5.95%) -> 31.36 s (+29.81%, 5/5), e100k footprint 73.1 -> 44.3 GB. Independent: judge full trial 13 ADMITTED 703.78 -> 673.93 s (-4.24% vs oMLX MTP-off), e100k TTFT -34%, semantic PASS
evidence: runs/native-prefill-full-attention-confirm/RESULT.md (trial 13 ADMITTED full tier, GATE PASS, semantic 7/7, 0 garbled) and runs/native-prefill-full-attention-b/RESULT.md (exactness harness, paired protocol, fast trial 11 SCREENED); local run archive, untracked: runs/native-prefill-full-attention-b/evidence/exact_check.json, evidence/micro_waves_98304.json, evidence/rung2-paired-ab.json
source: runs/native-prefill-full-attention-b (candidate 814984e6) judged by runs/native-prefill-full-attention-confirm; integrated be1dfb80 on campaign/inkling2-native-m5ultra
date: 2026-11-24
model-scope: attention with additive per-head, per-query structure (relative-bias band, per-query sinks, causal) on NAX-capable Apple GPUs
preconditions: NAX host with an MLX wheel that ships the steel/attn NAX headers, same MLX version as the headers; the bias is additive, bf16-representable and confined to a band of key blocks; the acceptance class admits a faithful (same keys and logits, different fp32 grouping) change; shape-scoped route (window 0, bf16, D 128, no left padding, >= 32 queries, GPU, NAX) with the stock path as fallback
failure-modes: treating MLX sinks= as per query (it is per head); dropping far keys to shrink the mask (windowed, not exact: fails the fp32 harness by 200-8600x); padding D for an LSE ones-column trick (D 256 SDPA 107 ms at 98k, 4x D 128); assuming query re-blocking is bit-exact (ULP changes at S 98304); a 4.8e9-element mask page-faults the GPU; a faithful change shifting greedy texts on an MTP-on suite
---

# JIT the vendor tensor-unit attention with bias, sinks and causality in-kernel instead of a mask

## Mechanism

Attention with per-head, per-query structure (a relative-bias band, a per-query sink, a causal
wedge) forced MLX's fused SDPA to read a dense `[B, H, Lq, S]` additive mask. At S ~ 98k the
stock path wrote 9.0 GiB of mask per full-attention visit. One visit cost 138.3 ms, against
25.5 ms for one unmasked causal NAX SDPA over the same keys. Two costs made up the gap:

1. Wave quantization from a mask budget. The engine cut the 2048-query chunk so one mask block
   stayed under 2^29 elements: 227 queries, ten SDPA calls, each far below one threadgroup wave.
   Unmasked NAX SDPA at S = 98304 costs 10.2-11.9 ms for anything from 64 to 1024 queries, and
   25.3 ms for 2048.
2. Mask bandwidth. A masked 704-query block cost 16.8 ms against 10.9 ms unmasked.

Step 1, re-block. Equal, 64-aligned query blocks under a 2^31-element cap: 67.8 ms per visit. One
2048-query mask at S ~ 98k (4.8e9 elements) page-faulted the GPU, so the cap stays at 2^31.

Step 2, no mask. The MLX wheel ships `steel/attn/kernels/steel_attention_nax.h` and `nax.h`.
Inline their quoted includes in Python (the JIT compiler has no include path) and compile through
`mx.fast.metal_kernel(header=...)`. Fix the function constants (causal on, no mask array, no
`save_lse`). Start each row's online softmax at its own sink (`max = log2e*sink`, `sum = 1`, as
MLX's `has_sinks` path does per head). Add `log2e * rel` only on key blocks inside the band. The
causal test removes future keys. There is no mask, no K/V concat and one dispatch: 27.8 ms.

This is faithful, not bit-exact. The logits are the same bf16 values, but the fp32 summation
grouping changes (no sink column shifts the key tiles). Error against an fp32 dense reference was
at most the stock path's at every tested shape (1.00x; 0.70x at S = 98304).

## What to do

1. Price the route: time one unmasked SDPA over the same keys and compare it with the incumbent
   visit (`attention-effective-tflops-prices-the-kernel-route` held here).
2. Build the harness before the kernel: fp32 dense reference with the exact stock mask, real
   captured q/k/v/bias/sink, a pre-registered bar (<= 1.5x stock error or bit-identical), and a
   must-fail control (dropping far keys).
3. JIT the header from the installed wheel. Scope the route and keep the stock path as fallback
   and kill switch (`shape-scoped-fast-path-ships-stock-fallback`).
4. Because it is faithful, check tokens and semantics too: p4096 diverged at token 83 of 128 here;
   the semantic probe was 7/7 and the judge's semantic arm passed.

## Where it does not hold

- No NAX, or a wheel without the steel/attn headers, or headers from another MLX version.
- A bit-exact acceptance bar. Or an MTP-on fixed greedy suite whose texts were tuned on the stock
  path: there a faithful prefill change can lose more decode than it saves
  (`nax-banded-sliding-window-prefill-attention`,
  `text-change-on-greedy-ignore-eos-mtp-suite-pays-in-decode`). This change was judged with MTP
  off; later MTP-on work used it as the base.
- The block sizing comes from this GPU's wave size (80 cores). Re-derive it on another part.

## Evidence

- Local (worker, paired AB BA AB BA AB, 5 pairs per rung): every pair positive for both rungs;
  e10k TTFT +8.53% and e1k +3.09% for step 2. The fp32 harness passed at every shape; the control
  failed by 200-8600x.
- Independent: judge full trial 13 ADMITTED 673.93 s vs the oMLX MTP-off baseline 703.78 s;
  e100k TTFT 31.5 s (-34%); semantic PASS 7/7, 0 garbled.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/prefill_attention.py nax_full_attention, _inline; kernels.py _use_full_nax, _full_query_block; env switches ENGINETAILOR_INKLING2_FULL_NAX and ENGINETAILOR_INKLING2_FULL_REBLOCK (campaign lane; add code: after promotion to main).
