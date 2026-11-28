---
id: multirow-split-k-decode-attention-rows-share-one-threadgroup
op: attention.decode
technique: scheduling
bottleneck: repeated-memory-read
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: exact MTP verify, batch 1, L = 3 query rows, split-K decode attention (MLX sdpa_vector_2pass copy, 128 key blocks), 24 q / 8 KV heads, D 128, BF16 KV, full-attention layers at 10k-100k keys
verdict: WIN
effect: Local: 8 chained e100k full-attention visits 10.35 -> 5.31 ms (read floor 3.47 ms; 2.99x -> 1.53x floor), e10k 0.945 -> 0.771 ms; paired e100k TPOT 17.44 -> 14.89 ms (+14.61%, 5/5), e1k +0.21%. Rejected: one simdgroup for all rows 37% slower. Independent: judge full trial 36 ADMITTED 453.10 -> 431.88 s (-4.68%), e100k TPOT -13.97% / -14.35%
evidence: runs/native-verify-attention-exact-a/RESULT.md (trial 36 ADMITTED, GATE PASS, CONTROL PASS, 18/18 texts equal to trial 34) and runs/native-verify-attention-exact-confirm/RESULT.md (pre-registered same-host rule, R = trial 38); local run archive, untracked: runs/native-verify-attention-exact-a/evidence/r0/price-attn.json, evidence/r1/paired-ab.json, evidence/r2/VERDICT-v2-multirow.md
source: runs/native-verify-attention-exact-a (candidate 9207350d); integrated e02a1307 on campaign/inkling2-native-m5ultra-stage2 via native-verify-attention-exact-confirm
date: 2026-11-25
model-scope: gqa decoders that score several query rows against the same K/V (speculative verify, multi-query decode)
preconditions: one threadgroup per (KV head, row, key block) in the incumbent; the rows read the same keys inside a block; incumbent union-byte rate x rows is close to the same-layout read floor (the re-streaming signature); GQA x rows simdgroups fit in one threadgroup; per-simdgroup code, key order, block count and pass 2 stay unchanged
failure-modes: merging the rows into one simdgroup that loads K/V once (fewer simdgroups, serial per-key softmax chain) is slower; sliding windows where each row's window starts one key later share almost no addresses; short context where K/V already sits in cache; a dispatcher that changes the block count with the row count changes the arithmetic
---

# A multi-row split-K decode attention reads K/V once only if the rows share a threadgroup

## Mechanism

A speculative verify scores L query rows against the same K/V. The natural multi-row copy of a
split-K decode kernel (here MLX's `sdpa_vector_2pass_1/2`, 128 key blocks) adds the row to the
grid: one threadgroup per (KV head, row, block). Each row's threadgroups then stream that block's
K/V from DRAM again. They land on different cores, and the system-level cache did not dedupe them.

The signature is easy to read. At e100k (102,419 keys, 419.5 MB of K+V per visit), 8 chained
full-attention visits took 10.35 ms against a 3.47 ms same-layout read floor (968 GB/s). The
incumbent's rate on union bytes, 324 GB/s, times L = 3 is 973 GB/s: the floor. Each row paid
for the full K/V.

The fix puts the L rows of one (KV head, block) into one threadgroup: GQA x L = 9 simdgroups,
threadgroup (32, GQA*L, 1). Only the two lines that derive the row and the q head from the thread
position change. Every simdgroup runs the same code over the same keys in the same order, with
the same block mapping and pass 2, so the output is bit-identical. The duplicate loads still
happen, but they now hit the core's cache: 5.31 ms, 1.53x the floor.

Merging did not help. One simdgroup computing all L rows (load K/V once into registers) was exact
but 37% slower (7.36 vs 5.37 ms). It has 3x fewer simdgroups, and each row's online-softmax chain
is serial per key, so latency hiding is lost. That is also the evidence that the residual 1.5x
over the floor is arithmetic, not bytes. Keys in flight (TK 2/4/8) moved it by 4% at most.

## What to do

1. Run the same-layout read floor over the live K/V views first
   (`decode-attention-at-floor-plus-math`). If union-byte rate x rows is close to the floor, the
   rows re-stream K/V.
2. Put rows that read the same keys into one threadgroup. Keep each simdgroup's code
   byte-identical. Check `array_equal` per visit and logits/state per verify cycle anyway.
3. If the residual over the floor is arithmetic, the next lever is the reduction
   (`exact-simd-sum-transpose-reduce`), not more byte sharing.

## Where it does not hold

- Sliding windows: each row's window starts one key later, so rows share almost no addresses
  inside a block. 40 sliding visits at e100k went 1.257 -> 1.214 ms (-3.4%).
- Short context: e1k moved +0.2%. The K/V is small and already cached.
- A GPU whose last-level cache already dedupes per-row threadgroups (incumbent within ~1.2x of
  the floor) has nothing to gain.
- This GPU has two dies. Threadgroups of different rows may land on different dies, which could
  explain why the shared cache did not dedupe them; this was not tested separately. A single-die
  part with a large shared L2 may show less re-streaming, so measure the floor ratio first.
- The CUDA recipe `shared-kv-across-causal-query-tile` wins by having one CTA own several query
  states. On this GPU that form lost; co-locating the rows won.

## Evidence

- Local (worker): 48/48 real visits `array_equal` at e10k and at e100k; 18 verify cycles bit-equal
  to sequential decode; paired AB BA AB BA AB e100k TPOT/128 17.44 -> 14.89 ms (5/5). The
  production e100k verify cycle went 34.41 -> 29.22 ms.
- Independent: judge full trial 36 ADMITTED 431.88 s vs trial 34 453.10 s (-4.68%). TTFT moved
  +1.3..+2.3% on an untouched prefill path; same-session pairs showed no TTFT cost, and the
  pre-registered same-host rule in native-verify-attention-exact-confirm (R = trial 38) passed.
- At the tip dd4cfdf3, e100k verify attention still reads at 784 GB/s against a ~1050 GB/s fit,
  +0.84 ms per cycle (attainable.md).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py verify_attention_exact (rows_in_tg=True, _XATTN_PASS1_ROWS), switch model_impl.RUNTIME_V_XATTN_ROWS (campaign lane; add code: after promotion to main).
