---
id: exact-simd-sum-transpose-reduce
op: attention.decode
technique: reduction-restructure
bottleneck: compute-bound
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: exact MTP verify, batch 1, L = 3 rows in one threadgroup (9 simdgroups), split-K decode attention pass 1, D 128, BF16 KV, full-attention layers at ~100k keys
verdict: WIN
effect: Local: 8 chained e100k full-attention visits 5.221 -> 4.406 ms (1.185x) with TK 4 -> 8 and 17 instead of 40 shuffles per 8 keys, bit-identical; e10k 1.051x; paired e100k TPOT/128 +3.61% (5/5). Independent: judge full trial 64 ADMITTED 318.12 -> 310.83 s (-2.29%), e100k TPOT -4.81% / -5.04%, every TPOT below R
evidence: runs/native-verify-attention-e100k-a/RESULT.md (trial 64 ADMITTED full tier, GATE PASS, CONTROL PASS, 18/18 texts equal to trial 61); local run archive, untracked: runs/native-verify-attention-e100k-a/evidence/r0/price.json, evidence/r0/simdsum-probe.json, evidence/r1/paired-ab-stage.json
source: runs/native-verify-attention-e100k-a (candidate 6af2659d); integrated 8b5661da on campaign/inkling2-native-m5ultra-stage4
date: 2026-11-26
model-scope: any decode or verify attention that reduces one dot product per key with a 32-lane simd_sum and has many keys per block
preconditions: the kernel is issue/latency-bound on its reduction chain (diagnostic copies show it), not DRAM-bound; simd_sum on the running device is bit-identical to a known shuffle tree (probe it, fall back if not); TK partial sums fit in registers; everything else per key stays in key order
failure-modes: assuming simd_sum's tree order instead of probing it (other orders mismatched on ~1.29M of ~2.1M probe lanes); TK too large for the register budget (TK 16 spills, 0.56x); applying it where keys per block are few (sliding windows ~1.0x); threadgroup staging of K/V when loads are not the bottleneck (exact but 0.82-0.95x)
---

# Reduce several keys' simd_sums in one transpose-reduce that replays simd_sum's own tree

## Mechanism

After the rows shared a threadgroup, the full-attention verify pass 1 was no longer DRAM-bound.
Diagnostic copies on real e100k K/V showed it. Removing the `simd_sum` made it 1.23x faster.
Keeping only the loads made it 1.41x faster. Loads alone took about 470 us per visit and compute
alone about 570 us, more together than the 662 us the kernel takes. So it was bound by the issue
and latency of its reduction chain. Staging K/V through threadgroup memory was exact but slower
(0.82-0.95x): each K/V element is reused by 9 simdgroups and the device-load path already served
those repeats from cache.

Per key, the kernel runs one 32-lane `simd_sum`: 5 shuffle levels with one useful value per lane.
On this GPU, `simd_sum(float)` is bit-identical to the xor butterfly with offsets 1, 2, 4, 8, 16
(0 mismatches in 6.3M lanes). Offsets 16..1, the `shuffle_down` tree and swapped operands each
mismatched on ~1.29M lanes out of ~2.1M per probe.

Given the order, TK keys can be reduced together. At level 2^lev a lane keeps the half of its
live partials picked by its lane bit and sends the other half to lane l ^ 2^lev, which keeps the
opposite half. Every add then has exactly the per-key tree's operands, in the same order. Once
each lane holds one value, the plain butterfly finishes the remaining levels. Each key's sum is
then broadcast from the lane holding it (bit-reversed key index). For TK = 8 this is 4 + 2 + 1 + 2
butterfly shuffles plus 8 broadcasts: 17 shuffles instead of 40. With register tiles raised from
TK 4 to 8, 8 chained e100k visits went 5.221 -> 4.406 ms.

## What to do

1. Prove the bound first: time loads-only, compute-only and no-reduction copies on real inputs.
2. Probe the device: compare `simd_sum` with candidate trees on wide-dynamic-range floats. Ship
   the probe as a runtime guard with a fallback (here one 256k-lane probe per process).
3. Generate the reduce code for a power-of-two TK <= 32. Keep the bias add, online max, `exp`,
   sum and output update per key, in key order.
4. Sweep TK against the register budget. Check `array_equal` per visit and per verify cycle.

## Where it does not hold

- Few keys per block: e10k 1.05x; sliding 1024-key windows 0.98-1.02x. Route it to the
  long full-attention visits only.
- Register pressure: TK 16 spills (0.56x), and TK >= 10 spilled in the synthetic sweep. For
  D = 128, TK 8 was the cap here.
- Another GPU or compiler may implement `simd_sum` with another order. Then the copy is not exact
  and the probe must fail closed.
- A DRAM-bound kernel gains nothing from fewer shuffles.
- Variants that lost here: register double buffering (1.07-1.12x, slower at e10k), one simdgroup
  per row across all GQA heads (0.69-0.76x), one `exp` per key (no gain beyond this).
- The change lives inside one simdgroup, so nothing in it depends on the two-die layout.

## Evidence

- Local (worker): 48/48 full and 240/240 sliding real visits `array_equal` including pass 2;
  12/12 verify cycles and 4/4 rollbacks bit-equal to sequential decode; 128/128 production calls
  equal to the base kernel. Paired AB BA AB BA AB e100k TPOT/128 +3.614% (5/5); e1k and e10k
  guards neutral.
- Independent: judge full trial 64 ADMITTED 310.83 s vs R = trial 61, 318.12 s (-2.29%). Part of
  the e1k/e10k judge gain was session drift; the e100k cells carry the change's effect.
- After the change: about 551 us per visit in replay against a 420 us read floor. The 17-shuffle
  chain and the online-softmax dependency are the next limit.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py _xattn_xr_reduce, _XATTN_PASS1_ROWS_XR, xattn_xr_supported, switch model_impl.RUNTIME_V_XATTN_STAGE (campaign lane; add code: after promotion to main).
