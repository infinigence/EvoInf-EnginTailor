---
id: g17d-cross-die-handoff-needs-coherent-device
op: e2e.pipeline
technique: persistent-kernel
bottleneck: cross-die-coherence
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, two dies, 96 GB), MLX 0.32.4
regime: decode, batch 1; any single dispatch in which threadgroups exchange data through device memory
verdict: CONDITIONAL
effect: plain/volatile device stores are never visible to threadgroups on the other die within one dispatch (G = 160: 256,000 of 512,000 checks stale, failing pairs split exactly into two equal sides); with `device coherent(device)` on BOTH writer and reader, 0 / 512,000 errors and a 40-step resident GEMV chain is array_equal to the dependent-dispatch chain; but a correct resident handoff costs about a dependent dispatch (10.6 MB GEMV chain 19.3/18.7/20.4 -> 16.1/17.9/19.9 us per step at 144/216/288 groups, -3..-16%)
evidence: campaigns/inkling2-native-m5ultra/evidence/rec-megakernel-g17d-20261127/README.md (probes A, B, B2, C, D2 with JSON) and campaigns/inkling2-native-m5ultra/evidence/rec-dual-die-barrier/README.md; read-only manager probes under the accelerator lock, GPU idle; no engine change, no judge trial
source: campaigns/inkling2-native-m5ultra/evidence/rec-megakernel-g17d-20261127/probe_a_coherence.py, probe_b2_handoff_vs_dispatch.py, probe_c_stream.py, probe_d2_prefetch.py; external reference recursive-oss/rec@0a4aea6 (issue #19, draft PR #55)
date: 2026-11-27
model-scope: any
preconditions: a multi-die Apple GPU (Ultra class, two dies presented as one device); a kernel in which one threadgroup reads data another threadgroup wrote in the same dispatch (resident or persistent kernels, megakernels, peer flag handoffs, last-arriver reductions)
failure-modes: writer-only write-through (atomic or coherent store + plain load) passes single-word tests but serves stale lines when a reader re-reads a bulk buffer; tests at G <= 8 threadgroups fit on one die and pass by accident; a completed atomic barrier proves nothing about data visibility; correctness does not imply speed
transfer: recursive-oss/rec resident decoder on applegpu_g17d (issue #19, reported 2026-10-23) FAILED from the first MoE layer, consistent with this mechanism (its scratch is plain device memory); not re-run here
---

## Mechanism

On the dual-die M5 Ultra, the two dies have separate caches. Within one dispatch, a plain or `volatile` store by a
threadgroup on one die is not visible to a threadgroup on the other die, even after
`atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` on both sides of a completed grid barrier. Readers on
the other die see the pre-dispatch value for the whole dispatch. Device atomics are coherent across the dies. Across
a dispatch boundary everything is visible, which is why ordinary multi-dispatch engines never notice.

The fix that keeps ordinary load/store code is the MSL qualifier `coherent(device)` on the exchanged buffer, used on
**both** the writing and the reading pointer (`device coherent(device) T*`). Relaxed device atomics on both sides
also work.

Threadgroup → die placement is deterministic for a given (grid size, group index): identical across repeats,
alternating in runs of 4 (16 groups), 8/4 (80 groups), 12/8 (160 groups).

## What it does and does not buy

Correct is not faster. On this chip one correct cross-die handoff in a resident grid costs about what a dependent
dispatch costs:

- small activations (4.5 / 13.5 / 54 KB, every group reads all): resident + coherent vs dependent dispatch medians
  within about ±30% either way, with much larger variance on the resident side;
- a 10.6 MB GEMV chain: resident sequential is 3–16% faster per step; prefetching the next step's weights into
  registers before the barrier is slower (register pressure);
- a resident grid streams near the DRAM roof only with enough threadgroups: 160–640 groups × 256 threads reach
  950–1050 GB/s on a 510 MB read, while 32–64 groups (rec's per-layer MoE team sizes) reach 400–630 GB/s.

## What to do

1. Before building any resident or persistent kernel on an Ultra-class part, run a phase-tagged cross-group check
   at G ≥ 16 (both dies), not a barrier-completion check.
2. Declare every cross-threadgroup exchange buffer `device coherent(device)` on both sides.
3. Price the handoff against a dependent dispatch on the same data size before committing to a megakernel design.
   On this chip the in-kernel grid barrier (1.4–1.9 µs at 16–128 groups) is about a dependent-dispatch gap, so the gain comes only from
   overlap, not from removing the boundary.
4. Keep enough threadgroups resident to saturate bandwidth; do not copy single-die team sizes.

## Where it does not hold / revisit

- Single-die parts (M-series Pro/Max): plain stores are visible within a dispatch; rec's resident kernel is
  bit-exact there.
- Other macOS/Metal versions may change caching; re-run the probe.
- Untested: threadgroup-memory prefetch, a two-level (per-die, then cross-die) barrier that uses the deterministic
  placement, and the cost of `coherent(device)` on activations inside real projection and expert kernels.
