---
id: macos-compressor-first-touch-voids-cross-process-ttft
op: e2e.pipeline
technique: measurement-discipline
bottleneck: host-memory-pressure
hardware: applegpu_g13s (Apple M1 Pro, 16 GiB unified)
regime: multi-process paired bench, B1 prefill TTFT at 1K visited after another process's 16K visit
verdict: CONDITIONAL
effect: one 1K visit on the unmodified base 487.65 -> 701.31 ms (+213.7 ms); chunk 1 carries +207.7 ms (97.2 %) beside 82,198 decompressed pages (1.29 GiB) and compressor occupancy 4,293.2 -> 3,121.8 MB; 0/17 slow visits in a 1K-only control
evidence: runs/m1pro-ttft-slowmode/RESULT.md (read-only diagnostic on dispatch base a2395d49, gate n/a); EXPERIENCE 2026-10-25 qwen3-m1pro-ctx-20261024 MEASURED FRONTIER
source: task m1pro-ttft-slowmode (campaign qwen3-m1pro-ctx-20261024)
date: 2026-10-25
model-scope: any target timed by a bench that alternates fresh processes across context tiers on a unified-memory Mac
preconditions: arms run in separate processes, a long-tier visit by one process precedes a short-tier visit by another, host near its unified-memory limit
failure-modes: blaming the candidate because its lower fast-mode TTFT makes the same absolute stall a larger ratio; voiding blocks only on swap-outs or thermal state; retrying the bench until the guard passes
transfer: M1 Pro Qwen3-0.6B fused-seam candidates 2026-10-24 (five candidates, every 1K TTFT guard fired; base hit 5-6/20, A/A twin 3/20) - same mechanism, recorded as the reason the MEASURED FRONTIER could not be admitted
---

# A cross-process 16K visit can make the next 1K TTFT pay macOS decompression

**Mechanism.** In a multi-process paired bench an arm sits idle while another
process runs a 16K visit. Under that memory pressure the kernel compresses the
idle arm's resident pages. When the idle arm's next 1K visit starts, its first
prefill chunk pays for decompressing them. The cost is host kernel work on
unified memory: 0 major faults and 0 swap-ins, so swap-out counters do not show
it.

**Measured shape (M1 Pro, unmodified base).**

| | slow visit | fast-visit median |
|---|---:|---:|
| chunk 1 (512 tokens) | 422.27 ms | 214.59 ms |
| decompressions during visit | 82,198 pages | 226 / 504 |
| compressor occupancy before | 4,293.2 MB | 3,071.8 MB |

A 1K-only schedule produced 0/17 slow visits. The registered three-tier schedule
fired it on the base (5-6/20), the A/A twin (3/20) and every candidate. A faster
candidate gets hit more often in ratio terms: its fast-mode 1K is lower
(444-462 vs 477-503 ms), so the same +210 ms stall crosses the guard more often.

**What to do.**

1. Record per-visit `vm_stat` (decompressions, pages stored in compressor,
   compressor occupancy) next to every timed visit.
2. Void a block, arm-blind, when its decompression step is at least 10x the run
   median or compressor occupancy is above a fixed threshold. This is the same
   class of host-state guard as swap-outs and thermal pressure.
3. Or remove the trigger. Issue one untimed warm request to the arm just before
   its timed short visit, or visit tiers in descending order (16K, 4K, 1K).
4. Do not add an engine-side keep-warm thread. It cannot stop the kernel from
   compressing an idle process, and it adds a real resource cost.

The protocol fix is owner-scoped: the bench harness is protected. Until it lands,
treat a 1K TTFT guard failure on a candidate that is faster elsewhere as
unattributed, and check the base and twin hit rates before calling it a
candidate regression.
