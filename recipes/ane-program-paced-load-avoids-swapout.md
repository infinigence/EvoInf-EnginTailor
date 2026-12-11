---
id: ane-program-paced-load-avoids-swapout
op: e2e.pipeline
technique: scheduling
bottleneck: host-memory-pressure
hardware: Apple M4 16 GiB, 42 Core ML programs beside a resident MLX engine, macOS
regime: engine init / first-touch, multi-GiB ANE program residency
verdict: CONDITIONAL
effect: tight-loop loading 42 fp16 programs (4.8 GiB) under a pressured machine moved swapouts (+252 pages by program 23, guard fired); the same load at 0.2 s per program held swapouts flat through all 42, twice (fit sweep + config runs); steady-state wavefront rounds then moved zero pages after a one-time +17.5k-page (+0.75 s) first-touch decompression
evidence: runs/minicpm5-wf-probe-8/RESULT.md section 5; evidence/fit-sweep-fp16.json, evidence/config-f16_rs5_timing.json, evidence/config-all_f16.json (the aborted tight-loop attempt)
source: runs/minicpm5-wf-probe-8 (issue #252 round 29)
date: 2026-11-10
model-scope: any
preconditions: unified-memory Mac near its pressure line; programs loaded into a process already holding the inference engine; swapout counter as the guard
failure-modes: loading faster than the compressor absorbs and voiding the whole run's timing; treating the load-phase ledger as the steady state (the first wavefront after load pays decompression once); running a co-resident big-transient comparator (full prefill) beside 42 resident programs - that is what forces GiB-scale swapouts, and it voids both arms' timing
transfer:
---

# Pace multi-program ANE loads so the compressor can absorb them

**Mechanism.** On a unified-memory Mac under pressure, ANE program pages are
compressible. Loading many compiled programs in a tight loop allocates faster
than the kernel compressor can absorb them, so the kernel swaps; spacing the
loads (~0.2 s per ~76 MB program here) lets compression keep up and the
swapout counter stays flat. The signal is cheap to watch: read vm_stat
swapouts after every program and abort the run if it moves - a timing run
that paged during load is void anyway.

**Steady state is a different ledger.** Once loaded, the first real workload
touch pulls program pages back to wired (+4.3 GiB wired, +17.5k pages
decompressed, +0.75 s on the first wavefront); after that, consecutive rounds
move zero pages. Report the first-touch cost separately (it recurs after idle
periods, when the kernel has re-compressed the programs) and never fold it
into a steady-state median.

**What still does not fit.** The programs holding is not the whole residency
question: a co-resident full-prefill transient (~2-3 GiB) on top of 42
resident programs forces ~3 GiB of swapouts. Measure the wavefront arm and
the production comparator in separate phases (or processes) with per-round
swapout ledgers; void a round whose own counter moves.
