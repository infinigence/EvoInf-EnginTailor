---
id:          mlx-first-eval-window-rusage-before-compile
op:          e2e.pipeline
technique:   graph-capture
bottleneck:  host-graph-construction
hardware:    m4
regime:      one-shot t2i text-cache build, B=1, text_len ~512, 32 blocks, first mx.eval of a fresh process
verdict:     ANTI
effect:      Qwen-Image-2.1 / mflux 0.22.0 / MLX 0.32.3 512x512: mx.compile over the whole 32-block text forward left the text_cache window unchanged 6151.2 -> 6152.7 ms (+1.5 ms, +0.02%) and fresh-process latency 199.571 -> 200.188 s (+0.617 s, +0.31%); the compiled fn call itself was 4.02 ms and the eval still paid 2.215 s system time and 386,179 minor faults, identical to the uncompiled arm
evidence:    falsifiers 1 and 2 fired, falsifier 3 did not (RGB SHA-256 dc515400...28487 byte-identical to the frozen reference); receipts runs/ab-before-1, runs/ab-after-2 and the fault probe runs/probe-faults.json in experiments/qwen-image21-timeline-m4-20261105/
source:      runs/qwen-image21-text-cache-m4-512-20261105
date:        2026-11-05
model-scope: dense-transformer, any first-eval-heavy lazy graph framework on unified memory
preconditions: the window you want to compile is the FIRST mx.eval after construction; you can read rusage (utime/stime/minflt/nivcsw) around that eval
failure-modes: reading a long window as "CPU cannot keep up" and jumping to mx.compile without splitting user time from kernel time; treating a 4 ms compiled-call figure as proof the graph was cheap; adding an engine-side keep-warm/prefetch thread to hide the cost (macos-compressor-first-touch-voids-cross-process-ttft shows the kernel can compress an idle process anyway and the thread costs real resources); counting a shorter generate window as a win when fresh-process latency did not fall
transfer: Qwen-Image-2.1 / Apple M4 / MLX 0.32.3 / 32-block text cache (2026-11-05) ANTI: rusage split shows 0.055 s utime vs 2.215 s stime and 386k minor faults inside the 6.15 s window, and compile-whole moved neither term
---

# A first-eval window whose cost is in `ru_stime` is not a compile target

**Mechanism.** MLX builds graphs lazily and materialises array buffers on
`mx.eval`. On the first full-graph eval of a fresh process that materialisation
is kernel work: page faults, buffer commit, and on a unified-memory Mac also
compressor activity. A `mx.compile` wrapper collapses *host graph
construction* — user-space work — and cannot move any of that kernel-side
cost. So the two arms differ by milliseconds even though the window is
seconds long.

The split is visible in one receipt. Qwen-Image-2.1 text cache, 512x512,
M4:

| | uncompiled | `mx.compile` whole text forward |
| --- | ---: | ---: |
| `text_cache` window | 6151.2 ms | 6152.7 ms |
| window `ru_utime` | 0.058 s | 0.055 s |
| window `ru_stime` | 2.743 s | 2.215 s |
| window `ru_minflt` | 386,409 | 386,690 |
| window `ru_nivcsw` | 77,379 | 70,886 |
| compiled fn call | — | 4.02 ms |
| fresh-process latency | 199.571 s | 200.188 s |

A cheap causal probe (`probe_faults.py`, seconds, no generation) names the
source: model construction faulted only 46,436 pages (0.76 GB); evaluating one
block's qkv weights faulted 1,729; one block forward faulted 10,456; but the
first eval of the complete 32-block text graph faulted **232,343 pages
(3.81 GB)** in 0.561 s of system time. The full-length run faults ~6 GB
(weights plus activation buffers). That is data, not graph structure, so
compilation does not change it.

**Applicability.** Before compiling a long host window, split it with rusage
around the eval and ask which term dominates:

- `ru_utime` in the seconds range, `ru_minflt` small → dispatch/graph
  construction; the compile lever in
  `compile-fusion-of-parity-mandated-seams` applies (its precondition is a
  dispatch-bound step with a measured elementwise share).
- `ru_stime` and `ru_minflt` in the seconds / hundreds-of-thousands range
  with `ru_utime` in the tens of milliseconds → page materialisation; compile
  has nothing to fuse and the window is not a submission bottleneck.
- `ru_nivcsw` tens of thousands → the thread is also being preempted; check
  contention before blaming the candidate.

For the second case the honest options are: move the materialisation earlier
and prove it actually *overlapped* (not merely relocated, per
`mlx-lazy-node-construction-is-not-submission`), accept the one-shot cost as
part of fresh-process latency, or change the workload (warm reuse). Do not
claim a generate-window saving that fresh-process latency does not show —
DISPATCH-TEMPLATE falsifier 2 exists for exactly this.

Sibling first-touch recipes, different remedy: `growing-window-ramp-cost-is-first-touch`
is first-touch *per distinct shape* (autotune/allocator plan selection on a
shape ladder, cured by one untimed warm pass); `macos-compressor-first-touch-voids-cross-process-ttft`
is the kernel compressing an idle process's pages, cured by bench scheduling
or a host-state void rule. This recipe is the third flavour: one full-graph
first eval materialising weights and activation buffers, where the evidence
that compile is the wrong lever is the rusage split itself.

**Gotchas.**

1. `inference_projections().__exit__` calls
   `_clear_inference_projections()` after the loop (mflux
   `qwen_image_21.py:124`), so any candidate that pops per-transformer state
   on clear erases its own execution evidence before the receipt is written.
   Keep durable accounting separate from the active-state map.
2. `mx.compile` tracing is lazy here: the first compiled call returned in
   4 ms with 487 minor faults, and all real work still happened in the eval.
   A small `fn_call_seconds` is not evidence the compiled graph is cheap.
3. The recipe is a hypothesis filter, not acceptance: numerics still needed
   the A/A RGB check (byte-identical here, so the STOP is a performance
   falsification, not a correctness failure).
