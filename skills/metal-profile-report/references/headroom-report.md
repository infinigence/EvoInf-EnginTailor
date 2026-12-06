# Headroom report from a Metal System Trace (`python -m enginetailor headroom`)

Use this to decide where an MLX/Metal engine's remaining time goes, and what each part is worth on the suite,
before choosing a lever. It is structural evidence: acceptance still belongs to the unprofiled end-to-end judge.

## One file, read top to bottom

`report` writes **one self-contained HTML**. Its data is embedded as JSON (`<script id="mst-data">`), and
`--json PATH` writes a sidecar copy only when asked. `--lang zh|en` (default `zh`).

| section | answers |
|---|---|
| **结论 / Conclusions** | five numeric statements: cycle vs floor; the split of the excess into slow kernels and GPU idle (and which host phase the idle sits in); the three largest levers with suite seconds; the roofline position; the verdict (headroom at 60 % of roof, pipelining bound); confidence and assumptions |
| **优化空间排行 / Headroom, ranked** | every lever with ms per cycle, share of the cycle, suite seconds (upper bound), the realistic 60 %-of-roof saving, how close the class is to its roof today, and its basis (`trace`, `ablation ×k`, `shader ×k`) |
| **一个周期的时间都去哪了 / Anatomy** | one stacked bar: floor, kernels above floor, and each idle cause, relative to the **untraced** cycle |
| **Roofline** | log-log chart: the bandwidth slope and compute ceiling at the achievable rates; one point per kernel class, the whole cycle (diamond), and external reference points (squares, e.g. a prefill chunk); a table with measured ms, floor, × floor, achieved GB/s and TFLOP/s, FLOP/B and % of roof |
| **时间线 / Timeline** | three representative consecutive cycles (closest to the median): host phases (build / encode / wait / host), CPU commits, GPU busy with idle coloured by cause, named shaders when captured, other processes |
| **折算到整个套件 / Suite** | each bucket in seconds and % of the judge suite, per cell measured / assumed / not projected |
| evidence (collapsed) | idle-cause tables and queue depth, occupancy strip, gaps between buffers, command-buffer spans, named shader tables, host-phase occupancy, driver primitives |
| method (collapsed) | input sha256, xctrace and driver commit/environment, limits |

## Definitions

- **Occupancy** is the union of the process's `metal-gpu-intervals`. These are command-buffer intervals: MLX uses
  one encoder per buffer, holding ~20–25 dispatches. Occupancy is not ALU or bandwidth utilization.
- **Idle causes.** GPU intervals are joined to `metal-application-command-buffer-submissions` by `cmdbuffer-id`.
  Commit = the end of the submission event. Each gap gets the class of the buffer that ends it:
  - **host late**: committed after the gap opened;
  - **submit→start**: the time from that commit to the GPU starting, i.e. the cold start after a drain;
  - **queued stall**: committed before the gap opened, yet the GPU is idle;
  - **unjoined**: no submission row.
- **Floor.** For each class, floor = `max(bytes / bandwidth, flops / compute)` at the achievable rates from the work
  model. The cycle's floor is their sum unless `floor_ms` overrides it.
- **Class times**, in order of preference:
  1. named shader time inside the correlated cycles, matched by each class's `match` regex. The shader timeline
     samples dispatches (60–75 % of buffers on M5 Ultra), so it is extrapolated, with a warning;
  2. the work model's `measured_ms`, e.g. an in-process ablation.
  
  With `reconcile` (default on) the class times are scaled to the trace's GPU busy per cycle. The factor is shown,
  so a mismatch between the two instruments is visible rather than hidden.
- **Levers.**
  - Kernel lever = measured − floor. Idle lever = the idle bucket itself. These are upper bounds; together they add
    to at most (cycle − floor).
  - Realistic = measured − floor / 0.6, i.e. the class at 60 % of its roof.
  - Suite seconds = projected decode seconds × (lever / reference cycle).
- **Trace overhead** = traced cycle − untraced cycle (the driver's `*_untraced` phase in the same process). It is
  removed from host-late idle. That is an assumption, and the residual row shows any mismatch.

## Inputs

```bash
# 1. capture outside any seatbelt. The target is the in-process driver, which holds its own Metal lock.
python -m enginetailor headroom capture --attach PID --time-limit 30 --out /abs/new/capture-dir
#    Or launch a fresh process so pipeline-creation events (shader names) are recorded from the start.
#    --launch takes $ENGINETAILOR_ACCELERATOR_LOCK (default /tmp/enginetailor-metal.lock) and must come last:
python -m enginetailor headroom capture --out /abs/new/dir --time-limit 10 --launch -- python3 driver.py ...
# 2. report: exports what it needs from --trace (cached in ~/.cache/mst_report) or reads --xml exports
python -m enginetailor headroom report --trace /abs/capture-dir/capture.trace --driver timeline.json \
    --phase a_e1k_TRACED --work-model work.json \
    --suite-e2e e2e.json --cells e1k/o1024,e1k/o8192 --assume-cells e10k/o1024,e10k/o8192 --out report.html
# 3. compare N arms; replicates per arm give an A/A range
python -m enginetailor headroom compare --spec spec.json --out compare.html
```

**Driver JSON** (optional; enables the timeline and per-cycle figures):
- Shape: `{"phases": {NAME: {"cycle_log": [{"build_ms", "encode_ms", "wait_ms", "host_ms", "k", "a"}], "starts": [epoch_s, ...], "tokens_per_cycle": ...}}}`.
- `starts[i]` is `time.time()` at the start of cycle `i`. The trace's `time-info` anchors the two clocks.
- An `NAME_untraced` phase run in the same process gives the trace overhead.
- Optional: `commit`, `env` (or the older `env_buffer`), `roofline` (measured primitives).
- `enginetailor.headroom.driver` writes it, so do not hand-write it per campaign:

```python
from enginetailor.headroom.driver import CycleRecorder, achievable_rates, self_trace

rec = CycleRecorder(commit=sha, mode="prod")      # env defaults to the MLX_MAX_*_PER_BUFFER variables
rec.roofline.update(achievable_rates())           # bf16 copy, sum, row-sum and matmul, best of 5
with rec.phase("decode_untraced"):
    for _ in range(n):
        rec.cycle(k=depth)
        ...; rec.mark("build"); ...; rec.mark("encode"); ...; rec.mark("wait"); ...; rec.mark("host", a=accepted)
tr = self_trace(os.getpid(), "/abs/new/capture-dir", time_limit=60)   # capture --attach on this process
with rec.phase("decode_TRACED") as ph:
    ...                                           # the same cycles
ph["trace"] = tr.stop()                           # SIGINT; xctrace saves, then the tables export
rec.save("driver.json")
```

- Each `mark` ends that host phase. A skipped boundary counts as 0 ms, and its time goes to the next mark.
- `self_trace` runs xctrace, so it needs the same access as `capture`.

**Work model**, one cycle:

```json
{"unit": "cycle", "label": "e1k MTP verify cycle (depth 2, incl. draft)",
 "source": "where the bytes, FLOPs and rates come from",
 "measured_source": "where measured_ms comes from (e.g. one-command-buffer ablation)",
 "achievable": {"bandwidth_GBps": 1080.5, "compute_TFLOPs": 110.8},
 "classes": [
   {"name": "experts",    "bytes": 3.852e9, "flops": 1.835e10, "measured_ms": 9.235, "match": "qmv|gather"},
   {"name": "dense_gemv", "bytes": 2.988e9, "flops": 7.854e9,  "measured_ms": 8.299, "match": "gemv"}],
 "extra_points": [{"name": "e100k prefill chunk", "bytes": 3.62e10, "flops": 3.89e13, "measured_ms": 609}]}
```

- Measure the achievable rates on the host: a large copy or reduction, and a large matmul
  (`driver.achievable_rates`). They are not data-sheet peaks.
- `match` is used only with a shader-timeline capture.
- `extra_points` are drawn on the roofline with their own floor, and are not part of the cycle.

**Work model from rules.** A rule table replaces per-model accounting code:

```bash
# in the model process: json.dump(parameter_inventory(model), open("inv.json", "w"))
python -m enginetailor headroom workmodel --inventory inv.json \
    --rules enginetailor/headroom/rules/inkling2-verify.json --achievable driver.json --out work.json
```

- `enginetailor.headroom.workmodel.parameter_inventory(module, prefix="")` lists an MLX module's parameters as
  `{name, nbytes, size, ndim, shape}`.
- A parameter rule `{"class", "match", "fraction", "repeat", "rows", "match_kernels", "note"}` covers every
  parameter whose name matches `match`. Bytes = nbytes × fraction × repeat. A 2-D parameter also adds
  FLOPs = 2 × size × rows × fraction × repeat. The defaults are 1. `match_kernels` becomes the class's shader
  `match`.
- A fixed rule `{"class", "bytes", "flops", "note"}` adds traffic that no parameter carries, such as the KV cache.
- Rules with one class add up. A parameter that two rules match counts in both. A rule that matches no parameter
  is an error.
- `--achievable` takes `{bandwidth_GBps, compute_TFLOPs}`, or a driver JSON, whose best roofline rates it uses.
- `rules/inkling2-verify.json` is the Inkling 2 e1k MTP verify cycle. Its notes cite each number. On the recorded
  per-layer accounting at `e02a1307` it reproduces the 8.60 ms floor.

**Compare spec:**
- Shape: `{"reference": "a", "runs": [{"name": "a", "replicates": [{trace, driver, phase}, ...]}, {"name": "b", "trace": ..., "driver": ...}], "projection": {"e2e": path, "cells": {"e1k/o1024": "a", "e10k/o1024": {"arm": "a", "assumed": true}}}}`.
- The prototype's `traces: [...]` sharing one driver still works.
- A delta inside the reference arm's A/A range is shown as `≤ A/A`.
- Different tokens per cycle, or different trace overhead, between arms is called out.

## Validation (2026-11-25, M5 Ultra, macOS 27.2.1, xctrace 27.2)

- **Shader timeline.** `shader_timeline_probe.sh` recorded 1,554 named rows. The counter set is `(null)`: with
  `counterprofile` 1–3 the CLI still records only `RT Unit Active`, so there is no bandwidth or limiter counter.
- **Inkling-2 e1k MTP verify, tip `e02a1307`** (observer capture `mst-cycle-20261125T071707Z`, plus its submissions
  table and an ablation work model):
  - the 23.89 ms untraced cycle is 2.78× its 8.60 ms floor;
  - the 15.29 ms excess is 12.36 ms of kernels above the floor and 2.93 ms of GPU idle (host late 2.03 ms, mostly
    during `build`);
  - roofline: experts 43 %, dense gemv 37 %, attention 11 %, draft 51 %, lm_head 96 % of their roofs, at 2–5 FLOP/B
    against a 103 FLOP/B ridge, so all are bandwidth-bound;
  - at 60 % of roof the kernels save 7.0 ms per cycle (≈ 69 s, 16 % of the 432 s suite: e1k measured, e10k assumed);
  - pipelining saves at most 2.9 ms (≈ 29 s, 6.7 %).
  - The ablation sums to 23.20 ms against 20.96 ms traced GPU busy: reconcile factor ×0.90.
- **Prototype defect.** Its parser dropped GPU rows whose process cell is an xctrace back-reference. On the
  one-buffer capture it read 47.6 % occupancy and 17.6 ms busy per cycle; the true values are 56.0 % and 20.7 ms.
  Both packings spend the same GPU time; one buffer per eval only adds host-late idle (+6.9 ms per cycle).

## Limits

- No bandwidth or limiter counters on this host from the CLI. Class efficiency is class time against the work
  model's floor.
- Host-phase occupancy attributes asynchronous GPU work to the host phase in which it ran.
- One host, one MLX/Xcode version. Re-run the probe after an OS or Xcode update.
- A traced run carries observer overhead (+2–12 % per cycle measured). Keep/reject decisions belong to untraced runs.
