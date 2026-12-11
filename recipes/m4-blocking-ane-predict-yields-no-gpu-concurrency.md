---
id: m4-blocking-ane-predict-yields-no-gpu-concurrency
op: e2e.pipeline
technique: cross-device-overlap
bottleneck: queue-submission
hardware: m4
regime: prefill, B=1, long-context (2K rows), PAD1024 ANE programs
verdict: CONDITIONAL
effect: GPU/ANE overlap on M4 holds when the GPU graph is submitted with mx.async_eval, and fails when it is submitted with mx.eval. Async: composed unit 11.62/14.11 ms vs 20.97/23.34 ms serial sum (chunk0/chunk1). Blocking: 21.74/24.66 ms vs 21.27/23.63 ms serial sum — the no-concurrency reading this recipe originally recorded. At 42 layers the async schedule puts prefill 34.25%/31.72% below the production prefill on the two long cells.
evidence: runs/minicpm5-wf-probe-2/evidence/wavefront.json (42-layer schedule, 6 interleaved rounds, 83 ANE predicts per cell with 2.85/1.96 ms total GPU wait behind them); original blocking measurement runs/minicpm5-wf-probe-1/evidence/evidence/overlap-pricing.json; graft lesson L49
source: runs/minicpm5-wf-probe-2
supersedes-reading: runs/minicpm5-wf-probe-1 (same data, wrong generalization — see CORRECTION)
date: 2026-11-02
preconditions: M4 (Mac16,10), MLX 0.32.3, coremltools 9.0 CompiledMLModel.predict on CPU_AND_NE, single process, GPU graph submitted with mx.async_eval before the predict call
model-scope: any
failure-modes: calling mx.eval on the GPU graph before a blocking foreign predict and reading the resulting serial sum as an absence of hardware concurrency
---

# GPU/ANE overlap on M4 needs async submission, and then it holds

## CORRECTION (2026-11-02)

This recipe previously read `verdict: ANTI` and concluded that the M1-Pro
wavefront premise does not transfer to M4 because of "queue-submission /
retirement semantics". That conclusion was an artifact of the probe, not a
property of the stack. The probe's composed arm called `mx.eval(mixer)`
*before* the blocking `predict`, which waits for the GPU work by definition.
The arm measured a serial sum because it was a serial program.

Re-run with `mx.async_eval(mixer)` → `predict` → `mx.eval(mixer)` on the same
captured windows, the composed unit is **11.62/14.11 ms against a 20.97/23.34 ms
serial sum**. Priced across the real 42-layer forward the ANE lane is worth
**34.25% / 31.72%** of prefill on the two long cells. The GPU work does retire
underneath the ANE predict: over 83 predicts per cell, the async-submitted
attention needed only **2.85 / 1.96 ms** of additional wait in total.

The original numbers in this recipe are not withdrawn — they are the correct
cost of the blocking submission pattern. What is withdrawn is reading them as a
hardware limit.

## MECHANISM

`mx.async_eval` submits the GPU graph to the command queue and returns.
`mx.eval` submits and waits. A blocking foreign `predict` placed after
`async_eval` therefore occupies the ANE while the GPU drains its queue; placed
after `eval` it starts only once the GPU is already idle. The hardware
concurrency was always available on this stack; only the submission call
decides whether the program can use it.

The per-unit ANE advantage that motivated the schedule is real and unchanged:
the ANE MLP beats the GPU BF16 MLP about 1.9x at PAD1024 (11.9/11.3 vs
22.3/22.7 ms), and the program places fully on the neural engine
(`all_on_neural_engine: true`). With async submission that per-unit advantage
now converts to end-to-end gain instead of being eaten by serialization.

## PROCEDURE (how the correction was isolated)

- Four interleaved arms on the same layer-20 captured windows, one process,
  3 warmups then 15 rounds: `mixer_sync` (GPU alone), `ane_unit` (ANE alone),
  `composed_sync` (the original arm: eval then predict), `composed_async`
  (async_eval, predict, eval). Only the submission call differs between the
  last two.
- Then the full schedule on the real forward at 42 layers, three arms
  (production prefill, wavefront-order GPU, wavefront), 6 interleaved rounds
  with arm order rotated per round. Arm distributions do not overlap.
- Instrument the wait explicitly: time `mx.eval` on the already-submitted graph
  *after* `predict` returns. If overlap is real that interval is near zero,
  which is what distinguishes it from a serial schedule that happens to be fast.

## GOTCHAS

- The 60 ms-idle ANE penalty is small on M4 (13.4/13.8 vs 11.9/11.3 ms), so
  residency/ramp is not the blocker. That part of the original recipe stands.
- What *is* a blocker at 42 layers is resident program footprint: one compiled
  PAD1024 MLP program is 75.5 MB, so 42 of them are 2.95 GiB on top of a
  10.13 GiB MLX peak, against a 12 GiB process cap on a 16 GiB machine. The
  schedule's gain is measured; a runnable engine still needs a footprint design.
  See `ane-resident-mlp-gain-needs-unified-memory-headroom`.
- A per-unit win composed without a *measured* overlap discount is still a
  NO-GO. The lesson is not "overlap works", it is "measure composition, and
  make sure the composition you measured is the one you intend to ship".
- Before reading any absence-of-overlap result as a hardware property, check
  every synchronization call in the arm. A single `eval` in the wrong place
  produces a clean, reproducible, well-calibrated, wrong answer: this probe's
  A/A calibration (4.65% false admission, 98.6% power at 0.5%) was healthy and
  did nothing to catch it.
