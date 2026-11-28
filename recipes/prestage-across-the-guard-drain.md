---
id: prestage-across-the-guard-drain
op: e2e.pipeline
technique: host-sync-elimination
bottleneck: host-sync
hardware: sm_100 (SM100)
regime: diffusion/world-model denoise rollout, batch=1, fixed saturated window, 10 DDIM steps/frame, both saturated bodies CUDA-graph captured
verdict: WIN
effect: Oasis-500M saturated rollout — post-drain exposed host 0.7811 -> 0.3310 ms/frame, ms_per_frame_saturated 27.0483 -> 26.7364 (+1.153%, all 5 rounds same sign) while total launches/frame RISE 5630 -> 5664 (+34); bit-identical (gate rel-L2 0.000e+00, 0/138,240,000 decoded bytes differ at 200 frames)
evidence: enginetailor.models.oasis.gate GATE PASS rel-L2 0.000e+00 + CONTROL PASS (convicts at 7.354e-01); runs/oasis-outofgraph-capture-and-t-hoist/evidence/{ab-4arm.json,host-attribution-graph.json,host-attribution-graph_nostage.json,launch-ledger.json,prestage-verify.json,replay-floor.json}
source: task/oasis-outofgraph-capture-and-t-hoist
date: 2026-08-02
model-scope: any pipeline whose inner loop is gated by a device->host predicate it must not weaken
preconditions: the loop body drains a device scalar it cannot remove; there is real device work whose operands are all available BEFORE the drain; a long-running kernel (here a 2.5 ms graph replay) still occupies the GPU while the pre-drain work is issued; the speculated work is idempotent and harmless on the branch that does not use it
failure-modes: pre-staging work whose result the not-taken branch READS corrupts that branch (check every consumer of the buffer you pre-fill — here `GlueRuntime.hoisting()` proved the fill body never reads the staged row); a device-side index lookup that silently returns 0 for an absent key must still be adjudicated on the host afterwards or a mis-learned schedule becomes a wrong answer, not a slowdown; measuring the lever ALONE can read negative while the same lever on top of its partner reads a consistent win
transfer: sharpens captured-body-hoist-armed-slot-value-keyed — that recipe's "each replay you add is a launch term you pay" is true for launches on the EXPOSED side only; refines single-launch-bytes-set-the-bandwidth-roofline's fixed-term model with a POSITION term
---

A device→host drain inside a hot loop is usually attacked by removing it. When
it is a safety predicate you are not allowed to weaken, there is a second move
that is strictly mechanical and bit-identical: **leave the drain exactly where
it is and move work to the other side of it.**

## The mechanism, and the number that makes it a rule

`.item()` blocks the host until the GPU has finished everything issued so far.
Two consequences, and the second is the one people miss:

1. Everything the host issues **before** the drain is free. The GPU is still
   busy with previously-issued work — on Oasis-500M, a 2.5 ms graph replay — so
   host time spent there is hidden behind it.
2. Everything the host issues **after** the drain is exposed one-for-one on the
   wall clock, because the drain returns with the GPU idle by definition.

Measured on SM100 with `perf_counter_ns` stamps at the seams (13 stamps/step,
~0.5 µs/frame of instrument — CUDA events cost ~9.5 µs each and are too coarse
for this):

| op, issued after the drain | host µs | the same op standalone |
|---|---:|---:|
| one eager `copy_` | 10.9 | 6.5 |
| `graph.replay()`, first launch after the drain | 22.8 | 5.3 |
| `graph.replay()`, later in the window | 16.5 | 5.3 |

So a post-drain op costs **2–4× its standalone host cost**, and the *first*
launching op after the drain carries a further ~16–17 µs. That penalty is host
re-entry after a blocking wait, not launch cost, and it stays put: it simply
migrates to whichever op is now first.

## The two moves

**Move A — unconditional operands.** Any input copy whose source is available
at loop-body entry can be issued before the drain. Nothing between reads the
destination, so it is a pure re-issue-time change: same kernels, same operands,
same relative stream order. On Oasis this was the captured body's three
graph-input `copy_`s: **+0.783%, 5/5 rounds same sign.**

**Move B — a host index the drain appears to gate.** The adaLN step-table row
copy `row.copy_(table[:, k:k+1])` looks undrainable because `k` comes out of the
drain. It does not: `k` is a pure function of a tensor already on the device.
Compute it there (`argmax(t_stack == t[:, -1])`) and gather with
`index_select(..., out=row)`, which moves the same bytes from the same source —
`torch.equal` against the slice it replaces, checked live.

Move B needs a **correction path**, and this is the part to copy verbatim: the
device-side lookup returns row 0 for a key the table does not carry, so the host
must still adjudicate hit/miss after the drain exactly as before, and on a miss
the original fallback must overwrite the staged row. Prove it by forcing *every*
lookup to miss and re-running: on Oasis, 153/153 steps corrected and the latents
stayed `torch.equal`, which is the same razor
`captured-body-hoist-armed-slot-value-keyed` demands.

## The ledger, which is the counter-intuitive part

| | eager launches | wall |
|---|---:|---:|
| deleted from the exposed side | −9 /frame | |
| added to the hidden side | +43 /frame | |
| **net** | **+34 /frame** | **−1.153%** |

Profiler-confirmed: 5630 → 5664 launches/frame. **The candidate adds launches
and gets faster.** Launch count is not the objective; launch *position* relative
to the drain is. A launch on the hidden side costs its device time and nothing
else; a launch on the exposed side costs its device time plus 10–20 µs of host.

## Measure the composition, not just the levers

Move B **alone** measured **−0.259% (slower), and its per-round signs
disagreed** — it adds ~5.4 µs/step of device work (a 3-kernel index computation
replacing a 2 µs copy) and, on its own, does not buy back enough of the exposed
window to pay for it. On top of move A it is **+0.373%, 5/5 rounds same sign**,
because move A has already shortened the window to the point where the remaining
post-drain op is the expensive first-launch one. Run all four arms
round-blocked in one process: a two-arm A/B would have shipped move A and
discarded move B on a number that is real but not the number that matters.

## Where it stops

After both moves the exposed window is 27.2 µs/step and 22.8 of that is the one
`graph.replay()` that the predicate genuinely gates — replaying it speculatively
would run the whole body on the branch the guard exists to catch. That is the
floor for this technique. Removing it means changing the predicate, which is a
correctness-contract decision, not an optimization.
