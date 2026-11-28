---
name: enginetailor-acceptance
description: >-
  Decide whether a numerically-different candidate is acceptable, and tell a
  broken candidate apart from a miscalibrated bar. Use before building a fusion
  or quantization change, when a gate FAILs, when a win looks suspicious, or
  when a continuous-output (VLA / world-model / VAE) relerr bar is in play —
  including Chinese asks like "gate 挂了", "这个能合吗", "是不是标尺不对",
  "算不算 faithful".
---

# enginetailor-acceptance

**Goal:** know your margin *before* you build, classify the change *before* you
run, and when the gate says FAIL, produce the evidence that says whether the
candidate is broken or the bar is wrong.

The gate is the sole acceptance authority (AGENTS.md "one law"). This skill is
about reading it correctly — it never licenses editing it.

## Decision tree

```text
Have you run the gate on the UNCHANGED tip yet?
  └─ NO ──► do that first. You cannot interpret a candidate score
            without the tip's margin. (§1)

What class is the change?
  ├─ algebraically identical (weight fusion, no reassociation)
  │     └─► `--strict` bit-exact is available — strongest evidence, use it
  ├─ faithful (<=1 ULP, same math, different kernel)
  │     └─► top-1 >= 98% is calibrated for exactly this class
  └─ semantic (quantization, math outside the faithful class)
        └─► the gate BOUNDS breakage; it does NOT establish quality parity.
            EXPERIMENT A5 requires a quality-eval artifact before any
            headline claim. Merge authority and claim authority differ.

Gate says FAIL?
  └─► §3. Two very different things can be true. Do not guess.
```

## 1. Margin is a quantity — measure it before you build

The bar is **98%**. At `n=128` that tolerates **2** flipped steps; at `n=256`,
5. So a tip already scoring 127/128 has roughly **one token of margin**, and on
a razor edge a *faithful* change can still fail:

> `fp8-b1-stage1-razor-rejects-faithful-fusion` (ANTI) — a `<=1`-ULP
> qknorm+rope+kv-store fuse that **passed** bf16 flipped 3 teacher-forced
> tokens on fp8 B=1 stage-1 (127/128 → 124/128), because the perturbed prefill
> KV feeds *every* decode step. Real win (−5.0% PP@8k), still STOP.

**Do this first**, and record it in `RESULT.md`:

```bash
python -m enginetailor.models.qwen3.gate 128
```

If tip margin is `<=3` tokens, prefer a **scope-narrowing** lever over a global
one — mask the change to the layers/roles that carry the win and leave the rest
on the accepted path (`decode-body-fp8-layer-mask`,
`prefill-fp8-role-layer-mask-razor-recovery`, `blockscaled-fp8-scope-by-M`).
A narrower change spends less of a margin you do not have.

## 2. Run the authority

```bash
python -m enginetailor.models.qwen3.gate [n_tokens] [--strict] [--negative-control]
python -m enginetailor.models.qwen3.gate 128 --fp8-baseline-attr=_candidate_flag   # new FP8 impl
```

One command, one model load. Stages:

| stage | judge |
|---|---|
| 0 | import sweep — runs **before** the model load, so a dead import fails in seconds |
| **1** | **teacher-forced top-1 >= 98% vs the eager oracle — the authority** |
| 1b–1d | B16 / B64 distinct-prompt decode + B16×T128 batched prefill, same oracle and bar |
| 1e | qk-backend toggle: B=64 distinct must pass under both `sgl-fused` and `separate` |
| 2 | probe — graph-greedy "capital of France" must contain "Paris" |
| 3 | batched decode — B rows on one prompt identical to each other |
| 4 | prefix cache — first tokens with vs without cache **identical** |
| 5 | timing, median of 5 — **measurement, not a verdict** |

PASS = every correctness stage green; exit 0 iff PASS. Other targets have their
own registered authority (`enginetailor.models.qwen35.gate`, `enginetailor.models.oasis.gate`,
`enginetailor.models.pi05.gate`, …) — use the one its cell registers, never `enginetailor.models.qwen3.gate` by
habit.

**Teacher-forced, not free-running.** Both paths are driven by the *same*
reference trajectory and compared per step, so a faithful kernel's rare 1-ULP
argmax flip is one isolated step rather than a cascade. The retired
free-running token-identity check scored the **correct** baseline ~14% and
rejected every legitimate fused kernel. If you find yourself wanting output
identity over a long decode, you are re-deriving the bar that was already
measured to be wrong.

## 3. FAIL means one of two things — settle it with evidence

This is the judgment the skill exists for, and the two recipes below point in
opposite directions on purpose.

| the candidate is **broken** | the **bar** is miscalibrated |
|---|---|
| score sits near the broken floor (negative control ≈14%), not just under the bar | *every* faithful candidate of this class fails, including ones with independent correctness proof |
| a stage other than 1 also fails (prefix, batched-identical, probe) | the bar was never separated on **this** target — no calibration row exists for it |
| op-level check against the reference disagrees too | op-level check is clean; only the e2e bar rejects |

> `sdpa-relerr-acceptance-bar-vla` (WIN) — a `1e-3` relerr bar rejected **every**
> faithful fast attention on that box. After the owner recalibrated to `5e-3`,
> mem-efficient SDPA cleared at `4.395e-3` and won −30–43 ms e2e. The lever was
> legitimate the whole time; the bar was the defect.

> `autoregressive-rollout-compounds-fusion-drift` (ANTI) — whole-trajectory
> rel-L2 `8.573e-3` against an `8.000e-3` bar looks like "just barely over".
> It was not: worst **single** frame was `4.215e-2`, and the bit-identical
> graph-only candidate scored `0.000e+00` on the same run. Raising the bar to
> admit it would have converted an acceptance gate into a rubber stamp.

**Recalibration is an owner action.** A worker never widens a bar to admit its
own candidate. A recalibration proposal must carry fresh separation evidence —
the new bar must still convict the negative control — and lands in
`docs/CALIBRATION.md` with its date. Write the proposal, record the STOP, stop.

```bash
python -m enginetailor.models.qwen3.gate --negative-control    # must print CONTROL PASS
```

Re-run that after **any** change to the gate itself. A gate that no longer
convicts is not evidence.

## 4. Continuous outputs need two bounds, not one

For VLA / world-model / VAE targets the metric is a relative error, not top-1.
A whole-trajectory norm **averages drift down**: it can pass while late steps
are visibly wrong. Always bound the worst single step alongside the aggregate,
and check that the gate length matches production —
`feedback-rollout-gate-length-must-match-production`: a gate shorter than the
deployed rollout cannot see the drift the deployment will.

## 5. Suspicious win → escalate before merging

At `n=128` the bar tolerates 2 flipped steps, so a kernel wrong only on rare
activations could in principle pass. Stages 1b–1e and the prefix/batched checks
narrow this. For a win that looks too good, or one that touches a path the
distinct-prompt stages do not exercise:

```bash
python -m enginetailor.models.qwen3.gate 256      # bar now tolerates 5 of 256
```

…and re-run on a second prompt before merging. Cheap relative to a false merge.

## 6. Record it or it did not happen

An accepted win without its before→after e2e numbers in `RESULT.md` does not
count (PHILOSOPHY, step 4). Record: tip margin, candidate score per stage, the
negative-control verdict, and the change class from §0. A later worker reading
your recipe needs the margin to know whether your lever is reusable on *their*
razor edge.

## See also

- `docs/CALIBRATION.md` — per-target measured separation; why 98% is the bar
- `docs/EXPERIMENT.md` §5c A5 — precision classes, the two-board rule for claims
- `recipes/` `bottleneck: numerics-acceptance` — 14 recipes, this skill's corpus
- skill `enginetailor-profiling` — pick the bottleneck **before** you build the candidate
