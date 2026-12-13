# Cross-engine mechanism transfer (H3) — pre-registration draft

For the implemented ApxInf example and practical checks, see
[Port an optimization](PORT-AN-OPTIMIZATION.md). This draft concerns a
separate controlled comparison of transfer strategies for SGLang and vLLM.

**Status: DRAFT proposal, not yet part of the pre-registered protocol.** Fold
into [docs/EXPERIMENT.md](EXPERIMENT.md) as §5d + amendment A6 before dispatching
any arm. Written before any run so "the mechanisms transferred" is a checkable
claim, not a demo.

Companions: [SGLANG-E2E-OPTIMIZATION.md](SGLANG-E2E-OPTIMIZATION.md) (the
external-runtime lifecycle this reuses), [ECOSYSTEM-INTAKE.md](ECOSYSTEM-INTAKE.md),
[library-source-fusion.md](library-source-fusion.md) (the editability taxonomy
under test), [CALIBRATION.md](CALIBRATION.md).

---

## 1. What is new here

Three transfer claims must not be conflated. Two already have a home; the third
does not exist yet.

| claim | axis | status | what actually moves |
|---|---|---|---|
| existing SGLang campaign | — | BUILT (`enginetailor.sglang-e2e-target`, `campaigns/qwen35-122b-a10b-fp8-sm100-tp2`) | **governance**: enginetailor orchestrates, gates, and admits; the runtime stays SGLang |
| H2 (§5b) | enginetailor cell → enginetailor cell | PENDING | mechanisms across `(model, hardware)` inside one engine |
| **H3 (this document)** | enginetailor substrate → vLLM / SGLang | **not started** | mechanisms across *engines* |

H3 is the claim that answers the standing objection recorded in
`paper/DAI2026-SUBMISSION-PLAN.md` §1 — that vLLM and SGLang are already
strongly optimized for broad coverage. If H3 holds, the minimal substrate is
not a competing engine but a **cheap discovery environment whose findings are
recoverable in production engines**.

---

## 2. Claim under test

**H3.** Mechanisms discovered and verified on the minimal enginetailor substrate can be
re-qualified inside a pinned production engine (SGLang, then vLLM) at a
**migration cost predictable in advance from the target engine's editability
class**, and that prediction plus the transferred mechanism lowers measured
time-to-first-verified-win relative to an otherwise identical cold-start worker
on the same engine.

H3 has two separable halves. Report them separately; the first can succeed
while the second fails.

- **H3a (predictive).** The editability class assigned before any porting work
  predicts whether a mechanism transfers, and predicts its vendor diff size to
  within a pre-declared band. *This is the falsifiable core.*
- **H3b (economic).** Recipe-guided and full-transfer arms reach a verified win
  in the target engine faster than a cold arm, without reducing final verified
  quality.

**Non-claims.** H3 does not claim enginetailor's runtime is faster than the target
engine, that every mechanism transfers, or that transfer is bidirectional. It
does not license a "beats X" statement — see §7 board discipline.

---

## 3. The editability taxonomy as a prediction, not a lesson

`recipes/header-jit-source-fusion.md` already records the mechanism that
governs migration cost: *open-source ≠ fusible; header-JIT libraries are
editable at runtime compile; `_C.so` / cuDNN / cuBLAS heuristics are a wall.*

That recipe is currently a **retrospective lesson**. H3a promotes it to a
**prospective cost model**. Every candidate mechanism is assigned a class
*before* any porting work, and the class carries a pre-declared cost band:

| class | definition in the target engine | predicted outcome | predicted vendor diff |
|---|---|---|---|
| **S** | mechanism lives in the engine's **own host code** — scheduler, graph capture, batching, host-sync. No third-party library boundary is crossed | transfers | small–medium — plain Python edit in the engine's own source |
| **A** | adjacent kernels come from a header-JIT library (DeepGEMM, `sglang.jit_kernel`); cache key folds the header hash | transfers | small — bounded `.cuh` edit + one binding |
| **B** | pointwise/elementwise loop is extractable; fusion can be re-formed on an enginetailor-owned boundary | transfers with a new seam | medium — new standalone kernel + call-site rewiring |
| **C** | mechanism lives inside a compiled extension, cuDNN/cuBLAS heuristic, or a cross-library residual stack | does **not** transfer | none — recorded as a predicted wall |

**Class S was added after the first audit run.** The A/B/C taxonomy in
`recipes/header-jit-source-fusion.md` was derived from a kernel-fusion
campaign, so it has no place for host-side mechanisms; the audit put 25 of 91
candidates there, and they were previously indistinguishable from "no signal".
Editability is not their constraint — SGLang's and vLLM's schedulers and
graph-capture paths are plain Python — so S is expected to be the **cheapest**
class to transfer, not merely another bucket. That prediction is itself part of
H3a and must be pre-registered like the rest.

The pre-declared diff bands must be written into the arm's task contract at
dispatch, alongside the A4 WIN bar, budget, and headroom citation. A class-C
prediction that is *refuted* (the mechanism does transfer) falsifies H3a just
as surely as a class-A prediction that fails.

**Why this framing is mandatory.** Selecting only class-A mechanisms would
yield a ~100% transfer rate and prove nothing. The taxonomy is only interesting
if it is allowed to be wrong, so every round must carry at least one predicted
class-C candidate whose failure is recorded as a confirmed prediction, not as a
dead run.

---

## 4. Phase 0 — the zero-GPU audit (do this first)

The corpus is already structured for this: across 102 recipes, `source:` is
present 102/102, `preconditions:` 101/102, `failure-modes:` 92/102, and
`verdict:` partitions as 43 WIN / 36 CONDITIONAL / 22 ANTI.

Before any GPU hour is spent, produce a **predicted migration-cost table over
the whole corpus** by static audit against the pinned engine sources:

1. Resolve each recipe's mechanism to the concrete call site it would occupy in
   the pinned SGLang commit (and later the pinned vLLM commit).
2. Assign class A / B / C with the evidence for the assignment (the file that
   is or is not editable).
3. Apply the **provenance exclusion** of §6.1.
4. Record the predicted diff band.

Deliverable: one table, committed before dispatch, with a frozen hash. Only
mechanisms in this table are eligible for any arm.

This step is the single largest cost reduction in the plan: it converts "run
102 experiments" into "run enough experiments to validate a prediction", and it
produces a reusable artifact even if every subsequent arm is cancelled.

---

## 5. Arms, endpoints, and decision rule — reuse §5b verbatim

**Do not author a new protocol.** H3 is §5b with the target axis changed from
"unseen `(model, hardware)` cell" to "unseen engine". Reusing §5b's arms,
endpoints, censoring rule, and outcome classification is the second-largest
cost saving here, and it keeps H2 and H3 directly comparable.

| arm | information visible before target search |
|---|---|
| cold | generic operating rules and community-kernel inventory; empty target ledger/portfolio; **no** enginetailor recipes |
| recipes | cold, plus the §4 audit rows and recipe mechanism + preconditions, stripped of enginetailor-specific results |
| full transfer | recipes, plus the executable enginetailor variant as a reference implementation, provenance intact |

Same as §5b: identical agent version, task specification, compute budget,
dispatch policy, and target gate across arms; randomized run order; ≥3
independent dispatches per arm when compute permits.

**Primary endpoint** (unchanged from §5b): wall-clock time-to-first
independently verified win in the target engine; no-win runs right-censored at
the fixed budget.

**Secondary endpoints**: §5b's candidate count, gate-run count, total wall-clock,
transfer-hit rate, and best final verified speedup — plus two H3-specific ones:

- **vendor diff size** — lines touched in the target engine's source for the
  accepted candidate. Cheap, objective, and the number a practitioner actually
  budgets against. Compare with the §3 predicted band.
- **gate instantiation cost** — wall-clock to stand up a calibrated
  teacher-forced gate plus negative control on the target engine, measured once
  per engine. See §8.

**Outcome classification** (unchanged from §5b): every audited mechanism is a
transfer hit, a wrong transfer, or not applicable. A fast but unverified
candidate is never a transfer success.

---

## 6. Threats specific to H3

### 6.1 Circular provenance — the mechanism came from the target engine

Several enginetailor mechanisms are SGLang-derived. The clearest case is on record:
`FusedQKNormRopeStoreKernel` (EXPERIENCE 2026-07-20) is a near-verbatim copy of
SGL's `fused_rope_store_kernel` with the RMSNorm reduction folded in.
"Transferring" such a mechanism back into SGLang is circular and must be
excluded, not defended.

**Rule.** A mechanism copied *from* the target engine is **ineligible** for that
engine's arms, and the exclusion list ships with the §4 audit table.

**Correction after the first audit run.** An earlier draft of this section
asserted the rule was cheap to apply automatically "because provenance was
recorded at the time". That is wrong, and the audit measured it: `source:`
records the *enginetailor task* that discovered a mechanism, never the upstream library
it may have been lifted from. Inferring origin from copy-language near an
engine reference produced false positives at a rate that makes silent exclusion
unsafe — it fired on "vendored block-scaled" (pointing at DeepGEMM, not the
target) and on "reproducing this indexing verbatim" (describing NeoX RoPE math,
not copied source). Dropping eligible mechanisms silently is worse than asking
a human, so the tool emits a **review queue**, not an exclusion.

*Corpus fix, one line in `recipes/SCHEMA.md`:*

```
derived-from: <upstream library/file the mechanism was copied or adapted from, or omitted>
```

Backfill is cheap for the handful of known cases — the clearest on record is
`FusedQKNormRopeStoreKernel` (EXPERIENCE 2026-07-20), a near-verbatim copy of
SGL's `fused_rope_store_kernel`. Once the field exists, exclusion becomes exact
and `scripts/audit_cross_engine_transfer.py` enforces it automatically. Until
then, the queue is adjudicated by hand and the adjudication is published with
the frozen table.

### 6.2 Engine order and availability

A1 recorded that vLLM would not install on the SM100 box; A3 recorded that the
re-attempt is pending. Therefore:

- **SGLang is the first engine.** It has a pinned commit, a registered gate
  (`enginetailor.gate_qwen35_sglang_tp2`), a bench, `orchestrate/sglang_e2e_contract.py`,
  and a clean NCU census (`profile/qwen35-tp2-p1-clean-ncu-census`).
- **vLLM is the second engine**, and its role is narrow: to show the H3a
  prediction is not SGLang-specific. A vLLM arm run *before* the SGLang arm
  completes buys almost nothing and inherits an unresolved install risk.
- If vLLM remains uninstallable within budget, record it as a BLOCKED item with
  the named dependency (BACKLOG discipline), and report H3 as single-engine.
  Do not substitute a different engine silently.

### 6.3 Contaminated worker knowledge

Workers plausibly know both engines from training. Same disposition as §6's
existing entry: H3 claims verified *re-qualification* under a target-side gate,
not novel invention. The cold arm is the control for this, and it is the reason
the cold arm must be run rather than assumed.

### 6.4 Gate power in a foreign engine

The target engine's gate must be instantiated and calibrated per protocol —
fresh negative control proving the gate convicts, on that engine. A mechanism
"verified" by enginetailor's gate and merely *observed* not to break SGLang is not a
transfer hit. This is not optional overhead; it is the thing being measured in
§8.

---

## 7. Board discipline (A5 applies unchanged)

Two claims that must never be merged into one sentence:

- **"mechanism M improves pinned SGLang by X%"** — the H3 board. Baseline is
  the pinned engine at its own best config; the delta is attributable to M.
- **"enginetailor beats SGLang by Y%"** — the existing anchor board.

A5's two-board rule and the quality-eval obligation for semantic-class changes
apply without modification. An H3 result never upgrades an anchor claim, and an
anchor claim is never evidence for H3.

---

## 8. The measurement that matters most

Porting a fused kernel is roughly a day of work. **Establishing that it did not
break the engine is the expensive part**, and it is the part every practitioner
pays repeatedly and privately.

enginetailor's acceptance protocol is engine-agnostic by construction: teacher-forced
top-1 agreement against a frozen reference trajectory, a negative control that
must convict, and independent re-verification outside the agent's control. None
of that is specific to the enginetailor runtime.

So the headline number of this experiment is not a speedup. It is:

> **the wall-clock cost of standing up a calibrated acceptance gate on a
> previously ungated production engine** — measured once per engine, reported
> with its calibration evidence and its negative-control verdict.

That number is independent of any speedup, survives a null result on H3b, and
is the most legible statement of what the substrate is worth.

---

## 9. Minimum viable version

If budget permits only one thing, run this:

1. **Phase 0 audit** over the full corpus (zero GPU) — `python
   scripts/audit_cross_engine_transfer.py --engine sglang --engine-root <checkout>`.
   Adjudicate the review queue and the UNKNOWN rows, then freeze the table.
2. **Eight mechanisms**, two per class across S/A/B/C, provenance-adjudicated,
   ported into pinned SGLang under its own instantiated gate. Lead with the two
   class-S candidates: if the cheapest predicted class does not transfer, H3a is
   in trouble early and cheaply, which is the point of running it first.
3. **Two arms only** — cold and full-transfer. Drop the recipes-only arm; it
   separates *knowledge* from *code*, which is a second-order question once
   H3a is established.
4. Report: predicted vs actual class outcome, predicted vs actual diff size,
   time-to-first-verified-win per arm, and the §8 gate instantiation cost.

That is a complete, publishable result. It falsifies or supports H3a, gives a
first read on H3b, and produces the §8 number regardless of how the arms land.

---

## 10. Why the ANTI recipes are the underrated asset

22 of 102 recipes carry `verdict: ANTI`. A mechanism that is ANTI on the enginetailor
substrate but WIN inside SGLang — or the reverse — is a **stronger finding than
any speedup**, because it shows the verdict is a property of the *engine
structure*, not of the mechanism. That is the sharpest available argument for
why a cheap, legible discovery environment is worth having at all: it makes the
structural dependence visible, and it makes each verdict re-testable rather
than something to trust.

Include at least two ANTI mechanisms in every round, and pre-register the
expected direction of each.
