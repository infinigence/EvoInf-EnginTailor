---
name: enginetailor-campaign-advisory
description: >-
  Stopping criteria, diminishing-returns detection, constraint-pivot protocol,
  and human-in-the-loop owner governance for EngineTailor campaigns. Explains
  how to run `python -m enginetailor campaign advise` to get CONTINUE / PIVOT /
  DIAGNOSE / STOP recommendations, when to invoke `stop-early` vs
  `close-frontier`, how to pivot from bit-exact/BF16 to opt-in human review or
  quantization/algorithmic stages, and how to draft concise owner proposals.
  Chinese asks: "什么时候该停止", "收益不大了怎么收口", "主动建议", "提前
  停止", "放宽约束", "人工评审", "要不要继续优化".
---

# Campaign Advisory: When to Continue, Pivot, Diagnose, or Stop

A campaign should never blindly burn 48–96 hours until wall-clock expiry, nor
declare premature victory just because a checklist looks tidy. Combine
**deterministic campaign telemetry** with an **attainable headroom ledger** via:

```bash
python -m enginetailor campaign advise \
  --name <campaign> \
  --headroom campaigns/<name>/evidence/headroom_ledger.json \
  --noise-floor-pct <calibrated-AA-pct> \
  --roi-floor-pct 3.0 \
  --saturation-pct 85.0
```

`advise` is strictly read-only: it never mutates state, merges code, or
overrides the acceptance gate. A compact `advisory` block is also projected
automatically inside `status --manager-json`, and the supervisor automatically
writes `campaigns/<name>/ADVISORY.md` on `replan_required`, budget stops, and
when ≤ 25% of the wall window remains. Forecast calibration compares paired
`planning/plans/*.json` vs `planning/reviews/*.json` and flags `DIAGNOSE` if
3+ consecutive plans over-predict gain (`>= 2%` expected vs `<= 0.5%` realized).

Before manually triaging a large `recipes/` snapshot on a new campaign, cut
manager administrative overhead with conservative pre-filtering (only
unambiguously backend/modality-mismatched recipes are closed):

```bash
python -m enginetailor campaign triage-memory \
  --name <campaign> --backend cuda|metal --modality llm|diffusion|vla|audio
```

---

## 1. The Four-State Decision Matrix

| Verdict | When it triggers | Required Manager / Owner Action |
|---|---|---|
| **🟢 CONTINUE** | Recoverable headroom > `max(roi_floor, 2×MDE)` (or `attainable_pct < 85%`), budget & open directions remain | Dispatch next highest-ROI direction. If `idle_overhead > kernel_excess`, attack host/graph/overlap first (`enginetailor-launch-graph`); otherwise attack top roofline kernel (`enginetailor-hillclimb`). |
| **🟡 PIVOT** | Current contract is near its attainable ceiling (or recent window shows 0 wins with ≥ 2 stops) **AND** `constraint_tax_pct >= 20%` | Stop squeezing 0.3% tweaks under the old constraint. Qualify exact tip, close current stage cleanly (`stop-early`), and send an **Owner Constraint-Pivot Proposal** (`references/pivot-proposal-template.md`). |
| **🟠 DIAGNOSE** | Missing headroom ledger on `replan_required`, OR `unattributed > 25%`, OR `gpu_busy ≥ 95%` without floor model, OR campaign `escalated` | Do **not** dispatch speculative kernel rewrites. Run a bounded read-only profiling / attainable-roofline task (`enginetailor-attainable-roofline`) or resolve the infrastructure blocker first. |
| **🔴 STOP** | Coverage complete (`close-frontier` ready), OR `attainable_pct ≥ 85%` with recent gains < `max(roi_floor, 2×MDE)` and low constraint tax, OR remaining wall ≤ 2.5 h | Run exact-tip final qualification while dispatch is still open, write the Frontier Synthesis in `PLAN.md`, and end cleanly via `close-frontier` or `stop-early`. Never idle to the wall. |

---

## 2. How to Close Cleanly (`close-frontier` vs `stop-early`)

Always reserve enough time for **one exact-tip read-only final qualification**
before the deadline or `source_search_cutoff_utc`.

1. **Scientific completion (`close-frontier`)** — use ONLY when every
   snapshotted recipe is classified, every registered direction is terminal
   (none `parked` or `blocked`), no task is active, and your Frontier Synthesis
   documents exact tip metrics + bounded remaining headroom:
   ```bash
   python -m enginetailor campaign close-frontier \
     --name <campaign> \
     --summary "<concise synthesis>" \
     --evidence-path campaigns/<name>/evidence/FRONTIER-SYNTHESIS.md
   ```
2. **Economic / ceiling early stop (`stop-early`)** — use when `advise` reports
   `STOP` or `PIVOT` (diminishing returns, near attainable floor, or remaining
   window too small for another verified cycle), even if lower-priority
   directions remain open for a future stage:
   ```bash
   python -m enginetailor campaign stop-early \
     --name <campaign> \
     --reason "<attainable %, recent ROI, why stopping now>" \
     --evidence-path campaigns/<name>/evidence/FRONTIER-SYNTHESIS.md
   ```
   - Requires every task to be terminal and archived (`merge.archived == true`).
   - Preserves original clocks, counters, and unresolved directions honestly as
     `stopped_incomplete` so a later owner-authorized `cli continue` can pick up
     cleanly.

3. **Preventing idle churn inside long worker sessions (`hmz`)**:
   - In multi-hour Humanize flows (`ralph_loop` / custom `.py` flows), encode a
     hard internal breaker: **stop or pivot after 3–5 consecutive iterations
     with unchanged `HEAD` or zero measurable progress** to avoid burning wall
     clock on idle churn.

---

## 3. The Constraint-Pivot Playbook (Field-Proven Patterns)

When a model hits the ceiling of its current contract, the biggest next win
almost always requires **owner approval to change one axis of the contract**.
Never silently relax a gate — instead, propose one of three proven pivots:

### Pattern A: Default Bit-Exact + Opt-In Acceleration + Human Review Pack
*Proven in MiniMax-H3 Stage 1 → Stage 2 → Stage 3 (M5 Ultra).*
- **When to use**: Strict bit-exact (Layer E) exhausted I/O/scheduling wins, and
  automated numeric MSE/L2 rules falsely reject visually/perceptually
  indistinguishable wins (e.g. BF16/INT8 VAE, adaptive step caching, sparse
  attention).
- **Contract design**:
  1. Keep default invocation (no flags) **100% bit-exact** with zero regression.
  2. Put every approximate acceleration behind an explicit opt-in flag / preset.
  3. Automated coarse guardrails must pass before disturbing the human:
     default-path bit-exact + Layer S sanity (footprint/swap/exit 0) +
     self-determinism across paired runs + real speedup beyond `-noise` +
     collapse floor (e.g. bit-exact audio PCM, worst-frame PSNR ≥ 30 dB).
  4. Automatically generate a `review-pack/` (`baseline.mp4`, `candidate.mp4`,
     side-by-side first/mid/last/worst frame PNGs, `REVIEW-SUMMARY.md`).
  5. Candidate pauses at `PENDING_HUMAN_REVIEW`; only signed owner approval
     upgrades it to `ADMITTED_OPTIN`.

### Pattern B: Algorithmic Work Reduction (New Stage Continuation)
*Proven in Inkling-2 Stage 1 (MTP-off, −14.6%) → Stage 2–4 (exact MTP-on, −56.6%).*
- **When to use**: Single-step execution is already near host-encode or
  attainable roofline (`>80–88%`), so cutting per-step kernel time hits
  diminishing returns.
- **Contract design**: Keep the **exact same baseline and token-identical
  greedy acceptance**, and open a continuation stage (`cli continue`) to add a
  work-reducing mechanism (MTP / speculative decoding, prompt priming,
  cross-step TeaCache/TaylorSeer, offline weight/table preparation).

### Pattern C: Precision Relaxation with Calibrated Quality Gate
*Proven in Qwen3-4B SM100 selective FP8 & `docs/QUALITY-EVAL.md`.*
- **When to use**: Decode or prefill is memory/compute-bound in strict BF16
  (`constraint_tax_pct ≥ 30%`) and hardware has native FP8/INT8 tensor units.
- **Contract design**: Scope quantization by role/batch (e.g. large-M GEMMs or
  non-anchor video blocks while protecting audio/text/router/lm_head in BF16),
  and pair with a calibrated Δppl ≤ 1.0% + deterministic accuracy gate +
  two-board reporting (never cross-claim FP8 vs BF16 peer numbers).

### Pattern D: Post-Migration Serving-Engine Continuation
*Proven in Inkling-2 Stage 4 (88.4% attainable roofline in minimal harness) → APXinf serving optimization on M5 Ultra.*
- **When to use**: Minimal-substrate single-turn optimization is saturated
  (`attainable_pct >= 85%`), yet real production serving introduces new axes
  invisible to the minimal harness (multi-turn prefix-cache state integrity,
  128K–320K memory cliffs on windowed/SWA layers, long-context KV bandwidth
  slopes, non-greedy speculative sampling, or ragged continuous batching).
- **Contract design**: Close the minimal-substrate stage cleanly rather than
  bloating the harness to emulate a server. Port the qualified candidate into
  the target serving engine via `enginetailor2apxinf`, run the **5-Axis
  Serving-Reality Audit** (`enginetailor-serving-opt`), and continue bounded
  optimization directly in the serving engine under strict Default-Lossless vs
  Opt-In lanes.

---

## 4. Presenting Recommendations to the Human Owner

Whenever you ask the human to decide **Continue vs Pivot vs Stop**, never dump
raw logs. Deliver one page following `references/pivot-proposal-template.md`:
1. Exact verified tip progression vs baseline and Peer Anchor.
2. `campaign advise` output (verdict, budget used, sliding-window ROI, 4-bucket
   Headroom Ledger).
3. Explicit **Option A (Stop & Deliver)** vs **Option B (Pivot / Continue)**
   with expected speedup range, estimated GPU-hours, and exact contract change.

---

## Never

- Never let a campaign idle to wall-clock expiry once `advise` says `STOP` and
  exact-tip qualification is done.
- Never claim diminishing returns or hardware saturation without checking
  `attainable_pct`, `unattributed_pct`, and `constraint_tax_pct`.
- Never relax a gate, precision rule, or bit-exact default without explicit
  signed owner authorization in a new stage or opt-in contract.
