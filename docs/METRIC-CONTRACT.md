# Metric & accuracy contract — Qwen3-4B / SM100 (and template for new cells)

**Purpose:** one page so workers never invent “what to bench” or silently
weaken correctness. Complements `docs/OPTIMIZATION-FLOOR-checklist.md` and
`docs/TIP-SCOREBOARD-qwen3-4b-sm100.md`.

---

## 1. Performance: L0–L3 (mandatory ladder)

| Level | When | What to run | Pass rule for a latency claim |
|---|---|---|---|
| **L0** | After every edit; before any claim | `python -m enginetailor.smoke`; accept path: `python -m enginetailor.models.qwen3.gate` (+ neg-control) | Gate PASS |
| **L1 Primary** | Every WIN / ENABLE-with-perf / STOP-on-metric | **Only the campaign cell’s pinned metric** (see §2) | Same-session A/B vs tip; WIN bar in TASK |
| **L2 Guardrails** | Before **default-ON merge** to tip | Adjacent invariants (see §2) | No regression beyond noise (§3) |
| **L3 Full board** | Phase switch, every N merges, or “we lead everywhere” claim | B=1 PP/TG@4k/8k × bf16/fp8 + B16/64×{128,512} prefill × bf16/fp8 ± same-day SGLang | Record to tip scoreboard / `runs/` |

**Hard rule:** op microbench / nsys alone never accepts a WIN.  
**Hard rule:** do **not** run L3 on every candidate — that starves the loop.

The full repository provides `scripts/tip_board.sh` and its guide in
`scripts/tip_board.md`. Cells 3 and 4 require local batched runners from
`scratch/`. L3 needs both. The starter profiles omit this Qwen3 tooling.

```bash
# L1 / L2 — the runner drives the canonical benches per cell (§2)
scripts/tip_board.sh --level L1 --cell 2 --dtype fp8        # PP@4k+8k fp8
scripts/tip_board.sh --level L2 --cell 3 --dtype fp8 --gate # primary + guardrails + gate

# ...or the underlying benches directly
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.bench_pp_tg --arch qwen3 \
  --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2
python scratch/bench_batched_prefill.py --batch 16 --prefill-len 512 \
  --repeats 5 --warmup 2 --prefill-gemm fp8

# L3 full board (owner cadence / phase switch)
scripts/tip_board.sh --level L3 [--vs-sglang]
```

---

## 2. Cell → primary + guardrails (Qwen3-4B / SM100)

| Cell | Primary (L1) | Guardrails (L2) on default-ON merge |
|---|---|---|
| 1 decode B=1 | TG@4k **and** TG@8k bf16 | Gate; PP@4k smoke optional |
| 2 prefill B=1 | PP@4k **and** PP@8k (dtype in TASK) | TG@4k within noise; gate on that dtype path |
| 3 batched prefill | **B16×512** wall (dtype in TASK) | Optional board B16/64×128/512 is L3, not L1; B=1 PP@4k not worse than noise if shared kernels |
| 4 batched decode | Distinct B16 (and B64 if claimed) | Gate distinct stages; **never** identical-row vs SGLang |

Noise default: **≤0.5% or ≤0.3 ms** on guardrail metric unless TASK overrides.

---

## 3. Accuracy: is 98% “too high”?

### Verdict

**Do not lower the global teacher-forced bar below 98%.**  
What feels “too strict” is usually the **fp8 B=1 stage-1 razor** (tip sits at
126–127/128 ≈ 98.4–99.2%, so a 3-token flip → 124/128 = 96.9% FAIL), not the
98% number itself.

### History that forbids going back

- Free-running **bit-exact** falsely rejected faithful FlashInfer RMSNorm
  (baseline scored ~14%). Top-1 ≥98% was the fix (`EXPERIMENT` ablation C).
- 98% is already a **quality proxy**, not IEEE equality.

### What to do instead of lowering 98%

| Situation | Policy |
|---|---|
| bf16 path | Keep ≥98% vs eager oracle (all gate stages) |
| fp8 default-ON tip change | Prefer **tip-relative**: candidate stage-1 ≥ tip stage-1 − 0 tokens on same prompts, **and** still ≥98%; plus existing `--fp8-baseline-attr=` dual gate when comparing two fp8 impls |
| Faithful fuse with real ms but razor FAIL | **ENABLE**: env-gated default-OFF, gate PASS on bf16 and/or kill-switch path; do not claim fp8 tip WIN |
| Want semantic comfort | Add quality-eval / ppl protocol (separate TASK) — do **not** substitute for gate |

Lowering to 95% would green-light multi-token teacher-forced drift on the
acceptance authority and undo the campaign’s numeric discipline.

### Tip-relative diagnostic (executable, does NOT replace the gate)

For an fp8 default-ON candidate the ≥98% bar is a **razor** (tip 126-127/128).
Run the diagnostic to see whether the candidate lost tokens *relative to tip* —
in addition to, never instead of, the gate:

```bash
# candidate stage-1 vs the 98% bar (same eager-oracle authority as gate stage 1)
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.tip_agree
# side-by-side vs tip (tip = clean-env subprocess with the flag unset)
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.tip_agree --vs-tip --unset ENGINETAILOR_PREFILL_GEMM
```

Recommend default-ON only when **both** hold: `candidate_stage1 ≥ tip_stage1`
(delta ≥ 0 tokens) **and** `candidate ≥ 98%`. `enginetailor.models.qwen3.tip_agree` reuses
`reference_trajectory` + `graph_teacher_forced` (gate stage 1), prints numbers,
and exits 0 — it never edits `AGREE_THRESHOLD` and never accepts a win. The
acceptance authority is always `python -m enginetailor.models.qwen3.gate` → GATE PASS.

### Why B32/B34-class fusions stay ENABLE/OFF under the razor

Faithful ≤1-ULP fusions (e.g. the B=1 QK fuse, B32/B34) can PASS bf16 yet flip
2-3 fp8 stage-1 tokens → 96.9% FAIL, with **no real ms** on the tip board. Per
recipe `fp8-b1-stage1-razor-rejects-faithful-fusion` and floor rule **G9**, such
a fuse ships **ENABLE** (env-gated default-OFF, gate PASS on bf16 / kill-switch
path) rather than a claimed fp8 tip WIN. Do not lower the bar to absorb the flip;
keep the variant with its VERDICT docstring so it re-scores if the razor margin
widens (G5).

---

## 4. RESULT fields (machine-readable)

Every performance TASK RESULT front-matter should include:

```yaml
verdict: WIN|ENABLE|STOP|FAIL
cell: 1|2|3|4
metric_level: L1|L2|L3
primary_metric: e.g. pp8k_fp8_ms
metric_before: ...
metric_after: ...
guardrails: { tg4k_ms: {before, after} }   # required if default_on
default_on: true|false
gate: PASS|FAIL
gate_stage1: 126/128
```

---

## 5. Owner notes

- L3 cadence: after ENABLE landing pads are consumed, or weekly tip refresh.
- SGLang anchors: same box, same day for any external-SLA claim.
- Distinct prompts for any batched decode comparison (G4).
