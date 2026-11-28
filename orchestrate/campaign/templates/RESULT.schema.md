# RESULT.md contract (what the campaign supervisor collects)

Every worker writes `RESULT.md` at the top of its worktree. The supervisor's
`collect.py` parses a small **front-matter block** and, for any missing field,
falls back to scanning the markdown body (e.g. `GATE PASS`, `VERDICT: WIN`). To
be collected cleanly, lead your `RESULT.md` with this block.

## Front-matter (leading `---` fenced `key: value` block)

```
---
slug: qwen3-4b-sm100-example
verdict: WIN | ENABLE | STOP | FAIL       # required
gate: PASS | FAIL | n/a                    # required (WIN/ENABLE need PASS)
default_on: true | false                   # did you change the tip default path?
win_bar_met: true | false                  # WIN only
strategic_merge: true | false              # ENABLE only (durable substrate?)
regressions: none                          # or a short description
metric_name: pp8k_ms                       # the one headline metric (optional)
metric_before: 52.95
metric_after: 51.40
metric_direction: lower                    # lower | higher
sla_target:                                # optional numeric absolute SLA
cell: 2                                     # campaign cell 1|2|3|4 (METRIC-CONTRACT §2)
metric_level: L1                            # L1|L2|L3 ladder rung this RESULT reports
gate_stage1: 126/128                        # teacher-forced top-1 count (the razor)
gate_module: enginetailor.models.qwen3.gate                      # model-specific acceptance authority
precision: bf16                             # bf16 | fp8
fp8_baseline_attr:                          # required for precision=fp8 dual gate
recipe_outcomes: recipe-a=HELD;recipe-b=DID_NOT_HOLD
direction_id: native-gqa-attention
direction_outcome: TESTED_WIN | TESTED_STOP | TESTED_FAIL | PARKED | BLOCKED
direction_reason_code: MEASURED_WIN | MEASURED_STOP | CORRECTNESS_FAIL | IMPLEMENTATION_BLOCKED
direction_reason: consume native KV heads did/did not clear the measured ceiling
direction_evidence: RESULT.md,runs/qwen-example/paired-ab.json
direction_reopen_trigger:                 # required for PARKED/BLOCKED
summary: one-line what-happened
---
```

## Field semantics (drive the §3b auto-merge policy)

| Field | Merge effect |
|---|---|
| `verdict: WIN` + `default_on: true` + recomputed bar + L2/L3 + `regressions: none` | **merge to main** |
| `verdict: ENABLE` + `gate: PASS` + `strategic_merge: true` + `regressions: none` | **merge** a task-qualified stable positive gain below the optional major-WIN bar, or durable strategic substrate |
| `verdict: STOP` | archive only; tip defaults unchanged |
| `verdict: FAIL` or `gate: FAIL` | no merge; archive |
| `regressions:` non-empty (not `none`/`no`/`n/a`/`-`) | WIN → **escalate**; ENABLE → archive |

Notes:

- Booleans accept `true/false/yes/no/1/0/on/off`.
- `metric_direction` defaults to `lower`; use `higher` for throughput. The
  supervisor recomputes the relative gain against the campaign's
  `min_e2e_gain` only for `WIN`. An absolute WIN bar must provide numeric
  `sla_target`. A stable-gain `ENABLE` follows the TASK's prospective
  pairing/noise/directional rule, retains the raw samples, and is not blocked
  by the optional major-WIN materiality threshold.
- A default-ON WIN requires `metric_level: L2` or `L3`; L1 alone is not merge evidence.
- `cell`, `metric_level`, `gate_stage1` are provenance for the e2e ladder
  (`docs/METRIC-CONTRACT.md`): which cell's pinned metric, which rung (L1/L2/L3),
  and the fp8 razor count. They do not change the merge policy but let the board
  refresh and audit trail line up with `runs/tip-board/<ts>/`.
- `gate_module` selects the model-specific gate. `precision: fp8` requires
  `fp8_baseline_attr`; independent verify runs the precision-matched dual gate.
- `regressions` counts as "has regression" unless it is empty or one of
  `none` / `no` / `n/a` / `-`.
- For direction policy v1, the five non-empty direction fields are enforced by
  worker handoff and the supervisor. Evidence paths must exist in the worktree;
  after independent verification/archive the supervisor records repository
  `runs/<slug>/...` paths in the campaign manifest.
- If you omit the front-matter entirely, `collect.py` still infers `verdict`
  from a `VERDICT: X` line and `gate` from a `GATE PASS` / `GATE FAIL` string —
  but you lose the merge-policy fields (`default_on`, `win_bar_met`,
  `strategic_merge`), so a WIN without them collects as evidence-insufficient
  and is archived, not merged. **Always write the block.**

## Body (free markdown, after the block)

1. **Evidence** — top kernels / wall share you measured (the bottleneck).
2. **Hypothesis** — the falsifiable claim (1–2 levers).
3. **Paired A/B** — same-session before/after, warm graphs, for any latency
   claim.
4. **Variants** — each kept with a `VERDICT` docstring (WIN/ENABLE/STOP).
5. **Vendor edits** — if you patched DeepGEMM/FlashInfer/etc., the exact
   package + commit/hash.
6. **Recipe findings** — the concrete recommendation each TASK-declared recipe
   changed; front matter classifies each exactly once as `HELD`,
   `DID_NOT_HOLD`, or `NOT_APPLICABLE`.
7. **Direction conclusion** — what was falsified or established, the reason
   code, evidence, and a concrete reopen trigger for PARKED/BLOCKED.

Finish with `TASK-DONE <slug>` as the exact final non-empty line. The marker
slug must match this report's front-matter `slug`; strict v1 task contracts
require both. The supervisor also rejects a `RESULT.md` whose content is
unchanged from the dispatch base.
