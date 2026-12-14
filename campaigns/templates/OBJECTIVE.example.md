# OBJECTIVE — example campaign (Qwen3-4B / 1×SM100)

Copy this file when starting a campaign. Replace brackets. Manager Claude must
treat this as the **only** human goal; all sequencing comes from
`docs/OPTIMIZATION-FLOOR-checklist.md`.

---

## Target

| Field | Value |
|---|---|
| Model | Qwen3-4B (`ENGINETAILOR_MODEL_DIR=/data/models/Qwen3-4B`) |
| Hardware | 1× NVIDIA SM100 |
| Engine | EngineTailor (EngineTailor) |
| Env | `conda activate sglang` |
| External anchor | SGLang (same box, same day) |

## Goal (one sentence)

[Example] Close remaining **B=1 BF16 PP@4k/8k** gap vs SGLang while keeping
gate PASS and not regressing TG or batched FP8 tip cells.

## Success metrics (must be measurable)

1. Primary: PP@4k / PP@8k BF16 — enginetailor ≤ SGLang × 1.01 (same-session A/B)
2. Guardrails: TG@4k/8k BF16 not worse than tip −1%; gate stage-1 ≥98%
3. Do **not** claim wins on identical-prompt batched decode

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 2 |
| max_tasks | 20 |
| max_wall_hours | 48 |
| auto_merge | **true** (default) |
| min_e2e_gain to count as **WIN** progress | 5% **or** ≥1 ms absolute on primary metric |
| ENABLE merges | allowed when gate-safe, no tip regression, durable next-step stated |
| max_consecutive STOP without reopen | 3 → campaign `done` (no human approve) |

## Floor starting phase

Read `docs/OPTIMIZATION-FLOOR-checklist.md`. For a **fresh** model: start Phase 0.  
For **continuing Qwen3-4B tip** (path/graph/batched/FP8 already done): start at
**Phase 6 saturation audit**, then only reopen a cell with measured headroom.

Current tip board (if continuing): `docs/TIP-SCOREBOARD-qwen3-4b-sm100.md`.

## Merge & optimization surface (mandatory for Manager/workers)

- **Auto-merge** after independent verify: human is not in the merge path.
- **WIN**: measured e2e gain → merge default-on tip changes.
- **ENABLE**: no immediate ms gain OK if it is a durable direction (fusion wiring,
  landing pads, vendor hooks) with gate PASS and no tip regression — prefer
  kill-switch default-OFF when payoff is deferred; always queue a follow-up TASK.
- **Vendor source edits allowed:** DeepGEMM, FlashInfer, sgl-kernel, Triton, etc.
  may be patched/vendored/deepened when APIs leave headroom — under `vendor/`
  or a documented editable pin (**not** stock `site-packages`). Pin version +
  hash in RESULT. Upstream PR optional. Oracle/gate judges remain untouchable.
- **Env pin (Phase 0):** run `python scripts/probe_vendor_env.py --require` once
  per campaign / box; do not let workers `pip install` tip packages.

## Explicit out of scope

- Editing oracle / gate judges / acceptance semantics
- Re-litigating CLOSED recipes in `recipes/INDEX.md` unless preconditions flip
- Marketing quality claims without quality-eval protocol
- Waiting on human to approve routine merge or routine campaign stop

## Human escalate when

- Merge conflict / post-merge smoke revert / guard storms / GPU lock deadlock
- Budget exhausted (read the summary; no click required to stop)

## Attachments for manager

- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md` (mandatory)
- Vendor tiers: `docs/library-source-fusion.md`
- Vendor probe: `python scripts/probe_vendor_env.py --require --out runs/<slug>/vendor-env.md`
- Recipes: `recipes/INDEX.md`
- Prior work: `recipes/INDEX.md` and any relevant local archives
- Campaigns: `CAMPAIGNS.md` / `BACKLOG.md`
- Orchestrator TASK (policy source): `tasks/enginetailor-campaign-orchestrator.md` §3b–3c
