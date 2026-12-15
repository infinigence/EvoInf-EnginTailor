# recipes/ — the transferable-lesson knowledge base

The repo's third memory, completing the set:

| memory | keyed by | answers |
|---|---|---|
| Local `runs/<slug>/RESULT.md` | run slug | *what happened, when, at what cost* |
| kept variants (`ops/*.py`) | op | *the attempt itself, still runnable* |
| **`recipes/`** | **op-class × bottleneck × hardware** | ***does this lesson transfer to my new target?*** |

A recipe exists only when a run produced a **generalizable** lesson — a
mechanism that predicts where the result will and won't repeat. Routine
outcomes stay in the run archive. Rejects with a mechanism are first-class
recipes (verdict ANTI): "faster op-level but not graph-capturable" saves the
next worker more time than most wins.

Recipes are **advisory memory**: they steer candidate selection, never
acceptance. The gate remains the sole acceptance authority; a recipe is a
hypothesis to re-verify on each new target, not a fact to trust.

## Human review

Use the read-only browser when reviewing more than one recipe:

```bash
python3 -m enginetailor.recipe_browser
```

It opens `http://127.0.0.1:8766/` and provides full-text search, verdict/op/
bottleneck filters, readable transfer-contract fields, rendered mechanism and
procedure text, repository evidence links, current recipe diffs, and findings
for schema or `INDEX.md` drift. It has no write endpoint and does not classify
campaign memory. Use `Ctrl+C` to stop it; pass `--no-open` on a remote host.

For automation or a quick audit without starting a server:

```bash
python3 -m enginetailor.recipe_browser --check
python3 -m enginetailor.recipe_browser --json
```

`--check` exits non-zero on structural errors. Warnings, such as index metadata
that differs from recipe frontmatter, remain visible without preventing review.

## File format

One file per recipe: `recipes/<id>.md`. Flat `key: value` frontmatter between
`---` markers (no YAML nesting — parseable with stdlib, enforced by smoke),
then free-text body: the MECHANISM (why it works/fails), the steps, the
gotchas.

Required keys (smoke fails structurally if missing):

```
---
id:          <slug, must equal the filename stem>
op:          <op-class — see vocabulary>
technique:   <move class — see vocabulary>
bottleneck:  <what it attacks — see vocabulary>
hardware:    <where measured, arch first: sm_100 (SM100), ...>
regime:      <decode|prefill|both, batch class, context class if relevant>
verdict:     WIN | ANTI | CONDITIONAL
effect:      <measured before -> after, with units and scope>
evidence:    <gate verdict, scope and public reproduction command or explicit private evidence limit>
source:      <public implementation, reviewed reference or sanitized target and workload>
date:        <YYYY-MM-DD of the deciding run>
---
```

Optional keys: `preconditions:` (comma-separated — what must hold for the
recipe to apply; REQUIRED in spirit for CONDITIONAL/ANTI), `model-scope:`
(any | dense-transformer | gqa | moe | ...), `transfer:` (comma-separated
re-verification events: `sm_103/Qwen3-4B 2026-07-12 HELD (1.56x)`),
`failure-modes:`, `supersedes:`.

## Phase and fusion transfer conditions

For a transferable specialization or fusion lesson, use `regime` to identify
the measured phase and batch/query/KV shape range. Use `preconditions` and the
body for the selected backend, producer/consumer boundary, state/layout contract
and any shape-based selection rule. Use `both` only with evidence for both phases.

Explain which work disappeared and which resource or synchronization costs
increased. Distinguish local/phase measurements from full-workload and independent
acceptance results in `effect` and `evidence`; include handoff costs and applicable
TTFT/TPOT guardrails. Missing attribution remains unknown. An inconclusive timing
result alone is not an ANTI mechanism. When evidence establishes a reusable
lesson, state the conditions under which it transfers or should be revisited.
These are content requirements within the existing schema, not new frontmatter
keys or a requirement to rewrite historical recipes.

## Vocabularies (open — extend, don't force-fit)

- **op:** rmsnorm | attention.decode | attention.prefill | gemm.projection |
  rope | sampling | kv-cache | e2e.pipeline | moe.router (future) | ...
- **technique:** kernel-substitution | op-fusion | weight-fusion |
  layout-change | graph-capture | scheduling | host-sync-elimination | ...
- **bottleneck:** launch-bound | memory-bandwidth | compute-bound |
  host-sync | dispatch-fallback | capture-incompatibility |
  numerics-acceptance | ...

## Lifecycle (who writes what)

For new or revised public recipes, explain the mechanism, applicability,
cheapest falsifying observation and verification procedure without requiring
access to a private archive. Keep raw provenance with the local run. Do not
copy trial identifiers, private commit links, prompts or log paths into the
public summary. A failed transfer is useful evidence, not a reason to retain
the abandoned implementation. The recipe verdict never sets a runtime default.

1. **Worker (draft):** completion protocol — for each candidate with a
   generalizable lesson, write `recipes/<id>.md` on your branch (wins AND
   mechanistic rejects). Consult before you try: grep by op/bottleneck; cite
   consulted ids in RESULT.md and say whether each held.
2. **Orchestrator (curate):** at record time — accept, generalize the
   wording, or reject the draft ("not a lesson, just an outcome"). When a run
   **re-verifies an existing recipe on a new target**, append to its
   `transfer:` line instead of creating a duplicate — transfer evidence
   accumulating on one recipe is the multi-model payoff. Harvest recipes from
   rejected branches via the run archive.
3. **Never deleted:** a recipe falsified on a new target gets its transfer
   line annotated (`FAILED-TO-HOLD (<why>)`) and, if the mechanism was wrong,
   verdict flipped to ANTI with `supersedes:` history — same discipline as
   kept variants.

`INDEX.md` holds one line per recipe (id | op | bottleneck | verdict | one
hook) — update it in the same commit as the recipe.
