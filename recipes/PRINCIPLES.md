# recipes/ — authoring principles (post metal-library convergence)

This file is the normative contract for `recipes/`. It replaces the role
formerly played by `metal-library/catalog.json` and `docs/METAL-REUSE.md`.
Read `SCHEMA.md` for the file format and `INDEX.md` for the registry.

## What a recipe is

One recipe records one transferable optimization lesson, stated as a
mechanism with its measurement boundaries. It answers three questions for the
next worker on a new target:

1. **Does this apply to me?** (`op`, `bottleneck`, `hardware`, `regime`,
   `preconditions`, body MECHANISM)
2. **What do I actually do?** (body steps, and `code:` — a pointer to a
   maintained implementation when one exists)
3. **How will I know it worked, and how does it fail?** (`verdict`, `effect`,
   `evidence`, `failure-modes`)

A recipe is **advisory memory**: it steers candidate selection, never
acceptance. The gate remains the sole acceptance authority. A recipe is a
hypothesis to re-verify per target, not a fact to trust.

## When to write a recipe

Write one when a run produced a **generalizable lesson** — a mechanism that
predicts where the result will and will not repeat. This includes wins and
mechanistic rejects. "Faster op-level but not graph-capturable" saves the
next worker more time than most wins.

Do **not** write a recipe when:

- the outcome was routine (a number with no mechanism). It stays in
  `runs/<slug>/RESULT.md`.
- the only content is "this code exists". Existence is not a lesson. If a
  kept implementation has no measured lesson yet, list it in `code:` on the
  nearest thematic recipe, or leave it discoverable through the source tree.
- the lesson duplicates an existing recipe. Append to that recipe's
  `transfer:` line instead (`<hw>/<model> <date> HELD|FAILED-TO-HOLD (<why>)`).

## The `code:` field (replaces the metal-library catalogue)

`code:` is an **optional pointer** to a maintained implementation the reader
can call, adapt, or read as reference. It is not a snapshot and not a
correctness verdict.

```
code: enginetailor/models/d3lite/kernels.py:half_split_rope; enginetailor/models/d3lite/native/rope_half_split.metal
```

- Format: `path[:symbol1,symbol2]` entries separated by `;`. Omit symbols
  when the whole file is the unit.
- Paths are **main-branch paths** relative to the repo root. Code lives in
  `enginetailor/models/<model>/`; recipes never inline a copy.
- Reuse readiness is conveyed by `verdict` + `effect` + body, not by a
  separate level. A `WIN` recipe with `code:` means "measured here,
  implementation maintained there". A `CONDITIONAL` recipe with `code:`
  means "implementation exists, the conditions decide".
- If the source moves or is deleted, update the recipe in the same commit.
  A dangling `code:` pointer is structural drift.

Use `code:` when at least one of these holds:

- a maintained implementation exists in `enginetailor/models/*` and the
  recipe's mechanism names it (e.g. the fused kernel, the compiled-frame
  runner, the MPP GEMM).
- the lesson is "reuse this exact thing" rather than "avoid this shape".

Omit `code:` when the lesson is method-only (profiling, acceptance,
scheduling) and no single implementation embodies it.

## Relationship to the rest of the memory set

| memory | role | writes |
|---|---|---|
| `runs/<slug>/RESULT.md` | outcome, measurements and cost | worker reports; supervisor archives and indexes |
| `recipes/` | transferable lessons (this file) | worker drafts, manager curates |
| `code:` inside a recipe | pointer to maintained source | same commit as the recipe edit |
| `ops/*.py` kept variants | historical runnable attempts, superseded by `code:` on recipes | rarely; kept for replay |

`metal-library/` is gone. Do not reintroduce a separate implementation
catalog. If you find yourself wanting one, write a recipe with a `code:`
pointer instead.

## Lifecycle (unchanged from SCHEMA.md)

1. **Worker (draft):** on completion, for each candidate with a generalizable
   lesson, write `recipes/<id>.md` on your branch. Consult first: grep
   `recipes/INDEX.md` by op/bottleneck; cite consulted ids in RESULT.md and
   say whether each held.
2. **Orchestrator (curate):** accept, generalize, or reject the draft. When a
   run re-verifies an existing recipe on a new target, append to its
   `transfer:` line. Harvest drafts from rejected branches via the run
   archive. Confirm every new Apple-backend source file on main is either
   covered by some recipe's `code:` or explicitly excluded in
   `base-manifest.exclude` — this is what the publish-time gate now checks.
3. **Never deleted:** a recipe falsified on a new target gets its transfer
   line annotated and, if the mechanism was wrong, verdict flipped to ANTI
   with `supersedes:` history.

## INDEX.md

One line per recipe. Order newest-first within each verdict group, keep the
existing columns. If `code:` is present, prefix the hook with `[impl]` so a
manager can scan which lessons carry a maintained implementation.
