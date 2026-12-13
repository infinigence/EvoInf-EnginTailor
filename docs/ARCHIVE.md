# Research archive and new evidence

The pre-migration research snapshot is stored separately from the public
working tree under snapshot ID `20261002-c8a3a62` in the owner's research archive.
It contains the complete original source tar, a recoverable Git bundle,
an extracted copy, per-file SHA-256 inventory and the list of records removed
from the public tree. Source commit:
`c8a3a62f2a999985ff7eb1c54710666f1190fad6`.

Experiment runs, campaign state, task contracts, target intake records and
historical measurement boards retain their original bytes there. Previous
plans, receipts and native assets are not qualifications of the renamed source.
That cleanup changed the checkout, not previously published commits; the
[2026-10-14 rewrite](#history-rewrite-2026-10-14) removed records from history.

New experiments follow the [target lifecycle](TARGET-LIFECYCLE.md): archive
every terminal task under `runs/`, retain campaign decisions and intake hashes,
and promote target source only after independent final qualification.
The archive separation does not waive these requirements. Recipe references
to previous runs resolve in the separately preserved snapshot, while their
current source examples use the canonical namespace.

## What Git keeps

Keep one-off drivers, probes, plots and their dedicated checks in a local
`experiments/<slug>/` directory. Preserve the source and evidence needed to
replay a run before cleanup. Archive the conclusion in `runs/<slug>/RESULT.md`;
promote a tool to `scripts/` only when a maintained workflow needs it.

For the historical Clef experiments, the retired draft task, and the prefill,
Pi05 GeGLU and MLX probes, use the last complete
[research snapshot](https://github.com/qhy991/EngineTailor/tree/26a9f6b1b8b4db3392460f5ed616a40695ced1b1).
To inspect the old scripts alongside their original tests without changing
your current checkout, use `git worktree add --detach ../enginetailor-research 26a9f6b1`.

Git keeps what a rerun cannot give back: source, tests, authored task inputs
and written conclusions. A file that rerunning the task regenerates is a
record. Records stay on the host that produced them and never go to GitHub or
`main`, on any branch.

| Path | Tracked | Stays local |
|---|---|---|
| `experiments/<slug>/` | — | one-off code, tests and generated outputs |
| `runs/<slug>/` | `RESULT.md`, `META.md` | TASK copy, contract, diff, commit list, `evidence/`, logs |
| `runs/` | `README.md`, `INDEX.md` | — |
| `campaigns/<name>/` | `OBJECTIVE.md`, `RESULT.md`, `archive-retention/*.json`, pinned inputs | state, events, plans, manager files, evaluations, receipts, logs |
| `campaigns/templates/` | all | — |
| `reports/<name>/` | top-level `*.md` | data, traces, nested files |
| `docs/research/<name>/` | top-level `*.md` | patches, manifests, receipts, nested files |
| `docs/storage-cleanup/` | — | everything |
| task branches | source, tests, `TASK.md`, `RESULT.md`, reusable notes | `evidence/`, round notes, receipts, logs, copied skills |

A frozen input that a target's gates, launchers or target spec read (reference
oracles, semantic reference outputs, optimization intakes) belongs in
`targets/<target-id>/`, not in a campaign directory. A few older campaigns
still own such files; each is listed by name in `.gitignore` as a pinned input
until it moves to its target. Measured outputs such as calibration receipts
and generated corpora are never pinned.

On `main`, `.gitignore` encodes the table and
`tests/test_experiment_records_untracked.py` fails when a record is tracked;
a task repository carries the last row in its own `.gitignore`.
`orchestrate/archive.sh` still copies the whole run into `runs/<slug>/`;
`git add runs/<slug>` then stages only the conclusion. A conclusion cites its
evidence by path and SHA-256; those links resolve in the local run archive or
the snapshot bundle, not on GitHub. Raw objects that must outlive the archiving host
go to external storage with a URI, SHA-256 and byte-size manifest
([retention specs](TARGET-LIFECYCLE.md)).

Some campaign commands check controller authority against bytes committed on
`main`: calibration receipts, gain-review ledgers, continuation specs,
bootstrap receipts and prior qualification evidence. For campaigns archived
before 2026-10-14 those bytes now exist only in the snapshot below, so these
commands fail closed on them, and their boundary tests skip where the records
are absent. The commands have not yet been adapted to keep that authority
outside Git.

## History rewrite 2026-10-14

Every branch was rewritten with `git filter-repo` to drop the records above
from all history (2.85 GB of tracked files; the packed repository went from
415 MB to 15 MB). Commit IDs changed. SHAs cited in `RESULT.md`, `META.md`,
Historical experiment notes, recipes, comments and target manifests refer to the previous
history; `history/20261014-commit-map.txt`
maps each previous commit to its rewritten commit. A commit that changed only
records was dropped and maps to the rewritten commit with the identical
retained tree.

The MiniCPM requalification, performance-gain and continuation-repair flows
that pinned old commits were removed afterwards; MiniCPM and Qwen3-ASR frozen
inputs moved to their targets with unchanged bytes. The text-agent corpus
`SEED` still names a previous commit, so that flow fails closed until it is
re-pinned. The previous repository, all branches included, is
preserved as a Git bundle under snapshot ID `20261014-0ed9f5e` in the owner's
research archive.

Model-task branches were then consolidated to one per (model, hardware);
`history/20261014-branch-map.txt` maps
each previous branch name to its current branch.
