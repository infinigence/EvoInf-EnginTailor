# Contributing

For public development, open or reuse an approved issue before changing
runtime, evaluator, oracle, target, or benchmark code. For a private experiment,
record the same scope in its local brief. State the target, workload, acceptance
rule and verification commands. Do not publish a research brief as an issue.

Start every campaign with `python -m enginetailor campaign start <name>` and let
the durable Manager/Worker control plane own dispatch and verification. Create
the campaign first with `python -m enginetailor campaign init --name <name>
--objective <path>`.

Do not modify a frozen oracle or gate to make a candidate pass. Performance
changes require correctness evidence and end-to-end measurements on the
declared target.

Keep one-off experiment code under `experiments/<slug>/`, outside `main`.
Keep machine-local benchmark helpers in `scratch/`. Git ignores that directory
and the publication check rejects even force-added files there. Move reusable
code into a maintained module with tests before publishing it.
Archive results and reusable lessons as described in [the archive policy](docs/ARCHIVE.md).

Before opening a pull request:

```bash
python -m enginetailor.smoke
python -m pytest -q
```

Do not commit model weights, caches, raw traces, credentials, personal paths,
or private experiment data.

## Before pushing

1. Keep public write access out of experiment workspaces. Use a separate
   release clone based on reviewed public `main`. Transfer only reviewed
   changes, not the worker's parents, logs or intermediate commits. Use a
   clean `review/<topic>` branch for review. Squashing after upload is too late.
2. Compare the proposed files, modes and dependency pins with the qualified
   version. Re-run affected checks on any difference. For each retained variant,
   identify its caller, selection condition and test. Source deduplication is
   not a speedup. Report hardware, workload, metric and limits for performance
   claims; distinguish local checks from actual target qualification.
3. Confirm authorization for this remote, ref and scope **before** the first
   upload. Review the complete outgoing history, issue and PR text, release
   notes, logs and attachments. Never publish experiment refs or private notes.
   After upload, verify the remote commit and documented entry in a clean clone.

Run `python3 scripts/check_publication.py --install` in each new clone. This
copies the reviewed checker into Git's local hooks directory, so checking out
an older branch cannot remove the guard. The installer refuses to overwrite
another hook. If you already use a hook manager, pass Git's pre-push input to
`python3 scripts/check_publication.py --pre-push` and propagate failures.
After reviewing an update, run the installer again. It only replaces a copy
that matches a committed version of this checker. Review a divergent
or custom hook manually.

The hook checks the proposed tree, incoming commits, ref names and annotated
tags before transfer. New refs require a full history scan. Fix the offending
commit, not just the tip. CI repeats the check after receipt; it cannot retract
an upload. The guard detects known patterns, not every possible private value.
It applies to every push from this clone. Use a separate private workspace
for research. For `base` and `base-metal`, fetch `origin/main` or publish
the reviewed `main` in the same push. A `target/*` release requires the
parentless delivery tree, matching manifest, local hardware qualification
note and its original receipt. Do not push private notes or evidence.

Keep every supported family on `main`. Add the implementation and its
`family.py` together; follow the [model source map](enginetailor/models/README.md)
for registration. Preserve reproducible inputs, not experiment directories.
Do not expand the legacy `campaigns/` exceptions. Put new minimal, reviewed
fixtures beside their consuming target or test, with a test that reads them.
Generate the smaller `base` and `base-metal` trees from `main`, never the reverse.

