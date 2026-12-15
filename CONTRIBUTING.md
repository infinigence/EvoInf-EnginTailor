# Contributing

Open an issue before changing runtime, evaluator, oracle, target, or benchmark
code. State the target, the exact workload, the acceptance rule, and the
commands used for verification.

Start every campaign with `python -m enginetailor campaign start <name>` and let
the durable Manager/Worker control plane own dispatch and verification. Create
the campaign first with `python -m enginetailor campaign init --name <name>
--objective <path>`.

Do not modify a frozen oracle or gate to make a candidate pass. Performance
changes require correctness evidence and end-to-end measurements on the
declared target.

Keep one-off experiment code under `experiments/<slug>/`, outside `main`.
Archive results and reusable lessons as described in [the archive policy](docs/ARCHIVE.md).

Before opening a pull request:

```bash
python -m enginetailor.smoke
python -m pytest -q
```

Do not commit model weights, caches, raw traces, credentials, personal paths,
or private experiment data.

## Before pushing

Run `python3 scripts/check_publication.py --install` in each new clone. This
copies the reviewed checker into Git's local hooks directory, so checking out
an older branch cannot remove the guard. The installer refuses to overwrite
another hook. If you already use a hook manager, pass Git's pre-push input to
`python3 scripts/check_publication.py --pre-push` and propagate failures.
After a checker update, review the diff and replace the installed copy.

The hook checks the proposed tree, incoming commits, ref names and annotated
tags before transfer. New refs require a full history scan. Fix the offending
commit, not just the tip. CI repeats the check after receipt; it cannot retract
an upload. The guard detects known patterns, not every possible private value.

Keep every supported family on `main`. Add the implementation and its
`family.py` together; follow the [model source map](enginetailor/models/README.md)
for registration. Preserve reproducible inputs, not experiment directories.
Only explicitly pinned campaign files in `.gitignore` are allowed. Generate
the smaller `base` and `base-metal` trees from `main`, never the reverse.

