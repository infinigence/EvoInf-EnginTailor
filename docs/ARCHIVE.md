# Local experiment records

This page states the retention policy. It is not the archive. The reports, run
ledgers, research branches and manifests that other pages name as archived
records are kept locally and are not distributed with the repository; the
[evidence boundary](../PAPER.md#evidence-boundary) in `PAPER.md` records what
does ship.

## What Git keeps

Keep the qualified model engines, kernels, reproducible target configurations,
trusted judges, tests, portable task templates and reusable recipes on `main`.
Keep concise benchmark summaries with the model and workload they describe.
Do not publish trial-by-trial reports, rejected implementations or raw outputs.

A few targets read frozen inputs at their original `campaigns/` paths. These
are legacy exceptions in `.gitignore`, not permission to add files beside them.
Do not add new exceptions. Migrate an existing input only with its reader and
replay check. Keep any existing qualification evidence required by the
continuation verifier until a replacement verifier proves the same binding.
Review `base-manifest.paths` and `base-manifest.metal` when changing a starter workspace.

## What stays local

- New `campaigns/<name>/` directories hold the objective copy, plan, events, state and receipts.
- `runs/<slug>/` holds the worker report, metadata, binary-capable patch and evidence.
- Keep ad hoc code in `experiments/` and analysis in `reports/`. Do not force-add
  ignored paths, publish task branches, or include local archives in release bundles.

The supervisor checks the candidate commit in `META.md` and records digests of
`META.md`, `RESULT.md`, `TASK.md`, `.task-contract.json` and `diff.patch` in campaign state. Safe cleanup rechecks
them before removing a worker. Missing or changed evidence blocks cleanup.
External retention still requires the originals. Back up both `campaigns/` and
`runs/` privately before deleting a checkout or running `git clean -x`.

Distill an observation into a recipe only when you can state its mechanism,
preconditions and verification method. Do not copy raw prompts, logs or reports.
Removing a file from a release does not erase previously published Git history.
