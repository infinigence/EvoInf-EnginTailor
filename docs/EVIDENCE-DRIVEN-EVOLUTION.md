# Evidence-driven recursive improvement

Issue: #35

Ralph gives each turn a fresh agent session. Repetition alone does not improve an
engine. Each turn must inherit a verified implementation, consume previous
measurements, and leave a concrete next action. Here, recursive improvement means
improving candidate code and search decisions from feedback. It does not mean
changing model weights or letting the agent weaken the judge.

## Keep three kinds of state separate

- The **original reference** fixes correctness, data, precision and cumulative
  performance comparisons. Optimization must not replace it.
- The **verified best** is the starting implementation for incremental trials.
  Only independent acceptance advances it. A locally fast candidate or current
  Git HEAD is not automatically the best.
- **Research memory** holds hypotheses, rejected attempts, mechanisms and known
  blockers. It guides selection but cannot grant acceptance.

A trusted judge derives its best commit from an unambiguous chain of
successful worker-plus-verifier receipts. Each receipt binds its parent baseline,
configuration and verification files. The next measurement compares against that
best while the numerical oracle remains the original frozen outputs. Failed and
final-only receipts do not advance the chain. There is no separately editable best
pointer that can get ahead of an unfinished write. A broken proof, competing
successors or a historical receipt without a baseline stops selection for review.
A changed configuration cannot silently reset the accepted history.

For packages using `tests/submit.py`, query `python tests/submit.py best` before
selecting a parent. Commit only permitted candidate sources. A failure leaves the
accepted parent intact. Preserve the rejected source and result before restoring
the accepted implementation. The agent cannot redefine success through a report.

## End every turn with a handoff

Use the installed controller's `orchestrate/round_progress.py` entry. The generated
hmz prompt includes its absolute path; the candidate checkout need not contain it.

```sh
python /path/to/controller/orchestrate/round_progress.py record \
  --workspace /path/to/package --round trial-04 --outcome experiment \
  --candidate enginetailor/models/qwen3/engine.py \
  --evidence runs/trial-04/result.json --parent-best FULL_COMMIT_SHA \
  --next-action 'Submit this preserved candidate to the trusted judge'
```

The command retains an immutable record under `runs/handoffs/`. Repeating the same
record is idempotent; changing an existing record is refused. File hashes bind the
candidate and evidence. Include the hypothesis, measured result and falsifier in
the referenced result file. `runs/LATEST.md` remains the short human-readable view,
not the authority for acceptance.

Use `experiment` for new measured evidence, `status` for a status-only audit, and
`blocked` with `--blocker` naming a stable condition such as `git-metadata-denied`.
Changing timestamps in a permission probe does not create a new condition. Three
consecutive instances of the same blocker, three status-only handoffs, or three
reuses of already-recorded candidate/evidence pairs stop the host as `blocked`.
The request ledger and absolute deadline remain unchanged. Resume needs evidence
of real progress after the precondition changes; a new session is insufficient.

These are scheduling signals supplied by the agent, not an adversarial proof of
useful work. Missing handoffs are reported as `unreported`, not as improvement.
An agent that falsely labels a status report as a new experiment can still fool a
novelty heuristic; it cannot thereby advance the verified best. Independent
acceptance remains separate. The host does not attempt to infer scientific
progress from token counts, nonempty replies, elapsed time or file timestamps.

When a worker has stopped while awaiting an owner decision, the owner can record
the reviewed next plan without calling it an experiment:

```sh
python /path/to/controller/orchestrate/round_progress.py owner-decision \
  --workspace /path/to/package --round owner-next-plan \
  --after-round last-worker-handoff --reviewer codex-manager \
  --evidence runs/owner-next/PLAN.md --next-action 'Execute the reviewed bounded plan'
```

This owner-only workflow appends a typed scheduling decision to the same journal.
The reviewed handoff must still be its current tail and progress must be blocked.
Old records and measured identities remain intact. An exact retry is idempotent;
renaming the same plan cannot clear another stall. Three further status-only or
same-blocker handoffs still stop the host. The owner must wait for the stopped
host and use explicit resume of its exact epic. Only packages prepared with a
controller that includes this command can use it: `start` refuses a package
whose controller sources changed after preparation, so re-baseline an older
package with `hmz_executor switch-flow` first. The original deadline, request
ledger, source acceptance and qualification stay with their existing owners.
The record attributes the review; it does not authenticate an adversarial caller
or prove the review's judgment.

## Retain mechanisms, not every implementation

Save candidate identity, raw measurements, the decision and a changed-precondition
reopen rule for rejected ideas. Write a recipe draft only when a mechanism explains
where the result should transfer and where it should fail. Label untested
hypotheses and local-only observations explicitly. Use `recipes/SCHEMA.md` and
store drafts under `runs/<round>/recipes/`; an owner curates the public index.
A permissions incident belongs in operational diagnostics unless it yields a
reusable execution lesson. It is not evidence that a kernel optimization failed.

## Check the submission boundary before spending optimization time

Run the external evaluator's `preflight` as the same user and in the same sandbox
that will submit. It tests temporary writes in Git metadata/object/ref locations,
constructs a private alternate index, checks evidence writes and the target gate
entry, and removes its temporary metadata. HEAD and the actual index are unchanged.
The output names both checked and untested capabilities. This is not authentication,
GPU qualification or a complete model test.

If an agent cannot write a linked worktree's shared Git metadata, provision a
standalone writable task repository or a separately authorized submission service.
Do not repeatedly ask the agent to retry staging or relax the judge. Recheck under
the actual agent permissions; a host-side probe does not prove sandbox access.

## Compatibility and rollout

These changes apply to newly prepared packages using this controller. They do not
change any already-prepared target package, its fingerprints, permissions or request ledger.
Existing success receipts require an explicit reviewed migration before they can
participate in the new baseline chain. Final model qualification and target
publication remain distinct from incremental acceptance. The numerical thresholds,
fixed samples, independent review, 20-request schedule and final budget do not change.
