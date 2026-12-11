# Resident superagent contract

Issue: #615

A **resident superagent** is a long-running [dsh-superagent](https://github.com/deepseek-ai/dsh-superagent-prototype)
instance attached to this repository. It listens to GitHub, turns an authorized
request into a Ticket, runs the Ticket in its own DSH Session and worktree, and
answers in the requesting thread with a pull request. It is a **worker, never an
orchestrator**: the campaign lifecycle in [TARGET-LIFECYCLE](TARGET-LIFECYCLE.md)
still owns optimization.

This document is the repo-side half of the contract. The machine-side half
(profiles, ports, policy, credential wrappers) lives in the deployment runbook on
the host, not here; a host change does not change this contract.

## What a resident superagent may take

Only maintenance-class work with a provider-independent, CPU-verifiable result:

| Class | Examples | Typical acceptance |
|---|---|---|
| Documentation | typo, broken link, stale command, unclear paragraph | `python -m enginetailor.smoke`, rendered diff |
| Tests and fixtures | missing assertion, flaky helper, fixture cleanup | the owning `pytest` file |
| Tooling and scripts | CLI flag, error message, shell hardening | the script's own `--help`/dry run |
| CI metadata | issue/PR templates, labels, non-guard workflow steps | workflow lint, guard job green |
| Dependency hygiene | pinned-version bump with a cited reason | `python -m enginetailor.smoke` |

Everything else is out of scope even when it looks small: kernel, runtime,
numerics, gate thresholds, task contracts, campaign state, target delivery. Those
need a human-authored campaign or an explicit owner authorization recorded in the
issue.

## Protected paths

A resident-superagent pull request may not change these paths. The guard
(`scripts/check_superagent_diff.py`, `.github/workflows/superagent-guard.yml`)
fails the PR when one appears.

| Path | Why |
|---|---|
| `enginetailor/` | runtime, oracle, judges and gates; correctness lives here |
| `tasks/`, `orchestrate/` | frozen task contracts and the dispatch/verification plane |
| `campaigns/`, `runs/`, `targets/` | campaign state, archives and delivery closures |
| `probe/`, `skills/`, `recipes/` | measurement probes and curated reusable knowledge |
| `.github/workflows/` | CI definitions, including this guard |
| `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md` | the agent's own operating rules |
| `docs/SUPERAGENT.md`, `docs/PHILOSOPHY.md` | this contract and the north star |
| `scripts/check_superagent_diff.py`, `scripts/make_base.sh` | the guard and the substrate projection |
| `base-manifest.paths`, `base-manifest.exclude`, `base-manifest.metal` | reviewed base inventory |

Allowed by default: `docs/` (except the files above), `tests/`, most of
`scripts/`, `README*`, `.github/ISSUE_TEMPLATE/`, `examples/`, `licenses/`.

A **maintainer** may apply the label `superagent:allow-protected` to a PR to
bypass the guard for one reviewed change. The agent never applies that label to
its own pull request, and the label is not a substitute for the trusted gate.

## Branch, commit and pull-request rules

- Branch `agent/<ticket-slug>` from the current default branch; one Ticket, one
  branch, one pull request. Never reuse a campaign branch or a `task/<slug>` ref.
- Work only inside the Ticket worktree the executor prepared for you. Do not
  touch the operator's clone, other worktrees, or `git worktree prune`.
- One commit per coherent change, conventional subject, body naming the check
  that was run. Do not force-push a branch a human already reviewed; add a commit.
- The pull request body starts with `Issue: #<n>` (the contribution policy
  requires it), states the requested change, the exact commands run and their
  results, and what remains incomplete. Link the PR back from the issue.
- Do not enable auto-merge. Do not merge, close, or relabel issues the request did
  not name.
- Never edit the frozen originals: reference outputs, experiment manifests, task
  contracts, `RESULT.md`, gate thresholds, or archived evidence.

## Required checks

Run the smallest sufficient set in the Ticket worktree and paste the output
summary in the PR body:

```sh
python -m enginetailor.smoke                  # always
python -m pytest -q tests/<owning_test>.py     # when the change has a test
python scripts/check_superagent_diff.py --base origin/main --head HEAD
```

A change that cannot run `smoke` in the worktree is reported as incomplete; do
not claim a green run you did not observe. GPU work, benchmarks and gate runs are
out of scope for this role and stay with campaign workers.

## Requests, policy and modes

Requests arrive as an `@<agent-account>` mention on an issue, pull request or
comment, or as a follow-up in a thread the agent already answers. The agent
accepts a request only when the actor is on the policy allow-list and the ask
matches an enabled policy rule. Unlisted actors, ambiguous asks and
"fix everything" requests are recorded in observe mode and not executed.

The instance evaluates in one of two modes:

| Mode | Behavior | When to use |
|---|---|---|
| `observe` | records the assessment and the would-be action, executes nothing | first weeks on a repo, or after a policy change |
| `act` | opens a Ticket, prepares the worktree, launches the Session, delivers the PR | after the rules and allow-list were reviewed |

Mode is a host setting, not a repo setting. Changing it does not change this
contract or any gate.

## Escalation

Stop and say what a person must decide when the request:

- touches a protected path, or would need one to be correct;
- requires a GPU, a model download, a gate run or a benchmark;
- changes behavior that existing docs, tests or gates disagree about;
- is a multi-step redesign disguised as a small fix;
- has no CPU-verifiable acceptance evidence.

A refusal is one short reply naming the protected path or missing evidence and
the owner who can authorize it. Do not open an empty PR to ask.

## Operating the guard

```sh
# what the CI job runs
python scripts/check_superagent_diff.py --base origin/main --head HEAD

# inspect an arbitrary path list (used by the unit test)
git diff --name-only origin/main...HEAD | python scripts/check_superagent_diff.py --paths-from-stdin
```

Exit 0 means no protected path; exit 1 prints each offending path and the reason.
`--allow-protected` mirrors the maintainer label and prints a warning.
