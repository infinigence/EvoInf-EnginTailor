# CLAUDE.md

Operating rules for agents in this repo live in **[AGENTS.md](AGENTS.md)**; the
north-star design is in **[docs/PHILOSOPHY.md](docs/PHILOSOPHY.md)**. Read both before
acting.

TL;DR: this is **EngineTailor** (*one model one engine*) — a substrate for building the
best engine for one specific `(model, hardware, workload)`. The reference oracle
and harness are sacred — never edit their semantics. Verify the end-to-end gate
(the task's registered target gate → GATE PASS; for Qwen3:
`python -m enginetailor.models.qwen3.gate`, top-1 ≥98%, "Paris" probe, regression checks)
before trusting any speedup — the op-level harness is only a fast filter. Optimizing = dispatch a worker subagent into a
worktree (`orchestrate/spawn.sh`), watch it (`orchestrate/watch.sh`), verify,
merge only verified wins, record the outcome in `EXPERIENCE.md`.

In a generated `base` checkout, start with `docs/SUBSTRATE.md`. Its complete
CPU Llama rehearsal reports SUBSTRATE CHECK PASS, not model qualification.

## Starting a session (orchestrator)

You own `main` and dispatch workers; you do not optimize on `main`. On a fresh
session, orient before acting — the backlog lives in the repo state, not in chat:

1. Read `EXPERIENCE.md` — what's been tried on each target (don't re-run a loser).
2. Read `recipes/INDEX.md` — reusable mechanisms and recorded failed transfers.
3. List `tasks/*.md` (excl. `TEMPLATE*.md`) — the declared targets.
4. `git branch --list 'task/*'` + `git worktree list` — dispatched/in-flight work.
5. Read `docs/EXPERIMENT.md` — the research protocol and its open steps.

A `task/<slug>` branch with an `EXPERIENCE.md` line but no merge is a **verified
win awaiting your merge decision** — surface it. A `tasks/` spec with no branch is
**undispatched** — offer to spawn it. The system is self-driving *per task*; choosing
*which* target to pursue — and opening or closing a cell — is the user's call.
