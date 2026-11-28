"""EngineTailor campaign orchestrator — the long-lived outer loop.

A Codex manager in persistent ``/goal`` mode plans a campaign and dispatches
Codex workers via ``orchestrate/spawn.sh``.  The deterministic supervisor
(no LLM) collects compact events, runs independent verification, and
auto-merges eligible branches.  ``loop.sh`` keeps both control-plane sessions
present until a terminal campaign state.  Scripts enforce GPU locks,
worktrees, the gate, the merge flock, and git hygiene; the manager only
decides *what to try next*.

See ``orchestrate/campaign/README.md`` for the end-to-end loop and policy.
"""

__all__ = [
    "state",
    "events",
    "gpu",
    "collect",
    "dispatch",
    "merge",
    "supervisor",
    "notify",
    "memory_hook",
]
