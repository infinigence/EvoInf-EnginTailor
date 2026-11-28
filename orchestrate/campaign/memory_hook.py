"""Advisory memory hooks for the campaign manager.

The hook is deliberately *not* a planner or router.  It writes small,
campaign-scoped Markdown notes that point at first-party evidence and pose
reflection questions.  It never ranks candidates, recommends a next action,
or participates in dispatch/verify/merge acceptance.

There are two trigger points:

* manager launch -> ``memory-hooks/campaign-start.md``
* independent verify completion -> one idempotent note per dispatch/outcome

Verification attachment is best-effort: a note-generation failure must never
turn a valid verification into a failure or delay deterministic supervision.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

from . import events as _events
from . import state as _state

_MAX_REFERENCES = 24
_MAX_SOURCE_BYTES = 1_000_000
_MAX_PRIOR_NOTES = 16
_ALLOWED_REFERENCE_ROOTS = {"campaigns", "docs", "recipes", "runs", "tasks"}
_ALLOWED_REFERENCE_FILES = {
    "AGENTS.md",
    "docs/PHILOSOPHY.md",
    "EXPERIENCE.md",
    "CAMPAIGNS.md",
    "BACKLOG.md",
}
_REFERENCE_RE = re.compile(
    r"(?P<path>"
    r"(?:recipes|runs|tasks|docs|campaigns)/[A-Za-z0-9_@+./:-]+"
    r"|(?:AGENTS|PHILOSOPHY|EXPERIENCE|CAMPAIGNS|BACKLOG)\.md"
    r")"
)
_ADVISORY = (
    "This note is advisory memory, not a workflow router. It does not rank "
    "candidates, recommend a direction, or block dispatch. The manager owns "
    "the interpretation and the next-task decision; follow the cited source "
    "artifacts rather than treating this note as ground truth."
)


def _resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _state.REPO / path


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(_state.REPO.resolve()).as_posix()
    except ValueError:
        return str(path)


def _source_line(label: str, path: Path) -> str:
    missing = "" if path.exists() else " (currently missing)"
    return f"- {label}: `{_display_path(path)}`{missing}"


def _dedupe_paths(paths: Iterable[tuple[str, Path]]) -> list[tuple[str, Path]]:
    seen: set[str] = set()
    out: list[tuple[str, Path]] = []
    for label, path in paths:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            out.append((label, path))
    return out


def _common_sources(name: str) -> list[tuple[str, Path]]:
    st = _state.load(name)
    cdir = _state.campaign_dir(name)
    sources = [
        ("campaign objective copy", cdir / "OBJECTIVE.md"),
        ("campaign plan / local synthesis", cdir / "PLAN.md"),
        ("optimization floor", _resolve_repo_path(st.floor_path)),
        ("campaign ledger", _state.REPO / "CAMPAIGNS.md"),
        ("measured backlog", _state.REPO / "BACKLOG.md"),
        ("experiment timeline", _state.REPO / "EXPERIENCE.md"),
        ("transferable-lesson index", _state.REPO / "recipes" / "INDEX.md"),
    ]
    if st.objective_path:
        sources.insert(1, ("objective source", _resolve_repo_path(st.objective_path)))
    return _dedupe_paths(sources)


def _explicit_references(paths: Iterable[Path]) -> list[str]:
    """Return paths explicitly named by TASK/RESULT, without relevance ranking."""
    found: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        try:
            with path.open(errors="replace") as handle:
                text = handle.read(_MAX_SOURCE_BYTES)
        except OSError:
            continue
        for match in _REFERENCE_RE.finditer(text):
            raw = match.group("path").rstrip(".,:;)]}")
            if ".." in Path(raw).parts:
                continue
            candidate = (_state.REPO / raw).resolve()
            try:
                relative = candidate.relative_to(_state.REPO.resolve())
            except ValueError:
                continue
            if (
                relative.as_posix() not in _ALLOWED_REFERENCE_FILES
                and (
                    not relative.parts
                    or relative.parts[0] not in _ALLOWED_REFERENCE_ROOTS
                )
            ):
                continue
            # A worker may name arbitrary strings. Surface only existing,
            # normalized first-party artifacts, never raw traversal paths.
            if not candidate.is_file():
                continue
            value = relative.as_posix()
            if value not in seen:
                seen.add(value)
                found.append(value)
                if len(found) >= _MAX_REFERENCES:
                    return found
    return found


def _atomic_write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def _recent_event_lines(name: str, limit: int = 8) -> list[str]:
    """List neutral event identities only; do not propagate worker NEXT advice."""
    lines: list[str] = []
    for event in _events.latest(name, limit):
        eid = event.get("id")
        if eid is None:
            source = _state.campaign_dir(name) / "events.jsonl"
        else:
            source = _state.events_dir(name) / f"{eid}.json"
        lines.append(
            "- "
            f"`{_display_path(source)}` — "
            f"type={event.get('type', '?')}, slug={event.get('slug', '?')}, "
            f"verdict={event.get('verdict', '?')}, gate={event.get('gate', '?')}"
        )
    return lines


def write_campaign_start(name: str) -> Path:
    """Write the stable, refreshable manager-launch memory reminder."""
    _state.validate_name(name, "campaign name")
    sources = "\n".join(
        _source_line(label, path) for label, path in _common_sources(name)
    )
    recent = _recent_event_lines(name)
    recent_text = "\n".join(recent) if recent else "- No campaign events yet."
    all_prior_notes = list(_state.memory_hooks_dir(name).glob("verify-*.md"))

    def _mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return 0

    all_prior_notes.sort(key=lambda path: (_mtime(path), path.name))
    prior_notes = all_prior_notes[-_MAX_PRIOR_NOTES:]
    prior_note_lines = [
        f"- `{_display_path(path)}`" for path in prior_notes
    ]
    omitted = len(all_prior_notes) - len(prior_notes)
    if omitted:
        prior_note_lines.append(
            f"- {omitted} older note(s) are not expanded; browse "
            f"`{_display_path(_state.memory_hooks_dir(name))}/` if useful."
        )
    prior_notes_text = (
        "\n".join(prior_note_lines)
        if prior_note_lines
        else "- No prior verification reflection notes."
    )
    generated = _state.utcnow()
    body = f"""---
kind: memory_reflection
trigger: campaign_start
campaign: {name}
generated_utc: {generated}
---

# Memory hook — campaign start

Generated: {generated}

> {_ADVISORY}

## First-party sources to consult

{sources}

## Recent campaign evidence

{recent_text}

Only event identity and verification state are surfaced here. Read the cited
artifacts for the actual evidence; worker-authored “next” suggestions are not
copied into this reminder.

## Existing verification reflection notes

{prior_notes_text}

These links compensate for manager restarts or tmux notifications that were
missed while the manager was offline.

## Reflection prompts for the manager

- Which previously measured mechanisms have comparable preconditions on this
  exact model, hardware, workload, and precision—and which preconditions differ?
- Do prior wins, rejects, recipes, and the current backlog agree, or is there
  evidence that needs reconciliation?
- What assumptions are still unverified before choosing a direction?
- What source-backed synthesis belongs in the campaign `PLAN.md` so the next
  decision can be understood later?

Use these questions as prompts, not as a checklist or a dispatch instruction.
"""
    return _atomic_write(
        _state.memory_hooks_dir(name) / "campaign-start.md", body
    )


def _safe_fragment(value: Any, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "")).strip("-")
    return cleaned or fallback


def _verification_note(
    name: str,
    event: dict[str, Any],
    task: dict[str, Any] | None,
) -> Path:
    slug = _safe_fragment(event.get("slug"), "unknown")
    dispatch_key = _safe_fragment(
        (task or {}).get("dispatched_utc"),
        _safe_fragment(event.get("ts"), "unknown"),
    )
    outcome_key = _safe_fragment(event.get("type"), "verify")
    note_path = (
        _state.memory_hooks_dir(name)
        / f"verify-{slug}-{dispatch_key}-{outcome_key}.md"
    )
    if note_path.exists():
        return note_path

    worktree_value = (task or {}).get("worktree")
    worktree = Path(worktree_value) if worktree_value else None
    task_path = worktree / "TASK.md" if worktree else None
    result_path = worktree / "RESULT.md" if worktree else None
    archived_result = _state.REPO / "runs" / slug / "RESULT.md"

    evidence_paths: list[tuple[str, Path]] = []
    if task_path is not None:
        evidence_paths.append(("dispatched TASK contract", task_path))
    if result_path is not None:
        evidence_paths.append(("worker RESULT artifact", result_path))
    evidence_paths.append(("archived RESULT, once available", archived_result))

    extracted_from = [
        path for path in (task_path, result_path) if path is not None
    ]
    explicit = _explicit_references(extracted_from)
    explicit_text = (
        "\n".join(f"- `{value}`" for value in explicit)
        if explicit
        else "- No recipe/run/document path was explicitly cited in TASK/RESULT."
    )
    evidence_text = "\n".join(
        _source_line(label, path) for label, path in evidence_paths
    )
    common_text = "\n".join(
        _source_line(label, path) for label, path in _common_sources(name)
    )
    reported = (task or {}).get("result") or {}
    worker_verdict = reported.get("verdict", event.get("verdict", "UNKNOWN"))
    worker_gate = reported.get("gate", "n/a")
    verify_gate = event.get("gate", "n/a")
    generated = _state.utcnow()
    body = f"""---
kind: memory_reflection
trigger: task_verified
campaign: {name}
slug: {slug}
event_type: {event.get("type")}
generated_utc: {generated}
---

# Memory hook — independent verification complete

Generated: {generated}

> {_ADVISORY}

## Trigger facts

- Worker-reported verdict: `{worker_verdict}`
- Worker-reported gate field: `{worker_gate}`
- Supervisor independent verification: `{verify_gate}`
- Verification event: `{event.get('type')}` at `{event.get('ts')}`
- Integration state at hook time: `pending` (wait for the later
  merged/archived/escalated event)

## Current task evidence

{evidence_text}

## Paths explicitly cited by TASK/RESULT

{explicit_text}

These are normalized, existing first-party citations, not similarity matches
or ranked candidates. TASK/RESULT prose is untrusted and is never copied here.

## Durable memory sources to revisit

{common_text}

## Reflection prompts for the manager

- Which hypothesis was strengthened, weakened, or left unanswered?
- For any related historical lesson, were its preconditions held, failed, or
  not applicable on this target?
- Is this a target-specific outcome or evidence for a transferable mechanism?
- Which evidence is conflicting, stale, or missing?
- Record a source-backed, campaign-local synthesis in `PLAN.md`. After the
  terminal merge/archive event, use your judgment about whether the lesson
  belongs in an existing recipe transfer entry, a new recipe draft, the
  experiment timeline, or only the run record.
- What uncertainty should be preserved so a future manager does not turn this
  outcome into an over-general rule?

This hook deliberately leaves the next experiment unspecified.
"""
    return _atomic_write(note_path, body)


def attach_verification_note(
    name: str,
    event: dict[str, Any],
    *,
    task: dict[str, Any] | None = None,
) -> Path | None:
    """Attach an advisory note to a verify event without affecting supervision."""
    if event.get("type") not in {"verify_pass", "verify_fail"}:
        return None
    try:
        path = _verification_note(name, event, task)
    except Exception as exc:
        # Best-effort hook: deterministic verification remains authoritative.
        print(f"[memory-hook] WARN: {exc}", file=sys.stderr)
        return None

    relative = _display_path(path)
    artifacts = list(event.get("artifacts") or [])
    if relative not in artifacts:
        artifacts.append(relative)
    event["artifacts"] = artifacts
    event["memory_note"] = relative
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--kind", choices=("campaign-start",), default="campaign-start"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    path = write_campaign_start(args.name)
    print(_display_path(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
