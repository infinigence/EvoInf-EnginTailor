#!/usr/bin/env python3
"""Read-only verifier for a freshly created Codex Goal-mode record."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sqlite3


TRACKED_STATUSES = {
    "active",
    "paused",
    "blocked",
    "usage_limited",
    "budget_limited",
    "complete",
}


def goal_was_created(
    *,
    database: Path,
    objective: str,
    created_after_ms: int,
    require_activity: bool = False,
) -> bool:
    """Return whether the durable store has this exact newly-created goal."""

    if not database.is_file():
        return False
    try:
        connection = sqlite3.connect(
            f"file:{database}?mode=ro",
            uri=True,
            timeout=1.0,
        )
        try:
            columns = "status, tokens_used" if require_activity else "status"
            row = connection.execute(
                f"""
                SELECT {columns}
                FROM thread_goals
                WHERE objective = ? AND created_at_ms >= ?
                ORDER BY created_at_ms DESC
                LIMIT 1
                """,
                (objective, created_after_ms),
            ).fetchone()
        finally:
            connection.close()
    except (OSError, sqlite3.Error):
        return False
    if require_activity:
        return row is not None and row[0] == "active" and row[1] > 0
    return row is not None and row[0] in TRACKED_STATUSES


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify an exact fresh Codex goal without mutating its store."
    )
    parser.add_argument("--objective-file", type=Path, required=True)
    parser.add_argument("--created-after-ms", type=int, required=True)
    parser.add_argument(
        "--database",
        type=Path,
        default=None,
        help="Override the default $CODEX_HOME/goals_1.sqlite path.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        objective = args.objective_file.read_text().rstrip("\n")
    except OSError:
        return 1
    codex_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    database = args.database or codex_home / "goals_1.sqlite"
    return 0 if goal_was_created(
        database=database,
        objective=objective,
        created_after_ms=args.created_after_ms,
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
