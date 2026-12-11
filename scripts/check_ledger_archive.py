#!/usr/bin/env python3
"""Reconcile EXPERIENCE.md's campaign-merge rows with tracked run archives.

`EXPERIENCE.md` is the durable timeline: every `campaign-merge` row names one
archived run. The archive is the machine-readable record (`runs/<slug>/RESULT.md`
front matter). This script checks the two facts the timeline cannot check for
itself:

* every named slug has an archived `RESULT.md`;
* when both the row and the archive carry the metric pair
  (`<metric> before->after` and `metric_before`/`metric_after`), the numbers
  agree.

Archives written before the front-matter convention have no machine-readable
pair. Those rows are reported as **unverified** rather than failed: the record
cannot be compared, and pretending otherwise would be the very defect this
check exists to catch. An archive whose RESULT is a different draw may declare
`substantive_run` / `later-substantive-run` in its `META.md`; the check follows
that pointer once and compares there.

The 2026-11-17 M1 Pro audit (`runs/round106c-m1pro-stop-audit-20261117` §5.1)
found the concrete case: `m1pro-kv-fp8-or-int8`'s substantive draw was never
archived, so its row pointed at an earlier inconclusive retry. The repair adds
`runs/m1pro-kv-fp8-or-int8-r2/` and the pointer this script follows.

Exit codes: 0 consistent, 1 violations, 2 parse/usage error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_NAME = "EXPERIENCE.md"
RUNS_DIR = "runs"

ROW_RE = re.compile(
    r"^-\s+(?P<ts>\d{4}-\d\d-\d\dT\S+)\s+campaign-merge\s+"
    r"\*\*(?P<slug>[^*]+)\*\*\s+\[(?P<verdict>[A-Z]+)\](?P<rest>.*)$"
)
# `<metric_name> <before>-><after>`, e.g. "suite_tpot_ms 45.594->41.985".
METRIC_RE = re.compile(
    r"\b(?P<name>[a-z][a-z0-9_]*_(?:ms|pct|percent))\s+"
    r"(?P<before>-?\d+(?:\.\d+)?)->(?P<after>-?\d+(?:\.\d+)?)"
)
FIELD_RE = re.compile(r"^\s*-?\s*(?P<key>[A-Za-z_][\w-]*):\s*(?P<value>.+?)\s*$")
POINTER_KEYS = ("substantive_run", "later-substantive-run", "later_substantive_run")


@dataclass(frozen=True)
class Row:
    ts: str
    slug: str
    verdict: str
    metric: str | None
    before: float | None
    after: float | None


@dataclass(frozen=True)
class Violation:
    slug: str
    ts: str
    reason: str


@dataclass(frozen=True)
class Resolution:
    pair: tuple[float, float] | None
    path: str
    error: str | None


def parse_ledger(text: str) -> list[Row]:
    rows: list[Row] = []
    for line in text.splitlines():
        match = ROW_RE.match(line)
        if not match:
            continue
        metric = METRIC_RE.search(match.group("rest"))
        rows.append(
            Row(
                ts=match.group("ts"),
                slug=match.group("slug").strip(),
                verdict=match.group("verdict"),
                metric=metric.group("name") if metric else None,
                before=float(metric.group("before")) if metric else None,
                after=float(metric.group("after")) if metric else None,
            )
        )
    return rows


def parse_fields(text: str) -> dict[str, str]:
    """Read `key: value` lines from YAML front matter or an old-style META.

    Old META files start with `# run: <slug>` and `- branch: ...`, so the
    scanner accepts both forms. Prose lines without a simple key do not match.
    """
    fields: dict[str, str] = {}
    lines = text.splitlines()
    start, end = 0, len(lines)
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                start, end = 1, index
                break
    for line in lines[start:end]:
        match = FIELD_RE.match(line)
        if not match:
            continue
        key = match.group("key")
        if key not in fields:
            fields[key] = match.group("value").strip().strip('"').strip("'")
    return fields


def _metric_pair(fields: dict[str, str]) -> tuple[float, float] | None:
    try:
        return float(fields["metric_before"]), float(fields["metric_after"])
    except (KeyError, ValueError):
        return None


def resolve_archive(root: Path, slug: str) -> Resolution:
    run_dir = root / RUNS_DIR / slug
    result = run_dir / "RESULT.md"
    if not result.is_file():
        return Resolution(None, str(result.relative_to(root)), f"no archive: {result.relative_to(root)} is missing")
    result_fields = parse_fields(result.read_text())
    pair = _metric_pair(result_fields)
    if pair is not None:
        return Resolution(pair, str(result.relative_to(root)), None)
    meta = run_dir / "META.md"
    if meta.is_file():
        meta_fields = parse_fields(meta.read_text())
        for key in POINTER_KEYS:
            target = meta_fields.get(key)
            if not target:
                continue
            target_result = root / RUNS_DIR / target / "RESULT.md"
            if not target_result.is_file():
                return Resolution(
                    None,
                    str(target_result.relative_to(root)),
                    f"{meta.relative_to(root)} points at missing run {target}",
                )
            target_pair = _metric_pair(parse_fields(target_result.read_text()))
            if target_pair is None:
                return Resolution(
                    None,
                    str(target_result.relative_to(root)),
                    f"{target_result.relative_to(root)} (substantive run {target}) has no metric pair",
                )
            return Resolution(target_pair, str(target_result.relative_to(root)), None)
        meta_pair = _metric_pair(meta_fields)
        if meta_pair is not None:
            return Resolution(meta_pair, str(meta.relative_to(root)), None)
    return Resolution(None, str(result.relative_to(root)), None)


def check(root: Path = REPO_ROOT) -> tuple[list[Violation], list[Row]]:
    ledger = root / LEDGER_NAME
    if not ledger.is_file():
        raise FileNotFoundError(ledger)
    rows = parse_ledger(ledger.read_text())
    violations: list[Violation] = []
    unverified: list[Row] = []
    for row in rows:
        resolution = resolve_archive(root, row.slug)
        if resolution.error:
            violations.append(Violation(row.slug, row.ts, resolution.error))
            continue
        if row.before is None or row.after is None:
            continue
        if resolution.pair is None:
            unverified.append(row)
            continue
        before, after = resolution.pair
        if abs(before - row.before) > 1e-6 or abs(after - row.after) > 1e-6:
            violations.append(
                Violation(
                    row.slug,
                    row.ts,
                    f"metric mismatch: ledger {row.metric} {row.before}->{row.after} "
                    f"vs {resolution.path} {before}->{after}",
                )
            )
    return violations, unverified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args(argv)
    try:
        rows = parse_ledger((args.root / LEDGER_NAME).read_text())
        violations, unverified = check(args.root)
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    verified = sum(1 for row in rows if row.metric) - len(unverified)
    if args.json:
        print(
            json.dumps(
                {
                    "rows": len(rows),
                    "slugs": len({row.slug for row in rows}),
                    "metric_rows": sum(1 for row in rows if row.metric),
                    "verified_metric_rows": verified,
                    "unverified_metric_rows": [row.slug for row in unverified],
                    "violations": [violation.__dict__ for violation in violations],
                },
                indent=2,
            )
        )
    else:
        print(
            f"{len(rows)} campaign-merge rows / {len({row.slug for row in rows})} slugs / "
            f"{sum(1 for row in rows if row.metric)} metric rows: "
            f"{verified} verified, {len(unverified)} unverified (archive predates the "
            f"metric-pair convention), {len(violations)} violation(s)"
        )
        for violation in violations:
            print(f"  {violation.ts} {violation.slug}: {violation.reason}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
