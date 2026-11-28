#!/usr/bin/env python3
"""Build the stable navigation index for tracked run archives.

Only files known to Git are considered. This deliberately keeps temporary
worktrees and half-written local evidence out of the durable run index.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
DEFAULT_OUTPUT = RUNS_DIR / "INDEX.md"
SUMMARY_WIDTH = 180
TITLE_WIDTH = 100
VERDICT_WIDTH = 48


@dataclass(frozen=True)
class RunEntry:
    slug: str
    title: str
    verdict: str
    summary: str
    link: str
    has_result: bool
    has_meta: bool


@dataclass(frozen=True)
class LegacyCollection:
    slug: str
    tracked_files: int


def tracked_run_paths() -> list[Path]:
    """Return every Git-tracked path below runs/."""
    command = ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", "runs"]
    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git is required to build the run index") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git ls-files failed: {detail}") from exc

    paths = []
    for raw_path in completed.stdout.split(b"\0"):
        if not raw_path:
            continue
        paths.append(Path(raw_path.decode("utf-8", errors="surrogateescape")))
    return paths


def tracked_run_documents(
    paths: list[Path],
) -> tuple[dict[str, dict[str, Path]], list[LegacyCollection]]:
    """Group canonical run documents and retain pre-layout collections."""
    grouped: dict[str, dict[str, Path]] = {}
    top_level_counts: dict[str, int] = {}
    for relative in paths:
        parts = relative.parts
        # A collection has a directory component below runs/. Top-level
        # navigation files such as runs/README.md and runs/INDEX.md are not
        # collection slugs.
        if len(parts) >= 3 and parts[0] == "runs":
            top_level_counts[parts[1]] = top_level_counts.get(parts[1], 0) + 1
        if (
            len(parts) != 3
            or parts[0] != "runs"
            or parts[2] not in {"RESULT.md", "META.md"}
        ):
            continue
        grouped.setdefault(parts[1], {})[parts[2]] = REPO_ROOT / relative
    collections = [
        LegacyCollection(slug=slug, tracked_files=count)
        for slug, count in sorted(
            top_level_counts.items(),
            key=lambda item: (item[0].casefold(), item[0]),
        )
        if slug not in grouped
    ]
    return grouped, collections


def parse_front_matter(text: str) -> dict[str, str]:
    """Parse the scalar subset of YAML used by archived RESULT front matter."""
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}

    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if not line or line[:1].isspace() or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            try:
                parsed = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                parsed = value[1:-1]
            if isinstance(parsed, str):
                value = parsed
        fields[key] = value
    return fields


def first_heading(text: str) -> str:
    for line in text.splitlines():
        match = re.match(r"^#\s+(.+?)\s*$", line)
        if not match:
            continue
        heading = match.group(1)
        heading = re.sub(
            r"^(?:RESULT|run)\s*(?:[—–:~-]+)\s*",
            "",
            heading,
            flags=re.IGNORECASE,
        )
        return heading
    return ""


def explicit_verdict(text: str) -> str:
    patterns = (
        r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?"
        r"(?:verdict|disposition)(?:\*\*)?\s*:\s*(.+?)\s*$",
        r"(?im)^\s*(?:[-*]\s*)?\*\*disposition:\s*(.+?)\*\*\s*$",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return strip_inline_markup(match.group(1))
    return ""


def strip_inline_markup(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^[`*_]+|[`*_]+$", "", value)
    return re.sub(r"\s+", " ", value).strip()


def shorten(value: str, width: int) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    if not value:
        return ""
    return textwrap.shorten(value, width=width, placeholder="…")


def markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|")


def build_entry(slug: str, documents: dict[str, Path]) -> RunEntry:
    result_path = documents.get("RESULT.md")
    meta_path = documents.get("META.md")
    source_path = result_path or meta_path
    assert source_path is not None

    text = source_path.read_text(encoding="utf-8", errors="replace")
    fields = parse_front_matter(text)
    title = fields.get("title") or first_heading(text) or slug
    verdict = fields.get("verdict") or explicit_verdict(text)
    summary = fields.get("summary", "")

    relative_link = source_path.relative_to(RUNS_DIR).as_posix()
    return RunEntry(
        slug=slug,
        title=shorten(strip_inline_markup(title), TITLE_WIDTH),
        verdict=shorten(strip_inline_markup(verdict), VERDICT_WIDTH),
        summary=shorten(strip_inline_markup(summary), SUMMARY_WIDTH),
        link=quote(relative_link, safe="/-._~"),
        has_result=result_path is not None,
        has_meta=meta_path is not None,
    )


def render_index(
    entries: list[RunEntry],
    legacy_collections: list[LegacyCollection],
) -> str:
    result_count = sum(entry.has_result for entry in entries)
    meta_count = sum(entry.has_meta for entry in entries)
    lines = [
        "# Run index",
        "",
        "<!-- Generated by scripts/build_run_index.py; do not edit by hand. -->",
        "",
        (
            f"Tracked runs: **{len(entries)}** "
            f"({result_count} with `RESULT.md`, {meta_count} with `META.md`). "
            "See [README.md](README.md) for retention and knowledge-promotion rules."
        ),
        "",
        "| Run | Title | Verdict | Summary |",
        "|---|---|---|---|",
    ]
    for entry in entries:
        run_link = f"[`{markdown_cell(entry.slug)}`]({entry.link})"
        lines.append(
            "| "
            + " | ".join(
                (
                    run_link,
                    markdown_cell(entry.title),
                    markdown_cell(entry.verdict),
                    markdown_cell(entry.summary),
                )
            )
            + " |"
        )
    if legacy_collections:
        lines.extend(
            [
                "",
                "## Legacy collections",
                "",
                (
                    "These tracked top-level directories predate the "
                    "one-run/one-summary layout. They remain discoverable here "
                    "without rewriting historical evidence."
                ),
                "",
            ]
        )
        for collection in legacy_collections:
            link = quote(collection.slug + "/", safe="/-._~")
            noun = "file" if collection.tracked_files == 1 else "files"
            lines.append(
                f"- [`{collection.slug}/`]({link}) — "
                f"{collection.tracked_files} tracked {noun}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build runs/INDEX.md from tracked RESULT.md and META.md files."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero when runs/INDEX.md is missing or stale",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    grouped, legacy_collections = tracked_run_documents(tracked_run_paths())
    entries = [
        build_entry(slug, grouped[slug])
        for slug in sorted(grouped, key=lambda value: (value.casefold(), value))
    ]
    rendered = render_index(entries, legacy_collections)

    if args.check:
        try:
            current = DEFAULT_OUTPUT.read_text(encoding="utf-8")
        except FileNotFoundError:
            print(f"{DEFAULT_OUTPUT.relative_to(REPO_ROOT)} is missing", file=sys.stderr)
            return 1
        if current != rendered:
            print(
                f"{DEFAULT_OUTPUT.relative_to(REPO_ROOT)} is stale; "
                "run scripts/build_run_index.py",
                file=sys.stderr,
            )
            return 1
        print(f"{DEFAULT_OUTPUT.relative_to(REPO_ROOT)} is current")
        return 0

    DEFAULT_OUTPUT.write_text(rendered, encoding="utf-8")
    print(
        f"wrote {DEFAULT_OUTPUT.relative_to(REPO_ROOT)} "
        f"with {len(entries)} tracked runs and "
        f"{len(legacy_collections)} legacy collections"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
