#!/usr/bin/env python3
"""Fail when a tracked Markdown file links to a path the repository does not distribute.

    python3 scripts/check_markdown_links.py              # every tracked *.md
    python3 scripts/check_markdown_links.py --include-main  # also check public main file links
    python3 scripts/check_markdown_links.py --root DIR   # a fixture tree instead of Git

A relative link whose target is not tracked is a dead pointer for every reader
but its author: the file exists only in that author's checkout. This gate
resolves each ``](target)`` against the tracked inventory so a stale link fails
CI instead of surviving to the next audit. Markdown only, standard library
only, no checkout or import of the code it reads.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_publication import PRIVATE_DIRS  # one source of truth for the skip set

# Skip the projection-private trees and the untracked build output. A link into
# them can never resolve for a reader, but they are not this gate's subject.
SKIP_PREFIXES = (*PRIVATE_DIRS, "dist/")
PUBLIC_MAIN = "https://github.com/infinigence/EvoInf-EnginTailor/blob/main/"
# ``](target)`` is an inline link or image; a same-line body avoids matching a
# stray bracket across a table or paragraph break.
LINK = re.compile(r"\]\(([^()\n]*)\)")
# Any URL scheme (http:, https:, mailto:, data:, ...) is not a repository path.
SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")


def _inventory(root: Path, tracked: bool) -> set[str]:
    if tracked:
        names = subprocess.check_output(["git", "-C", root, "ls-files", "-z"])
        return {os.fsdecode(name) for name in names.split(b"\0") if name}
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def _target(body: str, include_main: bool) -> tuple[str, bool] | None:
    """Return the path and whether it is a main-branch file link, or ``None`` when it is
    external, an anchor, or empty. Titles, angle brackets and fragments are
    stripped; percent-encoding is decoded."""
    body = body.strip()
    if body.startswith("<"):
        body = body[1:].split(">", 1)[0]
    else:
        body = body.split(" ", 1)[0]
    main_file = include_main and body.startswith(PUBLIC_MAIN)
    if main_file:
        body = "/" + body.removeprefix(PUBLIC_MAIN)
    elif body.startswith("//") or SCHEME.match(body):
        return None
    body = body.split("#", 1)[0].split("?", 1)[0]
    if not body:
        return None
    return unquote(body), main_file


def _resolve(source: str, target: str) -> str:
    if target.startswith("/"):
        return posixpath.normpath(target.lstrip("/"))
    base = posixpath.dirname(source)
    return posixpath.normpath(posixpath.join(base, target)) if base else posixpath.normpath(target)


def check(markdown: list[str], files: set[str], root: Path, include_main: bool) -> tuple[int, list[str]]:
    directories = {str(parent) for name in files for parent in Path(name).parents}
    broken = []
    checked = 0
    for source in markdown:
        if source.startswith(SKIP_PREFIXES):
            continue
        text = (root / source).read_text(encoding="utf-8", errors="replace")
        for match in LINK.finditer(text):
            link = _target(match.group(1), include_main)
            if link is None:
                continue
            target, main_file = link
            checked += 1
            resolved = _resolve(source, target)
            if resolved not in files and (main_file or resolved not in directories):
                line = text.count("\n", 0, match.start()) + 1
                broken.append(f"{source}:{line}\t{target}")
    return checked, broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="limit the check to these Markdown paths")
    parser.add_argument("--root", help="check this tree on disk instead of the Git index")
    parser.add_argument("--include-main", action="store_true", help="check links to files in the full public checkout")
    args = parser.parse_args(argv)
    if args.root:
        root = Path(args.root).resolve()
    else:
        top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"])
        root = Path(os.fsdecode(top.strip()))
    files = _inventory(root, tracked=not args.root)
    markdown = args.paths or sorted(name for name in files if name.endswith(".md"))
    checked, broken = check(markdown, files, root, args.include_main)
    kind = "repository" if args.include_main else "relative"
    if broken:
        print("\n".join(broken))
        print(f"markdown links: {len(broken)} broken of {checked} {kind} targets")
        return 1
    print(f"markdown links: {checked} {kind} targets in {len(markdown)} files, all resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
