#!/usr/bin/env python3
"""Fail when a tracked Markdown file links to a path the repository does not distribute.

    python3 scripts/check_markdown_links.py              # every tracked *.md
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
# ``](target)`` is an inline link or image; a same-line body avoids matching a
# stray bracket across a table or paragraph break.
LINK = re.compile(r"\]\(([^()\n]*)\)")
# Any URL scheme (http:, https:, mailto:, data:, ...) is not a repository path.
SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")


def _z(data: bytes) -> list[str]:
    return [os.fsdecode(name) for name in data.split(b"\0") if name]


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def _git_paths(root: Path, pathspec: str | None = None) -> list[str]:
    args = ["ls-files", "-z"]
    if pathspec is not None:
        args += ["--", pathspec]
    return _z(_git(root, *args))


def _walk(root: Path, suffix: str | None = None) -> list[str]:
    names = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if suffix is None or rel.endswith(suffix):
            names.append(rel)
    return names


def _inventory(names: list[str]) -> tuple[set[str], set[str]]:
    files = set(names)
    directories = {"/".join(name.split("/")[:i]) for name in files for i in range(1, len(name.split("/")) + 1)}
    directories.discard("")
    return files, directories


def _skipped(name: str) -> bool:
    return name.startswith(SKIP_PREFIXES)


def _target(body: str) -> str | None:
    """The repository path an inline link points at, or ``None`` when it is
    external, an anchor, or empty. Titles, angle brackets and fragments are
    stripped; percent-encoding is decoded."""
    body = body.strip()
    if body.startswith("<"):
        body = body[1:].split(">", 1)[0]
    else:
        body = body.split(" ", 1)[0]
    if not body or body.startswith("#") or body.startswith("//") or SCHEME.match(body):
        return None
    body = body.split("#", 1)[0].split("?", 1)[0]
    if not body:
        return None
    return unquote(body)


def _resolve(source: str, target: str) -> str:
    if target.startswith("/"):
        return posixpath.normpath(target.lstrip("/"))
    base = posixpath.dirname(source)
    return posixpath.normpath(posixpath.join(base, target)) if base else posixpath.normpath(target)


def check(markdown: list[str], files: set[str], directories: set[str], root: Path) -> tuple[int, list[str]]:
    broken = []
    checked = 0
    for source in markdown:
        if _skipped(source):
            continue
        text = (root / source).read_text(encoding="utf-8", errors="replace")
        for match in LINK.finditer(text):
            target = _target(match.group(1))
            if target is None:
                continue
            checked += 1
            resolved = _resolve(source, target)
            if resolved.startswith("..") or (resolved not in files and resolved not in directories):
                line = text.count("\n", 0, match.start()) + 1
                broken.append(f"{source}:{line}\t{target}")
    return checked, broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="limit the check to these Markdown paths")
    parser.add_argument("--root", help="check this tree on disk instead of the Git index")
    args = parser.parse_args(argv)

    if args.root:
        root = Path(args.root).resolve()
        inventory_names = _walk(root)
        markdown = _walk(root, ".md")
    else:
        root = Path(os.fsdecode(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip()))
        inventory_names = _git_paths(root)
        markdown = _git_paths(root, "*.md")
    if args.paths:
        markdown = args.paths

    files, directories = _inventory(inventory_names)
    checked, broken = check(markdown, files, directories, root)
    if broken:
        print("\n".join(broken))
        print(f"markdown links: {len(broken)} broken of {checked} relative targets")
        return 1
    print(f"markdown links: {checked} relative targets in {len(markdown)} files, all resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
