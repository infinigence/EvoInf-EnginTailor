#!/usr/bin/env python3
"""Fail when the skills index names a skill that no tree ships.

    python3 scripts/check_skills_index.py             # the repository's own index
    python3 scripts/check_skills_index.py --root DIR  # a fixture tree

``skills/README.md`` presents each skill as *authored* (sourced from
``skills/<name>/``) or *vendored* (sourced from ``.agents/skills/<name>/``).
``scripts/sync-skills.sh --check`` compares the two discovery trees to each
other and never to the index, so a row for a skill that exists in neither tree
survives silently. This gate reads the index and asserts every presented skill
resolves to the tree its row claims. Standard library only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

HEADER = re.compile(r"^##\s+Index$")
NAME = re.compile(r"`([^`]+)`")
VENDORED_TREE = Path(".agents/skills")
AUTHORED_TREE = Path("skills")


def _rows(readme: Path) -> list[tuple[str, str, int]]:
    """The (name, kind, line) of each skill the index presents as existing.

    Rows are read from the first table after the ``## Index`` heading: a
    ``[`name`](...)`` first cell is authored, a cell naming the skill as
    vendored is vendored.
    """
    lines = readme.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if HEADER.match(line)), None)
    if start is None:
        raise ValueError(f"{readme}: no '## Index' heading")
    presented = []
    for offset, line in enumerate(lines[start + 1:], start=start + 1):
        if not line.startswith("|"):
            if presented:
                break
            continue
        cell = line.split("|")[1].strip()
        if cell in ("Skill", "") or set(cell) <= set("-: "):
            continue
        name = NAME.search(cell)
        if name is None:
            continue
        presented.append((name.group(1), "vendored" if "vendored" in cell.lower() else "authored", offset + 1))
    return presented


def check(root: Path) -> list[str]:
    readme = root / "skills/README.md"
    missing = []
    for name, kind, line in _rows(readme):
        tree = VENDORED_TREE if kind == "vendored" else AUTHORED_TREE
        resolved = tree / name / "SKILL.md"
        if not (root / resolved).is_file():
            missing.append(f"{readme}:{line}\t{name}: no {resolved}")
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="check this tree instead of the repository")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    try:
        missing = check(root)
    except ValueError as error:
        print(str(error))
        return 1
    if missing:
        print("\n".join(missing))
        print(f"skills index: {len(missing)} presented skill(s) resolve to no tree")
        return 1
    print(f"skills index: every presented skill resolves in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
