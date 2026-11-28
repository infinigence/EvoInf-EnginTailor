"""Classify worker evidence before it enters the durable run archive.

The archive has one narrow job: preserve compact evidence that explains a run.
Machine-local process debris is discarded by ``archive.sh``. Rebuildable caches,
binary products, and raw profiler databases stay outside Git and are represented
by a compact content-addressed manifest.
"""

from __future__ import annotations

import argparse
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Iterable


class Retention(str, Enum):
    DURABLE = "durable"
    DISCARD = "discard"
    EXTERNAL = "external"


_DISCARD_DIRECTORY_NAMES = frozenset({"__pycache__", ".pytest_cache"})
_DISCARD_SUFFIXES = frozenset({".pid", ".pyc", ".pyo"})
_EXTERNAL_DIRECTORY_NAMES = frozenset(
    {
        ".torchinductor",
        ".triton",
        "cache-accepted",
        "cache-rollback",
        "fxgraph",
        "inductor-cache",
        "torch-compile-debug",
        "torchinductor-cache",
        "triton-cache",
    }
)
_EXTERNAL_SUFFIXES = (
    ".cubin",
    ".dylib",
    ".fatbin",
    ".ncu-rep",
    ".nsys-rep",
    ".o",
    ".pt",
    ".pth",
    ".safetensors",
    ".so",
    ".sqlite",
    ".sqlite3",
)


def classify_evidence_path(relative_path: Path) -> Retention:
    """Return the canonical retention class for a relative evidence path."""

    names = {part.casefold() for part in relative_path.parts}
    name = relative_path.name.casefold()
    if names & _DISCARD_DIRECTORY_NAMES or name.endswith(tuple(_DISCARD_SUFFIXES)):
        return Retention.DISCARD
    if names & _EXTERNAL_DIRECTORY_NAMES or name.endswith(_EXTERNAL_SUFFIXES):
        return Retention.EXTERNAL
    return Retention.DURABLE


def external_only_paths(root: Path) -> list[Path]:
    """Return minimal external-only paths, pruning classified directories."""

    violations: list[Path] = []
    for directory, names, files in os.walk(root):
        directory_path = Path(directory)
        kept_names: list[str] = []
        for name in sorted(names):
            candidate = directory_path / name
            relative = candidate.relative_to(root)
            if classify_evidence_path(relative) is Retention.EXTERNAL:
                violations.append(candidate)
            else:
                kept_names.append(name)
        names[:] = kept_names
        for name in sorted(files):
            candidate = directory_path / name
            relative = candidate.relative_to(root)
            if classify_evidence_path(relative) is Retention.EXTERNAL:
                violations.append(candidate)
    return violations


def check_roots(roots: Iterable[Path]) -> list[Path]:
    violations: list[Path] = []
    for root in roots:
        violations.extend(external_only_paths(root))
    return violations


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on external-only evidence")
    parser.add_argument("roots", nargs="+", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.check:
        _parser().error("--check is required")
    violations = check_roots(args.roots)
    if not violations:
        return 0
    print("FATAL: external-only evidence cannot enter the Git run archive:", file=sys.stderr)
    for path in violations:
        print(f"  {path}", file=sys.stderr)
    print(
        "store each object outside Git and archive a manifest containing its "
        "URI/content key, SHA-256, byte size, producer version, and reproduction command",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
