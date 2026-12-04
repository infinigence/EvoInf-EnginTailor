#!/usr/bin/env python3
"""Stage the recoverable bytes of a Clef protocol's DATA_ROOT (zero-device).

The registered Clef gate reads every hash-bound input from ``DATA_ROOT``, not
from the checkout.  Two of the three groups can be materialised without the
device:

* the 15 target files that live unmodified in this repository are
  byte-identical to the protocol's ``BINDINGS``;
* ``timing-suite.json`` and ``PERFORMANCE-SHARE-v3.md`` can be recovered from
  the m1pro campaign checkout when ``--archive`` points at it.

The remaining 12 bindings (the m1pro ``tokenization.json``, the scrubbed
``SOURCES.json``, seven M4 bootstrap manifests/scripts and three frozen
stock-corpus files) are either device-produced or path-scrubbed and are not
recoverable at their pinned digest from this repository; recreating them needs
the device run and an owner-reviewed BINDINGS update.
This tool copies only bytes whose SHA-256 equals the protocol's pinned value,
never overwrites a different file, and then prints exactly what is still
missing.  It does not import MLX, load a model, take a lock or measure.

Usage::

    python scripts/stage_clef_data_root.py \
        --root $DATA/clef-m4 \
        --archive $HOME/Agent4Kernel/EngineTailor \
        --apply

    python scripts/stage_clef_data_root.py --root $DATA/clef-m4   # dry run

``--root`` defaults to the selected protocol's ``DATA_ROOT`` and ``--archive``
is optional (without it the campaign copies are reported missing).  Exit codes:
0 when the root holds every planned file, 1 when some are missing or a
destination conflicts, 2 for usage errors.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from enginetailor.models.clef_flash.explore_gate import (  # noqa: E402
    PERFORMANCE_AMENDMENT_SHA256,
    TIMING_SHA256,
)
from enginetailor.models.clef_flash.protocol_contract import PROTOCOLS  # noqa: E402

M1PRO_CAMPAIGN = "campaigns/clef-flash9b-m1pro-mlx-12h-20261010"
# The m1pro tokenization.json, the path-scrubbed SOURCES.json, and the seven
# M4 bootstrap manifests plus three frozen stock-corpus files cannot be staged
# at their pinned digest from this repository: the first two were scrubbed for
# publication and the rest were produced on the device.  They stay in BINDINGS
# as hash pins, but the staging plan omits them and main() reports the gap.
UNRECOVERABLE = (
    "campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/tokenization.json",
    "targets/clef-flash9b-4bit-m1pro-text-b1-4k/SOURCES.json",
    "campaigns/clef-flash9b-m4-ane-20261018/bootstrap/environment.json",
    "campaigns/clef-flash9b-m4-ane-20261018/bootstrap/freeze-stock.py",
    "campaigns/clef-flash9b-m4-ane-20261018/bootstrap/lock-requirements.py",
    "campaigns/clef-flash9b-m4-ane-20261018/bootstrap/pin-environment.py",
    "campaigns/clef-flash9b-m4-ane-20261018/bootstrap/pin-snapshot-inventory.py",
    "campaigns/clef-flash9b-m4-ane-20261018/bootstrap/requirements.lock.txt",
    "campaigns/clef-flash9b-m4-ane-20261018/bootstrap/snapshot-inventory.json",
    "campaigns/clef-flash9b-m4-ane-20261018/original/identity.json",
    "campaigns/clef-flash9b-m4-ane-20261018/original/manifest.json",
    "campaigns/clef-flash9b-m4-ane-20261018/original/outputs.jsonl",
)


@dataclass(frozen=True)
class Item:
    """One destination file, its pinned digest and the places it may come from."""

    relative: str
    sha256: str
    sources: tuple[Path, ...]
    binding: bool


@dataclass(frozen=True)
class Outcome:
    item: Item
    status: str  # present | staged | would-stage | missing | conflict
    source: Path | None = None
    detail: str = ""


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def _verified_source(item: Item) -> Path | None:
    for candidate in item.sources:
        if candidate.is_file() and digest(candidate) == item.sha256:
            return candidate
    return None


def plan(protocol: str, repo: Path, archive: Path | None) -> list[Item]:
    """The full destination set for ``protocol``, recoverable sources included."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown Clef protocol {protocol!r}; known: {sorted(PROTOCOLS)}")
    profile = PROTOCOLS[protocol]
    campaign = "campaigns/" + profile["CAMPAIGN"]
    items = []
    for relative, expected in sorted(profile["BINDINGS"].items()):
        if relative in UNRECOVERABLE:
            continue
        sources = [repo / relative]
        if archive is not None:
            sources.append(archive / relative)
        items.append(Item(relative, expected, tuple(sources), True))
    pinned = (
        (f"{campaign}/bootstrap/timing-suite.json", TIMING_SHA256,
         f"{M1PRO_CAMPAIGN}/bootstrap/timing-suite.json"),
        (f"{campaign}/amendments/PERFORMANCE-SHARE-v3.md", PERFORMANCE_AMENDMENT_SHA256,
         f"{M1PRO_CAMPAIGN}/amendments/PERFORMANCE-SHARE-v3.md"),
    )
    for relative, expected, source_relative in pinned:
        sources = [repo / relative]
        if archive is not None:
            sources.insert(0, archive / source_relative)
            sources.append(archive / relative)
        items.append(Item(relative, expected, tuple(sources), False))
    return items


def stage(items: list[Item], root: Path, *, apply: bool) -> list[Outcome]:
    """Verify or copy each item under ``root``. Never overwrite a different file."""
    outcomes = []
    for item in items:
        destination = root / item.relative
        if destination.exists():
            if destination.is_file() and digest(destination) == item.sha256:
                outcomes.append(Outcome(item, "present", destination))
            else:
                outcomes.append(Outcome(item, "conflict", destination,
                                        "destination exists with different bytes; left untouched"))
            continue
        source = _verified_source(item)
        if source is None:
            outcomes.append(Outcome(item, "missing"))
            continue
        if not apply:
            outcomes.append(Outcome(item, "would-stage", source))
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if digest(destination) != item.sha256:
            outcomes.append(Outcome(item, "conflict", source, "copied bytes failed verification"))
            continue
        outcomes.append(Outcome(item, "staged", source))
    return outcomes


def summarize(items: list[Item], outcomes: list[Outcome], root: Path) -> str:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    lines = [f"root: {root}",
             f"{len(items)} planned files: "
             + ", ".join(f"{status} {count}" for status, count in sorted(counts.items()))]
    recoverable = [outcome for outcome in outcomes
                   if outcome.status in {"would-stage", "staged", "present"}]
    lines.append(f"{len(recoverable)} file(s) with verified bytes:")
    for outcome in recoverable:
        lines.append(f"  {outcome.status:<12} {outcome.item.relative}")
    blocked = [outcome for outcome in outcomes if outcome.status in {"missing", "conflict"}]
    if blocked:
        lines.append(f"{len(blocked)} file(s) still need a device freeze or an owner decision:")
        for outcome in blocked:
            reason = outcome.detail or "no source in this checkout or archive matches the pinned SHA-256"
            lines.append(f"  {outcome.status:<12} {outcome.item.relative} — {reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default="m4", help="protocol key (default: m4)")
    parser.add_argument("--root", type=Path,
                        help="DATA_ROOT to fill (default: the protocol's configured root)")
    parser.add_argument("--archive", type=Path,
                        help="old checkout holding the recoverable campaign copies")
    parser.add_argument("--apply", action="store_true",
                        help="copy verified bytes (default: report only)")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT,
                        help="repository checkout (default: this checkout)")
    args = parser.parse_args(argv)

    if args.protocol not in PROTOCOLS:
        print(f"unknown protocol {args.protocol!r}; known: {sorted(PROTOCOLS)}", file=sys.stderr)
        return 2
    root = (args.root or Path(PROTOCOLS[args.protocol]["DATA_ROOT"])).expanduser().resolve()
    archive = args.archive.expanduser().resolve() if args.archive else None
    if archive is not None and not archive.is_dir():
        print(f"archive is not a directory: {archive}", file=sys.stderr)
        return 2
    if not args.repo.is_dir():
        print(f"repository is not a directory: {args.repo}", file=sys.stderr)
        return 2

    items = plan(args.protocol, args.repo.resolve(), archive)
    outcomes = stage(items, root, apply=args.apply)
    print(summarize(items, outcomes, root))
    recoverable = len(items)
    pinned = len(PROTOCOLS[args.protocol]["BINDINGS"])
    if pinned > recoverable:
        print(f"{pinned - recoverable} pinned binding(s) are device-produced or path-scrubbed "
              "and are not recoverable from this checkout; see UNRECOVERABLE in this script.")
    return 0 if all(outcome.status in {"present", "staged", "would-stage"} for outcome in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
