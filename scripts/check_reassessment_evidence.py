#!/usr/bin/env python3
"""Check that a data root holds the archived m4 Clef campaign evidence.

The reassessment suites in tests/test_clef_reassessment_runtime.py reassess
the archived clef-flash9b-m4-ane-20261018 round against its real frozen
evidence. That evidence is a campaign record and stays on the producing host
(docs/ARCHIVE.md, docs/gates-host-checks.md); this script lets the operator of
that host verify a candidate root before pointing
ENGINETAILOR_CLEF_REASSESSMENT_ROOT at it.

Usage:
    python scripts/check_reassessment_evidence.py [root]

`root` defaults to $ENGINETAILOR_CLEF_REASSESSMENT_ROOT. Exits 0 when every
pinned evidence file is present with its bound sha256 and the reassessment
builder exists; prints each missing or changed file and exits 1 otherwise.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from enginetailor.models.clef_flash.protocol_contract import PROTOCOLS  # noqa: E402

CAMPAIGN = "campaigns/clef-flash9b-m4-ane-20261018"
BUILDER = CAMPAIGN + "/reassessment-v3/build_manifest.py"


def main(argv):
    root = Path(argv[1]).expanduser() if len(argv) > 1 else None
    if root is None:
        value = os.environ.get("ENGINETAILOR_CLEF_REASSESSMENT_ROOT")
        if not value:
            print("no root given: pass it as an argument or set "
                  "ENGINETAILOR_CLEF_REASSESSMENT_ROOT", file=sys.stderr)
            return 2
        root = Path(value).expanduser()
    if not root.is_dir():
        print(f"root is not a directory: {root}", file=sys.stderr)
        return 1
    failures = []
    for relative, expected in sorted(PROTOCOLS["m4"]["BINDINGS"].items()):
        path = root / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
            continue
        import hashlib
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            failures.append(f"sha256 changed: {relative}")
    builder = root / BUILDER
    if not builder.is_file():
        failures.append(f"missing: {BUILDER}")
    if failures:
        print(f"root {root} cannot back the reassessment suites:")
        for failure in failures:
            print("  " + failure)
        return 1
    print(f"root {root} holds the pinned m4 campaign evidence "
          f"({len(PROTOCOLS['m4']['BINDINGS'])} bindings + reassessment builder)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
