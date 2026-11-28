"""Canonical JSON and file hashing — shared by every receipt-writing lane.

These two helpers decide the bytes that receipts, manifests, and content
addresses are computed over, so they are a repository-wide contract rather
than an exporter detail. They lived in ``orchestrate/exporter/common.py``,
which forced the ecosystem-snapshot, optimization-intake, and SGLang-E2E
lanes to import the release exporter for two pure functions and made the
exporter unseverable from the campaign control plane.

``orchestrate.exporter.common`` re-exports both names, so exporter internals
are unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

__all__ = ["canonical_json_bytes", "sha256_file"]


def canonical_json_bytes(value: Any) -> bytes:
    """Return the stable JSON representation used for hashes and manifests."""
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
