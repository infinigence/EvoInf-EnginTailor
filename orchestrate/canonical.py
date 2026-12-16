"""Shared JSON validation, serialization and file hashing for public records.

Each caller owns its field set, artifact rules and domain-specific errors.
The exporter also exposes canonical_json_bytes and sha256_file through common.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = ["JsonContract", "atomic_write_bytes", "canonical_json_bytes", "sha256_file"]


@dataclass(frozen=True)
class JsonContract:
    """Common record checks with the owning format's label and exception type."""

    label: str
    error: type[ValueError]

    def mapping(self, value: Any, label: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise self.error(f"{label} must be a JSON object")
        return value

    def exact_keys(self, value: Mapping[str, Any], expected: set[str], label: str) -> None:
        actual = set(value)
        if actual == expected:
            return
        detail = []
        if missing := expected - actual:
            detail.append("missing " + ", ".join(sorted(missing)))
        if extra := actual - expected:
            detail.append("unknown " + ", ".join(sorted(extra)))
        raise self.error(f"{label} fields are not exact: {'; '.join(detail)}")

    def string(self, value: Any, label: str, *, allow_empty: bool = False) -> str:
        if not isinstance(value, str) or (not value and not allow_empty):
            raise self.error(f"{label} must be a string")
        if any(ord(character) < 32 for character in value):
            raise self.error(f"{label} contains a control character")
        return value

    def utc_timestamp(self, value: Any, label: str) -> tuple[str, dt.datetime]:
        text = self.string(value, label)
        if not text.endswith("Z"):
            raise self.error(f"{label} must be an RFC3339 UTC timestamp")
        try:
            parsed = dt.datetime.fromisoformat(text[:-1] + "+00:00")
        except ValueError as exc:
            raise self.error(f"{label} is not a valid timestamp") from exc
        if parsed.tzinfo != dt.timezone.utc:
            raise self.error(f"{label} must be UTC")
        return text, parsed

    def read(self, source: Path, expected_sha256: str | None) -> tuple[bytes, Any]:
        """Check the exact input before decoding. Callers verify the canonical encoding."""
        raw = source.read_bytes()
        if expected_sha256 is not None:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != expected_sha256:
                raise self.error(f"{self.label} SHA-256 mismatch: {actual} != {expected_sha256}")
        try:
            return raw, json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise self.error(f"invalid {self.label} JSON: {source}") from exc


def atomic_write_bytes(destination: Path, content: bytes) -> None:
    """Replace a file only after its entire payload is flushed to disk."""
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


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
