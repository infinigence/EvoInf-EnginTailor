"""Read contained regular files for advisory experiment records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path: Path) -> str:
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("evidence must be a regular file")
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def contained_path(repo: Path, raw: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError("evidence path must be a repository-relative string")
    relative = PurePosixPath(raw)
    if relative.is_absolute() or str(relative) != raw or ".." in relative.parts:
        raise ValueError("noncanonical repository-relative path")
    path = repo.resolve() / raw
    if path.resolve() != path:
        raise ValueError("symbolic links are not planning evidence")
    return path


def read_json(path: Path) -> dict:
    metadata = path.stat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("planning JSON must be a regular file")
    if metadata.st_size > 2 * 1024 * 1024:
        raise ValueError("planning JSON exceeds 2 MiB")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("planning JSON must be an object")
    return value


def check_binding(repo: Path, binding: dict) -> Path:
    path = contained_path(repo, binding["path"])
    if file_sha(path) != binding["sha256"]:
        raise ValueError(f"evidence hash mismatch: {binding['path']}")
    if "size_bytes" in binding and path.stat().st_size != binding["size_bytes"]:
        raise ValueError(f"evidence size mismatch: {binding['path']}")
    return path


def evidence_binding(repo: Path, record: dict | None, *, check: bool) -> dict:
    if record is None:
        return {"status": "absent", "errors": []}
    if not check:
        return {"status": "not_checked", "errors": []}
    failures = []
    bindings = record.get("evidence")
    if not isinstance(bindings, list) or not bindings:
        return {"status": "invalid", "errors": [{"error": "missing evidence bindings"}]}
    for binding in bindings:
        try:
            check_binding(repo, binding)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({"path": binding.get("path") if isinstance(binding, dict) else None,
                             "error": str(exc)})
    return {"status": "invalid" if failures else "intact", "errors": failures}
