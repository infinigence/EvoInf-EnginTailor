"""Build and validate compact manifests for externally stored evidence.

The repository intentionally keeps large experiment outputs outside Git.  A
schema-v1 manifest makes that boundary auditable without requiring the
external mount to be present in CI.  Operators can additionally request byte
verification on a machine that has the mount.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


_SHA256 = re.compile(r"[0-9a-f]{64}")


class ExternalEvidenceError(ValueError):
    """Raised when an external-evidence manifest is not trustworthy."""


@dataclass(frozen=True)
class EvidenceSummary:
    artifact_root: Path
    artifact_count: int
    total_size_bytes: int
    verified_files: bool


def _canonical_absolute(raw: object, *, field: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ExternalEvidenceError(f"{field} must be a non-empty string")
    path = Path(raw)
    if not path.is_absolute():
        raise ExternalEvidenceError(f"{field} must be absolute: {raw!r}")
    normalized = Path(os.path.normpath(raw))
    if normalized != path:
        raise ExternalEvidenceError(f"{field} must be canonical: {raw!r}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_manifest_data(
    data: object,
    *,
    verify_files: bool = False,
) -> EvidenceSummary:
    """Validate one schema-v1 manifest, optionally checking external bytes."""
    if not isinstance(data, Mapping):
        raise ExternalEvidenceError("manifest must be a JSON object")
    if data.get("schema_version") != 1:
        raise ExternalEvidenceError("manifest schema_version must be 1")
    root = _canonical_absolute(data.get("artifact_root"), field="artifact_root")
    records = data.get("artifacts")
    if not isinstance(records, list) or not records:
        raise ExternalEvidenceError("artifacts must be a non-empty list")

    paths: list[str] = []
    total_size = 0
    for index, record in enumerate(records):
        field = f"artifacts[{index}]"
        if not isinstance(record, Mapping):
            raise ExternalEvidenceError(f"{field} must be an object")
        if set(record) != {"path", "size_bytes", "sha256"}:
            raise ExternalEvidenceError(
                f"{field} must contain only path, size_bytes, and sha256"
            )
        path = _canonical_absolute(record["path"], field=f"{field}.path")
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ExternalEvidenceError(
                f"{field}.path escapes artifact_root: {path}"
            ) from exc
        size = record["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ExternalEvidenceError(
                f"{field}.size_bytes must be a non-negative integer"
            )
        digest = record["sha256"]
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ExternalEvidenceError(
                f"{field}.sha256 must be a lowercase SHA-256 digest"
            )
        paths.append(str(path))
        total_size += size

        if verify_files:
            if path.is_symlink() or not path.is_file():
                raise ExternalEvidenceError(
                    f"external artifact is missing or not a regular file: {path}"
                )
            actual_size = path.stat().st_size
            if actual_size != size:
                raise ExternalEvidenceError(
                    f"external artifact size mismatch for {path}: "
                    f"expected {size}, actual {actual_size}"
                )
            actual_digest = _sha256(path)
            if actual_digest != digest:
                raise ExternalEvidenceError(
                    f"external artifact digest mismatch for {path}: "
                    f"expected {digest}, actual {actual_digest}"
                )

    if len(paths) != len(set(paths)):
        raise ExternalEvidenceError("artifact paths must be unique")
    return EvidenceSummary(
        artifact_root=root,
        artifact_count=len(records),
        total_size_bytes=total_size,
        verified_files=verify_files,
    )


def validate_manifest(
    manifest_path: Path,
    *,
    verify_files: bool = False,
) -> EvidenceSummary:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExternalEvidenceError(
            f"cannot read external-evidence manifest {manifest_path}: {exc}"
        ) from exc
    return validate_manifest_data(data, verify_files=verify_files)


def build_manifest(artifact_root: Path, output_path: Path) -> EvidenceSummary:
    """Seal every regular file below ``artifact_root`` into schema v1."""
    root = artifact_root.expanduser().resolve(strict=True)
    if not root.is_dir() or root.is_symlink():
        raise ExternalEvidenceError(
            f"artifact_root must be a real directory: {artifact_root}"
        )
    output = output_path.expanduser().resolve(strict=False)
    records: list[dict[str, object]] = []
    for path in sorted(root.rglob("*")):
        resolved = path.resolve(strict=False)
        if resolved == output:
            continue
        if path.is_symlink():
            raise ExternalEvidenceError(f"refusing symlinked artifact: {path}")
        if not path.is_file():
            continue
        records.append(
            {
                "path": str(resolved),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    if not records:
        raise ExternalEvidenceError(f"artifact_root contains no files: {root}")
    data = {
        "schema_version": 1,
        "artifact_root": str(root),
        "artifacts": records,
    }
    summary = validate_manifest_data(data, verify_files=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--verify-files", action="store_true")
    build = commands.add_parser("build")
    build.add_argument("artifact_root", type=Path)
    build.add_argument("output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "build":
            summary = build_manifest(args.artifact_root, args.output)
        else:
            summary = validate_manifest(
                args.manifest,
                verify_files=args.verify_files,
            )
    except ExternalEvidenceError as exc:
        raise SystemExit(f"external evidence: FAIL: {exc}") from exc
    print(
        "external evidence: PASS "
        f"artifacts={summary.artifact_count} "
        f"bytes={summary.total_size_bytes} "
        f"files_verified={str(summary.verified_files).lower()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
