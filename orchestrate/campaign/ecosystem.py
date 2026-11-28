"""Bind one generic optimization intake to a campaign.

Legacy campaigns remain readable with policy version 0.  Policy version 1 is
fail-closed: dispatch is legal only while the registered intake file and all
of its nested discovery/review pins still validate byte-for-byte.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path, PurePosixPath
from typing import Any

from orchestrate.optimization_intake import (
    OptimizationIntake,
    OptimizationIntakeError,
    load_intake,
)

from . import state as _state


_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")


def _repo_path(path: str | Path, repo_root: str | Path) -> tuple[Path, str]:
    try:
        root = Path(repo_root).resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"repository root does not exist: {repo_root}") from exc
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        source = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"optimization intake does not exist: {candidate}") from exc
    if source != candidate.absolute() or candidate.is_symlink() or not source.is_file():
        raise ValueError(f"optimization intake must be a canonical file: {source}")
    try:
        relative = source.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"optimization intake must live inside the repository: {source}"
        ) from exc
    parsed = PurePosixPath(relative)
    if parsed.as_posix() != relative or any(part in {"", ".", ".."} for part in parsed.parts):
        raise ValueError(f"optimization intake path is not normalized: {relative}")
    return source, relative


def _record(
    intake: OptimizationIntake,
    *,
    relative_path: str,
    sha256: str,
) -> dict[str, Any]:
    return {
        "path": relative_path,
        "sha256": sha256,
        "target": intake.target.to_dict(),
        "reviewed_at": intake.reviewed_at,
        "snapshots": [
            {
                "stage": item.stage,
                "sha256": item.artifact.sha256,
            }
            for item in intake.snapshots
        ],
        "admitted_candidate_ids": sorted(intake.admitted),
        "registered_utc": _state.utcnow(),
    }


def _require_nested_material_in_repo(
    intake: OptimizationIntake,
    *,
    intake_path: Path,
    repo_root: str | Path,
) -> None:
    root = Path(repo_root).resolve(strict=True)
    artifacts = [item.artifact for item in intake.snapshots]
    artifacts.extend(
        evidence
        for decision in intake.decisions
        for evidence in decision.evidence
    )
    for artifact in artifacts:
        try:
            resolved = artifact.resolve(intake_path.parent)
            resolved.relative_to(root)
        except (OptimizationIntakeError, ValueError) as exc:
            raise ValueError(
                "campaign intake material must live inside the repository: "
                f"{artifact.path}"
            ) from exc


def register(
    state: _state.CampaignState,
    path: str | Path,
    *,
    repo_root: str | Path = _state.REPO,
    expected_sha256: str | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    """Validate and register an intake, upgrading the campaign to policy v1."""
    if state.running_tasks():
        raise ValueError("cannot replace campaign intake while tasks are active")
    source, relative = _repo_path(path, repo_root)
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if expected_sha256 is not None:
        if not _HEX64_RE.fullmatch(expected_sha256):
            raise ValueError("expected optimization intake SHA-256 must be lowercase 64-hex")
        if actual != expected_sha256:
            raise ValueError(
                f"optimization intake SHA-256 mismatch: {actual} != {expected_sha256}"
            )
    try:
        intake = load_intake(source, expected_sha256=actual)
    except (OSError, OptimizationIntakeError) as exc:
        raise ValueError(str(exc)) from exc
    _require_nested_material_in_repo(
        intake,
        intake_path=source,
        repo_root=repo_root,
    )
    previous = state.optimization_intake
    if previous:
        same = previous.get("path") == relative and previous.get("sha256") == actual
        if same:
            verify(state, repo_root=repo_root)
            return previous
        if not replace:
            raise ValueError(
                "campaign already has a different optimization intake; use --replace"
            )
    record = _record(intake, relative_path=relative, sha256=actual)
    state.ecosystem_policy_version = 1
    state.optimization_intake = record
    state.invalidate_frontier()
    return record


def verify(
    state: _state.CampaignState,
    *,
    repo_root: str | Path = _state.REPO,
) -> OptimizationIntake | None:
    """Return the current validated intake, or ``None`` for legacy policy v0."""
    if state.ecosystem_policy_version < 1:
        return None
    record = state.optimization_intake
    if not isinstance(record, dict) or not record:
        raise ValueError(
            "campaign requires a registered optimization intake before dispatch"
        )
    required = {
        "path",
        "sha256",
        "target",
        "reviewed_at",
        "snapshots",
        "admitted_candidate_ids",
        "registered_utc",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(
            "campaign optimization intake record is incomplete: " + ", ".join(missing)
        )
    digest = str(record["sha256"])
    if not _HEX64_RE.fullmatch(digest):
        raise ValueError("campaign optimization intake SHA-256 is invalid")
    source, relative = _repo_path(str(record["path"]), repo_root)
    if relative != record["path"]:
        raise ValueError("campaign optimization intake path is not canonical")
    try:
        intake = load_intake(source, expected_sha256=digest)
    except (OSError, OptimizationIntakeError) as exc:
        raise ValueError(str(exc)) from exc
    _require_nested_material_in_repo(
        intake,
        intake_path=source,
        repo_root=repo_root,
    )
    expected = _record(intake, relative_path=relative, sha256=digest)
    expected["registered_utc"] = record["registered_utc"]
    if record != expected:
        raise ValueError("campaign optimization intake summary does not match pinned file")
    return intake


def materialize(
    state: _state.CampaignState,
    destination_root: str | Path,
    *,
    repo_root: str | Path = _state.REPO,
) -> list[str]:
    """Copy the registered, hash-verified intake closure into a task worktree.

    Target ecosystem inputs are intentionally excluded from the reusable base
    projection.  A task still needs those immutable inputs when its compiled
    contract is independently replayed inside the task worktree.  Materialize
    only the registered intake and the artifact pins it names; never copy an
    entire target directory or infer additional inputs.
    """
    intake = verify(state, repo_root=repo_root)
    if intake is None:
        return []

    root = Path(repo_root).resolve(strict=True)
    destination = Path(destination_root).resolve(strict=True)
    intake_path, _ = _repo_path(str(state.optimization_intake["path"]), root)
    artifacts = [item.artifact for item in intake.snapshots]
    artifacts.extend(
        evidence
        for decision in intake.decisions
        for evidence in decision.evidence
    )
    sources = [intake_path]
    sources.extend(artifact.verify(intake_path.parent) for artifact in artifacts)

    materialized: list[str] = []
    for source in sources:
        relative = source.relative_to(root)
        relative_name = relative.as_posix()
        target = destination / relative
        if target.exists():
            if target.is_symlink() or not target.is_file():
                raise ValueError(
                    f"ecosystem material destination is not a regular file: {target}"
                )
            if target.read_bytes() != source.read_bytes():
                raise ValueError(
                    f"ecosystem material destination differs from registered input: {target}"
                )
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        materialized.append(relative_name)
    return sorted(set(materialized))


def binding(state: _state.CampaignState) -> dict[str, Any] | None:
    """Return the task-facing immutable subset of a registered state record."""
    if state.ecosystem_policy_version < 1:
        return None
    record = state.optimization_intake
    if not record:
        return None
    return {
        "path": record.get("path"),
        "sha256": record.get("sha256"),
        "admitted_candidate_ids": list(record.get("admitted_candidate_ids", [])),
    }
