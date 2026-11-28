#!/usr/bin/env python3
"""Generic discovery-review contract for inference optimization campaigns.

This module is intentionally runtime-neutral.  Network search produces one
or more immutable ecosystem snapshots; a human or manager then records an
explicit disposition for every discovered candidate.  Runtime adapters (for
example SGLang) may consume admitted candidates, but do not own discovery or
admission policy.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from orchestrate.ecosystem_snapshot import (
    DiscoveryTarget,
    EcosystemCandidate,
    EcosystemSnapshot,
    EcosystemSnapshotError,
    load_snapshot,
)
from orchestrate.canonical import canonical_json_bytes


SCHEMA_VERSION = 1
INTAKE_KIND = "enginetailor.optimization-intake"
SNAPSHOT_STAGES = {"broad", "focused"}
DECISION_STATES = {"admitted_for_trial", "rejected", "deferred"}

_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")


class OptimizationIntakeError(ValueError):
    """Discovery material or an admission decision is unsafe or ambiguous."""


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise OptimizationIntakeError(f"{label} must be a JSON object")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    detail: list[str] = []
    if missing:
        detail.append("missing " + ", ".join(missing))
    if extra:
        detail.append("unknown " + ", ".join(extra))
    raise OptimizationIntakeError(
        f"{label} fields are not exact: {'; '.join(detail)}"
    )


def _string(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise OptimizationIntakeError(f"{label} must be a string")
    if "\0" in value or any(ord(character) < 32 for character in value):
        raise OptimizationIntakeError(f"{label} contains a control character")
    return value


def _utc_timestamp(value: Any, label: str) -> tuple[str, dt.datetime]:
    text = _string(value, label)
    if not text.endswith("Z"):
        raise OptimizationIntakeError(f"{label} must be an RFC3339 UTC timestamp")
    try:
        parsed = dt.datetime.fromisoformat(text[:-1] + "+00:00")
    except ValueError as exc:
        raise OptimizationIntakeError(f"{label} is not a valid timestamp") from exc
    if parsed.tzinfo != dt.timezone.utc:
        raise OptimizationIntakeError(f"{label} must be UTC")
    return text, parsed


def _artifact_path(value: Any, label: str) -> str:
    text = _string(value, label)
    path = Path(text)
    if path.is_absolute():
        if str(path) != text:
            raise OptimizationIntakeError(f"{label} must be normalized")
        return text
    posix = PurePosixPath(text)
    if (
        "\\" in text
        or posix.as_posix() != text
        or any(part in {"", ".", ".."} for part in posix.parts)
    ):
        raise OptimizationIntakeError(
            f"{label} must be a normalized relative path or an absolute path"
        )
    return text


@dataclass(frozen=True)
class ArtifactPin:
    path: str
    sha256: str

    @classmethod
    def from_dict(cls, value: Any, *, label: str) -> "ArtifactPin":
        data = _mapping(value, label)
        _exact_keys(data, {"path", "sha256"}, label)
        digest = _string(data["sha256"], f"{label}.sha256")
        if not _HEX64_RE.fullmatch(digest):
            raise OptimizationIntakeError(f"{label}.sha256 must be lowercase 64-hex")
        return cls(
            path=_artifact_path(data["path"], f"{label}.path"),
            sha256=digest,
        )

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        relative_to: str | Path | None = None,
    ) -> "ArtifactPin":
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        try:
            source = candidate.resolve(strict=True)
        except OSError as exc:
            raise OptimizationIntakeError(f"artifact does not exist: {path}") from exc
        if source != candidate or candidate.is_symlink() or not source.is_file():
            raise OptimizationIntakeError(f"artifact must be a canonical regular file: {path}")
        stored = str(source)
        if relative_to is not None:
            base = Path(relative_to).resolve(strict=True)
            try:
                stored = source.relative_to(base).as_posix()
            except ValueError as exc:
                raise OptimizationIntakeError(
                    f"artifact is outside relative base {base}: {source}"
                ) from exc
        return cls(stored, hashlib.sha256(source.read_bytes()).hexdigest())

    def resolve(self, base_dir: str | Path | None = None) -> Path:
        path = Path(self.path)
        if not path.is_absolute():
            if base_dir is None:
                raise OptimizationIntakeError(
                    f"relative artifact pin requires an intake base directory: {self.path}"
                )
            path = Path(base_dir) / path
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise OptimizationIntakeError(f"pinned artifact does not exist: {path}") from exc
        if resolved != path.absolute() or path.is_symlink() or not resolved.is_file():
            raise OptimizationIntakeError(
                f"pinned artifact must be a canonical regular file: {path}"
            )
        return resolved

    def verify(self, base_dir: str | Path | None = None) -> Path:
        resolved = self.resolve(base_dir)
        actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if actual != self.sha256:
            raise OptimizationIntakeError(
                f"artifact SHA-256 mismatch for {resolved}: {actual} != {self.sha256}"
            )
        return resolved

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class SnapshotPin:
    stage: str
    artifact: ArtifactPin

    @classmethod
    def from_dict(cls, value: Any, *, index: int) -> "SnapshotPin":
        label = f"snapshots[{index}]"
        data = _mapping(value, label)
        _exact_keys(data, {"stage", "path", "sha256"}, label)
        stage = _string(data["stage"], f"{label}.stage")
        if stage not in SNAPSHOT_STAGES:
            raise OptimizationIntakeError(
                f"{label}.stage must be one of {sorted(SNAPSHOT_STAGES)}"
            )
        return cls(
            stage=stage,
            artifact=ArtifactPin.from_dict(
                {"path": data["path"], "sha256": data["sha256"]},
                label=label,
            ),
        )

    def to_dict(self) -> dict[str, str]:
        return {"stage": self.stage, **self.artifact.to_dict()}


@dataclass(frozen=True)
class CandidateDecision:
    candidate_id: str
    status: str
    reason: str
    evidence: tuple[ArtifactPin, ...]

    @classmethod
    def from_dict(cls, value: Any, *, index: int) -> "CandidateDecision":
        label = f"decisions[{index}]"
        data = _mapping(value, label)
        _exact_keys(data, {"candidate_id", "status", "reason", "evidence"}, label)
        candidate_id = _string(data["candidate_id"], f"{label}.candidate_id")
        if not _ID_RE.fullmatch(candidate_id):
            raise OptimizationIntakeError(
                f"{label}.candidate_id must be a safe lowercase identifier"
            )
        status = _string(data["status"], f"{label}.status")
        if status not in DECISION_STATES:
            raise OptimizationIntakeError(
                f"{label}.status must be one of {sorted(DECISION_STATES)}"
            )
        raw_evidence = data["evidence"]
        if not isinstance(raw_evidence, list):
            raise OptimizationIntakeError(f"{label}.evidence must be a list")
        evidence = tuple(
            ArtifactPin.from_dict(item, label=f"{label}.evidence[{item_index}]")
            for item_index, item in enumerate(raw_evidence)
        )
        if len({(item.path, item.sha256) for item in evidence}) != len(evidence):
            raise OptimizationIntakeError(f"{label}.evidence contains a duplicate")
        if status == "admitted_for_trial" and not evidence:
            raise OptimizationIntakeError(
                f"{label}: admitted candidate requires pinned review evidence"
            )
        return cls(
            candidate_id=candidate_id,
            status=status,
            reason=_string(data["reason"], f"{label}.reason"),
            evidence=evidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "reason": self.reason,
            "evidence": [item.to_dict() for item in self.evidence],
        }


@dataclass(frozen=True)
class OptimizationIntake:
    target: DiscoveryTarget
    snapshots: tuple[SnapshotPin, ...]
    reviewed_at: str
    decisions: tuple[CandidateDecision, ...]
    _base_dir: str = field(default="", compare=False, repr=False)
    _candidates: tuple[EcosystemCandidate, ...] = field(
        default=(), compare=False, repr=False
    )

    @classmethod
    def from_dict(
        cls,
        value: Any,
        *,
        base_dir: str | Path | None = None,
        validate_artifacts: bool = False,
    ) -> "OptimizationIntake":
        data = _mapping(value, "intake")
        fields = {
            "schema_version",
            "kind",
            "target",
            "snapshots",
            "reviewed_at",
            "decisions",
        }
        _exact_keys(data, fields, "intake")
        if data["schema_version"] != SCHEMA_VERSION or data["kind"] != INTAKE_KIND:
            raise OptimizationIntakeError("unsupported optimization intake kind/version")
        raw_snapshots = data["snapshots"]
        if not isinstance(raw_snapshots, list) or not raw_snapshots:
            raise OptimizationIntakeError("snapshots must be a non-empty list")
        snapshots = tuple(
            SnapshotPin.from_dict(item, index=index)
            for index, item in enumerate(raw_snapshots)
        )
        if snapshots[0].stage != "broad":
            raise OptimizationIntakeError("snapshots must begin with the broad search")
        if sum(item.stage == "broad" for item in snapshots) != 1:
            raise OptimizationIntakeError("intake requires exactly one broad snapshot")
        pins = [(item.artifact.path, item.artifact.sha256) for item in snapshots]
        if len(set(pins)) != len(pins):
            raise OptimizationIntakeError("snapshots contains a duplicate artifact pin")
        raw_decisions = data["decisions"]
        if not isinstance(raw_decisions, list):
            raise OptimizationIntakeError("decisions must be a list")
        decisions = tuple(
            CandidateDecision.from_dict(item, index=index)
            for index, item in enumerate(raw_decisions)
        )
        ids = [item.candidate_id for item in decisions]
        if len(set(ids)) != len(ids):
            raise OptimizationIntakeError("decisions contains a duplicate candidate_id")
        reviewed_at, _ = _utc_timestamp(data["reviewed_at"], "reviewed_at")
        intake = cls(
            target=DiscoveryTarget.from_dict(data["target"]),
            snapshots=snapshots,
            reviewed_at=reviewed_at,
            decisions=decisions,
            _base_dir=str(Path(base_dir).resolve()) if base_dir is not None else "",
        )
        if validate_artifacts:
            return intake.validate_artifacts(base_dir)
        return intake

    def validate_artifacts(
        self,
        base_dir: str | Path | None = None,
    ) -> "OptimizationIntake":
        base = Path(base_dir or self._base_dir).resolve() if (base_dir or self._base_dir) else None
        _, reviewed = _utc_timestamp(self.reviewed_at, "reviewed_at")
        ordered_candidates: dict[str, EcosystemCandidate] = {}
        identities: dict[str, tuple[str, str, str, str, str]] = {}
        for pin in self.snapshots:
            path = pin.artifact.verify(base)
            try:
                snapshot = load_snapshot(path, expected_sha256=pin.artifact.sha256)
            except (OSError, EcosystemSnapshotError) as exc:
                raise OptimizationIntakeError(str(exc)) from exc
            if snapshot.target != self.target:
                raise OptimizationIntakeError(
                    f"{pin.stage} snapshot target does not match intake target"
                )
            _, generated = _utc_timestamp(snapshot.generated_at, "snapshot.generated_at")
            _, expires = _utc_timestamp(snapshot.expires_at, "snapshot.expires_at")
            if not generated <= reviewed < expires:
                raise OptimizationIntakeError(
                    "reviewed_at must fall inside every snapshot validity window"
                )
            for candidate in snapshot.candidates:
                identity = (
                    candidate.name,
                    candidate.repository,
                    candidate.revision,
                    candidate.role,
                    candidate.license_spdx,
                )
                previous = identities.get(candidate.candidate_id)
                if previous is not None and previous != identity:
                    raise OptimizationIntakeError(
                        f"candidate {candidate.candidate_id!r} has conflicting immutable identity"
                    )
                identities[candidate.candidate_id] = identity
                ordered_candidates[candidate.candidate_id] = candidate

        decision_ids = {item.candidate_id for item in self.decisions}
        candidate_ids = set(ordered_candidates)
        missing = sorted(candidate_ids - decision_ids)
        unknown = sorted(decision_ids - candidate_ids)
        if missing:
            raise OptimizationIntakeError(
                "every discovered candidate requires a decision; missing: "
                + ", ".join(missing)
            )
        if unknown:
            raise OptimizationIntakeError(
                "decisions reference unknown candidates: " + ", ".join(unknown)
            )
        for decision in self.decisions:
            candidate = ordered_candidates[decision.candidate_id]
            if decision.status == "admitted_for_trial":
                if candidate.fit_status not in {"compatible", "plausible"}:
                    raise OptimizationIntakeError(
                        f"candidate {candidate.candidate_id!r} cannot be admitted with "
                        f"fit_status={candidate.fit_status!r}"
                    )
                if not candidate.evidence_urls:
                    raise OptimizationIntakeError(
                        f"candidate {candidate.candidate_id!r} lacks primary-source evidence"
                    )
            for evidence in decision.evidence:
                evidence.verify(base)
        return OptimizationIntake(
            target=self.target,
            snapshots=self.snapshots,
            reviewed_at=self.reviewed_at,
            decisions=self.decisions,
            _base_dir=str(base) if base is not None else "",
            _candidates=tuple(ordered_candidates.values()),
        )

    @property
    def candidates(self) -> dict[str, EcosystemCandidate]:
        if not self._candidates:
            if self.decisions:
                raise OptimizationIntakeError(
                    "intake artifacts have not been validated; use load_intake()"
                )
            return {}
        return {item.candidate_id: item for item in self._candidates}

    @property
    def admitted(self) -> dict[str, EcosystemCandidate]:
        candidates = self.candidates
        return {
            decision.candidate_id: candidates[decision.candidate_id]
            for decision in self.decisions
            if decision.status == "admitted_for_trial"
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": INTAKE_KIND,
            "target": self.target.to_dict(),
            "snapshots": [item.to_dict() for item in self.snapshots],
            "reviewed_at": self.reviewed_at,
            "decisions": [item.to_dict() for item in self.decisions],
        }


def canonical_intake_bytes(intake: OptimizationIntake) -> bytes:
    return canonical_json_bytes(intake.to_dict())


def intake_sha256(intake: OptimizationIntake) -> str:
    return hashlib.sha256(canonical_intake_bytes(intake)).hexdigest()


def load_intake(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> OptimizationIntake:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        source = candidate.resolve(strict=True)
    except OSError as exc:
        raise OptimizationIntakeError(f"optimization intake does not exist: {path}") from exc
    if source != candidate or candidate.is_symlink() or not source.is_file():
        raise OptimizationIntakeError(
            f"optimization intake must be a canonical regular file: {candidate}"
        )
    raw = source.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise OptimizationIntakeError(
            f"optimization intake SHA-256 mismatch: {actual} != {expected_sha256}"
        )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OptimizationIntakeError(f"invalid optimization intake JSON: {source}") from exc
    intake = OptimizationIntake.from_dict(
        payload,
        base_dir=source.parent,
        validate_artifacts=True,
    )
    if require_canonical and raw != canonical_intake_bytes(intake):
        raise OptimizationIntakeError("optimization intake is not canonical JSON")
    return intake


def write_intake(path: str | Path, intake: OptimizationIntake) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise OptimizationIntakeError(
            f"refusing to overwrite optimization intake: {destination}"
        )
    validated = intake.validate_artifacts(destination.parent)
    content = canonical_intake_bytes(validated)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return hashlib.sha256(content).hexdigest()


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intake", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument(
        "--canonical-output",
        type=Path,
        help="validate a draft and write canonical JSON to a new path",
    )
    args = parser.parse_args(argv)
    try:
        intake = load_intake(
            args.intake,
            expected_sha256=args.sha256,
            require_canonical=args.canonical_output is None,
        )
        digest = intake_sha256(intake)
        if args.canonical_output is not None:
            digest = write_intake(args.canonical_output, intake)
    except (OSError, OptimizationIntakeError) as exc:
        print(f"OPTIMIZATION INTAKE FAIL: {exc}", file=os.sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "sha256": digest,
                "snapshot_count": len(intake.snapshots),
                "candidate_count": len(intake.candidates),
                "admitted_for_trial": sorted(intake.admitted),
                "canonical_output": (
                    str(args.canonical_output) if args.canonical_output else ""
                ),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
