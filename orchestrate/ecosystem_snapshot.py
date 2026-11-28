#!/usr/bin/env python3
"""Canonical, advisory ecosystem discovery records for optimization targets.

The network/agent layer may discover projects, but it must serialize what it
found through this module before review.  A snapshot records search facts only;
it never selects a backend.  Review and admission are deliberately isolated in
the generic :mod:`orchestrate.optimization_intake` contract.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from orchestrate.canonical import canonical_json_bytes


SCHEMA_VERSION = 2
SNAPSHOT_KIND = "enginetailor.ecosystem-snapshot"
COVERAGE_STATES = {"complete", "partial", "offline", "no_match"}
FIT_STATES = {"compatible", "plausible", "incompatible", "unverified"}
ROLES = {
    "runtime",
    "runtime_extension",
    "compiler",
    "scheduler",
    "memory_management",
    "graph_optimizer",
    "kernel_library",
    "kernel_dsl",
    "communication",
    "quantization",
    "model_implementation",
    "model_converter",
    "benchmark",
}

_HEX40_RE = re.compile(r"[0-9a-f]{40}\Z")
_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")
_SPDX_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*(?: OR [A-Za-z0-9.+-]+)*\Z")


class EcosystemSnapshotError(ValueError):
    """A discovery record is mutable, ambiguous, or structurally invalid."""


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EcosystemSnapshotError(f"{label} must be a JSON object")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    detail = []
    if missing:
        detail.append("missing " + ", ".join(missing))
    if extra:
        detail.append("unknown " + ", ".join(extra))
    raise EcosystemSnapshotError(f"{label} fields are not exact: {'; '.join(detail)}")


def _string(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise EcosystemSnapshotError(f"{label} must be a string")
    if "\0" in value or any(ord(character) < 32 for character in value):
        raise EcosystemSnapshotError(f"{label} contains a control character")
    return value


def _string_list(value: Any, label: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "non-empty " if not allow_empty else ""
        raise EcosystemSnapshotError(f"{label} must be a {qualifier}list")
    result = tuple(_string(item, f"{label}[{index}]") for index, item in enumerate(value))
    if len(set(result)) != len(result):
        raise EcosystemSnapshotError(f"{label} contains a duplicate")
    return result


def _positive_int(value: Any, label: str, *, maximum: int = 65536) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise EcosystemSnapshotError(
            f"{label} must be an integer in [1, {maximum}]"
        )
    return value


def _utc_timestamp(value: Any, label: str) -> str:
    text = _string(value, label)
    if not text.endswith("Z"):
        raise EcosystemSnapshotError(f"{label} must be an RFC3339 UTC timestamp")
    try:
        parsed = dt.datetime.fromisoformat(text[:-1] + "+00:00")
    except ValueError as exc:
        raise EcosystemSnapshotError(f"{label} is not a valid timestamp") from exc
    if parsed.tzinfo != dt.timezone.utc:
        raise EcosystemSnapshotError(f"{label} must be UTC")
    return text


def _https_url(value: Any, label: str, *, canonical_repository: bool = False) -> str:
    text = _string(value, label)
    parsed = urlsplit(text)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise EcosystemSnapshotError(f"{label} must be an unauthenticated HTTPS URL")
    if canonical_repository and (parsed.query or parsed.fragment):
        raise EcosystemSnapshotError(f"{label} must not contain a query or fragment")
    if canonical_repository and (not parsed.path.strip("/") or parsed.path.endswith("/")):
        raise EcosystemSnapshotError(f"{label} must name one canonical repository")
    return text


@dataclass(frozen=True)
class DiscoveryTarget:
    model: str
    model_revision: str
    runtime: str
    runtime_revision: str
    accelerator: str
    accelerator_count: int
    hardware_features: tuple[str, ...]
    software_stack: tuple[str, ...]
    precision: str
    workload: str
    architecture_features: tuple[str, ...]

    @classmethod
    def from_dict(cls, value: Any) -> "DiscoveryTarget":
        data = _mapping(value, "target")
        fields = {
            "model",
            "model_revision",
            "runtime",
            "runtime_revision",
            "accelerator",
            "accelerator_count",
            "hardware_features",
            "software_stack",
            "precision",
            "workload",
            "architecture_features",
        }
        _exact_keys(data, fields, "target")
        return cls(
            model=_string(data["model"], "target.model"),
            model_revision=_string(data["model_revision"], "target.model_revision"),
            runtime=_string(data["runtime"], "target.runtime"),
            runtime_revision=_string(data["runtime_revision"], "target.runtime_revision"),
            accelerator=_string(data["accelerator"], "target.accelerator"),
            accelerator_count=_positive_int(
                data["accelerator_count"], "target.accelerator_count"
            ),
            hardware_features=_string_list(
                data["hardware_features"], "target.hardware_features"
            ),
            software_stack=_string_list(
                data["software_stack"], "target.software_stack"
            ),
            precision=_string(data["precision"], "target.precision"),
            workload=_string(data["workload"], "target.workload"),
            architecture_features=_string_list(
                data["architecture_features"],
                "target.architecture_features",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_revision": self.model_revision,
            "runtime": self.runtime,
            "runtime_revision": self.runtime_revision,
            "accelerator": self.accelerator,
            "accelerator_count": self.accelerator_count,
            "hardware_features": list(self.hardware_features),
            "software_stack": list(self.software_stack),
            "precision": self.precision,
            "workload": self.workload,
            "architecture_features": list(self.architecture_features),
        }


@dataclass(frozen=True)
class EcosystemCandidate:
    candidate_id: str
    name: str
    repository: str
    revision: str
    role: str
    license_spdx: str
    fit_status: str
    mechanisms: tuple[str, ...]
    support_claims: tuple[str, ...]
    evidence_urls: tuple[str, ...]
    risks: tuple[str, ...]

    @classmethod
    def from_dict(cls, value: Any, *, index: int) -> "EcosystemCandidate":
        label = f"candidates[{index}]"
        data = _mapping(value, label)
        fields = {
            "id",
            "name",
            "repository",
            "revision",
            "role",
            "license_spdx",
            "fit_status",
            "mechanisms",
            "support_claims",
            "evidence_urls",
            "risks",
        }
        _exact_keys(data, fields, label)
        candidate_id = _string(data["id"], f"{label}.id")
        if not _ID_RE.fullmatch(candidate_id):
            raise EcosystemSnapshotError(f"{label}.id must be a safe lowercase identifier")
        revision = _string(data["revision"], f"{label}.revision")
        if not _HEX40_RE.fullmatch(revision):
            raise EcosystemSnapshotError(
                f"{label}.revision must be an immutable lowercase 40-hex Git commit"
            )
        role = _string(data["role"], f"{label}.role")
        if role not in ROLES:
            raise EcosystemSnapshotError(f"{label}.role must be one of {sorted(ROLES)}")
        license_spdx = _string(data["license_spdx"], f"{label}.license_spdx")
        if license_spdx != "UNKNOWN" and not _SPDX_RE.fullmatch(license_spdx):
            raise EcosystemSnapshotError(f"{label}.license_spdx is not an SPDX identifier")
        fit = _string(data["fit_status"], f"{label}.fit_status")
        if fit not in FIT_STATES:
            raise EcosystemSnapshotError(f"{label}.fit_status must be one of {sorted(FIT_STATES)}")
        evidence = _string_list(data["evidence_urls"], f"{label}.evidence_urls")
        evidence = tuple(
            _https_url(url, f"{label}.evidence_urls[{i}]")
            for i, url in enumerate(evidence)
        )
        return cls(
            candidate_id=candidate_id,
            name=_string(data["name"], f"{label}.name"),
            repository=_https_url(
                data["repository"],
                f"{label}.repository",
                canonical_repository=True,
            ),
            revision=revision,
            role=role,
            license_spdx=license_spdx,
            fit_status=fit,
            mechanisms=_string_list(data["mechanisms"], f"{label}.mechanisms"),
            support_claims=_string_list(
                data["support_claims"], f"{label}.support_claims"
            ),
            evidence_urls=evidence,
            risks=_string_list(data["risks"], f"{label}.risks"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.candidate_id,
            "name": self.name,
            "repository": self.repository,
            "revision": self.revision,
            "role": self.role,
            "license_spdx": self.license_spdx,
            "fit_status": self.fit_status,
            "mechanisms": list(self.mechanisms),
            "support_claims": list(self.support_claims),
            "evidence_urls": list(self.evidence_urls),
            "risks": list(self.risks),
        }


@dataclass(frozen=True)
class EcosystemSnapshot:
    generated_at: str
    expires_at: str
    coverage: str
    target: DiscoveryTarget
    queries: tuple[str, ...]
    candidates: tuple[EcosystemCandidate, ...]

    @classmethod
    def from_dict(cls, value: Any) -> "EcosystemSnapshot":
        data = _mapping(value, "snapshot")
        fields = {
            "schema_version",
            "kind",
            "generated_at",
            "expires_at",
            "coverage",
            "target",
            "queries",
            "candidates",
        }
        _exact_keys(data, fields, "snapshot")
        if data["schema_version"] != SCHEMA_VERSION or data["kind"] != SNAPSHOT_KIND:
            raise EcosystemSnapshotError("unsupported ecosystem snapshot kind/version")
        generated = _utc_timestamp(data["generated_at"], "generated_at")
        expires = _utc_timestamp(data["expires_at"], "expires_at")
        generated_time = dt.datetime.fromisoformat(generated[:-1] + "+00:00")
        expires_time = dt.datetime.fromisoformat(expires[:-1] + "+00:00")
        if expires_time <= generated_time:
            raise EcosystemSnapshotError("expires_at must be later than generated_at")
        coverage = _string(data["coverage"], "coverage")
        if coverage not in COVERAGE_STATES:
            raise EcosystemSnapshotError(
                f"coverage must be one of {sorted(COVERAGE_STATES)}"
            )
        queries = _string_list(data["queries"], "queries", allow_empty=False)
        raw_candidates = data["candidates"]
        if not isinstance(raw_candidates, list):
            raise EcosystemSnapshotError("candidates must be a list")
        candidates = tuple(
            EcosystemCandidate.from_dict(item, index=index)
            for index, item in enumerate(raw_candidates)
        )
        ids = [candidate.candidate_id for candidate in candidates]
        if len(ids) != len(set(ids)):
            raise EcosystemSnapshotError("candidate ids must be unique")
        repo_revisions = [
            (candidate.repository, candidate.revision) for candidate in candidates
        ]
        if len(repo_revisions) != len(set(repo_revisions)):
            raise EcosystemSnapshotError("repository revisions must be unique")
        if coverage == "no_match" and candidates:
            raise EcosystemSnapshotError("coverage=no_match requires an empty candidate list")
        return cls(
            generated_at=generated,
            expires_at=expires,
            coverage=coverage,
            target=DiscoveryTarget.from_dict(data["target"]),
            queries=queries,
            candidates=candidates,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": SNAPSHOT_KIND,
            "generated_at": self.generated_at,
            "expires_at": self.expires_at,
            "coverage": self.coverage,
            "target": self.target.to_dict(),
            "queries": list(self.queries),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def canonical_snapshot_bytes(snapshot: EcosystemSnapshot) -> bytes:
    return canonical_json_bytes(snapshot.to_dict())


def snapshot_sha256(snapshot: EcosystemSnapshot) -> str:
    return hashlib.sha256(canonical_snapshot_bytes(snapshot)).hexdigest()


def load_snapshot(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> EcosystemSnapshot:
    source = Path(path)
    raw = source.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise EcosystemSnapshotError(
            f"ecosystem snapshot SHA-256 mismatch: {actual_sha} != {expected_sha256}"
        )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EcosystemSnapshotError(f"invalid ecosystem snapshot JSON: {source}") from exc
    snapshot = EcosystemSnapshot.from_dict(payload)
    if require_canonical and raw != canonical_snapshot_bytes(snapshot):
        raise EcosystemSnapshotError("ecosystem snapshot is not canonical JSON")
    return snapshot


def write_snapshot(path: str | Path, snapshot: EcosystemSnapshot) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = canonical_snapshot_bytes(snapshot)
    if destination.exists():
        raise EcosystemSnapshotError(f"refusing to overwrite ecosystem snapshot: {destination}")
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


def default_queries(target: DiscoveryTarget) -> tuple[str, ...]:
    """Build deterministic broad-search lanes; callers still perform the search."""
    features = " ".join(target.architecture_features) or "transformer kernels"
    common = " ".join(
        (
            target.model,
            target.runtime,
            target.accelerator,
            f"x{target.accelerator_count}",
            *target.hardware_features,
            *target.software_stack,
            target.precision,
        )
    )
    return (
        f"{common} official optimization kernel repository",
        f"{common} {features} inference library",
        f"{target.runtime} {target.runtime_revision} {features} benchmark {target.workload}",
    )


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument(
        "--canonical-output",
        type=Path,
        help="validate a draft and write canonical JSON to a new path",
    )
    args = parser.parse_args(argv)
    try:
        snapshot = load_snapshot(
            args.snapshot,
            expected_sha256=args.sha256,
            require_canonical=args.canonical_output is None,
        )
        digest = snapshot_sha256(snapshot)
        if args.canonical_output is not None:
            digest = write_snapshot(args.canonical_output, snapshot)
    except (OSError, EcosystemSnapshotError) as exc:
        print(f"ECOSYSTEM SNAPSHOT FAIL: {exc}", file=os.sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "sha256": digest,
                "coverage": snapshot.coverage,
                "candidate_count": len(snapshot.candidates),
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
