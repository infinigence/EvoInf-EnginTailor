"""User-configurable quality limits for semantic quantization changes."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from enginetailor.quantization.contract import QuantizationContractError


@dataclass(frozen=True)
class QualityLimit:
    metric: str
    scope: str
    maximum: float | None
    minimum: float | None


@dataclass(frozen=True)
class QualityContract:
    schema_version: int
    profile: str
    reference: Mapping[str, Any] | None
    limits: tuple[QualityLimit, ...]
    report_only: tuple[str, ...]


@dataclass(frozen=True)
class QualityFailure:
    metric: str
    slice: str
    observed: float | None
    limit: float
    direction: str


@dataclass(frozen=True)
class QualityVerdict:
    accepted: bool
    failures: tuple[QualityFailure, ...]


def load_quality_contract(path: str | Path) -> QualityContract:
    """Load the quality SLA chosen for one quantization task."""

    contract_path = Path(path).expanduser()
    try:
        data = json.loads(contract_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise QuantizationContractError(
            f"cannot read quality contract {contract_path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise QuantizationContractError("quality contract must be a JSON object")

    try:
        limits = []
        for raw_limit in data["limits"]:
            has_max = "max" in raw_limit
            has_min = "min" in raw_limit
            if has_max == has_min:
                raise QuantizationContractError(
                    "each quality limit must declare exactly one of max or min"
                )
            limits.append(
                QualityLimit(
                    metric=str(raw_limit["metric"]),
                    scope=str(raw_limit["scope"]),
                    maximum=float(raw_limit["max"]) if has_max else None,
                    minimum=float(raw_limit["min"]) if has_min else None,
                )
            )
        profile = str(data["profile"])
        if profile not in {"parity", "bounded", "absolute-floor"}:
            raise QuantizationContractError(
                "quality profile must be parity, bounded, or absolute-floor"
            )
        reference = (
            dict(data["reference"])
            if isinstance(data.get("reference"), dict)
            else None
        )
        if profile in {"parity", "bounded"}:
            if reference is None:
                raise QuantizationContractError(
                    f"quality profile {profile!r} requires a base-model reference"
                )
            model = str(reference.get("model", "")).strip()
            revision = str(reference.get("revision", "")).strip()
            commit_revision = len(revision) == 40 and all(
                character in "0123456789abcdef" for character in revision
            )
            content_revision = (
                revision.startswith("sha256:")
                and len(revision) == len("sha256:") + 64
                and all(
                    character in "0123456789abcdef"
                    for character in revision[len("sha256:") :]
                )
            )
            if not model or not (commit_revision or content_revision):
                raise QuantizationContractError(
                    "base-model quality reference requires model and immutable "
                    "40-hex commit or sha256:<digest> revision"
                )
        return QualityContract(
            schema_version=int(data["schema_version"]),
            profile=profile,
            reference=reference,
            limits=tuple(limits),
            report_only=tuple(str(item) for item in data.get("report_only", ())),
        )
    except QuantizationContractError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise QuantizationContractError(
            f"invalid quality contract structure: {exc}"
        ) from exc


def evaluate_quality(
    contract: QualityContract,
    observations: Mapping[str, Mapping[str, float] | float],
) -> QualityVerdict:
    """Evaluate measured quality without embedding a model-specific threshold."""

    failures: list[QualityFailure] = []
    for limit in contract.limits:
        raw_observation = observations.get(limit.metric)
        if limit.scope == "each_slice":
            scoped = (
                raw_observation.items()
                if isinstance(raw_observation, Mapping)
                else (("global", raw_observation),)
            )
        else:
            scoped = (
                ((limit.scope, raw_observation.get(limit.scope)),)
                if isinstance(raw_observation, Mapping)
                else ((limit.scope, raw_observation),)
            )
        for slice_name, raw_value in scoped:
            observed = float(raw_value) if raw_value is not None else None
            if limit.maximum is not None:
                failed = observed is None or observed > limit.maximum
                threshold = limit.maximum
                direction = "max"
            else:
                assert limit.minimum is not None
                failed = observed is None or observed < limit.minimum
                threshold = limit.minimum
                direction = "min"
            if failed:
                failures.append(
                    QualityFailure(
                        metric=limit.metric,
                        slice=str(slice_name),
                        observed=observed,
                        limit=threshold,
                        direction=direction,
                    )
                )
    return QualityVerdict(accepted=not failures, failures=tuple(failures))
