"""Immutable MLX workload, snapshot identity and measurement result contracts."""
from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"

DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

DEFAULT_PROMPT_TOKENS = 512

DEFAULT_STEPS = 128

DEFAULT_MAX_CONTEXT = 2048

DEFAULT_WARMUP = 2

DEFAULT_REPEATS = 5

AGREE_THRESHOLD = 0.98


@dataclass(frozen=True)
class MlxWorkload:
    """The immutable workload named by ``.task-contract.json``."""

    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS
    steps: int = DEFAULT_STEPS
    max_context: int = DEFAULT_MAX_CONTEXT

    def validate(self) -> "MlxWorkload":
        if not self.model:
            raise ValueError("model must not be empty")
        if not self.revision:
            raise ValueError("revision must not be empty")
        if self.prompt_tokens < 2:
            raise ValueError("prompt_tokens must be >= 2")
        if self.steps < 2:
            raise ValueError("steps must be >= 2")
        if self.max_context < self.prompt_tokens + self.steps:
            raise ValueError(
                "max_context must cover prompt_tokens + steps "
                f"({self.prompt_tokens} + {self.steps} > {self.max_context})"
            )
        return self

    @property
    def timed_decode_tokens(self) -> int:
        """Prefill emits output token 1; the remaining outputs are timed."""

        return self.steps - 1


@dataclass(frozen=True)
class Snapshot:
    repo: str
    requested_revision: str
    revision: str
    path: Path
    size_bytes: int
    manifest_sha256: str
    manifest_file_count: int
    identity_policy: str
    weight_dtypes: tuple[tuple[str, int, int], ...]

    @property
    def precision(self) -> str:
        """Validated storage precision for this BF16-only target."""

        return self.weight_dtypes[0][0]


@dataclass(frozen=True)
class Agreement:
    agree: int
    total: int
    threshold: float = AGREE_THRESHOLD

    @property
    def ratio(self) -> float:
        return self.agree / self.total if self.total else 0.0

    @property
    def passed(self) -> bool:
        return self.total > 0 and self.ratio >= self.threshold


@dataclass(frozen=True)
class SplitPrefillResult:
    """Full-prompt versus incrementally appended prefill equivalence.

    This does not claim cache cloning or one-prefix/many-branch cache reuse.
    Each case creates two independent sessions.
    """

    cases: int
    identical: int
    oracle_matches: int

    @property
    def passed(self) -> bool:
        return (
            self.cases > 0
            and self.identical == self.cases
            and self.oracle_matches == self.cases
        )


@dataclass(frozen=True)
class BenchmarkResult:
    samples_ms_per_token: tuple[float, ...]
    median_ms_per_token: float
    tokens_per_second: float
    peak_memory_bytes: int | None
    timed_decode_tokens: int
    warmup: int = DEFAULT_WARMUP

    def __post_init__(self) -> None:
        if len(self.samples_ms_per_token) != DEFAULT_REPEATS:
            raise ValueError(
                f"the task contract requires exactly {DEFAULT_REPEATS} samples"
            )
        if not all(math.isfinite(x) and x > 0 for x in self.samples_ms_per_token):
            raise ValueError("all timing samples must be finite and positive")
        expected_median = statistics.median(self.samples_ms_per_token)
        if not math.isclose(self.median_ms_per_token, expected_median, rel_tol=1e-12):
            raise ValueError("median_ms_per_token does not match the raw samples")
        if not math.isclose(
            self.tokens_per_second,
            1000.0 / self.median_ms_per_token,
            rel_tol=1e-12,
        ):
            raise ValueError("tokens_per_second does not match the median")
        if self.timed_decode_tokens < 1:
            raise ValueError("timed_decode_tokens must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
