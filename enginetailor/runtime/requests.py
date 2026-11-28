"""Protocol-independent generation request and output event contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .contracts import RuntimeContractError


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    PREEMPTED = "preempted"
    ERROR = "error"


def _canonical_text(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RuntimeContractError(f"{label} must be a string")
    if not allow_empty and not value:
        raise RuntimeContractError(f"{label} must be non-empty")
    if any(character in value for character in ("\x00", "\r")):
        raise RuntimeContractError(f"{label} contains unsafe characters")
    return value


def _finite_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise RuntimeContractError(f"{label} must be a finite number")
    return float(value)


def _strict_mapping(
    value: Any,
    *,
    label: str,
    fields: set[str],
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeContractError(f"{label} must be an object")
    if set(value) != fields:
        raise RuntimeContractError(f"{label} has an invalid schema")
    return value


@dataclass(frozen=True)
class SamplingParameters:
    """Protocol-neutral token-selection controls."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None

    def __post_init__(self) -> None:
        temperature = _finite_number(self.temperature, "temperature")
        top_p = _finite_number(self.top_p, "top_p")
        if temperature < 0:
            raise RuntimeContractError("temperature must be >= 0")
        if not 0 < top_p <= 1:
            raise RuntimeContractError("top_p must be in (0, 1]")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 0
        ):
            raise RuntimeContractError("top_k must be an integer >= 0")
        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise RuntimeContractError("seed must be an integer >= 0")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SamplingParameters:
        parsed = _strict_mapping(
            value,
            label="sampling parameters",
            fields={"temperature", "top_p", "top_k", "seed"},
        )
        return cls(**dict(parsed))


@dataclass(frozen=True)
class StopConditions:
    """Token- and text-level terminal conditions independent of transport."""

    token_ids: tuple[int, ...] = ()
    text: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.token_ids, tuple) or any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0
            for token in self.token_ids
        ):
            raise RuntimeContractError("stop token_ids must be non-negative integers")
        if len(set(self.token_ids)) != len(self.token_ids):
            raise RuntimeContractError("stop token_ids must be unique")
        if not isinstance(self.text, tuple):
            raise RuntimeContractError("stop text must be a tuple")
        for value in self.text:
            _canonical_text(value, "stop text")
        if len(set(self.text)) != len(self.text):
            raise RuntimeContractError("stop text entries must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {"token_ids": list(self.token_ids), "text": list(self.text)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> StopConditions:
        parsed = _strict_mapping(
            value,
            label="stop conditions",
            fields={"token_ids", "text"},
        )
        token_ids = parsed["token_ids"]
        text = parsed["text"]
        if not isinstance(token_ids, list) or not isinstance(text, list):
            raise RuntimeContractError("stop condition values must be arrays")
        return cls(tuple(token_ids), tuple(text))


@dataclass(frozen=True)
class StructuredOutput:
    """Opaque constraint compiled by a registered structured-output plugin."""

    kind: str
    definition: str

    def __post_init__(self) -> None:
        if self.kind not in {"json_object", "json_schema", "grammar"}:
            raise RuntimeContractError("structured output kind is invalid")
        _canonical_text(self.definition, "structured output definition")
        if self.kind in {"json_object", "json_schema"}:
            try:
                parsed = json.loads(self.definition)
            except json.JSONDecodeError as exc:
                raise RuntimeContractError(
                    "structured JSON definition is invalid"
                ) from exc
            if not isinstance(parsed, dict):
                raise RuntimeContractError(
                    "structured JSON definition must decode to an object"
                )

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "definition": self.definition}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> StructuredOutput:
        parsed = _strict_mapping(
            value,
            label="structured output",
            fields={"kind", "definition"},
        )
        return cls(kind=parsed["kind"], definition=parsed["definition"])


@dataclass(frozen=True)
class OutputOptions:
    """Optional response enrichments requested by a protocol adapter."""

    top_logprobs: int = 0
    include_usage: bool = False
    structured: StructuredOutput | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.top_logprobs, bool)
            or not isinstance(self.top_logprobs, int)
            or self.top_logprobs < 0
        ):
            raise RuntimeContractError("top_logprobs must be an integer >= 0")
        if not isinstance(self.include_usage, bool):
            raise RuntimeContractError("include_usage must be a boolean")
        if self.structured is not None and not isinstance(
            self.structured, StructuredOutput
        ):
            raise RuntimeContractError("structured must be StructuredOutput")

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_logprobs": self.top_logprobs,
            "include_usage": self.include_usage,
            "structured": (
                None if self.structured is None else self.structured.to_dict()
            ),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> OutputOptions:
        parsed = _strict_mapping(
            value,
            label="output options",
            fields={"top_logprobs", "include_usage", "structured"},
        )
        structured = parsed["structured"]
        return cls(
            top_logprobs=parsed["top_logprobs"],
            include_usage=parsed["include_usage"],
            structured=(
                None if structured is None else StructuredOutput.from_dict(structured)
            ),
        )


@dataclass(frozen=True)
class GenerationCapabilities:
    """Features an executable explicitly promises to honor, never ignore."""

    sampling: bool = False
    token_stop: bool = False
    text_stop: bool = False
    max_top_logprobs: int = 0
    usage: bool = False
    structured_output_kinds: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("sampling", "token_stop", "text_stop", "usage"):
            if not isinstance(getattr(self, name), bool):
                raise RuntimeContractError(f"generation capability {name} must be boolean")
        if (
            isinstance(self.max_top_logprobs, bool)
            or not isinstance(self.max_top_logprobs, int)
            or self.max_top_logprobs < 0
        ):
            raise RuntimeContractError("max_top_logprobs must be an integer >= 0")
        known = {"json_object", "json_schema", "grammar"}
        if (
            not isinstance(self.structured_output_kinds, frozenset)
            or not self.structured_output_kinds <= known
        ):
            raise RuntimeContractError("structured_output_kinds contains an invalid kind")

    def unsupported(self, request: GenerationRequest) -> tuple[str, ...]:
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        missing: list[str] = []
        if request.sampling != SamplingParameters() and not self.sampling:
            missing.append("sampling")
        if request.stop.token_ids and not self.token_stop:
            missing.append("token_stop")
        if request.stop.text and not self.text_stop:
            missing.append("text_stop")
        if request.output.top_logprobs > self.max_top_logprobs:
            missing.append("top_logprobs")
        if request.output.include_usage and not self.usage:
            missing.append("usage")
        structured = request.output.structured
        if (
            structured is not None
            and structured.kind not in self.structured_output_kinds
        ):
            missing.append(f"structured_output:{structured.kind}")
        return tuple(missing)


@dataclass(frozen=True)
class TokenLogprob:
    token_id: int
    text: str
    logprob: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.token_id, bool)
            or not isinstance(self.token_id, int)
            or self.token_id < 0
        ):
            raise RuntimeContractError("logprob token_id must be an integer >= 0")
        _canonical_text(self.text, "logprob text", allow_empty=True)
        logprob = _finite_number(self.logprob, "logprob")
        if logprob > 0:
            raise RuntimeContractError("logprob must be <= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "text": self.text,
            "logprob": self.logprob,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TokenLogprob:
        parsed = _strict_mapping(
            value,
            label="token logprob",
            fields={"token_id", "text", "logprob"},
        )
        return cls(**dict(parsed))


@dataclass(frozen=True)
class TokenLogprobs:
    selected: TokenLogprob
    alternatives: tuple[TokenLogprob, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.selected, TokenLogprob):
            raise RuntimeContractError("selected must be TokenLogprob")
        if not isinstance(self.alternatives, tuple) or any(
            not isinstance(item, TokenLogprob) for item in self.alternatives
        ):
            raise RuntimeContractError("alternatives must contain TokenLogprob")

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected.to_dict(),
            "alternatives": [item.to_dict() for item in self.alternatives],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TokenLogprobs:
        parsed = _strict_mapping(
            value,
            label="token logprobs",
            fields={"selected", "alternatives"},
        )
        alternatives = parsed["alternatives"]
        if not isinstance(alternatives, list):
            raise RuntimeContractError("token logprob alternatives must be an array")
        return cls(
            selected=TokenLogprob.from_dict(parsed["selected"]),
            alternatives=tuple(TokenLogprob.from_dict(item) for item in alternatives),
        )


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int = 0

    def __post_init__(self) -> None:
        for name in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RuntimeContractError(f"{name} must be an integer >= 0")
        if self.cached_prompt_tokens > self.prompt_tokens:
            raise RuntimeContractError("cached_prompt_tokens exceeds prompt_tokens")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Usage:
        parsed = _strict_mapping(
            value,
            label="usage",
            fields={
                "prompt_tokens",
                "completion_tokens",
                "cached_prompt_tokens",
                "total_tokens",
            },
        )
        usage = cls(
            prompt_tokens=parsed["prompt_tokens"],
            completion_tokens=parsed["completion_tokens"],
            cached_prompt_tokens=parsed["cached_prompt_tokens"],
        )
        if parsed["total_tokens"] != usage.total_tokens:
            raise RuntimeContractError("usage total_tokens is inconsistent")
        return usage


@dataclass(frozen=True)
class GenerationRequest:
    """One normalized request before any HTTP or RPC representation.

    Priority zero is the highest service priority; larger values are lower
    priorities bounded by ``DeploymentPolicy.priority_levels``.
    """

    request_id: str
    prompt: str
    max_tokens: int
    priority: int = 0
    sampling: SamplingParameters = field(default_factory=SamplingParameters)
    stop: StopConditions = field(default_factory=StopConditions)
    output: OutputOptions = field(default_factory=OutputOptions)
    tenant_id: str | None = None
    trace_id: str | None = None

    def __post_init__(self) -> None:
        _canonical_text(self.request_id, "request_id")
        _canonical_text(self.prompt, "prompt")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise RuntimeContractError("max_tokens must be an integer >= 1")
        if (
            isinstance(self.priority, bool)
            or not isinstance(self.priority, int)
            or self.priority < 0
        ):
            raise RuntimeContractError("priority must be an integer >= 0")
        if not isinstance(self.sampling, SamplingParameters):
            raise RuntimeContractError("sampling must be SamplingParameters")
        if not isinstance(self.stop, StopConditions):
            raise RuntimeContractError("stop must be StopConditions")
        if not isinstance(self.output, OutputOptions):
            raise RuntimeContractError("output must be OutputOptions")
        for name in ("tenant_id", "trace_id"):
            value = getattr(self, name)
            if value is not None:
                _canonical_text(value, name)

    @property
    def legacy_greedy_compatible(self) -> bool:
        return (
            self.sampling == SamplingParameters()
            and not self.stop.token_ids
            and not self.stop.text
            and self.output == OutputOptions()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "priority": self.priority,
            "sampling": self.sampling.to_dict(),
            "stop": self.stop.to_dict(),
            "output": self.output.to_dict(),
            "tenant_id": self.tenant_id,
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GenerationRequest:
        parsed = _strict_mapping(
            value,
            label="generation request",
            fields={
                "request_id",
                "prompt",
                "max_tokens",
                "priority",
                "sampling",
                "stop",
                "output",
                "tenant_id",
                "trace_id",
            },
        )
        return cls(
            request_id=parsed["request_id"],
            prompt=parsed["prompt"],
            max_tokens=parsed["max_tokens"],
            priority=parsed["priority"],
            sampling=SamplingParameters.from_dict(parsed["sampling"]),
            stop=StopConditions.from_dict(parsed["stop"]),
            output=OutputOptions.from_dict(parsed["output"]),
            tenant_id=parsed["tenant_id"],
            trace_id=parsed["trace_id"],
        )


@dataclass(frozen=True)
class OutputEvent:
    """One ordered model-output event consumed by protocol adapters."""

    request_id: str
    index: int
    text: str
    finish_reason: FinishReason | None = None
    token_id: int | None = None
    logprobs: TokenLogprobs | None = None
    usage: Usage | None = None
    trace_id: str | None = None

    def __post_init__(self) -> None:
        _canonical_text(self.request_id, "request_id")
        _canonical_text(self.text, "text", allow_empty=True)
        if (
            isinstance(self.index, bool)
            or not isinstance(self.index, int)
            or self.index < 0
        ):
            raise RuntimeContractError("output index must be an integer >= 0")
        if self.finish_reason is not None and not isinstance(
            self.finish_reason, FinishReason
        ):
            raise RuntimeContractError("finish_reason must be a FinishReason")
        if self.token_id is not None and (
            isinstance(self.token_id, bool)
            or not isinstance(self.token_id, int)
            or self.token_id < 0
        ):
            raise RuntimeContractError("token_id must be an integer >= 0")
        if self.logprobs is not None and not isinstance(self.logprobs, TokenLogprobs):
            raise RuntimeContractError("logprobs must be TokenLogprobs")
        if self.usage is not None:
            if not isinstance(self.usage, Usage):
                raise RuntimeContractError("usage must be Usage")
            if self.finish_reason is None:
                raise RuntimeContractError("usage is only valid on terminal events")
        if self.trace_id is not None:
            _canonical_text(self.trace_id, "trace_id")

    @property
    def terminal(self) -> bool:
        return self.finish_reason is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "index": self.index,
            "text": self.text,
            "finish_reason": (
                None if self.finish_reason is None else self.finish_reason.value
            ),
            "token_id": self.token_id,
            "logprobs": None if self.logprobs is None else self.logprobs.to_dict(),
            "usage": None if self.usage is None else self.usage.to_dict(),
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> OutputEvent:
        parsed = _strict_mapping(
            value,
            label="output event",
            fields={
                "request_id",
                "index",
                "text",
                "finish_reason",
                "token_id",
                "logprobs",
                "usage",
                "trace_id",
            },
        )
        raw_finish = parsed["finish_reason"]
        try:
            finish = None if raw_finish is None else FinishReason(raw_finish)
        except (TypeError, ValueError) as exc:
            raise RuntimeContractError("output event finish_reason is invalid") from exc
        return cls(
            request_id=parsed["request_id"],
            index=parsed["index"],
            text=parsed["text"],
            finish_reason=finish,
            token_id=parsed["token_id"],
            logprobs=(
                None
                if parsed["logprobs"] is None
                else TokenLogprobs.from_dict(parsed["logprobs"])
            ),
            usage=(
                None if parsed["usage"] is None else Usage.from_dict(parsed["usage"])
            ),
            trace_id=parsed["trace_id"],
        )
