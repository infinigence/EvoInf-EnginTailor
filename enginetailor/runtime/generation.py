"""Shared reference sampling and streaming stop-sequence execution."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from .contracts import RuntimeContractError
from .requests import SamplingParameters, StopConditions


@dataclass(frozen=True)
class CandidateLogprob:
    token_id: int
    logprob: float


@dataclass(frozen=True)
class TokenSelection:
    token_id: int
    logprob: float
    alternatives: tuple[CandidateLogprob, ...] = ()


class ReferenceTokenSampler:
    """Deterministic CPU authority for target-specific accelerated samplers."""

    def select(
        self,
        logits: Sequence[float],
        parameters: SamplingParameters,
        *,
        output_index: int,
        top_logprobs: int = 0,
    ) -> TokenSelection:
        if not isinstance(parameters, SamplingParameters):
            raise TypeError("parameters must be SamplingParameters")
        if (
            isinstance(output_index, bool)
            or not isinstance(output_index, int)
            or output_index < 0
        ):
            raise RuntimeContractError("output_index must be an integer >= 0")
        if (
            isinstance(top_logprobs, bool)
            or not isinstance(top_logprobs, int)
            or top_logprobs < 0
        ):
            raise RuntimeContractError("top_logprobs must be an integer >= 0")
        values = tuple(float(value) for value in logits)
        if not values or any(not math.isfinite(value) for value in values):
            raise RuntimeContractError("logits must be a non-empty finite sequence")

        base_logprobs = _log_softmax(values)
        ranked = sorted(range(len(values)), key=lambda token: (-values[token], token))
        if parameters.greedy:
            selected = ranked[0]
        else:
            candidates = ranked
            if parameters.top_k:
                candidates = candidates[: parameters.top_k]
            scaled = tuple(
                values[token] / parameters.temperature for token in candidates
            )
            probabilities = _softmax(scaled)
            if parameters.top_p < 1:
                retained = 0
                cumulative = 0.0
                for probability in probabilities:
                    retained += 1
                    cumulative += probability
                    if cumulative >= parameters.top_p:
                        break
                candidates = candidates[:retained]
                probabilities = _softmax(
                    tuple(
                        values[token] / parameters.temperature for token in candidates
                    )
                )
            rng = (
                random.Random()
                if parameters.seed is None
                else random.Random((parameters.seed << 32) ^ output_index)
            )
            threshold = rng.random()
            cumulative = 0.0
            selected = candidates[-1]
            for token, probability in zip(candidates, probabilities):
                cumulative += probability
                if threshold < cumulative:
                    selected = token
                    break

        alternatives = tuple(
            CandidateLogprob(token, base_logprobs[token])
            for token in ranked[:top_logprobs]
        )
        return TokenSelection(selected, base_logprobs[selected], alternatives)


def _softmax(values: Sequence[float]) -> tuple[float, ...]:
    maximum = max(values)
    exponentials = tuple(math.exp(value - maximum) for value in values)
    denominator = sum(exponentials)
    return tuple(value / denominator for value in exponentials)


def _log_softmax(values: Sequence[float]) -> tuple[float, ...]:
    maximum = max(values)
    log_denominator = maximum + math.log(
        sum(math.exp(value - maximum) for value in values)
    )
    return tuple(value - log_denominator for value in values)


@dataclass(frozen=True)
class StopMatch:
    emitted_text: str
    should_stop: bool
    matched: str | int | None = None


class StopSequenceMatcher:
    """Suppress token/text stops even when text spans decoded token pieces."""

    def __init__(self, conditions: StopConditions) -> None:
        if not isinstance(conditions, StopConditions):
            raise TypeError("conditions must be StopConditions")
        self.conditions = conditions
        self._pending = ""
        self._finished = False
        self._holdback = max(
            0,
            max((len(value) for value in conditions.text), default=0) - 1,
        )

    def observe(self, token_id: int, text: str) -> StopMatch:
        if self._finished:
            raise RuntimeContractError("stop matcher is already terminal")
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise RuntimeContractError("token_id must be an integer >= 0")
        if not isinstance(text, str):
            raise RuntimeContractError("decoded text must be a string")
        if token_id in self.conditions.token_ids:
            self._finished = True
            emitted, self._pending = self._pending, ""
            return StopMatch(emitted, True, token_id)

        self._pending += text
        matches = (
            (self._pending.find(stop), stop)
            for stop in self.conditions.text
            if stop in self._pending
        )
        found = min(matches, default=None, key=lambda item: (item[0], item[1]))
        if found is not None:
            offset, stop = found
            emitted = self._pending[:offset]
            self._pending = ""
            self._finished = True
            return StopMatch(emitted, True, stop)

        emit_length = max(0, len(self._pending) - self._holdback)
        emitted = self._pending[:emit_length]
        self._pending = self._pending[emit_length:]
        return StopMatch(emitted, False)

    def flush(self) -> str:
        if self._finished:
            return ""
        emitted, self._pending = self._pending, ""
        self._finished = True
        return emitted
