from __future__ import annotations

import math

import pytest

from enginetailor.runtime import (
    ReferenceTokenSampler,
    RuntimeContractError,
    SamplingParameters,
    StopConditions,
    StopSequenceMatcher,
)


def test_reference_sampler_is_stable_greedy_and_reports_logprobs() -> None:
    sampler = ReferenceTokenSampler()
    selection = sampler.select(
        [1.0, 3.0, 3.0, -2.0],
        SamplingParameters(),
        output_index=0,
        top_logprobs=2,
    )
    assert selection.token_id == 1
    assert [item.token_id for item in selection.alternatives] == [1, 2]
    assert selection.logprob == pytest.approx(selection.alternatives[0].logprob)
    assert math.exp(selection.logprob) < 0.5


def test_reference_sampler_seed_top_k_and_top_p_are_replayable() -> None:
    sampler = ReferenceTokenSampler()
    parameters = SamplingParameters(temperature=0.8, top_p=0.8, top_k=2, seed=17)
    first = sampler.select([0.0, 1.0, 2.0, 3.0], parameters, output_index=4)
    replay = sampler.select([0.0, 1.0, 2.0, 3.0], parameters, output_index=4)
    assert first == replay
    assert first.token_id in {2, 3}

    with pytest.raises(RuntimeContractError, match="finite"):
        sampler.select([0.0, float("nan")], parameters, output_index=0)


def test_stop_matcher_hides_cross_token_text_stop() -> None:
    matcher = StopSequenceMatcher(StopConditions(text=("STOP",)))
    parts = [
        matcher.observe(1, "hello S"),
        matcher.observe(2, "TO"),
        matcher.observe(3, "Ptail"),
    ]
    assert "".join(part.emitted_text for part in parts) == "hello "
    assert not parts[0].should_stop and not parts[1].should_stop
    assert parts[2].should_stop and parts[2].matched == "STOP"
    assert matcher.flush() == ""


def test_stop_matcher_suppresses_stop_token_and_flushes_safe_text() -> None:
    matcher = StopSequenceMatcher(StopConditions(token_ids=(99,), text=("END",)))
    first = matcher.observe(1, "abc")
    terminal = matcher.observe(99, "<eos>")
    assert first.emitted_text == "a"
    assert terminal.emitted_text == "bc"
    assert terminal.should_stop and terminal.matched == 99

    plain = StopSequenceMatcher(StopConditions())
    assert plain.observe(1, "all").emitted_text == "all"
    assert plain.flush() == ""
