"""Unit tests for serving-metric derivation (no GPU)."""

from __future__ import annotations

import math

from enginetailor.models.qwen3.bench_serving_metrics import DEFAULT_PROMPT, summarize_metrics


def test_default_prompt_is_war_and_peace():
    assert "War and Peace" in DEFAULT_PROMPT
    assert "1000 words" in DEFAULT_PROMPT


def test_summarize_metrics_basic():
    # 1 first token in 20 ms + 99 decode tokens in 0.99 s → TPOT=10 ms, gen=100 tok/s
    m = summarize_metrics(ttft_s=0.020, decode_s=0.99, n_out=100)
    assert abs(m["ttft_ms"] - 20.0) < 1e-9
    assert abs(m["tpot_ms"] - 10.0) < 1e-6
    assert abs(m["generation_tps"] - 100.0) < 1e-6
    assert abs(m["e2e_s"] - 1.01) < 1e-9
    assert abs(m["e2e_tps"] - (100 / 1.01)) < 1e-6


def test_summarize_metrics_single_token():
    m = summarize_metrics(ttft_s=0.05, decode_s=0.0, n_out=1)
    assert m["ttft_ms"] == 50.0
    assert math.isnan(m["tpot_ms"])
    assert m["generation_tps"] == 0.0
    assert m["e2e_tps"] == 20.0  # 1 / 0.05
