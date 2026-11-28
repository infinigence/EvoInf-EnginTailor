"""Unit tests for PP/TG table formatting (no GPU)."""

from __future__ import annotations

from enginetailor.models.qwen3.bench_pp_tg import DEFAULT_DEPTHS, DEFAULT_N_GEN, format_table


def test_defaults_cap_at_8k():
    assert DEFAULT_DEPTHS == (3000, 5000, 8000)
    assert max(DEFAULT_DEPTHS) <= 8000
    assert DEFAULT_N_GEN == 128


def test_format_table_pp_and_tg():
    text = format_table([
        {
            "stack": "enginetailor",
            "mode": "pp",
            "metric": "prefill_ms",
            "depth": 3000,
            "ms": 12.5,
            "tok_s": 240000.0,
        },
        {
            "stack": "enginetailor",
            "mode": "tg",
            "metric": "decode_ms_step",
            "depth": 3000,
            "ms_step": 2.5,
            "tok_s": 400.0,
        },
        {
            "stack": "sglang",
            "mode": "pp",
            "depth": 8000,
            "error": "exit=1",
        },
    ])
    assert "PP / TG@depth" in text
    assert "enginetailor" in text
    assert "3000" in text
    assert "pp_ms" in text
    assert "tg_ms/step" in text
    assert "ERROR" in text
