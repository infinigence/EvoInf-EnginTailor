import json

import pytest

from orchestrate import local_qa as qa
from enginetailor.models.mlx.runner import greedy_tokens


class Session:
    def __init__(self, first, following):
        self.first, self.following, self.calls = first, iter(following), []

    def prefill_top1(self, prompt):
        return self.first

    def decode_top1(self, token):
        self.calls.append(token)
        return next(self.following)


def test_eos_does_not_generate_trailing_garbage():
    session = Session(10, [99, 12345])
    assert greedy_tokens(lambda: session, [1, 2], 160, {99}) == [10, 99]
    assert session.calls == [10]
    immediate = Session(99, [])
    assert greedy_tokens(lambda: immediate, [1], 160, {99}) == [99]
    assert immediate.calls == []


def test_length_bound_and_character_checks_do_not_grade_semantics():
    session = Session(10, [11, 12, 13])
    tokens = greedy_tokens(lambda: session, [1], 3, {99})
    assert tokens == [10, 11, 12]

    class Tokenizer:
        def decode(self, tokens, *, skip_special_tokens):
            return "错误答案\ufffd\x01" if skip_special_tokens else "raw"

    row = qa.output_record(Tokenizer(), tokens, {99})
    assert row["finish_reason"] == "length"
    assert row["semantic_review"] == "pending"
    assert row["replacement_characters"] == row["unexpected_controls"] == 1
    assert row["raw_text"] == "raw"


def test_failed_preflight_preserves_suite_and_refuses_overwrite(tmp_path, monkeypatch):
    def fail(config):
        raise ValueError("hardware mismatch")

    monkeypatch.setattr(qa, "preflight", fail)
    from contextlib import nullcontext
    monkeypatch.setattr(qa, "metal_lock", nullcontext)
    output = tmp_path / "failed"
    assert qa.run(output) == 1
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "failed"
    assert report["answers"] == []
    assert "hardware mismatch" in report["error"]
    assert (output / "suite.json").read_bytes() == qa.SUITE.read_bytes()
    with pytest.raises(FileExistsError):
        qa.run(output)


def test_suite_declares_rubric_before_model_answers():
    suite = json.loads(qa.SUITE.read_text())
    assert len({c["id"] for c in suite["cases"]}) == len(suite["cases"]) == 8
    assert {c["category"] for c in suite["cases"]} == {"closed_book", "false_premise", "grounded", "unanswerable"}
    assert all(c["rubric"] and c["question"] for c in suite["cases"])
