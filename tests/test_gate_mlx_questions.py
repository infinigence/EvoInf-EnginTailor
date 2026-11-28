"""Weight-free checks of the real-question acceptance authority."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from enginetailor.models.mlx import gate_questions as gate
from orchestrate.gate_registry import capability, validate_invocation


@pytest.mark.parametrize("steps,eos,expected", [(5, {5}, [4, 5]), (3, {7}, [4, 5, 6]), (1, {7}, [4])])
def test_reference_generation_keeps_eos_budget_and_cache_contract(steps, eos, expected):
    import torch
    from enginetailor.models.qwen3.reference_generation import reference_answer

    class Model:
        n_layers, n_kv, head_dim = 1, 1, 2
        device, dtype = "cpu", torch.float32

        def __init__(self):
            self.calls = []
            self.cache = None

        def forward(self, ids, cache):
            assert torch.is_inference_mode_enabled()
            assert ids.dtype == torch.long
            if self.cache is None:
                self.cache = cache
                assert cache.k[0].shape == (16, 1, 2)
            else:
                assert cache is self.cache
                assert len(ids) == 1
            self.calls.append((ids.tolist(), cache.len))
            cache.advance(len(ids))
            logits = torch.zeros(len(ids), 8)
            logits[-1, int(ids[-1]) + 1] = 1
            return logits

    model = Model()
    assert reference_answer(model, [1, 3], steps, 16, eos) == expected
    assert model.calls == [([1, 3], 0), *[([token], index + 2) for index, token in enumerate(expected[:-1])]]
    assert model.cache.len == len(expected) + 1


def test_reference_module_import_does_not_load_experiment_tools():
    # A fresh process detects a transitive import even if another test already
    # loaded the research tools. Importing this oracle needs no torch or MLX.
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", """
import sys
from enginetailor.models.qwen3.reference_generation import reference_answer
assert 'orchestrate.local_qa' not in sys.modules
assert 'orchestrate.local_experiment' not in sys.modules
assert 'torch' not in sys.modules
from orchestrate.change_policy import is_whole_file_protected
assert is_whole_file_protected('enginetailor/models/qwen3/reference_generation.py')
"""], cwd=root, check=True)


def test_research_entry_reuses_the_protected_reference_function():
    from enginetailor.models.qwen3.reference_generation import reference_answer
    from orchestrate import local_qa

    assert local_qa.reference_answer is reference_answer


def references(zh_steps=7, en_steps=7):
    return tuple(
        gate.ReferenceQuestion(case, (index + 1, 900),
            tuple(range(1000 * (index + 1), 1000 * (index + 1) +
                        (zh_steps if case.language == "zh" else en_steps))))
        for index, case in enumerate(gate.load_suite())
    )


def session_factory(rows, errors=None, corrupt_languages=("zh", "en")):
    sessions = []
    errors = errors or {}

    class Session:
        def __init__(self):
            self.row = rows[len(sessions)]
            self.position = 0
            self.corrupt_requests = []
            sessions.append(self)

        def prediction(self, corrupt):
            self.corrupt_requests.append(corrupt)
            value = self.row.tokens[self.position]
            wrong = self.position in errors.get(self.row.case.id, ())
            if wrong or (corrupt and self.row.case.language in corrupt_languages):
                value += 1
            return value

        def prefill_top1(self, prompt, corrupt=False):
            assert tuple(prompt) == self.row.prompt_ids
            return self.prediction(corrupt)

        def decode_top1(self, previous, corrupt=False):
            # Even after a prediction error, the next input must be the
            # reference token rather than the candidate's divergent output.
            assert previous == self.row.tokens[self.position]
            self.position += 1
            return self.prediction(corrupt)

    return Session, sessions


def test_fixture_is_immutable_and_balanced_real_questions(tmp_path, monkeypatch):
    cases = gate.load_suite()
    assert len(cases) == 16
    for language in gate.LANGUAGES:
        assert sum(case.language == language for case in cases) == 8
    original = json.loads((gate.SUITE_PATH.parent / "harry-potter-qa.json").read_text())
    chinese = {case.id: case.question for case in cases if case.language == "zh"}
    assert chinese == {row["id"]: row["question"] for row in original["cases"]}
    tampered = tmp_path / "changed.json"
    tampered.write_bytes(gate.SUITE_PATH.read_bytes() + b"\n")
    monkeypatch.setattr(gate, "SUITE_PATH", tampered)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        gate.load_suite()


def test_independent_real_requests_follow_reference_after_rounding_flip():
    rows = references()
    errors = {next(row.case.id for row in rows if row.case.language == language): (0,)
              for language in gate.LANGUAGES}
    factory, sessions = session_factory(rows, errors)
    result = gate.evaluate_questions(factory, rows)
    assert len(sessions) == 16
    assert result.passed
    assert result.aggregate.agree == 110
    assert result.aggregate.total == 112
    assert all(result.total == 56 for _, result in result.languages)


def test_aggregate_pass_cannot_mask_one_language_failure():
    rows = references(zh_steps=100, en_steps=10)
    english = next(row for row in rows if row.case.language == "en")
    factory, _ = session_factory(rows, {english.case.id: (0, 1, 2)})
    result = gate.evaluate_questions(factory, rows)
    assert result.aggregate.passed
    assert not dict(result.languages)["en"].passed
    assert not result.passed


def test_short_language_coverage_fails_without_lowering_threshold():
    rows = references(zh_steps=6, en_steps=7)
    factory, _ = session_factory(rows)
    result = gate.evaluate_questions(factory, rows)
    assert result.aggregate.passed
    assert not result.passed
    assert dict(result.languages)["zh"].total == 48


def test_control_must_convict_both_languages():
    rows = references()
    factory, sessions = session_factory(rows)
    result = gate.evaluate_questions(factory, rows, corrupt=True)
    assert result.control_convicted
    assert result.aggregate.agree == 0
    assert all(all(session.corrupt_requests) for session in sessions)
    factory, _ = session_factory(rows, corrupt_languages=("zh",))
    partial = gate.evaluate_questions(factory, rows, corrupt=True)
    assert not partial.control_convicted
    assert dict(partial.languages)["en"].passed


def test_missing_empty_or_duplicate_reference_requests_are_rejected():
    rows = references()
    with pytest.raises(ValueError, match="sixteen"):
        gate.evaluate_questions(lambda: None, rows[:-1])
    duplicated = (*rows[:-1], rows[0])
    with pytest.raises(ValueError, match="sixteen|unique"):
        gate.evaluate_questions(lambda: None, duplicated)
    empty = (replace(rows[0], tokens=()), *rows[1:])
    with pytest.raises(ValueError, match="must not be empty"):
        gate.evaluate_questions(lambda: None, empty)


@pytest.mark.parametrize("variant", gate.CANDIDATE_VARIANTS)
def test_registry_pins_faithful_selector_and_control(variant):
    module = "enginetailor.models.mlx.gate_questions"
    argv = ["python", "-m", module, f"--candidate-variant={variant}"]
    validate_invocation(module, argv, precision="bf16", fp8_baseline_attr="")
    assert capability(module).control.resolve(argv) == [*argv, "--negative-control"]
    assert gate.build_parser().parse_args(argv[3:]).candidate_variant == variant
    with pytest.raises(ValueError):
        validate_invocation(module, [*argv, "--prompt-tokens=32"],
                            precision="bf16", fp8_baseline_attr="")


def test_control_runs_no_engineering_prompt_or_timing(monkeypatch, capsys):
    rows = references()
    factory, _ = session_factory(rows)
    closed = []

    class Runner:
        new_session = staticmethod(factory)
        def __init__(self, *_args, **_kwargs):
            pass
        def close(self):
            closed.append(True)

    monkeypatch.setattr(gate, "resolve_snapshot", lambda *_: object())
    monkeypatch.setattr(gate, "load_tokenizer", lambda *_: object())
    monkeypatch.setattr(gate, "environment_manifest", lambda *a, **kw: {})
    monkeypatch.setattr(gate, "_reference_questions", lambda *_: rows)
    monkeypatch.setattr(gate, "MlxRunner", Runner)
    monkeypatch.setattr(gate, "build_prompt_ids", lambda *_: pytest.fail("control built timing prompt"))
    monkeypatch.setattr(gate, "benchmark_decode", lambda *a, **kw: pytest.fail("control ran timing"))
    assert gate.main(["--negative-control", "--candidate-variant", "fusion"]) == 0
    assert closed == [True]
    output = capsys.readouterr().out
    assert "CONTROL PASS" in output
    assert "GATE PASS" not in output
