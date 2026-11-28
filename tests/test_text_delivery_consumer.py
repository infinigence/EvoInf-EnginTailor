"""CPU proof that delivery retains the selected consumer and trusted decisions."""
import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrate import target_agent_text_consumer as consumer

ROOT = Path(__file__).resolve().parents[1]


def definitions(path):
    return {node.name: node for node in ast.parse(path.read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def test_protocol_copy_has_identical_ast_except_module_documentation():
    trusted = ast.parse((ROOT / "enginetailor/models/mlx/agent_text_protocol.py").read_text())
    delivered = ast.parse((ROOT / "orchestrate/target_agent_text_protocol.py").read_text())
    assert ast.dump(ast.Module(body=trusted.body[1:], type_ignores=[])) == ast.dump(
        ast.Module(body=delivered.body[1:], type_ignores=[]))


def test_all_copied_consumer_functions_match_trusted_ast():
    original = definitions(ROOT / "enginetailor/models/mlx/agent_text_eval.py")
    delivery = definitions(Path(consumer.__file__))
    gate = definitions(ROOT / "enginetailor/models/mlx/gate_agent_text.py")
    assert set(delivery) == {
        "digest", "file_digest", "write_exclusive", "prepare_inputs",
        "lock_path", "validate_lock_fd", "inherited_metal_lock_fd", "check_deadline",
        "deadline_guard", "selected_stream", "numerical_agreement", "_case_filename",
        "_measure_case", "run_owned_process", "memory_observations", "normalized_rows", "validate_row"}
    for name, actual in delivery.items():
        expected = copy.deepcopy((gate if name in {"memory_observations", "normalized_rows"} else original)[name])
        actual = copy.deepcopy(actual)
        if name == "_measure_case":
            # Scoring is the sole post-timing expression intentionally moved
            # to the native controller; consumer, cleanup and all clocks match.
            permitted = ast.parse('{"status": "deferred", "authority": "native suite controller after collection"}', mode="eval").body
            for tree in (expected, actual):
                returned = tree.body[-1].value
                index = next(i for i, key in enumerate(returned.keys)
                             if isinstance(key, ast.Constant) and key.value == "scoring")
                if tree is actual:
                    assert ast.dump(returned.values[index]) == ast.dump(permitted)
                returned.values[index] = ast.Constant(value="post-timing-score")
        assert ast.dump(actual) == ast.dump(expected), name
    from enginetailor.models.mlx import agent_text_eval
    assert consumer.GENERATION == agent_text_eval.GENERATION


class Session:
    def __init__(self, values, events):
        self.values = iter(values)
        self.events = events

    def prefill_top1(self, prompt):
        self.events.append(("prefill", tuple(prompt)))
        return next(self.values)

    def decode_top1(self, token):
        self.events.append(("decode", token))
        return next(self.values)

    def close(self):
        self.events.append(("close-session",))


def runner(values):
    events = []
    def fresh():
        events.append(("fresh-session",))
        return Session(values, events)
    return SimpleNamespace(new_session=fresh,
        mx=SimpleNamespace(synchronize=lambda: events.append(("sync",)))), events


@pytest.mark.parametrize("cap", [256, 512, 1024])
def test_each_request_cap_is_consumed_and_closed(cap):
    engine, events = runner([10] * cap)
    result = list(consumer.selected_stream(engine, [1, 2], {99}, max_new_tokens=cap, vocab_size=100))
    assert result == [10] * cap
    assert events[0] == ("fresh-session",)
    assert sum(e[0] == "decode" for e in events) == cap - 1
    assert events[-2:] == [("close-session",), ("sync",)]


def test_eos_stops_without_extra_decode_and_teachers_use_reference_tokens():
    engine, events = runner([10, 99, 88])
    assert list(consumer.selected_stream(engine, [1], {99}, max_new_tokens=256, vocab_size=100)) == [10, 99]
    assert ("decode", 99) not in events
    engine, events = runner([10, 99, 88])
    assert list(consumer.selected_stream(engine, [1], {99}, max_new_tokens=256, vocab_size=100,
                                        teacher_tokens=[40, 41, 42])) == [10, 99, 88]
    assert [e for e in events if e[0] == "decode"] == [("decode", 40), ("decode", 41)]
    assert events[-2:] == [("close-session",), ("sync",)]


def test_early_consumer_close_drains_owned_session_and_synchronizes():
    engine, events = runner([10, 11])
    stream = consumer.selected_stream(engine, [1], {99}, max_new_tokens=256, vocab_size=100)
    assert next(stream) == 10
    stream.close()
    assert events[-2:] == [("close-session",), ("sync",)]


@pytest.mark.parametrize("values", [[100], [-1], []])
def test_invalid_or_short_session_still_closes(values):
    engine, events = runner(values)
    with pytest.raises((ValueError, RuntimeError)):
        list(consumer.selected_stream(engine, [1], {99}, max_new_tokens=256, vocab_size=100))
    assert events[-2:] == [("close-session",), ("sync",)]


def test_native_closeable_stream_keeps_the_selected_schedule():
    events = []
    def stream_tokens(prompt, **kwargs):
        events.append((prompt, kwargs))
        try:
            yield 8
            yield 99
        finally:
            events.append("closed")
    engine = SimpleNamespace(stream_tokens=stream_tokens,
        mx=SimpleNamespace(synchronize=lambda: events.append("synchronized")))
    assert list(consumer.selected_stream(engine, [1], {99}, max_new_tokens=512, vocab_size=100)) == [8, 99]
    assert events[0][1] == {"max_new_tokens": 512, "eos_token_ids": (99,), "teacher_tokens": None}
    assert events[-2:] == ["closed", "synchronized"]


def test_request_timing_includes_close_sync_and_complete_text_decode(monkeypatch):
    events = []
    ticks = iter([0, .001, .002, .009])
    monkeypatch.setattr(consumer.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(consumer, "check_deadline", lambda: 60)
    def stream():
        try:
            yield 10
            yield 99
        finally:
            events.append("close")
    def decode(tokens, skip_special_tokens):
        events.append(("decode", skip_special_tokens))
        return "answer"
    result = consumer._measure_case({"id": "case", "messages": []},
        {"prompt_ids": [1], "rendered_prompt": "request"}, {}, SimpleNamespace(decode=decode), {99},
        stream, lambda: events.append("sync"),
        lambda: {"active_bytes": 1, "cache_bytes": 2, "peak_bytes": 3}, None)
    assert result["timing"]["e2e_ms"] == 9
    assert result["timing"]["ttft_ms"] == 1
    assert result["timing"]["tpot_ms"] is None
    assert events == ["close", "sync", ("decode", False), ("decode", True)]
    assert result["scoring"]["status"] == "deferred"


def test_atomic_evidence_cannot_overwrite_a_failed_attempt(tmp_path):
    path = tmp_path / "evidence.json"
    consumer.write_exclusive(path, {"status": "failed"})
    with pytest.raises(FileExistsError):
        consumer.write_exclusive(path, {"status": "PASS"})
    assert '"failed"' in path.read_text()


def test_deadline_guard_preserves_a_stricter_inherited_deadline(monkeypatch):
    import time
    from datetime import datetime, timezone, timedelta
    original = str(time.monotonic() + 30)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", original)
    with consumer.deadline_guard((datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()):
        assert float(os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"]) <= float(original)
    assert os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] == original


def test_common_lock_requires_real_descriptor_and_rejects_other_paths(tmp_path, monkeypatch):
    import fcntl
    lock = tmp_path / "metal.lock"
    lock.touch()
    other = tmp_path / "other.lock"
    other.touch()
    monkeypatch.setattr(consumer, "lock_path", lambda: lock)
    with lock.open("r+") as held, other.open("r+") as wrong:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert consumer.validate_lock_fd(held.fileno()) == held.fileno()
        with pytest.raises(ValueError):
            consumer.validate_lock_fd(wrong.fileno())

def test_owned_timeout_reaps_descendants_and_preserves_an_unrelated_process(tmp_path, monkeypatch):
    import fcntl
    import subprocess
    import sys
    import time
    lock = tmp_path / "metal.lock"
    lock.touch()
    monkeypatch.setattr(consumer, "lock_path", lambda: lock)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 10))
    pid_file = tmp_path / "owned-child.pid"
    program = (
        "import os, pathlib, subprocess, sys, time; "
        "os.fstat(int(sys.argv[2])); "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)"
    )
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        with lock.open("r+") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(TimeoutError):
                consumer.run_owned_process(
                    [sys.executable, "-c", program, str(pid_file), str(held.fileno())],
                    held.fileno(), timeout=1.5)
        assert unrelated.poll() is None
        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            status = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                                    capture_output=True, text=True).stdout.strip()
            if not status or status.startswith("Z"):
                break
            time.sleep(.02)
        assert not status or status.startswith("Z"), status
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=2)
