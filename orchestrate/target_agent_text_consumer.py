"""Selected-consumer and request-boundary copies for the text-agent delivery.

CPU validation compares their ASTs with the trusted collector. Only the
post-timing absolute scorer is deferred to the controller's native suite.
"""
from __future__ import annotations
import contextlib
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from orchestrate.target_agent_text_protocol import LIMIT

def digest(value):
    data = value if isinstance(value, bytes) else json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_exclusive(path, value):
    """Publish one complete file atomically without replacing existing evidence."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def prepare_inputs(materialized, tokenizer, snapshot):
    manifest = materialized["manifest"]
    for name, key in (("tokenizer.json", "tokenizer_sha256"), ("tokenizer_config.json", "tokenizer_config_sha256")):
        if file_digest(Path(snapshot) / name) != manifest[key]:
            raise ValueError("tokenizer file differs from materialized suite")
    if digest(tokenizer.chat_template) != manifest["chat_template_sha256"]:
        raise ValueError("chat template differs from materialized suite")
    result = {}
    for request, row in zip(materialized["requests"], manifest["rows"]):
        rendered = tokenizer.apply_chat_template(request["messages"], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(ids) != row["input_tokens"] or not ids or any(type(token) is not int for token in ids):
            raise ValueError(f'actual chat-template token count differs for {request["id"]}')
        result[request["id"]] = {"rendered_prompt": rendered, "prompt_ids": ids}
    return result


def lock_path():
    common = Path.home() / ".cache/enginetailor/metal-measure.lock"
    override = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK")
    if override and Path(override).expanduser().resolve() != common.resolve():
        raise ValueError("text-agent evaluation requires the common Metal lock")
    return common


def validate_lock_fd(fd):
    expected, actual = lock_path().stat(), os.fstat(fd)
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError("inherited descriptor is not the common Metal lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def inherited_metal_lock_fd():
    """Find a real inherited lease; no environment assertion bypasses locking."""
    for entry in Path("/dev/fd").iterdir():
        try:
            descriptor = int(entry.name)
            if descriptor > 2:
                return validate_lock_fd(descriptor)
        except (OSError, ValueError):
            continue
    raise ValueError("no inherited common Metal lock descriptor")


def check_deadline():
    raw = os.environ.get("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC")
    if raw is None or not math.isfinite(float(raw)):
        raise ValueError("model collection requires a finite acceptance deadline")
    left = float(raw) - time.monotonic()
    if left <= 0:
        raise TimeoutError("text-agent collection deadline expired")
    return left


@contextlib.contextmanager
def deadline_guard(deadline_utc=None):
    previous = os.environ.get("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC")
    if deadline_utc:
        parsed = datetime.fromisoformat(deadline_utc.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("deadline must include its timezone")
        bound = time.monotonic() + parsed.timestamp() - time.time()
        if previous is not None:
            bound = min(bound, float(previous))
        os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = str(bound)
    prior_handler = signal.getsignal(signal.SIGALRM)
    prior_timer = signal.getitimer(signal.ITIMER_REAL)
    entered = time.monotonic()
    def expire(*_):
        raise TimeoutError("text-agent collection deadline expired")
    try:
        signal.signal(signal.SIGALRM, expire)
        remaining = check_deadline()
        signal.setitimer(signal.ITIMER_REAL, min(remaining, prior_timer[0]) if prior_timer[0] else remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,
            max(0.000001, prior_timer[0] - (time.monotonic() - entered)) if prior_timer[0] else 0,
            prior_timer[1])
        signal.signal(signal.SIGALRM, prior_handler)
        if previous is None:
            os.environ.pop("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", None)
        else:
            os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = previous


def selected_stream(runner, prompt_ids, eos_token_ids, *, max_new_tokens, vocab_size, teacher_tokens=None):
    """Consume the actual selected schedule with this request's explicit cap."""
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("positive per-request output cap required")
    count = len(teacher_tokens) if teacher_tokens is not None else max_new_tokens
    if not 0 < count <= max_new_tokens:
        raise ValueError("reference trajectory exceeds the per-request cap")
    stream = session = None
    tokens = []
    try:
        if callable(getattr(runner, "stream_tokens", None)):
            stream = runner.stream_tokens(prompt_ids, max_new_tokens=max_new_tokens,
                eos_token_ids=tuple(sorted(eos_token_ids)), teacher_tokens=teacher_tokens)
            if not callable(getattr(stream, "close", None)):
                raise ValueError("selected stream must be explicitly closeable")
        else:
            session = runner.new_session()
            def session_steps():
                token = int(session.prefill_top1(prompt_ids))
                for index in range(count):
                    yield token
                    if index + 1 < count:
                        previous = teacher_tokens[index] if teacher_tokens is not None else token
                        token = int(session.decode_top1(previous))
            stream = session_steps()
        for token in stream:
            if type(token) is not int or not 0 <= token < vocab_size or len(tokens) >= count:
                raise ValueError("selected stream emitted invalid IDs or exceeded request cap")
            tokens.append(token)
            yield token
            if teacher_tokens is None and token in eos_token_ids:
                break
        if teacher_tokens is not None:
            if len(tokens) != count:
                raise ValueError("selected stream omitted teacher-forced predictions")
        elif not tokens or (tokens[-1] not in eos_token_ids and len(tokens) != max_new_tokens):
            raise ValueError("selected stream stopped before EOS or this request's cap")
    finally:
        try:
            if stream is not None and callable(getattr(stream, "close", None)):
                stream.close()
        finally:
            try:
                if session is not None and callable(getattr(session, "close", None)):
                    session.close()
            finally:
                runner.mx.synchronize()


def numerical_agreement(predictions, references, *, corrupt=False, vocab_size):
    if len(predictions) != len(references) or not references:
        raise ValueError("teacher-forced prediction and reference coverage mismatch")
    if any(type(token) is not int or not 0 <= token < vocab_size for token in [*predictions, *references]):
        raise ValueError("invalid numerical token")
    actual = [(token + 1) % vocab_size for token in predictions] if corrupt else predictions
    agree = sum(actual_token == expected for actual_token, expected in zip(actual, references))
    return {"agree": agree, "total": len(references), "ratio": agree / len(references),
        "passed": agree / len(references) >= 0.98, "corrupt": corrupt}


def _case_filename(case_id, phase="cases"):
    return f"{phase}/{digest(case_id)}.json"


def _measure_case(request, prepared, metadata, tokenizer, eos, stream_factory, synchronize, memory, scoring):
    """One request, including fresh KV construction, terminal drain and decoding."""
    tokens, arrivals, error = [], [], None
    before = memory()
    started = time.perf_counter()
    stream = None
    try:
        stream = stream_factory()
        for token in stream:
            check_deadline()
            tokens.append(token)
            arrivals.append((time.perf_counter() - started) * 1000)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        try:
            if stream is not None:
                stream.close()
            synchronize()
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
    raw_text = tokenizer.decode(tokens, skip_special_tokens=False)
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    e2e = (time.perf_counter() - started) * 1000
    visible = len(tokens) - int(bool(tokens) and tokens[-1] in eos)
    reason = "error" if error else "stop" if tokens and tokens[-1] in eos else "length"
    timing = {"e2e_ms": e2e, "ttft_ms": arrivals[0] if visible else None,
        "tpot_ms": (arrivals[visible - 1] - arrivals[0]) / (visible - 1) if visible > 1 else None,
        "token_arrivals_ms": arrivals, "non_eos_output_tokens": visible,
        "boundary": "native request start through selected-stream drain, synchronization and full text decoding"}
    return {"id": request["id"], "request": request, "messages": request["messages"],
        **prepared, "metadata": metadata, "token_ids": tokens, "text": text, "raw_text": raw_text,
        "input_tokens": len(prepared["prompt_ids"]), "output_tokens": len(tokens),
        "finish_reason": reason, "error": error, "timing": timing,
        "memory": {"before": before, "after": memory()},
        "scoring": {"status": "deferred", "authority": "native suite controller after collection"}, "recorded_at": datetime.now(timezone.utc).isoformat()}


def run_owned_process(command, lock_fd, *, timeout=None):
    """Bound and reap only this invocation's model process group."""
    validate_lock_fd(lock_fd)
    allowance = min(check_deadline(), timeout) if timeout is not None else check_deadline()
    if not math.isfinite(allowance) or allowance <= 1:
        raise TimeoutError("insufficient time for a model process and cleanup")
    process = None
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    def interrupted(signum, _frame):
        raise InterruptedError(f"collection supervisor interrupted by signal {signum}")
    try:
        for signum in handlers:
            signal.signal(signum, interrupted)
        process = subprocess.Popen(command, pass_fds=(lock_fd,), start_new_session=True)
        try:
            code = process.wait(timeout=allowance - 1)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("model process exceeded its owned deadline") from exc
        if code:
            raise RuntimeError(f"model collection process exited with status {code}")
    finally:
        for signum in handlers:
            signal.signal(signum, lambda *_: None)
        try:
            if process is not None:
                # The process group is created here and never reused by other
                # jobs. Reap descendants even if the group leader exited first.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=0.5)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def memory_observations(row):
    """Check active peaks and contemporaneous active+cache snapshots separately."""
    memory = row.get("memory", {})
    if not isinstance(memory, dict):
        raise ValueError("request memory snapshots must be mappings")
    snapshots = [row.get("runtime_preparation_memory", {}),
                 memory.get("before", {}), memory.get("after", {})]
    peaks, observed_totals = [], []
    for stats in snapshots:
        if not isinstance(stats, dict):
            raise ValueError("preparation/before/after memory snapshots must be mappings")
        active, cached, peak = (stats.get(key) for key in ("active_bytes", "cache_bytes", "peak_bytes"))
        if any(type(value) is not int or value < 0 for value in (active, cached, peak)):
            raise ValueError("memory snapshots require nonnegative integer active, cache and peak bytes")
        if peak > LIMIT or active + cached > LIMIT:
            raise ValueError("active allocator peak or observed active+cache exceeds16GiB")
        peaks.append(peak)
        observed_totals.append(active + cached)
    return {"peak_memory_bytes": max(peaks),
            "max_observed_active_plus_cache_bytes": max(observed_totals),
            "full_lifetime_reserved_peak_bytes": None}


def normalized_rows(data):
    return [{**row, "finish_reason": "eos" if row["finish_reason"] == "stop" else row["finish_reason"],
             "visible_tokens": row["timing"]["non_eos_output_tokens"],
             **memory_observations(row)}
            for row in data["rows"]]


GENERATION = {"do_sample": False, "enable_thinking": False, "add_generation_prompt": True}

def validate_row(row, binding):
    """Validate representation and generation bounds before trusting a row."""
    request, tokens, prompt = row["request"], row["token_ids"], row["prompt_ids"]
    cap = request["generation"]["max_new_tokens"]
    vocab = binding["vocab_size"]
    if (row["id"] != request["id"] or row["messages"] != request["messages"]
            or not prompt or row["input_tokens"] != len(prompt) or row["output_tokens"] != len(tokens)
            or any(type(token) is not int or not 0 <= token < vocab for token in [*prompt, *tokens])
            or type(cap) is not int or cap <= 0 or len(tokens) > cap
            or any(request["generation"].get(key) != value for key, value in GENERATION.items())
            or not isinstance(row["text"], str) or not isinstance(row["raw_text"], str)):
        raise ValueError("invalid collection request or token representation")
    timing = row["timing"]
    arrivals = timing["token_arrivals_ms"]
    values = [timing["e2e_ms"], *arrivals, *[timing[key] for key in ("ttft_ms", "tpot_ms") if timing[key] is not None]]
    if (len(arrivals) != len(tokens) or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values)
            or arrivals != sorted(arrivals) or (arrivals and arrivals[-1] > timing["e2e_ms"])):
        raise ValueError("invalid request timing")
    if row["error"] is not None:
        if row["finish_reason"] != "error":
            raise ValueError("failed output lacks error finish reason")
        return
    if not tokens:
        raise ValueError("successful collection contains no generated token")
    if binding["role"] in ("teacher_forced", "oracle_teacher_forced"):
        if row["finish_reason"] != "teacher_forced":
            raise ValueError("numerical row does not declare teacher forcing")
        refs = row["reference_token_ids"]
        if (row["agreement"] != numerical_agreement(tokens, refs, vocab_size=vocab)
                or row["negative_control"] != numerical_agreement(tokens, refs, corrupt=True, vocab_size=vocab)):
            raise ValueError("teacher-forced counts or negative control mismatch")
    else:
        eos = set(binding["eos_token_ids"])
        if any(token in eos for token in tokens[:-1]):
            raise ValueError("free-running output continued after EOS")
        reason = "stop" if tokens[-1] in eos else "length"
        if row["finish_reason"] != reason or (reason == "length" and len(tokens) != cap):
            raise ValueError("output did not stop at EOS or its per-request cap")
    if binding["role"] not in {"numerical_reference", "oracle_teacher_forced"}:
        peak = row.get("runtime_preparation_memory", {}).get("peak_bytes")
        if type(peak) is not int or peak < 0:
            raise ValueError("MLX collection lacks the allocator peak before the first request reset")
    visible = len(tokens) - int(tokens[-1] in set(binding["eos_token_ids"]))
    expected_ttft = arrivals[0] if visible else None
    expected_tpot = (arrivals[visible - 1] - arrivals[0]) / (visible - 1) if visible > 1 else None
    if (timing["non_eos_output_tokens"] != visible or timing["ttft_ms"] != expected_ttft
            or timing["tpot_ms"] != expected_tpot):
        raise ValueError("visible token count or TTFT/TPOT differs from recorded arrivals")
