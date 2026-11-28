"""Bound, offline collection for the materialized text-agent development suite.

This collector records evidence; it does not confer hardware qualification or
replace the independent gate and complete-answer semantic review. Each source
arm must run in a fresh Python process. Model work requires the common Metal
lease and a finite inherited or explicit deadline.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

CONTROL_ROOT = Path(__file__).resolve().parents[3]
if str(CONTROL_ROOT) not in sys.path:
    sys.path.insert(0, str(CONTROL_ROOT))
SUITE_ROOT = CONTROL_ROOT / "targets/text-agent-eval-v1"
SCHEMA = "enginetailor.agent_text_collection.v1"
ROLES = ("behavioral_reference", "candidate", "numerical_reference", "teacher_forced", "oracle_teacher_forced")
GENERATION = {"do_sample": False, "enable_thinking": False, "add_generation_prompt": True}
_LOCK_FD = None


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


def _suite():
    spec = importlib.util.spec_from_file_location("_agent_text_suite", SUITE_ROOT / "suite.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_materialized(path):
    """Validate every materialized request and its exact seed/scorer provenance."""
    path = Path(path).resolve(strict=True)
    suite = _suite()
    manifest = suite.strict_json((path / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("suite_id") != "text-agent-eval-v1":
        raise ValueError("unsupported materialized suite manifest")
    if manifest.get("source_sha256") != {name: file_digest(SUITE_ROOT / name)
            for name in ("cases.json", "profiles.json", "sources.json", "suite.py")}:
        raise ValueError("materialized suite source hashes differ from the trusted suite")
    if (file_digest(path / "requests.jsonl") != manifest.get("requests_sha256")
            or file_digest(path / "answer-key.json") != manifest.get("answer_key_sha256")):
        raise ValueError("materialized requests or answer-key hash mismatch")
    requests = [suite.strict_json(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    keys = suite.strict_json((path / "answer-key.json").read_text())
    rows = manifest["rows"]
    ids = [request["id"] for request in requests]
    if (len(ids) != len(set(ids)) or len(ids) != manifest.get("instance_count")
            or [row["id"] for row in rows] != ids or set(keys) != set(ids)):
        raise ValueError("request, metadata and scoring IDs must match exactly")
    seeds = {case["id"]: case for case in suite.validate()}
    if manifest.get("seed_count") != len(seeds):
        raise ValueError("seed coverage mismatch")
    profiles = suite.read("profiles.json")
    expected = [f'{case["id"]}--{bucket}--{position}' for case in seeds.values()
        for bucket in profiles["input_buckets"] if bucket == "short" or case["long_context_eligible"]
        for position in (["natural"] if bucket == "short" else profiles["positions"])]
    if ids != expected:
        raise ValueError("materialization must contain the entire ordered suite")
    for request, row in zip(requests, rows):
        seed = seeds[row["seed_id"]]
        if request["id"] != f'{seed["id"]}--{row["bucket"]}--{row["evidence_position"]}':
            raise ValueError("instance identity differs from its declared seed or position")
        generation = {**GENERATION, "max_new_tokens": seed["max_new_tokens"]}
        if (request.get("generation") != generation or digest(request) != row["request_sha256"]
                or row["max_new_tokens"] != seed["max_new_tokens"]
                or row["required_context_tokens"] != row["input_tokens"] + seed["max_new_tokens"]):
            raise ValueError("request hash or per-case generation contract mismatch")
        for field in ("family", "language", "mode", "output_class"):
            if row[field] != seed[field]:
                raise ValueError("seed metadata mismatch")
        # Reconstruct authored messages, noise and transformed keys. A new hash
        # alone must not authorize edited prompts or easier scoring keys.
        case, bank, mapping = suite.neutral_ids(seed, suite.distractors(seed["language"]))
        count = row["distractor_documents"]
        if type(count) is not int or not 0 <= count <= len(bank):
            raise ValueError("invalid distractor count")
        noise = bank[:count]
        position = "front" if row["evidence_position"] == "natural" else row["evidence_position"]
        expected_key = {"seed_id": seed["id"], "scoring": case["scoring"],
            "evidence_id_map": {doc["id"]: mapping[doc["id"]] for doc in seed["documents"]}}
        if (request["messages"] != suite.messages(case, noise, position)
                or keys[request["id"]] != expected_key or digest(noise) != row["distractor_sha256"]):
            raise ValueError("authored messages, distractors or scoring key mismatch")
        bounds = profiles["input_buckets"][row["bucket"]]
        if not bounds["min_tokens"] <= row["input_tokens"] <= bounds["max_tokens"]:
            raise ValueError("input bucket mismatch")
    binding = {name: file_digest(path / name) for name in ("manifest.json", "requests.jsonl", "answer-key.json")}
    return {"manifest": manifest, "requests": requests, "keys": keys, "binding": binding}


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


@contextlib.contextmanager
def metal_lock(inherited_fd=None):
    global _LOCK_FD
    previous = _LOCK_FD
    owned = inherited_fd is None
    if owned:
        lock_path().parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(lock_path(), os.O_RDWR | os.O_CREAT, 0o600)
    else:
        descriptor = int(inherited_fd)
    try:
        validate_lock_fd(descriptor)
        os.set_inheritable(descriptor, True)
        _LOCK_FD = descriptor
        yield descriptor
    finally:
        _LOCK_FD = previous
        if owned:
            os.close(descriptor)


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


def teacher_forced(runner, prompt_ids, reference_tokens, *, max_new_tokens, eos_token_ids, vocab_size):
    return list(selected_stream(runner, prompt_ids, eos_token_ids,
        max_new_tokens=max_new_tokens, vocab_size=vocab_size, teacher_tokens=reference_tokens))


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
        "scoring": _suite().grade(scoring, text), "recorded_at": datetime.now(timezone.utc).isoformat()}


def _source_binding(root, expected):
    from enginetailor.models.mlx.bench_realqa import runtime_bindings
    from orchestrate.semantic_compare import clean_commit, commit_pin
    root = Path(root).resolve(strict=True)
    if clean_commit(root) != commit_pin(root, expected):
        raise ValueError("source HEAD does not match the exact committed source")
    return {"commit": expected, "runtime_bindings": runtime_bindings(root)}


def _runtime_module(root):
    # A paired benchmark must use processes, never switch an existing engine's
    # cached imports to the other source arm.
    for name, module in tuple(sys.modules.items()):
        if name.startswith("enginetailor.models.mlx.m4.") and name != "enginetailor.models.mlx.m4.support":
            path = getattr(module, "__file__", None)
            if path and not Path(path).resolve().is_relative_to(root):
                raise ValueError("runtime already imported from another source; use a fresh process")
    from enginetailor.models.mlx.bench_realqa import runtime_module
    return runtime_module(root)


def oracle_prefill(model, input_ids, cache, *, chunk_size=None, synchronize=lambda: None):
    """Explicit adapter over unchanged Qwen3.forward and its owned KVCache."""
    if not len(input_ids):
        raise ValueError("oracle prompt must not be empty")
    if chunk_size is not None and chunk_size != 512:
        raise ValueError("the reviewed oracle adapter uses a fixed 512-token chunk")
    if chunk_size is None:
        return model.forward(input_ids, cache)
    logits = None
    for offset in range(0, len(input_ids), chunk_size):
        logits = None
        logits = model.forward(input_ids[offset:offset + chunk_size], cache)
        synchronize()
    return logits


@contextlib.contextmanager
def _oracle(snapshot, *, chunk_size=None):
    import gc
    import torch
    from enginetailor.checkpoint import load_safetensors_checkpoint
    from enginetailor.kv_cache import KVCache
    from enginetailor.models.mlx.m4.reference import Qwen3
    if Path(sys.modules[Qwen3.__module__].__file__).resolve() != CONTROL_ROOT / "enginetailor/models/mlx/m4/reference.py":
        raise ValueError("reference oracle import escaped the trusted control source")
    if not torch.backends.mps.is_available():
        raise RuntimeError("the trusted numerical reference requires PyTorch/MPS")
    cfg, weights = load_safetensors_checkpoint(str(snapshot.path), device="mps", dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, "mps")
    def stream(prompt, cap, eos, teacher_tokens=None):
        # Full-prompt execution remains the default. Chunking is a separately
        # bound, explicit gate adaptation and never an OOM fallback.
        with torch.inference_mode():
            cache = KVCache(model.n_layers, len(prompt) + cap, model.n_kv, model.head_dim, model.device, model.dtype)
            logits = oracle_prefill(model, torch.tensor(prompt, dtype=torch.long, device=model.device), cache,
                chunk_size=chunk_size, synchronize=torch.mps.synchronize)
            count = len(teacher_tokens) if teacher_tokens is not None else cap
            for index in range(count):
                token = int(logits[-1].argmax())
                torch.mps.synchronize()
                yield token
                if (teacher_tokens is None and token in eos) or index + 1 == count:
                    break
                previous = teacher_tokens[index] if teacher_tokens is not None else token
                logits = model.forward(torch.tensor([previous], dtype=torch.long, device=model.device), cache)
    def memory():
        return {"active_bytes": int(torch.mps.current_allocated_memory()),
            "driver_bytes": int(torch.mps.driver_allocated_memory()), "peak_bytes": None}
    try:
        yield stream, torch.mps.synchronize, memory
    finally:
        del model, weights, cfg
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()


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


def load_collection(path, require_complete=True):
    """Read only self-consistent complete evidence, or explicit partial records."""
    path = Path(path).resolve(strict=True)
    manifest = _suite().strict_json((path / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA or digest(manifest["binding"]) != manifest.get("binding_sha256"):
        raise ValueError("collection manifest binding mismatch")
    ids = manifest["binding"]["case_ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("collection case IDs invalid")
    rows = []
    artifacts = {"manifest.json": file_digest(path / "manifest.json")}
    for phase in (["warmup", "cases"] if manifest["binding"].get("warmup") else ["cases"]):
        for case_id in ids:
            name = _case_filename(case_id, phase)
            file = path / name
            if not file.exists() and not require_complete:
                continue
            envelope = _suite().strict_json(file.read_text())
            row = envelope["row"]
            if (envelope.get("sha256") != digest(row) or row.get("id") != case_id
                    or envelope.get("binding_sha256") != manifest["binding_sha256"]):
                raise ValueError("case record hash or source binding mismatch")
            validate_row(row, manifest["binding"])
            artifacts[name] = file_digest(file)
            if phase == "cases":
                rows.append(row)
    receipt = None
    if (path / "receipt.json").exists():
        receipt = _suite().strict_json((path / "receipt.json").read_text())
        if (receipt.get("artifacts") != artifacts or receipt.get("schema") != SCHEMA
                or receipt.get("status") != "completed"
                or receipt.get("binding_sha256") != manifest["binding_sha256"]
                or len(rows) != len(ids) or any(row["error"] is not None for row in rows)):
            raise ValueError("collection receipt coverage or file hashes mismatch")
    elif require_complete:
        raise ValueError("collection lacks completed receipt")
    return {"manifest": manifest, "rows": rows, "receipt": receipt}


def collect(materialized, output, runtime_worktree, expected_commit, snapshot, *, role="candidate",
            case_ids=None, reference=None, resume=True, warmup=False, oracle_prefill_chunk_size=None):
    """Collect one immutable source arm. Caller holds ``metal_lock()``."""
    if _LOCK_FD is None:
        raise ValueError("collect requires a real Metal lease via metal_lock()")
    validate_lock_fd(_LOCK_FD)
    check_deadline()
    if role not in ROLES or (role in ("teacher_forced", "oracle_teacher_forced")) != (reference is not None):
        raise ValueError("only teacher-forced collection takes a numerical reference")
    if oracle_prefill_chunk_size is not None and (oracle_prefill_chunk_size != 512 or role not in ("numerical_reference", "oracle_teacher_forced")):
        raise ValueError("512-token oracle adaptation is explicit and only applies to MPS reference collection")
    if warmup and (resume or role != "candidate"):
        raise ValueError("performance warmup requires candidate role and no resume")
    from enginetailor.models.mlx.contracts import DEFAULT_MODEL, DEFAULT_REVISION
    from enginetailor.models.mlx.snapshot import resolve_snapshot, snapshot_manifest
    from enginetailor.models.mlx.m4.support import package_versions, environment_manifest
    from transformers import AutoTokenizer
    root, output = Path(runtime_worktree).resolve(strict=True), Path(output).resolve()
    snapshot = Path(snapshot).expanduser().resolve(strict=True)
    if not snapshot.is_dir():
        raise ValueError("an existing local snapshot is required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ENGINETAILOR_MODEL_DIR=str(snapshot))
    if any(name.startswith(("ENGINETAILOR_MLX_", "MLX_")) for name in os.environ):
        raise ValueError("runtime selection overrides are forbidden in bound collection")
    source = _source_binding(root, expected_commit)
    snap = resolve_snapshot(DEFAULT_MODEL, DEFAULT_REVISION)
    snapshot_hash, snapshot_files = snapshot_manifest(snapshot)
    data = load_materialized(materialized)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
    versions = package_versions()
    if any(versions[name] != data["manifest"][name + "_version"] for name in ("transformers", "tokenizers")):
        raise ValueError("tokenizer library versions differ from materialization")
    prepared = prepare_inputs(data, tokenizer, snapshot)
    ids = [request["id"] for request in data["requests"]]
    case_ids = list(case_ids) if case_ids is not None else ids
    if not case_ids or len(set(case_ids)) != len(case_ids) or set(case_ids) - set(ids):
        raise ValueError("case selection must contain unique materialized IDs")
    reference_data = load_collection(reference) if reference is not None else None
    references = {}
    if reference_data:
        reference_binding = reference_data["manifest"]["binding"]
        if (reference_binding["role"] != "numerical_reference"
                or reference_binding["materialized"] != data["binding"]
                or reference_binding["snapshot"]["manifest_sha256"] != snapshot_hash):
            raise ValueError("teacher forcing requires matching trusted numerical originals")
        references = {row["id"]: row for row in reference_data["rows"]}
        if any(case_id not in references or references[case_id]["error"] for case_id in case_ids):
            raise ValueError("teacher forcing reference is missing or failed")
    config = json.loads((snapshot / "config.json").read_text())
    eos = json.loads((snapshot / "generation_config.json").read_text())["eos_token_id"]
    eos = {int(token) for token in eos} if isinstance(eos, list) else {int(eos)}
    vocab_size = int(config["vocab_size"])
    if not eos or any(not 0 <= token < vocab_size for token in eos):
        raise ValueError("checkpoint EOS contract invalid")
    oracle_paths = ("enginetailor/models/mlx/m4/reference.py", "enginetailor/checkpoint.py", "enginetailor/kv_cache.py")
    selection = "public" if role == "behavioral_reference" else "pytorch_mps" if role in ("numerical_reference", "oracle_teacher_forced") else "fusion"
    binding = {"role": role, "source": source, "materialized": data["binding"],
        "snapshot": {"model": DEFAULT_MODEL, "revision": DEFAULT_REVISION,
            "manifest_sha256": snapshot_hash, "files": [list(row) for row in snapshot_files]},
        "case_ids": case_ids, "warmup": warmup, "generation": GENERATION,
        "collector_sha256": file_digest(__file__), "suite_scoring_sha256": file_digest(SUITE_ROOT / "suite.py"),
        "oracle_sha256": {name: file_digest(CONTROL_ROOT / name) for name in oracle_paths},
        "versions": versions, "environment": environment_manifest(snap, mlx_variant=selection),
        "reference_receipt_sha256": file_digest(Path(reference) / "receipt.json") if reference else None,
        "numerical_threshold": 0.98, "selection": selection, "eos_token_ids": sorted(eos),
        "oracle_prefill": {"strategy": "fixed_chunks" if oracle_prefill_chunk_size else "full_prompt",
            "chunk_size": oracle_prefill_chunk_size} if selection == "pytorch_mps" else None,
        "vocab_size": vocab_size, "context_policy": "no truncation; required input+cap <= checkpoint max_position_embeddings; hardware support unqualified"}
    if output.exists() and not resume:
        raise ValueError("fresh measurement output already exists; redraw/overwrite forbidden")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        current = load_collection(output, require_complete=False)
        if current["manifest"]["binding"] != binding:
            raise ValueError("resume binding differs from frozen collection")
        if current["receipt"] is not None:
            return load_collection(output)
    else:
        if any(output.iterdir()):
            raise ValueError("nonempty output lacks its original manifest")
        write_exclusive(output / "manifest.json", {"schema": SCHEMA, "binding": binding,
            "binding_sha256": digest(binding), "started_at": datetime.now(timezone.utc).isoformat(),
            "hardware_qualified": False, "full_suite": case_ids == ids,
            "protocol": "fresh KV, greedy no-think, complete native response; EOS excluded from TTFT/TPOT; semantic review required"})
    requests = {row["id"]: row for row in data["requests"]}
    metadata = {row["id"]: row for row in data["manifest"]["rows"]}
    for case_id in case_ids:
        if metadata[case_id]["required_context_tokens"] > int(config["max_position_embeddings"]):
            raise ValueError("request exceeds checkpoint context declaration; truncation forbidden")
    runner = None
    weight_dtypes = {"bfloat16": "trusted MPS loader dtype"}
    with contextlib.ExitStack() as stack:
        if role in ("numerical_reference", "oracle_teacher_forced"):
            oracle_stream, synchronize, memory = stack.enter_context(_oracle(snap, chunk_size=oracle_prefill_chunk_size))
            selected_api = "trusted PyTorch/MPS Qwen3.forward"
        else:
            module = _runtime_module(root)
            runner = module.MlxRunner(snap, variant="public") if role == "behavioral_reference" else module.MlxRunner(snap)
            stack.callback(runner.close)
            if runner.variant != selection:
                raise ValueError("runner selection differs from the bound variant")
            from mlx.utils import tree_flatten
            from collections import Counter
            weight_dtypes = dict(Counter(str(value.dtype).rsplit(".", 1)[-1].lower()
                for _, value in tree_flatten(runner.model.parameters())))
            if set(weight_dtypes) != {"bfloat16"} or runner.weight_dtypes != dict(sorted(weight_dtypes.items())):
                raise ValueError("actual selected model parameters are not exclusively BF16")
            synchronize, memory = runner.mx.synchronize, runner.memory_stats
            selected_api = "MlxRunner.stream_tokens" if callable(getattr(runner, "stream_tokens", None)) else "Session.prefill_top1/decode_top1"
        preparation_memory = memory()
        for phase in (["warmup", "cases"] if warmup else ["cases"]):
            for case_id in case_ids:
                check_deadline()
                path = output / _case_filename(case_id, phase)
                if path.exists():
                    prior = _suite().strict_json(path.read_text())["row"]
                    if prior["error"]:
                        raise ValueError("failed case cannot be retried in its original collection")
                    continue
                request = requests[case_id]
                prompt = prepared[case_id]["prompt_ids"]
                cap = request["generation"]["max_new_tokens"]
                teacher = references[case_id]["token_ids"] if references else None
                if teacher is not None and references[case_id]["prompt_ids"] != prompt:
                    raise ValueError("reference prompt IDs differ from actual request")
                if runner is not None:
                    runner.reset_peak_memory()
                    stream_factory = lambda: selected_stream(runner, prompt, eos,
                        max_new_tokens=cap, vocab_size=vocab_size, teacher_tokens=teacher)
                else:
                    stream_factory = lambda: oracle_stream(prompt, cap, eos, teacher_tokens=teacher)
                row = _measure_case(request, prepared[case_id], metadata[case_id], tokenizer,
                    eos, stream_factory, synchronize, memory, data["keys"][case_id]["scoring"])
                row.update(selected_api=selected_api, phase=phase, runtime_weight_dtypes=weight_dtypes,
                           runtime_preparation_memory=preparation_memory)
                if teacher is not None and not row["error"]:
                    row["finish_reason"] = "teacher_forced"
                    row["reference_token_ids"] = teacher
                    row["agreement"] = numerical_agreement(row["token_ids"], teacher, vocab_size=vocab_size)
                    row["negative_control"] = numerical_agreement(row["token_ids"], teacher, corrupt=True, vocab_size=vocab_size)
                write_exclusive(path, {"row": row, "sha256": digest(row), "binding_sha256": digest(binding)})
                print("AGENT_TEXT_CASE_JSON " + json.dumps({"id": case_id, "phase": phase,
                    "finish_reason": row["finish_reason"], "output_tokens": row["output_tokens"],
                    "e2e_ms": row["timing"]["e2e_ms"], "error": row["error"]}), flush=True)
                if row["error"]:
                    raise RuntimeError(f"case {case_id} failed; partial evidence preserved")
    if _source_binding(root, expected_commit) != source or snapshot_manifest(snapshot)[0] != snapshot_hash:
        raise ValueError("source or checkpoint changed during collection")
    if load_materialized(materialized)["binding"] != data["binding"]:
        raise ValueError("materialized suite changed during collection")
    artifacts = {"manifest.json": file_digest(output / "manifest.json")}
    for phase in (["warmup", "cases"] if warmup else ["cases"]):
        artifacts.update({_case_filename(case_id, phase): file_digest(output / _case_filename(case_id, phase)) for case_id in case_ids})
    write_exclusive(output / "receipt.json", {"schema": SCHEMA, "status": "completed",
        "binding_sha256": digest(binding), "artifacts": artifacts,
        "completed_at": datetime.now(timezone.utc).isoformat()})
    return load_collection(output)


def compare(reference, candidate):
    original, current = load_collection(reference), load_collection(candidate)
    a, b = original["manifest"]["binding"], current["manifest"]["binding"]
    if (a["role"] not in ("numerical_reference", "behavioral_reference") or b["role"] != "candidate"
            or a["materialized"] != b["materialized"] or a["snapshot"] != b["snapshot"]
            or a["case_ids"] != b["case_ids"]):
        raise ValueError("comparison needs matching frozen originals and candidate coverage")
    pairs = []
    for left, right in zip(original["rows"], current["rows"]):
        if left["prompt_ids"] != right["prompt_ids"] or left["request"] != right["request"]:
            raise ValueError("comparison input mismatch")
        pairs.append({"id": left["id"], "original": left, "candidate": right,
            "original_quality": left["scoring"], "candidate_quality": right["scoring"],
            "unchanged_text": left["text"] == right["text"],
            "semantic_verdict": "needs_review", "rationale": None})
    return {"schema": "enginetailor.agent_text_comparison.v1",
        "original_receipt_sha256": file_digest(Path(reference) / "receipt.json"),
        "candidate_receipt_sha256": file_digest(Path(candidate) / "receipt.json"),
        "original_source": a["source"]["commit"], "candidate_source": b["source"]["commit"],
        "pairs": pairs, "status": "needs_semantic_review",
        "policy": "Absolute answer-key quality and candidate regression are separate; unchanged original errors are not new regressions."}


def oracle_parity(reference, candidate):
    """Expose chunked-reference drift for review; this does not approve it."""
    original, adapted = load_collection(reference), load_collection(candidate)
    a, b = original["manifest"]["binding"], adapted["manifest"]["binding"]
    if (a["role"] != "numerical_reference" or b["role"] != "oracle_teacher_forced"
            or a["oracle_prefill"] != {"strategy": "full_prompt", "chunk_size": None}
            or b["oracle_prefill"] != {"strategy": "fixed_chunks", "chunk_size": 512}
            or b["reference_receipt_sha256"] != file_digest(Path(reference) / "receipt.json")
            or any(a[key] != b[key] for key in ("case_ids", "source", "snapshot", "materialized", "oracle_sha256"))):
        raise ValueError("oracle parity requires the same source and full-versus-512 teacher-forced arms")
    cases = []
    for left, right in zip(original["rows"], adapted["rows"]):
        if left["prompt_ids"] != right["prompt_ids"] or left["token_ids"] != right["reference_token_ids"]:
            raise ValueError("oracle adaptation did not follow the frozen original trajectory")
        cases.append({"id": left["id"], "prompt_ids": left["prompt_ids"],
            "reference_token_ids": left["token_ids"], "adapted_predictions": right["token_ids"],
            "agreement": right["agreement"], "negative_control": right["negative_control"],
            "drift_positions": [index for index, (x, y) in enumerate(zip(left["token_ids"], right["token_ids"])) if x != y]})
    agree = sum(row["agreement"]["agree"] for row in cases)
    total = sum(row["agreement"]["total"] for row in cases)
    return {"schema": "enginetailor.agent_text_oracle_adaptation.v1", "status": "needs_review",
        "full_reference_receipt_sha256": file_digest(Path(reference) / "receipt.json"),
        "chunked_reference_receipt_sha256": file_digest(Path(candidate) / "receipt.json"),
        "cases": cases, "aggregate": {"agree": agree, "total": total, "ratio": agree / total,
            "passed": agree / total >= 0.98},
        "scope": "Only these observed full-prefill trajectories; long-context qualification remains separate."}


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("collect")
    for name in ("materialized", "output", "runtime-worktree", "expected-commit", "snapshot"):
        run.add_argument("--" + name, required=True)
    run.add_argument("--role", choices=ROLES, default="candidate")
    run.add_argument("--case-id", action="append", dest="case_ids")
    run.add_argument("--reference")
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--warmup", action="store_true")
    run.add_argument("--lock-fd", type=int)
    run.add_argument("--deadline-utc")
    run.add_argument("--timeout-seconds", type=float)
    run.add_argument("--oracle-prefill-chunk-size", type=int, choices=(512,))
    run.add_argument("--_collect-child", action="store_true", help=argparse.SUPPRESS)
    check = commands.add_parser("compare")
    check.add_argument("--reference", required=True)
    check.add_argument("--candidate", required=True)
    check.add_argument("--output", required=True)
    parity = commands.add_parser("oracle-parity")
    for name in ("reference", "candidate", "output"):
        parity.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    if args.command in ("compare", "oracle-parity"):
        result = (compare if args.command == "compare" else oracle_parity)(args.reference, args.candidate)
        write_exclusive(args.output, result)
        print(json.dumps({"status": result["status"], "cases": len(result.get("pairs", result.get("cases", [])))}))
    else:
        with metal_lock(args.lock_fd), deadline_guard(args.deadline_utc):
            if not args._collect_child:
                arguments = list(argv) if argv is not None else sys.argv[1:]
                command = [sys.executable, "-P", str(Path(__file__).resolve()), *arguments,
                    "--_collect-child", "--lock-fd", str(_LOCK_FD)]
                run_owned_process(command, _LOCK_FD, timeout=args.timeout_seconds)
                return 0
            result = collect(args.materialized, args.output, args.runtime_worktree,
                args.expected_commit, args.snapshot, role=args.role, case_ids=args.case_ids,
                reference=args.reference, resume=not args.no_resume, warmup=args.warmup,
                oracle_prefill_chunk_size=args.oracle_prefill_chunk_size)
        print("AGENT_TEXT_COLLECTION_JSON " + json.dumps({"output": str(Path(args.output).resolve()),
            "role": args.role, "rows": len(result["rows"]), "receipt_sha256": file_digest(Path(args.output) / "receipt.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
