"""Manifest-bound public Qwen3 M4 realQA interface; public run.py owns the lock.

Only the fixed promoted runtime/oracle closure and standard library are imported.
This adapter never opens a campaign, task, Git checkout, scheduler or device lease.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SUITE = "targets/qwen3-06b-m4-bf16/optimization-qa.json"
SUITE_SHA256 = "502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a"
GENERATION = {"sampling": "greedy", "thinking": False, "max_new_tokens": 160,
              "max_context": 2048, "stop": "checkpoint EOS or token budget"}
LIMIT = 17179869184
VOCAB = 151936
METRIC = "equal_category_geomean_complete_answer_e2e_ms"
QUARTETS = tuple("ABBA" if i % 2 == 0 else "BAAB" for i in range(10))
PROTOCOL = {
    "schema": "enginetailor.public_realqa_protocol.v2",
    "resource_policy": "host-swap-telemetry-v1; valid nonnegative nondecreasing counters; allocator peak<=16GiB",
    "quartets": list(QUARTETS), "source_pair": "same immutable public manifest for A and B",
    "arms": 40, "cases": 16,
    "arm": "fresh child process/model; ordered16 HTTP warmup then ordered16 HTTP measured then ordered16 native diagnostic",
    "primary": "HTTP client request start through terminal SSE/[DONE]/response closure",
    "transport": "loopback HTTP/1.0; one raw token per flushed SSE event; no prompt cache",
    "ttft_tpot": "complete-event arrival before JSON parsing; terminal EOS excluded from visible tokens; single-visible-token TPOT unavailable",
    "generation": GENERATION,
    "selected_stream": "closeable stream_tokens(prompt,max_new_tokens,eos_token_ids,teacher_tokens=None) if present; otherwise Session.prefill_top1/decode_top1",
    "aggregate": "per-arm equal-category geometric mean; overall geometric mean of all40 arm scores; per-case medians and category scores retained",
    "speed_admission": False, "no_trimming_or_redraw": True,
}
BENCH_SCHEMA = "enginetailor.public_realqa_benchmark.v1"
SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT)


class OwnedTermination(BaseException):
    def __init__(self, signum):
        self.signum = signum


def group_alive(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextlib.contextmanager
def defer_signals():
    handlers = {signum: signal.getsignal(signum) for signum in SIGNALS}
    try:
        for signum in handlers:
            signal.signal(signum, signal.SIG_IGN)
        yield
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


@contextlib.contextmanager
def owned_process(argv, *, root, log, grace):
    """Supervise one owned process group, including survive-leader children.

    Nested arm/server groups have shorter cleanup grace than their parents.
    Repeated signals forward during cleanup without interrupting waits.
    """
    process, pending = None, None
    handlers = {signum: signal.getsignal(signum) for signum in SIGNALS}
    def forward(signum, unused):
        nonlocal pending
        first = pending is None
        pending = signum
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signum)
        if first:
            raise OwnedTermination(signum)
    def cleanup_signal(signum, unused):
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signum)
    leak = False
    try:
        for signum in handlers:
            signal.signal(signum, forward)
        environment = _child_environment()
        now = time.monotonic()
        deadline = now + 1200
        inherited = environment.get("ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC")
        if inherited is not None:
            inherited = float(inherited)
            if not math.isfinite(inherited):
                raise ValueError("invalid inherited public child deadline")
            deadline = min(deadline, inherited)
        if deadline - now <= grace + 0.1:
            raise TimeoutError("public child lacks command and cleanup time")
        environment["ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC"] = str(deadline)
        # lock_run passed inheritable lease descriptors into this controller.
        # Preserve those descriptors across arm/server groups without reopening
        # a lock; forced intermediate-parent death cannot release a live model.
        process = subprocess.Popen(argv, cwd=root, env=environment,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=False)
        if pending is not None:
            raise OwnedTermination(pending)
        yield process
        if process.poll() is not None:
            leak = group_alive(process.pid)
    finally:
        try:
            for signum in handlers:
                signal.signal(signum, cleanup_signal)
            if process is not None:
                # Darwin can report EPERM while a signaled leader is dying.
                # Reap it regardless; the final group check still fails closed.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    pass
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                until = time.monotonic() + 0.08
                while group_alive(process.pid) and time.monotonic() < until:
                    time.sleep(0.01)
                if group_alive(process.pid):
                    raise ValueError("public child process group did not finish cleanup")
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    if leak:
        raise ValueError("public child descendants survived leader exit")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value, *, exclusive=True):
    with Path(path).open("x" if exclusive else "w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def verify_source(root):
    """Same blob/inventory authority as the generated entry; no Git dependency."""
    root = Path(root).resolve(strict=True)
    manifest_path = root / "target-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["files"]
    canonical = (json.dumps(entries, indent=2, sort_keys=True) + "\n").encode()
    if (manifest.get("schema_version") != 1 or manifest.get("file_count") != len(entries)
            or hashlib.sha256(canonical).hexdigest() != manifest.get("inventory_sha256")):
        raise ValueError("public source inventory digest/schema mismatch")
    expected = set()
    for entry in entries:
        name = entry["path"]
        if not isinstance(name, str):
            raise ValueError("invalid public source inventory path")
        raw = root / name
        path = raw.resolve()
        if (not isinstance(name, str) or Path(name).is_absolute() or name in expected
                or not path.is_relative_to(root) or raw.is_symlink() or not path.is_file()):
            raise ValueError("invalid public source inventory path")
        expected.add(name)
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != entry["git_blob"]:
            raise ValueError("public source blob changed: " + name)
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(p in {".git", ".venv", "__pycache__"} for p in relative.parts):
            continue
        if path.is_file() and path.suffix in {".py", ".so", ".dylib", ".metal"} and relative.as_posix() not in expected:
            raise ValueError("unmanifested public runtime source")
    for key in ("source_commit", "delivery_source_commit"):
        if not re.fullmatch(r"[0-9a-f]{40}", manifest.get(key, "")):
            raise ValueError("public manifest source pin is not an exact commit identity")
    return {"manifest_sha256": digest(manifest_path), "source_commit": manifest["source_commit"],
            "delivery_source_commit": manifest["delivery_source_commit"],
            "inventory_sha256": manifest["inventory_sha256"]}


def validate_spec(spec):
    scope = spec["scope"]
    required = {"batch": 1, "concurrency": 1, "max_context": 2048, "max_new_tokens": 160,
        "suite_path": SUITE, "suite_sha256": SUITE_SHA256, "primary_metric": METRIC,
        "normal_eos": True, "greedy_nonthinking": True, "fresh_kv": True, "client_timing": True}
    delivery = spec["delivery"]
    review = delivery.get("qualification_review")
    if (not isinstance(review, dict) or set(review) != {"schema", "selected_api", "suite_sha256", "inputs_sha256", "protocol_sha256"}
            or review.get("schema") != "enginetailor.public_realqa_review.v1"
            or review.get("selected_api") not in {"Session.prefill_top1/decode_top1", "MlxRunner.stream_tokens"}
            or review.get("suite_sha256") != SUITE_SHA256
            or review.get("protocol_sha256") != canonical_hash(PROTOCOL)
            or not isinstance(review.get("inputs_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", review["inputs_sha256"])):
        raise ValueError("public realQA requires the exact full-output qualification review contract")
    if (spec.get("schema_version") != 3 or spec.get("precision") != "bf16"
            or spec.get("selected_variant") != "fusion" or spec.get("model_revision") != REVISION
            or any(scope.get(k) != v or type(scope.get(k)) is not type(v) for k, v in required.items())
            or delivery.get("schema_version") != 1 or canonical_hash(delivery.get("generation")) != canonical_hash(GENERATION)
            or delivery.get("checkpoint", {}).get("repo_id") != MODEL
            or delivery.get("hardware") != {"device_name": "Apple M4", "memory_bytes": LIMIT}
            or delivery.get("requirements") != "environments/requirements-mac.lock"
            or delivery.get("resource") != {"kind": "lock", "lock": "~/.cache/enginetailor/metal-measure.lock"}
            or "modes" in delivery or "auxiliary_checkpoint" in delivery):
        raise ValueError("public spec is outside the fixed M4 BF16 realQA contract")


def suite(root, path=None):
    path = Path(path) if path is not None else Path(root) / SUITE
    if digest(path) != SUITE_SHA256:
        raise ValueError("public questions differ from exact frozen16 suite")
    data = json.loads(path.read_text())
    cases = data["cases"]
    if (data.get("schema_version") != 1 or data.get("max_new_tokens") != 160
            or data.get("max_context") != 2048 or len(cases) != 16
            or len({c["id"] for c in cases}) != 16
            or {c["category"] for c in cases} != {"closed_book", "false_premise", "grounded", "unanswerable"}
            or any(sum(c["language"] == lang for c in cases) != 8 for lang in ("zh", "en"))):
        raise ValueError("public suite lacks fixed16/category/bilingual coverage")
    return data


def snapshot(spec):
    from enginetailor.models.mlx.snapshot import resolve_snapshot
    raw = os.environ.get("ENGINETAILOR_MODEL_DIR")
    if not raw or not Path(raw).expanduser().is_dir():
        raise ValueError("public interface requires existing pinned local weights")
    snap = resolve_snapshot(MODEL, REVISION)
    if snap.manifest_sha256 != spec["delivery"]["checkpoint"]["manifest_sha256"]:
        raise ValueError("public checkpoint contents differ from manifest-pinned spec")
    return snap


def check(spec, snap):
    import mlx.core as mx
    device = dict(mx.device_info())
    hardware = {"device_name": device.get("device_name"), "memory_bytes": device.get("memory_size")}
    if not mx.metal.is_available() or hardware != spec["delivery"]["hardware"]:
        raise ValueError("public interface requires actual Apple M4/16GiB Metal")
    python = sys.version.split()[0]
    wanted = spec["delivery"]["python"]
    if python != wanted and not python.startswith(wanted + "."):
        raise ValueError("public Python differs from dependency contract")
    root = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).resolve().parent
    packages = {}
    for line in (root / spec["delivery"]["requirements"]).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, pin = line.split("==", 1)
        actual = importlib.metadata.version(name)
        if actual != pin:
            raise ValueError("public dependency differs from lock: " + name)
        packages[name] = actual
    if packages.get("mlx") != "0.31.2" or packages.get("mlx-lm") != "0.31.3":
        raise ValueError("public MLX package pins changed")
    return {"python": python, "platform": platform.platform(), "hardware": hardware,
            "metal_device": device, "packages": packages}


def fixed_inputs(snap, cases):
    from enginetailor.models.mlx.m4.support import load_tokenizer, build_no_think_chat_ids
    tokenizer = load_tokenizer(snap)
    raw_eos = json.loads((snap.path / "generation_config.json").read_text())["eos_token_id"]
    eos = raw_eos if isinstance(raw_eos, list) else [raw_eos]
    if not eos or any(type(t) is not int or not 0 <= t < VOCAB for t in eos):
        raise ValueError("checkpoint lacks valid EOS IDs")
    rows = []
    for case in cases:
        ids = build_no_think_chat_ids(tokenizer, case["question"])
        if not ids or len(ids) + 160 > 2048 or any(type(t) is not int or not 0 <= t < VOCAB for t in ids):
            raise ValueError("public question exceeds context or tokenizer bounds")
        rows.append({"id": case["id"], "prompt_token_ids": ids})
    return {"generation": GENERATION, "eos_token_ids": sorted(set(eos)), "cases": rows}


def context(root=None):
    path = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).expanduser().resolve(strict=True)
    root = Path(root).resolve(strict=True) if root is not None else path.parent
    if path != root / "target-spec.json":
        raise ValueError("public spec must be the exact manifest-bound target-spec.json")
    source = verify_source(root)
    spec = json.loads(path.read_text())
    validate_spec(spec)
    if any(spec.get(k) != source[k] for k in ("source_commit", "delivery_source_commit")):
        raise ValueError("public spec and manifest source identities differ")
    data = suite(root)
    snap = snapshot(spec)
    environment = check(spec, snap)
    inputs = fixed_inputs(snap, data["cases"])
    if canonical_hash(inputs) != spec["delivery"]["qualification_review"]["inputs_sha256"]:
        raise ValueError("public realQA tokenized inputs differ from frozen review contract")
    result = {**source, "selected_variant": "fusion", "snapshot_sha256": snap.manifest_sha256,
        "selected_api": spec["delivery"]["qualification_review"]["selected_api"],
        "suite_sha256": SUITE_SHA256, "inputs_sha256": canonical_hash(inputs),
        "protocol_sha256": canonical_hash(PROTOCOL), "environment": environment,
        "environment_sha256": canonical_hash(environment), "generation": GENERATION,
        "inputs": inputs, "protocol": PROTOCOL}
    return root, spec, snap, data, result


def selected_api(runner):
    return "MlxRunner.stream_tokens" if callable(getattr(runner, "stream_tokens", None)) else "Session.prefill_top1/decode_top1"


def answer_stop(tokens, eos):
    if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 160
            or any(type(t) is not int or not 0 <= t < VOCAB for t in tokens)
            or any(t in eos for t in tokens[:-1])):
        raise ValueError("invalid public answer IDs or suffix after EOS")
    reason = "eos" if tokens[-1] in eos else "length"
    if reason == "length" and len(tokens) != 160:
        raise ValueError("public answer stopped before checkpoint EOS or160 budget")
    return reason


def selected_stream(runner, ids, eos, *, teacher_tokens=None):
    """One selected schedule in normal and reference-driven modes.

    A candidate stream must use the same arithmetic/forward/KV in both modes.
    Its close() drains its owned stream; the trusted final default drain also
    runs on close/error. Independent source review verifies these obligations.
    """
    stream, session = None, None
    try:
        count = len(teacher_tokens) if teacher_tokens is not None else 160
        if not 1 <= count <= 160:
            raise ValueError("teacher trajectory outside frozen generation budget")
        if teacher_tokens is not None and any(type(t) is not int or not 0 <= t < VOCAB for t in teacher_tokens):
            raise ValueError("invalid frozen teacher trajectory IDs")
        if selected_api(runner) == "MlxRunner.stream_tokens":
            stream = runner.stream_tokens(ids, max_new_tokens=160, eos_token_ids=tuple(eos),
                                          teacher_tokens=teacher_tokens)
            if not callable(getattr(stream, "close", None)):
                raise ValueError("public selected stream must be explicitly closeable")
        else:
            session = runner.new_session()
            def steps():
                token = int(session.prefill_top1(ids))
                for index in range(count):
                    yield token
                    if index + 1 < count:
                        previous = teacher_tokens[index] if teacher_tokens is not None else token
                        token = int(session.decode_top1(previous))
            stream = steps()
        tokens = []
        for token in stream:
            if type(token) is not int or not 0 <= token < VOCAB or len(tokens) >= count:
                raise ValueError("public stream emitted invalid IDs or excess output")
            tokens.append(token)
            yield token
            if teacher_tokens is None and token in eos:
                break
        if teacher_tokens is None:
            answer_stop(tokens, eos)
        elif len(tokens) != count:
            raise ValueError("public selected stream omitted teacher predictions")
    finally:
        try:
            if stream is not None and callable(getattr(stream, "close", None)):
                stream.close()
        finally:
            session = None
            runner.mx.synchronize()


def new_runner(snap, root):
    from enginetailor.models.mlx.m4 import engine
    if not Path(engine.__file__).resolve().is_relative_to(root):
        raise ValueError("public engine import escaped immutable target")
    wanted_api = json.loads((Path(root) / "target-spec.json").read_text())["delivery"]["qualification_review"]["selected_api"]
    runner = engine.MlxRunner(snap, variant="fusion")
    try:
        if (runner.variant != "fusion" or set(runner.weight_dtypes) != {"bfloat16"}
                or set(engine.mlx_parameter_dtype_summary(runner.model)) != {"bfloat16"}
                or selected_api(runner) != wanted_api):
            raise ValueError("public selected engine differs from BF16 fusion or reviewed generation API")
    except BaseException:
        with defer_signals():
            runner.close()
        raise
    return runner


def swap_state():
    raw = subprocess.check_output(["vm_stat"], text=True)
    result = {}
    for label in ("Swapins", "Swapouts"):
        match = re.search(r"^" + label + r":\s+(\d+)\.", raw, re.M)
        if match is None:
            raise ValueError("public measurement lacks system swap counters")
        result[label.lower()] = int(match[1])
    result["usage"] = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    return result


def memory(runner):
    peak = runner.memory_stats()["peak_bytes"]
    if type(peak) is not int or not 0 <= peak <= LIMIT:
        raise ValueError("public model lifetime exceeds16GiB or memory evidence is missing")
    return peak


def finish_job(root, source, before_swap):
    after = swap_state()
    validate_swap_counters(before_swap, after)
    if verify_source(root) != {k: source[k] for k in ("manifest_sha256", "source_commit", "delivery_source_commit", "inventory_sha256")}:
        raise ValueError("public source manifest changed during job")
    spec = json.loads((Path(root) / "target-spec.json").read_text())
    if snapshot(spec).manifest_sha256 != source["snapshot_sha256"]:
        raise ValueError("public checkpoint changed during job")
    return after


def decoded_answer(tokenizer, case, tokens, eos):
    return {**case, "token_ids": tokens, "text": tokenizer.decode(tokens, skip_special_tokens=True),
            "raw_text": tokenizer.decode(tokens, skip_special_tokens=False), "finish_reason": answer_stop(tokens, eos)}


def infer(root, snap, data, binding, *, prompt=None):
    from enginetailor.models.mlx.m4.support import load_tokenizer
    cases = data["cases"] if prompt is None else [{"id": "question", "question": prompt}]
    inputs = binding["inputs"] if prompt is None else fixed_inputs(snap, cases)
    before = swap_state()
    runner = new_runner(snap, root)
    tokenizer = load_tokenizer(snap)
    try:
        answers = [decoded_answer(tokenizer, case, list(selected_stream(runner,
            case["prompt_token_ids"], inputs["eos_token_ids"])), inputs["eos_token_ids"])
            for case in inputs["cases"]]
        peak = memory(runner)
        api = selected_api(runner)
    finally:
        with defer_signals():
            runner.close()
    after = finish_job(root, binding, before)
    return {**binding, "selected_api": api, "inputs_sha256": canonical_hash(inputs),
            "inputs": inputs, "answers": answers, "peak_memory_bytes": peak,
            "swap_before": before, "swap_after": after}


def quality(root, snap, binding, *, corrupt=False):
    """Preserve quality/resource observations before any failure escapes."""
    started = time.perf_counter()
    before = swap_state()
    record = {**binding, "schema": "enginetailor.public_realqa_quality_observations.v1",
        "action": "control" if corrupt else "gate", "status": "running", "swap_before": before,
        "stages": [], "resource_guard": PROTOCOL["resource_policy"]}
    destination = None
    if os.environ.get("ENGINETAILOR_TARGET_EVIDENCE_DIR") is not None:
        folder = evidence_root(root) / "public-realqa-quality"
        folder.mkdir(exist_ok=True)
        destination = folder / (("control" if corrupt else "gate") + "-%d-%d.json" % (time.time_ns(), os.getpid()))
    def persist():
        if destination is not None:
            save(destination, record, exclusive=not destination.exists())
    def observe(stage, runner=None, *, strict=True, **extra):
        row = {"stage": stage, "elapsed_seconds": time.perf_counter() - started, **extra}
        error = None
        for key, collect in (("swap", swap_state), ("source", lambda: verify_source(root))):
            try:
                row[key] = collect()
            except BaseException as exc:
                row[key + "_error"] = type(exc).__name__ + ": " + str(exc)
                error = error or exc
        if runner is not None:
            try:
                row["memory"] = runner.memory_stats()
                row["selected_api"] = selected_api(runner)
            except BaseException as exc:
                row["memory_error"] = type(exc).__name__ + ": " + str(exc)
                error = error or exc
        record["stages"].append(row)
        persist()
        print("QUALITY_STAGE_JSON " + json.dumps(row, ensure_ascii=False), flush=True)
        if error is not None and strict:
            raise error
    persist()
    try:
        observe("before_reference")
        result, code = _quality(root, snap, binding, corrupt=corrupt, before=before, observe=observe)
        record.update(status=result["status"], result=result)
        persist()
        return result, code
    except BaseException as exc:
        # Do not move or weaken the guard after cold imports/oracle execution.
        # Failed quality retains all earlier scores and phase observations.
        record.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        try:
            observe("failure", strict=False)
            target_spec = json.loads((Path(root) / "target-spec.json").read_text())
            record["checkpoint_sha256_at_failure"] = snapshot(target_spec).manifest_sha256
        except BaseException as capture_error:
            record["failure_capture_error"] = type(capture_error).__name__ + ": " + str(capture_error)
        persist()
        print("QUALITY_FAILURE_JSON " + json.dumps(record, ensure_ascii=False), flush=True)
        raise


def _quality(root, snap, binding, *, corrupt, before, observe):
    from enginetailor.models.mlx import gate_m4 as gate
    from enginetailor.models.mlx.m4.support import load_tokenizer, benchmark_decode, build_prompt_ids
    if not Path(gate.__file__).resolve().is_relative_to(root):
        raise ValueError("public numerical oracle escaped immutable target")
    cases = gate.load_suite()
    tokenizer = load_tokenizer(snap)
    references = gate._reference_questions(snap, tokenizer, cases)
    observe("reference_complete", reference_trajectories=[{"id": row.case.id,
        "prompt_token_ids": list(row.prompt_ids), "token_ids": list(row.tokens)} for row in references])
    prompts = {row["id"]: row["prompt_token_ids"] for row in binding["inputs"]["cases"]}
    if any(list(row.prompt_ids) != prompts[row.case.id] for row in references):
        raise ValueError("public numerical and timed prompts differ")
    runner = new_runner(snap, root)
    try:
        observe("candidate_loaded", runner)
        sessions = gate.evaluate_questions(runner.new_session, references, corrupt=corrupt)
        gate._print_results(sessions, control=corrupt)
        observe("sessions_complete", runner, aggregate={"agree": sessions.aggregate.agree, "total": sessions.aggregate.total},
            languages={lang: {"agree": r.agree, "total": r.total} for lang, r in sessions.languages},
            passed=sessions.passed, control_convicted=sessions.control_convicted)
        scored, predictions = [], []
        for row in references:
            tokens = list(selected_stream(runner, row.prompt_ids, binding["inputs"]["eos_token_ids"],
                                          teacher_tokens=row.tokens))
            if corrupt:
                tokens = [(token + 1) % VOCAB for token in tokens]
            scored.append((row.case, gate.agreement(tokens, row.tokens)))
            predictions.append({"id": row.case.id, "predictions": tokens})
        streamed = gate.QuestionResults(tuple(scored),
            gate.Agreement(sum(r.agree for _, r in scored), sum(r.total for _, r in scored)),
            tuple((lang, gate.Agreement(sum(r.agree for c, r in scored if c.language == lang),
                sum(r.total for c, r in scored if c.language == lang))) for lang in gate.LANGUAGES))
        gate._print_results(streamed, control=corrupt)
        observe("selected_stream_complete", runner, predictions=predictions,
            aggregate={"agree": streamed.aggregate.agree, "total": streamed.aggregate.total},
            languages={lang: {"agree": r.agree, "total": r.total} for lang, r in streamed.languages},
            passed=streamed.passed, control_convicted=streamed.control_convicted)
        api, peak = selected_api(runner), memory(runner)
        diagnostic = None
        if not corrupt:
            workload = gate.MlxWorkload().validate()
            diagnostic = benchmark_decode(runner, build_prompt_ids(tokenizer, workload.prompt_tokens),
                workload, warmup=gate.DEFAULT_WARMUP, repeats=gate.DEFAULT_REPEATS).to_dict()
            observe("fixed_shape_diagnostic_complete", runner, diagnostic=diagnostic)
            if (len(diagnostic["samples_ms_per_token"]) != 5
                    or any(not positive(v) for v in diagnostic["samples_ms_per_token"])
                    or not positive(diagnostic["median_ms_per_token"])):
                raise ValueError("invalid unchanged P512/O128 diagnostic timing")
            peak = max(peak, memory(runner))
    finally:
        with defer_signals():
            runner.close()
    observe("candidate_closed")
    after = finish_job(root, binding, before)
    def record(results):
        return {"aggregate": {"agree": results.aggregate.agree, "total": results.aggregate.total},
            "languages": {lang: {"agree": r.agree, "total": r.total} for lang, r in results.languages},
            "passed": results.passed, "control_convicted": results.control_convicted}
    ok = (sessions.control_convicted and streamed.control_convicted) if corrupt else sessions.passed and streamed.passed
    result = {**binding, "selected_api": api, "sessions": record(sessions), "selected_stream": record(streamed),
        "reference_trajectories": [{"id": row.case.id, "prompt_token_ids": list(row.prompt_ids),
                                    "token_ids": list(row.tokens)} for row in references],
        "selected_stream_predictions": predictions, "peak_memory_bytes": peak,
        "fixed_shape_diagnostic": diagnostic,
        "swap_before": before, "swap_after": after, "corrupt": corrupt, "status": "PASS" if ok else "FAIL"}
    print("QUALITY_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    return result, 0 if ok else 1


def evidence_root(root):
    raw = os.environ.get("ENGINETAILOR_TARGET_EVIDENCE_DIR")
    if not raw or not Path(raw).expanduser().is_absolute():
        raise ValueError("public benchmark requires an absolute ENGINETAILOR_TARGET_EVIDENCE_DIR")
    path = Path(raw).expanduser().resolve()
    if path.is_relative_to(Path(root).resolve()):
        raise ValueError("public evidence must stay outside immutable target source")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_request(url, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=remaining(600, reserve=0.5)) as response:
        return json.loads(response.read())


def stream_measure(url, payload, eos):
    """Report-identical client interval; timestamp complete bytes before parsing."""
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    data, tokens, arrivals = [], [], []
    done, final = False, None
    started = time.perf_counter_ns()
    with urllib.request.urlopen(request, timeout=remaining(600, reserve=0.5)) as response:
        for line in response:
            if line.strip() == b"":
                if not data:
                    continue
                arrived = (time.perf_counter_ns() - started) / 1e6
                raw = b"\n".join(data)
                data = []
                if raw == b"[DONE]":
                    done = True
                    break
                obj = json.loads(raw)
                incoming = obj.get("tokens")
                if (final is not None or obj.get("cached_tokens") != 0
                        or not isinstance(incoming, list) or len(incoming) > 1):
                    raise ValueError("public stream violated per-token, cold-KV or terminal contract")
                tokens.extend(incoming)
                arrivals.extend([arrived] * len(incoming))
                if obj.get("finish_reason"):
                    final = obj["finish_reason"]
            elif line.startswith(b"data:"):
                data.append(line[5:].lstrip(b" ").rstrip(b"\r\n"))
    e2e = (time.perf_counter_ns() - started) / 1e6
    reason = answer_stop(tokens, eos)
    if data or not done or final != ("stop" if reason == "eos" else "length"):
        raise ValueError("public stream lacks terminal EOS/budget, DONE or complete event bytes")
    visible = tokens[:-1] if reason == "eos" else tokens[:]
    times = arrivals[:len(visible)]
    if not visible:
        raise ValueError("public stream has no visible token for TTFT")
    return {"token_ids": tokens, "visible_token_ids": visible, "finish_reason": reason,
        "wire_finish_reason": final, "e2e_ms": e2e, "ttft_ms": times[0],
        "tpot_ms": (times[-1] - times[0]) / (len(times)-1) if len(times) > 1 else None,
        "token_arrivals_ms": arrivals, "cached_tokens": 0, "done_received": True}


def server(root, snap, data, binding, port_file):
    from enginetailor.models.mlx.m4.support import load_tokenizer
    runner = new_runner(snap, root)
    tokenizer = load_tokenizer(snap)
    eos = binding["inputs"]["eos_token_ids"]
    http = None
    expired = False
    retiring = False
    retirement_identity = {key: binding[key] for key in ("source_commit", "delivery_source_commit", "manifest_sha256")}
    try:
        info = {**binding, "selected_api": selected_api(runner),
                "preparation_peak_memory_bytes": memory(runner)}
        runner.reset_peak_memory()
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"
            def log_message(self, *unused): pass
            def json(self, value):
                raw = json.dumps(value, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            def do_GET(self):
                self.json({**info, "peak_memory_bytes": memory(runner)})
            def do_POST(self):
                nonlocal retiring
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/retire":
                    if payload != retirement_identity:
                        self.send_error(400, "Retirement identity differs from this server")
                        return
                    retiring = True
                    # Acknowledge the request, not successful cleanup. The parent
                    # must wait for exit0 after the outer finally closes the runner.
                    self.json({"retiring": True, **retirement_identity})
                    return
                ids = payload["prompt"]
                if (payload.get("n_predict") != 160 or payload.get("ignore_eos") is not False
                        or not any(row["prompt_token_ids"] == ids for row in binding["inputs"]["cases"])):
                    self.send_error(400, "Outside fixed public realQA workload")
                    return
                runner.mx.synchronize()
                if self.path == "/native":
                    started = time.perf_counter_ns()
                    tokens = list(selected_stream(runner, ids, eos))
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    self.json({"token_ids": tokens, "finish_reason": answer_stop(tokens, eos),
                        "native_e2e_ms": elapsed, "text": tokenizer.decode(tokens, skip_special_tokens=True),
                        "raw_text": tokenizer.decode(tokens, skip_special_tokens=False)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                def send(value):
                    self.wfile.write(b"data: " + json.dumps(value).encode() + b"\n\n")
                    self.wfile.flush()
                steps = selected_stream(runner, ids, eos)
                tokens = []
                try:
                    for token in steps:
                        tokens.append(token)
                        send({"tokens": [token], "cached_tokens": 0})
                        if token in eos:
                            break
                finally:
                    steps.close()
                reason = answer_stop(tokens, eos)
                send({"tokens": [], "finish_reason": "stop" if reason == "eos" else "length", "cached_tokens": 0})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        http = HTTPServer(("127.0.0.1", 0), Handler)
        Path(port_file).write_text(str(http.server_port))
        def terminate(*unused): raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
        try:
            while not retiring:
                http.timeout = min(0.1, remaining(reserve=0.5))
                http.handle_request()
        except KeyboardInterrupt:
            pass
        except TimeoutError:
            expired = True
    finally:
        with defer_signals():
            if http is not None:
                http.server_close()
            runner.close()
    if expired:
        raise TimeoutError("public model server deadline expired; arm must fail")


def remaining(default=1200, *, reserve=0):
    raw = os.environ.get("ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC")
    if raw is None:
        return default
    bound = float(raw)
    if not math.isfinite(bound):
        raise ValueError("invalid public command deadline")
    seconds = min(default, bound - time.monotonic() - reserve)
    if seconds <= 0:
        raise TimeoutError("public command deadline expired")
    return seconds


def _child_environment():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ENGINETAILOR_", "MLX_", "PYTORCH_"))
           and k not in {"PYTHONHOME", "PYTHONPATH"}}
    for key in ("ENGINETAILOR_MODEL_DIR", "ENGINETAILOR_TARGET_SPEC", "ENGINETAILOR_TARGET_EVIDENCE_DIR",
                "ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC"):
        if key in os.environ:
            env[key] = os.environ[key]
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    return env


def arm(root, snap, data, binding, index, destination):
    """Own server and client together; preserve partial raw rows on every failure."""
    from enginetailor.models.mlx.m4.support import load_tokenizer
    tokenizer = load_tokenizer(snap)
    output = destination / ("arm%02d.json" % index)
    partial = destination / ("arm%02d.partial.json" % index)
    rows, native = [], []
    result = {**binding, "schema": BENCH_SCHEMA, "arm_index": index, "quartet": index//4,
        "position": index%4, "role": QUARTETS[index//4][index%4], "rows": rows,
        "native_diagnostic": native, "status": "running"}
    save(partial, result)
    before = swap_state()
    process = None
    port_file = destination / ("arm%02d.port" % index)
    log_directory = destination.parent / "public-realqa-logs"
    log_directory.mkdir(exist_ok=True)
    log_path = log_directory / ("arm%02d.server.log" % index)
    try:
        with log_path.open("x") as log:
            with owned_process([sys.executable, "-m", "orchestrate.target_m4_realqa", "_server",
                "--candidate-variant=fusion", "--port-file", str(port_file)],
                root=root, log=log, grace=0.4) as process:
                deadline = time.monotonic() + remaining(180, reserve=0.5)
                while not port_file.is_file():
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise ValueError("public bridge failed readiness")
                    time.sleep(0.05)
                url = "http://127.0.0.1:" + port_file.read_text()
                info = _json_request(url)
                if any(info[k] != binding[k] for k in binding):
                    raise ValueError("public server identity differs from bound arm")
                result.update(selected_api=info["selected_api"],
                    preparation_peak_memory_bytes=info["preparation_peak_memory_bytes"])
                metadata = {case["id"]: case for case in data["cases"]}
                for warmup in (True, False):
                    for case in binding["inputs"]["cases"]:
                        measure = stream_measure(url, {"prompt": case["prompt_token_ids"],
                            "n_predict": 160, "ignore_eos": False}, binding["inputs"]["eos_token_ids"])
                        row = {**case, **measure, "warmup": warmup,
                            "category": metadata[case["id"]]["category"], "language": metadata[case["id"]]["language"],
                            "text": tokenizer.decode(measure["token_ids"], skip_special_tokens=True),
                            "raw_text": tokenizer.decode(measure["token_ids"], skip_special_tokens=False)}
                        rows.append(row)
                        save(partial, result, exclusive=False)
                        print("PUBLIC_REALQA_PROGRESS " + json.dumps({"arm_index": index,
                            "id": case["id"], "warmup": warmup, "e2e_ms": measure["e2e_ms"]}), flush=True)
                for case in binding["inputs"]["cases"]:
                    native.append({**case, **_json_request(url + "/native", {
                        "prompt": case["prompt_token_ids"], "n_predict": 160, "ignore_eos": False}),
                        "category": metadata[case["id"]]["category"], "language": metadata[case["id"]]["language"]})
                    save(partial, result, exclusive=False)
                final = _json_request(url)
                result["peak_memory_bytes"] = final["peak_memory_bytes"]
                retirement = {key: binding[key] for key in ("source_commit", "delivery_source_commit", "manifest_sha256")}
                if _json_request(url + "/retire", retirement) != {"retiring": True, **retirement}:
                    raise ValueError("public server retirement acknowledgment differs")
                # Normal completion owns its existing command deadline. Emergency
                # SIGTERM/SIGKILL grace remains for interruption or a stuck child.
                process.wait(timeout=remaining(reserve=0.5))
        if process.returncode != 0:
            raise ValueError("public server failed cleanup")
        result.update(swap_before=before, swap_after=finish_job(root, binding, before), status="completed")
        validate_arm(result, index, data, binding)
        save(output, result)
        partial.unlink()
        port_file.unlink()
        print("PUBLIC_REALQA_ARM_JSON " + json.dumps({"path": output.name, "sha256": digest(output)}), flush=True)
        return result
    except BaseException as exc:
        result.update(status="failed", error=type(exc).__name__ + ": " + str(exc),
                      server_returncode=process.returncode if process is not None else None)
        save(partial, result, exclusive=False)
        raise


def positive(value):
    return type(value) in {int, float} and math.isfinite(value) and value > 0


def validate_swap_counters(before, after):
    """Host-wide activity is telemetry, not evidence of model interference."""
    for key in ("swapins", "swapouts"):
        start, end = before.get(key), after.get(key)
        if type(start) is not int or start < 0 or type(end) is not int or end < start:
            raise ValueError("public measurement lacks valid nondecreasing host swap counters")


def validate_arm(result, index, data, binding):
    if (any(result[k] != binding[k] for k in binding) or result.get("schema") != BENCH_SCHEMA
            or result.get("status") != "completed" or result.get("arm_index") != index
            or any(type(result.get(k)) is not int for k in ("arm_index", "quartet", "position"))
            or (result.get("quartet"), result.get("position"), result.get("role")) !=
                (index//4, index%4, QUARTETS[index//4][index%4])
            or result.get("selected_api") not in {"Session.prefill_top1/decode_top1", "MlxRunner.stream_tokens"}
            or len(result["rows"]) != 32 or len(result["native_diagnostic"]) != 16):
        raise ValueError("public arm identity/order/full-suite coverage mismatch")
    for key in ("preparation_peak_memory_bytes", "peak_memory_bytes"):
        if type(result.get(key)) is not int or not 0 <= result[key] <= LIMIT:
            raise ValueError("public arm lacks lifecycle16GiB memory evidence")
    validate_swap_counters(result.get("swap_before", {}), result.get("swap_after", {}))
    for row_index, row in enumerate(result["rows"]):
        case, meta = binding["inputs"]["cases"][row_index%16], data["cases"][row_index%16]
        if (any(row[k] != case[k] for k in case) or row.get("warmup") is not (row_index < 16)
                or row.get("category") != meta["category"] or row.get("language") != meta["language"]
                or row.get("finish_reason") != answer_stop(row["token_ids"], binding["inputs"]["eos_token_ids"])
                or type(row.get("cached_tokens")) is not int or row.get("cached_tokens") != 0 or row.get("done_received") is not True
                or not isinstance(row.get("text"), str) or not isinstance(row.get("raw_text"), str)):
            raise ValueError("public complete HTTP answer binding mismatch")
        tokens = row["token_ids"]
        visible = tokens[:-1] if row["finish_reason"] == "eos" else tokens
        times = row["token_arrivals_ms"]
        if (not visible or row["visible_token_ids"] != visible or len(times) != len(tokens)
                or any(not positive(t) for t in times) or times != sorted(times)
                or not positive(row["e2e_ms"]) or row["e2e_ms"] < times[-1]
                or not positive(row["ttft_ms"]) or row["ttft_ms"] != times[0]
                or row["wire_finish_reason"] != ("stop" if row["finish_reason"] == "eos" else "length")):
            raise ValueError("public client arrival timing binding mismatch")
        tpot = (times[len(visible)-1] - times[0]) / (len(visible)-1) if len(visible)>1 else None
        if row["tpot_ms"] != tpot or tpot is not None and not positive(tpot):
            raise ValueError("public visible-token TPOT mismatch")
    for case, meta, row in zip(binding["inputs"]["cases"], data["cases"], result["native_diagnostic"]):
        if (any(row[k] != case[k] for k in case)
                or row.get("category") != meta["category"] or row.get("language") != meta["language"]
                or row.get("finish_reason") != answer_stop(row["token_ids"], binding["inputs"]["eos_token_ids"])
                or not positive(row["native_e2e_ms"]) or not isinstance(row.get("text"), str)
                or not isinstance(row.get("raw_text"), str)):
            raise ValueError("public full native answer diagnostic mismatch")


def category_score(rows, key):
    grouped = {}
    for row in rows:
        if row[key] is None:
            continue
        if not positive(row[key]):
            raise ValueError("invalid public latency")
        grouped.setdefault(row["category"], []).append(math.log(row[key]))
    return math.exp(statistics.mean(statistics.mean(v) for v in grouped.values())) if grouped else None


def summarize(arms, data, binding):
    if len(arms) != 40:
        raise ValueError("public benchmark requires all ten complete quartets")
    for index, result in enumerate(arms):
        validate_arm(result, index, data, binding)
    if len({a["selected_api"] for a in arms}) != 1:
        raise ValueError("public selected API changed across same-source arms")
    rows = [row for result in arms for row in result["rows"] if not row["warmup"]]
    cases = []
    for case in data["cases"]:
        observations = [row for row in rows if row["id"] == case["id"]]
        availability = {row["tpot_ms"] is None for row in observations}
        if len(availability) != 1:
            raise ValueError("same-source single-token TPOT availability changed")
        cases.append({"id": case["id"], "category": case["category"],
            **{key: statistics.median(row[key] for row in observations) if observations[0][key] is not None else None
               for key in ("e2e_ms", "ttft_ms", "tpot_ms")}})
    scores = [category_score(a["rows"][16:], "e2e_ms") for a in arms]
    return {"metric": {"name": METRIC, "direction": "lower", "value_ms": math.exp(statistics.mean(map(math.log, scores)))},
        "arm_scores_ms": scores, "case_medians": cases,
        "category_scores_ms": {category: category_score([r for r in cases if r["category"] == category], "e2e_ms")
                               for category in sorted({r["category"] for r in cases})},
        "ttft_ms": category_score(cases, "ttft_ms"), "tpot_ms": category_score(cases, "tpot_ms"),
        "native_median_e2e_ms": statistics.median(r["native_e2e_ms"] for a in arms for r in a["native_diagnostic"]),
        "peak_memory_bytes": max(max(a["peak_memory_bytes"], a["preparation_peak_memory_bytes"]) for a in arms),
        "output_occurrences": 1920, "same_source": True, "speed_admission": False,
        "selected_api": arms[0]["selected_api"]}


def benchmark(root, snap, data, binding, *, arm_executor=None):
    base = evidence_root(root)
    destination = base / "public-realqa-bench"
    destination.mkdir(exist_ok=False)
    log_directory = base / "public-realqa-logs"
    log_directory.mkdir(exist_ok=False)
    request = {**binding, "schema": BENCH_SCHEMA, "eos_token_ids": binding["inputs"]["eos_token_ids"],
               "status": "running", "same_source": True, "speed_admission": False}
    save(destination / "inputs.json", binding["inputs"])
    save(destination / "request.json", request)
    arms = []
    try:
        for index in range(40):
            if arm_executor is not None:
                result = arm_executor(root, snap, data, binding, index, destination)
                save(destination / ("arm%02d.json" % index), result)
            else:
                log_path = log_directory / ("arm%02d.log" % index)
                with log_path.open("x") as log:
                    with owned_process([sys.executable, "-m", "orchestrate.target_m4_realqa", "_arm",
                        "--candidate-variant=fusion", "--arm-index", str(index)],
                        root=root, log=log, grace=1.2) as process:
                        code = process.wait(timeout=remaining(reserve=1.5))
                if code != 0:
                    raise ValueError("public arm failed; raw partial evidence retained; no redraw")
                result = json.loads((destination / ("arm%02d.json" % index)).read_text())
            validate_arm(result, index, data, binding)
            arms.append(result)
            print("PUBLIC_REALQA_ARM_COMPLETE " + json.dumps({"arm_index": index, "completed_arms": len(arms)}), flush=True)
        summary = summarize(arms, data, binding)
        if verify_source(root) != {k: binding[k] for k in ("manifest_sha256", "source_commit", "delivery_source_commit", "inventory_sha256")}:
            raise ValueError("public benchmark source moved")
        request.update(status="completed", selected_api=summary["selected_api"])
        save(destination / "request.json", request, exclusive=False)
        save(destination / "summary.json", summary)
        names = ["request.json", "inputs.json", "summary.json"] + ["arm%02d.json" % i for i in range(40)]
        receipt = {"schema": BENCH_SCHEMA, "status": "completed", "source_commit": binding["source_commit"],
            "delivery_source_commit": binding["delivery_source_commit"], "manifest_sha256": binding["manifest_sha256"],
            "artifacts": {name: digest(destination / name) for name in names}}
        save(destination / "receipt.json", receipt)
        proof = {**{k: binding[k] for k in binding if k not in {"inputs", "protocol"}},
            "schema": BENCH_SCHEMA, "status": "PASS", "selected_api": summary["selected_api"],
            "evidence_directory": "public-realqa-bench", "receipt_sha256": digest(destination / "receipt.json"),
            "receipt": {"path": "public-realqa-bench/receipt.json", "sha256": digest(destination / "receipt.json")},
            "same_source": True, "speed_admission": False, "summary": summary}
        print("BENCHMARK_JSON " + json.dumps(proof, ensure_ascii=False), flush=True)
        return proof
    except BaseException as exc:
        request.update(status="failed", completed_arms=len(arms), error=type(exc).__name__ + ": " + str(exc))
        save(destination / "request.json", request, exclusive=False)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer", "gate", "control", "bench", "_arm", "_server"))
    parser.add_argument("--candidate-variant", choices=("fusion",), default="fusion")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt")
    group.add_argument("--questions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm-index", type=int, choices=range(40))
    parser.add_argument("--port-file", type=Path)
    args = parser.parse_args(argv)
    override = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK")
    common_lock = Path("~/.cache/enginetailor/metal-measure.lock").expanduser().resolve()
    if override is not None and Path(override).expanduser().resolve() != common_lock:
        raise ValueError("public hardware actions require the peer common Metal lock")
    # The outer public entry owns the lease. Nested owned process groups receive
    # forwarded signals and finish cleanup/waits before that entry can return.
    def terminate(signum, unused):
        raise SystemExit(128 + signum)
    for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(signum, terminate)
    fixed_environment = _child_environment()
    os.environ.clear()
    os.environ.update(fixed_environment)
    if args.action != "infer" and (args.prompt or args.questions or args.output):
        parser.error("prompt/questions/output are only valid for infer")
    if args.action == "infer" and not (args.prompt or args.questions):
        parser.error("infer needs a real prompt or exact declared16-question suite")
    if args.action != "_arm" and args.arm_index is not None or args.action != "_server" and args.port_file is not None:
        parser.error("internal arm/server arguments cannot alter public actions")
    root, spec, snap, data, binding = context()
    if args.action == "check":
        print("CHECK_JSON " + json.dumps({**binding, "status": "PASS"}, ensure_ascii=False), flush=True)
        return 0
    if args.action in {"gate", "control"}:
        return quality(root, snap, binding, corrupt=args.action == "control")[1]
    if args.action == "bench":
        benchmark(root, snap, data, binding)
        return 0
    if args.action == "_arm":
        if args.arm_index is None:
            parser.error("internal arm requires exact arm index")
        arm(root, snap, data, binding, args.arm_index, evidence_root(root) / "public-realqa-bench")
        return 0
    if args.action == "_server":
        if args.port_file is None:
            parser.error("internal server requires bound external port file")
        if not args.port_file.resolve().is_relative_to(evidence_root(root) / "public-realqa-bench"):
            raise ValueError("public port marker escaped evidence directory")
        server(root, snap, data, binding, args.port_file)
        return 0
    if args.questions:
        suite(root, args.questions)
    result = infer(root, snap, data, binding, prompt=args.prompt)
    if args.output:
        path = args.output.expanduser().resolve()
        if path.is_relative_to(root):
            raise ValueError("write inference answers outside immutable target")
        save(path, result)
    print("INFERENCE_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OwnedTermination as exc:
        print("public realQA: interrupted by outer signal " + str(exc.signum), file=sys.stderr)
        raise SystemExit(128 + exc.signum)
    except (OSError, ValueError, KeyError, TimeoutError) as exc:
        print("public realQA: " + str(exc), file=sys.stderr)
        raise SystemExit(1)
