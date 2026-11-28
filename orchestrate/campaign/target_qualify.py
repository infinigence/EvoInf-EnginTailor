"""Execute the published target interface and register exact-commit qualification."""
from __future__ import annotations

import hashlib
import contextlib
import datetime as dt
import json
import math
import os
from pathlib import Path
import signal
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import threading

from . import state
from .target_publish import PublishError, _git, _read_json_blob, _canonical_json, _validate_delivery


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_receipt(path, receipt):
    """Replace the complete receipt atomically and persist its directory entry."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".receipt-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_canonical_json(receipt))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def _cancellation_signals():
    """Unwind termination so children exit before checkout cleanup."""
    previous = {}
    if threading.current_thread() is threading.main_thread():
        def interrupted(signum, _frame):
            raise SystemExit(128 + signum)
        try:
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                previous[signum] = signal.signal(signum, interrupted)
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    else:
        yield


def _stop_group(process):
    # Never signal an already-reaped PID. During abnormal cancellation, send
    # both signals before wait reaps the child, so its identity remains held.
    if process.returncode is not None:
        return
    # lock_run starts its adapter in a separate session. Capture those owned
    # groups before terminating the parent, which would orphan the descendants.
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,pgid="], text=True)
    processes = [tuple(map(int, row.split())) for row in rows.splitlines() if row.strip()]
    descendants = {process.pid}
    while True:
        expanded = descendants | {pid for pid, parent, _ in processes if parent in descendants}
        if expanded == descendants:
            break
        descendants = expanded
    groups = {group for pid, _, group in processes if pid in descendants}
    groups.add(process.pid)
    groups.discard(os.getpgrp())
    previous = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                previous[signum] = signal.signal(signum, signal.SIG_IGN)
        # Stop detached adapters first while their supervisors still retain
        # them; then terminate the original group before reaping its leader.
        for group in groups - {process.pid}:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
        for signum in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signum)
        process.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _observe_command(argv, *, checkout, log_path, timeout, receipt, action, receipt_path, env=None):
    observation = {"argv": argv, "started_at": state.utcnow(), "status": "starting", "effective_timeout_seconds": timeout}
    receipt["commands"][action] = observation
    receipt.setdefault("command_attempts", []).append({"action": action, "observation": observation})
    _save_receipt(receipt_path, receipt)
    process = None
    try:
        with Path(log_path).open("w") as log, _cancellation_signals():
            process = subprocess.Popen(argv, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            observation.update(pid=process.pid, status="running")
            _save_receipt(receipt_path, receipt)
            code = process.wait(timeout=timeout)
            observation.update(status="completed", returncode=code)
            return code
    except BaseException as exc:
        if isinstance(exc, subprocess.TimeoutExpired):
            observation["timed_out"] = True
        observation.update(status="interrupted" if isinstance(exc, (SystemExit, KeyboardInterrupt)) else "failed", error_type=type(exc).__name__)
        if process is not None:
            _stop_group(process)
            observation["returncode"] = process.returncode
        raise
    finally:
        observation["finished_at"] = state.utcnow()
        _save_receipt(receipt_path, receipt)


def semantic_review(reference, candidate, review=None, *, require_recorded_review=False,
                    target_commit=None, mode=None, answers_sha256=None):
    """Keep v1 behavior; v2 requires recorded review of every complete answer."""
    original = json.loads((reference / "original.json").read_text())
    request = json.loads((reference / "request.json").read_text())
    if candidate["snapshot_sha256"] != original["snapshot_sha256"] or candidate["generation"] != request["generation"]:
        raise PublishError("inference checkpoint/generation differs from frozen original")
    before, after = original["answers"], candidate["answers"]
    if not before or [a["id"] for a in before] != [a["id"] for a in after]:
        raise PublishError("inference question coverage differs from original")
    keys = ("prompt_token_ids", "token_ids", "text", "raw_text", "finish_reason")
    pairs = []
    for a, b in zip(before, after):
        if a["prompt_token_ids"] != b["prompt_token_ids"]:
            raise PublishError("inference chat template changed from frozen inputs")
        pairs.append({"id": a["id"], "identical": all(a[k] == b[k] for k in keys),
                      "original": {k: a[k] for k in keys}, "candidate": {k: b[k] for k in keys}})
    binding = hashlib.sha256(_canonical_json(pairs)).hexdigest()
    metadata = {}
    if require_recorded_review:
        if not target_commit or not mode or not answers_sha256:
            raise PublishError("version2 semantic review requires exact target/mode/output binding")
        metadata = {"target_commit": target_commit, "mode": mode, "answers_sha256": answers_sha256,
                    "reference_receipt_sha256": digest(reference / "receipt.json")}
        if review and any(review.get(key) != value for key, value in metadata.items()):
            raise PublishError("semantic review metadata differs from exact target commit, mode or output")
    changed = [p for p in pairs if not p["identical"]]
    if changed or require_recorded_review:
        if not review or review.get("pairs_sha256") != binding or not review.get("reviewer"):
            return {"status": "review_required", "pairs_sha256": binding, "pairs": pairs, "binding": metadata}
        decisions = review.get("cases", [])
        if [d.get("id") for d in decisions] != [p["id"] for p in pairs]:
            raise PublishError("semantic review must cover every case in order")
        if any(d.get("verdict") not in {"equivalent", "unchanged"} or not d.get("reason", "").strip() for d in decisions):
            raise PublishError("semantic regression, uncertainty or incomplete review blocks qualification")
        if require_recorded_review:
            if not isinstance(review["reviewer"], str) or not review["reviewer"].strip():
                raise PublishError("recorded semantic review requires reviewer identity")
            for pair, decision in zip(pairs, decisions):
                if pair["identical"]:
                    continue
                for field, side in (("original_excerpt", "original"), ("candidate_excerpt", "candidate")):
                    excerpt = decision.get(field)
                    if not isinstance(excerpt, str) or not excerpt.strip() or excerpt not in pair[side]["raw_text"]:
                        raise PublishError("changed answers require source-bound original/candidate excerpts")
    return {"status": "PASS", "pairs_sha256": binding, "pairs": pairs, "review": review, "binding": metadata}


def _bound_artifact(folder, descriptor):
    raw = descriptor.get("path")
    if not isinstance(raw, str):
        raise PublishError("benchmark review artifact requires a relative path")
    unresolved = folder / raw
    path = unresolved.resolve()
    if Path(raw).is_absolute() or not path.is_relative_to(folder.resolve()) or unresolved.is_symlink() or not path.is_file():
        raise PublishError("benchmark review artifact escaped qualification evidence")
    if digest(path) != descriptor.get("sha256"):
        raise PublishError("benchmark review artifact hash changed")
    return path


def benchmark_review(reference, folder, proof, *, target_commit, modes, review=None):
    """Review every full warmup/measured answer; no keyword or summary shortcut."""
    path = _bound_artifact(folder, proof.get("review_artifact", {}))
    payload = json.loads(path.read_text())
    if payload.get("target_commit") != target_commit or payload.get("modes") != modes:
        raise PublishError("benchmark records differ from exact target commit or modes")
    for descriptor in payload.get("source_artifacts", []):
        _bound_artifact(folder, descriptor)
    originals = {row["id"]: row for row in json.loads((reference / "original.json").read_text())["answers"]}
    pairs = []
    for row in payload.get("records", []):
        if (row.get("case_id") not in originals or row.get("mode") not in modes
                or row.get("protocol") not in {"normal-eos", "fixed64"}
                or type(row.get("warmup")) is not bool or not row.get("record_id")
                or not isinstance(row.get("raw_text"), str) or not isinstance(row.get("token_ids"), list)):
            raise PublishError("benchmark full answer record is incomplete")
        original = originals[row["case_id"]]
        identical = all(row.get(key) == original[key] for key in ("token_ids", "raw_text", "finish_reason"))
        pairs.append({"id": row["record_id"], "identical": identical, "original": original, "candidate": row})
    if not pairs or len({p["id"] for p in pairs}) != len(pairs):
        raise PublishError("benchmark review needs unique full output records")
    binding = {"target_commit": target_commit, "modes": modes, "records_sha256": digest(path),
               "reference_receipt_sha256": digest(reference / "receipt.json")}
    pair_hash = hashlib.sha256(_canonical_json(pairs)).hexdigest()
    result = {"status": "review_required", "binding": binding, "pairs_sha256": pair_hash, "pairs": pairs}
    if review is None:
        return result
    if any(review.get(key) != value for key, value in binding.items()) or review.get("pairs_sha256") != pair_hash:
        raise PublishError("benchmark review differs from exact commit, modes or full output hashes")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise PublishError("benchmark review requires named reviewer")
    decisions = review.get("cases", [])
    if [d.get("id") for d in decisions] != [p["id"] for p in pairs]:
        raise PublishError("benchmark review must cover every warmup/measured output in order")
    for pair, decision in zip(pairs, decisions):
        allowed = {"unchanged", "equivalent"}
        if pair["candidate"]["protocol"] == "fixed64":
            allowed.add("diagnostic")
        if decision.get("verdict") not in allowed or not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
            raise PublishError("unreviewed, uncertain or regressed benchmark output blocks qualification")
        if not pair["identical"]:
            for field, side in (("original_excerpt", "original"), ("candidate_excerpt", "candidate")):
                excerpt = decision.get(field)
                if not isinstance(excerpt, str) or not excerpt.strip() or excerpt not in pair[side]["raw_text"]:
                    raise PublishError("changed benchmark outputs require bound full-answer excerpts")
    return {**result, "status": "PASS", "review": review}


def _realqa_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def public_realqa_review(reference, folder, proof, candidate, *, spec, target_commit,
                         manifest_sha256, answers_sha256, review=None):
    """Bind all public benchmark occurrences to identified, reviewed infer answers.

    A different benchmark answer requires additional semantic evidence that this
    narrow schema cannot represent; it is not a token-identity correctness bar.
    No model/research collector is imported by this trusted controller.
    """
    opt = spec["delivery"]["qualification_review"]
    identity = {"manifest_sha256": manifest_sha256, "source_commit": spec["source_commit"],
                "delivery_source_commit": spec["delivery_source_commit"],
                "selected_variant": spec["selected_variant"], "selected_api": opt["selected_api"],
                "snapshot_sha256": spec["delivery"]["checkpoint"].get("manifest_sha256"),
                **{k: opt[k] for k in ("suite_sha256", "inputs_sha256", "protocol_sha256")}}

    def bound_identity(value):
        if not isinstance(value, dict) or any(value.get(k) != v for k, v in identity.items()):
            raise PublishError("public realQA source/API/checkpoint/input/protocol binding differs")

    bound_identity(candidate)
    bound_identity(proof)
    if (proof.get("schema") != "enginetailor.public_realqa_benchmark.v1"
            or proof.get("status") != "PASS" or proof.get("same_source") is not True
            or proof.get("speed_admission") is not False
            or proof.get("evidence_directory") != "public-realqa-bench"):
        raise PublishError("public realQA benchmark requires the complete same-source evidence contract")
    descriptor = proof.get("receipt", {})
    if descriptor.get("path") != "public-realqa-bench/receipt.json":
        raise PublishError("public realQA receipt must remain in its external evidence directory")
    receipt_path = _bound_artifact(folder, descriptor)
    if "receipt_sha256" in proof and proof["receipt_sha256"] != digest(receipt_path):
        raise PublishError("public realQA receipt digest aliases differ")
    evidence = receipt_path.parent
    receipt = json.loads(receipt_path.read_text())
    names = {f"arm{i:02d}.json" for i in range(40)} | {"inputs.json", "request.json", "summary.json"}
    if (receipt.get("schema") != "enginetailor.public_realqa_benchmark.v1"
            or receipt.get("status") != "completed" or set(receipt.get("artifacts", {})) != names
            or any(receipt.get(k) != identity[k] for k in ("source_commit", "delivery_source_commit", "manifest_sha256"))):
        raise PublishError("public realQA requires exactly all 43 completed raw artifacts")
    actual = {p.relative_to(evidence).as_posix() for p in evidence.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != names | {"receipt.json"}:
        raise PublishError("public realQA evidence contains missing or extra artifacts")
    artifacts = {name: _bound_artifact(evidence, {"path": name, "sha256": receipt["artifacts"][name]})
                 for name in sorted(names)}
    request = json.loads(artifacts["request.json"].read_text())
    inputs = json.loads(artifacts["inputs.json"].read_text())
    suite = json.loads((reference / "suite.json").read_text())
    frozen_inputs = json.loads((reference / "inputs.json").read_text())
    bound_identity(request)
    if (request.get("schema") != "enginetailor.public_realqa_benchmark.v1" or request.get("status") != "completed"
            or request.get("same_source") is not True or request.get("speed_admission") is not False
            or digest(reference / "suite.json") != opt["suite_sha256"]
            or inputs != frozen_inputs or request.get("inputs") != inputs
            or _realqa_hash(inputs) != opt["inputs_sha256"]
            or _realqa_hash(request.get("protocol")) != opt["protocol_sha256"]
            or request.get("protocol", {}).get("schema") != "enginetailor.public_realqa_protocol.v2"
            or request.get("protocol", {}).get("resource_policy") != "host-swap-telemetry-v1; valid nonnegative nondecreasing counters; allocator peak<=16GiB"
            or request.get("generation") != spec["delivery"]["generation"]
            or inputs.get("generation") != request["generation"]
            or candidate.get("generation") != request["generation"]
            or request.get("eos_token_ids") != inputs.get("eos_token_ids")):
        raise PublishError("public realQA frozen suite/input/generation settings differ")
    generation = request["generation"]
    eos = inputs.get("eos_token_ids")
    if (generation.get("max_new_tokens") != 160 or generation.get("max_context") != 2048
            or generation.get("sampling") != "greedy" or generation.get("thinking") is not False
            or generation.get("stop") != "checkpoint EOS or token budget"
            or not isinstance(eos, list) or not eos or any(type(t) is not int or not 0 <= t < 151936 for t in eos)
            or eos != sorted(set(eos))):
        raise PublishError("public realQA requires full normal-EOS greedy 160/2048 settings")
    cases = suite.get("cases", [])
    answers = candidate.get("answers", [])
    if (len(cases) != 16 or len({c.get("id") for c in cases}) != 16
            or [a.get("id") for a in answers] != [c["id"] for c in cases]
            or inputs.get("cases") != [{"id": a["id"], "prompt_token_ids": a.get("prompt_token_ids")} for a in answers]):
        raise PublishError("public realQA requires complete ordered 16-case inference and inputs")
    environment = request.get("environment")
    environment_sha = _realqa_hash(environment)
    if (not isinstance(environment, dict) or not environment
            or any(value.get("environment_sha256") != environment_sha or value.get("environment") != environment
                   for value in (request, candidate, proof))
            or environment.get("hardware") != spec["delivery"]["hardware"]
            or not isinstance(environment.get("python"), str)
            or not environment["python"].startswith(spec["delivery"]["python"] + ".")
            or environment.get("packages", {}).get("mlx") != "0.31.2"
            or environment.get("packages", {}).get("mlx-lm") != "0.31.3"):
        raise PublishError("public realQA environment binding differs")
    keys = ("id", "prompt_token_ids", "token_ids", "text", "raw_text", "finish_reason")

    def positive(value):
        return type(value) in {int, float} and math.isfinite(value) and value > 0

    def memory_and_swap(value):
        for key in ("preparation_peak_memory_bytes", "peak_memory_bytes"):
            if type(value.get(key)) is not int or not 0 <= value[key] <= 17179869184:
                raise PublishError("public realQA lacks bounded lifecycle memory evidence")
        for key in ("swapins", "swapouts"):
            before, after = value.get("swap_before", {}).get(key), value.get("swap_after", {}).get(key)
            if type(before) is not int or before < 0 or type(after) is not int or after < before:
                raise PublishError("public realQA lacks valid nondecreasing host swap counters")

    def check_answer(row, case, answer):
        tokens, prompt = row.get("token_ids"), row.get("prompt_token_ids")
        if (not isinstance(tokens, list) or not tokens or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
                or len(tokens) > 160 or not isinstance(prompt, list) or not prompt
                or any(type(t) is not int or not 0 <= t < 151936 for t in prompt) or len(prompt) + 160 > 2048
                or not isinstance(row.get("text"), str) or not isinstance(row.get("raw_text"), str)
                or any(t in eos for t in tokens[:-1])
                or row.get("finish_reason") != ("eos" if tokens[-1] in eos else "length")
                or (tokens[-1] not in eos and len(tokens) != 160)):
            raise PublishError("public realQA full answer has invalid tokens, EOS or shortened budget")
        if any(row.get(k) != answer.get(k) for k in keys):
            raise PublishError("benchmark occurrence is not bound to the full reviewed public inference answer")
        if any(row.get(k) != case.get(k) for k in ("id", "language", "category")):
            raise PublishError("public realQA benchmark case/category order differs")

    for case, answer in zip(cases, answers):
        check_answer({**case, **answer}, case, answer)
    occurrences = []
    arms = []
    quartets = ["ABBA" if i % 2 == 0 else "BAAB" for i in range(10)]
    for index in range(40):
        arm = json.loads(artifacts[f"arm{index:02d}.json"].read_text())
        bound_identity(arm)
        if (arm.get("schema") != "enginetailor.public_realqa_benchmark.v1" or arm.get("status") != "completed"
                or arm.get("arm_index") != index or type(arm.get("arm_index")) is not int
                or type(arm.get("quartet")) is not int or arm.get("quartet") != index // 4
                or type(arm.get("position")) is not int or arm.get("position") != index % 4
                or arm.get("role") != quartets[index // 4][index % 4]
                or arm.get("environment_sha256") != environment_sha or arm.get("environment") != environment
                or len(arm.get("rows", [])) != 32 or len(arm.get("native_diagnostic", [])) != 16):
            raise PublishError("public realQA requires all ordered 40 complete warmup/measured/native arms")
        memory_and_swap(arm)
        arms.append(arm)
        for number, row in enumerate(arm["rows"]):
            if row.get("warmup") is not (number < 16):
                raise PublishError("public realQA warmup/measured order differs")
            check_answer(row, cases[number % 16], answers[number % 16])
            if row.get("wire_finish_reason") != ("stop" if row["finish_reason"] == "eos" else "length"):
                raise PublishError("public realQA wire finish differs from full EOS output")
            visible = row["token_ids"][:-1] if row["finish_reason"] == "eos" else row["token_ids"]
            times = row.get("token_arrivals_ms")
            if (not visible or row.get("visible_token_ids") != visible or not isinstance(times, list)
                    or len(times) != len(row["token_ids"]) or any(not positive(t) for t in times)
                    or times != sorted(times) or not positive(row.get("e2e_ms")) or row["e2e_ms"] < times[-1]
                    or not positive(row.get("ttft_ms")) or row.get("ttft_ms") != times[0]
                    or type(row.get("cached_tokens")) is not int
                    or row["cached_tokens"] != 0 or row.get("done_received") is not True):
                raise PublishError("public realQA client arrival/completion timing evidence differs")
            tpot = (times[len(visible)-1] - times[0]) / (len(visible)-1) if len(visible) > 1 else None
            if row.get("tpot_ms") != tpot or tpot is not None and (not positive(tpot) or not positive(row.get("tpot_ms"))):
                raise PublishError("public realQA visible-token TPOT evidence differs")
            occurrences.append({"artifact": f"arm{index:02d}.json", "kind": "http", "index": number,
                                "answer_id": row["id"], "answer_sha256": _realqa_hash({k: row[k] for k in keys})})
        for number, row in enumerate(arm["native_diagnostic"]):
            check_answer(row, cases[number], answers[number])
            if not positive(row.get("native_e2e_ms")):
                raise PublishError("public realQA full native timing evidence differs")
            occurrences.append({"artifact": f"arm{index:02d}.json", "kind": "native", "index": number,
                                "answer_id": row["id"], "answer_sha256": _realqa_hash({k: row[k] for k in keys})})

    def category_score(rows, key):
        grouped = {}
        for row in rows:
            if row[key] is not None:
                grouped.setdefault(row["category"], []).append(math.log(row[key]))
        return math.exp(statistics.mean(statistics.mean(v) for v in grouped.values())) if grouped else None

    measured = [row for arm in arms for row in arm["rows"][16:]]
    medians = []
    for case in cases:
        observations = [r for r in measured if r["id"] == case["id"]]
        if len({r["tpot_ms"] is None for r in observations}) != 1:
            raise PublishError("public realQA TPOT availability differs across same-source outputs")
        medians.append({"id": case["id"], "category": case["category"],
            **{k: statistics.median(r[k] for r in observations) if observations[0][k] is not None else None
               for k in ("e2e_ms", "ttft_ms", "tpot_ms")}})
    scores = [category_score(arm["rows"][16:], "e2e_ms") for arm in arms]
    summary = {"metric": {"name": "equal_category_geomean_complete_answer_e2e_ms", "direction": "lower",
                           "value_ms": math.exp(statistics.mean(map(math.log, scores)))},
        "arm_scores_ms": scores, "case_medians": medians,
        "category_scores_ms": {c: category_score([r for r in medians if r["category"] == c], "e2e_ms")
                               for c in sorted({r["category"] for r in medians})},
        "ttft_ms": category_score(medians, "ttft_ms"), "tpot_ms": category_score(medians, "tpot_ms"),
        "native_median_e2e_ms": statistics.median(r["native_e2e_ms"] for arm in arms for r in arm["native_diagnostic"]),
        "peak_memory_bytes": max(max(a["peak_memory_bytes"], a["preparation_peak_memory_bytes"]) for a in arms),
        "output_occurrences": 1920, "same_source": True, "speed_admission": False, "selected_api": opt["selected_api"]}
    if json.loads(artifacts["summary.json"].read_text()) != summary or proof.get("summary") != summary:
        raise PublishError("public realQA summary differs from complete raw measurement recomputation")
    pending = semantic_review(reference, candidate, require_recorded_review=True,
                              target_commit=target_commit, mode="public-realqa", answers_sha256=answers_sha256)
    binding = {**pending["binding"], **identity, "benchmark_receipt_sha256": digest(receipt_path),
               "benchmark_proof_sha256": _realqa_hash(proof), "environment_sha256": environment_sha,
               "occurrences_sha256": _realqa_hash(occurrences), "occurrence_count": len(occurrences)}
    result = {**pending, "binding": binding, "occurrences": occurrences}
    if review is None:
        result["review_template"] = {**binding, "pairs_sha256": pending["pairs_sha256"],
            "reviewer": "", "reviewer_kind": "", "method": "",
            "cases": [{"id": p["id"], "verdict": "review_required", "reason": ""} for p in pending["pairs"]]}
        return result
    if any(review.get(k) != v for k, v in binding.items()) or review.get("pairs_sha256") != pending["pairs_sha256"]:
        raise PublishError("public realQA review differs from exact source, outputs or benchmark artifacts")
    if (not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip()
            or review.get("reviewer_kind") not in {"agent", "human"}
            or not isinstance(review.get("method"), str) or len(review["method"].strip()) < 16):
        raise PublishError("public realQA review requires identified reviewer, kind and method")
    accepted = semantic_review(reference, candidate, review, require_recorded_review=True,
                               target_commit=target_commit, mode="public-realqa", answers_sha256=answers_sha256)
    return {**result, "status": accepted["status"], "review": review}


def _register_receipt(campaign, repo, spec, commit, receipt_path, receipt):
    if campaign.promotion.get("status") == "existing_source_requalified" or "reuse_proof" in campaign.promotion:
        from .existing_source import revalidate, validate_public_spec
        proof = revalidate(campaign, repo=repo)
        validate_public_spec(repo, spec, proof)
        if dt.datetime.now(dt.timezone.utc) >= campaign.wall_window()[1]:
            raise PublishError("unchanged-source qualification exceeded the owner hard deadline")
    relative = receipt_path.resolve().relative_to(repo.resolve()).as_posix()
    note = {"status": "hardware_qualified", "target_commit": commit,
            "receipt": relative, "receipt_sha256": digest(receipt_path),
            "source_commit": spec["source_commit"], "qualified_at": state.utcnow(),
            "scope": spec.get("scope", {}), "selected_variant": spec["selected_variant"]}
    if "modes" in receipt:
        note["modes"] = receipt["modes"]
    noted = _git(repo, "notes", "--ref=enginetailor-target-qualification", "add", "-f", "-F", "-", commit,
                 input_data=json.dumps(note, sort_keys=True))
    if noted.returncode:
        raise PublishError("tests passed but qualification note could not be registered")
    campaign.promotion.update(publication_status="hardware_qualified", hardware_qualification=note)
    campaign.promotion.pop("pending_hardware_review", None)
    state.save(campaign)
    print(json.dumps(note, indent=2))
    return note


def _staged_receipt(campaign, *, repo, spec, commit, reference, receipt_path):
    folder = state.campaign_dir(campaign.name) / "delivery-qualification"
    path = Path(receipt_path).resolve()
    if path.is_symlink() or not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise PublishError("staged receipt must belong to this campaign's qualification evidence")
    receipt = json.loads(path.read_text())
    pending = campaign.promotion.get("pending_hardware_review", {})
    if pending != {"receipt": path.relative_to(repo.resolve()).as_posix(), "receipt_sha256": digest(path), "target_commit": commit}:
        raise PublishError("staged receipt is not the supervisor-owned pending hardware review")
    if (receipt.get("status") != "review_required" or receipt.get("target_commit") != commit
            or receipt.get("source_commit") != spec["source_commit"]
            or receipt.get("delivery_source_commit") != spec["delivery_source_commit"]
            or receipt.get("qualifier_sha256") != digest(Path(__file__))
            or receipt.get("reference_receipt_sha256") != digest(reference / "receipt.json")):
        raise PublishError("staged receipt is stale or differs from exact target authority")
    if receipt.get("deadline_utc") and dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(receipt["deadline_utc"]):
        raise PublishError("staged qualification deadline expired")
    for relative, expected in receipt["artifacts"].items():
        _bound_artifact(path.parent, {"path": relative, "sha256": expected})
    if "qualification_review" in spec["delivery"]:
        actual = {p.relative_to(path.parent).as_posix() for p in path.parent.rglob("*")
                  if p.is_file() or p.is_symlink()}
        if actual != set(receipt["artifacts"]) | {path.name}:
            raise PublishError("staged public realQA collection contains missing or extra artifacts")
    if any(row.get("returncode") != 0 or row.get("timed_out") for row in receipt["commands"].values()):
        raise PublishError("staged receipt contains failed public commands")
    return path, receipt


def _target_manifest_sha256(repo, commit, spec):
    blob = _git(repo, "show", f"{commit}:target-manifest.json", text=False)
    if blob.returncode:
        raise PublishError("public realQA requires exact target source manifest")
    manifest = json.loads(blob.stdout)
    if any(manifest.get(k) != spec[k] for k in ("source_commit", "delivery_source_commit")):
        raise PublishError("public realQA manifest differs from published source authority")
    return hashlib.sha256(blob.stdout).hexdigest()


def _reject_failed_public_realqa(name, commit):
    for path in sorted((state.campaign_dir(name) / "delivery-qualification").glob("*/receipt.json")):
        previous = json.loads(path.read_text())
        if (previous.get("target_commit") == commit and previous.get("status") == "failed"
                and previous.get("qualification_review_schema") == "enginetailor.public_realqa_review.v1"):
            raise PublishError(f"failed public realQA qualification forbids same-target redraw or review relabel; retain {path} and use a separately identified reviewed qualification/replan")


def _record_failed_public_review(campaign, repo, path, receipt, review_raw, message):
    output = state.campaign_dir(campaign.name) / "delivery-qualification" / f"{receipt['target_commit'][:12]}-review-failure-{time.time_ns()}"
    output.mkdir(parents=True)
    (output / "review.json").write_bytes(review_raw)
    failed = {**receipt, "status": "failed", "finished_at": state.utcnow(),
        "prior_collection": {"path": path.relative_to(repo.resolve()).as_posix(), "sha256": digest(path)},
        "failure": {"type": "semantic_review", "message": message},
        "artifacts": {"review.json": digest(output / "review.json")}}
    failed.pop("awaiting", None)
    (output / "receipt.json").write_bytes(_canonical_json(failed))


def _resume_public_realqa_review(campaign, *, repo, spec, commit, reference,
                                receipt_path, review_path, deadline=None):
    path, receipt = _staged_receipt(campaign, repo=repo, spec=spec, commit=commit,
                                    reference=reference, receipt_path=receipt_path)
    required = {"verify-source-before", "verify-source-after", "check", "gate", "control", "bench", "infer"}
    if receipt.get("awaiting") != "public-realqa" or not required.issubset(receipt["commands"]):
        raise PublishError("staged public realQA lacks complete exact-target hardware checks")
    if not review_path:
        raise PublishError("staged public realQA requires identified full-answer review file")
    review_raw = Path(review_path).read_bytes()
    review = json.loads(review_raw)
    try:
        verdict = public_realqa_review(reference, path.parent / "benchmark", receipt["public_realqa"],
            json.loads((path.parent / "answers.json").read_text()), spec=spec, target_commit=commit,
            manifest_sha256=_target_manifest_sha256(repo, commit, spec),
            answers_sha256=digest(path.parent / "answers.json"), review=review)
    except PublishError as exc:
        pending = json.loads(_bound_artifact(path.parent, receipt["semantic_review"]).read_text())
        identified = (isinstance(review.get("reviewer"), str) and bool(review["reviewer"].strip())
                      and review.get("reviewer_kind") in {"agent", "human"}
                      and isinstance(review.get("method"), str) and len(review["method"].strip()) >= 16)
        bound = (review.get("pairs_sha256") == pending["pairs_sha256"]
                 and all(review.get(k) == v for k, v in pending["binding"].items()))
        if identified and bound and any(d.get("verdict") in {"uncertain", "regressed", "regression", "fail"}
                                       for d in review.get("cases", [])):
            _record_failed_public_review(campaign, repo, path, receipt, review_raw, str(exc))
        raise
    if verdict["status"] != "PASS":
        raise PublishError("public realQA review remains incomplete")
    # New review records never overwrite the immutable hardware collection.
    record = path.parent / f"reviewed-public-realqa-{time.time_ns()}.json"
    record.write_bytes(_canonical_json(verdict))
    resumed = {**receipt, "status": "PASS", "finished_at": state.utcnow(),
        "resumed_from_receipt": {"path": path.relative_to(repo.resolve()).as_posix(), "sha256": digest(path)},
        "semantic_review": {"path": record.name, "sha256": digest(record)}}
    resumed.pop("awaiting", None)
    if deadline:
        resumed["deadline_utc"] = deadline.astimezone(dt.timezone.utc).isoformat()
    resumed["artifacts"] = {p.relative_to(path.parent).as_posix(): digest(p)
                            for p in sorted(path.parent.rglob("*")) if p.is_file()}
    destination = path.parent / f"reviewed-receipt-{time.time_ns()}.json"
    destination.write_bytes(_canonical_json(resumed))
    if deadline and dt.datetime.now(dt.timezone.utc) >= deadline:
        raise PublishError("qualification deadline expired before public review registration")
    if receipt.get("deadline_utc") and dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(receipt["deadline_utc"]):
        raise PublishError("staged qualification deadline expired before public review registration")
    return _register_receipt(campaign, repo, spec, commit, destination, resumed)


def _resume_benchmark_review(campaign, *, repo, spec, commit, reference, receipt_path, review_path, deadline=None):
    path, receipt = _staged_receipt(campaign, repo=repo, spec=spec, commit=commit, reference=reference, receipt_path=receipt_path)
    modes = spec["delivery"]["modes"]["supported"]
    if (receipt.get("awaiting") != "benchmark" or receipt.get("modes", {}).get("completed") != modes
            or "joint_benchmark" not in receipt.get("modes", {})):
        raise PublishError("staged receipt lacks complete exact-target hardware checks")
    required = {f"{mode}/{action}" for mode in modes for action in ("infer", "check", "gate", "control")}
    required |= {"verify-source-before", "verify-source-after", f"{spec['delivery']['modes']['default']}/bench"}
    if (not required.issubset(receipt["commands"]) or any(
            row.get("returncode") != 0 or row.get("timed_out") for row in receipt["commands"].values())):
        raise PublishError("staged receipt contains incomplete or failed public commands")
    if not review_path:
        raise PublishError("staged qualification requires full benchmark-review file")
    review = json.loads(Path(review_path).read_text())
    proof = receipt["modes"]["joint_benchmark"]
    evidence = path.parent / spec["delivery"]["modes"]["default"] / "benchmark"
    verdict = benchmark_review(reference, evidence, proof, target_commit=commit, modes=modes, review=review)
    review_record = path.parent / f"reviewed-benchmark-{time.time_ns()}.json"
    review_record.write_bytes(_canonical_json(verdict))
    resumed = {**receipt, "status": "PASS", "finished_at": state.utcnow(),
               "resumed_from_receipt": {"path": path.relative_to(repo.resolve()).as_posix(), "sha256": digest(path)},
               "benchmark_review": {"path": review_record.name, "sha256": digest(review_record)}}
    if deadline:
        resumed["deadline_utc"] = deadline.astimezone(dt.timezone.utc).isoformat()
    resumed["artifacts"] = {p.relative_to(path.parent).as_posix(): digest(p)
                            for p in sorted(path.parent.rglob("*")) if p.is_file()}
    destination = path.parent / f"reviewed-receipt-{time.time_ns()}.json"
    destination.write_bytes(_canonical_json(resumed))
    if deadline and dt.datetime.now(dt.timezone.utc) >= deadline:
        raise PublishError("qualification deadline expired before staged review registration")
    if receipt.get("deadline_utc") and dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(receipt["deadline_utc"]):
        raise PublishError("staged qualification deadline expired before review registration")
    return _register_receipt(campaign, repo, spec, commit, destination, resumed)


def qualify(name, *, repo, snapshot, timeout=1800, review_path=None, deadline=None,
            auxiliary_snapshot=None, benchmark_review_path=None, resume_receipt=None):
    if timeout < 1:
        raise PublishError("qualification timeout must be positive")
    end = None
    if deadline is not None:
        try:
            end = dt.datetime.fromisoformat(str(deadline).replace("Z", "+00:00"))
        except ValueError as exc:
            raise PublishError("qualification deadline must be an absolute timestamp") from exc
        if end.tzinfo is None:
            raise PublishError("qualification deadline must include a timezone")

    def remaining():
        return (end - dt.datetime.now(dt.timezone.utc)).total_seconds() if end else float("inf")

    if remaining() <= 15:
        raise PublishError("qualification deadline lacks command and cleanup time")
    with state.campaign_lock(name):
        campaign = state.load(name)
        promotion = campaign.promotion
        commit = promotion.get("target_commit", "")
        current = _git(repo, "rev-parse", campaign.target_branch).stdout.strip()
        if promotion.get("status") not in {"promoted", "existing_source_requalified"} or not commit or current != commit:
            raise PublishError("qualification requires the exact current published target")
        spec = _read_json_blob(repo, commit, "target-spec.json")
        if promotion.get("status") == "existing_source_requalified" or "reuse_proof" in promotion:
            from .existing_source import revalidate, validate_public_spec
            proof = revalidate(campaign, repo=repo)
            validate_public_spec(repo, spec, proof)
            hard_end = campaign.wall_window()[1]
            if end is not None and end > hard_end:
                raise PublishError("unchanged-source qualification cannot extend the owner hard deadline")
            end = hard_end if end is None else end
            if remaining() <= 15:
                raise PublishError("qualification deadline lacks command and cleanup time")
        if spec.get("schema_version") != 3:
            raise PublishError("republish with the delivery contract before qualifying")
        delivery = spec["delivery"]
        if delivery.get("qualification_review", {}).get("schema") == "enginetailor.public_text_agent_review.v1":
            _validate_delivery(spec)
            from .target_text_qualify import qualify as qualify_text
            return qualify_text(campaign, repo=repo, spec=spec, commit=commit, snapshot=snapshot,
                timeout=timeout, end=end, review_path=review_path, resume_receipt=resume_receipt,
                auxiliary_snapshot=auxiliary_snapshot, benchmark_review_path=benchmark_review_path)
        public_review = "qualification_review" in delivery
        if public_review:
            _validate_delivery(spec)
            if benchmark_review_path is not None:
                raise PublishError("single-mode public realQA uses one combined --semantic-review; --benchmark-review is version2 only")
            _reject_failed_public_realqa(name, commit)
        modes = delivery["modes"]["supported"] if delivery["schema_version"] == 2 else [None]
        if delivery["schema_version"] == 2 and auxiliary_snapshot is None:
            raise PublishError("qualification of every public mode requires the pinned auxiliary snapshot")
        if delivery["schema_version"] == 1 and auxiliary_snapshot is not None:
            raise PublishError("this delivery has no auxiliary checkpoint")
        reference = (repo / delivery["semantic_reference"]).resolve()
        if not reference.is_relative_to(repo.resolve()):
            raise PublishError("reference must remain inside the trusted repository")
        receipt_path = reference / "receipt.json"
        if digest(receipt_path) != delivery["semantic_receipt_sha256"]:
            raise PublishError("frozen original receipt changed")
        frozen = json.loads(receipt_path.read_text())
        if frozen.get("status") != "completed" or frozen.get("kind") != "reference":
            raise PublishError("original-output reference is incomplete")
        for path, expected in frozen["artifacts"].items():
            item = (reference / path).resolve()
            if not item.is_relative_to(reference) or digest(item) != expected:
                raise PublishError("frozen original artifact changed")
        semantic_reuse = None
        if resume_receipt is not None:
            if not public_review and (delivery["schema_version"] != 2 or delivery["modes"]["benchmark_scope"] != "joint"):
                raise PublishError("staged benchmark review requires a joint version2 delivery")
            path, previous = _staged_receipt(campaign, repo=repo, spec=spec, commit=commit, reference=reference, receipt_path=resume_receipt)
            if previous.get("deadline_utc"):
                original_deadline = dt.datetime.fromisoformat(previous["deadline_utc"])
                end = min(end, original_deadline) if end else original_deadline
                if remaining() <= 15:
                    raise PublishError("staged qualification deadline lacks cleanup reserve")
            if public_review:
                return _resume_public_realqa_review(campaign, repo=repo, spec=spec, commit=commit,
                    reference=reference, receipt_path=resume_receipt, review_path=review_path,
                    deadline=end)
            if previous.get("awaiting") == "benchmark":
                return _resume_benchmark_review(campaign, repo=repo, spec=spec, commit=commit, reference=reference,
                    receipt_path=resume_receipt, review_path=benchmark_review_path, deadline=end)
            required = {"verify-source-before", "verify-source-after-collection"} | {f"{mode}/infer" for mode in modes}
            if previous.get("awaiting") != "semantic" or not required.issubset(previous["commands"]):
                raise PublishError("staged semantic collection lacks before/after source verification")
            if not review_path:
                raise PublishError("staged semantic collection requires full mode review file")
            semantic_reuse = (path, previous)
        if (public_review and promotion.get("pending_hardware_review", {}).get("target_commit") == commit
                and resume_receipt is None):
            raise PublishError("public realQA collection is already sealed; use its pending --resume-receipt without redraw")
        output = state.campaign_dir(name) / "delivery-qualification" / f"{commit[:12]}-{time.time_ns()}"
        output.mkdir(parents=True)
        receipt = {"schema": "enginetailor.target_delivery_qualification.v1", "status": "failed",
                   "target_commit": commit, "target_branch": campaign.target_branch,
                   "source_commit": spec["source_commit"], "delivery_source_commit": spec["delivery_source_commit"],
                   "reference_receipt_sha256": digest(receipt_path), "created_at": state.utcnow(),
                   "commands": {}, "artifacts": {}}
        receipt["qualifier_sha256"] = digest(Path(__file__))
        if public_review:
            receipt["qualification_review_schema"] = delivery["qualification_review"]["schema"]
            receipt["manifest_sha256"] = _target_manifest_sha256(repo, commit, spec)
        if semantic_reuse:
            receipt["reused_semantic_collection"] = {"receipt": semantic_reuse[0].relative_to(repo.resolve()).as_posix(),
                                                     "receipt_sha256": digest(semantic_reuse[0])}
        if modes != [None]:
            receipt["modes"] = {"default": delivery["modes"]["default"], "required": modes,
                                "benchmark_scope": delivery["modes"]["benchmark_scope"], "completed": []}
        if end:
            receipt["deadline_utc"] = end.astimezone(dt.timezone.utc).isoformat()
        output_receipt = output / "receipt.json"
        _save_receipt(output_receipt, receipt)
        try:
            with tempfile.TemporaryDirectory(prefix="enginetailor-delivery-check-") as tmp:
                checkout = Path(tmp) / "target"
                if _git(repo, "worktree", "add", "--detach", str(checkout), commit).returncode:
                    raise PublishError("cannot create exact target qualification checkout")
                try:
                    def run(action, extra=(), mode=None, label=None):
                        # Leave the existing termination grace inside the absolute
                        # deadline. No new command starts in that cleanup reserve.
                        command_timeout = min(timeout, remaining() - 15)
                        if command_timeout <= 0:
                            raise PublishError("qualification deadline lacks command and cleanup time")
                        argv = [sys.executable, "run.py", action, "--snapshot", str(snapshot), *map(str, extra)]
                        key = label or (f"{mode}/{action}" if mode is not None else action)
                        folder = output / mode if mode is not None else output
                        folder.mkdir(exist_ok=True)
                        if mode is not None:
                            argv += ["--mode", mode, "--auxiliary-snapshot", str(auxiliary_snapshot)]
                        env = dict(os.environ)
                        env["ENGINETAILOR_TARGET_EVIDENCE_DIR"] = str(folder / "benchmark")
                        if public_review:
                            env["ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC"] = str(time.monotonic() + command_timeout)
                        log_path = folder / f"{label or action}.log"
                        code = _observe_command(argv, checkout=checkout, log_path=log_path,
                                                timeout=command_timeout, receipt=receipt, action=key,
                                                receipt_path=output_receipt, env=env)
                        text = log_path.read_text()
                        if code:
                            raise PublishError(f"target {key} failed; see {folder / (action + '.log')}")
                        if action in delivery["validators"] and not any(line.startswith(delivery["validators"][action]) for line in text.splitlines()):
                            raise PublishError(f"target {action} lacks the required success record")
                        return text
                    run("verify-source", label="verify-source-before" if modes != [None] or public_review else None)
                    if "prepare" in delivery["commands"]:
                        print(f"qualifying {commit[:12]}: CPU native preparation", flush=True)
                        run("prepare")
                    review = json.loads(Path(review_path).read_text()) if review_path else None
                    def collect_answers(mode):
                        folder = output / mode if mode is not None else output
                        folder.mkdir(exist_ok=True)
                        print(f"qualifying {commit[:12]}: {mode or 'default'} real-question inference", flush=True)
                        if semantic_reuse:
                            old_folder = semantic_reuse[0].parent / mode
                            for filename in ("answers.json", "infer.log"):
                                shutil.copyfile(old_folder / filename, folder / filename)
                            receipt["commands"][f"{mode}/infer"] = semantic_reuse[1]["commands"][f"{mode}/infer"]
                        else:
                            run("infer", ("--questions", reference / "suite.json", "--output", folder / "answers.json"), mode=mode)
                        candidate = json.loads((folder / "answers.json").read_text())
                        if mode is not None and candidate.get("mode") != mode:
                            raise PublishError("public inference did not bind the requested mode")
                        mode_review = review.get("modes", {}).get(mode) if mode is not None and review else review
                        # The opt-in's combined validator admits review only
                        # after all benchmark artifacts have been joined.
                        semantic = semantic_review(reference, candidate, None if public_review else mode_review,
                            require_recorded_review=mode is not None or public_review, target_commit=commit,
                            mode="public-realqa" if public_review else mode,
                            answers_sha256=digest(folder / "answers.json"))
                        (folder / "semantic-review.json").write_bytes(_canonical_json(semantic))
                        return semantic["status"]

                    if modes != [None]:
                        pending = [mode for mode in modes if collect_answers(mode) != "PASS"]
                        if pending:
                            if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                                raise PublishError("target source changed during semantic collection")
                            if _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                                raise PublishError("target branch moved during semantic collection")
                            run("verify-source", label="verify-source-after-collection")
                            receipt.update(status="review_required", awaiting="semantic")
                            raise PublishError(f"every public mode needs recorded full-answer agent review bound to pairs_sha256; resume staged receipt: {output / 'receipt.json'}; pending: {pending}")
                    for mode in modes:
                        actions = ("check", "gate", "control", "bench")
                        if mode is not None and delivery["modes"]["benchmark_scope"] == "joint":
                            actions = ("check", "gate", "control")
                        for action in actions:
                            print(f"qualifying {commit[:12]}: {mode or 'default'} {action}", flush=True)
                            run(action, mode=mode)
                        if mode is None:
                            if collect_answers(mode) != "PASS" and not public_review:
                                raise PublishError(f"changed answers need agent review bound to pairs_sha256; evidence: {output}")
                        else:
                            receipt["modes"]["completed"].append(mode)
                    if modes != [None] and delivery["modes"]["benchmark_scope"] == "joint":
                        text = run("bench", mode=delivery["modes"]["default"])
                        records = [json.loads(line[len("MODE_BENCHMARK_JSON "):]) for line in text.splitlines()
                                   if line.startswith("MODE_BENCHMARK_JSON ")]
                        if len(records) != 1 or records[0].get("status") != "PASS" or records[0].get("modes") != modes:
                            raise PublishError("joint benchmark must explicitly bind every advertised mode")
                        receipt["modes"]["joint_benchmark"] = records[0]
                        if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                            raise PublishError("target source changed during joint benchmark")
                        if _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                            raise PublishError("target branch moved during joint benchmark")
                        run("verify-source", label="verify-source-after")
                        benchmark = benchmark_review(reference, output / delivery["modes"]["default"] / "benchmark",
                            records[0], target_commit=commit, modes=modes,
                            review=json.loads(Path(benchmark_review_path).read_text()) if benchmark_review_path else None)
                        (output / "benchmark-review.json").write_bytes(_canonical_json(benchmark))
                        if benchmark["status"] != "PASS":
                            receipt.update(status="review_required", awaiting="benchmark")
                            raise PublishError(f"all benchmark outputs require full recorded review; resume this staged receipt after review: {output / 'receipt.json'}")
                        receipt["benchmark_review"] = {"path": "benchmark-review.json", "sha256": digest(output / "benchmark-review.json")}
                    if public_review:
                        records = [json.loads(line[len("BENCHMARK_JSON "):])
                                   for line in (output / "bench.log").read_text().splitlines()
                                   if line.startswith("BENCHMARK_JSON ")]
                        if len(records) != 1:
                            raise PublishError("public realQA requires exactly one bound benchmark proof")
                        receipt["public_realqa"] = records[0]
                        if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                            raise PublishError("target source changed during public realQA collection")
                        if _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                            raise PublishError("target branch moved during public realQA collection")
                        run("verify-source", label="verify-source-after")
                        verdict = public_realqa_review(reference, output / "benchmark", records[0],
                            json.loads((output / "answers.json").read_text()), spec=spec, target_commit=commit,
                            manifest_sha256=_target_manifest_sha256(repo, commit, spec),
                            answers_sha256=digest(output / "answers.json"), review=review)
                        record = output / "public-realqa-review.json"
                        record.write_bytes(_canonical_json(verdict))
                        receipt["semantic_review"] = {"path": record.name, "sha256": digest(record)}
                        if verdict["status"] != "PASS":
                            receipt.update(status="review_required", awaiting="public-realqa")
                            raise PublishError(f"public realQA needs identified review of all full answers; resume staged receipt: {output / 'receipt.json'}")
                    if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                        raise PublishError("target source changed during qualification")
                    if modes == [None] and not public_review:
                        run("verify-source")
                finally:
                    _git(repo, "worktree", "remove", "--force", str(checkout))
            if _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                raise PublishError("target branch moved during qualification")
            if remaining() <= 0:
                raise PublishError("qualification deadline expired before completion")
            receipt["status"] = "PASS"
        except BaseException as exc:
            if receipt["status"] == "failed":
                receipt["failure"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            receipt["finished_at"] = state.utcnow()
            receipt["artifacts"] = {p.relative_to(output).as_posix(): digest(p)
                                    for p in sorted(output.rglob("*")) if p.is_file() and p != output_receipt and not p.name.startswith(".receipt-")}
            _save_receipt(output_receipt, receipt)
            if receipt["status"] == "review_required" and remaining() > 0:
                campaign.promotion["pending_hardware_review"] = {
                    "receipt": (output / "receipt.json").resolve().relative_to(repo.resolve()).as_posix(),
                    "receipt_sha256": digest(output / "receipt.json"), "target_commit": commit}
                state.save(campaign)
        return _register_receipt(campaign, repo, spec, commit, output / "receipt.json", receipt)
