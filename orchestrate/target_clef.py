"""Portable Clef typed decisions and one complete public qualification bundle.

Published byte-for-byte as run.py. Only model child actions import the engine.
The validation pack contains data; campaign authority is outside this module.
"""
from __future__ import annotations

import sys

if __name__ == "__main__" and (not sys.flags.isolated or not sys.dont_write_bytecode):
    import os
    os.execv(sys.executable, [sys.executable, "-I", "-B", __file__, *sys.argv[1:]])

import argparse
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import statistics
import subprocess
import time
import types
import uuid

SCHEMA = "enginetailor.clef_public_gate.v1"
PACK_SCHEMA = "enginetailor.clef_validation_pack.v1"
FAMILY = "enginetailor/models/clef_flash"
TOTAL = 611
SUITE_COUNT = 542
DECISION_COUNT = 2386
STOCK_COMMIT = "ad8bb2c74018db8e20784148fbfc7883962912ed"
IDENTITY_KEYS = ("model", "revision", "files", "backbone_weight_keys", "head_weight_keys", "versions", "backend", "head_dtype", "reference_sha256", "callables")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def strict_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON: " + value)))


def read_json(path):
    return strict_json(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def relative_file(root, relative):
    root = Path(root).resolve(strict=True)
    if not isinstance(relative, str):
        raise ValueError("artifact path must be a string")
    raw = PurePosixPath(relative)
    if str(raw) != relative or raw.is_absolute() or not raw.parts or any(p in {".", ".."} for p in raw.parts):
        raise ValueError("invalid relative artifact path")
    path = root.joinpath(*raw.parts)
    if any(part.is_symlink() for part in [path, *path.parents] if part.is_relative_to(root)):
        raise ValueError("symlink in artifact path: " + relative)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("artifact escapes its root: " + relative)
    return resolved


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def verify_source(root):
    root = Path(root).resolve(strict=True)
    manifest = read_json(root / "target-manifest.json")
    entries = manifest["files"]
    inventory = (json.dumps(entries, indent=2, sort_keys=True) + "\n").encode()
    if hashlib.sha256(inventory).hexdigest() != manifest["inventory_sha256"] or len(entries) != manifest["file_count"]:
        raise ValueError("target inventory digest or count mismatch")
    paths = [r["path"] for r in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate target path")
    for item in entries:
        path = relative_file(root, item["path"])
        data = path.read_bytes()
        if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != item["git_blob"]:
            raise ValueError("target source changed: " + item["path"])
        mode = "100755" if path.stat().st_mode & 0o111 else "100644"
        if item["mode"] != mode:
            raise ValueError("target executable mode changed: " + item["path"])
    actual = set()
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        if ".git" in parts:
            continue
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(paths) | {"target-manifest.json"}:
        raise ValueError("unmanifested or missing target file")
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("target source is not clean")
    tracked = set(git(root, "ls-tree", "-r", "--name-only", "HEAD").splitlines())
    if tracked != actual:
        raise ValueError("target Git tree inventory differs")
    spec = read_json(root / "target-spec.json")
    if spec["delivery"].get("interface") != "clef_typed_decisions_v1":
        raise ValueError("this adapter requires the Clef typed-decision delivery")
    return {"target_commit": git(root, "rev-parse", "HEAD"), "target_tree": git(root, "rev-parse", "HEAD^{tree}"),
            "adapter_sha256": sha256(root / "run.py"), "inventory_sha256": manifest["inventory_sha256"]}


def trusted_module(root, name):
    """Execute reviewed CPU source bytes, never package init or cached bytecode."""
    dependencies = {"contract": (), "snapshot_contract": (), "quality": (),
                    "review": ("contract",), "loader": ("contract", "snapshot_contract")}
    if name not in dependencies:
        raise ValueError("not a trusted CPU module")
    namespace = "_clef_public_cpu_" + hashlib.sha256(str(root).encode()).hexdigest()[:16]
    if namespace not in sys.modules:
        package = types.ModuleType(namespace)
        package.__path__ = []
        sys.modules[namespace] = package
    for dependency in dependencies[name]:
        trusted_module(root, dependency)
    qualified = namespace + "." + name
    if qualified not in sys.modules:
        path = root / FAMILY / (name + ".py")
        module = types.ModuleType(qualified)
        module.__file__ = str(path)
        module.__package__ = namespace
        sys.modules[qualified] = module
        try:
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        except BaseException:
            sys.modules.pop(qualified, None)
            raise
    return sys.modules[qualified]


def load_pack(root, pack):
    pack = Path(pack).resolve(strict=True)
    manifest = read_json(pack / "manifest.json")
    expected_hash = read_json(root / "target-spec.json")["delivery"]["validation_manifest_sha256"]
    if sha256(pack / "manifest.json") != expected_hash or manifest.get("schema") != PACK_SCHEMA:
        raise ValueError("validation pack is not bound to this target")
    required = {"original/manifest.json", "original/identity.json", "original/outputs.jsonl", "evaluation/MANIFEST.json", "timing-suite.json", "environment.json"}
    if not required.issubset(manifest["files"]):
        raise ValueError("validation pack omits a required data binding")
    for name, expected in manifest["files"].items():
        if Path(name).suffix not in {".json", ".jsonl", ".raw", ".txt"}:
            raise ValueError("validation pack may contain only data")
        if sha256(relative_file(pack, name)) != expected:
            raise ValueError("validation pack payload changed: " + name)
    original_manifest = read_json(pack / "original/manifest.json")
    if (original_manifest.get("source_commit"), original_manifest.get("requests"), original_manifest.get("errors")) != (STOCK_COMMIT, SUITE_COUNT, 0):
        raise ValueError("frozen original source or coverage differs")
    for name, expected in original_manifest["files"].items():
        if manifest["files"].get("original/" + name) != expected:
            raise ValueError("frozen original closure differs")
    review = trusted_module(root, "review")
    evaluation = read_json(pack / "evaluation/MANIFEST.json")
    cases, labels = [], {}
    for name, expected in evaluation["files"].items():
        if manifest["files"].get("evaluation/" + name) != expected:
            raise ValueError("evaluation closure differs")
        if not name.endswith(".requests.jsonl"):
            continue
        suite = name.removesuffix(".requests.jsonl")
        metadata = read_json(pack / "evaluation" / (suite + ".labels.json"))
        for row in review.read_rows(pack / "evaluation" / name):
            if set(row) != {"id", "record"} or row["id"] in labels:
                raise ValueError("invalid or duplicate request envelope")
            cases.append(dict(row, suite=suite))
            labels[row["id"]] = metadata[row["id"]]
    originals = review.read_rows(pack / "original/outputs.jsonl")
    if len(cases) != SUITE_COUNT or sum(len(c["record"]["questions"]) for c in cases) != DECISION_COUNT:
        raise ValueError("full frozen suite coverage differs")
    if not review.compare(cases, labels, originals, originals)["passed"]:
        raise ValueError("frozen original self-check failed")
    timing = read_json(pack / "timing-suite.json")["cases"]
    by_id = {c["id"]: c for c in cases}
    stock = {r["id"]: r for r in originals}
    if len(timing) != 8 or len({r["id"] for r in timing}) != 8:
        raise ValueError("timing suite requires eight fixed cases")
    for case in timing:
        if case["id"] not in by_id or case["total_tokens"] != len(stock[case["id"]]["encoded"]["input_ids"]):
            raise ValueError("timing case or frozen input length differs")
    return {"root": pack, "manifest": manifest, "cases": cases, "labels": labels, "originals": originals,
            "timing": timing, "identity": read_json(pack / "original/identity.json"),
            "original_manifest_sha256": sha256(pack / "original/manifest.json"), "validation_manifest_sha256": expected_hash}


def environment_identity(root):
    """Hash installed distributions without importing any model/native module."""
    spec = read_json(root / "target-spec.json")["delivery"]
    if tuple(map(int, spec["python"].split("."))) != sys.version_info[:2]:
        raise ValueError("interpreter differs from the target Python major.minor pin")
    requirements = relative_file(root, spec["requirements"])
    wanted = {}
    for line in requirements.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, version = line.split("==")
            wanted[name] = version
    packages = {}
    for name, version in wanted.items():
        distribution = importlib.metadata.distribution(name)
        if distribution.version != version or distribution.files is None:
            raise ValueError("dependency version/inventory differs: " + name)
        files = {}
        for entry in distribution.files:
            relative = str(entry)
            if "__pycache__" in entry.parts or relative.endswith(".pyc") or ".." in entry.parts:
                continue
            path = Path(distribution.locate_file(entry)).resolve(strict=True)
            files[relative] = {"sha256": sha256(path), "size": path.stat().st_size}
        packages[name] = {"version": version, "files": files}
    hardware = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.physicalcpu"], text=True)
    if hardware != "Apple M1 Pro\n17179869184\n8\n":
        raise ValueError("this target requires the pinned Apple M1 Pro 16 GiB host")
    return {"python_sha256": sha256(Path(sys.executable)), "python_version": sys.version,
            "hardware": hardware, "packages": packages}


def check_environment(root, pack=None):
    identity = environment_identity(root)
    if pack is not None and identity != read_json(pack["root"] / "environment.json"):
        raise ValueError("environment payload differs from the frozen portable environment")
    return identity


def snapshot_identity(root, snapshot):
    _, identity = trusted_module(root, "loader").validate_snapshot(snapshot)
    expected = set(identity["files"])
    actual = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()
              and not {".cache", "__pycache__"}.intersection(p.relative_to(snapshot).parts)}
    if actual != expected:
        raise ValueError("snapshot runtime file inventory differs")
    return identity


def overlimit_record(case):
    record = deepcopy(case["record"])
    inventory = record["state"]["inventory"]
    record["state"]["inventory"] = [dict(item, sku=f"boundary-{i}-{item['sku']}") for i in range(150) for item in inventory]
    return record


def request_plan(pack):
    cases = pack["cases"]
    plans = [{"phase": "suite", "id": c["id"], "record": c["record"]} for c in cases]
    selected = [cases[0], cases[8]]
    for index, case in enumerate([*selected, *reversed(selected), *([selected[1]] * 8)]):
        plans.append({"phase": "probe", "id": case["id"], "repeat": index, "record": case["record"]})
    plans.append({"phase": "overlimit", "id": cases[0]["id"], "record": overlimit_record(cases[0])})
    indexed = {c["id"]: c for c in cases}
    for item in pack["timing"]:
        case = indexed[item["id"]]
        for repeat in range(7):
            plans.append({"phase": "warmup" if repeat < 2 else "timed", "id": case["id"],
                          "repeat": repeat if repeat < 2 else repeat - 2, "record": case["record"], "stratum": item["stratum"]})
    if len(plans) != TOTAL:
        raise ValueError("request schedule differs from 611")
    return plans


def record_hash(record):
    return hashlib.sha256(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def claim_shape(plan):
    return {k: v for k, v in plan.items() if k != "record"} | {"record_sha256": record_hash(plan["record"])}


def journal_rows(evidence):
    path = evidence / "attempts.jsonl"
    return [read_json_line(line) for line in path.read_text().splitlines()] if path.exists() else []


def read_json_line(line):
    return strict_json(line)


def validate_journal(rows, plans, context, *, complete=False):
    final = context.get("mode") == "gate"
    count, barrier, previous = 0, None, "0" * 64
    for row in rows:
        kind = row.get("kind")
        common = {"kind", "run_id", "source", "environment_sha256", "previous", "time_ns", "sha256"}
        extra = {"ordinal", "request"} if kind == "attempt" else {"review_sha256"} if kind == "review" else None
        if extra is None or set(row) != common | extra or type(row.get("time_ns")) is not int or row["time_ns"] <= 0:
            raise ValueError("attempt journal kind or fields differ")
        data = {k: v for k, v in row.items() if k != "sha256"}
        if row.get("sha256") != digest(data) or row.get("previous") != previous or row.get("run_id") != context["run_id"]:
            raise ValueError("attempt journal chain or invocation changed")
        if row.get("source") != context["source"] or row.get("environment_sha256") != context["environment_sha256"]:
            raise ValueError("attempt journal source/environment changed")
        if row.get("kind") == "review":
            if not final or count != 555 or barrier is not None:
                raise ValueError("review must precede all benchmark attempts")
            barrier = row
        else:
            if count >= len(plans) or type(row.get("ordinal")) is not int or row.get("ordinal") != count + 1 or row.get("request") != claim_shape(plans[count]):
                raise ValueError("attempt journal has extra, reordered or changed requests")
            if final and count >= 555 and barrier is None:
                raise ValueError("benchmark attempted before full semantic review")
            count += 1
        previous = row["sha256"]
    if complete and (not final or count != TOTAL or barrier is None):
        raise ValueError("complete bundle requires exactly 611 charged attempts")
    return count, barrier


def append_claim(evidence, plans, context, plan=None, review_hash=None):
    with (evidence / "attempts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = journal_rows(evidence)
        count, barrier = validate_journal(rows, plans, context)
        data = {"run_id": context["run_id"], "source": context["source"], "environment_sha256": context["environment_sha256"],
                "previous": rows[-1]["sha256"] if rows else "0" * 64, "time_ns": time.time_ns()}
        if review_hash is not None:
            if context.get("mode") != "gate" or count != 555 or barrier is not None:
                raise ValueError("invalid review barrier")
            data.update(kind="review", review_sha256=review_hash)
        else:
            if count >= len(plans) or claim_shape(plan) != claim_shape(plans[count]) or (context.get("mode") == "gate" and count >= 555 and barrier is None):
                raise ValueError("request budget exhausted or schedule changed")
            data.update(kind="attempt", ordinal=count + 1, request=claim_shape(plan))
        row = data | {"sha256": digest(data)}
        with (evidence / "attempts.jsonl").open("a") as stream:
            stream.write(canonical(row).decode() + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return count + 1


def execute_schedule(pack, evidence, context, *, phase, predict, synchronize, memory, reset_peak, context_too_long):
    """Each invocation is charged before execution, including the refusal probe."""
    if phase not in {"collect", "bench"} or context.get("mode") not in {"gate", "bench"} or (context["mode"] == "bench" and phase != "bench"):
        raise ValueError("invalid public model schedule")
    plans = request_plan(pack)
    selected = plans[:555] if phase == "collect" else plans[555:]
    if context.get("mode") == "bench":
        plans = selected
    outputs, probes, samples, warmups = [], [], [], []
    stream = (evidence / ("outputs.jsonl" if phase == "collect" else "timed-outputs.jsonl")).open("x")
    try:
        for plan in selected:
            remaining(context["deadline_unix"])
            append_claim(evidence, plans, context, plan)
            if plan["phase"] == "overlimit":
                try:
                    predict(plan["record"])
                except context_too_long:
                    refused = True
                else:
                    refused = False
                save(evidence / "probes.json", {"rows": probes, "overlimit_refused": refused})
                continue
            if plan["phase"] == "timed":
                reset_peak()
            synchronize()
            started = time.perf_counter_ns()
            result = predict(plan["record"])
            synchronize()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            row = dict(result, id=plan["id"])
            if plan["phase"] == "suite":
                outputs.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            elif plan["phase"] == "probe":
                probes.append(row | memory())
            else:
                observation = {"id": plan["id"], "repeat": plan["repeat"], "phase": plan["phase"],
                               "stratum": plan["stratum"], "milliseconds": elapsed, "output": row, **memory()}
                (samples if plan["phase"] == "timed" else warmups).append(observation)
                stream.write(json.dumps(observation, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            print("ATTEMPT", plan["phase"], plan["id"], flush=True)
    finally:
        stream.close()
    if phase == "bench":
        save(evidence / "samples.json", {"samples": samples, "warmups": warmups})


def validate_runtime(root, runtime, pack, source):
    if runtime.get("source") != source:
        raise ValueError("model child source identity differs")
    for key in IDENTITY_KEYS:
        if runtime.get("identity", {}).get(key) != pack["identity"].get(key):
            raise ValueError("model loader identity differs: " + key)
    actual = runtime.get("actual_callables", {})
    if set(actual) != {"model", "backbone", "text_model", "joint_head"} or any(not isinstance(v, str) or not v.startswith(("enginetailor.models.clef_flash.", "mlx_vlm.", "mlx_lm.", "mlx.")) for v in actual.values()):
        raise ValueError("actual selected callable provenance differs")
    selected = runtime.get("selected_logits_callable")
    if not isinstance(selected, str) or not selected.startswith(("enginetailor.models.clef_flash.", "mlx.")):
        raise ValueError("selected logits callable provenance differs")


def validate_collection(root, pack, evidence):
    review = trusted_module(root, "review")
    actual = review.read_rows(evidence / "outputs.jsonl")
    report = review.compare(pack["cases"], pack["labels"], pack["originals"], actual)
    if not report["passed"]:
        raise ValueError("full probability or quality comparison failed: " + repr(report["failures"]))
    probes = read_json(evidence / "probes.json")
    plans = [p for p in request_plan(pack) if p["phase"] == "probe"]
    if [r["id"] for r in probes["rows"]] != [p["id"] for p in plans] or probes.get("overlimit_refused") is not True:
        raise ValueError("state probe coverage or overlimit refusal differs")
    indexed = {c["id"]: (c, r) for c, r in zip(pack["cases"], pack["originals"])}
    for row in probes["rows"]:
        case, stock = indexed[row["id"]]
        if not review.compare([case], {case["id"]: pack["labels"][case["id"]]}, [stock], [row])["passed"]:
            raise ValueError("repeated/reversed request fidelity failed")
        validate_memory(row)
    active = [row["active"] for row in probes["rows"][-4:]]
    if max(active) - min(active) > 2 * 1024**2:
        raise ValueError("repeated-request active memory did not plateau")
    return actual, report


def validate_memory(row):
    if any(type(row.get(key)) is not int or row[key] < 0 for key in ("active", "cache", "peak")):
        raise ValueError("memory fields require nonnegative finite integer bytes")


def quality_reports(root, pack, evidence, actual, *, write=False):
    scorer = trusted_module(root, "quality")
    reports = {}
    for suite in sorted({c["suite"] for c in pack["cases"]}):
        ids = {c["id"] for c in pack["cases"] if c["suite"] == suite}
        reports[suite] = {}
        for name, rows in (("stock", pack["originals"]), ("candidate", actual)):
            path = evidence / f"quality-{suite}-{name}.jsonl"
            payload = "".join(json.dumps({"id": r["id"], "probabilities": r["probabilities"]}) + "\n" for r in rows if r["id"] in ids)
            if path.exists():
                if path.read_text() != payload:
                    raise ValueError("quality input changed")
            elif write:
                with path.open("x") as stream:
                    stream.write(payload)
            else:
                raise ValueError("quality input is missing")
            reports[suite][name] = scorer.evaluate(pack["root"] / "evaluation" / (suite + ".requests.jsonl"),
                                                  pack["root"] / "evaluation" / (suite + ".labels.json"), path)
    return reports


def review_binding(root, pack, evidence, context, actual):
    review = trusted_module(root, "review")
    return {"candidate_commit": context["source"]["target_commit"], "pairs_path": evidence / "pairs.jsonl",
            "candidate_hash": review.semantic_hash(actual), "original_hash": pack["original_manifest_sha256"], "cases": pack["cases"],
            "evidence_bindings": {"environment_sha256": context["environment_sha256"],
                                  "validation_manifest_sha256": pack["validation_manifest_sha256"],
                                  "timing_suite_sha256": sha256(pack["root"] / "timing-suite.json"),
                                  "source": context["source"], "run_id": context["run_id"]}}


def pair_bytes(root, pack, actual):
    review = trusted_module(root, "review")
    return "".join(json.dumps({"case": case, "original": review.semantic(a), "candidate": review.semantic(b)}, ensure_ascii=False,
                              sort_keys=True, allow_nan=False) + "\n" for case, a, b in zip(pack["cases"], pack["originals"], actual))


def validate_timing(root, pack, evidence):
    review = trusted_module(root, "review")
    payload = read_json(evidence / "samples.json")
    plans = request_plan(pack)[555:]
    timed = [p for p in plans if p["phase"] == "timed"]
    warm = [p for p in plans if p["phase"] == "warmup"]
    indexed = {c["id"]: (c, s) for c, s in zip(pack["cases"], pack["originals"])}
    for name, expected in (("samples", timed), ("warmups", warm)):
        rows = payload[name]
        if [(r["id"], r["repeat"], r["phase"], r["stratum"]) for r in rows] != [(p["id"], p["repeat"], p["phase"], p["stratum"]) for p in expected]:
            raise ValueError("timing request/repeat inventory differs")
        for row in rows:
            value = row["milliseconds"]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("request time must be finite and positive")
            validate_memory(row)
            case, stock = indexed[row["id"]]
            current = row["output"]
            review.validate_output(case, stock, current)
            differences = [abs(current["probabilities"][q][o] - stock["probabilities"][q][o]) for q in stock["probabilities"] for o in stock["probabilities"][q]]
            if max(differences) > 1e-3 or statistics.mean(differences) > 1e-4:
                raise ValueError("timed probability fidelity failed")
            for qid, question in case["record"]["questions"].items():
                if review.top_label(question, current["probabilities"][qid]) != review.top_label(question, stock["probabilities"][qid]):
                    raise ValueError("timed top decision changed")
    raw = [read_json_line(line) for line in (evidence / "timed-outputs.jsonl").read_text().splitlines()]
    if raw != [next(r for r in payload["warmups" if p["phase"] == "warmup" else "samples"] if (r["id"], r["repeat"]) == (p["id"], p["repeat"])) for p in plans]:
        raise ValueError("raw timing output stream differs")
    per_case = {}
    for item in pack["timing"]:
        values = [r["milliseconds"] for r in payload["samples"] if r["id"] == item["id"]]
        per_case[item["id"]] = {"samples_ms": values, "median_ms": statistics.median(values),
                                 "descriptive_p95_ms": statistics.quantiles(values, n=20, method="inclusive")[18]}
    decisions = sum(len(indexed[item["id"]][0]["record"]["questions"]) for item in pack["timing"])
    return {"per_case": per_case, "primary_geomean_ms": math.exp(statistics.mean(math.log(r["median_ms"]) for r in per_case.values())),
            "timed_decisions_per_second": 5000 * decisions / sum(r["milliseconds"] for r in payload["samples"]),
            "peak_memory_bytes": max(r["peak"] for r in payload["samples"]),
            "claim": "one fresh process; two warmups then five complete requests per case; p95 is descriptive; no baseline gain claim"}


def corruption_controls(root, pack, actual):
    review = trusted_module(root, "review")
    outcomes = []
    for mode in ("swap", "nan", "missing_id"):
        mutated = deepcopy(actual)
        mutation = {"mode": mode}
        if mode == "missing_id":
            mutation["case"] = mutated.pop()["id"]
        else:
            selected = next(((i, qid, p) for i, row in enumerate(mutated) for qid, p in row["probabilities"].items()
                             if max(p.values()) - min(p.values()) > .002), None)
            if selected is None:
                raise ValueError("no sensitive actual vector for corruption control")
            index, qid, probabilities = selected
            row = mutated[index]
            high, low = max(probabilities, key=probabilities.get), min(probabilities, key=probabilities.get)
            mutation.update(case=row["id"], question=qid, high=high, low=low, original=[probabilities[high], probabilities[low]])
            if mode == "nan":
                probabilities[high] = float("nan")
            else:
                probabilities[high], probabilities[low] = probabilities[low], probabilities[high]
                qi = next(i for i, q in enumerate(row["encoded"]["questions"]) if q["question_id"] == qid)
                options = row["encoded"]["questions"][qi]["option_ids"]
                hi, lo = options.index(high), options.index(low)
                row["logits"][qi][hi], row["logits"][qi][lo] = row["logits"][qi][lo], row["logits"][qi][hi]
                row["systemone"]["answers"][qid] = review.expected_answer(pack["cases"][index]["record"]["questions"][qid], probabilities)
        try:
            failures = review.compare(pack["cases"], pack["labels"], pack["originals"], mutated)["failures"]
        except ValueError as error:
            failures = [str(error)]
        expected = "coverage:" if mode == "missing_id" else "invalid probability" if mode == "nan" else "probability:"
        if not any(expected in failure for failure in failures):
            raise ValueError("corruption control did not fail its intended core check: " + mode)
        outcomes.append(dict(mutation, failures=failures))
    return outcomes


def artifact_hashes(evidence):
    result = {}
    for path in sorted(evidence.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in public evidence")
        if path.is_file():
            relative = path.relative_to(evidence).as_posix()
            if relative in {"receipt.json", "attempts.lock"}:
                continue
            result[relative] = sha256(relative_file(evidence, relative))
    return result


def validate_final_bundle(root, evidence, pack, expected_invocation_id, *, seal=False):
    """CPU-only: independently recompute data checks; never import candidate code."""
    root, evidence = Path(root).resolve(strict=True), Path(evidence).resolve(strict=True)
    source = verify_source(root)
    data = load_pack(root, pack)
    context = read_json(evidence / "context.json")
    if context.get("mode") != "gate" or context["run_id"] != expected_invocation_id or context["source"] != source or context["validation_manifest_sha256"] != data["validation_manifest_sha256"]:
        raise ValueError("public bundle invocation or target binding differs")
    environment = read_json(evidence / "environment.json")
    snapshot = read_json(evidence / "snapshot.json")
    if environment != read_json(data["root"] / "environment.json") or digest(environment) != context["environment_sha256"]:
        raise ValueError("public environment identity differs")
    if digest(snapshot) != context["snapshot_identity_sha256"] or any(snapshot[key] != data["identity"][key] for key in ("model", "revision", "files", "backbone_weight_keys")):
        raise ValueError("public snapshot identity differs")
    if read_json(evidence / "postflight.json") != {"source": source, "environment_sha256": digest(environment), "snapshot_identity_sha256": digest(snapshot)}:
        raise ValueError("postflight source/environment/weights binding differs")
    _, barrier = validate_journal(journal_rows(evidence), request_plan(data), context, complete=True)
    for name in ("collect-runtime.json", "bench-runtime.json"):
        validate_runtime(root, read_json(evidence / name), data, source)
    actual, comparison = validate_collection(root, data, evidence)
    if read_json(evidence / "comparison.json") != comparison or read_json(evidence / "quality.json") != quality_reports(root, data, evidence, actual):
        raise ValueError("numerical or quality report differs from fresh recomputation")
    if (evidence / "pairs.jsonl").read_text() != pair_bytes(root, data, actual):
        raise ValueError("complete answer pairs differ")
    trusted_module(root, "review").validate_review(evidence / "review.json", **review_binding(root, data, evidence, context, actual))
    if barrier["review_sha256"] != sha256(evidence / "review.json"):
        raise ValueError("semantic review changed after benchmark started")
    if read_json(evidence / "performance.json") != validate_timing(root, data, evidence):
        raise ValueError("performance report differs from raw timing samples")
    if read_json(evidence / "controls.json") != corruption_controls(root, data, actual):
        raise ValueError("corruption controls differ from actual outputs")
    expected = {"schema": SCHEMA, "status": "PASS", "run_id": expected_invocation_id,
                **{k: source[k] for k in ("target_commit", "target_tree", "adapter_sha256")},
                "validation_manifest_sha256": data["validation_manifest_sha256"],
                "original_manifest_sha256": data["original_manifest_sha256"],
                "snapshot_identity_sha256": digest(snapshot), "environment_sha256": digest(environment),
                "attempts": TOTAL, "artifacts": artifact_hashes(evidence)}
    receipt = evidence / "receipt.json"
    if seal and not receipt.exists():
        save(receipt, expected)
    if read_json(receipt) != expected:
        raise ValueError("public receipt differs from independently validated bundle")
    return expected


def sanitized_environment():
    environment = {k: v for k, v in os.environ.items() if (not k.startswith("ENGINETAILOR_") or k == "ENGINETAILOR_ACCELERATOR_LOCK") and k not in {"PYTHONPATH", "PYTHONHOME"}}
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    return environment


def run_child(root, action, *, evidence, pack, snapshot, deadline, lease_fd):
    argv = [sys.executable, "-I", "-B", str(root / "run.py"), "_" + action, "--snapshot", str(snapshot),
            "--validation-pack", str(pack), "--evidence", str(evidence), "--lease-fd", str(lease_fd)]
    with (evidence / (action + ".log")).open("x") as stream:
        process = subprocess.Popen(argv, cwd=root, env=sanitized_environment(), stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lease_fd,))
        previous = {}
        def forward(signum, _frame):
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass
            raise SystemExit(128 + signum)
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[signum] = signal.signal(signum, forward)
        try:
            code = process.wait(timeout=remaining(deadline))
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            for signum, handler in previous.items():
                signal.signal(signum, handler)
        if code:
            raise ValueError("model child failed; attempts cannot be retried: " + action)


def remaining(deadline):
    value = deadline - time.time()
    if value <= 0:
        raise ValueError("public invocation deadline has passed")
    return value


@contextmanager
def resource_lock(root, deadline):
    resource = read_json(root / "target-spec.json")["delivery"]["resource"]
    if resource["kind"] != "lock":
        raise ValueError("Clef M1 Pro requires a local accelerator lock")
    path = Path(os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", resource["lock"])).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        while True:
            remaining(deadline)
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(min(.1, remaining(deadline)))
        yield stream.fileno()


def public_gate(root, snapshot, pack, evidence, run_id, deadline, lease_fd):
    source = verify_source(root)
    data = load_pack(root, pack)
    environment = check_environment(root, data)
    weights = snapshot_identity(root, snapshot)
    evidence.mkdir(parents=True, exist_ok=False)
    context = {"schema": SCHEMA, "mode": "gate", "deadline_unix": deadline, "run_id": run_id, "source": source, "validation_manifest_sha256": data["validation_manifest_sha256"],
               "environment_sha256": digest(environment), "snapshot_identity_sha256": digest(weights)}
    save(evidence / "context.json", context)
    save(evidence / "environment.json", environment)
    save(evidence / "snapshot.json", weights)
    run_child(root, "collect", evidence=evidence, pack=pack, snapshot=snapshot, deadline=deadline, lease_fd=lease_fd)
    validate_runtime(root, read_json(evidence / "collect-runtime.json"), data, source)
    actual, comparison = validate_collection(root, data, evidence)
    save(evidence / "comparison.json", comparison)
    save(evidence / "quality.json", quality_reports(root, data, evidence, actual, write=True))
    with (evidence / "pairs.jsonl").open("x") as stream:
        stream.write(pair_bytes(root, data, actual))
    binding = review_binding(root, data, evidence, context, actual)
    save(evidence / "binding.json", {"schema": "enginetailor.clef_review.v1", "candidate_commit": binding["candidate_commit"],
                                    "pairs_sha256": sha256(binding["pairs_path"]), "semantic_output_sha256": binding["candidate_hash"],
                                    "original_manifest_sha256": binding["original_hash"], "evidence_bindings": binding["evidence_bindings"],
                                    "required_ids": [c["id"] for c in data["cases"]]})
    print("REVIEW REQUIRED", evidence / "binding.json", flush=True)
    review_deadline = time.monotonic() + min(600, remaining(deadline))
    while not (evidence / "review.json").exists() and time.monotonic() < review_deadline:
        time.sleep(2)
    trusted_module(root, "review").validate_review(evidence / "review.json", **binding)
    append_claim(evidence, request_plan(data), context, review_hash=sha256(evidence / "review.json"))
    run_child(root, "bench", evidence=evidence, pack=pack, snapshot=snapshot, deadline=deadline, lease_fd=lease_fd)
    save(evidence / "performance.json", validate_timing(root, data, evidence))
    save(evidence / "controls.json", corruption_controls(root, data, actual))
    postflight = {"source": verify_source(root), "environment_sha256": digest(check_environment(root, data)),
                  "snapshot_identity_sha256": digest(snapshot_identity(root, snapshot))}
    save(evidence / "postflight.json", postflight)
    validate_final_bundle(root, evidence, pack, run_id, seal=True)
    print("GATE PASS", flush=True)



def public_bench(root, snapshot, pack, evidence, run_id, deadline, lease_fd):
    source = verify_source(root)
    data = load_pack(root, pack)
    environment = check_environment(root, data)
    weights = snapshot_identity(root, snapshot)
    evidence.mkdir(parents=True, exist_ok=False)
    context = {"schema": "enginetailor.clef_public_benchmark.v1", "mode": "bench", "deadline_unix": deadline,
               "run_id": run_id, "source": source, "validation_manifest_sha256": data["validation_manifest_sha256"],
               "environment_sha256": digest(environment), "snapshot_identity_sha256": digest(weights)}
    save(evidence / "context.json", context)
    run_child(root, "bench", evidence=evidence, pack=pack, snapshot=snapshot, deadline=deadline, lease_fd=lease_fd)
    validate_runtime(root, read_json(evidence / "bench-runtime.json"), data, source)
    count, _ = validate_journal(journal_rows(evidence), request_plan(data)[555:], context)
    if count != 56:
        raise ValueError("standalone benchmark requires exactly 56 attempts")
    save(evidence / "performance.json", validate_timing(root, data, evidence))
    if verify_source(root) != source or check_environment(root, data) != environment or snapshot_identity(root, snapshot) != weights:
        raise ValueError("standalone benchmark source/environment/weights changed")
    save(evidence / "benchmark-receipt.json", {"schema": context["schema"], "attempts": 56, "run_id": run_id,
         "source": source, "qualification": "not qualified: standalone measurement only", "artifacts": artifact_hashes(evidence)})
    print("BENCH PASS (standalone measurement; no qualification)", flush=True)


def model_child(root, action, snapshot, *, pack=None, evidence=None, request=None):
    with redirect_stdout(sys.stderr):
        sys.path.insert(0, str(root))
        from enginetailor.models.clef_flash import engine
        from enginetailor.models.clef_flash.prediction import predict
        from enginetailor.models.clef_flash.reference import ContextTooLong
        import mlx.core as mx
        if Path(engine.__file__).resolve().parent != root / FAMILY:
            raise ValueError("model child imported a foreign engine")
        source = verify_source(root)
        model, identity = engine.load(snapshot)
        mx.synchronize()
    if action == "infer":
        value = read_json(request)
        record = value.get("record", value)
        started = time.perf_counter_ns()
        with redirect_stdout(sys.stderr):
            result = predict(model, record)
            mx.synchronize()
        print(json.dumps(dict(result, id=value.get("id"), request_ms=(time.perf_counter_ns() - started) / 1e6,
                              peak_memory_bytes=mx.get_peak_memory(), identity=identity), ensure_ascii=False, allow_nan=False))
        return
    data = load_pack(root, pack)
    context = read_json(evidence / "context.json")
    runtime = {"identity": identity, "source": source,
               "actual_callables": {name: type(value).__module__ + "." + type(value).__qualname__ for name, value in
                                    (("model", model), ("backbone", model.backbone), ("text_model", model._text_model), ("joint_head", model.head))},
               "selected_logits_callable": model.logits.__module__ + "." + model.logits.__qualname__}
    validate_runtime(root, runtime, data, source)
    save(evidence / (action + "-runtime.json"), runtime)
    execute_schedule(data, evidence, context, phase=action, predict=lambda record: predict(model, record),
                     synchronize=mx.synchronize, memory=lambda: {"active": mx.get_active_memory(), "cache": mx.get_cache_memory(), "peak": mx.get_peak_memory()},
                     reset_peak=mx.reset_peak_memory, context_too_long=ContextTooLong)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer", "gate", "control", "bench", "status", "verify-source", "verify-bundle", "_collect", "_bench", "_infer"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--validation-pack", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("--lease-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seal", action="store_true", help="CPU-only sealing of an already complete reviewed 611-attempt bundle")
    args = parser.parse_args(argv)
    if args.deadline_unix is not None and not math.isfinite(args.deadline_unix):
        parser.error("deadline must be finite")
    deadline = min(time.time() + 5400, args.deadline_unix if args.deadline_unix is not None else float("inf"))
    if not math.isfinite(deadline):
        parser.error("deadline must be finite")
    root = Path(__file__).resolve().parent
    source = verify_source(root)
    if args.action == "verify-source":
        print("SOURCE PASS")
        return 0
    if args.action == "status":
        note = subprocess.run(["git", "notes", "--ref=enginetailor-target-qualification", "show", source["target_commit"]], cwd=root, text=True, capture_output=True)
        print(json.dumps(source | {"qualification": note.stdout.strip() if note.returncode == 0 else "unverified_here"}))
        return 0
    if args.action in {"control", "verify-bundle"}:
        if not args.validation_pack or not args.evidence:
            parser.error("CPU bundle validation requires --validation-pack and --evidence")
        run_id = args.run_id or read_json(args.evidence / "context.json")["run_id"]
        validate_final_bundle(root, args.evidence, args.validation_pack, run_id, seal=args.seal)
        print("CONTROL PASS" if args.action == "control" else "BUNDLE PASS")
        return 0
    if not args.snapshot:
        parser.error("--snapshot is required")
    snapshot = args.snapshot.expanduser().resolve(strict=True)
    if args.action == "check":
        check_environment(root)
        snapshot_identity(root, snapshot)
        print("CHECK PASS")
        return 0
    if args.action.startswith("_"):
        if args.lease_fd is None:
            parser.error("internal model action requires an inherited lease descriptor")
        resource = read_json(root / "target-spec.json")["delivery"]["resource"]
        lock_path = Path(os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", resource["lock"])).expanduser()
        descriptor, lock_file = os.fstat(args.lease_fd), lock_path.stat()
        if (descriptor.st_dev, descriptor.st_ino) != (lock_file.st_dev, lock_file.st_ino):
            parser.error("model child lease does not identify the declared accelerator lock")
        fcntl.flock(args.lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.action in {"infer", "_infer"}:
        if not args.request:
            parser.error("infer requires --request")
        if args.action == "_infer":
            model_child(root, "infer", snapshot, request=args.request.resolve(strict=True))
        else:
            check_environment(root)
            snapshot_identity(root, snapshot)
            with resource_lock(root, deadline) as lease_fd:
                result = subprocess.run([sys.executable, "-I", "-B", str(root / "run.py"), "_infer", "--snapshot", str(snapshot), "--request", str(args.request.resolve(strict=True)), "--lease-fd", str(lease_fd)],
                                        cwd=root, env=sanitized_environment(), pass_fds=(lease_fd,), timeout=remaining(deadline))
            verify_source(root)
            return result.returncode
        return 0
    if not args.validation_pack or not args.evidence:
        parser.error("gate/bench requires --validation-pack and --evidence")
    pack = args.validation_pack.resolve(strict=True)
    evidence = args.evidence.resolve()
    if evidence.is_relative_to(root) or evidence.is_relative_to(pack):
        parser.error("evidence must be outside the immutable target and validation pack")
    if args.action.startswith("_"):
        model_child(root, args.action[1:], snapshot, pack=pack, evidence=evidence)
        return 0
    with resource_lock(root, deadline) as lease_fd:
        if args.action == "bench":
            public_bench(root, snapshot, pack, evidence, args.run_id or uuid.uuid4().hex, deadline, lease_fd)
        else:
            public_gate(root, snapshot, pack, evidence, args.run_id or uuid.uuid4().hex, deadline, lease_fd)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print("clef target: " + str(exc), file=sys.stderr)
        raise SystemExit(1)
