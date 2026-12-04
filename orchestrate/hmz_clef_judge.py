"""Trusted native-task adapter for the pinned Clef probability evaluator."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate.verified_best import current_best
from orchestrate.lock_run import acquired_locks


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def validate_candidate(config, candidate):
    if not re.fullmatch(r"[0-9a-f]{40}", candidate):
        raise ValueError("candidate must be a full commit")
    repo = config["repository"]
    if git(repo, "rev-parse", candidate + "^{commit}") != candidate:
        raise ValueError("candidate does not resolve exactly")
    paths = git(repo, "diff", "--name-only", config["seed_commit"], candidate).splitlines()
    if set(paths) - set(config["mutable_paths"]):
        raise ValueError("candidate modified protected paths")
    for path in paths:
        mode = git(repo, "ls-tree", candidate, "--", path).split()[0]
        if mode != "100644":
            raise ValueError("candidate file must be an ordinary nonexecutable source")
    return paths


def load_config(path, expected, *, preflight=False):
    if digest(path) != expected:
        raise ValueError("trusted configuration digest differs")
    config = json.loads(Path(path).read_text())
    for source, expected_hash in config.get("trusted_sources", {}).items():
        if digest(source) != expected_hash:
            raise ValueError("trusted evaluator source changed: " + source)
    for key in ("repository", "evidence_root", "data_root", "seed_commit", "mutable_paths"):
        if key not in config:
            raise ValueError("missing trusted configuration field: " + key)
    command = config.get("review_command")
    if not isinstance(command, list) or not command or any(not isinstance(v, str) for v in command):
        raise ValueError("a trusted independent review_command argv is required")
    if config["mutable_paths"] != ["enginetailor/models/clef_flash/engine.py"]:
        raise ValueError("this adapter admits only the reviewed engine source")
    if config.get("execution_manifest"):
        manifest_path = Path(config["execution_manifest"])
        if manifest_path != manifest_path.resolve():
            raise ValueError("execution manifest must have a canonical path")
        manifest = json.loads(manifest_path.read_text())
        # The immutable config selects this launch's manifest and workspace.
        if str(manifest.get("workspace")) != config["repository"]:
            raise ValueError("execution manifest workspace differs")
        if manifest.get("hours") != 12:
            raise ValueError("execution manifest budget must remain 12 hours")
        for name, expected_hash in manifest["inputs"].items():
            if digest(Path(config["repository"]) / name) != expected_hash:
                raise ValueError("prepared execution input changed: " + name)
        deadline_value = manifest.get("deadline")
        if deadline_value is None and preflight:
            return config
        config["deadline_utc"] = datetime.fromtimestamp(deadline_value, timezone.utc).isoformat()
    deadline = datetime.fromisoformat(config["deadline_utc"])
    if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
        raise ValueError("deadline expired or timezone missing")
    return config


def freeze(config, candidate, round_id, *, final=False):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", round_id):
        raise ValueError("invalid round identifier")
    validate_candidate(config, candidate)
    directory = Path(config["evidence_root"]).resolve() / round_id
    directory.mkdir(parents=True, exist_ok=False)
    claims = directory.parent / "claims"
    claims.mkdir(exist_ok=True)
    identity = {"seed": config["seed_commit"], "sources": {
        path: git(config["repository"], "rev-parse", candidate + ":" + path)
        for path in config["mutable_paths"]}}
    key = "final" if final else hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    with (claims / (key + ".json")).open("x") as stream:
        json.dump({"candidate": candidate, "round": round_id, "identity": identity}, stream)
    checkout = directory / "checkout"
    subprocess.run(["git", "-C", config["repository"], "worktree", "add", "--detach",
                    str(checkout), candidate], check=True)
    return directory, checkout


def bind_context(config, directory, checkout, candidate, config_sha):
    os.environ["ENGINETAILOR_CLEF_DATA_ROOT"] = config["data_root"]
    sys.path.insert(0, str(checkout))
    from enginetailor.models.clef_flash import explore_gate as gate
    from enginetailor.models.clef_flash import protocol_contract as protocol
    from enginetailor.models.clef_flash import request_budget as budget
    protocol.DEADLINE = datetime.fromisoformat(config["deadline_utc"])
    protocol.validate_bindings()
    protocol.validate_environment()
    gate.ROOT = checkout
    cases, labels, original = protocol.load_experiment()
    selected = json.loads(protocol.data_path(protocol.CAMPAIGN_PATH + "/bootstrap/timing-suite.json").read_text())
    if digest(protocol.data_path(protocol.CAMPAIGN_PATH + "/bootstrap/timing-suite.json")) != gate.TIMING_SHA256:
        raise ValueError("fixed timing selection changed")
    by_id = {row["id"]: row for row in cases}
    stock = {row["id"]: row for row in original}
    amendment = protocol.CAMPAIGN_PATH + "/amendments/PERFORMANCE-SHARE-v3.md"
    if digest(protocol.data_path(amendment)) != gate.PERFORMANCE_AMENDMENT_SHA256:
        raise ValueError("performance amendment changed")
    scope = dict(round_id=directory.name, contract_sha256=config_sha,
                 baseline_commit=config["baseline_commit"], candidate_commit=candidate,
                 amendment_path=amendment, amendment_sha256=gate.PERFORMANCE_AMENDMENT_SHA256,
                 original_manifest_sha256=protocol.BINDINGS[protocol.CAMPAIGN_PATH + "/original/manifest.json"],
                 environment_sha256=protocol.BINDINGS[protocol.CAMPAIGN_PATH + "/bootstrap/environment.json"],
                 protocol_sha256=budget.digest({"bindings": protocol.BINDINGS,
                     "gate": digest(gate.__file__), "budget": digest(budget.__file__)}),
                 cases=[dict(id=row["id"], request_sha256=row["request_sha256"],
                     record_sha256=budget.digest(by_id[row["id"]]["record"]),
                     encoded_sha256=budget.digest(stock[row["id"]]["encoded"])) for row in selected["cases"]],
                 limits=dict(budget.LIMITS))
    scope["schedule"] = budget.schedule(scope)
    budget.validate_scope(scope)
    ledger = directory / "requests.jsonl"
    calibration = json.loads(protocol.data_path(protocol.CAMPAIGN_PATH + "/bootstrap/aa-calibration.json").read_text())
    def context():
        return (ledger, os.environ["ENGINETAILOR_REQUEST_ROLE"], scope,
                [by_id[c] for c in budget.CASE_IDS], {c: labels[c] for c in budget.CASE_IDS},
                [stock[c] for c in budget.CASE_IDS], calibration["noise_floor"], True)
    gate.context = context
    os.environ["ENGINETAILOR_REQUEST_BUDGET"] = str(ledger)
    os.environ["ENGINETAILOR_REQUEST_ROUND"] = directory.name
    return gate, protocol


def final_gate_command(checkout):
    module = "enginetailor.models.clef_flash.gate"
    source = Path(checkout).joinpath(*module.split(".")).with_suffix(".py")
    if not source.is_file() or not source.resolve().is_relative_to(Path(checkout).resolve()):
        raise ValueError("trusted target checkout lacks final evaluator: " + str(source))
    return module, shlex.join([sys.executable, "-m", module])


def prepare_final_contract(checkout, candidate, round_id):
    gate_module, gate_command = final_gate_command(checkout)
    fields = {
        "task_contract_version": 2, "change_class": "measurement",
        "source_change_paths": "", "integration_policy": "archive_only",
        "validation_protocol_version": 2, "validation_scope": "final_best",
        "request_round_id": round_id, "model_request_limit": 611,
        "worker_request_limit": 0, "verifier_request_limit": 611,
        "best_candidate_commit": candidate,
        "protocol_amendment_path": "campaigns/clef-flash9b-m1pro-mlx-12h-20261010/amendments/REQUEST-CAP-v2.md",
        "protocol_amendment_sha256": "c172575610c4acb4d54b2df105cfa10709a8637da95031dae45e83a1bc855a06",
        "model": "mlx-community/clef-flash-4bit", "hardware": "Apple M1 Pro",
        "accelerator_count": 1, "workload": "text batch=1 max_total_input=4096 truncate=False",
        "primary_metric": "request_ms", "metric_direction": "lower",
        "benchmark_command": gate_command,
        "benchmark_repeats": 5, "gate_module": gate_module,
        "gate_command": gate_command,
        "precision": "mlx_affine_q4_g64", "noise_budget": "frozen A/A",
        "win_bar": "SLA: maxabs <= 0.001; meanabs <= 0.0001; top agreement >= 99%; final faithful probability gate",
        "headroom_citation": "final qualification, no optimization claim",
        "budget_limit": "90 minutes; one frozen final candidate"}
    task = checkout / "TASK.md"
    task.write_text("---\n" + "".join(str(k)+": "+json.dumps(v)+"\n" for k,v in fields.items()) + "---\n")
    subprocess.run([sys.executable, "-m", "orchestrate.task_contract", str(task),
        "--strict", "--repo-root", str(checkout), "--json-out", str(checkout / ".task-contract.json")],
        cwd=checkout, check=True)
    (checkout / ".task-base").write_text(candidate + "\n")
    return json.loads((checkout / ".task-contract.json").read_text())


def _evaluate(config, candidate, round_id, config_sha, final=False):
    directory, checkout = freeze(config, candidate, round_id, final=final)
    review_log = (directory / "reviewer.log").open("w")
    reviewer = subprocess.Popen([v.replace("{evidence}", str(directory)).replace("{deadline}", str(datetime.fromisoformat(config["deadline_utc"]).timestamp())) for v in config["review_command"]],
                                stdout=review_log, stderr=subprocess.STDOUT, start_new_session=True)
    # Review launcher waits for review-binding.json or binding.json and writes
    # schema-validated per-case reviews. It must terminate at the task deadline.
    (directory / "reviewer-process.json").write_text(json.dumps({"pid": reviewer.pid}))
    try:
        gate, protocol = bind_context(config, directory, checkout, candidate, config_sha)
        if final:
            prepare_final_contract(checkout, candidate, round_id)
            os.environ.pop("ENGINETAILOR_REQUEST_BUDGET", None)
            os.environ["ENGINETAILOR_REQUEST_ROLE"] = "verifier"
            bootstrap = (
                "from datetime import datetime; from pathlib import Path; "
                "from enginetailor.models.clef_flash import protocol_contract as p; "
                "p.DEADLINE=datetime.fromisoformat(" + repr(config["deadline_utc"]) + "); "
                "from enginetailor.models.clef_flash import gate as g; "
                "g.EVIDENCE=Path(" + repr(str(directory / "final")) + "); "
                "g.require_final_authority(); g.faithful(); g.controls()")
            from enginetailor.models.clef_flash.bench import run_child
            run_child([sys.executable, "-c", bootstrap], cwd=checkout,
                log=directory / "final-process.log", timeout_seconds=protocol.remaining_seconds(5400))
        else:
            for role in ("worker", "verifier"):
                os.environ["ENGINETAILOR_REQUEST_ROLE"] = role
                gate.faithful()
        validate_candidate(config, candidate)
        if git(checkout, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("frozen source changed during evaluation")
        result = {"candidate_commit": candidate, "config_sha256": config_sha,
                  "round_id": round_id, "status": "PASS", "final_quality_qualified": final, "deployment_qualified": False,
                  "baseline_commit": config["baseline_commit"],
                  "acceptance_scope": "final" if final else "independent_incremental",
                  "evidence": str(directory)}
        if not final:
            evidence = directory / "requests.evidence"
            files = [evidence / name for name in ("worker.json", "worker.sha256", "verifier.json", "verifier.sha256")]
            result["verified_roles"] = ["worker", "verifier"]
            result["verification_files"] = {str(path.relative_to(directory)): digest(path) for path in files}
        temporary = directory / "receipt.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(directory / "receipt.json")
        return result
    except BaseException as error:
        (directory / "receipt.json").write_text(json.dumps({
            "status": "FAIL", "candidate_commit": candidate, "round_id": round_id,
            "config_sha256": config_sha, "error": str(error),
            "final_quality_qualified": False, "deployment_qualified": False}, indent=2) + "\n")
        raise
    finally:
        if reviewer.poll() is None:
            os.killpg(reviewer.pid, signal.SIGTERM)
            try:
                reviewer.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(reviewer.pid, signal.SIGKILL)
                reviewer.wait(timeout=5)
        review_log.close()


def evaluate(config, candidate, round_id, config_sha, final=False):
    # The canonical shared Metal lock, overridable like every other accelerator
    # entry point so a contract test never queues behind a real measurement lane.
    lock = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock")
    with acquired_locks([lock],
                        deadline=datetime.fromisoformat(config["deadline_utc"]).timestamp()):
        incumbent = current_best(Path(config["evidence_root"]), config["seed_commit"], config_sha)
        bounded = dict(config, baseline_commit=incumbent["best_commit"])
        if final and candidate != incumbent["best_commit"]:
            raise ValueError("final qualification must select the current verified best")
        if not final and candidate == incumbent["best_commit"]:
            raise ValueError("candidate is already the verified best; no repeated model draw")
        deadline = min(datetime.fromisoformat(config["deadline_utc"]),
                       datetime.now(timezone.utc) + timedelta(seconds=5400 if final else 3600))
        bounded["deadline_utc"] = deadline.isoformat()
        try:
            return _evaluate(bounded, candidate, round_id, config_sha, final)
        except BaseException as error:
            directory = Path(config["evidence_root"]).resolve() / round_id
            if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", round_id) and directory.is_dir():
                receipt = directory / "receipt.json"
                if not receipt.exists():
                    with receipt.open("x") as stream:
                        json.dump({"status": "FAIL", "candidate_commit": candidate,
                            "round_id": round_id, "error": str(error),
                            "final_quality_qualified": False, "deployment_qualified": False}, stream)
            raise



def submission_preflight(config, candidate):
    """Exercise Git/index/object and evidence writes without running a model.

    Temporary metadata uses a private alternate index and is removed on exit.
    A linked worktree with unwritable shared metadata fails here, before timing.
    """
    validate_candidate(config, candidate)
    repo = Path(config["repository"]).resolve()
    common = Path(git(repo, "rev-parse", "--git-common-dir"))
    if not common.is_absolute():
        common = repo / common
    git_dir = Path(git(repo, "rev-parse", "--absolute-git-dir"))
    for directory in (common.resolve(), git_dir, common.resolve() / "objects",
                      common.resolve() / "refs" / "heads"):
        with tempfile.TemporaryFile(dir=directory) as probe:
            probe.write(b"EngineTailor preflight")
            probe.flush()
    with tempfile.TemporaryDirectory(prefix="enginetailor-preflight-", dir=git_dir) as temporary:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
        subprocess.run(["git", "-C", str(repo), "read-tree", candidate],
                       env=env, check=True, capture_output=True)
    evidence = Path(config["evidence_root"])
    evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=evidence) as probe:
        probe.write(b"evidence write probe")
        probe.flush()
    gate = repo / "enginetailor/models/clef_flash/explore_gate.py"
    if not gate.is_file():
        raise ValueError("trusted target checkout lacks exploration evaluator")
    return {"status": "PASS", "candidate": candidate, "model_requests": 0,
            "checked": ["candidate_scope", "git_metadata_writes", "isolated_index", "evidence_writes", "gate_entry"],
            "not_checked": ["reviewer_authentication", "model_execution", "Metal_access"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("action", choices=("best", "preflight", "submit", "final_qualification"))
    parser.add_argument("--candidate")
    parser.add_argument("--round")
    args = parser.parse_args()
    config = load_config(args.config, args.config_sha256, preflight=args.action in {"best", "preflight"})
    if args.action == "best":
        print(json.dumps(current_best(Path(config["evidence_root"]), config["seed_commit"], args.config_sha256)))
        return
    if not args.candidate or not args.round:
        parser.error("candidate and round are required for evaluation")
    validate_candidate(config, args.candidate)
    if args.action == "preflight":
        print(json.dumps(submission_preflight(config, args.candidate)))
    else:
        print(json.dumps(evaluate(config, args.candidate, args.round, args.config_sha256,
                                  final=args.action == "final_qualification")))


if __name__ == "__main__":
    main()
