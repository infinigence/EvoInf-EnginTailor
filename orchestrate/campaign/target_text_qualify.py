"""Collect and seal one public text-agent qualification; resume only its review."""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from orchestrate.acceptance_runner import _run_captured
from orchestrate.target_agent_text_consumer import file_digest, write_exclusive
from orchestrate.target_agent_text import REVIEW_SCHEMA
from . import state, target_text_corpus as corpus
from .target_publish import PublishError, _git
from .target_qualify import _register_receipt, _target_manifest_sha256

SCHEMA = "enginetailor.public_text_agent_qualification.v1"
IMPLEMENTATION_PATHS = {
    "orchestrate/target_agent_text.py", "orchestrate/target_agent_text_consumer.py",
    "orchestrate/target_agent_text_protocol.py", "orchestrate/campaign/target_text_corpus.py",
    "orchestrate/campaign/target_text_qualify.py", "orchestrate/campaign/text_existing_source.py",
    "orchestrate/campaign/target_publish.py", "orchestrate/campaign/target_qualify.py",
    "orchestrate/campaign/existing_source.py", "orchestrate/campaign/search_finalize.py",
}
PROTECTED_PATHS = {
    "enginetailor/__init__.py", "enginetailor/models/__init__.py", "enginetailor/models/mlx/__init__.py",
    "enginetailor/models/mlx/contracts.py", "enginetailor/models/mlx/snapshot.py",
    "enginetailor/models/mlx/m4/__init__.py", "enginetailor/models/mlx/m4/engine.py",
    "enginetailor/models/mlx/m4/runtime.py", "enginetailor/models/mlx/m4/kernels.py",
    "enginetailor/models/mlx/m4/prefill_schedule.py", "enginetailor/models/mlx/m4/support.py",
    "enginetailor/models/mlx/m4/reference.py", "enginetailor/checkpoint.py", "enginetailor/kv_cache.py",
    "enginetailor/models/mlx/agent_text_eval.py", "enginetailor/models/mlx/agent_text_oracle_lifetime.py",
    "enginetailor/models/mlx/agent_text_protocol.py", "enginetailor/models/mlx/gate_agent_text.py",
    "enginetailor/models/mlx/gate_semantic_agent_text.py", "targets/text-agent-eval-v1/suite.py",
    "orchestrate/__init__.py", "orchestrate/lock_run.py", "orchestrate/target_entry.py",
    "orchestrate/acceptance_runner.py", "orchestrate/gate_registry.py", "orchestrate/verify.sh",
    "environments/requirements-mac.lock", "LICENSE", "NOTICE",
}


def require_audit(repo, spec):
    from .existing_source import committed
    descriptor = spec.get("text_agent_audit", {})
    expected = corpus.PREFIX + "/preparation/ROOT-TEXT-DELIVERY-IMPLEMENTATION-REVIEW.json"
    if set(descriptor) != {"path", "sha256"} or descriptor["path"] != expected:
        raise PublishError("public use requires the root implementation audit")
    review = json.loads(committed(repo, descriptor["path"], descriptor["sha256"]))
    validation = review.get("validation", {})
    if (review.get("schema") != "enginetailor.text_delivery_implementation_review.v1"
            or review.get("decision") != "approved_for_public_qualification"
            or not review.get("reviewer", "").strip()
            or validation.get("path") != corpus.PREFIX + "/preparation/TEXT-DELIVERY-VALIDATION.json"):
        raise PublishError("root review has not admitted this implementation for public use")
    record = json.loads(committed(repo, validation["path"], validation["sha256"]))
    if (record.get("status") != "PASS"
            or set(record.get("implementation_sha256", {})) != IMPLEMENTATION_PATHS
            or set(record.get("unchanged_protected_sha256", {})) != PROTECTED_PATHS
            or review.get("implementation_sha256") != record["implementation_sha256"]):
        raise PublishError("root audit does not bind the complete passing implementation")
    for path, sha in record["implementation_sha256"].items():
        committed(repo, path, sha)
    for path, sha in record["unchanged_protected_sha256"].items():
        committed(repo, path, sha)
    return descriptor


def sealed_artifacts(folder):
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or path.resolve() != path.absolute():
            raise PublishError("public evidence contains a symlink")
        if path.is_file() and path != folder / "receipt.json":
            result[path.relative_to(folder).as_posix()] = file_digest(path)
    return result


def check_seal(path, receipt, campaign, spec, commit, repo):
    folder = state.campaign_dir(campaign.name) / "delivery-qualification"
    path = Path(path).absolute()
    if (path.resolve(strict=True) != path or not path.is_relative_to(folder.resolve())
            or path.name != "receipt.json" or receipt.get("schema") != SCHEMA
            or receipt.get("status") != "review_required" or receipt.get("target_commit") != commit
            or receipt.get("source_commit") != spec["source_commit"]
            or receipt.get("delivery_source_commit") != spec["delivery_source_commit"]
            or receipt.get("qualifier_sha256") != file_digest(Path(__file__))
            or receipt.get("corpus_validator_sha256") != file_digest(Path(corpus.__file__))
            or receipt.get("artifacts") != sealed_artifacts(path.parent)
            or campaign.promotion.get("pending_hardware_review") != {
                "receipt": path.relative_to(repo.resolve()).as_posix(),
                "receipt_sha256": file_digest(path), "target_commit": commit}):
        raise PublishError("staged public text collection is stale, changed or not controller-owned")
    required = {"verify-source-before", "check", "infer", "gate", "control", "bench", "verify-source-after"}
    if (set(receipt["commands"]) != required
            or any(r.get("returncode") != 0 for r in receipt["commands"].values())):
        raise PublishError("sealed public evidence contains failed or missing commands")


def qualify(campaign, *, repo, spec, commit, snapshot, timeout, end, review_path=None,
            resume_receipt=None, auxiliary_snapshot=None, benchmark_review_path=None):
    """Caller holds the campaign lock and has checked the published target ref."""
    from .text_existing_source import owner_window
    owner_window(repo, campaign)
    require_audit(repo, spec)
    if auxiliary_snapshot is not None or benchmark_review_path is not None:
        raise PublishError("text-agent has one selected mode and one complete semantic review")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise PublishError("public command timeout must be finite and positive")
    hard_end = campaign.wall_window()[1]
    if end is not None and end > hard_end:
        raise PublishError("public qualification cannot extend the original campaign clock")
    end = min(end, hard_end) if end else hard_end
    if resume_receipt:
        previous_path = Path(resume_receipt).absolute()
        previous = json.loads(previous_path.read_text())
        check_seal(previous_path, previous, campaign, spec, commit, repo)
        end = min(end, dt.datetime.fromisoformat(previous["deadline_utc"]))
    def remaining():
        return (end - dt.datetime.now(dt.timezone.utc)).total_seconds()
    if remaining() <= 15:
        raise PublishError("public qualification lacks command and cleanup reserve")
    native = corpus.native_corpus(repo, spec)
    manifest_sha = _target_manifest_sha256(repo, commit, spec)
    root = state.campaign_dir(campaign.name) / "delivery-qualification"
    if resume_receipt:
        if not review_path:
            raise PublishError("review-only resume requires the complete recorded review")
        evidence = corpus.validate_evidence(previous_path.parent, spec, commit, manifest_sha, native)
        review = json.loads(Path(review_path).read_text())
        destination = root / (commit[:12] + "-review-" + str(time.time_ns()))
        destination.mkdir(parents=True, exist_ok=False)
        write_exclusive(destination / "submitted-review.json", review)
        result = {**previous, "status": "failed", "created_at": state.utcnow(),
                  "sealed_collection": {"path": previous_path.relative_to(repo).as_posix(),
                                        "sha256": file_digest(previous_path)},
                  "commands": {}, "artifacts": {}}
        try:
            accepted = corpus.review_answers(evidence, review)
            write_exclusive(destination / "review-result.json", accepted)
            if remaining() <= 0 or _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                raise PublishError("public review exceeded its original deadline or target changed")
            result["status"] = "PASS"
        except BaseException as exc:
            result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
            campaign.promotion.pop("pending_hardware_review", None)
            state.save(campaign)
            raise
        finally:
            result["finished_at"] = state.utcnow()
            result["artifacts"] = sealed_artifacts(destination)
            write_exclusive(destination / "receipt.json", result)
        return _register_receipt(campaign, repo, spec, commit, destination / "receipt.json", result)
    if review_path is not None:
        raise PublishError("collect and seal fresh public evidence before writing its review")
    for path in [*root.glob("*/receipt.json"), *root.glob("*/admission.json")]:
        old = json.loads(path.read_text())
        if old.get("schema") == SCHEMA and old.get("target_commit") == commit:
            raise PublishError("this public commit already has an attempt; use its sealed review, never redraw")
    output = root / (commit[:12] + "-" + str(time.time_ns()))
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": SCHEMA, "qualification_review_schema": REVIEW_SCHEMA, "status": "failed",
        "target_commit": commit, "source_commit": spec["source_commit"],
        "delivery_source_commit": spec["delivery_source_commit"], "target_branch": campaign.target_branch,
        "created_at": state.utcnow(), "deadline_utc": end.isoformat(),
        "qualifier_sha256": file_digest(Path(__file__)), "corpus_validator_sha256": file_digest(Path(corpus.__file__)),
        "manifest_sha256": manifest_sha, "reference_receipt_sha256": corpus.PINS["reference"]["sha256"],
        "commands": {}, "artifacts": {}}
    # A durable admission occupies the attempt even if the parent crashes.
    write_exclusive(output / "admission.json", {**receipt, "status": "started"})
    try:
        write_exclusive(output / "questions.json", native["bundle"])
        with tempfile.TemporaryDirectory(prefix="enginetailor-text-public-") as temporary:
            checkout = Path(temporary) / "target"
            if _git(repo, "worktree", "add", "--detach", str(checkout), commit).returncode:
                raise PublishError("cannot create exact public qualification checkout")
            try:
                def run(action, extra=(), label=None):
                    command_timeout = min(timeout, remaining() - 15)
                    if command_timeout <= 0:
                        raise PublishError("public command lacks cleanup reserve")
                    argv = [sys.executable, "run.py", action, "--snapshot", str(snapshot), *map(str, extra)]
                    name = label or action
                    env = dict(os.environ, ENGINETAILOR_TARGET_EVIDENCE_DIR=str(output / "benchmark"),
                        ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC=str(time.monotonic() + command_timeout))
                    # The public -m entry must resolve from this exact checkout.
                    env.pop("PYTHONSAFEPATH", None)
                    receipt["commands"][name] = {"argv": argv, "started_at": state.utcnow(),
                        "effective_timeout_seconds": command_timeout, "returncode": None}
                    with (output / (name + ".log")).open("x") as log, contextlib.redirect_stdout(log):
                        code, text = _run_captured(argv, cwd=checkout, environment=env,
                                                   timeout_seconds=command_timeout)
                    receipt["commands"][name].update(returncode=code, finished_at=state.utcnow())
                    if code:
                        raise PublishError("public " + name + " failed; raw attempt retained")
                    if action in spec["delivery"]["validators"]:
                        prefix = spec["delivery"]["validators"][action]
                        if len([line for line in text.splitlines() if line.startswith(prefix)]) != 1:
                            raise PublishError("public action lacks exactly one success record: " + action)
                run("verify-source", label="verify-source-before")
                run("check")
                run("infer", ("--questions", output / "questions.json", "--output", output / "answers.json"))
                for action in ("gate", "control", "bench"):
                    run(action)
                run("verify-source", label="verify-source-after")
                if (_git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode
                        or _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit):
                    raise PublishError("public source or branch changed during collection")
            finally:
                removed = _git(repo, "worktree", "remove", "--force", str(checkout))
                if removed.returncode:
                    raise PublishError("public checkout cleanup failed")
        evidence = corpus.validate_evidence(output, spec, commit, manifest_sha, native)
        write_exclusive(output / "full-answer-review-required.json", evidence)
        if remaining() <= 0:
            raise PublishError("public collection exceeded its original deadline")
        receipt.update(status="review_required", awaiting="public-text-agent")
    except BaseException as exc:
        receipt["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        receipt["finished_at"] = state.utcnow()
        receipt["artifacts"] = sealed_artifacts(output)
        write_exclusive(output / "receipt.json", receipt)
        if receipt["status"] == "review_required":
            campaign.promotion["pending_hardware_review"] = {
                "receipt": (output / "receipt.json").relative_to(repo.resolve()).as_posix(),
                "receipt_sha256": file_digest(output / "receipt.json"), "target_commit": commit}
            state.save(campaign)
    return {"status": "review_required", "receipt": str(output / "receipt.json"),
            "instruction": "Read all212 full pairs and resume only the sealed receipt with --semantic-review."}
