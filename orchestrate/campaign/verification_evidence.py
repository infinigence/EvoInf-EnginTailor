"""Durable controller-owned raw output and bindings for independent verification."""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import uuid
from pathlib import PurePosixPath


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def text_agent_inputs(repo: Path, contract: dict) -> list[Path]:
    """Bind frozen outputs, versioned proof and compact transport JSON, never KV blobs."""
    repo = repo.resolve(strict=True)
    pins = contract["acceptance"]["text_agent"]
    def contained(raw):
        relative = PurePosixPath(raw)
        path = repo / relative
        if (relative.is_absolute() or ".." in relative.parts or str(relative) != raw
                or path.resolve(strict=True) != path or not path.is_relative_to(repo)):
            raise ValueError("text-agent evidence escaped the exact controller checkout")
        return path
    def collection(raw):
        directory = contained(raw)
        for path in directory.rglob("*"):
            contained(str(path.relative_to(repo)))
            if path.is_file() and path.suffix == ".json":
                if path.stat().st_size > 8 * 1024**2:
                    raise ValueError("unbounded text-agent evidence JSON")
                result.append(path)
    manifest = contained(pins["manifest"]["path"])
    result = [manifest, contained(str(manifest.parent.relative_to(repo) / "requests.jsonl")),
              contained(str(manifest.parent.relative_to(repo) / "answer-key.json"))]
    for name in ("reference", "numerical"):
        collection(pins[name]["path"])
    if "oracle_review" in pins:
        review_path = contained(pins["oracle_review"]["path"])
        result.append(review_path)
        review = json.loads(review_path.read_text())
        if review.get("schema") == "enginetailor.text_agent_oracle_review.v2":
            from enginetailor.models.mlx.gate_agent_text import oracle_evidence_path
            prior = oracle_evidence_path(review["chunked_review"], control_root=repo, review=True)
            result.append(prior)
            for descriptor in review["lifetime_proof"].values():
                path = oracle_evidence_path(descriptor, control_root=repo)
                collection(str(path.relative_to(repo)))
            if set(review["lifetime_proof"]) != {"reference", "free", "teacher"}:
                raise ValueError("unknown oracle lifetime proof coverage")
            review = json.loads(prior.read_text())
        if review.get("schema") != "enginetailor.text_agent_oracle_review.v1":
            raise ValueError("unknown text-agent oracle review version")
        for name in ("full_reference", "chunked_teacher"):
            collection(review[name]["path"])
    return sorted(set(result))


def validate_record(repo: Path, record: dict, task: dict, candidate: str) -> None:
    """Recheck receipt, raw logs, tools, runtime and frozen inputs at merge."""
    def path_under(root: Path, raw: str) -> Path:
        relative = PurePosixPath(raw)
        if relative.is_absolute() or str(relative) != raw or ".." in relative.parts:
            raise ValueError("noncanonical verification binding path")
        path = root / relative
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("verification binding must be a real contained regular file")
        return path

    receipt = path_under(repo, record["path"])
    if repo / "campaigns" not in receipt.parents or record.get("green") is not True or sha(receipt) != record["sha256"]:
        raise ValueError("independent verification receipt binding mismatch")
    data = json.loads(receipt.read_text())
    if (data.get("kind") != "independent_verification" or data.get("status") != "complete"
            or data.get("green") is not True or data.get("source_tools_unchanged") is not True
            or data.get("candidate_commit") != candidate or data.get("base_commit") != task["base_commit"]
            or data.get("task_material") != task.get("task_material")):
        raise ValueError("independent verification receipt does not qualify this exact task")
    if {r["path"] for r in data["raw_output"]} != {"stdout.log", "stderr.log"} or len(data["raw_output"]) != 2:
        raise ValueError("independent verification receipt lacks exact raw streams")
    # Controller tools are identified by the commit that ran them; a later fix
    # on main must not invalidate an already verified task.
    for key, root in (("raw_output", receipt.parent),
                      ("source_after", Path(task["worktree"])), ("inputs_after", Path("/"))):
        seen = set()
        for binding in data[key]:
            if binding["path"] in seen:
                raise ValueError("duplicate verification file binding")
            seen.add(binding["path"])
            p = path_under(root, binding["path"])
            if p.stat().st_size != binding["size_bytes"] or sha(p) != binding["sha256"]:
                raise ValueError(f"independent verification bound file changed: {p}")
    for prefix in ("tools", "source", "inputs"):
        if data[prefix + "_before"] != data[prefix + "_after"]:
            raise ValueError("independent verification before/after bindings differ")


class Capture:
    def __init__(self, repo: Path, root: Path, slug: str, task: dict, candidate: str, pinned_env: dict):
        repo = repo.resolve()
        if root.is_symlink() or root.resolve() != root or repo / "campaigns" not in root.parents:
            raise ValueError("verification evidence must be in the canonical controller campaign tree")
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.directory = root / (stamp + "-" + uuid.uuid4().hex[:8])
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stdout = self.directory / "stdout.log"
        self.stderr = self.directory / "stderr.log"
        self.stdout.touch(exist_ok=False)
        self.stderr.touch(exist_ok=False)
        self.repo = repo
        self.task = task
        self.worktree = Path(task["worktree"])
        self.tools = sorted({*repo.joinpath("orchestrate").rglob("*.py"),
                             *repo.joinpath("orchestrate").rglob("*.sh")})
        # The family judges/reference/adapters are trusted main files. Runtime
        # source is separately bound from the candidate's complete model family.
        families = {Path(p).parts[2] for p in task.get("source_change_paths", [])
                    if len(Path(p).parts) >= 4 and Path(p).parts[:2] == ("enginetailor", "models")}
        from orchestrate.verify_config import resolve
        from orchestrate.gate_registry import capability
        selected_gate = resolve(self.worktree)["gate_module"]
        capability(selected_gate)  # Only a registered authority supplies scope.
        parts = selected_gate.split(".")
        if len(parts) == 4 and parts[:2] == ["enginetailor", "models"]:
            families.add(parts[2])
        for family in families:
            self.tools.extend(sorted(repo.joinpath("enginetailor/models", family).glob("*.py")))
        self.sources = sorted({p for family in families for p in
                               self.worktree.joinpath("enginetailor/models", family).glob("*.py")}
                              | {self.worktree / p for p in task.get("source_change_paths", [])
                                 if (self.worktree / p).is_file()})
        inputs = []
        suite = pinned_env.get("ENGINETAILOR_SEMANTIC_SUITE")
        if suite:
            inputs.append(Path(suite))
        reference = pinned_env.get("ENGINETAILOR_SEMANTIC_REFERENCE")
        if reference:
            inputs.extend(sorted(Path(reference).glob("*.json")))
        if selected_gate == "enginetailor.models.mlx.gate_agent_text":
            contract = json.loads((self.worktree / ".task-contract.json").read_text())
            inputs.extend(text_agent_inputs(repo, contract))
            suite_root = repo / "targets/text-agent-eval-v1"
            self.tools.append(suite_root / "suite.py")
            inputs.extend(suite_root.glob("*.json"))
        self.inputs = sorted(set(inputs))
        self.data = {"schema_version": 1, "kind": "independent_verification",
                     "slug": slug, "candidate_commit": candidate,
                     "base_commit": task["base_commit"], "started_utc": utc(),
                     "deadline_unix": task.get("verification_deadline_unix"),
                     "argv": ["bash", str(repo / "orchestrate/verify.sh"), slug],
                     "controller_commit": subprocess.check_output(
                         ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
                     "task_material": task.get("task_material"),
                     "effective_verify_env": dict(pinned_env),
                     "accelerator_lock": task.get("accelerator_lock"),
                     "leased_gpus": task.get("gpus", [task.get("gpu")]),
                     "tools_before": self.bind(self.tools, repo),
                     "source_before": self.bind(self.sources, self.worktree),
                     "selected_gate": selected_gate,
                     "inputs_before": self.bind(self.inputs, Path("/")),
                     "status": "running", "green": False}
        self.write()

    @staticmethod
    def bind(paths: list[Path], root: Path) -> list[dict]:
        records = []
        for p in paths:
            entry = {"path": str(p.relative_to(root))}
            try:
                if not p.is_file() or p.is_symlink():
                    raise ValueError("missing or nonregular bound file")
                entry.update(sha256=sha(p), size_bytes=p.stat().st_size)
            except (OSError, ValueError) as exc:
                entry["error"] = str(exc)
            records.append(entry)
        return records

    def write(self):
        temporary = self.directory / ".receipt.tmp"
        temporary.write_text(json.dumps(self.data, indent=2) + "\n")
        temporary.replace(self.directory / "receipt.json")

    def persist(self, result):
        # Local bounded verification streams directly to these files. Broker
        # and legacy returned-output paths still retain their complete output.
        if not self.stdout.stat().st_size:
            self.stdout.write_text(result.stdout or "")
        if not self.stderr.stat().st_size:
            self.stderr.write_text(result.stderr or "")
        self.data["returncode"] = result.returncode

    def finish(self, green: bool, reason: str) -> dict:
        self.data.update(status="complete", ended_utc=utc(), green=green, reason=reason,
                         tools_after=self.bind(self.tools, self.repo),
                         source_after=self.bind(self.sources, self.worktree),
                         inputs_after=self.bind(self.inputs, Path("/")),
                         raw_output=self.bind([self.stdout, self.stderr], self.directory))
        unchanged = (self.data["tools_before"] == self.data["tools_after"]
                     and self.data["source_before"] == self.data["source_after"]
                     and self.data["inputs_before"] == self.data["inputs_after"]
                     and all("error" not in r for key in ("tools_before", "tools_after", "source_before", "source_after", "inputs_before", "inputs_after", "raw_output") for r in self.data[key]))
        self.data["source_tools_unchanged"] = unchanged
        self.data["green"] = green and unchanged
        self.write()
        path = self.directory / "receipt.json"
        return {"path": str(path.relative_to(self.repo)), "sha256": sha(path),
                "green": self.data["green"]}
