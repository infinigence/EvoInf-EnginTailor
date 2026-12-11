"""Live census of the registered Clef gate's prerequisites (zero-device).

Why this exists
---------------
Round 67 (#389) found that the registered Clef gate had been reported as blocked
by one thing: ``protocol_contract.DATA_ROOT`` (the m4 campaign root) is absent.
That is true, but it is not the whole answer.  A gate prerequisite list written
by hand goes stale the moment a root is restored or a deadline moves.  This tool
therefore reads the same frozen inputs the registered modules read, evaluates
each one against this host now, and emits one JSON row per
``(subgate, requirement)`` with ``{gate, requires, present, blocked}``.

It is a census, not an acceptance decision.  It does not load a model, import
MLX, take the Metal lock, write run evidence or run a gate.  It only reads
repository files, the frozen data root, the compiled task contract, git state
and the running interpreter's package metadata.

Subgates
--------
The five named subgates are the ones in the issue: ``qualify``,
``gate.faithful``, ``controls``, ``explore_gate`` and ``bench.paired``.
``qualify.images`` is reported separately because the image corpus has its own
root; a missing image corpus does not block the default text qualification.

What ``present`` means
----------------------
``present`` is true only when this process can verify the requirement from the
live host.  A requirement whose manifest is itself missing is ``false`` even
when a plausible file exists: the gate would reject it, so the census does not
call it present.  ``detail`` says what was actually checked.

Executor paths
--------------
The direct module entry points are the ones the five subgates name.  The
repository also carries a trusted HMZ adapter (``orchestrate/hmz_clef_judge.py``)
that writes the final contract, sets the verifier role and overrides
``protocol_contract.DEADLINE`` from its own trusted configuration.  The report
keeps those facts in ``executor`` so a direct-path blocker is not mistaken for a
blocker on the intended executor path, and vice versa.

Usage
-----
::

    python -m enginetailor.tools.gate_blockers
    python -m enginetailor.tools.gate_blockers --json runs/<slug>/gate-blockers.json
    python -m enginetailor.tools.gate_blockers --hash-snapshot
    python -m enginetailor.tools.gate_blockers --hmz-config /path/to/config.json
    python -m enginetailor.tools.gate_blockers --chip m4 --data-root /path/to/data

Exit codes: 0 when every reported subgate is unblocked, 1 when at least one is
blocked (the census is still written in full), 2 for usage errors.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Mapping

from enginetailor.models.clef_flash.contract import REFERENCE_SHA256, read_json, sha256
from enginetailor.models.clef_flash.loader import VERSIONS
from enginetailor.models.clef_flash.snapshot_contract import ASSETS

SCHEMA = "enginetailor.gate_blockers.v1"
COLLECTOR_MIN_DISK_GIB = 4.0
GATES = ("qualify", "gate.faithful", "controls", "explore_gate", "bench.paired", "qualify.images")
THE_FIVE = GATES[:5]

# Which requirements each subgate actually dereferences.  The sets are kept
# explicit (rather than "all checks for every gate") so a report cannot claim a
# snapshot hash blocks `controls`, which never loads the model.
CHECKS: Mapping[str, tuple[str, ...]] = {
    "qualify": (
        "data_root", "bindings", "original_corpus", "evaluation_suite",
        "environment_manifest", "snapshot_inventory", "pinned_interpreter",
        "package_payloads", "hardware_identity", "snapshot_weights",
        "runtime_versions", "reference_implementation", "source_clean", "disk_free",
    ),
    "gate.faithful": (
        "data_root", "bindings", "original_corpus", "evaluation_suite",
        "environment_manifest", "snapshot_inventory", "pinned_interpreter",
        "package_payloads", "hardware_identity", "snapshot_weights",
        "runtime_versions", "reference_implementation", "source_clean", "disk_free",
        "deadline", "contract", "task_base", "final_authority", "timing_suite",
        "aa_calibration", "semantic_review",
    ),
    "controls": (
        "data_root", "bindings", "original_corpus", "evaluation_suite",
        "contract", "final_authority", "faithful_receipt", "source_clean",
    ),
    "explore_gate": (
        "data_root", "bindings", "original_corpus", "evaluation_suite",
        "environment_manifest", "snapshot_inventory", "pinned_interpreter",
        "package_payloads", "hardware_identity", "snapshot_weights",
        "runtime_versions", "reference_implementation", "source_clean", "disk_free",
        "deadline", "contract", "task_base", "timing_suite", "aa_calibration",
        "performance_amendment", "request_protocol", "request_ledger",
    ),
    "bench.paired": (
        "data_root", "bindings", "original_corpus", "evaluation_suite",
        "environment_manifest", "snapshot_inventory", "pinned_interpreter",
        "package_payloads", "hardware_identity", "snapshot_weights",
        "runtime_versions", "reference_implementation", "source_clean", "disk_free",
        "deadline", "task_base", "timing_suite", "aa_calibration",
    ),
    "qualify.images": (
        "data_root", "bindings", "original_corpus", "evaluation_suite",
        "environment_manifest", "snapshot_inventory", "pinned_interpreter",
        "package_payloads", "hardware_identity", "snapshot_weights",
        "runtime_versions", "reference_implementation", "source_clean", "disk_free",
        "vision_corpus",
    ),
}

# id -> (requirement text, whether #300/#301's DATA_ROOT-only record covered it,
#        phase in the gate, smallest remedy)
SPECS: Mapping[str, tuple[str, bool, str, str]] = {
    "data_root": (
        "DATA_ROOT directory exists and is readable", False, "pre_run",
        "restore or point ENGINETAILOR_CLEF_DATA_ROOT at a valid data root",
    ),
    "bindings": (
        "every hash-bound evidence file resolves under DATA_ROOT and matches its bound SHA-256",
        False, "pre_run", "restore the 11 campaign files and provide the 16 target files under DATA_ROOT",
    ),
    "original_corpus": (
        "the frozen stock corpus (original/manifest.json + outputs.jsonl) is complete and bound to STOCK_COMMIT",
        False, "pre_run", "restore or re-freeze the 542-request stock corpus",
    ),
    "evaluation_suite": (
        "the target evaluation suite decodes to the frozen 542-request / 2386-question corpus",
        False, "pre_run", "expose targets/<target>/evaluation under DATA_ROOT",
    ),
    "environment_manifest": (
        "bootstrap/environment.json exists and matches its bound SHA-256",
        False, "pre_run", "restore or re-pin the environment manifest",
    ),
    "snapshot_inventory": (
        "bootstrap/snapshot-inventory.json exists and matches its bound SHA-256",
        False, "pre_run", "restore or re-generate the snapshot inventory",
    ),
    "pinned_interpreter": (
        "the running interpreter is the manifest's pinned root and executable",
        False, "pre_run", "run the gate under the pinned interpreter",
    ),
    "package_payloads": (
        "every installed package payload matches the manifest's file hashes",
        False, "pre_run", "restore the pinned environment",
    ),
    "hardware_identity": (
        "the sysctl hardware identity matches the manifest",
        False, "pre_run", "run on the manifest's qualified hardware",
    ),
    "snapshot_weights": (
        "the local snapshot carries every pinned asset at its pinned size",
        False, "pre_run", "restore the pinned snapshot",
    ),
    "runtime_versions": (
        "mlx / mlx-lm / mlx-vlm are exactly the versions loader.py requires",
        True, "pre_run", "run under the lane venv (or re-pin the versions)",
    ),
    "reference_implementation": (
        "reference.py and the snapshot's clef_mlx.py match REFERENCE_SHA256",
        False, "pre_run", "restore the protected reference implementation",
    ),
    "source_clean": (
        "the source tree is clean and has no untracked runtime or gate source",
        True, "pre_run", "commit or remove the runtime/gate changes",
    ),
    "disk_free": (
        "at least 4 GiB is free for collection", True, "pre_run", "free disk space",
    ),
    "deadline": (
        "an owner-approved campaign deadline is configured and has not passed", True,
        "pre_run", "set the selected protocol's DEADLINE (owner-reviewed) or use the trusted HMZ executor",
    ),
    "contract": (
        "TASK.md + .task-contract.json form a verified compiled contract",
        True, "pre_run", "dispatch the final-best task; the HMZ adapter can prepare the contract",
    ),
    "task_base": (
        ".task-base names an existing full baseline commit",
        True, "pre_run", "write the immutable baseline commit; the HMZ adapter writes it",
    ),
    "final_authority": (
        "final-best/verifier authority: v2 final_best scope, verifier role, no ledger, best_candidate_commit == HEAD, engine source not the prohibited stock build",
        True, "pre_run", "run the final gate through the trusted HMZ adapter",
    ),
    "timing_suite": (
        "bootstrap/timing-suite.json matches TIMING_SHA256 and the eight-case selection",
        False, "pre_run", "restore the timing suite",
    ),
    "aa_calibration": (
        "bootstrap/aa-calibration.json provides the frozen A/A noise floor",
        False, "pre_run", "restore the A/A calibration",
    ),
    "performance_amendment": (
        "PERFORMANCE-SHARE-v3.md matches the owner-approved hash",
        False, "pre_run", "restore the performance amendment",
    ),
    "request_protocol": (
        "the compiled contract carries the v2 exploration protocol and its amendment binding",
        True, "pre_run", "dispatch the exploration task; the trusted controller supplies this",
    ),
    "request_ledger": (
        "a canonical, unspent round ledger is supplied by the trusted controller",
        True, "pre_run", "allocate the round ledger through the trusted controller",
    ),
    "semantic_review": (
        "a hash-bound semantic review of the 542 cases / 2386 questions exists",
        True, "during_run", "produce the review after collection; the gate waits 600 s for it",
    ),
    "faithful_receipt": (
        "a faithful receipt for this source and original corpus exists",
        True, "dependency", "run gate.faithful first",
    ),
    "vision_corpus": (
        "the vision root carries requests, images and pinned stock outputs (only --images)",
        True, "pre_run", "restore or rebuild the m4 vision corpus",
    ),
}


@dataclass(frozen=True)
class ProtocolView:
    chip: str
    campaign: str
    campaign_path: str
    execution_campaign_path: str
    target: str
    target_path: str
    stock_commit: str
    data_root: Path
    snapshot: Path
    bindings: Mapping[str, str]
    deadline: datetime | None


def load_protocol(
    *, chip: str | None = None, data_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> ProtocolView:
    """The live protocol selection, mirroring ``protocol_contract``'s own overrides."""
    from enginetailor.models.clef_flash import protocol_contract as protocol

    env = os.environ if environ is None else environ
    selected = chip or protocol.CHIP
    if selected not in protocol.PROTOCOLS:
        raise ValueError(f"unknown Clef chip {selected!r}; known: {sorted(protocol.PROTOCOLS)}")
    profile = protocol.PROTOCOLS[selected]
    deadline_value = profile.get("DEADLINE")
    deadline = datetime.fromisoformat(deadline_value) if deadline_value else None
    root = Path(
        data_root or env.get("ENGINETAILOR_CLEF_DATA_ROOT") or profile["DATA_ROOT"]
    ).expanduser().resolve()
    snapshot = Path(
        env.get("ENGINETAILOR_MODEL_DIR") or profile["SNAPSHOT"]
    ).expanduser().resolve()
    return ProtocolView(
        chip=selected,
        campaign=profile["CAMPAIGN"],
        campaign_path=f"campaigns/{profile['CAMPAIGN']}",
        execution_campaign_path=protocol.EXECUTION_CAMPAIGN_PATH,
        target=protocol.TARGET,
        target_path=f"targets/{protocol.TARGET}",
        stock_commit=profile["STOCK_COMMIT"],
        data_root=root,
        snapshot=snapshot,
        bindings=dict(profile["BINDINGS"]),
        deadline=deadline,
    )


def _git(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _source_state(repo: Path) -> dict[str, Any]:
    if not (repo / ".git").exists():
        return {"head": None, "clean": False, "detail": f"{repo} is not a git checkout"}
    head = _git(repo, "rev-parse", "HEAD")
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard", "--", "enginetailor", "orchestrate")
    if head is None or dirty is None or untracked is None:
        return {"head": head, "clean": False, "detail": "git query failed"}
    clean = not dirty and not untracked
    if clean:
        detail = f"clean at {head[:12]}"
    else:
        parts = []
        if dirty:
            parts.append("modified: " + ", ".join(dirty.splitlines()[:3]))
        if untracked:
            parts.append("untracked runtime/gate: " + ", ".join(untracked.splitlines()[:3]))
        detail = "; ".join(parts)
    return {"head": head, "clean": clean, "detail": detail, "dirty": dirty, "untracked": untracked}


def _hardware_identity() -> dict[str, Any]:
    try:
        raw = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.physicalcpu"],
            text=True, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"raw": None, "detail": "sysctl hardware identity unavailable"}
    parts = raw.splitlines()
    return {
        "raw": raw,
        "brand": parts[0] if parts else None,
        "memsize": parts[1] if len(parts) > 1 else None,
        "physicalcpu": parts[2] if len(parts) > 2 else None,
        "detail": " / ".join(parts),
    }


def _runtime_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in VERSIONS:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _contract_state(repo: Path) -> tuple[dict[str, Any] | None, str | None]:
    task, compiled = repo / "TASK.md", repo / ".task-contract.json"
    if not task.is_file() or not compiled.is_file():
        missing = [name for name, path in (("TASK.md", task), (".task-contract.json", compiled)) if not path.is_file()]
        return None, "missing " + ", ".join(missing)
    try:
        from orchestrate.task_contract import verify_compiled_contract

        return verify_compiled_contract(task, compiled, repo_root=repo), None
    except Exception as error:  # noqa: BLE001 - the census reports the verifier's own words
        return None, f"{type(error).__name__}: {error}"


def _prohibited_engine(repo: Path) -> dict[str, Any]:
    """The digest literal gate.py refuses, read from gate.py instead of copied here."""
    gate_path = repo / "enginetailor/models/clef_flash/gate.py"
    engine_path = repo / "enginetailor/models/clef_flash/engine.py"
    digests: list[str] = []
    try:
        tree = ast.parse(gate_path.read_text())
        digests = sorted({
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and re.fullmatch(r"[0-9a-f]{64}", node.value)
        })
    except (OSError, SyntaxError):
        pass
    engine_sha = sha256(engine_path) if engine_path.is_file() else None
    prohibited = engine_sha in digests if engine_sha is not None else False
    return {"prohibited_digests": digests, "engine_sha256": engine_sha, "prohibited": prohibited}


def _reason(failures: Iterable[str]) -> str:
    return "; ".join(failures)


class Census:
    """Evaluate the registered gate's live prerequisites once."""

    def __init__(
        self, repo: Path, protocol: ProtocolView, *, environ: Mapping[str, str] | None = None,
        now: datetime | None = None, hash_snapshot: bool = False,
        hmz_config: Path | None = None,
    ) -> None:
        self.repo = repo.resolve()
        self.protocol = protocol
        self.environ = dict(os.environ if environ is None else environ)
        self.now = now or datetime.now(timezone.utc)
        if self.now.tzinfo is None:
            self.now = self.now.replace(tzinfo=timezone.utc)
        self.hash_snapshot = hash_snapshot
        self.hmz_config = hmz_config
        self.checks: list[dict[str, Any]] = []
        self.binding_rows: list[dict[str, Any]] = []

    # ---- shared facts -------------------------------------------------
    @cached_property
    def source_state(self) -> dict[str, Any]:
        return _source_state(self.repo)

    @cached_property
    def contract_state(self) -> tuple[dict[str, Any] | None, str | None]:
        return _contract_state(self.repo)

    @cached_property
    def fact_data_root(self) -> dict[str, Any]:
        present = self.protocol.data_root.is_dir()
        return {
            "present": present,
            "detail": f"{self.protocol.data_root} " + ("exists" if present else "does not exist"),
        }

    @cached_property
    def fact_bindings(self) -> dict[str, Any]:
        if not self.protocol.bindings:
            return {"present": False, "detail": "the selected protocol has no bound inputs",
                    "missing": [], "mismatch": [], "repo_backed": []}
        rows: list[dict[str, Any]] = []
        for relative, expected in sorted(self.protocol.bindings.items()):
            root_path = self.protocol.data_root / relative
            repo_path = self.repo / relative
            root_present = root_path.is_file()
            root_hash = sha256(root_path) if root_present else None
            repo_present = repo_path.is_file()
            repo_hash = sha256(repo_path) if repo_present else None
            rows.append({
                "path": relative,
                "present_under_data_root": root_present,
                "hash_matches": (root_hash == expected) if root_present else None,
                "present_in_repo": repo_present,
                "repo_hash_matches": (repo_hash == expected) if repo_present else None,
            })
        self.binding_rows = rows
        missing = [row["path"] for row in rows if not row["present_under_data_root"]]
        mismatch = [
            row["path"] for row in rows
            if row["present_under_data_root"] and not row["hash_matches"]
        ]
        repo_backed = [
            row["path"] for row in rows
            if row["present_in_repo"] and row["repo_hash_matches"]
        ]
        present = not missing and not mismatch
        examples = ", ".join(missing[:3]) + ("…" if len(missing) > 3 else "")
        detail = (
            f"{len(rows) - len(missing)}/{len(rows)} resolve under DATA_ROOT"
            f" ({len(mismatch)} hash mismatch); {len(repo_backed)} identical copies exist in the repo "
            "but data_path() will not use them"
        )
        if examples:
            detail += f"; missing includes {examples}"
        return {"present": present, "detail": detail, "missing": missing, "mismatch": mismatch,
                "repo_backed": repo_backed}

    @cached_property
    def fact_original_corpus(self) -> dict[str, Any]:
        base = self.protocol.data_root / self.protocol.campaign_path / "original"
        manifest_path, outputs_path = base / "manifest.json", base / "outputs.jsonl"
        failures: list[str] = []
        if not manifest_path.is_file():
            failures.append(f"missing {manifest_path}")
        if not outputs_path.is_file():
            failures.append(f"missing {outputs_path}")
        if manifest_path.is_file():
            try:
                manifest = read_json(manifest_path.read_text())
            except Exception as error:  # noqa: BLE001
                failures.append(f"manifest unreadable: {type(error).__name__}: {error}")
            else:
                if manifest.get("source_commit") != self.protocol.stock_commit:
                    failures.append("manifest source_commit differs from STOCK_COMMIT")
                if manifest.get("requests") != 542:
                    failures.append(f"manifest requests={manifest.get('requests')!r}, expected 542")
                if manifest.get("errors") != 0:
                    failures.append(f"manifest errors={manifest.get('errors')!r}, expected 0")
                for name, digest in sorted(manifest.get("files", {}).items()):
                    path = base / name
                    if not path.is_file():
                        failures.append(f"missing {path}")
                    elif sha256(path) != digest:
                        failures.append(f"hash changed: {path}")
        if outputs_path.is_file():
            try:
                rows = [read_json(line) for line in outputs_path.read_text().splitlines() if line.strip()]
            except Exception as error:  # noqa: BLE001
                failures.append(f"outputs unreadable: {type(error).__name__}: {error}")
            else:
                if len(rows) != 542:
                    failures.append(f"outputs rows={len(rows)}, expected 542")
                if any(row.get("status") != "ok" for row in rows):
                    failures.append("outputs contain non-ok rows")
        present = not failures
        return {"present": present, "detail": _reason(failures) or "542 frozen stock outputs bound to the manifest",
                "failures": failures}

    @cached_property
    def fact_evaluation_suite(self) -> dict[str, Any]:
        def stats(root: Path) -> dict[str, Any] | None:
            manifest_path = root / "MANIFEST.json"
            if not manifest_path.is_file():
                return None
            try:
                manifest = read_json(manifest_path.read_text())
            except Exception:  # noqa: BLE001
                return None
            files = manifest.get("files", {})
            bad = [
                name for name, digest in files.items()
                if not (root / name).is_file() or sha256(root / name) != digest
            ]
            cases = questions = 0
            for name in files:
                if not name.endswith(".requests.jsonl"):
                    continue
                try:
                    for line in (root / name).read_text().splitlines():
                        if line.strip():
                            row = read_json(line)
                            cases += 1
                            questions += len(row["record"]["questions"])
                except Exception:  # noqa: BLE001
                    return None
            return {"files": len(files), "bad": bad, "cases": cases, "questions": questions}

        root_stats = stats(self.protocol.data_root / self.protocol.target_path / "evaluation")
        repo_stats = stats(self.repo / self.protocol.target_path / "evaluation")
        failures: list[str] = []
        if root_stats is None:
            failures.append("missing or unreadable MANIFEST.json under DATA_ROOT")
        else:
            if root_stats["bad"]:
                failures.append(f"{len(root_stats['bad'])} suite file hashes changed")
            if root_stats["cases"] != 542:
                failures.append(f"cases={root_stats['cases']}, expected 542")
            if root_stats["questions"] != 2386:
                failures.append(f"questions={root_stats['questions']}, expected 2386")
        detail = _reason(failures)
        if repo_stats is not None:
            detail += (
                f" (repo copy: {repo_stats['files'] - len(repo_stats['bad'])}/{repo_stats['files']} files, "
                f"{repo_stats['cases']} cases / {repo_stats['questions']} questions)"
            )
        return {"present": not failures, "detail": detail, "repo": repo_stats, "root": root_stats}

    @cached_property
    def fact_environment_manifest(self) -> dict[str, Any]:
        relative = self.protocol.campaign_path + "/bootstrap/environment.json"
        return self._bound_file(relative, "environment manifest")

    @cached_property
    def fact_snapshot_inventory(self) -> dict[str, Any]:
        relative = self.protocol.campaign_path + "/bootstrap/snapshot-inventory.json"
        return self._bound_file(relative, "snapshot inventory")

    def _bound_file(self, relative: str, label: str) -> dict[str, Any]:
        path = self.protocol.data_root / relative
        expected = self.protocol.bindings.get(relative)
        if not path.is_file():
            return {"present": False, "detail": f"missing {path}"}
        if expected is None:
            return {"present": False, "detail": f"{path} is not a bound input"}
        actual = sha256(path)
        if actual != expected:
            return {"present": False, "detail": f"hash changed: {path}"}
        return {"present": True, "detail": f"{label} matches its bound SHA-256"}

    @cached_property
    def fact_pinned_interpreter(self) -> dict[str, Any]:
        if not self.fact_environment_manifest["present"]:
            return {"present": False,
                    "detail": f"environment manifest unavailable; running {sys.prefix} ({sys.executable})"}
        path = self.protocol.data_root / self.protocol.campaign_path / "bootstrap/environment.json"
        try:
            manifest = read_json(path.read_text())
            expected_root = Path(manifest["root"]).resolve()
            expected_python = manifest["python"]["sha256"]
        except Exception as error:  # noqa: BLE001
            return {"present": False, "detail": f"environment manifest unreadable: {type(error).__name__}: {error}"}
        actual_root = Path(sys.prefix).resolve()
        actual_python = sha256(Path(sys.executable))
        failures = []
        if actual_root != expected_root:
            failures.append(f"prefix {actual_root} != pinned {expected_root}")
        if actual_python != expected_python:
            failures.append("executable hash differs from the pinned interpreter")
        return {"present": not failures,
                "detail": _reason(failures) or f"pinned interpreter {actual_root}"}

    @cached_property
    def fact_package_payloads(self) -> dict[str, Any]:
        if not self.fact_environment_manifest["present"]:
            return {"present": False, "detail": "environment manifest unavailable; package payloads cannot be checked"}
        path = self.protocol.data_root / self.protocol.campaign_path / "bootstrap/environment.json"
        try:
            manifest = read_json(path.read_text())
            root = Path(manifest["root"]).resolve()
            packages = manifest["packages"]
        except Exception as error:  # noqa: BLE001
            return {"present": False, "detail": f"environment manifest unreadable: {type(error).__name__}: {error}"}
        bad: list[str] = []
        checked = 0
        for package in packages.values():
            for relative, identity in package["files"].items():
                checked += 1
                file = (root / relative).resolve()
                if root not in file.parents or not file.is_file():
                    bad.append(relative)
                elif file.stat().st_size != identity["size"] or sha256(file) != identity["sha256"]:
                    bad.append(relative)
        return {"present": not bad,
                "detail": f"{checked} package payload files checked; {len(bad)} missing or changed"}

    @cached_property
    def fact_hardware_identity(self) -> dict[str, Any]:
        actual = _hardware_identity()
        if not self.fact_environment_manifest["present"]:
            return {"present": False,
                    "detail": f"environment manifest unavailable; actual hardware: {actual['detail']}"}
        path = self.protocol.data_root / self.protocol.campaign_path / "bootstrap/environment.json"
        try:
            expected = read_json(path.read_text())["hardware"]
        except Exception as error:  # noqa: BLE001
            return {"present": False, "detail": f"environment manifest unreadable: {type(error).__name__}: {error}"}
        present = actual["raw"] == expected
        return {"present": present,
                "detail": ("hardware identity matches" if present else
                           f"actual {actual['detail']!r} != pinned {expected!r}")}

    @cached_property
    def fact_snapshot_weights(self) -> dict[str, Any]:
        root = self.protocol.snapshot
        missing, wrong_size, wrong_hash = [], [], []
        for name, expected in sorted(ASSETS.items()):
            path = root / name
            if not path.is_file():
                missing.append(name)
                continue
            if path.stat().st_size != expected["size"]:
                wrong_size.append(name)
            elif self.hash_snapshot and expected.get("sha256") and sha256(path) != expected["sha256"]:
                wrong_hash.append(name)
        present = not missing and not wrong_size and not wrong_hash
        more = ""
        if self.hash_snapshot:
            more = f", {len(wrong_hash)} hash mismatch"
        elif not missing:
            more = " (sizes only; --hash-snapshot verifies bytes)"
        return {"present": present,
                "detail": f"{len(ASSETS)} pinned assets under {root}: {len(missing)} missing, "
                          f"{len(wrong_size)} wrong size{more}"}

    @cached_property
    def fact_runtime_versions(self) -> dict[str, Any]:
        actual = _runtime_versions()
        failures = [f"{name}={actual.get(name) or 'MISSING'} (need {expected})"
                    for name, expected in VERSIONS.items() if actual.get(name) != expected]
        return {"present": not failures,
                "detail": (f"running {sys.prefix}: " + _reason(failures)) if failures
                          else f"running {sys.prefix}: pinned versions"}

    @cached_property
    def fact_reference_implementation(self) -> dict[str, Any]:
        reference = self.repo / "enginetailor/models/clef_flash/reference.py"
        snapshot_clef = self.protocol.snapshot / "clef_mlx.py"
        reference_sha = sha256(reference) if reference.is_file() else None
        snapshot_sha = sha256(snapshot_clef) if snapshot_clef.is_file() else None
        failures = []
        if reference_sha != REFERENCE_SHA256:
            failures.append("reference.py does not match REFERENCE_SHA256")
        if snapshot_sha != REFERENCE_SHA256:
            failures.append("snapshot clef_mlx.py does not match REFERENCE_SHA256")
        return {"present": not failures,
                "detail": _reason(failures) or "reference.py and snapshot clef_mlx.py match"}

    @cached_property
    def fact_source_clean(self) -> dict[str, Any]:
        state = self.source_state
        return {"present": bool(state["clean"]), "detail": state["detail"]}

    @cached_property
    def fact_disk_free(self) -> dict[str, Any]:
        try:
            free = shutil.disk_usage(self.repo).free / 2**30
        except OSError as error:
            return {"present": False, "detail": f"disk usage unavailable: {error}"}
        return {"present": free >= COLLECTOR_MIN_DISK_GIB,
                "detail": f"{free:.1f} GiB free; collector requires {COLLECTOR_MIN_DISK_GIB:.0f} GiB"}

    @cached_property
    def fact_deadline(self) -> dict[str, Any]:
        if self.protocol.deadline is None:
            return {"present": False,
                    "detail": "no owner-approved campaign deadline is configured for this protocol"}
        seconds = (self.protocol.deadline - self.now).total_seconds()
        present = seconds > 0
        days = abs(seconds) / 86400
        return {"present": present,
                "detail": f"deadline {self.protocol.deadline.isoformat()}: "
                          + (f"{days:.1f} days left" if present else f"passed {days:.1f} days ago")}

    @cached_property
    def fact_contract(self) -> dict[str, Any]:
        contract, error = self.contract_state
        return {"present": contract is not None,
                "detail": "compiled contract verified" if contract is not None else f"not runnable: {error}"}

    @cached_property
    def fact_task_base(self) -> dict[str, Any]:
        path = self.repo / ".task-base"
        if not path.is_file():
            return {"present": False, "detail": f"missing {path}"}
        commit = path.read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            return {"present": False, "detail": ".task-base is not a full 40-hex commit"}
        exists = _git(self.repo, "cat-file", "-e", commit + "^{commit}")
        if exists is None:
            return {"present": False, "detail": f".task-base commit {commit[:12]} is not in this checkout"}
        return {"present": True, "detail": f"baseline commit {commit[:12]} exists"}

    @cached_property
    def fact_final_authority(self) -> dict[str, Any]:
        contract, error = self.contract_state
        if contract is None:
            return {"present": False, "detail": f"compiled contract missing: {error}"}
        protocol = contract.get("request_protocol", {})
        prohibited = _prohibited_engine(self.repo)
        conditions = {
            "validation_scope==final_best": protocol.get("validation_scope") == "final_best",
            "validation_protocol_version==2": protocol.get("validation_protocol_version") == 2,
            "ENGINETAILOR_REQUEST_ROLE==verifier": self.environ.get("ENGINETAILOR_REQUEST_ROLE") == "verifier",
            "no request ledger": not self.environ.get("ENGINETAILOR_REQUEST_BUDGET"),
            "best_candidate_commit==HEAD": protocol.get("best_candidate_commit") == self.source_state["head"],
            "engine source not prohibited": not prohibited["prohibited"],
        }
        failures = [name for name, ok in conditions.items() if not ok]
        engine = (prohibited["engine_sha256"] or "missing")[:12]
        return {"present": not failures,
                "detail": (_reason(failures)
                           or f"final-best authority holds (engine {engine})")}

    @cached_property
    def fact_timing_suite(self) -> dict[str, Any]:
        relative = self.protocol.campaign_path + "/bootstrap/timing-suite.json"
        path = self.protocol.data_root / relative
        expected_hash = self._timing_sha256()
        if not path.is_file():
            return {"present": False, "detail": f"missing {path}"}
        if expected_hash is None:
            return {"present": False, "detail": "TIMING_SHA256 is unavailable from explore_gate"}
        try:
            suite = read_json(path.read_text())
            ids = [case["id"] for case in suite["cases"]]
        except Exception as error:  # noqa: BLE001
            return {"present": False, "detail": f"timing suite unreadable: {type(error).__name__}: {error}"}
        failures = []
        if sha256(path) != expected_hash:
            failures.append("SHA-256 differs from TIMING_SHA256")
        expected_ids = self._case_ids()
        if expected_ids is not None and ids != list(expected_ids):
            failures.append("eight-case selection differs from request_budget.CASE_IDS")
        return {"present": not failures, "detail": _reason(failures) or "timing suite matches"}

    @cached_property
    def fact_aa_calibration(self) -> dict[str, Any]:
        relative = self.protocol.campaign_path + "/bootstrap/aa-calibration.json"
        path = self.protocol.data_root / relative
        if not path.is_file():
            return {"present": False, "detail": f"missing {path}"}
        try:
            noise = read_json(path.read_text())["noise_floor"]
        except Exception as error:  # noqa: BLE001
            return {"present": False, "detail": f"A/A calibration unreadable: {type(error).__name__}: {error}"}
        present = isinstance(noise, (int, float)) and not isinstance(noise, bool) and math.isfinite(noise) and noise > 0
        return {"present": present, "detail": f"noise_floor={noise!r}"}

    @cached_property
    def fact_performance_amendment(self) -> dict[str, Any]:
        relative = self.protocol.campaign_path + "/amendments/PERFORMANCE-SHARE-v3.md"
        path = self.protocol.data_root / relative
        expected = self._performance_sha256()
        if not path.is_file():
            return {"present": False, "detail": f"missing {path}"}
        if expected is None:
            return {"present": False, "detail": "PERFORMANCE_AMENDMENT_SHA256 is unavailable from explore_gate"}
        present = sha256(path) == expected
        return {"present": present,
                "detail": ("PERFORMANCE-SHARE-v3.md matches" if present else "SHA-256 differs from the owner-approved binding")}

    @cached_property
    def fact_request_protocol(self) -> dict[str, Any]:
        contract, error = self.contract_state
        if contract is None:
            return {"present": False, "detail": f"compiled contract missing: {error}"}
        protocol = contract.get("request_protocol", {})
        required = {
            "validation_protocol_version": 2, "validation_scope": "exploration",
            "model_request_limit": 20, "worker_request_limit": 16, "verifier_request_limit": 4,
        }
        failures = [f"{key}={protocol.get(key)!r}, expected {value!r}"
                    for key, value in required.items() if protocol.get(key) != value]
        amendment_path = protocol.get("protocol_amendment_path")
        amendment_sha = protocol.get("protocol_amendment_sha256")
        if not amendment_path or not amendment_sha:
            failures.append("protocol amendment binding missing")
        else:
            path = self.protocol.data_root / amendment_path
            if not path.is_file():
                failures.append(f"missing {path}")
            elif sha256(path) != amendment_sha:
                failures.append(f"hash changed: {path}")
        return {"present": not failures, "detail": _reason(failures) or "v2 exploration protocol holds"}

    @cached_property
    def fact_request_ledger(self) -> dict[str, Any]:
        contract, error = self.contract_state
        if contract is None:
            return {"present": False, "detail": f"compiled contract missing: {error}"}
        protocol = contract.get("request_protocol", {})
        round_id = protocol.get("round_id")
        raw = self.environ.get("ENGINETAILOR_REQUEST_BUDGET", "")
        expected_dir = (self.protocol.data_root / self.protocol.execution_campaign_path / "request-budgets").resolve()
        failures = []
        if not round_id:
            failures.append("contract round_id missing")
        if not raw:
            failures.append("ENGINETAILOR_REQUEST_BUDGET is unset")
        else:
            ledger = Path(raw)
            if not ledger.is_absolute():
                failures.append("ledger path is not absolute")
            elif ledger != ledger.resolve():
                failures.append("ledger path is not canonical")
            elif ledger.parent != expected_dir:
                failures.append(f"ledger parent {ledger.parent} != {expected_dir}")
            elif ledger.suffix != ".jsonl":
                failures.append("ledger is not a .jsonl file")
            elif round_id and ledger.name != round_id + ".jsonl":
                failures.append(f"ledger name {ledger.name!r} != {round_id + '.jsonl'!r}")
        if round_id and self.environ.get("ENGINETAILOR_REQUEST_ROUND") != round_id:
            failures.append("ENGINETAILOR_REQUEST_ROUND differs from the contract round")
        return {"present": not failures, "detail": _reason(failures) or f"canonical ledger for round {round_id}"}

    @cached_property
    def fact_semantic_review(self) -> dict[str, Any]:
        head = self.source_state["head"]
        if not head:
            return {"present": False, "detail": "no source commit to bind a review to"}
        root = self.repo / "runs/clef-gate/reviews" / head
        reviews = sorted(root.glob("*/review.json")) if root.is_dir() else []
        return {"present": bool(reviews),
                "detail": (f"{len(reviews)} review(s) under {root}" if reviews else
                           f"none under {root}; collection writes pairs and the gate waits 600 s for one")}

    @cached_property
    def fact_faithful_receipt(self) -> dict[str, Any]:
        path = self.repo / "runs/clef-gate/latest-faithful.json"
        if not path.is_file():
            return {"present": False, "detail": "no latest-faithful.json; controls requires a prior faithful PASS"}
        try:
            receipt = read_json(path.read_text())
        except Exception as error:  # noqa: BLE001
            return {"present": False, "detail": f"receipt unreadable: {type(error).__name__}: {error}"}
        failures = []
        head = self.source_state["head"]
        if receipt.get("candidate_commit") != head:
            failures.append("receipt candidate_commit differs from HEAD")
        original = self.protocol.bindings.get(self.protocol.campaign_path + "/original/manifest.json")
        if receipt.get("original_manifest_sha256") != original:
            failures.append("receipt original manifest binding differs")
        run_dir = path.parent / str(receipt.get("run", ""))
        for name, digest in sorted(receipt.get("files", {}).items()):
            file = run_dir / name
            if not file.is_file():
                failures.append(f"missing {file}")
            elif sha256(file) != digest:
                failures.append(f"hash changed: {file}")
        return {"present": not failures,
                "detail": _reason(failures) or f"faithful receipt bound to {head[:12]}"}

    @cached_property
    def fact_vision_corpus(self) -> dict[str, Any]:
        root = self.vision_root()
        manifest_path = self.repo / "enginetailor/models/clef_flash/vision_manifest.json"
        if not manifest_path.is_file():
            return {"present": False, "detail": f"missing {manifest_path}"}
        try:
            pins = read_json(manifest_path.read_text())
        except Exception as error:  # noqa: BLE001
            return {"present": False, "detail": f"vision manifest unreadable: {type(error).__name__}: {error}"}
        pinned_outputs = pins.get("stock_outputs_sha256", {}).get(self.protocol.chip)
        requests, outputs = root / "requests.jsonl", root / "original/outputs.jsonl"
        failures: list[str] = []
        cases: list[dict[str, Any]] = []
        if not pinned_outputs:
            failures.append(f"stock outputs are not pinned for chip {self.protocol.chip!r}")
        if not requests.is_file():
            failures.append(f"missing {requests}")
        else:
            try:
                from enginetailor.models.clef_flash import vision_corpus

                cases, _ = vision_corpus.requests(root)
            except Exception as error:  # noqa: BLE001
                failures.append(f"requests/images: {type(error).__name__}: {error}")
            if cases and len(cases) != len(pins.get("rows", [])):
                failures.append(f"cases={len(cases)}, manifest rows={len(pins.get('rows', []))}")
        if not outputs.is_file():
            failures.append(f"missing {outputs}")
        elif pinned_outputs and sha256(outputs) != pinned_outputs:
            failures.append("stock outputs hash differs from the pinned value")
        else:
            try:
                rows = [read_json(line) for line in outputs.read_text().splitlines() if line.strip()]
            except Exception as error:  # noqa: BLE001
                failures.append(f"stock outputs unreadable: {type(error).__name__}: {error}")
            else:
                if cases and len(rows) != len(cases):
                    failures.append(f"stock outputs rows={len(rows)}, cases={len(cases)}")
                if any(row.get("status") != "ok" for row in rows):
                    failures.append("stock outputs contain non-ok rows")
        return {"present": not failures,
                "detail": _reason(failures) or f"vision corpus under {root} matches its pins"}

    @cached_property
    def executor(self) -> dict[str, Any]:
        adapter = self.repo / "orchestrate/hmz_clef_judge.py"
        result: dict[str, Any] = {
            "hmz_adapter_present": adapter.is_file(),
            "hmz_adapter_path": str(adapter),
            "hmz_supplies": ["final compiled contract", "verifier role", ".task-base",
                             "protocol_contract.DEADLINE override", "independent review launcher"],
            "direct_path_deadline": self.protocol.deadline.isoformat() if self.protocol.deadline else None,
        }
        if self.hmz_config is None:
            result["hmz_config"] = {"present": False,
                                    "detail": "no --hmz-config supplied; the adapter requires an external trusted config"}
            return result
        path = Path(self.hmz_config)
        result["hmz_config_path"] = str(path)
        if not path.is_file():
            result["hmz_config"] = {"present": False, "detail": f"missing {path}"}
            return result
        try:
            from orchestrate.hmz_clef_judge import load_config

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            config = load_config(path, digest)
        except Exception as error:  # noqa: BLE001
            result["hmz_config"] = {"present": False, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "detail": f"{type(error).__name__}: {error}"}
            return result
        failures = []
        data_root = Path(config["data_root"])
        if not data_root.is_dir():
            failures.append(f"config data_root does not exist: {data_root}")
        if config.get("mutable_paths") != ["enginetailor/models/clef_flash/engine.py"]:
            failures.append("config mutable_paths is not the reviewed engine-only set")
        deadline = datetime.fromisoformat(config["deadline_utc"])
        if deadline <= self.now:
            failures.append(f"config deadline is not in the future: {config['deadline_utc']}")
        review = config.get("review_command")
        if not isinstance(review, list) or not review or not (
            Path(review[0]).is_file() or shutil.which(review[0])
        ):
            failures.append("config review_command is missing or not executable")
        result["hmz_config"] = {
            "present": not failures,
            "sha256": digest,
            "data_root": str(data_root),
            "deadline_utc": config.get("deadline_utc"),
            "detail": _reason(failures) or "trusted HMZ config loads and its external inputs exist",
        }
        return result

    # ---- helpers ------------------------------------------------------
    def vision_root(self) -> Path:
        value = self.environ.get("ENGINETAILOR_CLEF_VISION_ROOT")
        if value:
            return Path(value).expanduser().resolve()
        return (self.protocol.data_root / "targets" /
                f"clef-flash9b-4bit-{self.protocol.chip}-vision-b1-4k").resolve()

    @staticmethod
    def _timing_sha256() -> str | None:
        try:
            from enginetailor.models.clef_flash.explore_gate import TIMING_SHA256
        except Exception:  # noqa: BLE001
            return None
        return TIMING_SHA256

    @staticmethod
    def _performance_sha256() -> str | None:
        try:
            from enginetailor.models.clef_flash.explore_gate import PERFORMANCE_AMENDMENT_SHA256
        except Exception:  # noqa: BLE001
            return None
        return PERFORMANCE_AMENDMENT_SHA256

    @staticmethod
    def _case_ids() -> tuple[str, ...] | None:
        try:
            from enginetailor.models.clef_flash.request_budget import CASE_IDS
        except Exception:  # noqa: BLE001
            return None
        return tuple(CASE_IDS)

    # ---- report -------------------------------------------------------
    def report(self) -> dict[str, Any]:
        self.checks = []
        for gate in GATES:
            for check_id in CHECKS[gate]:
                requires, new_since_300, phase, remedy = SPECS[check_id]
                fact = getattr(self, "fact_" + check_id)
                self.checks.append({
                    "gate": gate,
                    "id": check_id,
                    "requires": requires,
                    "present": bool(fact["present"]),
                    "blocked": not bool(fact["present"]),
                    "detail": fact.get("detail", ""),
                    "phase": phase,
                    "new_since_300": new_since_300,
                    "remedy": remedy,
                })
        gates: dict[str, Any] = {}
        for gate in GATES:
            rows = [row for row in self.checks if row["gate"] == gate]
            missing = [row["id"] for row in rows if row["blocked"]]
            gates[gate] = {
                "blocked": bool(missing),
                "blocked_count": len(missing),
                "checks": len(rows),
                "missing": missing,
            }
        blocked = [gate for gate in GATES if gates[gate]["blocked"]]
        new_blockers = [
            {"gate": row["gate"], "id": row["id"], "requires": row["requires"],
             "detail": row["detail"], "phase": row["phase"]}
            for row in self.checks if row["blocked"] and row["new_since_300"]
        ]
        unique_blocked = sorted({row["id"] for row in self.checks if row["blocked"]})
        unique_new: dict[str, dict[str, Any]] = {}
        for row in self.checks:
            if not (row["blocked"] and row["new_since_300"]):
                continue
            item = unique_new.setdefault(row["id"], {
                "id": row["id"], "requires": row["requires"], "phase": row["phase"],
                "gates": [], "details": [],
            })
            item["gates"].append(row["gate"])
            if row["detail"] not in item["details"]:
                item["details"].append(row["detail"])
        return {
            "schema": SCHEMA,
            "generated_utc": self.now.isoformat(),
            "chip": self.protocol.chip,
            "campaign": self.protocol.campaign,
            "repo": str(self.repo),
            "head": self.source_state["head"],
            "data_root": str(self.protocol.data_root),
            "snapshot": str(self.protocol.snapshot),
            "deadline": self.protocol.deadline.isoformat() if self.protocol.deadline else None,
            "gates": gates,
            "blocked_gates": blocked,
            "five_named_blocked": [gate for gate in THE_FIVE if gates[gate]["blocked"]],
            "checks": self.checks,
            "bindings": self.binding_rows,
            "executor": self.executor,
            "summary": {
                "gates_blocked": len(blocked),
                "five_named_gates_blocked": len([gate for gate in THE_FIVE if gates[gate]["blocked"]]),
                "checks_total": len(self.checks),
                "checks_blocked": sum(row["blocked"] for row in self.checks),
                "unique_blocked": unique_blocked,
                "unique_blocked_count": len(unique_blocked),
                "new_blockers": new_blockers,
                "unique_new_blockers": list(unique_new.values()),
                "unique_new_blocker_count": len(unique_new),
            },
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2],
                        help="repository checkout to census (default: this checkout)")
    parser.add_argument("--chip", help="Clef chip key (default: the live chip selection)")
    parser.add_argument("--data-root", type=Path, help="override DATA_ROOT (default: protocol selection)")
    parser.add_argument("--json", type=Path, help="also write the report to this path")
    parser.add_argument("--hash-snapshot", action="store_true",
                        help="hash the large snapshot weights instead of checking sizes only")
    parser.add_argument("--hmz-config", type=Path,
                        help="trusted HMZ final-gate config to validate as the intended executor path")
    parser.add_argument("--now", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        protocol = load_protocol(chip=args.chip, data_root=args.data_root)
    except Exception as error:  # noqa: BLE001
        parser.error(str(error))
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    census = Census(args.repo, protocol, now=now, hash_snapshot=args.hash_snapshot,
                    hmz_config=args.hmz_config)
    report = census.report()
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    sys.stdout.write(text)
    return 0 if not report["blocked_gates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
