"""Target-scoped campaign branch lifecycle.

Historical campaigns used ``main`` as both the experiment base and merge
destination. That made every successful experiment immediately expand the
global source tree and left no machine-readable link between a campaign and
its strict target branch. Policy v1 separates the roles:

``base`` -> ``campaign/<target>`` -> ``task/<experiment>``

Workers start from an immutable commit on the campaign integration branch.
Verified worker source is integrated back into that branch. The owner later
promotes one fully-qualified campaign tip to ``main`` and publishes the strict
target projection. ``main`` remains the canonical knowledge/provenance plane.

This module owns only identities and safe Git plumbing. Verification and
merge policy remain in :mod:`orchestrate.campaign.merge`.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class LifecycleError(RuntimeError):
    """A target lifecycle invariant could not be proved."""


_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_TARGET_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


@dataclass(frozen=True)
class MergeDestination:
    """A checked-out branch that may receive verified worker source."""

    branch: str
    worktree: Path
    label: str


def run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def registered_worktrees(repo: Path) -> set[Path]:
    """Return only worktrees confirmed by Git before attempting cleanup."""
    result = run_git(repo, "worktree", "list", "--porcelain")
    if result.returncode != 0:
        return set()
    return {
        Path(line.removeprefix("worktree ")).resolve()
        for line in result.stdout.splitlines()
        if line.startswith("worktree ")
    }


def resolve_commit(repo: Path, ref: str) -> str:
    result = run_git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[:240]
        raise LifecycleError(f"cannot resolve lifecycle ref {ref!r}: {detail}")
    commit = result.stdout.strip().lower()
    if not _COMMIT_RE.fullmatch(commit):
        raise LifecycleError(f"lifecycle ref {ref!r} did not resolve to a full commit")
    return commit


def validate_target_id(value: str) -> str:
    value = value.strip()
    if not _TARGET_ID_RE.fullmatch(value) or ".." in value:
        raise LifecycleError(f"invalid target id {value!r}")
    return value


def validate_branch(
    repo: Path,
    value: str,
    *,
    label: str,
    namespace: str | None = None,
) -> str:
    value = value.strip()
    result = run_git(repo, "check-ref-format", "--branch", value)
    if result.returncode != 0 or not value or value.startswith("-"):
        raise LifecycleError(f"invalid {label} branch {value!r}")
    if value in {"main", "base"}:
        raise LifecycleError(f"{label} branch must not reuse protected branch {value!r}")
    if namespace is not None and not value.startswith(namespace + "/"):
        raise LifecycleError(
            f"{label} branch must live under {namespace}/ (got {value!r})"
        )
    return value


def _ref_exists(repo: Path, branch: str) -> bool:
    return (
        run_git(
            repo,
            "show-ref",
            "--verify",
            "--quiet",
            f"refs/heads/{branch}",
        ).returncode
        == 0
    )


def verify_substrate(repo: Path, commit: str) -> dict[str, str | int]:
    """Verify that a substrate is a receipt-bound projection of main source."""

    commit = resolve_commit(repo, commit)
    receipt_result = run_git(repo, "show", f"{commit}:.base-source.json")
    if receipt_result.returncode != 0:
        raise LifecycleError(
            "minimal substrate lacks .base-source.json; run scripts/make_base.sh"
        )
    try:
        receipt = json.loads(receipt_result.stdout)
    except json.JSONDecodeError as exc:
        raise LifecycleError(f"invalid substrate source receipt: {exc}") from exc
    if not isinstance(receipt, dict) or receipt.get("schema_version") != 2:
        raise LifecycleError("substrate source receipt must use schema_version 2")
    for key in (
        "source_commit",
        "source_tree",
        "exclude_manifest_blob",
        "path_manifest_blob",
    ):
        value = receipt.get(key)
        if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
            raise LifecycleError(f"substrate source receipt has invalid {key}")

    source_commit = resolve_commit(repo, receipt["source_commit"])
    source_tree = run_git(repo, "rev-parse", f"{source_commit}^{{tree}}")
    if source_tree.returncode != 0 or source_tree.stdout.strip() != receipt["source_tree"]:
        raise LifecycleError("substrate receipt source_tree does not match source_commit")
    profile = receipt.get("profile", "generic")
    manifests = {
        "base-manifest.exclude": "exclude_manifest_blob",
        "base-manifest.paths": "path_manifest_blob",
    }
    if profile == "metal":
        manifests["base-manifest.metal"] = "metal_manifest_blob"
    elif profile != "generic" or "metal_manifest_blob" in receipt:
        raise LifecycleError("unsupported substrate profile")
    for path, key in manifests.items():
        for ref in (source_commit, commit):
            blob = run_git(repo, "rev-parse", "--verify", f"{ref}:{path}")
            if blob.returncode or blob.stdout.strip() != receipt.get(key):
                raise LifecycleError(f"substrate receipt does not bind projection manifest {path}")
    # Old schema-v2 receipts had no presentation overlays. New receipts bind
    # only the two reviewed guide/dependency copies, never generated runtime.
    generated = receipt.get("generated_files", {})
    allowed = {"README.md": "docs/SUBSTRATE.md",
               "requirements.txt": "environments/requirements-substrate.txt"}
    if not isinstance(generated, dict):
        raise LifecycleError("substrate generated_files must be an object")
    for path, entry in generated.items():
        if (path not in allowed or not isinstance(entry, dict)
                or entry.get("source_path") != allowed[path]
                or not _COMMIT_RE.fullmatch(str(entry.get("blob", "")))):
            raise LifecycleError("unreviewed substrate generated file")
        source_blob = run_git(repo, "rev-parse", f"{source_commit}:{allowed[path]}")
        projected_blob = run_git(repo, "rev-parse", f"{commit}:{path}")
        if (source_blob.returncode or projected_blob.returncode
                or source_blob.stdout.strip() != entry["blob"]
                or projected_blob.stdout.strip() != entry["blob"]):
            raise LifecycleError(f"substrate generated file does not match source: {path}")
    if profile == "metal":
        expected = set()
        for path in ("base-manifest.paths", "base-manifest.metal"):
            inventory = run_git(repo, "show", f"{source_commit}:{path}")
            entries = [line.rstrip() for line in inventory.stdout.splitlines()
                       if line.strip() and not line.startswith("#")]
            if inventory.returncode or entries != sorted(set(entries)) or expected.intersection(entries):
                raise LifecycleError(f"invalid or overlapping substrate inventory: {path}")
            expected.update(entries)
        tree = run_git(repo, "ls-tree", "-r", "--name-only", commit)
        if tree.returncode or set(tree.stdout.splitlines()) != expected:
            raise LifecycleError("Metal projection differs from its reviewed inventory")
        changed = run_git(repo, "diff", "--no-renames", "--name-only", "--diff-filter=ACMRTUXB",
                       source_commit, commit, "--")
        if changed.returncode or set(changed.stdout.splitlines()) - set(generated) - {".base-source.json"}:
            raise LifecycleError("Metal projection must preserve the source files from main")
    main_ancestry = run_git(repo, "merge-base", "--is-ancestor", source_commit, "main")
    if main_ancestry.returncode != 0:
        raise LifecycleError("substrate source commit is not reachable from current main")
    return receipt


def configure(
    state: Any,
    *,
    repo: Path,
    target_id: str,
    substrate_ref: str = "base",
    substrate_kind: str = "projection",
    integration_branch: str | None = None,
    target_branch: str | None = None,
    integration_worktree: str | Path | None = None,
    allow_existing: bool = False,
) -> None:
    """Bind a campaign to one immutable substrate and integration lane.

    The integration branch is created here but its persistent worktree is
    created lazily. Existing branches are refused unless the owner explicitly
    asks to resume one, and even then they must descend from the pinned
    substrate commit.
    """

    repo = repo.resolve()
    target_id = validate_target_id(target_id)
    integration_branch = validate_branch(
        repo,
        integration_branch or f"campaign/{state.name}",
        label="integration",
        namespace="campaign",
    )
    target_branch = validate_branch(
        repo,
        target_branch or f"target/{target_id}",
        label="target",
        namespace="target",
    )
    if integration_branch == target_branch:
        raise LifecycleError("integration and strict target branches must differ")

    substrate_commit = resolve_commit(repo, substrate_ref)
    if substrate_kind == "projection":
        receipt = verify_substrate(repo, substrate_commit)
        if substrate_ref == "base-metal" and receipt.get("profile") != "metal":
            raise LifecycleError("base-metal requires a verified Metal projection")
    elif substrate_kind == "existing_target":
        if not _COMMIT_RE.fullmatch(substrate_ref):
            raise LifecycleError("existing target seed requires an exact commit SHA")
        if run_git(repo, "merge-base", "--is-ancestor", substrate_commit, "main").returncode:
            raise LifecycleError("existing target seed must descend into trusted main")
    else:
        raise LifecycleError("unsupported substrate kind")

    if integration_worktree is None:
        integration_worktree = repo.parent / f"enginetailor-campaign-{state.name}"
    worktree = Path(integration_worktree).expanduser().resolve()
    if worktree == repo or repo in worktree.parents:
        raise LifecycleError("integration worktree must live outside the main checkout")

    if _ref_exists(repo, integration_branch):
        if not allow_existing:
            raise LifecycleError(
                f"integration branch {integration_branch!r} already exists; "
                "use --resume-integration only after auditing it"
            )
        head = resolve_commit(repo, f"refs/heads/{integration_branch}")
        ancestry = run_git(repo, "merge-base", "--is-ancestor", substrate_commit, head)
        if ancestry.returncode != 0:
            raise LifecycleError(
                f"existing integration branch {integration_branch!r} does not "
                f"descend from substrate {substrate_commit[:12]}"
            )
    else:
        created = run_git(repo, "branch", integration_branch, substrate_commit)
        if created.returncode != 0:
            detail = (created.stderr or created.stdout).strip()[:240]
            raise LifecycleError(
                f"cannot create integration branch {integration_branch!r}: {detail}"
            )

    state.lifecycle_policy_version = 1
    state.target_identity = {
        "id": target_id,
        "model": "",
        "hardware": "",
        "workload": "",
    }
    state.substrate_ref = substrate_ref
    state.substrate_commit = substrate_commit
    state.substrate_kind = substrate_kind
    state.integration_branch = integration_branch
    state.integration_worktree = str(worktree)
    state.integration_head = resolve_commit(repo, f"refs/heads/{integration_branch}")
    state.target_branch = target_branch
    state.cleanup_policy = "safe"
    state.promotion = {}


def validate_state(state: Any, *, repo: Path | None = None) -> None:
    """Validate serialized lifecycle fields, optionally including Git state."""

    version = int(getattr(state, "lifecycle_policy_version", 0))
    if version == 0:
        return
    if version != 1:
        raise LifecycleError("lifecycle_policy_version must be 0 or 1")

    target = getattr(state, "target_identity", None)
    if not isinstance(target, Mapping):
        raise LifecycleError("target_identity must be an object")
    validate_target_id(str(target.get("id", "")))
    for key in ("model", "hardware", "workload"):
        value = target.get(key, "")
        if not isinstance(value, str):
            raise LifecycleError(f"target_identity.{key} must be a string")

    commit = str(getattr(state, "substrate_commit", ""))
    substrate_kind = str(getattr(state, "substrate_kind", "projection"))
    if substrate_kind not in {"projection", "existing_target", "qualified_continuation"}:
        raise LifecycleError("unsupported substrate kind")
    if not _COMMIT_RE.fullmatch(commit):
        raise LifecycleError("target lifecycle lacks a canonical substrate_commit")
    for field in (
        "substrate_ref",
        "integration_branch",
        "integration_worktree",
        "target_branch",
    ):
        value = getattr(state, field, "")
        if not isinstance(value, str) or not value.strip():
            raise LifecycleError(f"target lifecycle lacks {field}")
    if getattr(state, "cleanup_policy", "") not in {"safe", "manual"}:
        raise LifecycleError("cleanup_policy must be safe or manual")

    if repo is None:
        return
    repo = repo.resolve()
    if getattr(state, "original_window", {}):
        from .continuation import verify_original_window
        verify_original_window(state, repo=repo)
    integration = str(state.integration_branch)
    validate_branch(repo, integration, label="integration", namespace="campaign")
    validate_branch(
        repo,
        str(state.target_branch),
        label="target",
        namespace="target",
    )
    resolved_substrate = resolve_commit(repo, commit)
    if substrate_kind == "projection":
        verify_substrate(repo, resolved_substrate)
    elif substrate_kind == "qualified_continuation":
        from .continuation import verify_seed
        verify_seed(state, repo=repo)
    elif run_git(repo, "merge-base", "--is-ancestor", resolved_substrate, "main").returncode:
        raise LifecycleError("existing target seed is no longer reachable from main")
    head = resolve_commit(repo, f"refs/heads/{integration}")
    ancestry = run_git(repo, "merge-base", "--is-ancestor", resolved_substrate, head)
    if ancestry.returncode != 0:
        raise LifecycleError(
            f"integration branch {integration!r} no longer descends from pinned "
            f"substrate {resolved_substrate[:12]}"
        )


def bind_task_target(state: Any, front_matter: Mapping[str, str]) -> dict[str, str]:
    """Bind the first task's tuple and reject cross-target campaign drift."""

    if int(getattr(state, "lifecycle_policy_version", 0)) < 1:
        return {}
    incoming = {
        "model": str(front_matter.get("model", "")).strip(),
        "hardware": str(front_matter.get("hardware", "")).strip(),
        "workload": str(front_matter.get("workload", "")).strip(),
    }
    missing = [key for key, value in incoming.items() if not value]
    if missing:
        raise LifecycleError(
            "target lifecycle task is missing fixed tuple fields: " + ", ".join(missing)
        )
    current = dict(state.target_identity)
    mismatches = {
        key: (current.get(key, ""), value)
        for key, value in incoming.items()
        if current.get(key, "") and current.get(key) != value
    }
    if mismatches:
        detail = ", ".join(
            f"{key}={old!r}->{new!r}" for key, (old, new) in mismatches.items()
        )
        raise LifecycleError(f"task target differs from campaign target: {detail}")
    current.update(incoming)
    state.target_identity = current
    return current


def dispatch_ref(state: Any, *, repo: Path) -> str:
    """Return the only branch ref from which this campaign may dispatch."""

    if int(getattr(state, "lifecycle_policy_version", 0)) < 1:
        return "refs/heads/main"
    validate_state(state, repo=repo)
    return f"refs/heads/{state.integration_branch}"


def ensure_integration_worktree(state: Any, *, repo: Path) -> MergeDestination:
    """Create or validate the campaign's persistent integration worktree."""

    validate_state(state, repo=repo)
    worktree = Path(state.integration_worktree).expanduser().resolve()
    branch = str(state.integration_branch)
    if worktree.exists():
        current = run_git(worktree, "symbolic-ref", "--short", "HEAD")
        if current.returncode != 0 or current.stdout.strip() != branch:
            got = current.stdout.strip() if current.returncode == 0 else "DETACHED/INVALID"
            raise LifecycleError(
                f"integration worktree {worktree} is on {got!r}, expected {branch!r}"
            )
    else:
        worktree.parent.mkdir(parents=True, exist_ok=True)
        added = run_git(repo, "worktree", "add", str(worktree), branch)
        if added.returncode != 0:
            detail = (added.stderr or added.stdout).strip()[:300]
            raise LifecycleError(f"cannot create integration worktree: {detail}")
    current_head = resolve_commit(worktree, "HEAD")
    branch_head = resolve_commit(repo, f"refs/heads/{branch}")
    if current_head != branch_head:
        raise LifecycleError("integration worktree HEAD differs from its branch ref")
    return MergeDestination(
        branch=branch,
        worktree=worktree,
        label=branch,
    )


def merge_destination(state: Any, *, repo: Path) -> MergeDestination:
    """Return main for legacy campaigns, the target lane for policy v1."""

    if int(getattr(state, "lifecycle_policy_version", 0)) < 1:
        return MergeDestination(branch="main", worktree=repo.resolve(), label="main")
    return ensure_integration_worktree(state, repo=repo)
