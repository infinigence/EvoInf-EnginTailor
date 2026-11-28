"""Bind fresh final qualification of an unchanged existing target without applying source.

Only campaigns with a registered requalification authority are accepted; every
later public boundary repeats that authority's checks.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

from . import lifecycle, promotion, state


class ExistingSourceError(ValueError):
    pass


STATUS = "existing_source_requalified"
TEXT_CAMPAIGN = "qwen3-m4-text-agent-12h-20261010-s04"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def committed(repo, path, expected=None, *, ref="main"):
    """Require canonical regular local bytes equal the named immutable Git blob."""
    relative = Path(path)
    if (not isinstance(path, str) or relative.is_absolute() or not relative.parts
            or relative.as_posix() != path or any(p in {".", ".."} for p in relative.parts)):
        raise ExistingSourceError("noncanonical committed evidence path")
    local = repo / relative
    if local.resolve(strict=True) != local or not local.is_file():
        raise ExistingSourceError("committed evidence must be a regular file")
    entry = promotion._git(repo, "--literal-pathspecs", "ls-tree", ref, "--", path)
    blob = promotion._git(repo, "show", f"{ref}:{path}", text=False)
    if (entry.returncode or not entry.stdout.startswith(("100644 blob ", "100755 blob "))
            or blob.returncode or local.read_bytes() != blob.stdout
            or (expected is not None and digest(blob.stdout) != expected)):
        raise ExistingSourceError("evidence must be committed unchanged: " + path)
    return blob.stdout


def _exact_commit(repo, value):
    if not isinstance(value, str) or lifecycle.resolve_commit(repo, value) != value:
        raise ExistingSourceError("require a full exact commit")
    if promotion._git(repo, "merge-base", "--is-ancestor", value, "main").returncode:
        raise ExistingSourceError("reviewed commit must remain reachable from main")
    return value


def validate(st, slug, *, repo, spec_path, reviewed_main_commit, evidence_path):
    if st.name != TEXT_CAMPAIGN:
        raise ExistingSourceError(f"no existing-source requalification is registered for {st.name}")
    from .text_existing_source import validate as validate_text
    return validate_text(st, slug, repo=repo, spec_path=spec_path,
                         reviewed_main_commit=reviewed_main_commit, evidence_path=evidence_path)


def revalidate(st, *, repo, spec_path=None):
    record = st.promotion
    proof = record.get("reuse_proof", {})
    if (record.get("status") != STATUS or record.get("source_applied") is not False
            or record.get("source_commit") != proof.get("source_commit") or "main_commit" in record or "base_commit" in record
            or record.get("qualification_task") != proof.get("qualification_task")
            or record.get("changed_paths") != [] or (spec_path is not None and str(spec_path) != proof.get("spec_path"))):
        raise ExistingSourceError("forged or mismatched existing-source reuse record")
    expected = validate(st, proof["qualification_task"], repo=repo, spec_path=proof["spec_path"],
                        reviewed_main_commit=proof["reviewed_main_commit"], evidence_path=proof["evidence_path"])
    if proof != expected:
        raise ExistingSourceError("existing-source proof changed after binding")
    return expected


def validate_public_spec(repo, spec, proof):
    """Reject target spec substitution after a legitimate reuse binding."""
    if proof.get("kind") != "reused_text_agent_source":
        raise ExistingSourceError("unregistered existing-source proof kind")
    from .text_existing_source import validate_public_spec as validate_text_spec
    return validate_text_spec(repo, spec, proof)


def bind(name, slug, *, repo, spec_path, reviewed_main_commit, evidence_path, dry_run=False):
    with state.campaign_lock(name):
        st = state.load(name)
        if st.promotion:
            raise ExistingSourceError("reuse cannot overwrite a promotion or old campaign record")
        proof = validate(st, slug, repo=repo, spec_path=spec_path,
                         reviewed_main_commit=reviewed_main_commit, evidence_path=evidence_path)
        if dt.datetime.now(dt.timezone.utc) >= st.wall_window()[1]:
            raise ExistingSourceError("unchanged-source binding cannot extend the owner hard deadline")
        if not dry_run:
            st.promotion = {"status": STATUS, "bound_utc": state.utcnow(), "source_commit": proof["source_commit"],
                            "source_applied": False, "changed_paths": [], "qualification_task": slug,
                            "reuse_proof": proof, "publication_status": "pending"}
            state.save(st)
        return {"status": STATUS, "reuse_proof": proof, "dry_run": dry_run}
