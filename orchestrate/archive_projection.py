"""Project compact evidence using an exact, committed controller retention spec.

This only omits explicitly bound diagnostic NPZ tensors or typed native Metal
capture blobs from the Git copy. Schema1 remains NPZ-only; schema2 requires an
explicit kind for every artifact and restricts capture blobs to bundle members.
Schema3 additionally admits exact typed MTLBuffer resource snapshots, while
keeping capture sidecars and all other evidence under the ordinary limits.
Schema4 adds a diagnostic Metal dispatch observer library with its exact retained
same-stem Objective-C producer. This never admits a binary to Git or runtime.
Schema5 adds named diagnostic JSON/dispatch streams with checked compact summaries
and retained producer source. Only repeated array descriptors or dispatch records
are omitted; timings, answers, provenance and non-dispatch output remain in Git.
Both original and external bytes are verified; neither is moved or removed.
All other evidence retains the existing intake and size-limit policy.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

from archive_intake import Retention, classify_evidence_path


class ProjectionError(ValueError):
    pass


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if result.returncode:
        raise ProjectionError(f"cannot verify Git authority: {result.stderr.decode().strip()}")
    return result.stdout.decode().strip()


def absolute(raw: object) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ProjectionError("path must be a nonempty canonical absolute string")
    p = Path(raw)
    if not p.is_absolute() or str(p) != raw or os.path.normpath(raw) != raw:
        raise ProjectionError(f"noncanonical absolute path: {raw!r}")
    if p.resolve(strict=True) != p:
        raise ProjectionError(f"symlink path is forbidden: {p}")
    return p


def relative(raw: object) -> PurePosixPath:
    if not isinstance(raw, str) or not raw:
        raise ProjectionError("source path must be a nonempty relative string")
    p = PurePosixPath(raw)
    if p.is_absolute() or str(p) != raw or any(x in {".", ".."} for x in p.parts):
        raise ProjectionError(f"noncanonical relative path: {raw!r}")
    return p


def checked_file(path: Path, expected_hash: object, size: object = None) -> None:
    absolute(str(path))
    if not path.is_file():
        raise ProjectionError(f"not a regular file: {path}")
    if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ProjectionError(f"invalid digest for {path}")
    if size is not None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ProjectionError(f"invalid byte size for {path}")
        if path.stat().st_size != size:
            raise ProjectionError(f"byte size mismatch: {path}")
    if digest(path) != expected_hash:
        raise ProjectionError(f"digest mismatch: {path}")


def inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


DIAGNOSTIC_KINDS = {"diagnostic_arm_json", "diagnostic_capture_json", "metal_dispatch_stream"}


def diagnostic_json_payload(source: Path, kind: str, head: str, producer_hash: str) -> dict:
    """Derive a lossless summary except for repeated tensor array descriptors."""
    payload = json.loads(source.read_text())
    binding = payload.get("binding") if isinstance(payload, dict) else None
    if (not isinstance(binding, dict) or binding.get("commit") != head
            or binding.get("script_sha256") != producer_hash):
        raise ProjectionError("diagnostic JSON must bind candidate and retained producer")
    if kind == "diagnostic_arm_json":
        if (type(payload.get("arm_index")) is not int
                or payload["arm_index"] != int(source.stem.removeprefix("arm-"))
                or type(payload.get("observer_enabled")) is not bool):
            raise ProjectionError("diagnostic arm identity does not match filename")
        groups = [payload.get("warmup"), payload.get("samples")]
    else:
        records = payload.get("records")
        if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
            raise ProjectionError("diagnostic capture requires records")
        groups = [[r.get(side) for r in records] for side in ("input", "output")]
    descriptor_fields = {"shape", "dtype", "full_value_fp32_sha256", "nonfinite_count", "host_owns_data"}
    for rows in groups:
        if not isinstance(rows, list) or not rows:
            raise ProjectionError("diagnostic JSON requires nonempty record lists")
        for row in rows:
            arrays = row.get("arrays") if isinstance(row, dict) else None
            if (not isinstance(arrays, dict) or not arrays
                    or not all(isinstance(v, dict) and set(v) == descriptor_fields for v in arrays.values())):
                raise ProjectionError("only typed tensor array descriptors may leave compact JSON")
            for descriptor in arrays.values():
                shape = descriptor["shape"]
                dtype = descriptor["dtype"]
                known_dtypes = {"bool", "bool_", "uint8", "uint16", "uint32", "uint64",
                                "int8", "int16", "int32", "int64", "float16", "float32",
                                "float64", "bfloat16", "complex64", "complex128"}
                if (not isinstance(shape, list) or len(shape) > 64
                        or not all(type(dimension) is int and dimension >= 0 for dimension in shape)
                        or not isinstance(dtype, str) or len(dtype) > 64
                        or dtype.removeprefix("mlx.core.") not in known_dtypes
                        or not isinstance(descriptor["full_value_fp32_sha256"], str)
                        or not re.fullmatch(r"[0-9a-f]{64}", descriptor["full_value_fp32_sha256"])
                        or type(descriptor["nonfinite_count"]) is not int or descriptor["nonfinite_count"] < 0
                        or type(descriptor["host_owns_data"]) is not bool):
                    raise ProjectionError("tensor array descriptor values must have bounded strict types")
            del row["arrays"]
    return payload


def dispatch_stream_payload(source: Path, arm_path: str, arm_hash: str) -> dict:
    """Retain all markers; permit only the native observer's bounded text grammar."""
    counts = Counter()
    markers = []
    patterns = (
        r"OBS_(?:GROUPS|THREADS) [0-9]+ [0-9]+ [0-9]+ TG [0-9]+ [0-9]+ [0-9]+ PIPELINE [A-Za-z0-9_]+",
        r"OBS_BYTES [0-9]+ [0-9]+ [0-9a-f]+",
    )
    with source.open() as stream:
        for line in stream:
            line = line.removesuffix("\n")
            if any(re.fullmatch(pattern, line) for pattern in patterns):
                counts[line.split()[0]] += 1
            elif re.fullmatch(r"(?:OBSERVER INSTALLED [A-Za-z0-9_]+|PHASE_(?:BEGIN|END) (?:warmup|samples)|CALL_(?:BEGIN|END) (?:warmup|samples) [0-9]+)", line):
                markers.append(line)
            else:
                raise ProjectionError("dispatch stream contains unrecognized non-diagnostic output")
    if not counts or not markers:
        raise ProjectionError("dispatch stream requires native records and retained phase markers")
    return {"arm_json_path": arm_path, "arm_json_sha256": arm_hash,
            "record_counts": dict(counts), "markers": markers}


def project(*, repo: Path, worktree: Path, slug: str, base: str, head: str,
            spec_path: Path, destination: Path, max_bytes: int,
            max_file_bytes: int) -> dict:
    repo = absolute(str(repo))
    worktree = absolute(str(worktree))
    spec_path = absolute(str(spec_path))
    if git(repo, "branch", "--show-current") != "main":
        raise ProjectionError("retention authority must be read from canonical main")
    raw = spec_path.read_bytes()
    data = json.loads(raw)
    fields = {"schema_version", "campaign", "slug", "worktree", "base_commit",
              "candidate_commit", "task_sha256", "contract_sha256",
              "retain_local_originals", "metadata_files", "artifacts", "external_root"}
    if (not isinstance(data, dict) or set(data) != fields
            or type(data["schema_version"]) is not int or data["schema_version"] not in {1, 2, 3, 4, 5}):
        raise ProjectionError("invalid retention spec schema")
    campaign = data["campaign"]
    if not isinstance(campaign, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", campaign) or ".." in campaign:
        raise ProjectionError("invalid campaign name")
    authority_path = f"campaigns/{campaign}/archive-retention/{slug}.json"
    if spec_path != repo / authority_path:
        raise ProjectionError("spec must occupy the exact controller campaign path")
    authority = git(repo, "rev-parse", "refs/heads/main^{commit}")
    committed = subprocess.run(["git", "-C", str(repo), "show", f"{authority}:{authority_path}"], capture_output=True)
    if committed.returncode or committed.stdout != raw:
        raise ProjectionError("retention spec must match committed main bytes")
    if (data["slug"] != slug or data["worktree"] != str(worktree)
            or data["base_commit"] != base or data["candidate_commit"] != head
            or data["retain_local_originals"] is not True):
        raise ProjectionError("retention spec does not bind this exact task/base/candidate")
    if not re.fullmatch(r"[0-9a-f]{40}", base) or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ProjectionError("retention requires complete commit pins")
    checked_file(worktree / "TASK.md", data["task_sha256"])
    checked_file(worktree / ".task-contract.json", data["contract_sha256"])
    if (git(worktree, "rev-parse", "HEAD^{commit}") != head
            or git(repo, "rev-parse", f"refs/heads/task/{slug}^{{commit}}") != head
            or (worktree / ".task-base").read_text().strip() != base):
        raise ProjectionError("task ref/base moved")
    roots = [p for p in (worktree / "evidence", worktree / "runs" / slug) if p.exists()]
    registered = [Path(line.removeprefix("worktree ")).resolve() for line in
                  git(repo, "worktree", "list", "--porcelain").splitlines()
                  if line.startswith("worktree ")]
    forbidden_roots = [repo, worktree, *registered]
    external_root = absolute(data["external_root"])
    if not external_root.is_dir() or any(inside(external_root, root) for root in forbidden_roots):
        raise ProjectionError("external root must be outside all Git worktrees")
    if any((parent / ".git").exists() for parent in (external_root, *external_root.parents)):
        raise ProjectionError("external root is inside a Git repository")

    def source_file(raw_path: object) -> Path:
        p = worktree / relative(raw_path)
        if not any(inside(p, root) for root in roots):
            raise ProjectionError(f"source outside exact evidence roots: {p}")
        absolute(str(p))
        return p

    metadata = data["metadata_files"]
    if not isinstance(metadata, list) or not metadata:
        raise ProjectionError("producer/manifest/reproduction metadata must be bound")
    metadata_paths = set()
    for entry in metadata:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ProjectionError("invalid metadata binding")
        p = source_file(entry["path"])
        if p in metadata_paths:
            raise ProjectionError("duplicate metadata binding")
        metadata_paths.add(p)
        checked_file(p, entry["sha256"])
        text_suffixes = {".json", ".py", ".md", ".log", ".txt"}
        if data["schema_version"] >= 4:
            text_suffixes.add(".m")
        if p.suffix.casefold() not in text_suffixes:
            raise ProjectionError("metadata must remain compact text evidence")

    artifacts = data["artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise ProjectionError("artifacts must be a nonempty exact binding list")
    omit: dict[Path, dict] = {}
    external_paths = set()
    diagnostic_dependencies = {}
    for entry in artifacts:
        kind = entry.get("kind", "diagnostic_npz") if isinstance(entry, dict) else None
        artifact_fields = {"source_path", "external_path", "size_bytes", "sha256", "producer", "reproduction", "reason"}
        if data["schema_version"] >= 2:
            artifact_fields.add("kind")
        if data["schema_version"] >= 4 and kind == "metal_dispatch_observer_library":
            artifact_fields.update({"source_code_path", "source_code_sha256"})
        if data["schema_version"] == 5 and isinstance(kind, str) and kind in DIAGNOSTIC_KINDS:
            artifact_fields.update({"source_code_path", "source_code_sha256", "summary_path", "summary_sha256"})
            if kind == "metal_dispatch_stream":
                artifact_fields.update({"arm_json_path", "arm_json_sha256", "observer_source_path", "observer_source_sha256"})
        if not isinstance(entry, dict) or set(entry) != artifact_fields:
            raise ProjectionError("invalid raw artifact binding")
        allowed_kinds = {"diagnostic_npz", "metal_capture_blob"}
        if data["schema_version"] >= 3:
            allowed_kinds.add("metal_capture_buffer")
        if data["schema_version"] >= 4:
            allowed_kinds.add("metal_dispatch_observer_library")
        if data["schema_version"] == 5:
            allowed_kinds.update(DIAGNOSTIC_KINDS)
        if not isinstance(kind, str) or kind not in allowed_kinds:
            raise ProjectionError("unsupported raw artifact kind")
        for field in ("producer", "reproduction", "reason"):
            if not isinstance(entry[field], str) or not entry[field].strip():
                raise ProjectionError(f"raw artifact binding needs {field}")
        source = source_file(entry["source_path"])
        rel = source.relative_to(worktree)
        if kind in DIAGNOSTIC_KINDS:
            pattern = {"diagnostic_arm_json": r"arm-[0-9]{2}[.]json",
                       "diagnostic_capture_json": r"capture(?:-partial)?[.]json",
                       "metal_dispatch_stream": r"arm-[0-9]{2}[.]log"}[kind]
            if rel.parts[:2] != ("runs", slug) or len(rel.parts) != 3 or not re.fullmatch(pattern, source.name):
                raise ProjectionError("diagnostic streams require exact direct task-run filenames")
            for field in ("source_code", "summary"):
                p = source_file(entry[field + "_path"])
                if p not in metadata_paths or p.parent != source.parent:
                    raise ProjectionError("diagnostic producer and summary must be retained task-run metadata")
                checked_file(p, entry[field + "_sha256"])
                diagnostic_dependencies[p] = entry[field + "_sha256"]
            producer = worktree / entry["source_code_path"]
            summary = worktree / entry["summary_path"]
            if producer.suffix != ".py" or summary != source.with_suffix(source.suffix + ".summary.json"):
                raise ProjectionError("diagnostic requires Python producer and exact same-stem summary")
            if kind == "metal_dispatch_stream":
                arm = source_file(entry["arm_json_path"])
                observer = source_file(entry["observer_source_path"])
                if arm != source.with_suffix(".json") or observer not in metadata_paths or observer.suffix != ".m":
                    raise ProjectionError("dispatch stream requires same-stem arm and retained native producer")
                checked_file(arm, entry["arm_json_sha256"])
                checked_file(observer, entry["observer_source_sha256"])
                diagnostic_dependencies.update({arm: entry["arm_json_sha256"], observer: entry["observer_source_sha256"]})
                arm_payload = diagnostic_json_payload(arm, "diagnostic_arm_json", head, entry["source_code_sha256"])
                if (arm_payload["observer_enabled"] is not True
                        or arm_payload["binding"].get("observer_source_sha256") != entry["observer_source_sha256"]):
                    raise ProjectionError("dispatch stream must bind enabled native observer producer")
                payload = dispatch_stream_payload(source, entry["arm_json_path"], entry["arm_json_sha256"])
            else:
                payload = diagnostic_json_payload(source, kind, head, entry["source_code_sha256"])
            expected = {"schema_version": 1, "source_path": entry["source_path"],
                        "source_sha256": entry["sha256"], "payload": payload}
            if json.dumps(json.loads(summary.read_text()), sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ProjectionError("diagnostic summary must preserve exact compact payload")
        elif not (rel.parts[0] == "evidence" or rel.parts[:3] == ("runs", slug, "evidence")):
            raise ProjectionError("raw artifacts must occupy the exact diagnostic evidence subtree")
        if kind == "diagnostic_npz" and source.suffix != ".npz":
            raise ProjectionError("diagnostic_npz requires a reviewed raw NPZ tensor")
        if kind == "metal_dispatch_observer_library":
            evidence_relative = rel.parts[1:] if rel.parts[0] == "evidence" else rel.parts[3:]
            if (len(evidence_relative) != 1
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*_observer[.]dylib", source.name)):
                raise ProjectionError("observer library requires a direct diagnostic *_observer.dylib")
            producer = source_file(entry["source_code_path"])
            if producer != source.with_suffix(".m") or producer not in metadata_paths:
                raise ProjectionError("observer library requires retained same-stem Objective-C source metadata")
            checked_file(producer, entry["source_code_sha256"])
        if kind in {"metal_capture_blob", "metal_capture_buffer"}:
            evidence_relative = rel.parts[1:] if rel.parts[0] == "evidence" else rel.parts[3:]
            member_pattern = (r"[0-9A-F]{16}" if kind == "metal_capture_blob" else
                              r"MTLBuffer-(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)")
            if (len(evidence_relative) != 2
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*[.]gputrace", evidence_relative[0])
                    or not re.fullmatch(member_pattern, evidence_relative[1])):
                raise ProjectionError(f"{kind} requires one direct typed member of a diagnostic.gputrace bundle")
        external = absolute(entry["external_path"])
        if not inside(external, external_root) or any(inside(external, root) for root in forbidden_roots):
            raise ProjectionError("external artifact must be outside all Git worktrees")
        if source in omit or external in external_paths:
            raise ProjectionError("duplicate raw artifact binding")
        checked_file(source, entry["sha256"], entry["size_bytes"])
        checked_file(external, entry["sha256"], entry["size_bytes"])
        omit[source] = entry
        external_paths.add(external)

    selected = []
    targets = set()
    evidence_bytes = 0
    transient = 0
    for root in roots:
        for source in sorted(root.rglob("*")):
            absolute(str(source))  # rejects symlink files AND directory aliases
            if source.is_dir():
                continue
            if not source.is_file():
                raise ProjectionError(f"nonregular evidence: {source}")
            if source in omit:
                continue
            relative_path = source.relative_to(root)
            retention = classify_evidence_path(relative_path)
            if retention is Retention.DISCARD:
                transient += 1
                continue
            if retention is Retention.EXTERNAL:
                raise ProjectionError(f"external-only evidence is not bound: {source}")
            size = source.stat().st_size
            if size > max_file_bytes:
                raise ProjectionError(f"evidence file exceeds per-file archive limit {max_file_bytes} bytes: {source}")
            target = Path("evidence") / relative_path
            if target in targets:
                raise ProjectionError(f"overlapping evidence roots collide: {target}")
            targets.add(target)
            evidence_bytes += size
            selected.append((source, target, digest(source), size))
    if not metadata_paths <= {source for source, _, _, _ in selected}:
        raise ProjectionError("all bound metadata must be retained in the compact archive")
    receipt = {"schema_version": data["schema_version"], "campaign": campaign, "slug": slug,
               "base_commit": base, "candidate_commit": head,
               "authority_commit": authority, "spec_path": authority_path,
               "spec_sha256": hashlib.sha256(raw).hexdigest(),
               "retain_local_originals": True,
               "external_artifacts": artifacts,
               "external_bytes": sum(e["size_bytes"] for e in artifacts),
               "selected_evidence_bytes": evidence_bytes,
               "transient_files_omitted": transient,
               "selected_files": [{"path": str(t), "sha256": h, "size_bytes": n}
                                  for _, t, h, n in selected]}
    receipt_bytes = (json.dumps(receipt, indent=2) + "\n").encode()
    # Metadata is also bounded. External raw bytes alone are exempted.
    total = evidence_bytes + len(raw) + len(receipt_bytes)
    if len(raw) > max_file_bytes or len(receipt_bytes) > max_file_bytes:
        raise ProjectionError("retention metadata exceeds per-file archive limit")
    if total > max_bytes:
        raise ProjectionError(f"selected worker evidence is {total} bytes; aggregate archive limit is {max_bytes}")
    if destination.exists():
        raise ProjectionError("archive destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".archive-projection-", dir=destination.parent) as td:
        stage = Path(td) / "payload"
        stage.mkdir()
        for source, target, expected_hash, size in selected:
            copied = stage / target
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, copied)
            checked_file(copied, expected_hash, size)
            checked_file(source, expected_hash, size)
        for source, entry in omit.items():
            checked_file(source, entry["sha256"], entry["size_bytes"])
            checked_file(Path(entry["external_path"]), entry["sha256"], entry["size_bytes"])
            if entry.get("kind") == "metal_dispatch_observer_library":
                checked_file(worktree / entry["source_code_path"], entry["source_code_sha256"])
        for source, expected_hash in diagnostic_dependencies.items():
            checked_file(source, expected_hash)
        if spec_path.read_bytes() != raw or git(repo, "rev-parse", "refs/heads/main^{commit}") != authority:
            raise ProjectionError("retention authority moved during projection")
        (stage / "ARCHIVE-RETENTION-SPEC.json").write_bytes(raw)
        (stage / "EXTERNAL-RETENTION.json").write_bytes(receipt_bytes)
        stage.rename(destination)
    return receipt


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "worktree", "spec", "destination"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("slug", "base", "head"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--max-bytes", required=True, type=int)
    p.add_argument("--max-file-bytes", required=True, type=int)
    args = p.parse_args()
    try:
        receipt = project(repo=args.repo, worktree=args.worktree, slug=args.slug,
                          base=args.base, head=args.head, spec_path=args.spec,
                          destination=args.destination, max_bytes=args.max_bytes,
                          max_file_bytes=args.max_file_bytes)
    except (ValueError, OSError) as exc:
        p.exit(1, f"FATAL: archive retention: {exc}\n")
    print(receipt["selected_evidence_bytes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
