#!/usr/bin/env python3
"""Check public Git objects without checking out or executing the proposed source."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


PRIVATE_FILES = {
    "STATUS.md", "BACKLOG.md", "CAMPAIGNS.md", "EXPERIENCE.md", "TASK.md", "RESULT.md",
    ".task-contract.json", "result.jsonl",
    "enginetailor/models/inkling2/testdata/inkling2-prompts.json",
    "enginetailor/models/inkling2/testdata/inkling2-reference.json",
}
PRIVATE_DIRS = (
    "runs/", "reports/", "experiments/", "scratch/", ".audit/", "docs/research/", "docs/storage-cleanup/",
    "evidence/", "weights/", "model-cache/", "outputs/", ".hf-cache/", "deploy/receipts/",
)
RULES = {
    "internal repository name": r"(?i)\bEngineTailor[-_]internal\b",
    "private provider alias": r"(?i)\bclaude[-_]fable\b",
    "embedded research ledger": r"(?i)# EngineTailor experience ledger",
    "local home directory": r"/(?:Users|home)/[\w.-]+/",
    "internal volume id": r"OS-oKqEXySb",
    "shared per-user mount": r"/mnt/users/",
    "personal identifier": r"(?<![A-Za-z0-9])(?:qinhaiyan|wangxiaojian|caozhisen|wwxq"
    r"|lichangye|wanrui|claude-lsh|yusan)(?![A-Za-z0-9])",
    "GPU UUID": r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
    "internal project or machine name": r"(?i)(?<![A-Za-z0-9])(?:kersor|sm103-?m3|bw1100"
    r"|aneweave|soundmind)(?![A-Za-z])",
    # Retired product spelling of the two datacenter parts this repository now
    # addresses by compute capability. The hex guards keep sha256 digests legal.
    "retired device product name": r"(?i)(?<![0-9a-fA-F])b[23]00(?![0-9a-fA-F])",
    "unusable placeholder": r"<home>|<workdir>|<external-source>",
    "private key": r"BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?",
    "credential": r"(?<![a-zA-Z0-9_])(?:AKIA[0-9A-Z]{16}|gh[pousr]_[a-zA-Z0-9]{20,}"
    r"|github_pat_[a-zA-Z0-9_]{20,}|hf_[a-zA-Z0-9]{20,}|AIza[a-zA-Z0-9_-]{35}"
    r"|sk-[a-zA-Z0-9_-]{20,})",
}
PATTERNS = {label: re.compile(pattern) for label, pattern in RULES.items()}
FIXTURES = {
    "tests/test_capture_experiment_env.py": (
        "/home/alice/project", "/Users/bob/cache", "/mnt/private-volume/home/carol/models",
        "GPU-df8b1d78-b06c-39a2-54f0-66b9fabf3a99",
    ),
    "tests/test_measure_guard.py": ("/Users/x/",),
    "tests/test_deployment_bootstrap.py": ('assert b"BEGIN PRIVATE KEY" not in raw',),
}
POLICY_FILES = {"scripts/check_publication.py", "tests/test_release_is_scrubbed.py"}
MAIN = "refs/heads/main"
PRIVATE_REFS = ("refs/heads/task/", "refs/heads/campaign/", "refs/heads/candidate/",
                "refs/heads/archive/", "refs/tags/candidate/", "refs/tags/archive/")
BASES = {"refs/heads/base": "generic", "refs/heads/base-metal": "metal"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "--no-replace-objects", *args], stderr=subprocess.PIPE)


def check_text(data: bytes, location: str, name: str = "") -> None:
    text = data.decode("utf-8", errors="replace")
    for literal in FIXTURES.get(name, ()):
        text = text.replace(literal, "")
    if name in POLICY_FILES:
        def remove_rule(match):
            return "" if any(match[1] in rule for rule in RULES.values()) else match[0]

        text = re.sub(r'\br"([^"\n]+)"', remove_rule, text)
        for examples in FIXTURES.values():
            for example in examples:
                text = text.replace(repr(example), "").replace(f'"{example}"', "")
        text = text.replace("`" + "<" + "home>`", "")
    for label, pattern in PATTERNS.items():
        match = pattern.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            raise ValueError(f"{location}:{line}: {label}")


def entries(revision: str, *, modes=False) -> dict:
    files = {}
    for record in git("ls-tree", "-r", "-z", revision).split(b"\0"):
        if record:
            metadata, name = record.split(b"\t", 1)
            mode, kind, oid = metadata.split()
            if kind != b"blob":
                raise ValueError("unreviewed submodule in public tree")
            files[os.fsdecode(name)] = (mode.decode(), oid.decode()) if modes else oid.decode()
    return files


def families(files: dict[str, str]) -> set[str]:
    return {name.split("/")[2] for name in files
            if re.fullmatch(r"enginetailor/models/[^/]+/family\.py", name)}


def check_main(files: dict[str, str], previous: str | None) -> None:
    if ".base-source.json" in files or "target-manifest.json" in files:
        raise ValueError("main cannot be a generated base")
    if previous and families(entries(previous)) - families(files):
        raise ValueError("main loses a registered model family; retain its implementation and manifest")
    for family in families(files):
        prefix = f"enginetailor/models/{family}/"
        if not any(name.startswith(prefix) and name.endswith(".py")
                   and name not in (prefix + "family.py", prefix + "__init__.py") for name in files):
            raise ValueError("model family has no implementation beside its manifest")


def public_main() -> str | None:
    for ref in ("refs/remotes/origin/main", MAIN):
        try:
            return git("rev-parse", "--verify", ref).decode().strip()
        except subprocess.CalledProcessError:
            continue
    return None


def document(files, name, read):
    if name not in files:
        raise ValueError(f"missing {name} for generated branch")
    data = json.loads(read(files[name]))
    if not isinstance(data, dict):
        raise ValueError(f"invalid {name}")
    return data


def check_base(destination, tip, files, source, read):
    receipt = document(files, ".base-source.json", read)
    profile = BASES[destination]
    if not source or receipt.get("source_commit") != source:
        raise ValueError("regenerate the base from the reviewed public main")
    original = entries(source, modes=True)
    expected = {
        "schema_version": 2, "source_commit": source,
        "source_tree": git("rev-parse", f"{source}^{{tree}}").decode().strip(),
        "generated_files": {},
    }
    manifests = {"base-manifest.paths": "path_manifest_blob", "base-manifest.exclude": "exclude_manifest_blob"}
    if profile == "metal":
        expected["profile"] = "metal"
        manifests["base-manifest.metal"] = "metal_manifest_blob"
    inventory = set()
    for path, field in manifests.items():
        if path not in original:
            raise ValueError("missing main projection inventory")
        expected[field] = original[path][1]
        if path != "base-manifest.exclude":
            inventory.update(line.rstrip() for line in read(expected[field]).decode().splitlines()
                             if line.strip() and not line.startswith("#"))
    if set(files) != inventory:
        raise ValueError(f"{profile} base differs from the reviewed inventory")
    for name, path in (("README.md", "docs/SUBSTRATE.md"),
                       ("requirements.txt", "environments/requirements-substrate.txt")):
        if path not in original:
            raise ValueError("missing base presentation source")
        original[name] = original[path]
        expected["generated_files"][name] = {"source_path": path, "blob": original[path][1]}
    if receipt != expected:
        raise ValueError("base receipt does not match its profile or source")
    original[".base-source.json"] = ("100644", files[".base-source.json"])
    if entries(tip, modes=True) != {name: original.get(name) for name in inventory}:
        raise ValueError("base content or modes differ from reviewed main")


def check_target(destination, tip, files, read):
    manifest = document(files, "target-manifest.json", read)
    spec = document(files, "target-spec.json", read)
    if len(git("rev-list", "--parents", "-1", tip).split()) != 1:
        raise ValueError("target publication requires a parentless commit")
    records = manifest.get("files")
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("invalid target inventory")
    tree = entries(tip, modes=True)
    tree.pop("target-manifest.json")
    digest = hashlib.sha256((json.dumps(records, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
    source = manifest.get("source_commit")
    if (manifest.get("schema_version") != 1 or manifest.get("branch") != destination.removeprefix("refs/heads/")
            or not source or source != spec.get("source_commit") or "run.py" not in tree
            or manifest.get("inventory_sha256") != digest or manifest.get("file_count") != len(tree)
            or len(records) != len(tree) or [record.get("path") for record in records] != sorted(tree)
            or any(tree[record["path"]] != (record.get("mode"), record.get("git_blob")) for record in records)):
        raise ValueError("target manifest does not match the destination or exact tree")
    try:
        note = json.loads(git("notes", "--ref=enginetailor-target-qualification", "show", tip))
    except subprocess.CalledProcessError:
        raise ValueError("target requires a local hardware qualification note") from None
    if (not isinstance(note, dict) or note.get("status") != "hardware_qualified"
            or note.get("target_commit") != tip or note.get("source_commit") != source
            or not re.fullmatch(r"[0-9a-f]{64}", str(note.get("receipt_sha256", "")))):
        raise ValueError("qualification note does not bind this target and source")
    relative = note.get("receipt")
    if not isinstance(relative, str) or not relative:
        raise ValueError("target qualification receipt is missing")
    path = Path(relative)
    if (path.is_absolute() or ".." in path.parts or not path.is_file()
            or path.resolve() != Path.cwd() / path):
        raise ValueError("target qualification needs a local, regular receipt file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != note["receipt_sha256"]:
        raise ValueError("target qualification receipt changed")
    receipt = json.loads(raw)
    if (not isinstance(receipt, dict) or receipt.get("status") != "PASS"
            or receipt.get("schema") != "enginetailor.target_delivery_qualification.v1"
            or receipt.get("target_commit") != tip or receipt.get("source_commit") != source
            or receipt.get("target_branch") != manifest["branch"]
            or receipt.get("modes") != note.get("modes")):
        raise ValueError("target qualification receipt does not match the delivery")


def pinned_inputs(ignore: bytes) -> set[str]:
    return {line[2:] for line in ignore.decode().splitlines()
            if line.startswith("!/campaigns/") and "*" not in line}


def check_tree(files: dict, revision: str, seen: set, read, pinned: set[str], *,
               published_ancestor: bool = False) -> None:
    for name, oid in files.items():
        if name.startswith("campaigns/") and name not in pinned:
            raise ValueError(f"{revision}: unpinned campaign record")
        if not published_ancestor and name.lower().endswith((".log", ".draft.json")):
            raise ValueError(f"{revision}:{ascii(name)}: private record, log or draft")
        key = (name, oid)
        if key in seen:
            continue
        check_text(os.fsencode(name), f"{revision}:path")
        location = f"{revision}:{ascii(name)}"
        basename = name.rsplit("/", 1)[-1]
        if (name in PRIVATE_FILES or name.startswith(PRIVATE_DIRS)
                or (name.startswith("environments/environment-")
                    and name != "environments/environment-anchors.yml")
                or (name.startswith("tasks/") and not re.fullmatch(r"tasks/TEMPLATE(?:\.\w+)?\.md", name))
                or basename.lower() in {".netrc", ".npmrc", ".pypirc", ".env"}
                or (basename.lower().startswith(".env.") and basename.lower() != ".env.example")
                or name.lower().endswith((".p12", ".pfx", ".nsys-rep", ".ncu-rep"))
                or any(part.endswith((".trace", ".gputrace")) for part in name.lower().split("/"))
                or name.lower().endswith((".safetensors", ".gguf", ".ckpt", ".pth", ".pt"))):
            raise ValueError(f"{location}: private record, configuration or model weights")
        check_text(read(oid), location, name)
        seen.add(key)


@contextmanager
def blob_reader():
    with subprocess.Popen(
        ["git", "--no-replace-objects", "cat-file", "--batch"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        def read(oid: str) -> bytes:
            process.stdin.write(oid.encode() + b"\n")
            process.stdin.flush()
            header = process.stdout.readline().split()
            if len(header) != 3 or header[1] != b"blob":
                raise ValueError("missing Git blob")
            size = int(header[2])
            if size > 100 * 1024 * 1024:
                raise ValueError("oversized Git blob; keep large artifacts outside Git")
            data = process.stdout.read(size)
            if len(data) != size or process.stdout.read(1) != b"\n":
                raise ValueError("incomplete Git blob")
            return data

        yield read
        process.stdin.close()
        if process.wait():
            raise ValueError("Git object scan failed")


def check_updates(updates, read) -> None:
    checked = set()
    seen = set()
    baseline = public_main()
    # A fresh review ref includes the full public history. Only commits already
    # reachable from the fetched release branches can use their old inventory.
    release_refs = git("for-each-ref", "--format=%(objectname)", "refs/remotes/origin/main",
                       "refs/remotes/origin/base", "refs/remotes/origin/base-metal").splitlines()
    published = set()
    released_pins = set()
    if release_refs:
        published.update(git("rev-list", *release_refs).decode().splitlines())
        # Older releases used wildcard patterns. Admit only paths explicitly
        # listed at some point in the fetched history, never the wildcard.
        for entry in git("rev-list", "--objects", *release_refs, "--", ".gitignore").splitlines():
            oid, _, path = entry.partition(b" ")
            if path == b".gitignore":
                released_pins.update(pinned_inputs(read(oid.decode())))
    outgoing_main = next((new for dest, new, _ in updates if dest == MAIN), None)
    for destination, new, old in updates:
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", new) or not re.fullmatch(
                r"[0-9a-f]{40}|[0-9a-f]{64}", old):
            raise ValueError("invalid Git object ID")
        if not new.strip("0"):
            if destination == MAIN:
                raise ValueError("refusing to delete main")
            continue
        if destination.startswith(PRIVATE_REFS) or destination.startswith("refs/notes/"):
            raise ValueError("private experiment ref; publish only a reviewed delta")
        check_text(os.fsencode(destination), "ref name")
        if git("rev-parse", "--is-shallow-repository").strip() != b"false":
            raise ValueError("fetch the full history before publishing")
        while git("cat-file", "-t", new).strip() == b"tag":
            tag = git("cat-file", "tag", new)
            check_text(tag, f"{new[:12]}:tag")
            new = tag.splitlines()[0].split()[1].decode()
        tip = git("rev-parse", "--verify", f"{new}^{{commit}}").strip().decode()
        previous = None
        if old.strip("0"):
            try:
                previous = git("rev-parse", "--verify", f"{old}^{{commit}}").strip().decode()
            except subprocess.CalledProcessError:
                if destination == MAIN:
                    raise ValueError("fetch the previous main tip before publishing") from None
        files = entries(tip)
        if destination == MAIN:
            check_main(files, previous)
        elif destination in BASES:
            check_base(destination, tip, files, outgoing_main or baseline, read)
        elif destination.startswith("refs/heads/target/"):
            check_target(destination, tip, files, read)
        pins = frozenset(pinned_inputs(read(files[".gitignore"]))) if ".gitignore" in files else frozenset()
        authority = previous if destination == MAIN and previous else baseline
        if pins and authority:
            trusted = entries(authority)
            approved = pinned_inputs(read(trusted[".gitignore"])) if ".gitignore" in trusted else set()
            if pins - approved:
                raise ValueError("new campaign exceptions are not allowed; use a reviewed target fixture")
        revisions = git("rev-list", tip, *([f"^{previous}"] if previous else [])).decode().splitlines()
        for commit in [tip, *revisions]:
            historical = commit != tip and commit in published
            key = (commit, pins, historical)
            if key in checked:
                continue
            snapshot = files if commit == tip else entries(commit)
            allowed = pins | released_pins if historical else pins
            check_text(git("cat-file", "commit", commit), f"{commit[:12]}:commit")
            check_tree(snapshot, commit[:12], seen, read, allowed, published_ancestor=historical)
            checked.add(key)
    print(f"Publication check passed: {len({key[0] for key in checked})} commits, {len(seen)} file versions.")


def install() -> None:
    configured = subprocess.run(["git", "config", "--get", "core.hooksPath"], capture_output=True)
    if configured.returncode != 1:
        raise ValueError("custom core.hooksPath: integrate the checker into your existing hook")
    hook = Path(os.fsdecode(git("rev-parse", "--git-path", "hooks/pre-push").strip()))
    hook.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_bytes()
    if hook.is_symlink() or (hook.exists() and not hook.is_file()):
        raise ValueError("existing pre-push hook: review it before replacing it")
    if hook.exists() and hook.read_bytes() != source:
        installed = git("hash-object", "--no-filters", "--", str(hook)).strip()
        versions = git("rev-list", "--objects", "HEAD", "--", "scripts/check_publication.py")
        if installed + b" scripts/check_publication.py" not in versions.splitlines():
            raise ValueError("existing pre-push hook: review it before replacing it")
        with tempfile.TemporaryDirectory(dir=hook.parent) as folder:
            replacement = Path(folder) / hook.name
            replacement.write_bytes(source)
            replacement.chmod(0o755)
            replacement.replace(hook)
    elif not hook.exists():
        with hook.open("xb") as output:
            output.write(source)
    hook.chmod(0o755)
    print("Publication check installed for this clone.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install", action="store_true")
    mode.add_argument("--pre-push", action="store_true")
    mode.add_argument("--range", nargs=3, metavar=("DESTINATION", "NEW", "OLD"))
    args = parser.parse_args(["--pre-push"] if Path(sys.argv[0]).name == "pre-push" else None)
    if args.install:
        install()
        return
    elif args.range:
        updates = [args.range]
    else:
        updates = []
        for line in sys.stdin:
            local, new, destination, old = line.split()
            if local == "HEAD":
                local = git("rev-parse", "--symbolic-full-name", "HEAD").decode().strip()
            if new.strip("0") and local.startswith(PRIVATE_REFS):
                raise ValueError("private experiment source; prepare a clean review branch")
            updates.append((destination, new, old))
    with blob_reader() as read:
        check_updates(updates, read)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        reason = str(error) if isinstance(error, ValueError) else "cannot read Git objects or hook files"
        sys.exit(f"Publication blocked: {reason}")
