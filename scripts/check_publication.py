#!/usr/bin/env python3
"""Check public Git objects without checking out or executing the proposed source."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys


PRIVATE_FILES = {
    "STATUS.md", "BACKLOG.md", "CAMPAIGNS.md", "EXPERIENCE.md", "TASK.md", "RESULT.md",
    ".task-contract.json", "result.jsonl",
    "enginetailor/models/inkling2/testdata/inkling2-prompts.json",
    "enginetailor/models/inkling2/testdata/inkling2-reference.json",
}
PRIVATE_DIRS = (
    "runs/", "reports/", "experiments/", ".audit/", "docs/research/", "docs/storage-cleanup/",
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


def entries(revision: str) -> dict[str, str]:
    files = {}
    for record in git("ls-tree", "-r", "-z", revision).split(b"\0"):
        if record:
            metadata, name = record.split(b"\t", 1)
            mode, kind, oid = metadata.split()
            if kind != b"blob":
                raise ValueError("unreviewed submodule in public tree")
            files[os.fsdecode(name)] = oid.decode()
    return files


def families(files: dict[str, str]) -> set[str]:
    return {name.split("/")[2] for name in files
            if re.fullmatch(r"enginetailor/models/[^/]+/family\.py", name)}


def check_main(files: dict[str, str], previous: str | None) -> None:
    if ".base-source.json" in files:
        raise ValueError("main cannot be a generated base")
    if previous and families(entries(previous)) - families(files):
        raise ValueError("main loses a registered model family; retain its implementation and manifest")


def pinned_inputs(ignore: bytes) -> set[str]:
    return {line[2:] for line in ignore.decode().splitlines()
            if line.startswith("!/campaigns/") and "*" not in line}


def check_tree(files: dict, revision: str, seen: set, read, pinned: set[str]) -> None:
    for name, oid in files.items():
        if name.startswith("campaigns/") and name not in pinned:
            raise ValueError(f"{revision}: unpinned campaign record")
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
                or basename == ".env" or (basename.startswith(".env.") and basename != ".env.example")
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
    for destination, new, old in updates:
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", new) or not re.fullmatch(
                r"[0-9a-f]{40}|[0-9a-f]{64}", old):
            raise ValueError("invalid Git object ID")
        if not new.strip("0"):
            if destination == MAIN:
                raise ValueError("refusing to delete main")
            continue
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
        pins = frozenset(pinned_inputs(read(files[".gitignore"]))) if ".gitignore" in files else frozenset()
        revisions = git("rev-list", tip, *([f"^{previous}"] if previous else [])).decode().splitlines()
        for commit in [tip, *revisions]:
            if (commit, pins) in checked:
                continue
            snapshot = files if commit == tip else entries(commit)
            check_text(git("cat-file", "commit", commit), f"{commit[:12]}:commit")
            check_tree(snapshot, commit[:12], seen, read, pins)
            checked.add((commit, pins))
    print(f"Publication check passed: {len({commit for commit, _ in checked})} commits, {len(seen)} file versions.")


def install() -> None:
    configured = subprocess.run(["git", "config", "--get", "core.hooksPath"], capture_output=True)
    if configured.returncode != 1:
        raise ValueError("custom core.hooksPath: integrate the checker into your existing hook")
    hook = Path(os.fsdecode(git("rev-parse", "--git-path", "hooks/pre-push").strip()))
    hook.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_bytes()
    if hook.is_symlink() or (hook.exists() and hook.read_bytes() != source):
        raise ValueError("existing pre-push hook: review it before replacing it")
    if not hook.exists():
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
            updates.append((destination, new, old))
    with blob_reader() as read:
        check_updates(updates, read)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        reason = str(error) if isinstance(error, ValueError) else "cannot read Git objects or hook files"
        sys.exit(f"Publication blocked: {reason}")
