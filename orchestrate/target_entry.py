"""Portable target entry; published byte-for-byte as run.py, never an engine."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def verify(root):
    manifest = json.loads((root / "target-manifest.json").read_text())
    entries = manifest["files"]
    canonical = (json.dumps(entries, indent=2, sort_keys=True) + "\n").encode()
    if hashlib.sha256(canonical).hexdigest() != manifest["inventory_sha256"]:
        raise ValueError("target inventory digest mismatch")
    for item in entries:
        raw = root / item["path"]
        path = raw.resolve()
        if not path.is_relative_to(root) or raw.is_symlink() or not path.is_file():
            raise ValueError(f"invalid target file: {item['path']}")
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != item["git_blob"]:
            raise ValueError(f"target file changed: {item['path']}")
    # Extra Python/native source could shadow a declared import despite valid blobs.
    expected = {item["path"] for item in entries}
    for path in root.rglob("*"):
        if any(p in {".git", ".venv", "__pycache__"} for p in path.relative_to(root).parts):
            continue
        if path.is_file() and path.suffix in {".py", ".so", ".dylib", ".metal"} and path.relative_to(root).as_posix() not in expected:
            raise ValueError(f"unmanifested runtime source: {path.relative_to(root)}")
    return manifest


def command(spec, action, python):
    if action in {"gate", "control", "bench"}:
        key = {"gate": "gate_command", "control": "control_command", "bench": "benchmark_command"}[action]
        argv = shlex.split(spec[key])
        if argv[0] not in {"python", "python3", "{python}"}:
            raise ValueError("target commands must use the selected Python environment")
        argv[0] = python
        return argv
    return [python if a == "{python}" else a for a in spec["delivery"]["commands"][action]]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run this exact qualified target; model, precision and implementation are pinned.")
    parser.add_argument("action", choices=("prepare", "check", "infer", "gate", "control", "bench", "status", "verify-source"))
    parser.add_argument("--snapshot", type=Path, help="complete local pinned weights; never downloaded")
    parser.add_argument("--mode", help="one of this delivery's manifest-pinned public modes")
    parser.add_argument("--auxiliary-snapshot", "--draft-snapshot", dest="auxiliary_snapshot", type=Path,
                        help="complete local pinned auxiliary weights; never downloaded")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt", help="one real question")
    group.add_argument("--questions", type=Path, help="real-question JSON suite; fixed generation settings")
    parser.add_argument("--output", type=Path, help="JSON answer record outside the immutable source")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    spec = json.loads((root / "target-spec.json").read_text())
    verify(root)
    delivery = spec["delivery"]
    if delivery["schema_version"] == 1:
        if args.mode is not None or args.auxiliary_snapshot is not None:
            parser.error("this delivery has one fixed implementation and no auxiliary checkpoint")
        mode = None
    else:
        if delivery["schema_version"] != 2:
            parser.error("unsupported delivery contract")
        mode = args.mode or delivery["modes"]["default"]
        if mode not in delivery["modes"]["supported"]:
            parser.error("mode is outside this delivery's qualified support")
        if args.action in {"prepare", "status", "verify-source"} and (args.mode or args.auxiliary_snapshot):
            parser.error("mode and auxiliary weights are only valid for hardware actions")
    if args.action == "verify-source":
        print("SOURCE PASS")
        return 0
    if args.action == "status":
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
        note = subprocess.run(["git", "notes", "--ref=enginetailor-target-qualification", "show", head.stdout.strip()],
                              cwd=root, text=True, capture_output=True)
        print(note.stdout if note.returncode == 0 else json.dumps({"status": "unverified_here", "target_commit": head.stdout.strip(),
              "instruction": "Fetch qualification notes or run the main repository's qualify-target command."}), end="\n")
        return 0
    if args.action == "prepare":
        if args.prompt or args.questions or args.output:
            parser.error("prompt/questions/output are only valid for infer")
        if "prepare" not in spec["delivery"]["commands"]:
            parser.error("this target needs no native preparation")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONNOUSERSITE="1",
                   ENGINETAILOR_TARGET_SPEC=str(root / "target-spec.json"))
        env.pop("PYTHONPATH", None)
        result = subprocess.run(command(spec, "prepare", sys.executable), cwd=root, env=env)
        verify(root)
        return result.returncode
    if args.action == "infer" and not (args.prompt or args.questions):
        parser.error("infer requires --prompt or --questions")
    if args.action != "infer" and (args.prompt or args.questions or args.output):
        parser.error("prompt/questions/output are only valid for infer")
    if args.output and args.output.expanduser().resolve().is_relative_to(root):
        parser.error("write answer records outside the immutable target source")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    for key in ("ENGINETAILOR_TARGET_MODE", "ENGINETAILOR_TARGET_AUXILIARY_DIR",
                "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT", "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT"):
        env.pop(key, None)
    if mode is not None:
        env["ENGINETAILOR_TARGET_MODE"] = mode
        if args.auxiliary_snapshot is not None:
            env["ENGINETAILOR_TARGET_AUXILIARY_DIR"] = str(args.auxiliary_snapshot.expanduser().resolve())
    else:
        env.pop("ENGINETAILOR_TARGET_AUXILIARY_DIR", None)
    env["ENGINETAILOR_TARGET_SPEC"] = str(root / "target-spec.json")
    if args.snapshot:
        env["ENGINETAILOR_MODEL_DIR"] = str(args.snapshot.expanduser().resolve())
    if not env.get("ENGINETAILOR_MODEL_DIR"):
        parser.error("set --snapshot or ENGINETAILOR_MODEL_DIR to the pinned local weights")
    cmd = command(spec, args.action, sys.executable)
    for flag, value in (("--prompt", args.prompt), ("--questions", args.questions), ("--output", args.output)):
        if value is not None:
            cmd += [flag, str(value.resolve() if isinstance(value, Path) else value)]
    resource = spec["delivery"]["resource"]
    if resource["kind"] == "lock":
        lock = Path(os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", resource["lock"])).expanduser()
        lock.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "orchestrate.lock_run", "--lock", str(lock), "--", *cmd]
    elif resource["kind"] == "broker":
        from orchestrate.campaign.broker import command as broker_command
        cmd = broker_command(env, label="target-" + args.action, mode="exclusive",
                             queue_timeout=resource["queue_timeout"], run_timeout=resource["run_timeout"], cwd=root, argv=cmd)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        raise ValueError("unsupported accelerator admission policy")
    result = subprocess.run(cmd, cwd=root, env=env)
    verify(root)
    return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"target: {exc}", file=sys.stderr)
        raise SystemExit(1)
