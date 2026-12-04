#!/usr/bin/env python3
"""Rebuild the Clef protocol bootstrap manifests that cannot be recovered from Git.

The M4 campaign's ``bootstrap/`` directory lived inside ``DATA_ROOT`` and was
lost with it.  Three of its files are pure functions of the running lane
environment and the local snapshot, so they can be regenerated without the
device:

* ``environment.json`` - the pinned interpreter, installed distribution
  payloads and hardware identity that ``protocol_contract.validate_environment``
  re-checks before the gate runs;
* ``requirements.lock.txt`` - the same distributions as ``name==version``;
* ``snapshot-inventory.json`` - the runtime-affecting files under the snapshot.

Regenerating them necessarily produces new bytes, because the originals were
frozen on the M4 on 2026-10-18 and are gone.  The regenerated files are
candidates for an owner-reviewed ``BINDINGS`` re-bind: nothing here weakens the
gate or claims the old SHA-256 values.

The snapshot-inventory filter mirrors ``validate_environment`` exactly (all
regular files except ``.cache`` and ``__pycache__`` parts); the generator also
reports files that are not in ``snapshot_contract.ASSETS`` and pinned assets
whose size changed, so a snapshot that drifted after the freeze is visible.

Usage::

    # write the three manifests under DATA_ROOT (run under the lane venv)
    $ET_DATA_ROOT/clef-m4-ane-env/bin/python \
        scripts/clef_bootstrap_manifests.py build --protocol m4

    # re-check existing manifests against this interpreter and snapshot
    $ET_DATA_ROOT/clef-m4-ane-env/bin/python \
        scripts/clef_bootstrap_manifests.py verify --protocol m4

``build`` refuses to replace a different existing file unless ``--replace`` is
given, and refuses to pin the system interpreter.  ``verify`` reads only; it
performs the same field checks as ``validate_environment`` but does not require
the files to match the stale pinned hashes.  Exit codes: 0 on success, 1 when
verification finds a problem or a target file is missing, 2 for usage errors.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from enginetailor.models.clef_flash.protocol_contract import PROTOCOLS  # noqa: E402
from enginetailor.models.clef_flash.snapshot_contract import ASSETS  # noqa: E402

EXCEPTIONS = (".cache/**", "__pycache__/**")
SCHEMA_ENVIRONMENT = "enginetailor.clef_environment.v1"
CHUNK = 8 * 1024 * 1024


@dataclass(frozen=True)
class Written:
    """One manifest written by ``build``."""

    relative: str
    path: Path
    sha256: str
    pinned: str | None


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(CHUNK), b""):
            value.update(part)
    return value.hexdigest()


def normalize(name: str) -> str:
    """PEP 503 normalized distribution name, the form a requirements lock uses."""
    return re.sub(r"[-_.]+", "-", name).lower()


def sysctl_hardware() -> str:
    return subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.physicalcpu"], text=True)


def package_payloads(prefix: Path) -> dict[str, dict]:
    """Installed distributions and every in-prefix runtime file they own."""
    prefix = prefix.resolve()
    packages: dict[str, dict] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        payloads = {}
        for relative in distribution.files or ():
            path = Path(distribution.locate_file(relative)).resolve()
            if path.suffix == ".pyc" or "__pycache__" in path.parts or not path.is_file():
                continue
            if prefix not in path.parents:
                raise ValueError(f"installed payload escapes the pinned prefix: {path}")
            payloads[str(path.relative_to(prefix))] = {
                "size": path.stat().st_size, "sha256": digest(path)}
        packages[name] = {"version": distribution.version, "files": payloads}
    return packages


def environment_manifest(prefix: Path, executable: Path, packages: dict[str, dict], *,
                         platform_string: str | None = None, hardware: str | None = None,
                         macos: str | None = None) -> dict:
    """The environment manifest ``validate_environment`` expects, deterministically ordered."""
    prefix = prefix.resolve()
    ordered = {
        name: {"version": packages[name]["version"],
               "files": {relative: packages[name]["files"][relative]
                         for relative in sorted(packages[name]["files"])}}
        for name in sorted(packages)
    }
    return {
        "schema": SCHEMA_ENVIRONMENT,
        "root": str(prefix),
        "python": {"path": str(executable), "resolved": str(executable.resolve()),
                   "version": sys.version, "sha256": digest(executable)},
        "platform": platform_string if platform_string is not None else platform.platform(),
        "hardware": hardware if hardware is not None else sysctl_hardware(),
        "macos": macos if macos is not None else subprocess.check_output(["sw_vers"], text=True),
        "packages": ordered,
    }


def requirements_lock(packages: dict[str, dict]) -> str:
    """``name==version`` for every installed distribution, sorted by package name."""
    lines = [f"{normalize(name)}=={packages[name]['version']}" for name in packages]
    lines.sort(key=lambda line: line.split("==", 1)[0])
    return "\n".join(lines) + "\n"


def snapshot_files(snapshot: Path) -> list[str]:
    """Exactly the files ``validate_environment`` compares the inventory against."""
    snapshot = snapshot.resolve()
    return sorted(str(path.relative_to(snapshot)) for path in snapshot.rglob("*")
                  if path.is_file()
                  and ".cache" not in path.relative_to(snapshot).parts
                  and "__pycache__" not in path.relative_to(snapshot).parts)


def snapshot_inventory(snapshot: Path, *, assets_manifest_sha256: str | None,
                       checked_utc: str) -> dict:
    return {"files": snapshot_files(snapshot),
            "exceptions": list(EXCEPTIONS),
            "assets_manifest_sha256": assets_manifest_sha256,
            "checked_utc": checked_utc}


def asset_report(snapshot: Path, files: list[str], *,
                 assets: dict | None = None) -> tuple[list[str], list[str]]:
    """``(missing_or_resized, extra)`` relative to ``snapshot_contract.ASSETS``."""
    snapshot = snapshot.resolve()
    assets = ASSETS if assets is None else assets
    present = set(files)
    wrong = []
    for name, expected in sorted(assets.items()):
        if name not in present:
            wrong.append(f"missing pinned asset {name}")
        elif (snapshot / name).stat().st_size != expected["size"]:
            wrong.append(f"pinned asset changed size: {name}")
    return wrong, sorted(present - set(assets))


def write_text(path: Path, payload: str, *, replace: bool) -> str:
    """Write ``payload``, refusing to clobber different bytes unless ``replace``."""
    if path.exists():
        if path.read_text() == payload:
            return digest(path)
        if not replace:
            raise FileExistsError(f"{path} exists with different bytes; pass --replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload)
    return digest(path)


def manifest_paths(root: Path, campaign: str) -> dict[str, Path]:
    bootstrap = root / "campaigns" / campaign / "bootstrap"
    return {"environment.json": bootstrap / "environment.json",
            "requirements.lock.txt": bootstrap / "requirements.lock.txt",
            "snapshot-inventory.json": bootstrap / "snapshot-inventory.json"}


def build(root: Path, campaign: str, snapshot: Path, packages: dict[str, dict], *,
          prefix: Path, executable: Path, assets: Path | None = None, replace: bool = False,
          checked_utc: str | None = None, pinned: dict[str, str] | None = None,
          platform_string: str | None = None, hardware: str | None = None,
          macos: str | None = None) -> list[Written]:
    """Write the three regenerated manifests and report their new digest."""
    paths = manifest_paths(root, campaign)
    payloads = {
        "environment.json": json.dumps(environment_manifest(
            prefix, executable, packages, platform_string=platform_string,
            hardware=hardware, macos=macos), indent=2),
        "requirements.lock.txt": requirements_lock(packages),
        "snapshot-inventory.json": json.dumps(snapshot_inventory(
            snapshot, assets_manifest_sha256=digest(assets) if assets else None,
            checked_utc=checked_utc or datetime.now(timezone.utc).isoformat()), indent=2),
    }
    written = []
    for name, path in paths.items():
        sha = write_text(path, payloads[name], replace=replace)
        key = f"campaigns/{campaign}/bootstrap/{name}"
        written.append(Written(key, path, sha, (pinned or {}).get(key)))
    return written


def verify(root: Path, campaign: str, snapshot: Path, *, prefix: Path, executable: Path,
           packages: dict[str, dict] | None = None, hardware: str | None = None,
           assets: dict | None = None) -> tuple[list[str], list[str]]:
    """Re-check existing manifests without demanding the stale pinned hashes."""
    paths = manifest_paths(root, campaign)
    problems: list[str] = []
    warnings: list[str] = []
    for name, path in paths.items():
        if not path.is_file():
            problems.append(f"missing {path}")
    if problems:
        return problems, warnings

    manifest = json.loads(paths["environment.json"].read_text())
    if Path(manifest["root"]).resolve() != prefix.resolve():
        problems.append(f"manifest root {manifest['root']} != running prefix {prefix.resolve()}")
    if digest(executable) != manifest["python"]["sha256"]:
        problems.append("manifest pins a different interpreter executable")
    changed = 0
    for package in manifest["packages"].values():
        for relative, identity in package["files"].items():
            file = (prefix / relative).resolve()
            if prefix.resolve() not in file.parents or not file.is_file():
                problems.append(f"pinned payload is gone: {relative}")
            elif file.stat().st_size != identity["size"] or digest(file) != identity["sha256"]:
                changed += 1
    if changed:
        problems.append(f"{changed} pinned package payload(s) changed")
    expected_hardware = hardware if hardware is not None else sysctl_hardware()
    if manifest["hardware"] != expected_hardware:
        problems.append("hardware identity differs from the manifest")

    inventory = json.loads(paths["snapshot-inventory.json"].read_text())
    actual = snapshot_files(snapshot)
    if inventory["files"] != actual:
        added = sorted(set(actual) - set(inventory["files"]))
        gone = sorted(set(inventory["files"]) - set(actual))
        problems.append(f"snapshot files changed: +{added} -{gone}")
    wrong, extras = asset_report(snapshot, actual, assets=assets)
    problems.extend(wrong)
    if extras:
        warnings.append("snapshot carries files outside snapshot_contract.ASSETS: " + ", ".join(extras))

    if packages is None:
        packages = package_payloads(prefix)
    if requirements_lock(packages) != paths["requirements.lock.txt"].read_text():
        problems.append("requirements.lock.txt does not match the installed distributions")
    return problems, warnings


def _profile(protocol: str) -> dict:
    if protocol not in PROTOCOLS:
        raise SystemExit(f"unknown Clef protocol {protocol!r}; known: {sorted(PROTOCOLS)}")
    return PROTOCOLS[protocol]


def _defaults(args) -> tuple[Path, Path]:
    profile = _profile(args.protocol)
    root = (args.root or Path(profile["DATA_ROOT"])).expanduser().resolve()
    snapshot = Path(args.snapshot or profile["SNAPSHOT"]).expanduser().resolve()
    return root, snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("build", "regenerate the three manifests under DATA_ROOT"),
                            ("verify", "re-check existing manifests without the pinned hashes")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--protocol", default="m4", help="protocol key (default: m4)")
        sub.add_argument("--root", type=Path, help="DATA_ROOT (default: the protocol's root)")
        sub.add_argument("--snapshot", type=Path, help="local snapshot (default: the protocol's)")
    commands.choices["build"].add_argument(
        "--assets", type=Path, help="optional assets manifest whose digest the inventory records")
    commands.choices["build"].add_argument(
        "--replace", action="store_true", help="overwrite an existing different manifest")
    args = parser.parse_args(argv)

    root, snapshot = _defaults(args)
    profile = _profile(args.protocol)
    campaign = profile["CAMPAIGN"]
    if args.command == "build":
        if Path(sys.prefix).resolve() == Path(sys.base_prefix).resolve():
            print("refusing to pin the system interpreter; run under the lane venv", file=sys.stderr)
            return 2
        if args.assets is not None and not args.assets.expanduser().is_file():
            print(f"--assets is not a file: {args.assets}", file=sys.stderr)
            return 2
        packages = package_payloads(Path(sys.prefix))
        written = build(root, campaign, snapshot, packages, prefix=Path(sys.prefix),
                        executable=Path(sys.executable),
                        assets=args.assets.expanduser().resolve() if args.assets else None,
                        replace=args.replace, pinned=profile["BINDINGS"])
        print(f"root: {root}")
        for item in written:
            state = "differs from pinned" if item.pinned and item.pinned != item.sha256 else "pinned"
            print(f"  wrote {item.path} sha256={item.sha256} ({state})")
        wrong, extras = asset_report(snapshot, snapshot_files(snapshot))
        for line in wrong:
            print(f"  snapshot problem: {line}", file=sys.stderr)
        if extras:
            print("  snapshot note: files outside snapshot_contract.ASSETS: " + ", ".join(extras),
                  file=sys.stderr)
        print("next: an owner must review these bytes and re-bind BINDINGS; the gate still "
              "reads the old hashes")
        return 0 if not wrong else 1

    problems, warnings = verify(root, campaign, snapshot, prefix=Path(sys.prefix),
                                executable=Path(sys.executable))
    for line in warnings:
        print(f"  note: {line}")
    if problems:
        for line in problems:
            print(f"  FAIL {line}", file=sys.stderr)
        return 1
    print("BOOTSTRAP MANIFESTS VERIFIED (contents match this interpreter and snapshot; "
          "the pinned BINDINGS hashes still differ until an owner re-binds them)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
