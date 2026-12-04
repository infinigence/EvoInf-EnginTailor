"""Copy the existing frozen Clef data into a portable, data-only validation pack.

CPU only. This script never imports MLX, a candidate engine, or model weights.
The resulting manifest digest must be independently reviewed and pinned in the
public target spec before the once-only final invocation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

CAMPAIGN = "campaigns/clef-flash9b-m1pro-mlx-12h-20261010"
TARGET = "targets/clef-flash9b-4bit-m1pro-text-b1-4k"
PINNED = {
    "original/manifest.json": "fdc9b01dcc413703664a1ab795ef2bbd5144dda8e04d37f179c6813ccf482a96",
    "bootstrap/environment.json": "eebe24222cfb8db12980e32e29d7ec44c1c475d66f6f01c489c44fec2d2484ed",
    "bootstrap/timing-suite.json": "16c571a18e24196e7c6af421f7930398f10c97a019d2a0dba4514b5777162e91",
    "evaluation/MANIFEST.json": "e77bbf9a31ea392c73c80d8619caff49867f2bd511524c7ccff2a7ec315f2a5b",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def normalize(name):
    return name.lower().replace("_", "-").replace(".", "-")


def portable_environment(frozen):
    packages = {}
    prefix = "lib/python3.11/site-packages/"
    for name, package in frozen["packages"].items():
        files = {path.removeprefix(prefix): identity for path, identity in package["files"].items() if path.startswith(prefix)}
        packages[normalize(name)] = {"version": package["version"], "files": files}
    return {"python_sha256": frozen["python"]["sha256"], "python_version": frozen["python"]["version"],
            "hardware": frozen["hardware"], "packages": packages}


def build(source, output):
    source = source.resolve(strict=True)
    campaign, target = source / CAMPAIGN, source / TARGET
    for name, expected in PINNED.items():
        path = (target if name.startswith("evaluation/") else campaign) / name
        if sha256(path) != expected:
            raise ValueError("frozen input changed: " + name)
    output.mkdir(parents=True, exist_ok=False)
    for directory, base, filename in (("original", campaign, "manifest.json"), ("evaluation", target, "MANIFEST.json")):
        manifest = json.loads((base / directory / filename).read_text())
        (output / directory).mkdir()
        shutil.copyfile(base / directory / filename, output / directory / filename)
        for name, expected in manifest["files"].items():
            raw = Path(name)
            if raw.is_absolute() or ".." in raw.parts:
                raise ValueError("unsafe frozen data path")
            path = base / directory / name
            if sha256(path) != expected:
                raise ValueError("frozen payload changed: " + name)
            shutil.copyfile(path, output / directory / name)
    shutil.copyfile(campaign / "bootstrap/timing-suite.json", output / "timing-suite.json")
    frozen = json.loads((campaign / "bootstrap/environment.json").read_text())
    save(output / "environment.json", portable_environment(frozen))
    manifest = {"schema": "enginetailor.clef_validation_pack.v1", "source_data": PINNED,
                "files": {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}}
    save(output / "manifest.json", manifest)
    return sha256(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.output.resolve()))
