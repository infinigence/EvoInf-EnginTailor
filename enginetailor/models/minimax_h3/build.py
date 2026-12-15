"""Build the vendored h3.c into a directory outside the source tree.

The build copies ``vendor/h3c`` into ``<out>/src`` and runs the upstream Makefile there,
so a candidate diff never carries object files and the shader source the binary loads
at run time (``h3_shaders.metal``, compiled from the process cwd) is exactly the one the
digest covers. ``build.json`` records the source digest; ``runner`` refuses a build whose
digest no longer matches the tree it is asked to represent.

    python -m enginetailor.models.minimax_h3.build --out runs/<slug>/build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from enginetailor.models.minimax_h3 import contracts
from enginetailor.models.minimax_h3.metal_sources import render

MAKE_ARGV = ("make", "-j12", "h3")


# Make products that appear in the build tree and are not sources.
_PRODUCT_SUFFIXES = (".o", ".d", ".a", ".air", ".metallib")
_PRODUCT_NAMES = {"h3", ".DS_Store"}


def _is_product(path: Path) -> bool:
    return (path.suffix in _PRODUCT_SUFFIXES or path.name in _PRODUCT_NAMES
            or path.name.startswith("h3_") and "." not in path.name)


def source_files(root: Path) -> list[Path]:
    return [path for path in sorted(root.rglob("*")) if path.is_file() and not _is_product(path)]


def source_digest(root: Path = contracts.VENDOR_DIR) -> str:
    """Hash the exact build inputs, including the expanded runtime shader."""
    outer = hashlib.sha256()
    for path in source_files(root):
        rel = path.relative_to(root).as_posix()
        payload = path.read_bytes()
        if rel == "h3_shaders.metal":
            payload = render(payload)
        outer.update(rel.encode() + b"\0" + hashlib.sha256(payload).hexdigest().encode() + b"\n")
    return outer.hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compiler_version() -> str:
    out = subprocess.run(["clang", "--version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip()


def build(out: Path, vendor: Path = contracts.VENDOR_DIR, force: bool = False) -> dict:
    out = out.resolve()
    digest = source_digest(vendor)
    record_path = out / "build.json"
    if not force and record_path.exists():
        record = json.loads(record_path.read_text())
        binary = Path(record["binary"])
        if record.get("source_digest") == digest and binary.exists() and _sha256(binary) == record["binary_sha256"]:
            verify(record, vendor)
            return record
    src = out / "src"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(vendor, src, ignore=lambda d, names: [n for n in names if _is_product(Path(d) / n)])
    shader = src / "h3_shaders.metal"
    shader.write_bytes(render(shader.read_bytes()))
    if source_digest(src) != digest:
        raise RuntimeError("copied build tree does not match the vendored source digest")
    proc = subprocess.run(list(MAKE_ARGV), cwd=src, capture_output=True, text=True)
    (out / "make.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"make failed ({proc.returncode}); see {out / 'make.log'}")
    binary = src / "h3"
    record = {
        "schema": "minimax-h3-build/v1",
        "vendor_dir": str(vendor.resolve()),
        "source_digest": digest,
        "upstream_commit": contracts.UPSTREAM_COMMIT,
        "make_argv": list(MAKE_ARGV),
        "compiler": compiler_version(),
        "binary": str(binary),
        "binary_sha256": _sha256(binary),
        "shader": str(src / "h3_shaders.metal"),
        "shader_sha256": _sha256(src / "h3_shaders.metal"),
        "cwd": str(src),
        "warnings": sum(1 for line in (proc.stdout + proc.stderr).splitlines() if "warning:" in line),
    }
    record_path.write_text(json.dumps(record, indent=1))
    return record


def verify(record: dict, vendor: Path = contracts.VENDOR_DIR) -> None:
    """Refuse a stale or tampered build."""
    if source_digest(Path(record["cwd"])) != record["source_digest"]:
        raise RuntimeError("build tree no longer matches its recorded source digest")
    if source_digest(vendor) != record["source_digest"]:
        raise RuntimeError("vendored sources changed since this build; rebuild")
    if _sha256(Path(record["binary"])) != record["binary_sha256"]:
        raise RuntimeError("binary changed after build")
    if _sha256(Path(record["shader"])) != record["shader_sha256"]:
        raise RuntimeError("shader source changed after build")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vendor", type=Path, default=contracts.VENDOR_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    record = build(args.out, args.vendor, args.force)
    print(json.dumps({k: record[k] for k in ("source_digest", "binary_sha256", "compiler", "warnings")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
