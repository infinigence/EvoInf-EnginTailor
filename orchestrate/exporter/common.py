"""Dependency-free helpers shared by the release exporter."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# Repository-wide receipt contract; re-exported so exporter internals and any
# historical `from .common import ...` keep working unchanged.
from orchestrate.canonical import canonical_json_bytes, sha256_file


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def bundle_identity(
    *,
    source_tree: str,
    export_contract_sha256: str,
    qualification_receipt_sha256: str,
    files: list[dict[str, Any]],
) -> str:
    """Return the content-derived identifier shared by builder and verifier."""
    return sha256_bytes(
        canonical_json_bytes(
            {
                "source_tree": source_tree,
                "export_contract_sha256": export_contract_sha256,
                "qualification_receipt_sha256": qualification_receipt_sha256,
                "files": files,
            }
        )
    )[:24]


def file_record(path: Path, *, relative_to: Path, role: str) -> dict[str, Any]:
    relative = path.relative_to(relative_to).as_posix()
    return {
        "path": relative,
        "role": role,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def ensure_relative_path(value: str, *, label: str) -> Path:
    """Validate an archive/manifest path before joining it to a root."""
    path = Path(value)
    if path.is_absolute() or not value or "\x00" in value:
        raise ValueError(f"{label} must be a non-empty relative path: {value!r}")
    if any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"{label} contains an unsafe path component: {value!r}")
    return path


def copy_regular_tree(source: Path, destination: Path) -> list[Path]:
    """Copy a tree without following symlinks; return copied regular files."""
    copied: list[Path] = []
    if not source.is_dir():
        return copied
    for candidate in sorted(source.rglob("*")):
        relative = candidate.relative_to(source)
        if candidate.is_symlink():
            raise ValueError(f"refusing symlink in runtime asset: {candidate}")
        target = destination / relative
        if candidate.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif candidate.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate, target)
            copied.append(target)
        else:
            raise ValueError(f"unsupported runtime asset: {candidate}")
    return copied


@contextlib.contextmanager
def atomic_directory(output: Path) -> Iterator[Path]:
    """Build beside *output* and publish with one rename.

    Existing output is never overwritten.  A failed build removes only its
    private temporary directory.
    """
    output = output.expanduser()
    output = output.parent.resolve() / output.name
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent)
    )
    try:
        yield temporary
        _rename_directory_noreplace(temporary, output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing an existing path."""
    if os.name != "posix":
        raise OSError(
            errno.ENOTSUP,
            "atomic no-clobber directory publish requires POSIX",
        )
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        renamex_np = getattr(libc, "renamex_np", None)
        if renamex_np is None:
            raise OSError(
                errno.ENOTSUP,
                "libc has no renamex_np; refusing a racy artifact publish",
            )
        renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        renamex_np.restype = ctypes.c_int
        rename_excl = 0x00000004
        result = renamex_np(
            os.fsencode(source), os.fsencode(destination), rename_excl
        )
        if result == 0:
            return
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(f"output appeared during build: {destination}")
        raise OSError(error, os.strerror(error), str(destination))

    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(
            errno.ENOTSUP,
            "libc has no renameat2; refusing a racy artifact publish",
        )
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    rename_noreplace = 1
    result = renameat2(
        at_fdcwd,
        os.fsencode(source),
        at_fdcwd,
        os.fsencode(destination),
        rename_noreplace,
    )
    if result == 0:
        return
    error = ctypes.get_errno()
    if error in (errno.EEXIST, errno.ENOTEMPTY):
        raise FileExistsError(f"output appeared during build: {destination}")
    raise OSError(error, os.strerror(error), str(destination))
