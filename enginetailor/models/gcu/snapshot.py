from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

from .contracts import DEFAULT_MODEL_DIR, DEFAULT_MODEL, Snapshot

SNAPSHOT_MANIFEST_ALGORITHM = "sha256-v1"

_SNAPSHOT_PATTERNS = ("*.json", "*.safetensors", "*.txt", "*.jinja")


def _snapshot_files(path: Path) -> tuple[Path, ...]:
    files = {
        item
        for pattern in _SNAPSHOT_PATTERNS
        for item in path.glob(pattern)
        if item.is_file()
    }
    return tuple(sorted(files, key=lambda item: item.name))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_manifest(path: Path) -> tuple[str, tuple[tuple[str, int, str], ...]]:
    files = _snapshot_files(path)
    digest = hashlib.sha256()
    entries: list[tuple[str, int, str]] = []
    for item in files:
        size = item.stat().st_size
        sha = _file_sha256(item)
        entries.append((item.name, size, sha))
        digest.update(f"{item.name}:{size}:{sha}\n".encode("utf-8"))
    return digest.hexdigest(), tuple(entries)


def _read_weight_dtypes(path: Path) -> tuple[tuple[str, int, int], ...]:
    dtypes: dict[str, tuple[str, int, int]] = {}
    with path.open("rb") as stream:
        if stream.read(8) != b"\x00\x00\x00\x00\x00\x00\x00\x08":
            return tuple()
        header_len = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_len).decode("utf-8"))
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            continue
        dtypes[dtype] = (dtype, len(shape), 0)
    return tuple(sorted(dtypes.values()))


def resolve_snapshot(model_dir: str | None = None) -> Snapshot:
    env = os.environ.get("ENGINETAILOR_MODEL_DIR", "").strip()
    raw = model_dir or env or DEFAULT_MODEL_DIR
    path = Path(os.path.expanduser(raw)).resolve()
    if not path.is_dir() or not (path / "config.json").is_file():
        raise FileNotFoundError(f"model directory with config.json not found: {path}")
    manifest_sha, entries = snapshot_manifest(path)
    dtypes: set[tuple[str, int, int]] = set()
    for item in _snapshot_files(path):
        if item.suffix == ".safetensors":
            dtypes.update(_read_weight_dtypes(item))
    size_bytes = sum(size for _, size, _ in entries)
    revision = f"sha256:{manifest_sha}"
    return Snapshot(
        repo=DEFAULT_MODEL,
        path=path,
        revision=revision,
        size_bytes=size_bytes,
        manifest_sha256=manifest_sha,
        manifest_file_count=len(entries),
        identity_policy=SNAPSHOT_MANIFEST_ALGORITHM,
        weight_dtypes=tuple(sorted(dtypes)),
    )


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path / "tokenizer.json"))


def require_bf16(snapshot: Snapshot) -> None:
    bad = [dtype for dtype, _, _ in snapshot.weight_dtypes if dtype != "BF16"]
    if bad:
        raise ValueError(f"non-BF16 weights in snapshot: {sorted(set(bad))}")
