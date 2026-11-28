"""Immutable BF16 checkpoint identity and tokenizer loading for MLX targets."""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections import Counter
from pathlib import Path
from typing import Sequence

from .contracts import DEFAULT_REVISION, Snapshot


SNAPSHOT_MANIFEST_ALGORITHM = "sha256-v1"

_SNAPSHOT_PATTERNS = (
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.jinja",
)


def _is_commit_revision(revision: str) -> bool:
    return len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)


def _content_revision_digest(revision: str) -> str | None:
    prefix = "sha256:"
    if not revision.startswith(prefix):
        return None
    digest = revision[len(prefix) :]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(
            "content-addressed revisions must be sha256:<64 lowercase hex digits>"
        )
    return digest


def _is_huggingface_cache_snapshot(path: Path, model: str) -> bool:
    expected_repo_dir = "models--" + model.replace("/", "--")
    return (
        path.parent.name == "snapshots"
        and path.parent.parent.name == expected_repo_dir
    )


def _snapshot_files(path: Path) -> tuple[Path, ...]:
    """Return exactly the top-level files a runtime snapshot may consume."""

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
    """Hash file names, sizes, and contents with a stable, documented policy."""

    root = path.resolve()
    rows = tuple(
        (item.name, item.stat().st_size, _file_sha256(item))
        for item in _snapshot_files(root)
    )
    digest = hashlib.sha256()
    digest.update(f"enginetailor-model-manifest:{SNAPSHOT_MANIFEST_ALGORITHM}\n".encode())
    for name, size, content_hash in rows:
        digest.update(
            json.dumps(
                [name, size, content_hash],
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest(), rows


def _safetensor_dtype_summary(
    paths: Sequence[Path],
) -> tuple[tuple[str, int, int], ...]:
    """Read safetensors headers without importing either model framework."""

    counts: Counter[str] = Counter()
    elements: Counter[str] = Counter()
    for path in paths:
        with path.open("rb") as stream:
            raw_length = stream.read(8)
            if len(raw_length) != 8:
                raise ValueError(f"invalid safetensors header in {path}")
            header_length = struct.unpack("<Q", raw_length)[0]
            if header_length > path.stat().st_size - 8:
                raise ValueError(f"invalid safetensors header length in {path}")
            try:
                header = json.loads(stream.read(header_length))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid safetensors JSON header in {path}") from exc
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            dtype = str(tensor.get("dtype", "UNKNOWN"))
            shape = tensor.get("shape")
            if not isinstance(shape, list) or not all(
                isinstance(dimension, int) and dimension >= 0
                for dimension in shape
            ):
                raise ValueError(f"invalid tensor shape for {name!r} in {path}")
            counts[dtype] += 1
            elements[dtype] += math.prod(shape)
    return tuple(
        (dtype, counts[dtype], elements[dtype])
        for dtype in sorted(counts)
    )


def resolve_snapshot(model: str, revision: str = DEFAULT_REVISION) -> Snapshot:
    """Resolve and validate one immutable snapshot for both framework paths.

    Hugging Face/cache paths are accepted only when their 40-hex snapshot
    directory matches the requested commit. Arbitrary local directories must
    instead use ``sha256:<manifest>`` as the requested revision. This prevents
    a caller-provided revision string from being reported as if the directory
    had proved it.
    """

    source = os.environ.get("ENGINETAILOR_MODEL_DIR", "").strip() or model
    source_path = Path(source).expanduser()
    requested_content_digest = _content_revision_digest(revision)
    if source_path.is_dir():
        path = source_path.resolve()
    else:
        if source != model:
            raise ValueError(
                "ENGINETAILOR_MODEL_DIR names a different repository than --model: "
                f"{source!r} != {model!r}"
            )
        if not _is_commit_revision(revision):
            raise ValueError(
                "remote model resolution requires an immutable 40-hex commit "
                "revision"
            )
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                model,
                revision=revision,
                allow_patterns=list(_SNAPSHOT_PATTERNS),
            )
        ).resolve()

    required = ("config.json", "tokenizer.json")
    missing = [name for name in required if not (path / name).is_file()]
    weight_paths = tuple(sorted(path.glob("model*.safetensors")))
    if not weight_paths:
        missing.append("model*.safetensors")
    if missing:
        raise FileNotFoundError(f"incomplete model snapshot {path}: missing {missing}")

    manifest_sha256, manifest_rows = snapshot_manifest(path)
    if _is_commit_revision(revision):
        if (
            path.name != revision
            or not _is_huggingface_cache_snapshot(path, model)
        ):
            raise ValueError(
                "local/cache snapshot revision identity mismatch: requested "
                f"{revision}, path is {path}. A commit revision requires the "
                "matching Hugging Face cache layout; an arbitrary local "
                "directory must use --revision sha256:<manifest>. Computed "
                f"manifest is sha256:{manifest_sha256}"
            )
        resolved_revision = path.name
        identity_policy = "huggingface_commit_dirname+sha256-v1"
    elif requested_content_digest is not None:
        if manifest_sha256 != requested_content_digest:
            raise ValueError(
                "local snapshot manifest mismatch: requested "
                f"sha256:{requested_content_digest}, computed "
                f"sha256:{manifest_sha256}"
            )
        resolved_revision = revision
        identity_policy = "content_sha256-v1"
    else:
        raise ValueError(
            "revision must be an immutable 40-hex commit for a Hugging Face "
            "snapshot path or sha256:<manifest> for an arbitrary local directory"
        )

    weight_dtypes = _safetensor_dtype_summary(weight_paths)
    if not weight_dtypes:
        raise ValueError(f"snapshot contains no tensor entries: {path}")
    non_bf16 = [dtype for dtype, _count, _elements in weight_dtypes if dtype != "BF16"]
    if non_bf16:
        raise ValueError(
            "this trusted target requires BF16 safetensor weights; observed "
            f"dtypes={non_bf16} in {path}"
        )
    return Snapshot(
        repo=model,
        requested_revision=revision,
        revision=resolved_revision,
        path=path,
        size_bytes=sum(size for _name, size, _digest in manifest_rows),
        manifest_sha256=manifest_sha256,
        manifest_file_count=len(manifest_rows),
        identity_policy=identity_policy,
        weight_dtypes=weight_dtypes,
    )


def load_tokenizer(snapshot: Snapshot):
    """Load the exact raw tokenizer shared by oracle and candidate."""

    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(snapshot.path / "tokenizer.json"))
