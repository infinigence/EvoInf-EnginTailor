"""Resolve immutable model/quantized-weight snapshots and record provenance."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Protocol

from enginetailor.quantization.contract import QuantArtifact, QuantizationContractError


_REMOTE_REVISION_LENGTH = 40
_COMMON_PATTERNS = (
    "config.json",
    "generation_config.json",
    "tokenizer*",
    "*.model",
    "*.json",
)
_FORMAT_WEIGHT_PATTERNS = {
    "awq": ("*.safetensors", "*.bin"),
    "gptq": ("*.safetensors", "*.bin"),
    "gguf": ("*.gguf",),
    "mlx-packed": ("*.safetensors",),
    "fp8-safetensors": ("*.safetensors",),
    "derived-ptq": ("*.safetensors",),
}


class SnapshotDownloader(Protocol):
    def download(
        self,
        repo_id: str,
        *,
        revision: str,
        allow_patterns: tuple[str, ...],
        cache_dir: Path | None,
    ) -> Path: ...


class HuggingFaceSnapshotDownloader:
    """Hugging Face implementation of the snapshot download seam."""

    def download(
        self,
        repo_id: str,
        *,
        revision: str,
        allow_patterns: tuple[str, ...],
        cache_dir: Path | None,
    ) -> Path:
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                repo_id,
                revision=revision,
                allow_patterns=list(allow_patterns),
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        ).resolve()


@dataclass(frozen=True)
class SnapshotFile:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class SnapshotReceipt:
    repo_id: str
    requested_revision: str
    path: Path
    manifest_sha256: str
    files: tuple[SnapshotFile, ...]
    downloaded: bool


def _is_commit_revision(value: str) -> bool:
    return (
        len(value) == _REMOTE_REVISION_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_files(
    root: Path,
    patterns: tuple[str, ...],
) -> tuple[SnapshotFile, ...]:
    paths = {
        path
        for pattern in patterns
        for path in root.glob(pattern)
        if path.is_file()
    }
    return tuple(
        SnapshotFile(
            path=path.relative_to(root).as_posix(),
            size_bytes=path.stat().st_size,
            sha256=_file_sha256(path),
        )
        for path in sorted(paths)
    )


def _manifest_sha256(files: tuple[SnapshotFile, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(b"enginetailor-quant-snapshot-manifest:v1\n")
    for item in files:
        digest.update(
            json.dumps(
                [item.path, item.size_bytes, item.sha256],
                separators=(",", ":"),
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _validate_snapshot(
    path: Path,
    *,
    artifact_format: str,
    patterns: tuple[str, ...],
) -> tuple[SnapshotFile, ...]:
    if not path.is_dir():
        raise FileNotFoundError(f"snapshot directory does not exist: {path}")
    files = _snapshot_files(path, patterns)
    names = {item.path for item in files}
    weight_patterns = _FORMAT_WEIGHT_PATTERNS[artifact_format]
    has_weights = any(
        any(entry.match(pattern) for pattern in weight_patterns)
        for entry in path.iterdir()
        if entry.is_file()
    )
    missing = []
    if artifact_format != "gguf":
        for required in ("config.json", "tokenizer.json"):
            if required not in names:
                missing.append(required)
    if not has_weights:
        missing.append("one of " + ", ".join(weight_patterns))
    if missing:
        raise FileNotFoundError(f"incomplete snapshot {path}: missing {missing}")
    return files


def ensure_artifact_snapshot(
    artifact: QuantArtifact,
    *,
    cache_dir: str | Path | None = None,
    downloader: SnapshotDownloader | None = None,
) -> SnapshotReceipt:
    """Resolve local weights or download a missing immutable remote snapshot."""

    if artifact.format not in _FORMAT_WEIGHT_PATTERNS:
        raise QuantizationContractError(
            f"unsupported quantization artifact format {artifact.format!r}"
        )
    repo_id = str(artifact.source.get("model", "")).strip()
    revision = str(artifact.source.get("revision", "")).strip()
    if not repo_id:
        raise QuantizationContractError("artifact source.model must not be empty")
    source_path_value = str(artifact.source.get("path", "")).strip()
    source_path = Path(source_path_value).expanduser() if source_path_value else None
    direct_repo_path = Path(repo_id).expanduser()
    path = (
        source_path
        if source_path is not None and source_path.is_dir()
        else direct_repo_path
        if direct_repo_path.is_dir()
        else None
    )
    patterns = tuple(
        dict.fromkeys(_COMMON_PATTERNS + _FORMAT_WEIGHT_PATTERNS[artifact.format])
    )
    downloaded = False
    if path is None:
        if not _is_commit_revision(revision):
            raise QuantizationContractError(
                "remote weight download requires an immutable 40-hex commit revision"
            )
        adapter = downloader or HuggingFaceSnapshotDownloader()
        path = Path(
            adapter.download(
                repo_id,
                revision=revision,
                allow_patterns=patterns,
                cache_dir=Path(cache_dir).expanduser() if cache_dir else None,
            )
        ).resolve()
        downloaded = True
    else:
        path = path.resolve()

    files = _validate_snapshot(
        path,
        artifact_format=artifact.format,
        patterns=patterns,
    )
    manifest_sha256 = _manifest_sha256(files)
    if not downloaded:
        if revision.startswith("sha256:"):
            expected_manifest = revision[len("sha256:") :]
            if manifest_sha256 != expected_manifest:
                raise QuantizationContractError(
                    "local snapshot manifest mismatch: expected "
                    f"{expected_manifest}, computed {manifest_sha256}"
                )
        elif path.name != revision:
            raise QuantizationContractError(
                "a commit-addressed local snapshot must use the matching "
                f"revision directory name {revision!r}; use sha256:{manifest_sha256} "
                "for an arbitrary local directory"
            )
    return SnapshotReceipt(
        repo_id=repo_id,
        requested_revision=revision,
        path=path,
        manifest_sha256=manifest_sha256,
        files=files,
        downloaded=downloaded,
    )
