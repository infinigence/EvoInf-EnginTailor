from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enginetailor.quantization import (
    QuantizationContractError,
    ensure_artifact_snapshot,
    load_quant_artifact,
)

from test_quantization_contract import VALID_ARTIFACT


class RecordingDownloader:
    def __init__(self, destination: Path):
        self.destination = destination
        self.calls: list[dict[str, object]] = []

    def download(
        self,
        repo_id: str,
        *,
        revision: str,
        allow_patterns: tuple[str, ...],
        cache_dir: Path | None,
    ) -> Path:
        self.calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "allow_patterns": allow_patterns,
                "cache_dir": cache_dir,
            }
        )
        self.destination.mkdir()
        (self.destination / "config.json").write_text("{}")
        (self.destination / "tokenizer.json").write_text("{}")
        (self.destination / "model.safetensors").write_bytes(b"weights")
        return self.destination


class QuantArtifactSnapshotTests(unittest.TestCase):
    def test_downloads_missing_pinned_snapshot_and_records_file_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            artifact_path = root / "artifact.json"
            data = json.loads(json.dumps(VALID_ARTIFACT))
            data["format"] = "derived-ptq"
            artifact_path.write_text(json.dumps(data))
            artifact = load_quant_artifact(artifact_path)
            downloader = RecordingDownloader(root / "downloaded")

            receipt = ensure_artifact_snapshot(
                artifact,
                cache_dir=root / "cache",
                downloader=downloader,
            )

        self.assertEqual(len(downloader.calls), 1)
        self.assertEqual(downloader.calls[0]["repo_id"], "Qwen/Qwen3-4B")
        self.assertEqual(downloader.calls[0]["revision"], "1" * 40)
        self.assertEqual(receipt.requested_revision, "1" * 40)
        self.assertEqual(
            tuple(item.path for item in receipt.files),
            ("config.json", "model.safetensors", "tokenizer.json"),
        )
        self.assertTrue(all(len(item.sha256) == 64 for item in receipt.files))
        self.assertEqual(len(receipt.manifest_sha256), 64)

    def test_local_snapshot_must_match_its_content_addressed_revision(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            (snapshot / "config.json").write_text("{}")
            (snapshot / "tokenizer.json").write_text("{}")
            (snapshot / "model.safetensors").write_bytes(b"weights")
            data = json.loads(json.dumps(VALID_ARTIFACT))
            data["format"] = "derived-ptq"
            data["source"] = {
                "model": "Qwen/Qwen3-4B",
                "revision": "sha256:" + "0" * 64,
                "path": str(snapshot),
            }
            artifact_path = root / "artifact.json"
            artifact_path.write_text(json.dumps(data))
            artifact = load_quant_artifact(artifact_path)

            with self.assertRaisesRegex(
                QuantizationContractError, "manifest mismatch"
            ):
                ensure_artifact_snapshot(artifact)


if __name__ == "__main__":
    unittest.main()
