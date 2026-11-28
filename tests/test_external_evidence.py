from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from orchestrate.external_evidence import (
    ExternalEvidenceError,
    build_manifest,
    validate_manifest,
    validate_manifest_data,
)


class ExternalEvidenceTests(unittest.TestCase):
    def test_build_and_byte_verify_external_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            root = temporary / "artifacts"
            root.mkdir()
            (root / "b.json").write_text(
                '{"ok": true}\n', encoding="utf-8"
            )
            nested = root / "nested"
            nested.mkdir()
            (nested / "a.bin").write_bytes(b"abc")
            manifest = temporary / "EXTERNAL-ARTIFACTS.json"

            built = build_manifest(root, manifest)
            checked = validate_manifest(manifest, verify_files=True)

            self.assertEqual(built, checked)
            self.assertEqual(checked.artifact_count, 2)
            self.assertEqual(checked.total_size_bytes, 16)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            paths = [record["path"] for record in data["artifacts"]]
            self.assertEqual(paths, sorted(paths))

    def test_structural_validation_does_not_require_external_mount(self) -> None:
        path = "/unmounted/evidence/result.json"
        data = {
            "schema_version": 1,
            "artifact_root": "/unmounted/evidence",
            "artifacts": [
                {
                    "path": path,
                    "size_bytes": 7,
                    "sha256": hashlib.sha256(b"missing").hexdigest(),
                }
            ],
        }

        summary = validate_manifest_data(data)

        self.assertEqual(summary.artifact_count, 1)
        self.assertFalse(summary.verified_files)

    def test_byte_verification_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            root = temporary / "artifacts"
            root.mkdir()
            artifact = root / "result.json"
            artifact.write_text("before\n", encoding="utf-8")
            manifest = temporary / "manifest.json"
            build_manifest(root, manifest)
            artifact.write_text("AFTER!\n", encoding="utf-8")

            with self.assertRaisesRegex(
                ExternalEvidenceError, "digest mismatch"
            ):
                validate_manifest(manifest, verify_files=True)

    def test_manifest_validation_fails_closed(self) -> None:
        mutations = (
            (
                lambda data: data["artifacts"][0].update(
                    {"path": "/outside/result.json"}
                ),
                "escapes artifact_root",
            ),
            (
                lambda data: data["artifacts"][0].update(
                    {"size_bytes": True}
                ),
                "non-negative integer",
            ),
            (
                lambda data: data["artifacts"][0].update(
                    {"sha256": "A" * 64}
                ),
                "lowercase SHA-256",
            ),
        )
        for mutation, message in mutations:
            with self.subTest(message=message):
                data = {
                    "schema_version": 1,
                    "artifact_root": "/evidence",
                    "artifacts": [
                        {
                            "path": "/evidence/result.json",
                            "size_bytes": 1,
                            "sha256": "a" * 64,
                        }
                    ],
                }
                mutation(data)
                with self.assertRaisesRegex(ExternalEvidenceError, message):
                    validate_manifest_data(data)

    def test_repository_schema_v1_manifests_are_structurally_valid(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        manifests = []
        for path in sorted(
            repo.glob("runs/*/evidence/EXTERNAL-ARTIFACTS.json")
        ):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema_version") == 1:
                manifests.append(path)
                validate_manifest_data(data)
        if not manifests:
            self.skipTest(
                "no runs/*/evidence/EXTERNAL-ARTIFACTS.json is bundled in "
                "the public release"
            )


if __name__ == "__main__":
    unittest.main()
