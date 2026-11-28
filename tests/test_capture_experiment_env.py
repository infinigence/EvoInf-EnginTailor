from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import capture_experiment_env as capture


def _args(run_dir: Path, overrides: Path, **changes):
    values = {
        "run_dir": run_dir,
        "cell_id": "paper:qwen-sm100:tg4k",
        "mode": "historical",
        "overrides": overrides,
        "benchmark_json": None,
        "raw_runs_json": None,
        "commands_file": None,
        "packages_file": None,
        "hardware_file": None,
        "freeze": False,
        "allow_unknown": False,
        "force": False,
    }
    values.update(changes)
    return argparse.Namespace(**values)


class HistoricalCaptureTests(unittest.TestCase):
    def test_private_paths_are_redacted(self):
        text = (
            "/home/alice/project /Users/bob/cache "
            "/mnt/private-volume/home/carol/models "
            "/mnt/OS-a1B2c3D4/models/Qwen3-4B"
        )
        redacted = capture._sanitize_text(text)
        self.assertNotIn("alice", redacted)
        self.assertNotIn("bob", redacted)
        self.assertNotIn("carol", redacted)
        self.assertNotIn("private-volume", redacted)
        self.assertNotIn("OS-a1B2c3D4", redacted)
        self.assertIn("$DATA/models/Qwen3-4B", redacted)

    def test_gpu_uuid_is_replaced_by_the_manifest_digest(self):
        uuid = "GPU-df8b1d78-b06c-39a2-54f0-66b9fabf3a99"
        digest = hashlib.sha256(uuid.encode()).hexdigest()
        redacted = capture._sanitize_text(f"NVIDIA SM100, {uuid}, 610.43.02")
        self.assertNotIn(uuid, redacted)
        self.assertIn(f"sha256:{digest}", redacted)

    def test_historical_capture_never_probes_live_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            overrides = root / "known.json"
            overrides.write_text(
                json.dumps(
                    {
                        "evidence_date": "2026-07-22T00:00:00Z",
                        "enginetailor_sha": "deadbeef",
                        "software": {"torch": "2.11.0+cu130"},
                        "hardware": {"accelerator": "NVIDIA SM100"},
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    capture, "_git_sha", side_effect=AssertionError("live git probe")
                ),
                mock.patch.object(
                    capture,
                    "_torch_facts",
                    side_effect=AssertionError("live torch probe"),
                ),
                mock.patch.object(
                    capture,
                    "_nvidia_facts",
                    side_effect=AssertionError("live GPU probe"),
                ),
            ):
                output = capture.capture(_args(root / "run", overrides))

            manifest = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(manifest["software"]["torch"], "2.11.0+cu130")
            self.assertEqual(manifest["hardware"]["accelerator"], "NVIDIA SM100")
            self.assertEqual(manifest["provenance"]["capture_mode"], "historical")
            packages = output.with_name("packages.txt").read_text(encoding="utf-8")
            self.assertIn("Do not substitute environments/requirements-lock.txt", packages)

    def test_unknown_override_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            overrides = root / "known.json"
            overrides.write_text(
                json.dumps({"software": {"torch_typo": "2.11"}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "torch_typo"):
                capture.capture(_args(root / "run", overrides))

    def test_wrong_override_type_is_rejected_by_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            overrides = root / "known.json"
            overrides.write_text(
                json.dumps({"protocol": {"warmup": "three"}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "warmup.*integer"):
                capture.capture(_args(root / "run", overrides))

    def test_frozen_manifest_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            overrides = root / "known.json"
            overrides.write_text("{}", encoding="utf-8")
            args = _args(
                root / "run",
                overrides,
                freeze=True,
                allow_unknown=True,
            )
            output = capture.capture(args)
            manifest = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "frozen")
            self.assertRegex(manifest["manifest_id"], r"^sha256:[0-9a-f]{64}$")
            self.assertEqual(capture.verify_bundle(root / "run"), [])

            output.with_name("commands.txt").write_text("tampered\n", encoding="utf-8")
            self.assertTrue(
                any(
                    "hash mismatch: commands.txt" in error
                    for error in capture.verify_bundle(root / "run")
                )
            )

            with self.assertRaisesRegex(RuntimeError, "frozen manifest"):
                capture.capture(_args(root / "run", overrides, force=True))

    def test_existing_evidence_is_not_silently_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            evidence = run / "evidence"
            evidence.mkdir(parents=True)
            (evidence / "commands.txt").write_text("original command\n", encoding="utf-8")
            overrides = root / "known.json"
            overrides.write_text("{}", encoding="utf-8")
            new_commands = root / "commands.txt"
            new_commands.write_text("replacement command\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
                capture.capture(
                    _args(run, overrides, commands_file=new_commands)
                )
            self.assertEqual(
                (evidence / "commands.txt").read_text(encoding="utf-8"),
                "original command\n",
            )

    def test_freeze_requires_explicit_unknown_acknowledgement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            overrides = root / "known.json"
            overrides.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "refusing to freeze"):
                capture.capture(
                    _args(root / "run", overrides, freeze=True, allow_unknown=False)
                )
            self.assertFalse((root / "run" / "evidence").exists())


if __name__ == "__main__":
    unittest.main()
