from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from orchestrate.archive_intake import (
    Retention,
    classify_evidence_path,
    external_only_paths,
)


class ArchiveIntakeTests(unittest.TestCase):
    def test_retention_policy_has_one_classification_interface(self):
        cases = {
            Path("gate.json"): Retention.DURABLE,
            Path("profile/summary.csv"): Retention.DURABLE,
            Path("worker.pid"): Retention.DISCARD,
            Path("__pycache__/probe.pyc"): Retention.DISCARD,
            Path("cache-accepted/generated.py"): Retention.EXTERNAL,
            Path("reports/kernel.ncu-rep"): Retention.EXTERNAL,
            Path("exports/model.safetensors"): Retention.EXTERNAL,
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertIs(classify_evidence_path(path), expected)

    def test_external_directory_is_reported_once_and_pruned(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "cache-rollback"
            cache.mkdir()
            (cache / "one.so").write_bytes(b"one")
            (cache / "two.o").write_bytes(b"two")
            report = root / "gate.json"
            report.write_text("{}\n")

            self.assertEqual(external_only_paths(root), [cache])


if __name__ == "__main__":
    unittest.main()
