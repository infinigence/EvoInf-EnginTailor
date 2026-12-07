"""CPU-only checks for the Clef DATA_ROOT staging tool.

The tool exists so an operator can materialise the gate's recoverable inputs at
a chosen root without trusting a hand-typed copy: every byte is checked against
the protocol's pinned SHA-256, and nothing is overwritten.  These tests run on
synthetic files plus the repository's own 16 target files; no model, MLX, lock
or device is involved.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts/stage_clef_data_root.py"
SPEC = importlib.util.spec_from_file_location("stage_clef_data_root_under_test", MODULE_PATH)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE  # dataclasses resolves annotations through sys.modules
SPEC.loader.exec_module(STAGE)

M4_CAMPAIGN = "campaigns/clef-flash9b-m4-ane-20261018"


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def make_item(relative: str, payload: bytes = b"good", sources=()) -> "STAGE.Item":
    return STAGE.Item(relative, digest(payload), tuple(sources), True)


class PlanTests(unittest.TestCase):
    def test_plan_covers_every_binding_and_both_campaign_copies(self):
        items = STAGE.plan("m4", ROOT, None)
        # 15 target files that live unmodified in this repository plus the two
        # campaign copies recoverable from an archive; the 12 device-produced
        # or path-scrubbed bindings stay pinned in BINDINGS but are not
        # planned for staging.
        self.assertEqual(len(items), 17)
        self.assertEqual(sum(entry.binding for entry in items), 15)
        names = {entry.relative for entry in items}
        self.assertTrue(set(STAGE.UNRECOVERABLE).isdisjoint(names))
        self.assertIn(M4_CAMPAIGN + "/bootstrap/timing-suite.json", names)
        self.assertIn(M4_CAMPAIGN + "/amendments/PERFORMANCE-SHARE-v3.md", names)

    def test_unknown_protocol_is_rejected(self):
        with self.assertRaises(ValueError):
            STAGE.plan("not-a-protocol", ROOT, None)

    def test_plan_prefers_verified_archive_bytes_for_campaign_copies(self):
        items = {entry.relative: entry for entry in STAGE.plan("m4", ROOT, Path("/archive"))}
        timing = items[M4_CAMPAIGN + "/bootstrap/timing-suite.json"]
        self.assertEqual(timing.sources[0], Path("/archive") / STAGE.M1PRO_CAMPAIGN
                         / "bootstrap/timing-suite.json")


class StageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def source(self, payload: bytes = b"good") -> Path:
        path = self.root / "source.bin"
        path.write_bytes(payload)
        return path

    def test_stage_copies_verified_bytes_and_is_idempotent(self):
        item = make_item("campaigns/demo/file.bin", sources=[self.source()])
        root = self.root / "root"
        first = STAGE.stage([item], root, apply=True)
        self.assertEqual(first[0].status, "staged")
        destination = root / item.relative
        self.assertEqual(destination.read_bytes(), b"good")
        second = STAGE.stage([item], root, apply=True)
        self.assertEqual(second[0].status, "present")

    def test_stage_refuses_to_overwrite_conflicting_bytes(self):
        item = make_item("campaigns/demo/file.bin", sources=[self.source()])
        destination = self.root / "root" / item.relative
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"owner bytes")
        outcomes = STAGE.stage([item], self.root / "root", apply=True)
        self.assertEqual(outcomes[0].status, "conflict")
        self.assertEqual(destination.read_bytes(), b"owner bytes")

    def test_dry_run_does_not_write(self):
        item = make_item("campaigns/demo/file.bin", sources=[self.source()])
        outcomes = STAGE.stage([item], self.root / "root", apply=False)
        self.assertEqual(outcomes[0].status, "would-stage")
        self.assertFalse((self.root / "root" / item.relative).exists())

    def test_a_source_with_the_wrong_digest_is_not_used(self):
        item = make_item("campaigns/demo/file.bin", payload=b"expected", sources=[self.source(b"other")])
        outcomes = STAGE.stage([item], self.root / "root", apply=True)
        self.assertEqual(outcomes[0].status, "missing")
        self.assertFalse((self.root / "root" / item.relative).exists())

    def test_repository_target_files_are_staged_from_the_live_plan(self):
        items = STAGE.plan("m4", ROOT, None)
        outcomes = STAGE.stage(items, self.root / "root", apply=True)
        staged = [outcome for outcome in outcomes if outcome.status == "staged"]
        self.assertEqual(len(staged), 15)
        relative = "targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/interface-tests.json"
        self.assertEqual((self.root / "root" / relative).read_bytes(),
                         (ROOT / relative).read_bytes())
        self.assertFalse((self.root / "root" / M4_CAMPAIGN / "original/outputs.jsonl").exists())

    def test_main_returns_one_while_the_root_is_incomplete(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = STAGE.main(["--protocol", "m4", "--root", str(self.root / "root"),
                               "--repo", str(ROOT)])
        self.assertEqual(code, 1)
        self.assertIn("missing", buffer.getvalue())
        self.assertIn("device freeze", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
