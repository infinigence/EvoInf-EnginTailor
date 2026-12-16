from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD_ROOTS = ("campaigns", "runs", "experiments", "scratch", "reports", "docs/research", "docs/storage-cleanup")


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def _ignored(path: str) -> bool:
    return _git("check-ignore", "-q", "--no-index", path).returncode == 0


class ExperimentRecordsUntracked(unittest.TestCase):
    def test_no_record_is_tracked(self):
        listed = _git("ls-files", "-z", "--cached", "--ignored", "--exclude-standard",
                      "--", *RECORD_ROOTS)
        self.assertEqual(listed.returncode, 0, listed.stderr)
        records = [p for p in listed.stdout.split("\0") if p]
        self.assertEqual(
            records[:10], [],
            f"{len(records)} experiment records are tracked; keep them on the local "
            "disk (docs/ARCHIVE.md)",
        )

    def test_only_reusable_inputs_are_public(self):
        kept = ["campaigns/templates/OBJECTIVE.example.md", "recipes/INDEX.md", "tasks/TEMPLATE.md"]
        dropped = [
            "targets/demo/checks.log", "targets/demo/ecosystem/intake.draft.json",
            "capture.nsys-rep", "capture.ncu-rep", "capture.gputrace/data", "profile.trace/data",
            ".netrc", ".npmrc", ".pypirc", "local.p12", "local.pfx",
            "runs/INDEX.md", "runs/s/RESULT.md", "runs/s/META.md", "campaigns/c/RESULT.md",
            "campaigns/m4-standalone-confirmation/original-output/new-report.md",
            "campaigns/c/OBJECTIVE.md", "reports/r/REPORT.md", "docs/research/r/SUMMARY.md",
            "scratch/probe.py", "experiments/trial/driver.py", "experiments/trial/tests/test_probe.py",
            "runs/s/TASK.md", "runs/s/diff.patch", "runs/s/evidence/gate.json",
            "runs/s/sub/RESULT.md", "campaigns/c/events.jsonl",
            "campaigns/c/campaign_state.json", "campaigns/c/calibration/receipt.json",
            "campaigns/c/hmz-evaluations/e/a.json", "reports/r/timing.json",
            "reports/r/raw/notes.md", "docs/research/r/MANIFEST.json", "docs/research/r/a.patch",
            "docs/research/r/campaigns/c/result.json", "docs/storage-cleanup/worktrees.json",
        ]
        for path in kept:
            with self.subTest(path=path):
                self.assertFalse(_ignored(path))
        for path in dropped:
            with self.subTest(path=path):
                self.assertTrue(_ignored(path))

    def test_pinned_inputs_exist(self):
        pinned = []
        for line in (ROOT / ".gitignore").read_text().splitlines():
            if line.startswith("!/campaigns/") and "*" not in line:
                pinned.append(line[2:])
            elif line.startswith("!/campaigns/") and line.endswith("/**") and line.count("*") == 2:
                pinned.append(line[2:-3])
        self.assertTrue(pinned)
        for path in pinned:
            with self.subTest(path=path):
                self.assertTrue((ROOT / path).exists(), "stale pinned input in .gitignore")


if __name__ == "__main__":
    unittest.main()
