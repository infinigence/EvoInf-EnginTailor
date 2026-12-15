"""No tracked file may carry site-specific or personal identifiers.

The release scrub used to be a one-off text pass run at publication time. It
left the internal volume id in 226 files, wrote the literal token ``<home>``
into executable lines, and reverted this repository's own redactor fixture to
the real cluster id -- inside the very test that asserts it must never ship.

This makes the scrub a gate instead of a ritual: it runs on the tracked tree,
needs no GPU and no network, and fails the build rather than the release.

Paths in evidence belong in the canonical form
``scripts/capture_experiment_env.py`` emits: ``$HOME``, ``$DATA``, ``$REPO``.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# This file necessarily contains the patterns it forbids.
SELF = "tests/test_release_is_scrubbed.py"
# The redactor's own fixture uses synthetic stand-ins of the same shape.
SANITIZER_FIXTURE = "tests/test_capture_experiment_env.py"

FORBIDDEN = {
    "internal repository name": r"(?i)\bEngineTailor[-_]internal\b",
    "private provider alias": r"(?i)\bclaude[-_]fable\b",
    "embedded research ledger": r"(?i)# EngineTailor experience ledger",
    "local home directory": r"(?:/Users/(?!bob/|x/)|/home/(?!alice/|carol/))[\w.-]+/",
    "internal volume id": r"OS-oKqEXySb",
    "shared per-user mount": r"/mnt/users/",
    "personal identifiers": r"(?<![A-Za-z0-9])(?:qinhaiyan|wangxiaojian|caozhisen|wwxq"
    r"|lichangye|wanrui|claude-lsh|yusan)(?![A-Za-z0-9])",
    "raw GPU UUID": r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
    "internal project or machine names": r"(?i)(?<![A-Za-z0-9])(?:kersor|sm103-?m3|bw1100"
    r"|aneweave|soundmind)(?![A-Za-z])",
    "removed model adapters": r"enginetailor[/.]models[/.](?:flux|kimi|llamacpp|minicpm"
    r"|omdepth|qwen_image21|qwen3_asr)(?![A-Za-z0-9_])",
}

# Redaction damage: a stand-in that replaced a real path and left it unusable.
# `<repo>` and `<worktree-root>` are authored "fill this in" placeholders and
# are deliberately not listed.
BROKEN_PLACEHOLDERS = r"<home>|<workdir>|<external-source>"


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True
    )
    return [p for p in out.stdout.split("\n") if p]


class ReleaseIsScrubbed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = _tracked()

    def test_private_records_are_not_published(self):
        blocked = {"STATUS.md", "BACKLOG.md", "CAMPAIGNS.md", "EXPERIENCE.md",
                   "enginetailor/models/inkling2/testdata/inkling2-prompts.json",
                   "enginetailor/models/inkling2/testdata/inkling2-reference.json"}
        prefixes = ("runs/", "reports/", "experiments/", ".audit/", "docs/research/")
        hits = [name for name in self.files if name in blocked or name.startswith(prefixes)
                or re.search(FORBIDDEN["private provider alias"], name)]
        self.assertEqual([], hits[:5], f"{len(hits)} private paths in release")

    def _scan(self, pattern: str, *, skip: set[str] = frozenset()) -> list[str]:
        rx = re.compile(pattern)
        hits = []
        for relative in self.files:
            if relative in skip:
                continue
            path = ROOT / relative
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue  # binary or unreadable: not a text leak
            if rx.search(text):
                hits.append(relative)
        return hits

    def test_no_site_or_personal_identifiers(self):
        for label, pattern in FORBIDDEN.items():
            with self.subTest(pattern=label):
                hits = self._scan(pattern, skip={SELF, SANITIZER_FIXTURE})
                self.assertEqual(
                    [], hits, f"{label} present in {len(hits)} file(s): {hits[:5]}"
                )

    def test_no_broken_redaction_placeholders(self):
        hits = self._scan(BROKEN_PLACEHOLDERS, skip={SELF})
        self.assertEqual(
            [],
            hits,
            "redaction left an unusable stand-in (use $HOME/$DATA/$REPO) in "
            f"{len(hits)} file(s): {hits[:5]}",
        )

    def test_every_shell_script_still_parses(self):
        """The scrub wrote `<home>` into executable lines and broke 7 scripts."""
        broken = []
        for relative in self.files:
            if not relative.endswith(".sh"):
                continue
            result = subprocess.run(
                ["bash", "-n", str(ROOT / relative)], capture_output=True
            )
            if result.returncode != 0:
                broken.append(relative)
        self.assertEqual([], broken, f"shell scripts do not parse: {broken}")


if __name__ == "__main__":
    unittest.main()
