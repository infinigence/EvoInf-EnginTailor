"""The control plane names enginetailor modules as data; those names must resolve.

Commit 119fdb9 moved every model lane into ``enginetailor/models/<lane>/`` and updated
the machine-readable control plane but not all of its fixtures, its exporter
profile, or ``guard.py``.  Nothing failed at import time, so the drift was only
visible when a campaign actually dispatched.  These checks are deliberately
cheap (no torch, no GPU, no network) so they can run as a pre-push gate.
"""

from __future__ import annotations

import importlib
import re
import subprocess
import unittest
from pathlib import Path

from orchestrate.change_policy import is_whole_file_protected
from orchestrate.exporter.profiles import profile
from orchestrate.guard import MODEL_SPECS, _MODEL_MODULE_RE

ROOT = Path(__file__).resolve().parents[1]


class ModuleLayout(unittest.TestCase):
    def test_source_map_covers_registered_families(self):
        from enginetailor.models._manifest import family_manifests, models_dir

        models = models_dir()
        guide = (models / "README.md").read_text()
        entries = set(re.findall(r"`(\w+/[\w/]+\.py)`", guide))
        for family in family_manifests():
            with self.subTest(family=family.name):
                paths = [path for path in entries if path.startswith(family.name + "/")]
                self.assertTrue(paths, "Document the execution path in the model source map")
                for path in paths:
                    self.assertTrue((models / path).is_file(), path)

    def test_every_model_specs_path_exists(self):
        for relative in MODEL_SPECS:
            with self.subTest(path=relative):
                self.assertTrue(
                    (ROOT / relative).is_file(), f"MODEL_SPECS names a missing file: {relative}"
                )

    def test_every_model_module_is_registered(self):
        """A lane's model module must be in MODEL_SPECS or guard.py rejects it."""
        for path in sorted(ROOT.glob("enginetailor/models/*/model*.py")):
            relative = path.relative_to(ROOT).as_posix()
            with self.subTest(path=relative):
                self.assertTrue(_MODEL_MODULE_RE.match(relative))
                self.assertIn(
                    relative,
                    MODEL_SPECS,
                    f"{relative} is an unregistered oracle module; add a MODEL_SPECS entry",
                )

    def test_model_modules_are_not_whole_file_protected(self):
        """Oracles are frozen per-function by MODEL_SPECS, not sealed whole-file.

        Sealing them whole-file silently disables the optimization loop: every
        candidate edit to a lane is auto-rejected before the gate ever runs.
        """
        for relative in MODEL_SPECS:
            if _MODEL_MODULE_RE.match(relative):
                with self.subTest(path=relative):
                    self.assertFalse(
                        is_whole_file_protected(relative),
                        f"{relative} is whole-file protected; the lane cannot be optimized",
                    )

    def test_every_exporter_profile_source_exists(self):
        from enginetailor.models import _manifest

        for spec in _manifest.exporter_profiles():
            for relative in spec.source_files:
                with self.subTest(profile=spec.name, path=relative):
                    self.assertTrue(
                        (ROOT / relative).exists(),
                        f"export profile {spec.name!r} names a missing source: {relative}",
                    )

    def test_every_documented_command_resolves(self):
        """A `python -m enginetailor.X` in live docs must name a real module.

        `runs/`, `campaigns/`, `tasks/` and the ledgers are excluded: they
        record commands as they were executed, and rewriting them would
        falsify the archive. runs/README.md carries the old -> new mapping.
        """
        archive_dirs = ("runs/", "campaigns/", "tasks/")
        archive_files = {"BACKLOG.md", "CAMPAIGNS.md", "EXPERIENCE.md", "docs/EXPERIMENT.md"}
        # deliberate stand-ins inside task-contract fixtures
        allowed = {"enginetailor.bench"}
        # this file necessarily quotes the pattern it checks
        skip = {Path(__file__).relative_to(ROOT).as_posix()}
        pattern = re.compile(r"python3? -m (enginetailor\.[A-Za-z0-9_.]+)")
        tracked = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files"],
            capture_output=True, text=True, check=True,
        ).stdout.split()
        dead = {}
        for relative in tracked:
            if relative.startswith(archive_dirs) or relative in archive_files:
                continue
            if relative in skip:
                continue
            try:
                text = (ROOT / relative).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for target in pattern.findall(text):
                target = target.rstrip(".")
                if target in allowed:
                    continue
                base = ROOT / target.replace(".", "/")
                if not base.with_suffix(".py").exists() and not base.is_dir():
                    dead.setdefault(target, []).append(relative)
        self.assertEqual(
            {}, dead, f"documented commands name missing modules: {sorted(dead)[:5]}"
        )

    def test_base_manifest_is_sorted_and_live(self):
        """make_base.sh fails closed on a stale lock, so keep it true.

        The published lock named 112 files the tree does not contain (.agents/,
        .claude/, optics/, pre-refactor enginetailor/ paths) and omitted the 105 files
        the lane refactor added, so step 0 of the documented campaign workflow
        could never pass.
        """
        manifest = ROOT / "base-manifest.paths"
        entries = [
            line.strip()
            for line in manifest.read_text(encoding="utf-8").split("\n")
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertEqual(
            sorted(entries), entries, "base-manifest.paths must be bytewise sorted"
        )
        self.assertEqual(
            len(set(entries)), len(entries), "base-manifest.paths has duplicates"
        )
        # make_base.sh generates this receipt inside the base worktree; it
        # is base-owned and never exists on main.
        generated = {".base-source.json"}
        missing = [
            e for e in entries if e not in generated and not (ROOT / e).exists()
        ]
        self.assertEqual(
            [], missing, f"{len(missing)} manifest entries name nothing: {missing[:5]}"
        )

    def test_registered_model_families_import(self):
        """serve_openai cannot load a model if a manifest's loader is stale."""
        from enginetailor.models import _manifest

        for spec in _manifest.model_families():
            with self.subTest(family=spec.name):
                module_name, _, attribute = spec.loader.partition(":")
                self.assertTrue(
                    callable(getattr(importlib.import_module(module_name), attribute))
                )
                importlib.import_module(f"enginetailor.models.{spec.name}.model")


if __name__ == "__main__":
    unittest.main()
