"""CPU tests for the measurement-path guard: arms, out dirs, host preflight, criteria.

The failure this suite reproduces is the one that cost a full ABBA run: a driver
compares its passed ``--baseline`` string against the full ``HEAD`` recorded by
the arm child, so a short SHA fails after the arm has run.  ``launch`` must pass
the resolved full SHA and must make an interrupted ``--out`` rerunnable.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from enginetailor.tools import measure_guard as guard

DRIVER = textwrap.dedent(
    """
    import argparse, json, pathlib, subprocess, sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo")
    parser.add_argument("--baseline")
    parser.add_argument("--out")
    parser.add_argument("--mode", default="ok")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    recorded = subprocess.check_output(
        ["git", "-C", args.repo, "rev-parse", args.baseline], text=True
    ).strip()
    # This is the abba_driver comparison that reported "timed arm source differs":
    # the child records the full commit while the parent still holds the raw string.
    if args.baseline != recorded:
        print("timed arm source differs", file=sys.stderr)
        sys.exit(4)
    if args.mode == "partial":
        (out / "partial.txt").write_text("half a run")
        sys.exit(1)
    (out / "report.json").write_text(json.dumps({"ok": True}))
    """
)


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(proc.stderr or proc.stdout)
    return proc.stdout.strip()


def capture(function, *args, **kwargs):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = function(*args, **kwargs)
    return code, buffer.getvalue()


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def make_repo(self) -> tuple[Path, str, str]:
        repo = self.tmp / "repo"
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "config", "user.name", "test")
        git(repo, "config", "user.email", "test@example.invalid")
        (repo / "a.txt").write_text("a")
        git(repo, "add", "a.txt")
        git(repo, "commit", "-qm", "first")
        baseline = git(repo, "rev-parse", "HEAD")
        (repo / "b.txt").write_text("b")
        git(repo, "add", "b.txt")
        git(repo, "commit", "-qm", "second")
        return repo, baseline, git(repo, "rev-parse", "HEAD")

    def make_driver(self) -> Path:
        path = self.tmp / "driver.py"
        path.write_text(DRIVER)
        return path

    def make_criteria(self) -> Path:
        path = self.tmp / "criteria.md"
        path.write_text("# run\n\n## 3. 判据\n\n- five positive blocks\n- median gain > floor\n")
        return path


    def clean_patches(self):
        return [
            mock.patch.object(guard, "disk_free_gib", return_value=100.0),
            mock.patch.object(guard, "swap_used_mib", return_value=100.0),
            mock.patch.object(guard, "load1", return_value=1.0),
            mock.patch.object(guard, "thermal_pressure", return_value=0),
            mock.patch.object(guard, "lock_holders", return_value=[
                {"path": "/tmp/lock", "exists": True, "holder_pids": []}
            ]),
            mock.patch.object(guard, "cache_state", return_value={
                "path": "/cache", "exists": True, "bytes": 2 ** 30, "gib": 1.0,
                "files": 10, "mlpackage": 32, "mlmodelc": 0, "packages": 32,
            }),
            mock.patch.object(guard, "default_cache_paths", return_value=[]),
            mock.patch.object(guard, "worktree_report", return_value={
                "count": 5, "paths": [], "error": None
            }),
            mock.patch.object(guard, "orphan_processes", return_value={
                "error": None, "min_hours": 6.0, "scanned": 300, "suspects": []
            }),
        ]


class ArmTests(TempDirTest):
    def test_short_sha_resolves_to_the_full_commit(self):
        repo, full, head = self.make_repo()
        self.assertEqual(guard.resolve_commit(repo, full[:8]), full)
        self.assertEqual(guard.resolve_commit(repo, "HEAD"), head)

    def test_unknown_revision_is_refused_before_anything_runs(self):
        repo, _, _ = self.make_repo()
        with self.assertRaises(guard.GuardError) as caught:
            guard.resolve_commit(repo, "deadbeef")
        self.assertIn("cannot resolve", str(caught.exception))
        self.assertIn("full 40-hex SHA", str(caught.exception))

    def test_arm_report_marks_a_resolved_short_sha(self):
        repo, full, head = self.make_repo()
        result = guard.check_arms(repo, full[:8], "HEAD")
        self.assertEqual(result["candidate"]["commit"], head)
        self.assertTrue(result["ok"])
        self.assertEqual(result["baseline"]["commit"], full)
        self.assertTrue(result["baseline"]["resolved_from_short"])
        self.assertFalse(result["candidate"]["resolved_from_short"])

    def test_same_arm_is_refused_unless_explicitly_allowed(self):
        repo, full, _ = self.make_repo()
        self.assertFalse(guard.check_arms(repo, full, full)["ok"])
        self.assertTrue(guard.check_arms(repo, full, full, require_distinct=False)["ok"])

    def test_check_arms_cli_exit_codes(self):
        repo, full, _ = self.make_repo()
        code, printed = capture(guard.main, ["check-arms", "--repo", str(repo), "--baseline", full[:8]])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)["baseline"]["commit"], full)
        code, _ = capture(guard.main, ["check-arms", "--repo", str(repo), "--baseline", "not-a-ref"])
        self.assertEqual(code, 3)


class OutputDirTests(TempDirTest):
    def test_classification(self):
        self.assertEqual(guard.classify_out(self.tmp / "absent")["kind"], "absent")

        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertEqual(guard.classify_out(empty)["kind"], "empty")

        partial = self.tmp / "partial"
        partial.mkdir()
        (partial / "block-0-A.json").write_text("{}")
        self.assertEqual(guard.classify_out(partial)["kind"], "partial")

        complete = self.tmp / "complete"
        complete.mkdir()
        (complete / "report.json").write_text("{}")
        self.assertEqual(guard.classify_out(complete)["kind"], "complete")

        result_md = self.tmp / "result-md"
        result_md.mkdir()
        (result_md / "RESULT.md").write_text("# conclusion\n")
        reported = guard.classify_out(result_md)
        self.assertEqual(reported["kind"], "complete")
        self.assertTrue(reported["result_md_present"])
        self.assertFalse(reported["report_present"])

        preregistered = self.tmp / "meta-only"
        preregistered.mkdir()
        (preregistered / "META.md").write_text("# pre-registration\n")
        meta = guard.classify_out(preregistered)
        self.assertEqual(meta["kind"], "partial", "META.md alone is not a finished run")
        self.assertTrue(meta["meta_md_present"])
        self.assertFalse(meta["result_md_present"])

        blocked = self.tmp / "file"
        blocked.write_text("not a directory")
        self.assertEqual(guard.classify_out(blocked)["kind"], "blocked")

    def test_a_completed_guard_sidecar_is_complete_without_report_json(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "block-0-A.json").write_text("{}")
        sidecar = guard.out_sidecar(out)
        sidecar.mkdir()
        (sidecar / "guard.json").write_text(json.dumps({"state": "completed", "exit_code": 0}))
        self.assertEqual(guard.classify_out(out)["kind"], "complete")

    def test_quarantine_preserves_the_partial_run_and_its_sidecar(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "block-0-A.json").write_text("evidence")
        sidecar = guard.out_sidecar(out)
        sidecar.mkdir()
        (sidecar / "guard.json").write_text("{}")
        plan = guard.prepare_out(out, moment=datetime(2026, 11, 13, tzinfo=timezone.utc))
        self.assertEqual(plan["action"], "quarantined")
        self.assertEqual(len(plan["quarantined"]), 2)
        self.assertFalse(out.exists())
        self.assertFalse(sidecar.exists())
        moved = {Path(row["from"]).name: Path(row["to"]) for row in plan["quarantined"]}
        self.assertEqual((moved["run"] / "block-0-A.json").read_text(), "evidence")
        self.assertIn("20261113T000000Z", moved["run"].name)

    def test_a_completed_run_is_refused_without_an_explicit_flag(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "report.json").write_text("{}")
        with self.assertRaises(guard.GuardError) as caught:
            guard.prepare_out(out)
        self.assertIn("--replace-complete", str(caught.exception))
        plan = guard.prepare_out(out, replace_complete=True)
        self.assertEqual(plan["action"], "quarantined")
        self.assertFalse(out.exists())

    def test_a_result_md_run_is_refused_but_meta_only_is_quarantined(self):
        """The real receipt is RESULT.md; META.md alone is only pre-registration."""
        finished = self.tmp / "finished"
        finished.mkdir()
        (finished / "RESULT.md").write_text("# conclusion\n")
        with self.assertRaises(guard.GuardError) as caught:
            guard.prepare_out(finished)
        self.assertIn("--replace-complete", str(caught.exception))
        self.assertTrue((finished / "RESULT.md").is_file())
        replaced = guard.prepare_out(finished, replace_complete=True)
        self.assertEqual(replaced["action"], "quarantined")
        moved = list(self.tmp.glob("finished.attempt-*"))
        self.assertEqual(len(moved), 1)
        self.assertEqual((moved[0] / "RESULT.md").read_text(), "# conclusion\n")

        preregistered = self.tmp / "preregistered"
        preregistered.mkdir()
        (preregistered / "META.md").write_text("# pre-registration\n")
        plan = guard.prepare_out(preregistered, moment=datetime(2026, 11, 14, tzinfo=timezone.utc))
        self.assertEqual(plan["action"], "quarantined")
        moved = list(self.tmp.glob("preregistered.attempt-*"))
        self.assertEqual(len(moved), 1)
        self.assertEqual((moved[0] / "META.md").read_text(), "# pre-registration\n")

    def test_absent_out_is_used_without_creating_it(self):
        out = self.tmp / "fresh"
        self.assertEqual(guard.prepare_out(out)["action"], "use")
        self.assertFalse(out.exists())

    def test_dangerous_paths_are_refused(self):
        with self.assertRaises(guard.GuardError):
            guard.prepare_out(Path.cwd())
        target = self.tmp / "target"
        target.mkdir()
        link = self.tmp / "link"
        link.symlink_to(target)
        with self.assertRaises(guard.GuardError):
            guard.prepare_out(link)

    def test_check_out_cli_classifies_and_quarantines(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "partial.txt").write_text("x")
        code, printed = capture(guard.main, ["check-out", "--out", str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)["out"]["kind"], "partial")
        code, printed = capture(guard.main, ["check-out", "--out", str(out), "--quarantine"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)["action"], "quarantined")


class CriteriaTests(TempDirTest):
    def test_json_requires_metric_and_decision_rule(self):
        valid = self.tmp / "criteria.json"
        valid.write_text(json.dumps({"metric": "ms", "decision_rule": "5/5 positive"}))
        self.assertTrue(guard.validate_criteria(valid)["ok"])
        invalid = self.tmp / "bad.json"
        invalid.write_text(json.dumps({"metric": "ms"}))
        self.assertFalse(guard.validate_criteria(invalid)["ok"])
        broken = self.tmp / "broken.json"
        broken.write_text("{")
        self.assertFalse(guard.validate_criteria(broken)["ok"])

    def test_markdown_needs_a_nonempty_criteria_section(self):
        good = self.tmp / "good.md"
        good.write_text("## 2. 预注册判据\n\n阈值与测法同时落盘。\n")
        self.assertTrue(guard.validate_criteria(good)["ok"])
        empty = self.tmp / "empty-section.md"
        empty.write_text("## 判据\n\n## 其他\n\n正文\n")
        self.assertFalse(guard.validate_criteria(empty)["ok"])
        unrelated = self.tmp / "unrelated.md"
        unrelated.write_text("# notes\n\nnothing here\n")
        self.assertFalse(guard.validate_criteria(unrelated)["ok"])

    def test_missing_and_empty_files_are_refused(self):
        self.assertFalse(guard.validate_criteria(self.tmp / "missing.md")["ok"])
        blank = self.tmp / "blank.md"
        blank.write_text("   \n")
        self.assertFalse(guard.validate_criteria(blank)["ok"])


class HostTests(TempDirTest):
    def test_swap_parsing_covers_macos_formats(self):
        self.assertEqual(guard.parse_swap_used_mib("total = 4096.00M  used = 893.56M  free = 0.00M"), 893.56)
        self.assertEqual(guard.parse_swap_used_mib("total = 4.00G  used = 1.50G"), 1536.0)
        self.assertIsNone(guard.parse_swap_used_mib(None))
        self.assertIsNone(guard.parse_swap_used_mib("nothing"))

    def test_worktree_list_parser(self):
        text = "worktree /a\nHEAD 1\n\nworktree /b\nHEAD 2\n"
        self.assertEqual(guard.parse_worktree_list(text), ["/a", "/b"])

    def test_cache_state_counts_packages_and_bytes(self):
        cache = self.tmp / "cache"
        package = cache / "a.mlpackage"
        package.mkdir(parents=True)
        (package / "w.bin").write_bytes(b"x" * 1024)
        compiled = cache / "b.mlmodelc"
        compiled.mkdir()
        (compiled / "c.bin").write_bytes(b"y" * 2048)
        row = guard.cache_state(cache)
        self.assertTrue(row["exists"])
        self.assertEqual(row["packages"], 2)
        self.assertEqual(row["mlpackage"], 1)
        self.assertEqual(row["mlmodelc"], 1)
        self.assertEqual(row["bytes"], 3072)

    def test_default_cache_paths_expands_the_lane_families(self):
        """Lane-named families, not a hard-coded list of system paths."""
        home = self.tmp / "home"
        caches = home / "Library/Caches"
        (caches / "apxinf-lane").mkdir(parents=True)
        (caches / "apxinf_model-lane").mkdir()
        (caches / "r9_bw").mkdir()
        (caches / "com.apple.e5rt.e5bundlecache").mkdir()
        (home / "Library/Developer/CoreML").mkdir(parents=True)
        (home / ".cache/enginetailor").mkdir(parents=True)
        with mock.patch.dict(os.environ, {"HOME": str(home)}):
            found = {path.relative_to(home).as_posix()
                     for path in guard.default_cache_paths()}
        self.assertEqual(found, {
            "Library/Caches/apxinf-lane",
            "Library/Caches/apxinf_model-lane",
            "Library/Caches/r9_bw",
            "Library/Caches/com.apple.e5rt.e5bundlecache",
            "Library/Developer/CoreML",
            ".cache/enginetailor",
        })

    def test_a_glob_that_matches_a_parent_keeps_the_lane_child_rows(self):
        """A broader family must not count the parent and its children twice."""
        home = self.tmp / "home"
        parent = home / "Library/Caches/apxinf"
        (parent / "child").mkdir(parents=True)
        with mock.patch.dict(os.environ, {"HOME": str(home)}), \
             mock.patch.object(guard, "DEFAULT_CACHE_GLOBS",
                               ("~/Library/Caches/**",)):
            found = {path.relative_to(home).as_posix()
                     for path in guard.default_cache_paths()}
        self.assertIn("Library/Caches/apxinf/child", found)
        self.assertNotIn("Library/Caches/apxinf", found)

    def test_clean_host_passes(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"])
        self.assertTrue(result["ok"], result["failures"])

    def test_each_gate_fails_closed(self):
        cases = {
            "disk": {"disk_free_gib": 1.0},
            "swap": {"swap_used_mib": 9000.0},
            "load": {"load1": 9.0},
            "thermal": {"thermal_pressure": 2},
            "lock": {"lock_holders": [{"path": "/tmp/lock", "exists": True, "holder_pids": [42]}]},
            "cache-missing": {"cache_state": {
                "path": "/cache", "exists": False, "bytes": 0, "gib": 0.0,
                "files": 0, "mlpackage": 0, "mlmodelc": 0, "packages": 0,
            }},
        }
        for label, override in cases.items():
            with self.subTest(label=label):
                patches = self.clean_patches()
                for patch in patches:
                    patch.start()
                    self.addCleanup(patch.stop)
                with mock.patch.object(guard, next(iter(override)), return_value=next(iter(override.values()))):
                    result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"])
                self.assertFalse(result["ok"], label)

    def test_cache_package_floor_and_worktree_gate(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        thresholds = guard.HostThresholds(min_cache_packages=64)
        result = guard.preflight(repo=self.tmp, disk_path=self.tmp,
                                 thresholds=thresholds, caches=["/cache"])
        self.assertFalse(result["ok"])
        self.assertIn("32 package(s)", " ".join(result["failures"]))

        with mock.patch.object(guard, "worktree_report", return_value={
            "count": 30, "paths": [], "error": None
        }):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"],
                                     thresholds=guard.HostThresholds(max_worktrees=20))
        self.assertFalse(result["ok"])
        self.assertIn("30 worktrees", " ".join(result["failures"]))
        with mock.patch.object(guard, "worktree_report", return_value={
            "count": 30, "paths": [], "error": None
        }):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"])
        self.assertTrue(result["ok"])
        joined = " ".join(result["warnings"])
        self.assertIn("scripts/prune-merged-worktrees.sh --older-than=2", joined)
        self.assertIn("safe to remove", joined)
        self.assertIn("dirty", joined)
        self.assertIn("must be kept", joined)

    def test_default_cache_roots_are_scanned_and_the_total_warns(self):
        """The round-56 miss: 11.39 GiB sat beside a disk failure and was not reported."""
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        rows = {
            "/cache/a": {"path": "/cache/a", "exists": True, "bytes": 5 * 2 ** 30,
                         "gib": 5.0, "files": 100, "mlpackage": 0, "mlmodelc": 0,
                         "packages": 0},
            "/cache/b": {"path": "/cache/b", "exists": True, "bytes": 5 * 2 ** 30,
                         "gib": 5.0, "files": 200, "mlpackage": 0, "mlmodelc": 0,
                         "packages": 0},
            "/cache/absent": {"path": "/cache/absent", "exists": False, "bytes": 0,
                              "gib": 0.0, "files": 0, "mlpackage": 0, "mlmodelc": 0,
                              "packages": 0},
        }
        with mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path("/cache/a"), Path("/cache/b"),
                                             Path("/cache/absent")]), \
             mock.patch.object(guard, "cache_state",
                               side_effect=lambda path: dict(rows[str(path)])):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp)
        self.assertTrue(result["ok"], result["failures"])
        self.assertEqual(result["facts"]["cache_default_scan"], True)
        self.assertEqual([row["source"] for row in result["facts"]["caches"]],
                         ["default", "default", "default"])
        self.assertEqual(result["facts"]["named_total_gib"], 10.0)
        self.assertEqual(result["facts"]["named_total_files"], 300)
        joined = " ".join(result["warnings"])
        self.assertIn("known cache roots total 10.00 GiB", joined)
        self.assertIn("先看缓存再看 worktree", joined)
        self.assertFalse(any("missing" in failure for failure in result["failures"]),
                         "an absent optional default root is not a failure")

    def test_one_oversize_root_warns_with_its_size_and_files(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        row = {"path": "/cache/big", "exists": True, "bytes": 9 * 2 ** 30,
               "gib": 9.0, "files": 30706, "mlpackage": 0, "mlmodelc": 0,
               "packages": 0}
        with mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path("/cache/big")]), \
             mock.patch.object(guard, "cache_state", return_value=dict(row)):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp)
        joined = " ".join(result["warnings"])
        self.assertIn("cache /cache/big is 9.00 GiB (30706 files)", joined)
        self.assertIn("max_cache_gib 8.00 GiB", joined)
        self.assertIn("先看缓存再看 worktree", joined)

    def test_max_cache_gib_zero_disables_the_upper_warning(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        row = {"path": "/cache/huge", "exists": True, "bytes": 99 * 2 ** 30,
               "gib": 99.0, "files": 1, "mlpackage": 0, "mlmodelc": 0,
               "packages": 0}
        with mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path("/cache/huge")]), \
             mock.patch.object(guard, "cache_state", return_value=dict(row)):
            result = guard.preflight(
                repo=self.tmp, disk_path=self.tmp,
                thresholds=guard.HostThresholds(max_cache_gib=0.0),
            )
        self.assertFalse(any("max_cache_gib" in warning for warning in result["warnings"]))

    def test_explicit_cache_is_not_scanned_twice(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path("/cache")]):
            result = guard.preflight(
                repo=self.tmp, disk_path=self.tmp, caches=["/cache"],
                thresholds=guard.HostThresholds(max_cache_gib=0.5),
            )
        self.assertEqual(len(result["facts"]["caches"]), 1)
        self.assertEqual(result["facts"]["caches"][0]["source"], "explicit")
        self.assertEqual(result["facts"]["named_total_gib"], 1.0)
        joined = " ".join(result["warnings"])
        self.assertIn("cache /cache is 1.00 GiB", joined)

    def test_cli_exposes_the_upper_bound_and_the_default_scan_switch(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path("/cache/default")]):
            code, printed = capture(
                guard.main,
                ["preflight", "--repo", str(self.tmp), "--disk-path", str(self.tmp),
                 "--no-default-cache-scan", "--no-process-scan"],
            )
            self.assertEqual(code, 0, printed)
            payload = json.loads(printed)
            self.assertEqual(payload["thresholds"]["max_cache_gib"], 8.0)
            self.assertFalse(payload["facts"]["cache_default_scan"])
            self.assertEqual(payload["facts"]["caches"], [])
            self.assertIsNone(payload["facts"]["named_total_gib"],
                              "not scanned is null, not 0.0")

            code, printed = capture(
                guard.main,
                ["preflight", "--repo", str(self.tmp), "--disk-path", str(self.tmp),
                 "--max-cache-gib", "2", "--no-process-scan"],
            )
            self.assertEqual(code, 0, printed)
            payload = json.loads(printed)
            self.assertEqual(payload["thresholds"]["max_cache_gib"], 2.0)
            self.assertTrue(payload["facts"]["cache_default_scan"])
            self.assertEqual([row["source"] for row in payload["facts"]["caches"]],
                             ["default"])
            self.assertEqual(payload["facts"]["named_total_gib"], 1.0,
                             "the default scan did measure this root")

    def test_preflight_cli_exit_codes(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        code, printed = capture(
            guard.main,
            ["preflight", "--repo", str(self.tmp), "--disk-path", str(self.tmp),
             "--cache", "/cache", "--min-cache-packages", "32"],
        )
        self.assertEqual(code, 0, printed)
        self.assertTrue(json.loads(printed)["ok"])

        with mock.patch.object(guard, "disk_free_gib", return_value=1.0):
            code, printed = capture(
                guard.main,
                ["preflight", "--repo", str(self.tmp), "--disk-path", str(self.tmp)],
            )
        self.assertEqual(code, 3)
        self.assertFalse(json.loads(printed)["ok"])


# One `ps -Ao pid,ppid,etime,command` table, built from real rows seen on the two
# hosts in round 57.  The daemons are the negative control: on the audit mini,
# 479 of 579 processes were older than six hours and only 5 were experiment
# leftovers, so a check that keys on age alone reports 474 false positives.
PS_TABLE = """  PID  PPID     ELAPSED COMMAND
    1     0 05-04:26:58 /sbin/launchd
  511     1 05-04:13:30 /usr/libexec/logd
  513     1 05-04:13:30 /usr/libexec/smd
  577     1 05-04:13:30 /usr/sbin/bluetoothd
  550     1 05-04:13:30 /usr/libexec/thermalmonitord
58988     1 02-10:54:46 zsh -c cd ~/src/apxinf-metal/clef-lut6-residency/devlocal/anesched-class-registry; until grep -q "^real" all.log 2>/dev/null; do sleep 15; done
92283     1 02-17:03:27 /bin/zsh -c eval 'until [ -s results/abba/logs/aa-0.log ]; do sleep 20; done; echo started'
  215   213 02-16:41:11 tail -F /Users/x/clef-w1-extend/devlocal/clef-w1-extend-8352/results/abba-r40/logs/aa-0.log
14316     1 03-12:28:10 tail -n +1 -f /Users/x/splitk-m4/placement.log
 7001     1    05:59:00 zsh -c until [ -s out.log ]; do sleep 5; done
 7002     1       14:22 python3 devlocal/scripts/abba_driver_grid.py --baseline deadbeef
 7003     1 01-02:03:04 /usr/bin/python3 -m http.server
"""


class CacheSweepTests(TempDirTest):
    """`--cache-sweep`: the question a glob family cannot answer.

    Round 58 chased a disk alarm to worktrees first.  The glob families added in
    #367 name the lane caches somebody already knew about; the sweep is for the
    ones nobody thought to add, which on this host were `vproj_compile_probe`
    and `sdpa_probe` at about 1 GiB each -- names that say nothing about caching.
    """

    def make_cache(self, root, name, mib):
        path = root / name
        (path / "model.mlmodelc").mkdir(parents=True)
        (path / "model.mlmodelc" / "weights.bin").write_bytes(b"x" * (mib * 2 ** 20))
        return path

    def fake_home(self):
        """`~/Library/Caches` with one named lane cache and two unnamed ones."""
        caches = self.tmp / "Library" / "Caches"
        caches.mkdir(parents=True)
        named = self.make_cache(caches, "apxinf-lane", 8)
        probe = self.make_cache(caches, "vproj_compile_probe", 12)
        small = self.make_cache(caches, "tiny_probe", 1)
        globs = (str(caches / "apxinf*"),)
        return caches, named, probe, small, globs

    def preflight(self, **kwargs):
        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("cache_state",)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        kwargs.setdefault("repo", self.tmp)
        kwargs.setdefault("disk_path", self.tmp)
        return guard.preflight(**kwargs)

    def test_the_sweep_finds_a_cache_the_globs_do_not_name(self):
        """The requirement this switch exists for, pinned on the real fixture.

        `vproj_compile_probe` is the directory that actually hid on this host:
        no glob family matches it, and no amount of editing the families finds
        the *next* one.
        """
        _, named, probe, _, globs = self.fake_home()
        with mock.patch.object(guard, "DEFAULT_CACHE_GLOBS", globs):
            listed = guard.default_cache_paths()
            swept = guard.cache_sweep_paths(min_gib=0.005)
        self.assertEqual(listed, [named], "the globs name only what they were told")
        self.assertIn(probe, swept, "the sweep names what nobody told them")
        self.assertNotIn(named, swept, "a directory already listed is not reported twice")

    def test_the_sweep_is_off_by_default(self):
        """It costs ~3 s against ~0.4 s, so it must not fire unasked."""
        _, _, _, _, globs = self.fake_home()
        with mock.patch.object(guard, "DEFAULT_CACHE_GLOBS", globs):
            with mock.patch.object(guard, "cache_sweep_paths",
                                   side_effect=AssertionError("must not sweep")):
                result = self.preflight()
        self.assertTrue(all(row["source"] != "sweep" for row in result["facts"]["caches"]))

    def test_a_swept_cache_is_reported_with_its_size_and_file_count(self):
        _, _, probe, _, globs = self.fake_home()
        with mock.patch.object(guard, "DEFAULT_CACHE_GLOBS", globs):
            result = self.preflight(
                cache_sweep=True,
                thresholds=guard.HostThresholds(cache_sweep_min_gib=0.005),
            )
        rows = {row["path"]: row for row in result["facts"]["caches"]}
        self.assertEqual(rows[str(probe)]["source"], "sweep")
        self.assertEqual(rows[str(probe)]["files"], 1)
        warning = next(w for w in result["warnings"] if str(probe) in w)
        self.assertIn("not named by the known cache globs", warning)

    def test_a_swept_cache_warns_and_never_fails(self):
        """Same contract as every other cache row: a lead, not a refusal."""
        _, _, _, _, globs = self.fake_home()
        with mock.patch.object(guard, "DEFAULT_CACHE_GLOBS", globs):
            result = self.preflight(
                cache_sweep=True,
                thresholds=guard.HostThresholds(cache_sweep_min_gib=0.005),
            )
        self.assertTrue(result["ok"], result["failures"])
        self.assertEqual(result["failures"], [])

    def test_the_floor_keeps_small_directories_out(self):
        """A sweep that reports every sibling is noise, not a check."""
        _, _, probe, small, globs = self.fake_home()
        with mock.patch.object(guard, "DEFAULT_CACHE_GLOBS", globs):
            swept = guard.cache_sweep_paths(min_gib=0.008)
        self.assertIn(probe, swept)
        self.assertNotIn(small, swept, "1 MiB is below the floor")

    def test_the_disk_gate_tells_you_the_switch_exists(self):
        """A switch nobody knows about is the same as no switch."""
        patches = [patch for patch in self.clean_patches()
                   if patch.attribute != "disk_free_gib"]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "disk_free_gib", return_value=1.0):
            with mock.patch.object(guard, "DEFAULT_CACHE_GLOBS", ()):
                result = guard.preflight(repo=self.tmp, disk_path=self.tmp)
        self.assertFalse(result["ok"])
        failure = next(f for f in result["failures"] if "free disk" in f)
        self.assertIn("--cache-sweep", failure)


class CacheTotalTests(TempDirTest):
    """The switch may add information; it may not move the criterion.

    Round 59 measured `--cache-sweep` doing both: the line named "known cache
    roots total" counted the swept rows as well (18.16 GiB against 15.26 GiB on
    this host), and a swept root over the limit suppressed that line entirely
    through the shared oversize flag.  A name that reports a different number
    than it says is the F6 failure again -- it answers, and answers wrongly.
    """

    def run_preflight(self, named, swept, **kwargs):
        """`named` and `swept` map a path to its GiB; `swept` is what the sweep found."""
        sizes = dict(named)
        sizes.update(swept)

        def state(path):
            gib = sizes[str(path)]
            return {"path": str(path), "exists": True, "bytes": int(gib * 2 ** 30),
                    "gib": gib, "files": 10, "mlpackage": 0, "mlmodelc": 0,
                    "packages": 0}

        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("cache_state", "default_cache_paths")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "cache_state", side_effect=state), \
             mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path(path) for path in named]), \
             mock.patch.object(guard, "cache_sweep_paths",
                               return_value=[Path(path) for path in swept]):
            return guard.preflight(repo=self.tmp, disk_path=self.tmp, **kwargs)

    NAMED = {"/cache/a": 5.0, "/cache/b": 5.0}
    SWEPT = {"/cache/outside": 4.0}

    def test_the_known_roots_total_counts_only_the_known_roots(self):
        result = self.run_preflight(self.NAMED, self.SWEPT, cache_sweep=True)
        self.assertEqual(result["facts"]["named_total_gib"], 10.0,
                         "4 GiB nobody named is not part of the named total")
        self.assertEqual(result["facts"]["named_total_files"], 20)
        joined = " ".join(result["warnings"])
        self.assertIn("known cache roots total 10.00 GiB (20 files, 2 existing dir(s))",
                      joined)
        self.assertNotIn("14.00 GiB", joined)

    def test_what_the_sweep_found_is_totalled_on_its_own_line(self):
        result = self.run_preflight(self.NAMED, self.SWEPT, cache_sweep=True)
        self.assertEqual(result["facts"]["sweep_extra_gib"], 4.0)
        self.assertEqual(result["facts"]["sweep_extra_files"], 10)
        line = next(w for w in result["warnings"] if "outside the known globs" in w)
        self.assertIn("4.00 GiB (10 files, 1 dir(s))", line)
        self.assertIn("not counted in the known cache roots total", line)

    def test_the_switch_does_not_change_the_known_roots_verdict(self):
        """The differential the previous round missed: same host, same answer."""
        off = self.run_preflight(self.NAMED, self.SWEPT)
        on = self.run_preflight(self.NAMED, self.SWEPT, cache_sweep=True)
        for fact in ("named_total_gib", "named_total_files"):
            self.assertEqual(off["facts"][fact], on["facts"][fact], fact)
        known = lambda result: [w for w in result["warnings"]
                                if w.startswith("known cache roots total")]
        self.assertEqual(known(off), known(on),
                         "the sweep may add lines, never rewrite this one")
        # Round 59 wrote `assertEqual(..., 0.0)` here, which pinned the very bug
        # round 63 fixed: with no sweep this total is not zero, it is unmeasured.
        # A test asserting the wrong behaviour is how a bug survives a suite.
        self.assertIsNone(off["facts"]["sweep_extra_gib"],
                          "no sweep means unmeasured, not 'nothing out there'")
        self.assertFalse(any("outside the known globs" in w for w in off["warnings"]),
                         "no sweep, no sweep line")

    def test_an_oversize_swept_root_does_not_suppress_the_known_roots_total(self):
        """The second-order half of the same bug.

        The known-roots total is skipped when a single named root already screams.
        Before round 59 a *swept* root set that same flag, so turning the switch on
        silenced the total for the rows the switch does not even cover.
        """
        result = self.run_preflight(self.NAMED, {"/cache/huge": 20.0}, cache_sweep=True)
        joined = " ".join(result["warnings"])
        self.assertIn("known cache roots total 10.00 GiB", joined)
        self.assertIn("cache /cache/huge is 20.00 GiB", joined)
        self.assertTrue(result["ok"], result["failures"])

    def test_an_oversize_swept_root_still_earns_the_read_caches_first_advice(self):
        """Suppressing the criterion must not suppress the lead."""
        result = self.run_preflight({"/cache/a": 0.5}, {"/cache/huge": 20.0},
                                    cache_sweep=True)
        self.assertFalse(
            [w for w in result["warnings"] if w.startswith("known cache roots total")],
            "0.5 GiB of named roots is under the limit",
        )
        self.assertIn("先看缓存再看 worktree", " ".join(result["warnings"]))


class ExplicitCacheTests(TempDirTest):
    """`--cache` adds a row; it may not move the criterion or remove a known root.

    Round 60 took evidence before touching anything, and the four combinations
    split in two.  What `--cache` *selects* was already right -- it appends to
    the known roots and `--no-default-cache-scan` is the only way to turn that
    scan off -- so those are pinned here rather than changed.  What `--cache`
    *decided* was not: on this host `--cache ~/.cache/huggingface` moved the
    known-roots total from 15.26 to 17.15 GiB, and `--cache ~/Library/Caches`
    (a path this tool's own docs recommend) dropped 20 lane roots from the rows
    altogether and silenced the total line with them.
    """

    KNOWN = {"/known/a": 5.0, "/known/b": 5.0}

    def run_preflight(self, sizes, **kwargs):
        def state(path):
            gib = sizes[str(path)]
            return {"path": str(path), "exists": True, "bytes": int(gib * 2 ** 30),
                    "gib": gib, "files": 10, "mlpackage": 0, "mlmodelc": 0,
                    "packages": 0}

        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("cache_state", "default_cache_paths")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "cache_state", side_effect=state), \
             mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path(path) for path in self.KNOWN]):
            return guard.preflight(repo=self.tmp, disk_path=self.tmp, **kwargs)

    def criterion_line(self, result):
        return [w for w in result["warnings"] if w.startswith("known cache roots total")]

    # ---- what --cache selects: already correct, pinned so it stays that way ----

    def test_cache_appends_to_the_known_roots_it_does_not_replace_them(self):
        """Measured first, then asserted: the rows are known roots *plus* X."""
        sizes = dict(self.KNOWN, **{"/outside": 4.0})
        result = self.run_preflight(sizes, caches=["/outside"])
        rows = {row["path"]: row for row in result["facts"]["caches"]}
        self.assertEqual(set(rows), {"/known/a", "/known/b", "/outside"})
        self.assertEqual(rows["/outside"]["source"], "explicit")
        self.assertEqual([rows[path]["source"] for path in ("/known/a", "/known/b")],
                         ["default", "default"])

    def test_no_default_cache_scan_is_the_only_way_to_turn_the_scan_off(self):
        sizes = dict(self.KNOWN, **{"/outside": 4.0})
        only_x = self.run_preflight(sizes, caches=["/outside"],
                                    scan_default_caches=False)
        self.assertEqual([row["path"] for row in only_x["facts"]["caches"]], ["/outside"])
        nothing = self.run_preflight(sizes, scan_default_caches=False)
        self.assertEqual(nothing["facts"]["caches"], [])

    # ---- what --cache decides: the drift this round fixes ----

    def test_an_explicit_path_outside_the_known_roots_is_not_in_the_total(self):
        sizes = dict(self.KNOWN, **{"/outside": 4.0})
        result = self.run_preflight(sizes, caches=["/outside"])
        rows = {row["path"]: row for row in result["facts"]["caches"]}
        self.assertFalse(rows["/outside"]["known_root"])
        self.assertEqual(result["facts"]["named_total_gib"], 10.0,
                         "4 GiB the caller named is reported, not counted")
        self.assertIn("known cache roots total 10.00 GiB", " ".join(result["warnings"]))

    def test_an_explicit_path_that_is_a_known_root_still_counts_once(self):
        """The undercount this fix had to avoid: excluding every explicit row
        would have dropped a known root from its own total just because somebody
        named it on the command line."""
        result = self.run_preflight(self.KNOWN, caches=["/known/a"])
        rows = {row["path"]: row for row in result["facts"]["caches"]}
        self.assertEqual(len(rows), 2, "named twice, scanned once")
        self.assertEqual(rows["/known/a"]["source"], "explicit")
        self.assertTrue(rows["/known/a"]["known_root"])
        self.assertEqual(result["facts"]["named_total_gib"], 10.0)

    def test_an_explicit_ancestor_does_not_swallow_the_known_roots(self):
        """`--cache ~/Library/Caches` used to remove the 20 roots underneath it."""
        sizes = dict(self.KNOWN, **{"/known": 9.0})
        result = self.run_preflight(sizes, caches=["/known"])
        rows = {row["path"]: row for row in result["facts"]["caches"]}
        self.assertEqual(set(rows), {"/known", "/known/a", "/known/b"})
        self.assertFalse(rows["/known"]["known_root"],
                         "the ancestor is not itself a root the globs name")
        self.assertEqual(result["facts"]["named_total_gib"], 10.0,
                         "the ancestor's 9 GiB overlaps its children; it is not added")

    def test_an_oversize_explicit_path_does_not_silence_the_known_roots_total(self):
        sizes = dict(self.KNOWN, **{"/known": 9.0})
        result = self.run_preflight(sizes, caches=["/known"],
                                    thresholds=guard.HostThresholds(max_cache_gib=8.0))
        self.assertTrue(self.criterion_line(result), "the criterion still speaks")
        own = next(w for w in result["warnings"] if w.startswith("cache /known is"))
        self.assertIn("not a known cache root", own,
                      "say why this 9 GiB is not in the total, next to the 9 GiB")

    def test_the_verdict_does_not_depend_on_what_cache_was_passed(self):
        """The differential, which is the whole point of the round."""
        sizes = dict(self.KNOWN, **{"/outside": 4.0, "/known": 9.0})
        limits = guard.HostThresholds(max_cache_gib=8.0)
        runs = {
            "bare": self.run_preflight(sizes, thresholds=limits),
            "outside": self.run_preflight(sizes, caches=["/outside"], thresholds=limits),
            "known root": self.run_preflight(sizes, caches=["/known/a"], thresholds=limits),
            "ancestor": self.run_preflight(sizes, caches=["/known"], thresholds=limits),
        }
        for label, result in runs.items():
            with self.subTest(label=label):
                self.assertEqual(result["facts"]["named_total_gib"], 10.0, label)
                self.assertEqual(self.criterion_line(result),
                                 self.criterion_line(runs["bare"]), label)


class NoScanIsNotZeroTests(TempDirTest):
    """D2: a scan that did not run is null, not a measured zero.

    Round 60 listed this as a medium-severity drift: with
    `--no-default-cache-scan` the guard printed `named_total_gib: 0.00`, the
    same reading as a host whose known roots were scanned and are actually
    empty.  The side-evidence existed (`cache_default_scan: false`), but the
    number itself answered "the caches are clean" when nothing had been
    measured -- the F6 failure, an answer that is wrong rather than absent.

    `0.0` is still a legitimate value: it is what a *completed* scan of an
    empty root returns, and one test below pins that so the fix does not turn
    a measurement into a null.  The criterion must skip the null explicitly;
    comparing it would raise, and treating it as 0 would forge "under the
    limit".
    """

    def run_preflight(self, rows, **kwargs):
        def state(path):
            return dict(rows[str(path)], path=str(path))

        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("cache_state", "default_cache_paths")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "cache_state", side_effect=state), \
             mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path(path) for path in rows]):
            return guard.preflight(repo=self.tmp, disk_path=self.tmp, **kwargs)

    @staticmethod
    def row(gib, files=10):
        return {"exists": True, "bytes": int(gib * 2 ** 30), "gib": gib,
                "files": files, "mlpackage": 0, "mlmodelc": 0, "packages": 0}

    def test_no_default_scan_reports_null_for_the_named_total(self):
        result = self.run_preflight({"/cache/a": self.row(5.0)},
                                    scan_default_caches=False)
        facts = result["facts"]
        self.assertIsNone(facts["named_total_gib"],
                          "not scanned is null, not 0.0")
        self.assertIsNone(facts["named_total_files"],
                          "the file count is the same aggregate")
        self.assertFalse(facts["cache_default_scan"], "the side-evidence stays")
        self.assertEqual(facts["caches"], [])
        self.assertTrue(result["ok"], result["failures"])

    def test_a_completed_scan_that_measured_zero_still_reports_zero(self):
        result = self.run_preflight({"/cache/empty": self.row(0.0, 0)})
        facts = result["facts"]
        self.assertTrue(facts["cache_default_scan"])
        self.assertIsNotNone(facts["named_total_gib"])
        self.assertEqual(facts["named_total_gib"], 0.0,
                         "zero measured is a result, not a missing measurement")
        self.assertEqual(facts["named_total_files"], 0)
        self.assertFalse([w for w in result["warnings"]
                          if w.startswith("known cache roots total")])

    def test_the_criterion_skips_a_null_total_instead_of_comparing_it(self):
        limits = guard.HostThresholds(max_cache_gib=0.5)
        result = self.run_preflight({}, scan_default_caches=False, thresholds=limits)
        self.assertTrue(result["ok"], result["failures"])
        self.assertIsNone(result["facts"]["named_total_gib"])
        self.assertFalse([w for w in result["warnings"]
                          if w.startswith("known cache roots total")],
                         "skipped is not the same line as under the limit")

    def test_an_explicit_row_keeps_its_measurement_when_the_total_is_null(self):
        result = self.run_preflight({"/big": self.row(9.0)}, caches=["/big"],
                                    scan_default_caches=False)
        self.assertIsNone(result["facts"]["named_total_gib"])
        rows = result["facts"]["caches"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["gib"], 9.0,
                         "the row was measured; only the total is unknown")
        self.assertFalse(rows[0]["known_root"])


class ThresholdCompletenessTests(TempDirTest):
    """`facts.thresholds` has to be the whole criterion, not most of it.

    Round 60 measured D1: the block declared ten thresholds while
    `WORKTREE_WARN = 20` sat in the module, unconfigurable and firing on this
    host (30 worktrees > 20).  A reader auditing the JSON saw ten numbers and
    had no way to know a eleventh had judged them.  That is worse than an
    undeclared threshold would be in a tool that declares nothing: the block
    answers the question "what judged this run", and it answered it wrongly.

    The first test is the regression guard the round was asked for -- it reads
    the source rather than a list, so the next constant that starts gating a
    verdict fails here instead of going unnoticed.
    """

    SOURCE = Path(guard.__file__)

    def module_constants_used_in_comparisons(self):
        """Module-level constants that some `if`/`elif` compares against."""
        tree = ast.parse(self.SOURCE.read_text(encoding="utf-8"))
        constants = {
            node.targets[0].id
            for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper()
        }
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in constants:
                        used.add(sub.id)
        return used

    def threshold_defaults(self):
        """Constants that reach the caller as a HostThresholds default."""
        tree = ast.parse(self.SOURCE.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "HostThresholds":
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.value, ast.Name):
                        names.add(stmt.value.id)
        return names

    def test_every_constant_that_judges_a_run_is_declared(self):
        undeclared = self.module_constants_used_in_comparisons() - self.threshold_defaults()
        self.assertEqual(
            undeclared, set(),
            "these constants decide a warning or a failure but never reach "
            "facts.thresholds, so a reader auditing the JSON cannot see them: "
            f"{sorted(undeclared)}",
        )

    def test_the_declared_block_matches_the_dataclass(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        result = guard.preflight(repo=self.tmp, disk_path=self.tmp)
        self.assertEqual(set(result["thresholds"]),
                         {field.name for field in fields(guard.HostThresholds)})

    def test_the_worktree_warning_threshold_is_in_the_block_and_is_the_one_used(self):
        """D1 itself: declared, and declared with the value that actually judged."""
        patches = [patch for patch in self.clean_patches()
                   if patch.attribute != "worktree_report"]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "worktree_report", return_value={
            "count": 21, "paths": [], "error": None
        }):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp)
        self.assertEqual(result["thresholds"]["worktree_warn"], 20)
        self.assertIn("21 worktrees on disk", " ".join(result["warnings"]))

    def test_the_warning_threshold_can_be_overridden(self):
        """"Configurable" is part of the claim: a number you cannot change is
        not a threshold the caller can reason about."""
        patches = [patch for patch in self.clean_patches()
                   if patch.attribute != "worktree_report"]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "worktree_report", return_value={
            "count": 21, "paths": [], "error": None
        }):
            quiet = guard.preflight(repo=self.tmp, disk_path=self.tmp,
                                    thresholds=guard.HostThresholds(worktree_warn=50))
        self.assertEqual(quiet["thresholds"]["worktree_warn"], 50)
        self.assertFalse([w for w in quiet["warnings"] if "worktrees on disk" in w])
        self.assertTrue(quiet["ok"], quiet["failures"])

    def test_the_cli_exposes_the_override(self):
        parser = guard.build_parser()
        args = parser.parse_args(["preflight", "--worktree-warn", "42"])
        self.assertEqual(args.worktree_warn, 42)
        default = parser.parse_args(["preflight"])
        self.assertEqual(default.worktree_warn, guard.DEFAULT_WORKTREE_WARN)

    def test_a_warning_threshold_never_refuses(self):
        """Guard against over-correction: declaring it must not promote it."""
        patches = [patch for patch in self.clean_patches()
                   if patch.attribute != "worktree_report"]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "worktree_report", return_value={
            "count": 500, "paths": [], "error": None
        }):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp)
        self.assertTrue(result["ok"], "worktree_warn warns; --max-worktrees refuses")


class SweepNotRunTests(TempDirTest):
    """Round 63: the third door into the hole round 62 closed for D2.

    `--cache-sweep` is off by default, and `sweep_extra_gib` / `_files` used to
    report 0 when it was off -- the same reading as a sweep that ran and found
    nothing outside the globs.  It was worse than D2 was: `named_total_*` at
    least had `cache_default_scan` beside it, while `facts` carried no field at
    all saying whether the sweep had run, so a reader had nothing to decode the
    0 with.  The rule is D2's, unchanged: unmeasured is null, and a scan that
    ran and found nothing still reports 0.0.
    """

    NAMED = {"/cache/a": 5.0}
    OUTSIDE = {"/cache/outside": 4.0}

    def run_preflight(self, named, swept, **kwargs):
        sizes = dict(named)
        sizes.update(swept)

        def state(path):
            gib = sizes[str(path)]
            return {"path": str(path), "exists": True, "bytes": int(gib * 2 ** 30),
                    "gib": gib, "files": 10, "mlpackage": 0, "mlmodelc": 0,
                    "packages": 0}

        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("cache_state", "default_cache_paths")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "cache_state", side_effect=state), \
             mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path(path) for path in named]), \
             mock.patch.object(guard, "cache_sweep_paths",
                               return_value=[Path(path) for path in swept]):
            return guard.preflight(repo=self.tmp, disk_path=self.tmp, **kwargs)

    def test_the_sweep_total_is_null_when_the_sweep_did_not_run(self):
        facts = self.run_preflight(self.NAMED, self.OUTSIDE)["facts"]
        self.assertIsNone(facts["sweep_extra_gib"],
                          "nobody swept; 0 would claim nothing is out there")
        self.assertIsNone(facts["sweep_extra_files"])

    def test_a_sweep_that_found_nothing_still_reports_zero(self):
        """The over-correction guard: null means unmeasured, not 'nothing found'."""
        facts = self.run_preflight(self.NAMED, {}, cache_sweep=True)["facts"]
        self.assertIsNotNone(facts["sweep_extra_gib"], "the sweep did run")
        self.assertEqual(facts["sweep_extra_gib"], 0.0)
        self.assertEqual(facts["sweep_extra_files"], 0)

    def test_a_sweep_that_found_something_reports_the_number(self):
        facts = self.run_preflight(self.NAMED, self.OUTSIDE, cache_sweep=True)["facts"]
        self.assertEqual(facts["sweep_extra_gib"], 4.0)
        self.assertEqual(facts["sweep_extra_files"], 10)

    def test_facts_declares_whether_the_sweep_ran(self):
        """D2 had `cache_default_scan` to decode its 0 with; this had nothing."""
        off = self.run_preflight(self.NAMED, self.OUTSIDE)["facts"]
        on = self.run_preflight(self.NAMED, self.OUTSIDE, cache_sweep=True)["facts"]
        self.assertFalse(off["cache_sweep"])
        self.assertTrue(on["cache_sweep"])

    def test_the_criterion_never_sees_the_sweep_total(self):
        """Rounds 59/60 took the sweep out of the verdict; null must not put it back."""
        limits = guard.HostThresholds(max_cache_gib=4.5)
        runs = {
            "off": self.run_preflight(self.NAMED, self.OUTSIDE, thresholds=limits),
            "on": self.run_preflight(self.NAMED, self.OUTSIDE, thresholds=limits,
                                     cache_sweep=True),
        }
        for label, result in runs.items():
            self.assertTrue(result["ok"], label)
            self.assertEqual([w for w in result["warnings"]
                              if w.startswith("known cache roots total")], [], label)


class AbsorbedSweepTests(TempDirTest):
    """D3, round 64: naming a path with --cache must not delete a sweep row.

    The fourth door into the class rounds 59/60/62/63 closed.  A swept path under
    an explicit one was dropped outright, so `--cache ~/.cache` -- a path this
    tool's own docs recommend -- took 2 of 3 sweep rows off the report on this
    host and moved the sweep's own total from 7.32 to 1.48 GiB, while `--cache`
    to an unrelated path changed nothing.  The bytes stayed visible inside the
    12.74 GiB ancestor row; the attribution did not.

    The rule is the one rounds 59/60 settled, applied to the sweep's own output:
    what a row IS decides what it belongs to, not how it got here.  An absorbed
    row therefore stays and carries `absorbed_by`, so the double coverage is
    stated rather than resolved by deletion.
    """

    NAMED = "/cache/named"
    ANCESTOR = "/cache/outside"
    INSIDE = "/cache/outside/inside"
    ELSEWHERE = "/cache/elsewhere"
    SIZES = {NAMED: 5.0, ANCESTOR: 9.0, INSIDE: 4.0, ELSEWHERE: 2.0}

    def run_preflight(self, **kwargs):
        def state(path):
            gib = self.SIZES.get(str(path), 1.0)
            return {"path": str(path), "exists": True, "bytes": int(gib * 2 ** 30),
                    "gib": gib, "files": 10, "mlpackage": 0, "mlmodelc": 0,
                    "packages": 0}

        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("cache_state", "default_cache_paths")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        kwargs.setdefault("cache_sweep", True)
        with mock.patch.object(guard, "cache_state", side_effect=state), \
             mock.patch.object(guard, "default_cache_paths",
                               return_value=[Path(self.NAMED)]), \
             mock.patch.object(guard, "cache_sweep_paths",
                               return_value=[Path(self.INSIDE), Path(self.ELSEWHERE)]):
            return guard.preflight(repo=self.tmp, disk_path=self.tmp, **kwargs)

    @staticmethod
    def swept_paths(result):
        return sorted(row["path"] for row in result["facts"]["caches"] if row["swept"])

    def test_an_explicit_ancestor_does_not_delete_a_sweep_row(self):
        bare = self.run_preflight()
        with_ancestor = self.run_preflight(caches=[self.ANCESTOR])
        self.assertEqual(self.swept_paths(bare), [self.ELSEWHERE, self.INSIDE])
        self.assertEqual(self.swept_paths(with_ancestor), self.swept_paths(bare),
                         "naming an ancestor may add a row, never remove one")

    def test_an_absorbed_row_says_what_absorbed_it(self):
        """'Report it once' is fine; vanishing is not.  So it is labelled."""
        rows = {row["path"]: row for row in
                self.run_preflight(caches=[self.ANCESTOR])["facts"]["caches"]}
        self.assertEqual(rows[self.INSIDE]["absorbed_by"], self.ANCESTOR)
        self.assertIsNone(rows[self.ELSEWHERE]["absorbed_by"],
                          "nothing named it, so nothing absorbed it")
        line = next(w for w in self.run_preflight(caches=[self.ANCESTOR])["warnings"]
                    if self.INSIDE in w)
        self.assertIn("do not add the two together", line,
                      "a reader must not sum the ancestor and the row inside it")

    def test_the_sweep_total_does_not_depend_on_what_cache_was_passed(self):
        """The differential: same host, same moment, same sweep answer."""
        totals = {
            "bare": self.run_preflight(),
            "ancestor": self.run_preflight(caches=[self.ANCESTOR]),
            "exact": self.run_preflight(caches=[self.INSIDE]),
            "unrelated": self.run_preflight(caches=[self.ELSEWHERE + "-other"]),
        }
        for label, result in totals.items():
            self.assertEqual(result["facts"]["sweep_extra_gib"], 6.0, label)

    def test_an_exact_explicit_path_is_one_row_that_is_both(self):
        """The same bug at finer granularity: exact-path dedup also dropped it."""
        rows = [row for row in self.run_preflight(caches=[self.INSIDE])["facts"]["caches"]
                if row["path"] == self.INSIDE]
        self.assertEqual(len(rows), 1, "one path, one row")
        self.assertEqual(rows[0]["source"], "explicit")
        self.assertTrue(rows[0]["swept"], "the sweep found it too; both facts stay")

    def test_an_unrelated_cache_leaves_the_sweep_rows_alone(self):
        """Green before the fix too: it pins what was already right.

        Deliberately checks row paths rather than the new `swept` flag.  The
        first draft read `swept` and so raised KeyError against the pre-fix
        code -- an error, not a pass, which would have made it useless as the
        control it is here to be: isolating the bug to ancestry rather than to
        passing --cache at all.
        """
        rows = self.run_preflight(caches=[self.ELSEWHERE + "-other"])["facts"]["caches"]
        paths = {row["path"] for row in rows}
        self.assertIn(self.INSIDE, paths)
        self.assertIn(self.ELSEWHERE, paths)

    def test_the_criterion_still_ignores_everything_the_sweep_found(self):
        """Rounds 59/60 took the sweep out of the verdict; D3 must not put it back."""
        for label, kwargs in (("bare", {}), ("ancestor", {"caches": [self.ANCESTOR]})):
            facts = self.run_preflight(**kwargs)["facts"]
            self.assertEqual(facts["named_total_gib"], 5.0, label)


class ScanDeclarationTests(TempDirTest):
    """The machine guard for this whole class, not a list of the three doors.

    Rounds 59, 60, 62 and 63 all fixed the same shape: a scan that did not run
    reporting a number that reads like a measurement.  Round 61 showed what
    closes a class rather than an instance -- a test that derives the answer from
    the module instead of restating it.  This one enumerates `preflight`'s
    boolean switches from its own signature, so a scan added next year is
    audited without anyone remembering to add it here, and asserts the invariant
    that all four rounds were really about:

        a `facts` value that changes when a switch is flipped is fed by that
        switch, so with the switch off it must be null -- or sit in a block
        carrying an explicit `error` sentinel, which is how `orphan_processes`
        has always said "not scanned".

    It could not be written before this round: `sweep_extra_*` would have failed
    it, and a guard that is red on landing is not a guard.
    """

    # A wait loop, the shape PS_TABLE above already uses.  The first draft of
    # this fixture invoked a lane module by name and tripped this repo's own
    # ModuleLayout guard, which requires every documented module invocation to
    # resolve -- a test fixture reads as documentation.  Naming the module here,
    # even to explain the mistake, trips it again, so it is described instead.
    PROC_TABLE = ("  PID  PPID     ELAPSED COMMAND\n"
                  " 4242     1 10-00:00:00 /bin/zsh -c until [ -s results/aa-0.log ];"
                  " do sleep 20; done\n")

    def switches(self):
        """Every boolean knob preflight takes, read off its own signature."""
        return sorted(
            name for name, parameter in
            inspect.signature(guard.preflight).parameters.items()
            if isinstance(parameter.default, bool)
        )

    def run_preflight(self, **kwargs):
        named, outside = Path("/cache/named"), Path("/cache/outside")
        sizes = {str(named): 5.0, str(outside): 4.0}

        def state(path):
            gib = sizes.get(str(path), 1.0)
            return {"path": str(path), "exists": True, "bytes": int(gib * 2 ** 30),
                    "gib": gib, "files": 10, "mlpackage": 0, "mlmodelc": 0,
                    "packages": 0}

        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("cache_state", "default_cache_paths")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "cache_state", side_effect=state), \
             mock.patch.object(guard, "default_cache_paths", return_value=[named]), \
             mock.patch.object(guard, "cache_sweep_paths", return_value=[outside]):
            return guard.preflight(repo=self.tmp, disk_path=self.tmp,
                                   process_table=self.PROC_TABLE, **kwargs)

    @staticmethod
    def scalars(node, prefix=""):
        """Numeric leaves only.  A bool declares a switch; a list is detail."""
        out = {}
        if isinstance(node, dict):
            for key, value in node.items():
                out.update(ScanDeclarationTests.scalars(
                    value, f"{prefix}.{key}" if prefix else key))
        elif isinstance(node, (bool, str, list)) or node is None:
            if node is None:
                out[prefix] = None
        else:
            out[prefix] = node
        return out

    def test_every_switch_is_discovered_from_the_signature(self):
        """If this list ever shrinks, the audit below silently stopped auditing."""
        self.assertEqual(self.switches(),
                         ["cache_sweep", "scan_default_caches", "scan_processes"])

    def test_no_input_removes_a_row_another_scan_reported(self):
        """D3's class-level form, asked for in #383.

        Round 63's guard watched totals: a scan that did not run must not report
        a number.  It said nothing about rows, so `--cache` deleting sweep rows
        went through it untouched.  The invariant is the same one in row form --
        a row is reported because of what it is, so naming a path on the command
        line may add rows and never remove one.
        """
        baseline = {row["path"] for row in
                    self.run_preflight(cache_sweep=True)["facts"]["caches"]}
        for label, caches in (("ancestor", ["/cache"]),
                              ("exact", ["/cache/outside"]),
                              ("unrelated", ["/cache/nothing-to-do-with-it"])):
            rows = {row["path"] for row in
                    self.run_preflight(cache_sweep=True,
                                       caches=caches)["facts"]["caches"]}
            self.assertEqual(
                baseline - rows, set(),
                f"--cache {caches[0]} removed rows another scan had reported "
                f"({label}): {sorted(baseline - rows)}. A row belongs to the "
                "report because of what it is, not because of what was asked for "
                "on the command line; label an overlap, never delete it.",
            )

    def test_no_switch_reports_a_number_for_a_scan_that_did_not_run(self):
        for switch in self.switches():
            off_facts = self.run_preflight(**{switch: False})["facts"]
            on_facts = self.run_preflight(**{switch: True})["facts"]
            off, on = self.scalars(off_facts), self.scalars(on_facts)
            for path in sorted(set(off) | set(on)):
                before, after = off.get(path), on.get(path)
                if before == after or before is None:
                    continue
                block = path.split(".")[0] if "." in path else None
                sentinel = off_facts.get(block, {}).get("error") if block else None
                remedy = (f"put an explicit error in facts.{block} the way "
                          "orphan_processes does" if block else
                          "have facts.%s report null when the scan is off" % path)
                self.assertIsNotNone(
                    sentinel,
                    f"facts.{path} is {before!r} with {switch}=False and {after!r} "
                    f"with it on, so the switch feeds it -- but a reader cannot "
                    f"tell that number from a measurement. Fix: {remedy}.",
                )


class HelpCompletenessTests(TempDirTest):
    """E1, round 65: a person reading --help must see what judges the run.

    Round 61 put every judging threshold into `facts.thresholds`, which made
    them visible to a machine reading the JSON.  A person reading `--help` still
    could not see four of them: `--min-disk-gib`, `--max-swap-mib`, `--max-load`
    and `--thermal-max` carried no help text at all, and each one decides
    `ok: false` (measured: lines that append to `failures`).

    That is the lighter half of D1 -- not answering rather than answering
    wrongly -- but the same question, so the guard has the same shape as round
    61's: it reads argparse itself rather than restating a list of flags.
    """

    def arguments(self):
        """Every argument the CLI defines, read off the parser, as (sub, flag, help)."""
        found = []

        def walk(parser, name):
            for action in parser._actions:
                if isinstance(action, argparse._SubParsersAction):
                    for sub, subparser in action.choices.items():
                        walk(subparser, sub)
                    continue
                label = ", ".join(action.option_strings) or action.dest
                found.append((name, label, action.help))

        walk(guard.build_parser(), "(top)")
        return found

    def test_every_argument_carries_help(self):
        missing = sorted({f"{sub} {flag}" for sub, flag, text in self.arguments()
                          if text in (None, argparse.SUPPRESS)})
        self.assertEqual(
            missing, [],
            "these arguments exist but --help says nothing about them, so a "
            "reader cannot find out what they do without reading the source: "
            f"{missing}",
        )

    def test_every_threshold_that_can_refuse_is_documented_on_the_cli(self):
        """The narrower claim: a number that produces `failures` must be reachable.

        Derived from `HostThresholds` rather than from a list, so a threshold
        added later is covered without anyone remembering this test.  Not every
        field needs a flag of its own name -- the assertion is that each one is
        settable from the command line and says so.
        """
        flags = {flag for _, flag, text in self.arguments()
                 if text not in (None, argparse.SUPPRESS)}
        documented = {name.replace("_", "-") for entry in flags
                      for name in entry.replace("--", "").split(", ")}
        undocumented = sorted(
            field.name for field in fields(guard.HostThresholds)
            if field.name.replace("_", "-") not in documented
        )
        self.assertEqual(
            undocumented, [],
            "these thresholds judge a run but have no documented CLI flag, so a "
            f"caller cannot change what is judging them: {undocumented}",
        )

    def test_the_help_states_the_direction_each_threshold_compares_in(self):
        """The four are not interchangeable, so the text must not round them off.

        Measured from the source: disk refuses strictly below, swap and thermal
        strictly above, load at the limit as well.  A help text that said
        "limit" for all four would read as correct and mislead on one of them.
        """
        texts = {flag: text for _, flag, text in self.arguments()}
        for flag in ("--min-disk-gib", "--max-swap-mib", "--max-load",
                     "--thermal-max"):
            # Fail rather than raise TypeError on the None this used to be:
            # a guard's message is the part that has to survive contact with
            # the code it is guarding.
            self.assertIsNotNone(texts[flag], f"{flag} has no help text at all")
        self.assertIn("below", texts["--min-disk-gib"])
        self.assertIn("exceeds", texts["--max-swap-mib"])
        self.assertIn("exceeds", texts["--thermal-max"])
        self.assertIn("at the limit refuses", texts["--max-load"],
                      ">= is the one that differs; the help has to say so")

    def test_documenting_a_threshold_does_not_change_what_it_does(self):
        """E1 is a text round.  This pins that the four still judge as before."""
        patches = [patch for patch in self.clean_patches()
                   if patch.attribute not in ("disk_free_gib", "swap_used_mib",
                                              "load1", "thermal_pressure")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        limits = guard.HostThresholds(min_disk_gib=15.0, max_swap_mib=3000.0,
                                      max_load=4.0, thermal_max=0)
        with mock.patch.object(guard, "disk_free_gib", return_value=14.9), \
             mock.patch.object(guard, "swap_used_mib", return_value=0.0), \
             mock.patch.object(guard, "load1", return_value=0.0), \
             mock.patch.object(guard, "thermal_pressure", return_value=0):
            low_disk = guard.preflight(repo=self.tmp, disk_path=self.tmp,
                                       thresholds=limits)
        self.assertFalse(low_disk["ok"])
        self.assertTrue(any("free disk" in f for f in low_disk["failures"]))

        with mock.patch.object(guard, "disk_free_gib", return_value=100.0), \
             mock.patch.object(guard, "swap_used_mib", return_value=0.0), \
             mock.patch.object(guard, "load1", return_value=4.0), \
             mock.patch.object(guard, "thermal_pressure", return_value=0):
            at_load = guard.preflight(repo=self.tmp, disk_path=self.tmp,
                                      thresholds=limits)
        self.assertFalse(at_load["ok"], "load refuses AT the limit, not just above")


class OrphanProcessTests(TempDirTest):
    """F11 -- a leftover experiment process holds no lock and looks like a shell."""

    def test_etime_parsing_covers_every_ps_width(self):
        """All three widths are live at once; the mini sampled 239/124/36 of them."""
        self.assertEqual(guard.parse_etime("14:22"), 862.0)
        self.assertEqual(guard.parse_etime("05:59:00"), 21540.0)
        self.assertEqual(guard.parse_etime("02-10:54:46"), 212086.0)
        self.assertEqual(guard.parse_etime(" 03-12:28:10 "), 304090.0)
        for bad in (None, "", "   ", "ELAPSED", "1-2", "x:y"):
            with self.subTest(value=bad):
                self.assertIsNone(guard.parse_etime(bad))

    def test_table_parser_drops_the_header_and_unreadable_rows(self):
        rows = guard.parse_process_table(PS_TABLE)
        self.assertTrue(all(isinstance(row["pid"], int) for row in rows))
        self.assertNotIn("COMMAND", [row["command"] for row in rows])
        self.assertEqual(guard.parse_process_table(None), [])
        self.assertEqual(guard.parse_process_table("PID PPID ELAPSED COMMAND\n"), [])

    def test_both_real_wait_loops_are_caught(self):
        """The whole point: `until grep` and `until [ -s ]` are the same defect.

        Round 57's two orphans were an `until grep -q ... ; do sleep 15` loop on
        the M1 Pro and an `until [ -s ... ]; do sleep 20` loop on the mini.
        Matching the literal string "until grep" would have caught the first and
        missed the second -- the F6 mistake of a check that answers wrongly.
        """
        found = {row["pid"]: row for row in guard.orphan_processes(table=PS_TABLE)["suspects"]}
        self.assertIn(58988, found, "the M1 Pro `until grep` loop")
        self.assertIn(92283, found, "the mini `until [ -s ]` loop")
        self.assertIn("wait-loop", found[58988]["shapes"])
        self.assertIn("wait-loop", found[92283]["shapes"])

    def test_log_followers_and_drivers_are_caught(self):
        found = {row["pid"] for row in guard.orphan_processes(table=PS_TABLE)["suspects"]}
        self.assertIn(215, found, "tail -F on an arm log")
        self.assertIn(14316, found, "tail -f on a placement log")

    def test_long_lived_system_daemons_are_not_flagged(self):
        """The negative control: age alone would report 474 false positives."""
        found = {row["pid"] for row in guard.orphan_processes(table=PS_TABLE)["suspects"]}
        for daemon in (1, 511, 513, 577, 550, 7003):
            with self.subTest(pid=daemon):
                self.assertNotIn(daemon, found)

    def test_the_age_floor_is_respected(self):
        """7001 matches the shape but is under six hours; 7002 is minutes old."""
        found = {row["pid"] for row in guard.orphan_processes(table=PS_TABLE)["suspects"]}
        self.assertNotIn(7001, found)
        self.assertNotIn(7002, found)
        relaxed = {row["pid"] for row
                   in guard.orphan_processes(table=PS_TABLE, min_hours=0.0)["suspects"]}
        self.assertIn(7001, relaxed)
        self.assertIn(7002, relaxed)

    def test_the_scan_never_reports_itself_or_an_ancestor(self):
        table = PS_TABLE + " 9100  9101    07:00:00 zsh -c until true; do sleep 9; done\n" \
                           " 9101     1    08:00:00 zsh -c devlocal/run.sh\n"
        found = {row["pid"] for row
                 in guard.orphan_processes(table=table, self_pid=9100)["suspects"]}
        self.assertNotIn(9100, found, "the scanning process itself")
        self.assertNotIn(9101, found, "its parent")

    def test_the_matched_fragment_survives_a_boilerplate_prefix(self):
        """Audit-host regression: head truncation showed only the shell preamble.

        A wrapped shell puts ~200 characters of sourced snapshot and `setopt` in
        front of the loop, so `command[:157]` was all preamble and a human could
        not tell which of their own loops it was.
        """
        preamble = "/bin/zsh -c source /Users/x/.claude/shell-snapshots/snap.sh 2>/dev/null || true && " \
                   "setopt NO_EXTENDED_GLOB 2>/dev/null || true && " \
                   "{ \\builtin unalias -- 'which'; } >/dev/null 2>&1 || true && eval "
        loop = "'until [ -s devlocal/results/abba/logs/aa-0.log ]; do sleep 20; done'"
        table = ("  PID  PPID     ELAPSED COMMAND\n"
                 f"  888     1 02-17:03:27 {preamble}{loop}\n")
        row = guard.orphan_processes(table=table)["suspects"][0]
        self.assertNotIn("until", row["command"], "head truncation drops the loop")
        self.assertIn("until [ -s", row["matched"])
        self.assertIn("sleep 20", row["matched"])

    def test_a_long_command_is_truncated(self):
        table = ("  PID  PPID     ELAPSED COMMAND\n"
                 f"  777     1 02-00:00:00 zsh -c cd devlocal; {'x' * 400}\n")
        row = guard.orphan_processes(table=table)["suspects"][0]
        self.assertEqual(len(row["command"]), 160)
        self.assertTrue(row["command"].endswith("..."))

    def test_a_loop_inside_a_script_is_seen_only_through_its_path(self):
        """The measured boundary of "only the command line is readable".

        `ps` shows the interpreter and the script path, never the loop inside the
        file, so a wait loop in a script is caught through `experiment-tree` (its
        path) and not through `wait-loop` (its body).  All three rows below were
        checked against live processes on 2026-11-14.
        """
        table = (
            "  PID  PPID     ELAPSED COMMAND\n"
            # inline loop: the shape of all three real round-57 orphans
            "  801     1 02-00:00:00 /bin/zsh -c until [ -s /tmp/x.log ]; do sleep 2; done\n"
            # loop inside a script whose path carries an experiment marker
            "  802     1 02-00:00:00 /bin/sh /tmp/probe/devlocal/scripts/wait.sh\n"
            # loop inside a script at an unmarked path -- the known blind spot
            "  803     1 02-00:00:00 /bin/sh /tmp/orphan-probe.sh\n"
            # the script's child is a bare sleep, which carries no loop keyword
            "  804   803 02-00:00:00 sleep 2\n"
        )
        found = {row["pid"]: row["shapes"]
                 for row in guard.orphan_processes(table=table)["suspects"]}
        self.assertIn("wait-loop", found.get(801, []), "inline loop")
        self.assertEqual(found.get(802), ["experiment-tree"], "seen via its path only")
        self.assertNotIn(803, found, "KNOWN LIMIT: an unmarked script hides its loop")
        self.assertNotIn(804, found, "a bare `sleep` child is not a wait loop")

    def test_suspects_are_ordered_oldest_first(self):
        hours = [row["elapsed_hours"] for row
                 in guard.orphan_processes(table=PS_TABLE)["suspects"]]
        self.assertEqual(hours, sorted(hours, reverse=True))

    def test_an_unreadable_process_table_warns_instead_of_crashing(self):
        with mock.patch.object(guard, "_command", return_value=None):
            result = guard.orphan_processes()
        self.assertEqual(result["suspects"], [])
        self.assertIn("unavailable", result["error"])

    def test_orphans_warn_but_never_fail_the_gate(self):
        """A stale loop is a thing to kill, not grounds to refuse the run."""
        real_scan = guard.orphan_processes  # before clean_patches() replaces it
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(guard, "orphan_processes", side_effect=real_scan):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"],
                                     process_table=PS_TABLE)
        self.assertTrue(result["ok"], result["failures"])
        self.assertEqual(result["failures"], [])
        joined = " ".join(result["warnings"])
        self.assertIn("pid 58988", joined)
        self.assertIn("02-10:54:46", joined)
        self.assertIn("until grep", joined, "the warning carries the matched fragment")
        self.assertIn("kill", joined.lower())
        self.assertIn("ps -Ao pid,etime,command", joined)
        self.assertEqual(len(result["facts"]["orphan_processes"]["suspects"]), 4)

    def test_the_scan_can_be_switched_off(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"],
                                 scan_processes=False)
        self.assertEqual(result["facts"]["orphan_processes"]["suspects"], [])
        self.assertEqual(result["facts"]["orphan_processes"]["error"], "not scanned")

    def test_cli_exposes_the_threshold_and_the_opt_out(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        code, printed = capture(
            guard.main,
            ["preflight", "--repo", str(self.tmp), "--disk-path", str(self.tmp),
             "--no-process-scan"],
        )
        self.assertEqual(code, 0, printed)
        payload = json.loads(printed)
        self.assertEqual(payload["facts"]["orphan_processes"]["error"], "not scanned")
        self.assertEqual(payload["thresholds"]["orphan_min_hours"], 6.0)


class LaunchTests(TempDirTest):
    def launch(self, repo: Path, out: Path, driver: Path, *extra: str, criteria: Path | None = None):
        argv = [
            "launch", "--repo", str(repo), "--out", str(out),
            "--baseline", extra[0] if extra else "HEAD",
            "--candidate", "HEAD", "--skip-preflight",
        ]
        if criteria is not None:
            argv += ["--criteria", str(criteria)]
        argv += ["--", sys.executable, str(driver), "--repo", str(repo),
                 "--baseline", "{baseline}", "--out", "{out}"]
        return capture(guard.main, argv)

    def test_short_sha_fails_through_the_driver_but_passes_through_the_guard(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()

        direct_out = self.tmp / "direct"
        direct = subprocess.run(
            [sys.executable, str(driver), "--repo", str(repo), "--baseline", full[:8],
             "--out", str(direct_out)], capture_output=True, text=True,
        )
        self.assertEqual(direct.returncode, 4)
        self.assertIn("timed arm source differs", direct.stderr)

        guarded_out = self.tmp / "guarded"
        code, printed = self.launch(repo, guarded_out, driver, full[:8], criteria=criteria)
        self.assertEqual(code, 0, printed)
        self.assertTrue((guarded_out / "report.json").is_file())
        receipt = json.loads((guard.out_sidecar(guarded_out) / "guard.json").read_text())
        self.assertEqual(receipt["state"], "completed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["arms"]["baseline"]["commit"], full)
        self.assertIn(full, receipt["command"])

    def test_missing_criteria_blocks_the_run_but_is_recordable(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        out = self.tmp / "no-criteria"
        code, _ = self.launch(repo, out, driver, full)
        self.assertEqual(code, 3)
        self.assertFalse(out.exists())

        out = self.tmp / "skip-criteria"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--skip-criteria", "--skip-preflight", "--",
            sys.executable, str(driver), "--repo", str(repo),
            "--baseline", "{baseline}", "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        receipt = json.loads((guard.out_sidecar(out) / "guard.json").read_text())
        self.assertTrue(receipt["criteria"]["skipped"])

    def test_a_partial_rerun_is_quarantined_and_succeeds(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "rerun"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--skip-preflight", "--criteria", str(criteria), "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}", "--mode", "partial",
        ]
        code, _ = capture(guard.main, argv)
        self.assertEqual(code, 1)
        self.assertTrue((out / "partial.txt").is_file())

        code, printed = self.launch(repo, out, driver, full, criteria=criteria)
        self.assertEqual(code, 0, printed)
        self.assertFalse((out / "partial.txt").exists())
        moved = list(self.tmp.glob("rerun.attempt-*"))
        self.assertEqual(len(moved), 1)
        self.assertTrue((moved[0] / "partial.txt").is_file())

    def test_a_completed_run_is_refused_then_can_be_replaced(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "complete"
        code, _ = self.launch(repo, out, driver, full, criteria=criteria)
        self.assertEqual(code, 0)
        report = out / "report.json"
        original = report.read_bytes()

        code, printed = self.launch(repo, out, driver, full, criteria=criteria)
        self.assertEqual(code, 3)
        self.assertIn("completed run", printed)
        self.assertEqual(report.read_bytes(), original)

        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--skip-preflight", "--criteria", str(criteria),
            "--replace-complete", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        moved = list(self.tmp.glob("complete.attempt-*"))
        self.assertEqual(len(moved), 1)
        self.assertEqual((moved[0] / "report.json").read_bytes(), original)

    def test_preflight_refusal_happens_before_the_out_dir_is_touched(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "host-refused"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--criteria", str(criteria), "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        with mock.patch.object(guard, "preflight", return_value={
            "ok": False, "failures": ["synthetic host gate"], "facts": {}, "thresholds": {},
        }):
            code, printed = capture(guard.main, argv)
        self.assertEqual(code, 3)
        self.assertIn("synthetic host gate", printed)
        self.assertFalse(out.exists())
        self.assertFalse(guard.out_sidecar(out).exists())

    def test_dry_run_resolves_and_creates_nothing(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "dry"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full[:8],
            "--candidate", "HEAD", "--criteria", str(criteria), "--skip-preflight",
            "--dry-run", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        payload = json.loads(printed)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["arms"]["baseline"]["commit"], full)
        self.assertIn(full, payload["command"])
        self.assertFalse(out.exists())
        self.assertFalse(guard.out_sidecar(out).exists())

    def test_dry_run_reports_a_failing_host_gate_without_refusing(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "dry-host"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--criteria", str(criteria), "--dry-run", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        with mock.patch.object(guard, "preflight", return_value={
            "ok": False, "failures": ["synthetic host gate"], "facts": {}, "thresholds": {},
        }):
            code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        payload = json.loads(printed)
        self.assertFalse(payload["preflight"]["ok"])
        self.assertFalse(out.exists())

    def test_dry_run_refuses_a_dangerous_out_path(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        argv = [
            "launch", "--repo", str(repo), "--out", str(Path.cwd()),
            "--baseline", full, "--candidate", "HEAD", "--criteria", str(criteria),
            "--skip-preflight", "--dry-run", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 3)
        self.assertIn("refusing", printed)

    def test_command_must_use_the_guarded_placeholders(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        argv = [
            "launch", "--repo", str(repo), "--out", str(self.tmp / "bad"),
            "--baseline", full, "--criteria", str(criteria), "--skip-preflight", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "somewhere-else",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 3)
        self.assertIn("{out}", printed)


if __name__ == "__main__":
    unittest.main()
