"""The native judge refuses unsafe trials, records every outcome, and guards each engine process."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_native_judge as judge  # noqa: E402


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


class NativeSubmitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        (self.repo / "engine").mkdir(parents=True)
        _git(self.repo, "init", "-q", "-b", "lane")
        _git(self.repo, "config", "user.email", "t@t")
        _git(self.repo, "config", "user.name", "t")
        (self.repo / "gate.py").write_text("trusted\n")
        (self.repo / "engine" / "model.py").write_text("v1\n")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", "lane")
        baseline = root / "b.json"
        baseline.write_text("{}")
        self.config = {"repository": str(self.repo), "lane_branch": "lane", "evidence_root": str(root / "ev"),
                       "engine_path": "engine", "quick_baseline": str(baseline), "full_baseline": str(baseline),
                       "lane_python": sys.executable, "model_dir": "/nonexistent", "memory_ceiling_gb": 84,
                       "engine_python_home": "/nonexistent", "engine_site_packages": "/nonexistent",
                       "evaluator_paths": ["gate.py"]}
        _git(self.repo, "checkout", "-qb", "task")

    def tearDown(self):
        subprocess.run(["git", "-C", str(self.repo), "worktree", "prune"], capture_output=True)
        self.tmp.cleanup()

    def commit(self, name, text):
        (self.repo / name).write_text(text)
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", name)
        return _git(self.repo, "rev-parse", "HEAD")

    def test_engine_edit_is_measured_but_evaluator_edit_is_refused(self):
        rigged = self.commit("gate.py", "rigged\n")
        record = judge.submit(self.config, rigged, "fast", "rigged")
        self.assertEqual(record["status"], "refused")
        self.assertIn("trusted evaluator", record["reason"])
        self.assertEqual(record["trial"], 1)

    def test_running_omlx_server_refuses_before_any_engine_starts(self):
        candidate = self.commit("engine/model.py", "v2\n")
        with mock.patch.object(judge.base, "omlx_servers", return_value=[4242]), \
                mock.patch.object(judge, "acquired_locks") as locks, \
                mock.patch.object(judge, "run_watched") as run:
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "full", "busy")
        run.assert_not_called()
        self.assertEqual((record["status"], record["verdict"]), ("refused", "NO_RESULT"))

    def test_engine_crash_is_an_error_row_not_a_lost_trial(self):
        candidate = self.commit("engine/model.py", "v3\n")
        with mock.patch.object(judge.base, "omlx_servers", return_value=[]), \
                mock.patch.object(judge, "acquired_locks") as locks, \
                mock.patch.object(judge, "run_watched", return_value=1):
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "fast", "crash")
        self.assertEqual(record["status"], "error")
        self.assertIn("native_e2e exited 1", record["reason"])
        self.assertTrue(record["overlay_sha256"])


class WatchTests(unittest.TestCase):
    def test_footprint_ceiling_and_swap_growth_abort(self):
        w = judge.Watched({"max_swap_growth_gb": 2.0})
        with mock.patch.object(judge.base, "footprint_gb", return_value=90.0), \
                mock.patch.object(judge.base, "free_gb", return_value=20.0), \
                mock.patch.object(judge.base, "swap_used_gb", return_value=w.swap_start):
            with self.assertRaises(MemoryError):
                w.check(1, 84.0)
        w = judge.Watched({"max_swap_growth_gb": 2.0})
        with mock.patch.object(judge.base, "footprint_gb", return_value=40.0), \
                mock.patch.object(judge.base, "free_gb", return_value=20.0), \
                mock.patch.object(judge.base, "swap_used_gb", return_value=w.swap_start + 3.0):
            with self.assertRaises(MemoryError):
                w.check(1, 84.0)

    def test_parked_swap_alone_is_not_an_abort(self):
        with mock.patch.object(judge.base, "swap_used_gb", return_value=9.0):
            w = judge.Watched({"max_swap_growth_gb": 2.0})
        with mock.patch.object(judge.base, "footprint_gb", return_value=60.0), \
                mock.patch.object(judge.base, "free_gb", return_value=10.0), \
                mock.patch.object(judge.base, "swap_used_gb", return_value=9.2):
            w.check(1, 84.0)
        self.assertEqual(w.max_rss, 60.0)


def _vm(wired, compressor, swap, free=40.0):
    return {"free_gb": free, "wired_gb": wired, "compressor_gb": compressor, "swap_gb": swap}


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class SettleTests(unittest.TestCase):
    """Between arms the judge waits for the previous arm's memory before the next swap baseline."""

    BASE = _vm(4.8, 0.2, 3.1, free=76.0)

    def run_settle(self, samples, **policy):
        clock, feed = _Clock(), iter(samples)
        result = judge.settle(self.BASE, {**judge.SETTLE_DEFAULTS, **policy},
                              sample=lambda: next(feed), sleep=clock.sleep, clock=clock)
        return result, clock.t

    def test_a_reclaimed_machine_settles_after_the_stable_window(self):
        result, waited = self.run_settle([_vm(4.4, 0.8, 3.4)] * 3)
        self.assertTrue(result["settled"])
        self.assertEqual(waited, 2 * judge.SETTLE_DEFAULTS["poll_s"])

    def test_trial_39_shape_waits_until_the_killed_arm_is_reclaimed(self):
        # PLAN 05:46Z sampler: after the control arm's SIGKILL, wired stays ~60 GB, the compressor
        # fills and swap climbs 4 -> 19.8 GB, then everything is returned at once.
        killed = [_vm(24.9, 23.8, 4.0), _vm(60.2, 16.7, 8.4), _vm(60.7, 29.4, 11.9), _vm(60.7, 20.8, 19.8)]
        back = [_vm(4.33, 0.85, 3.41), _vm(4.33, 0.77, 3.41), _vm(4.33, 0.76, 3.41)]
        result, waited = self.run_settle(killed + back)
        self.assertTrue(result["settled"])
        self.assertEqual(result["swap_gb"], 3.41)
        self.assertEqual(waited, (len(killed) + 2) * judge.SETTLE_DEFAULTS["poll_s"])

    def test_rising_swap_restarts_the_window_even_when_wired_is_low(self):
        samples = [_vm(4.4, 0.5, 3.4), _vm(4.4, 0.5, 3.9), _vm(4.4, 0.5, 3.9), _vm(4.4, 0.5, 3.9),
                   _vm(4.4, 0.5, 3.9)]
        result, waited = self.run_settle(samples)
        self.assertTrue(result["settled"])
        # the rising sample resets the window; three more stable samples follow it
        self.assertEqual(waited, 4 * judge.SETTLE_DEFAULTS["poll_s"])

    def test_timeout_proceeds_unsettled_and_says_so(self):
        result, waited = self.run_settle([_vm(60.0, 25.0, 9.0)] * 100, timeout_s=10.0)
        self.assertFalse(result["settled"])
        self.assertGreaterEqual(result["waited_s"], 10.0)

    def test_vm_state_reads_vm_stat(self):
        text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                "Pages free:                                  65536.\n"
                "Pages wired down:                           131072.\n"
                "Pages occupied by compressor:                32768.\n")
        with mock.patch.object(judge.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, stdout=text)), \
                mock.patch.object(judge.base, "swap_used_gb", return_value=3.1):
            self.assertEqual(judge.vm_state(), _vm(2.0, 0.5, 3.1, free=1.0))


class ArmSequenceTests(NativeSubmitTests):
    def test_full_trial_settles_before_every_later_arm_and_records_it(self):
        candidate = self.commit("engine/model.py", "v4\n")
        order = []

        def fake_run(argv, *, cwd, env, log, ceiling_gb, guard, timeout_s, stats, label):
            order.append(label)
            if label == "e2e":
                Path(argv[argv.index("--out") + 1]).write_text("{}")
            if label == "gate_generate":
                Path(argv[argv.index("--out") + 1]).write_text("{}")
            log.write_text({"gate": "GATE PASS\n", "control": "CONTROL PASS\n",
                            "semantic": "SEMANTIC PASS\n"}.get(label, ""))
            return 0

        def fake_settle(baseline, policy):
            order.append("settle")
            return {"settled": True, "waited_s": 4.0, **baseline}

        with mock.patch.object(judge.base, "omlx_servers", return_value=[]), \
                mock.patch.object(judge, "acquired_locks") as locks, \
                mock.patch.object(judge, "run_watched", side_effect=fake_run), \
                mock.patch.object(judge, "settle", side_effect=fake_settle), \
                mock.patch.object(judge, "vm_state", return_value=_vm(4.8, 0.2, 3.1, free=76.0)), \
                mock.patch.object(judge.base, "summarize_e2e", return_value={}):
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "full", "seq")
        self.assertEqual(order, ["e2e", "settle", "gate_generate", "settle", "gate", "settle", "control",
                                 "settle", "semantic"])
        self.assertEqual(sorted(record["settle"]), ["control", "gate", "gate_generate", "semantic"])
        self.assertEqual(record["memory_baseline"]["wired_gb"], 4.8)
        self.assertEqual((record["gate"], record["control"], record["semantic"]), ("PASS", "PASS", "PASS"))
        self.assertEqual(record["status"], "measured")

    def test_fast_trial_runs_one_arm_and_never_waits(self):
        candidate = self.commit("engine/model.py", "v5\n")

        def fake_run(argv, **kw):
            Path(argv[argv.index("--out") + 1]).write_text("{}")
            return 0
        with mock.patch.object(judge.base, "omlx_servers", return_value=[]), \
                mock.patch.object(judge, "acquired_locks") as locks, \
                mock.patch.object(judge, "run_watched", side_effect=fake_run), \
                mock.patch.object(judge, "settle") as waited, \
                mock.patch.object(judge, "vm_state", return_value=_vm(4.8, 0.2, 3.1)), \
                mock.patch.object(judge.base, "summarize_e2e", return_value={}):
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "fast", "fast-seq")
        waited.assert_not_called()
        self.assertEqual(record["settle"], {})


if __name__ == "__main__":
    unittest.main()
