"""Tests for single-manager lock-queued GPU sharing, isolated external worktrees, and archive guard."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import (
    external_worktree as _ext,
    gpu as _gpu,
    merge as _merge,
    state as _state,
    supervisor as _supervisor,
)


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_git_repo(path: Path, branch: str = "feat/metal-target") -> str:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", branch)
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test User")
    (path / ".gitignore").write_text("target/\n")
    (path / "alpha.txt").write_text("alpha-v0\n")
    (path / "beta.txt").write_text("beta-v0\n")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "initial")
    return _git(path, "rev-parse", "HEAD")


class LockQueuedGpuSharingTests(unittest.TestCase):
    def test_state_gpu_sharing_roundtrip_and_validation(self) -> None:
        st_default = _state.CampaignState(name="demo-default")
        self.assertEqual(st_default.gpu_sharing, "exclusive")
        self.assertNotIn("gpu_sharing", st_default.to_dict())

        st_lq = _state.CampaignState(name="demo-lq", gpu_sharing="lock-queued")
        raw = st_lq.to_dict()
        self.assertEqual(raw["gpu_sharing"], "lock-queued")
        reloaded = _state.CampaignState.from_dict(raw)
        self.assertEqual(reloaded.gpu_sharing, "lock-queued")

        bad = dict(raw)
        bad["gpu_sharing"] = "invalid-mode"
        with self.assertRaises(ValueError):
            _state.CampaignState.from_dict(bad)

    def test_lock_queued_leases_multiple_logical_slots_on_single_gpu(self) -> None:
        st = _state.CampaignState(name="demo-lq", gpu_sharing="lock-queued")
        st.budget["max_parallel_workers"] = 3

        with mock.patch.dict(os.environ, {"ENGINETAILOR_CAMPAIGN_GPUS": "0"}, clear=False):
            self.assertEqual(_gpu.free_count(st), 3)
            s0 = _gpu.lease(st)
            self.assertEqual(s0, 0)
            s1 = _gpu.lease(st, exclude={s0})
            self.assertEqual(s1, 1)
            s2 = _gpu.lease(st, exclude={s0, s1})
            self.assertEqual(s2, 2)
            with self.assertRaises(_gpu.NoFreeGPU):
                _gpu.lease(st, exclude={s0, s1, s2})
            with self.assertRaises(_gpu.NoFreeGPU):
                _gpu.lease_many(st, count=2)

            st.tasks["t0"] = {"status": "running", "gpus": [0], "gpu": 0}
            st.tasks["t1"] = {"status": "running", "gpus": [1], "gpu": 1}
            self.assertEqual(_gpu.free_count(st), 1)
            self.assertEqual(_gpu.lease(st), 2)

    def test_lock_queued_release_does_not_touch_physical_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reserve_tmpl = str(Path(td) / "gpu-{i}.reserve")
            lock_tmpl = str(Path(td) / "gpu-{i}.lock")
            reserve_file = Path(reserve_tmpl.format(i=0))
            reserve_file.write_text("other-campaign\n")
            with (
                mock.patch.object(_gpu, "RESERVE_TMPL", reserve_tmpl),
                mock.patch.object(_gpu, "LOCK_TMPL", lock_tmpl),
            ):
                _gpu.release_many((0,), owner="other-campaign", lock_queued=True)
                self.assertTrue(reserve_file.exists())

    def test_supervisor_trusted_verify_env_accepts_lock_queued_and_external_vars(self) -> None:
        task = {
            "gpu_sharing": "lock-queued",
            "visible_devices": "0",
            "gpus": [2],
            "gpu": 2,
            "accelerator_lock": "/tmp/enginetailor-metal.lock",
            "verify_env": {
                "CUDA_VISIBLE_DEVICES": "0",
                "ENGINETAILOR_CAMPAIGN_GPUS": "0",
                "ENGINETAILOR_EXTERNAL_TARGET_ENGINE": "apxinf",
                "ENGINETAILOR_EXTERNAL_TARGET_REPO": "/tmp/apxinf-task-a",
                "ENGINETAILOR_EXTERNAL_TARGET_BRANCH": "et-task/task-a",
            },
        }
        resolved, err = _supervisor.trusted_verify_env(task)
        self.assertIsNotNone(resolved, err)
        assert resolved is not None
        self.assertEqual(resolved["ENGINETAILOR_EXTERNAL_TARGET_REPO"], "/tmp/apxinf-task-a")

        missing_lock = dict(task)
        missing_lock["accelerator_lock"] = ""
        resolved_bad, err_bad = _supervisor.trusted_verify_env(missing_lock)
        self.assertIsNone(resolved_bad)
        self.assertIn("accelerator_lock", err_bad)

    def test_prepare_dispatch_plan_lock_queued_and_isolated_external_env(self) -> None:
        from orchestrate.campaign import dispatch as _dispatch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "apxinf"
            _init_git_repo(parent, branch="feat/metal-target")
            task_file = root / "TASK.md"
            task_file.write_text("trusted task\n")
            st = _state.CampaignState(
                name="demo-lq-ext",
                gpu_sharing="lock-queued",
                external_target={
                    "engine": "apxinf",
                    "repo_path": str(parent),
                    "branch": "feat/metal-target",
                },
            )
            st.budget["max_parallel_workers"] = 3
            st.set_direction("d1", status="todo", reason="test")
            st.tasks["prev"] = {"status": "running", "gpus": [0], "gpu": 0}

            common_patches = [
                mock.patch.object(_dispatch, "compose_task", return_value=task_file),
                mock.patch.object(
                    _dispatch,
                    "validate_task_contract",
                    return_value={
                        "direction_id": "d1",
                        "floor_item": "0.1",
                        "_accelerator_count": 1,
                    },
                ),
                mock.patch.object(_dispatch, "_require_vendor_closure"),
                mock.patch.object(_dispatch, "worktree_path", return_value=root / "wt"),
            ]

            with (
                common_patches[0],
                common_patches[1],
                common_patches[2],
                common_patches[3],
                mock.patch.dict(
                    _dispatch.os.environ,
                    {
                        "ENGINETAILOR_CAMPAIGN_GPUS": "0",
                        "ENGINETAILOR_PYTHON": _dispatch.os.sys.executable,
                    },
                    clear=True,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "ENGINETAILOR_ACCELERATOR_LOCK"):
                    _dispatch._prepare_dispatch_plan(
                        "demo-lq-ext",
                        st,
                        "task-b",
                        task_src=task_file,
                        gpu_prefer=None,
                        worker="claude",
                        model="test-model",
                        effort="high",
                        dispatch_base="a" * 40,
                    )

            with (
                common_patches[0],
                common_patches[1],
                common_patches[2],
                common_patches[3],
                mock.patch.dict(
                    _dispatch.os.environ,
                    {
                        "ENGINETAILOR_CAMPAIGN_GPUS": "0",
                        "ENGINETAILOR_ACCELERATOR_LOCK": "/tmp/enginetailor-metal.lock",
                        "ENGINETAILOR_PYTHON": _dispatch.os.sys.executable,
                    },
                    clear=True,
                ),
            ):
                plan = _dispatch._prepare_dispatch_plan(
                    "demo-lq-ext",
                    st,
                    "task-b",
                    task_src=task_file,
                    gpu_prefer=None,
                    worker="claude",
                    model="test-model",
                    effort="high",
                    dispatch_base="a" * 40,
                )

            self.assertEqual(plan["gpus"], [1])
            self.assertEqual(plan["env"]["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(plan["env"]["ENGINETAILOR_GPU_LOCK"], "")
            self.assertEqual(plan["env"]["ENGINETAILOR_GPU_LOCKS"], "")
            expected_wt = str((parent.parent / f"{parent.name}-task-b").resolve())
            self.assertEqual(plan["env"]["ENGINETAILOR_EXTERNAL_TARGET_REPO"], expected_wt)
            self.assertEqual(plan["env"]["ENGINETAILOR_EXTERNAL_TARGET_BRANCH"], "et-task/task-b")
            self.assertEqual(plan["verify_env"]["ENGINETAILOR_EXTERNAL_TARGET_REPO"], expected_wt)
            self.assertEqual(plan["verify_env"]["ENGINETAILOR_EXTERNAL_TARGET_BRANCH"], "et-task/task-b")
            self.assertEqual(plan["task_record"]["gpu_sharing"], "lock-queued")
            self.assertEqual(plan["task_record"]["visible_devices"], "0")
            # Dry-run planning must not create the external worktree on disk yet.
            self.assertFalse(Path(expected_wt).exists())


class ExternalWorktreeIsolationTests(unittest.TestCase):
    def test_should_isolate_modes(self) -> None:
        st = _state.CampaignState(
            name="demo-ext",
            external_target={"engine": "apxinf", "repo_path": "/tmp/apxinf", "branch": "feat/x"},
        )
        st.budget["max_parallel_workers"] = 1
        self.assertFalse(_ext.should_isolate(st))

        st.budget["max_parallel_workers"] = 2
        self.assertTrue(_ext.should_isolate(st))

        st.external_target["worktree_isolation"] = "never"
        self.assertFalse(_ext.should_isolate(st))

        st.budget["max_parallel_workers"] = 1
        st.external_target["worktree_isolation"] = "always"
        self.assertTrue(_ext.should_isolate(st))

    def test_parallel_provision_clean_cherry_pick_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "apxinf"
            base_sha = _init_git_repo(parent, branch="feat/metal-target")

            info_a = _ext.provision(parent, "feat/metal-target", "task-a")
            info_b = _ext.provision(parent, "feat/metal-target", "task-b")
            wt_a = Path(info_a["repo_path"])
            wt_b = Path(info_b["repo_path"])
            self.assertTrue(wt_a.is_dir())
            self.assertTrue(wt_b.is_dir())
            self.assertEqual(info_a["base_commit"], base_sha)
            self.assertEqual(info_b["base_commit"], base_sha)
            self.assertEqual(info_a["branch"], "et-task/task-a")
            self.assertEqual(info_b["branch"], "et-task/task-b")

            # Parallel workers commit non-overlapping edits on separate files.
            (wt_a / "alpha.txt").write_text("alpha-from-a\n")
            _git(wt_a, "add", "alpha.txt")
            _git(wt_a, "commit", "-m", "opt: alpha")

            (wt_b / "beta.txt").write_text("beta-from-b\n")
            _git(wt_b, "add", "beta.txt")
            _git(wt_b, "commit", "-m", "opt: beta")

            # Simulated gitignored build directory should not block integration or cleanup.
            (wt_a / "target").mkdir()
            (wt_a / "target" / "artifact.o").write_text("bin")

            ok_a, res_a = _ext.integrate(info_a, slug="task-a")
            self.assertTrue(ok_a, res_a)
            self.assertTrue(res_a["integrated"])
            self.assertEqual((parent / "alpha.txt").read_text(), "alpha-from-a\n")

            ok_b, res_b = _ext.integrate(info_b, slug="task-b")
            self.assertTrue(ok_b, res_b)
            self.assertTrue(res_b["integrated"])
            self.assertEqual((parent / "alpha.txt").read_text(), "alpha-from-a\n")
            self.assertEqual((parent / "beta.txt").read_text(), "beta-from-b\n")

            # Cleanup removes both worktrees and branches cleanly (even with ignored target/).
            rm_a = _ext.remove(info_a)
            self.assertEqual(rm_a["status"], "cleaned", rm_a)
            self.assertFalse(wt_a.exists())

            # Untracked source file blocks cleanup fail-closed.
            (wt_b / "untracked.rs").write_text("// dirty\n")
            rm_b_blocked = _ext.remove(info_b)
            self.assertEqual(rm_b_blocked["status"], "blocked", rm_b_blocked)
            self.assertTrue(wt_b.exists())
            (wt_b / "untracked.rs").unlink()

            rm_b = _ext.remove(info_b)
            self.assertEqual(rm_b["status"], "cleaned", rm_b)
            self.assertFalse(wt_b.exists())

    def test_conflict_aborts_and_restores_parent_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "apxinf"
            _init_git_repo(parent, branch="feat/metal-target")

            info_a = _ext.provision(parent, "feat/metal-target", "conflict-a")
            info_b = _ext.provision(parent, "feat/metal-target", "conflict-b")
            wt_a = Path(info_a["repo_path"])
            wt_b = Path(info_b["repo_path"])

            (wt_a / "alpha.txt").write_text("line-from-a\n")
            _git(wt_a, "add", "alpha.txt")
            _git(wt_a, "commit", "-m", "edit alpha in a")

            (wt_b / "alpha.txt").write_text("line-from-b\n")
            _git(wt_b, "add", "alpha.txt")
            _git(wt_b, "commit", "-m", "edit alpha in b")

            ok_a, _ = _ext.integrate(info_a, slug="conflict-a")
            self.assertTrue(ok_a)
            parent_head_after_a = _git(parent, "rev-parse", "HEAD")

            ok_b, res_b = _ext.integrate(info_b, slug="conflict-b")
            self.assertFalse(ok_b)
            self.assertTrue(res_b.get("aborted"))
            self.assertEqual(_git(parent, "rev-parse", "HEAD"), parent_head_after_a)
            self.assertEqual(_git(parent, "status", "--porcelain"), "")
            self.assertEqual((parent / "alpha.txt").read_text(), "line-from-a\n")

    def test_rollback_provision_cleans_new_worktree_and_branch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td) / "apxinf"
            _init_git_repo(parent, branch="feat/metal-target")
            info = _ext.provision(parent, "feat/metal-target", "abort-me")
            self.assertTrue(Path(info["repo_path"]).is_dir())
            _ext.rollback_provision(info)
            self.assertFalse(Path(info["repo_path"]).exists())
            ref = subprocess.run(
                ["git", "-C", str(parent), "rev-parse", "--verify", "refs/heads/et-task/abort-me"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(ref.returncode, 0)


class StaleArchiveGuardTests(unittest.TestCase):
    def test_already_archived_rejects_missing_result_or_head_mismatch(self) -> None:
        sha_old = "a" * 40
        sha_new = "b" * 40
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            slug = "demo-test-slug"
            arc = root / slug
            arc.mkdir()
            # Case 1: archive-retained stub with only META.md and MISSING: RESULT.md
            (arc / "META.md").write_text(f"- head: {sha_new}\n- MISSING: RESULT.md\n")

            fake_proc = subprocess.CompletedProcess(
                ["bash", "archive.sh", slug],
                1,
                "",
                f"already archived: {arc} (remove it first to re-archive)\n",
            )
            with mock.patch.object(_merge.subprocess, "run", return_value=fake_proc):
                ok, msg = _merge._archive(slug, root=root, candidate_commit=sha_new)
                self.assertFalse(ok)
                self.assertIn("missing RESULT.md", msg)

                # Case 2: RESULT.md exists, but META.md still points to older commit
                (arc / "RESULT.md").write_text("verdict: STOP\n")
                (arc / "META.md").write_text(f"- head: {sha_old}\n")
                ok2, msg2 = _merge._archive(slug, root=root, candidate_commit=sha_new)
                self.assertFalse(ok2)
                self.assertIn("does not match candidate_commit", msg2)

                # Case 3: RESULT.md exists and META.md matches exact pinned candidate_commit
                (arc / "META.md").write_text(f"- head: {sha_new}\n")
                ok3, _ = _merge._archive(slug, root=root, candidate_commit=sha_new)
                self.assertTrue(ok3)


if __name__ == "__main__":
    unittest.main()
