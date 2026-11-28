from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import dispatch, gpu, state, supervisor


class AtomicMultiGpuLeaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.old_lock = gpu.LOCK_TMPL
        self.old_reserve = gpu.RESERVE_TMPL
        self.old_select = gpu.SELECT_LOCK
        gpu.LOCK_TMPL = str(root / "gpu-{i}.lock")
        gpu.RESERVE_TMPL = str(root / "gpu-{i}.reserve")
        gpu.SELECT_LOCK = str(root / "select.lock")

    def tearDown(self) -> None:
        gpu.LOCK_TMPL = self.old_lock
        gpu.RESERVE_TMPL = self.old_reserve
        gpu.SELECT_LOCK = self.old_select
        self.temporary.cleanup()

    def test_lease_many_reserves_preferred_rank_first_and_releases_all(self):
        campaign = state.CampaignState("tp2")
        with mock.patch.object(gpu, "_hardware_busy", return_value=False):
            leased = gpu.lease_many(
                campaign,
                count=2,
                gpus=(0, 1, 2),
                prefer=2,
            )
        self.assertEqual(leased, (2, 0))
        self.assertTrue(Path(gpu.RESERVE_TMPL.format(i=2)).exists())
        self.assertTrue(Path(gpu.RESERVE_TMPL.format(i=0)).exists())

        gpu.release_many(leased, owner="tp2")
        self.assertFalse(Path(gpu.RESERVE_TMPL.format(i=2)).exists())
        self.assertFalse(Path(gpu.RESERVE_TMPL.format(i=0)).exists())

    def test_lease_many_shortfall_rolls_back_partial_reservations(self):
        campaign = state.CampaignState("tp2")
        with mock.patch.object(
            gpu,
            "_hardware_busy",
            side_effect=lambda index: index == 1,
        ):
            with self.assertRaisesRegex(gpu.NoFreeGPU, "need 2 free GPUs"):
                gpu.lease_many(campaign, count=2, gpus=(0, 1))

        self.assertFalse(Path(gpu.RESERVE_TMPL.format(i=0)).exists())
        self.assertFalse(Path(gpu.RESERVE_TMPL.format(i=1)).exists())

    def test_assigned_gpus_accepts_multi_and_historical_records(self):
        campaign = state.CampaignState("mixed")
        campaign.tasks = {
            "tp2": {"status": "running", "gpu": 1, "gpus": [1, 2]},
            "legacy": {"status": "running", "gpu": 3},
            "done": {"status": "done", "gpu": 4, "gpus": [4, 5]},
        }
        self.assertEqual(gpu.assigned_gpus(campaign), {1, 2, 3})


class MultiGpuDispatchTests(unittest.TestCase):
    def test_worker_environment_setup_disables_ambient_user_site(self):
        with mock.patch.dict(
            dispatch.os.environ,
            {"ENGINETAILOR_SHELL_SETUP": "source /opt/provider/bin/activate"},
            clear=True,
        ):
            setup = dispatch._shell_setup()
        self.assertEqual(
            setup,
            "export PYTHONNOUSERSITE=1 && source /opt/provider/bin/activate",
        )

    def test_prepare_plan_pins_complete_visible_and_lock_sets(self):
        with tempfile.TemporaryDirectory() as td:
            task = Path(td) / "TASK.md"
            task.write_text("trusted task\n")
            campaign = state.CampaignState("tp2")
            campaign.set_direction("provider-p0", status="todo", reason="test")

            with (
                mock.patch.object(dispatch, "compose_task", return_value=task),
                mock.patch.object(
                    dispatch,
                    "validate_task_contract",
                    return_value={
                        "direction_id": "provider-p0",
                        "floor_item": "0.2",
                        "_accelerator_count": 2,
                    },
                ),
                mock.patch.object(dispatch, "_require_vendor_closure"),
                mock.patch.object(dispatch.gpu, "lease_many", return_value=(2, 0)) as lease,
                mock.patch.object(dispatch, "worktree_path", return_value=Path(td) / "worker"),
                mock.patch.dict(
                    dispatch.os.environ,
                    {
                        "ENGINETAILOR_MODEL_DIR": "/models",
                        "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT": "candidate",
                        "ENGINETAILOR_TMPDIR": "/tmp/enginetailor",
                        "ENGINETAILOR_PYTHON": dispatch.os.sys.executable,
                    },
                    clear=True,
                ),
            ):
                plan = dispatch._prepare_dispatch_plan(
                    "tp2",
                    campaign,
                    "provider-p0",
                    task_src=task,
                    gpu_prefer=2,
                    worker="codex",
                    model="gpt-5.6-sol",
                    effort="high",
                    dispatch_base="a" * 40,
                )

        lease.assert_called_once_with(campaign, count=2, prefer=2)
        self.assertEqual(plan["gpus"], [2, 0])
        self.assertEqual(plan["env"]["CUDA_VISIBLE_DEVICES"], "2,0")
        self.assertEqual(
            plan["env"]["ENGINETAILOR_GPU_LOCKS"],
            f"{gpu.LOCK_TMPL.format(i=2)}:{gpu.LOCK_TMPL.format(i=0)}",
        )
        self.assertEqual(plan["verify_env"]["CUDA_VISIBLE_DEVICES"], "2,0")
        self.assertEqual(plan["verify_env"]["ENGINETAILOR_SEMANTIC_BASELINE_VARIANT"], "candidate")
        self.assertEqual(
            plan["verify_env"]["ENGINETAILOR_PYTHON"], dispatch.os.sys.executable
        )
        self.assertEqual(plan["task_record"]["accelerator_count"], 2)

    def test_supervisor_validates_and_reacquires_complete_lease(self):
        task = {
            "gpu": 2,
            "gpus": [2, 0],
            "verify_env": {
                "ENGINETAILOR_MODEL_DIR": "/models",
                "ENGINETAILOR_MODEL_REPO": "",
                "ENGINETAILOR_PYTHON": supervisor.sys.executable,
                "CUDA_VISIBLE_DEVICES": "2,0",
                "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT": "candidate",
            },
        }
        resolved, error = supervisor.trusted_verify_env(task)
        self.assertEqual(error, "")
        self.assertEqual(resolved["CUDA_VISIBLE_DEVICES"], "2,0")
        self.assertEqual(resolved["ENGINETAILOR_SEMANTIC_BASELINE_VARIANT"], "candidate")
        self.assertEqual(resolved["ENGINETAILOR_PYTHON"], supervisor.sys.executable)

        task["verify_env"]["CUDA_VISIBLE_DEVICES"] = "2"
        resolved, error = supervisor.trusted_verify_env(task)
        self.assertIsNone(resolved)
        self.assertIn("lease set", error)

    def test_exclusive_locks_unwinds_partial_acquisition(self):
        events: list[str] = []

        @contextlib.contextmanager
        def fake_lock(index: int):
            events.append(f"enter:{index}")
            try:
                if index == 2:
                    raise gpu.GPUExclusiveLockError("busy")
                yield
            finally:
                events.append(f"exit:{index}")

        with mock.patch.object(gpu, "exclusive_lock", side_effect=fake_lock):
            with self.assertRaises(gpu.GPUExclusiveLockError):
                with gpu.exclusive_locks((2, 0)):
                    pass

        self.assertEqual(events, ["enter:0", "enter:2", "exit:2", "exit:0"])


if __name__ == "__main__":
    unittest.main()
