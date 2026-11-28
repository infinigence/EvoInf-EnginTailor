"""CPU-only generic flow host: process lifetime, role health and permission checks."""
from dataclasses import replace
from datetime import timedelta
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from orchestrate.campaign import hmz_host as runtime

AGENTS = {
    "first_chaser": "claude/deepseek-v4.1-flash:xhigh",
    "second_chaser": "claude/claude-opus-5-5:xhigh",
}
PLAN = {"flow": "flame_chase", "agents": {role: {"spec": spec, "member": None} for role, spec in AGENTS.items()}}


class FakeRun:
    def __init__(self):
        self.epic = None
        self.raised = None
        self.stopped = False
        self.closed = False
        self.started = False
        self.actions = []

    def watch(self, callback):
        self.observe = callback

    def opened(self, callback):
        self.open = callback

    def start(self):
        self.started = True

    def wait(self, timeout=0):
        if self.stopped:
            return True
        if self.actions:
            self.actions.pop(0)()
        return False

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True
        self.stop()

    def turn(self, role, kinds):
        session = object()
        agent = SimpleNamespace(name=role)
        self.open(role, agent, session, None)
        for kind in kinds:
            self.observe(agent, session, SimpleNamespace(kind=kind))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.receipt = self.root / "control" / "execution.json"
        self.stop_file = self.receipt.parent / "campaign.closed"
        self.run = FakeRun()
        self.hmz = MagicMock()
        self.hmz.return_value.run.return_value = self.run
        sdk = ModuleType("hmz.sdk")
        sdk.Hmz = self.hmz
        epic = ModuleType("hmz.runtime.epic")
        self.read_epic = epic.read = MagicMock(return_value=SimpleNamespace(how="stopped"))
        self.descendants = MagicMock()
        self.descendants.close.return_value = []
        for change in (
            patch.dict(sys.modules, {"hmz.sdk": sdk, "hmz.runtime.epic": epic}),
            patch.object(runtime, "bounded_agent", side_effect=lambda spec, *, member, workspace=None: spec + "-driver"),
            patch.object(runtime, "_Descendants", return_value=self.descendants),
        ):
            change.start()
            self.addCleanup(change.stop)

    def call(self, **kwargs):
        deadline = kwargs.pop("deadline") if "deadline" in kwargs else time.time() + 600
        plan = kwargs.pop("plan", PLAN)
        return runtime.run_flow(workspace=self.root, task="one campaign action",
                                deadline=deadline, plan=plan,
                                receipt_path=self.receipt, **kwargs)

    def read(self):
        return json.loads(self.receipt.read_text())

    def close_campaign(self):
        self.stop_file.touch()

    def test_native_roles_and_receipt_observe_both_chasers(self):
        self.run.epic = self.root / "epic"
        self.run.actions = [
            lambda: self.run.turn("first_chaser", ["reasoning", "tool", "result"]),
            lambda: self.run.turn("second_chaser", ["tool", "result"]),
            self.close_campaign,
        ]
        result = self.call()
        args, kwargs = self.hmz.return_value.run.call_args
        self.assertEqual(args[0], "flame_chase")
        self.assertIn("exactly one bounded action", args[1])
        self.assertIn("Only the trusted service or root may create", args[1])
        self.assertIn("next agent", args[1])
        self.assertIn("subagents inside this turn", args[1])
        self.assertEqual(kwargs["agents"], {role: spec + "-driver" for role, spec in AGENTS.items()})
        self.assertNotIn("cost", kwargs["budget"])
        self.assertFalse(kwargs["resume"])
        self.assertFalse(kwargs["budget"]["graceful"])
        self.assertLessEqual(kwargs["budget"]["duration"], timedelta(seconds=600))
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["stop_reason"], "campaign_closed")
        self.assertEqual(result["epic_status"], "stopped")
        for role in result["roles"].values():
            self.assertEqual(role["session_count"], 1)
            self.assertEqual(role["result_count"], 1)
            self.assertEqual(role["tool_count"], 1)
            self.assertTrue(role["observed"])
        self.assertTrue(self.run.closed)
        self.descendants.close.assert_called_once()

    def test_closed_marker_prevents_any_new_run(self):
        self.stop_file.parent.mkdir(parents=True)
        self.close_campaign()
        result = self.call()
        self.hmz.assert_not_called()
        self.assertEqual(result["stop_reason"], "campaign_closed")
        self.assertFalse(any(r["observed"] for r in result["roles"].values()))

    def test_invalid_deadlines_fail_before_agent_construction(self):
        for deadline in (time.time() - 1, float("nan"), float("inf")):
            with self.subTest(deadline=deadline), self.assertRaisesRegex(ValueError, "deadline"):
                self.call(deadline=deadline)
        self.hmz.assert_not_called()

    def test_deadline_stops_and_never_restarts(self):
        with patch.object(runtime.time, "time", side_effect=[100, 100, 100, 102, 102]):
            result = self.call(deadline=101)
        self.assertEqual(result["stop_reason"], "deadline")
        self.assertTrue(self.run.closed)
        self.hmz.return_value.run.assert_called_once()

    def test_empty_turns_fail_instead_of_spinning(self):
        self.run.actions = [lambda role=role: self.run.turn(role, ["text", "result"])
                            for role in ("first_chaser", "second_chaser", "first_chaser")]
        with self.assertRaisesRegex(RuntimeError, "role_unhealthy:first_chaser"):
            self.call()
        self.assertEqual(self.read()["status"], "failed")
        self.assertTrue(self.run.closed)

    def test_other_role_tools_do_not_reset_empty_sessions(self):
        self.run.actions = [
            lambda: self.run.turn('first_chaser', ['failed']),
            lambda: self.run.turn('second_chaser', ['tool', 'result']),
            lambda: self.run.turn('first_chaser', ['result']),
        ]
        with self.assertRaisesRegex(RuntimeError, 'role_unhealthy:first_chaser'):
            self.call()
        roles = self.read()['roles']
        self.assertEqual(roles['first_chaser']['consecutive_empty_sessions'], 2)
        self.assertEqual(roles['second_chaser']['consecutive_empty_sessions'], 0)

    def test_tools_reset_only_their_own_role_and_duplicate_terminal_is_one_session(self):
        self.run.actions = [
            lambda: self.run.turn('second_chaser', ['failed', 'result']),
            lambda: self.run.turn('first_chaser', ['tool', 'result']),
            lambda: self.run.turn('second_chaser', ['tool', 'result']),
            lambda: self.run.turn('second_chaser', ['result']),
            self.close_campaign,
        ]
        result = self.call()
        role = result['roles']['second_chaser']
        self.assertEqual(role['consecutive_empty_sessions'], 1)
        self.assertEqual(role['session_count'], 3)
        self.assertEqual(role['failed_count'], 1)
        self.assertEqual(role['result_count'], 2)

    def test_hung_turn_is_stopped_at_its_bound(self):
        self.run.actions = [lambda: self.run.turn("first_chaser", ["tool"])]
        with patch.object(runtime.time, "monotonic", side_effect=[0, 0, 2, 2, 2]), \
                self.assertRaisesRegex(RuntimeError, "wall-time bound"):
            self.call(turn_timeout=1)
        self.assertTrue(self.run.closed)

    def test_silent_launch_cannot_remain_live(self):
        with patch.object(runtime.time, "monotonic", side_effect=[0] + [runtime.ACTIVITY_SECONDS + 1] * 3), \
                self.assertRaisesRegex(RuntimeError, "activity was not observed"):
            self.call()
        self.assertTrue(self.run.closed)

    def test_signal_stops_native_run_and_restores_handlers(self):
        previous = signal.getsignal(signal.SIGTERM)
        self.run.actions = [lambda: signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)]
        result = self.call()
        self.assertEqual(result["stop_reason"], f"signal:{signal.SIGTERM}")
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
        self.assertTrue(self.run.closed)

    def test_execution_lock_refuses_duplicate_before_receipt_overwrite(self):
        self.receipt.parent.mkdir()
        self.receipt.write_text("existing receipt")
        with (self.receipt.parent / "execution.lock").open("a") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.call()
        self.assertEqual(self.receipt.read_text(), "existing receipt")
        self.hmz.assert_not_called()

    def test_modified_manifest_or_protected_file_stops_live_run(self):
        protected = self.root / "TASK.md"
        manifest = self.root / "manifest.json"
        for change in (protected, manifest):
            with self.subTest(change=change):
                protected.write_text("trusted")
                manifest.write_text(json.dumps({str(protected): hashlib.sha256(b"trusted").hexdigest()}))
                self.run = FakeRun()
                self.hmz.return_value.run.return_value = self.run
                self.run.actions = [lambda: change.write_text("changed")]
                with patch.object(runtime.time, "monotonic", side_effect=[0, 2, 2, 2]), \
                        self.assertRaisesRegex(ValueError, "protected input changed"):
                    self.call(manifest_path=manifest)
                self.assertTrue(self.run.closed)
                self.assertEqual(self.read()["status"], "failed")

    def test_cleanup_survivors_cannot_be_reported_as_stopped(self):
        self.descendants.close.return_value = [12345]
        self.run.actions = [self.close_campaign]
        with self.assertRaisesRegex(RuntimeError, "cleanup bound"):
            self.call()
        self.assertEqual(self.read()["status"], "failed")
        self.assertEqual(self.read()["cleanup_survivors"], [12345])

    def test_resume_rejects_other_flow_task_workspace_or_agents(self):
        directory = self.root / "prior"
        directory.mkdir()
        agents = [SimpleNamespace(agent="first_chaser", backend="claude", model="deepseek-v4.1-flash",
                                  effort="xhigh", provider=""),
                  SimpleNamespace(agent="second_chaser", backend="claude", model="claude-opus-5-5",
                                  effort="xhigh", provider="")]
        expected = dict(flow="flame_chase", workspace=str(self.root), task="prompt",
                        agents=agents, resumable=True)
        self.read_epic.return_value = SimpleNamespace(**expected)
        runtime._validate_resume(str(directory), self.root, "prompt", PLAN)
        for changed in ({"flow": "ralph_loop"}, {"task": "other"}, {"workspace": "/elsewhere"},
                        {"agents": []}, {"resumable": False}):
            self.read_epic.return_value = SimpleNamespace(**(expected | changed))
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "does not match"):
                runtime._validate_resume(str(directory), self.root, "prompt", PLAN)

    def test_package_flow_roles_cost_cap_and_lock_reach_the_sdk(self):
        flow = str(self.root / "flow.py")
        plan = {"flow": flow, "max_cost": 7.5, "accelerator_lock": "/locks/metal.lock",
                "agents": {"lead": {"spec": "claude/provider-a/model-a:xhigh", "member": "kimi"}}}
        self.run.actions = [lambda: self.run.turn("lead", ["tool", "result"]), self.close_campaign]
        result = self.call(plan=plan)
        args, kwargs = self.hmz.return_value.run.call_args
        self.assertEqual(args[0], flow)
        self.assertNotIn("next agent", args[1])
        self.assertIn("--lock /locks/metal.lock --", args[1])
        self.assertEqual(kwargs["budget"]["cost"], 7.5)
        self.assertEqual(kwargs["agents"], {"lead": "claude/provider-a/model-a:xhigh-driver"})
        self.assertEqual(result["roles"]["lead"]["member"], "kimi")
        self.assertEqual(result["flow"], flow)

    def test_finished_flow_is_returned_not_a_pass(self):
        self.run.actions = [lambda: self.run.turn("first_chaser", ["tool", "result"]),
                            lambda: setattr(self.run, "stopped", True)]
        result = self.call()
        self.assertEqual((result["status"], result["stop_reason"]), ("returned", "returned"))

    def test_undeclared_role_session_fails_the_run(self):
        self.run.actions = [lambda: self.run.turn("intruder", ["tool"])]
        with self.assertRaisesRegex(RuntimeError, "unexpected flow role"):
            self.call()

    def test_plan_rejects_missing_roles_and_bad_cost(self):
        path = self.root / "plan.json"
        for plan in ({"flow": "x", "agents": {}}, {"flow": "", "agents": PLAN["agents"]},
                     {"flow": "x", "agents": PLAN["agents"], "max_cost": 0},
                     {"flow": "x", "agents": PLAN["agents"], "max_cost": float("inf")}):
            path.write_text(json.dumps(plan))
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                runtime.load_plan(path)


@unittest.skipUnless(importlib.util.find_spec("psutil"), "requires the pinned process dependency")
class DescendantTests(unittest.TestCase):
    def test_cleanup_retains_a_child_that_outlives_its_parent(self):
        import psutil
        try:
            tracker = runtime._Descendants()
        except (PermissionError, psutil.AccessDenied):
            self.skipTest("host process enumeration is unavailable in this sandbox")
        program = (
            "import subprocess,sys,time; "
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            "print(child.pid,flush=True); time.sleep(60)"
        )
        parent = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE, text=True)
        child = None
        try:
            child = psutil.Process(int(parent.stdout.readline().strip()))
            tracker.capture()
            parent.terminate()
            parent.wait(timeout=3)
            self.assertTrue(child.is_running())
            self.assertEqual(tracker.close(), [])
            self.assertFalse(child.is_running())
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=3)
            parent.stdout.close()
            if child is not None and child.is_running():
                child.kill()


@unittest.skipUnless(importlib.util.find_spec("hmz"), "requires the pinned optional hmz environment")
class BoundedDriversTests(unittest.TestCase):
    def test_native_flow_resolves_without_starting_agents(self):
        from hmz.sdk import Hmz
        from hmz.coganchor.agents import ClaudeCodeSession
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(ClaudeCodeSession, "_start", side_effect=AssertionError("must not launch")):
            run = Hmz(Path(directory)).run(
                "flame_chase", "CPU resolution only",
                agents={role: runtime.bounded_agent(spec) for role, spec in AGENTS.items()},
                budget={"duration": timedelta(seconds=60), "graceful": False},
            )
            try:
                self.assertFalse(run.running)
                self.assertIsNone(run.epic)
            finally:
                run.close()

    def test_claude_permission_settlement_and_reconfiguration_remain_bounded(self):
        from hmz.coganchor.agents import ClaudeCodeSession
        from hmz.flows import Permission, HookKind
        from hmz.runtime.flowing.harnesses import settled
        driver = runtime.bounded_agent(AGENTS["second_chaser"])
        config = settled(driver._config, driver.harness, driver._kind, Permission(),
                         frozenset({HookKind.PERMISSION_REQUEST}), tellable=True, workdir="/tmp")
        with patch("hmz.coganchor.fence.enforceable", return_value=True):
            agent = driver._kind(config)
            self.assertEqual(agent.backend, "claude")
            self.assertEqual(agent.config.permission, "workspace-write")
            self.assertEqual(agent.config.effort, "xhigh")
            self.assertEqual(agent.config.provider, "")
            self.assertEqual(ClaudeCodeSession(agent, "/tmp")._mode(), "acceptEdits")
            agent.reconfigure(replace(agent.config, permission="bypass"))
            self.assertEqual(agent.config.permission, "workspace-write")
            self.assertEqual(agent.clone().config.permission, "workspace-write")
            self.assertIsNone(agent.stands_in())

    def test_claude_unexpected_permission_request_is_refused(self):
        from hmz.coganchor.agents import ClaudeCodeSession
        driver = runtime.bounded_agent(AGENTS["second_chaser"])
        agent = driver._kind(driver._config)
        session = ClaudeCodeSession(agent, "/tmp")
        replies = []
        with patch.object(session, "_reply", side_effect=lambda asked, response: replies.append(response)):
            session._answer({"request": {"tool_name": "Bash", "input": {"command": "outside workspace"}}})
        self.assertEqual(replies[0]["behavior"], "deny")



if __name__ == "__main__":
    unittest.main()
