"""CPU-only checks for the #389 Clef gate blocker census.

No model, no Metal lock, no device: these tests exercise the AST requirement
extraction against synthetic modules, the shape contract of the JSON report,
and the one property the census exists for — that it reads the requirement set
out of the source instead of reciting a list that goes stale.
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments/clef-gate-census-20261115/gate_census.py"
if not MODULE_PATH.is_file():
    raise unittest.SkipTest("Clef gate census is not projected into this checkout")
SPEC = importlib.util.spec_from_file_location("clef_gate_census_under_test", MODULE_PATH)
assert SPEC and SPEC.loader
CENSUS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CENSUS)


def extract(source, func="entry", scope=None):
    """Run the census's collector over a synthetic module."""
    tree = ast.parse(source)
    index, module_scope = {}, {"synthetic": dict(scope or {})}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            index.setdefault(node.name, []).append(("synthetic", node))
    return CENSUS.collect("synthetic", func, index, module_scope)


class RequirementExtractionTest(unittest.TestCase):
    def test_data_path_literal_becomes_a_requirement(self):
        found = extract("def entry():\n    data_path('campaigns/x/original/manifest.json')\n")
        self.assertIn("data:campaigns/x/original/manifest.json", found)

    def test_data_path_folds_module_constants(self):
        """`data_path(CAMPAIGN_PATH + '/...')` must resolve against the real constant."""
        found = extract("def entry():\n    data_path(CAMPAIGN_PATH + '/bootstrap/timing-suite.json')\n",
                        scope={"CAMPAIGN_PATH": "campaigns/demo"})
        self.assertIn("data:campaigns/demo/bootstrap/timing-suite.json", found)

    def test_deadline_and_bindings_are_detected_by_call(self):
        found = extract("def entry():\n    remaining_seconds(600)\n    validate_bindings()\n")
        self.assertIn("deadline", found)
        self.assertIn("bindings", found)

    def test_unresolvable_data_path_is_reported_not_dropped(self):
        """A runtime-computed path must surface as unknown, never silently vanish."""
        found = extract("def entry():\n    data_path(protocol['amendment_path'])\n")
        self.assertTrue(any(r.startswith("data:<") for r in found),
                        f"runtime path was dropped instead of flagged: {found}")

    def test_environ_without_usable_default_is_required(self):
        found = extract("def entry():\n    os.environ.get('ENGINETAILOR_REQUEST_BUDGET', '')\n")
        self.assertIn("env:ENGINETAILOR_REQUEST_BUDGET", found)

    def test_environ_role_default_is_not_a_path(self):
        """Regression: a role name with a usable default is not a filesystem prerequisite."""
        found = extract("def entry():\n    os.environ.get('ENGINETAILOR_REQUEST_ROLE', 'worker')\n")
        self.assertIn("envdefault:ENGINETAILOR_REQUEST_ROLE=worker", found)
        self.assertNotIn("path:ENGINETAILOR_REQUEST_ROLE=worker", found)

    def test_path_wrapped_environ_is_a_path(self):
        found = extract("def entry():\n    Path(os.environ.get('MODEL_DIR', '/tmp/snap')).resolve()\n",
                        scope={"Path": Path})
        self.assertIn("path:MODEL_DIR=/tmp/snap", found)

    def test_requirements_follow_calls_into_helpers(self):
        """The census must walk into what the entry point calls, not just its own body."""
        found = extract(
            "def helper():\n    data_path('campaigns/x/bootstrap/aa-calibration.json')\n"
            "def entry():\n    helper()\n")
        self.assertIn("data:campaigns/x/bootstrap/aa-calibration.json", found)

    def test_a_newly_added_prerequisite_is_picked_up(self):
        """The property the census exists for: add a prerequisite, it appears.

        This is what an expiring list cannot do.
        """
        before = extract("def entry():\n    data_path('a/b.json')\n")
        after = extract("def entry():\n    data_path('a/b.json')\n    data_path('a/c.json')\n")
        self.assertNotIn("data:a/c.json", before)
        self.assertIn("data:a/c.json", after)

    def test_recursion_terminates_on_cycles(self):
        found = extract("def entry():\n    other()\ndef other():\n    entry()\n    data_path('a/b.json')\n")
        self.assertIn("data:a/b.json", found)


class CheckTest(unittest.TestCase):
    def test_missing_repo_file_is_blocked_with_evidence(self):
        ok, status, evidence = CENSUS.check("repo:definitely-absent-" + "x" * 12 + ".json")
        self.assertFalse(ok)
        self.assertEqual(status, "missing")
        self.assertIn("definitely-absent", evidence)

    def test_present_repo_file_passes(self):
        ok, status, _ = CENSUS.check("repo:tests/test_clef_gate_census.py")
        self.assertTrue(ok)
        self.assertEqual(status, "present")

    def test_env_default_never_blocks(self):
        ok, status, _ = CENSUS.check("envdefault:SOME_UNSET_VAR=worker")
        self.assertTrue(ok)
        self.assertEqual(status, "present")


class ReportShapeTest(unittest.TestCase):
    def setUp(self):
        self.report = CENSUS.census()

    def test_five_sub_gates_are_reported(self):
        self.assertEqual([g["gate"] for g in self.report["gates"]],
                         ["qualify", "gate.faithful", "controls", "explore_gate", "bench.paired"])

    def test_present_and_blocked_partition_requires(self):
        for gate in self.report["gates"]:
            requires, present, blocked = set(gate["requires"]), set(gate["present"]), set(gate["blocked"])
            self.assertEqual(present | blocked, requires, gate["gate"])
            self.assertFalse(present & blocked, gate["gate"])

    def test_every_requirement_carries_live_evidence(self):
        for gate in self.report["gates"]:
            for req in gate["requires"]:
                self.assertIn(req, gate["details"], gate["gate"])
                self.assertTrue(gate["details"][req]["evidence"], req)

    def test_census_is_reproducible(self):
        self.assertEqual(self.report, CENSUS.census())


class NoHardcodedAnswerTest(unittest.TestCase):
    """The census must not ship the conclusion it is supposed to measure."""

    def test_source_names_no_host_paths_and_no_verdict(self):
        source = MODULE_PATH.read_text()
        for forbidden in ("clef-m4-phase0", "Agent4Kernel", "clef-flash9b-m4-ane", "DATA_ROOT 缺失"):
            self.assertNotIn(forbidden, source, f"census hardcodes {forbidden!r}")

    def test_entry_points_resolve_to_real_functions(self):
        for _, relpath, funcname in CENSUS.ENTRY_POINTS:
            path = CENSUS.ROOT / relpath
            self.assertTrue(path.is_file(), relpath)
            tree = ast.parse(path.read_text())
            names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            self.assertIn(funcname, names, f"{relpath}:{funcname} no longer exists")


if __name__ == "__main__":
    unittest.main()
