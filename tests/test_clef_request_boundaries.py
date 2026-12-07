"""Budget and final-scope checks run before any model import or invocation."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from enginetailor.models.clef_flash import gate, run, request_budget


class RequestBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patch = mock.patch.object(run, "__file__", str(self.root / "enginetailor/models/clef_flash/run.py"))
        patch.start()
        self.addCleanup(patch.stop)
        env = mock.patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def contract(self, scope):
        (self.root / ".task-contract.json").write_text(json.dumps({"request_protocol": {"validation_scope": scope}}))

    def test_exploration_cannot_remove_budget_environment(self):
        self.contract("exploration")
        with self.assertRaisesRegex(ValueError, "shared round request ledger"):
            run.predict(None, {})

    def test_direct_model_call_cannot_skip_authorization(self):
        os.environ["ENGINETAILOR_REQUEST_BUDGET"] = "/tmp/clef-budget-fixture.jsonl"
        with self.assertRaisesRegex(request_budget.RequestBudgetError, "unused matching round claim"):
            run.predict(None, {})

    def test_final_worker_has_zero_model_allowance(self):
        self.contract("final_best")
        os.environ["ENGINETAILOR_REQUEST_ROLE"] = "worker"
        with self.assertRaisesRegex(ValueError, "independent verifier"):
            run.predict(None, {})

    def test_final_verifier_does_not_use_exploration_meter(self):
        self.contract("final_best")
        os.environ["ENGINETAILOR_REQUEST_ROLE"] = "verifier"
        run._request_authority({})

    def test_unscoped_standalone_prediction_keeps_existing_behavior(self):
        run._request_authority({})

    def full_authority(self, protocol, role="verifier", ledger=None, source_hash="c" * 64):
        environment = {"ENGINETAILOR_REQUEST_ROLE": role}
        if ledger:
            environment["ENGINETAILOR_REQUEST_BUDGET"] = ledger
        with mock.patch.dict(os.environ, environment, clear=True), \
                mock.patch("orchestrate.task_contract.verify_compiled_contract", return_value={"request_protocol": protocol}), \
                mock.patch.object(gate, "source_commit", return_value="a" * 40), \
                mock.patch.object(gate, "sha256", return_value=source_hash):
            gate.require_final_authority()

    def test_full_gate_rejects_exploration_and_historical_scope(self):
        for protocol in ({}, {"validation_scope": "exploration", "validation_protocol_version": 2}):
            with self.subTest(protocol=protocol), self.assertRaisesRegex(ValueError, "reserved"):
                self.full_authority(protocol)

    def test_full_original_stock_cannot_be_restarted_as_final_best(self):
        protocol = {"validation_scope": "final_best", "validation_protocol_version": 2,
                    "best_candidate_commit": "a" * 40}
        with self.assertRaisesRegex(ValueError, "original-stock"):
            self.full_authority(protocol, source_hash="950c158b854686d6011d99d0e6955c53181ca604c3aca2c0be344a9e5b146a89")

    def test_full_gate_rejects_worker_budget_and_wrong_best_source(self):
        good = {"validation_scope": "final_best", "validation_protocol_version": 2, "best_candidate_commit": "a" * 40}
        for role, ledger, protocol in (("worker", None, good), ("verifier", "/tmp/fixture", good),
                                      ("verifier", None, dict(good, best_candidate_commit="b" * 40))):
            with self.subTest(role=role, ledger=ledger, protocol=protocol), self.assertRaises(ValueError):
                self.full_authority(protocol, role, ledger)
        self.full_authority(good)


if __name__ == "__main__":
    unittest.main()
