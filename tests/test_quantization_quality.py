from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enginetailor.quantization import evaluate_quality, load_quality_contract


class QualityContractTests(unittest.TestCase):
    def test_parity_profile_applies_relative_ppl_limit_to_every_slice(self):
        data = {
            "schema_version": 1,
            "profile": "parity",
            "reference": {
                "kind": "base-model",
                "model": "Qwen/Qwen3-4B",
                "revision": "1" * 40,
            },
            "limits": [
                {
                    "metric": "relative_ppl_delta_pct",
                    "scope": "each_slice",
                    "max": 1.0,
                }
            ],
            "report_only": ["mean_kl_nats", "worst_window_delta_nll"],
        }
        observations = {
            "relative_ppl_delta_pct": {
                "en": 0.7,
                "code": 1.1,
                "zh": 0.9,
            }
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "quality.json"
            path.write_text(json.dumps(data))
            contract = load_quality_contract(path)

            verdict = evaluate_quality(contract, observations)

        self.assertFalse(verdict.accepted)
        self.assertEqual(len(verdict.failures), 1)
        self.assertEqual(verdict.failures[0].metric, "relative_ppl_delta_pct")
        self.assertEqual(verdict.failures[0].slice, "code")
        self.assertEqual(verdict.failures[0].observed, 1.1)
        self.assertEqual(verdict.failures[0].limit, 1.0)

    def test_base_relative_profiles_require_an_immutable_reference(self):
        data = {
            "schema_version": 1,
            "profile": "bounded",
            "limits": [
                {
                    "metric": "relative_ppl_delta_pct",
                    "scope": "each_slice",
                    "max": 2.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "quality.json"
            path.write_text(json.dumps(data))

            with self.assertRaisesRegex(ValueError, "reference"):
                load_quality_contract(path)


if __name__ == "__main__":
    unittest.main()
