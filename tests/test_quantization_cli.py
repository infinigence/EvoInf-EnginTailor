from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path

from enginetailor.quantization.__main__ import main


class QuantizationCliTests(unittest.TestCase):
    def test_validate_prints_artifact_and_quality_identity(self):
        root = Path(__file__).resolve().parents[1]
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            returncode = main(
                [
                    "validate",
                    "--artifact",
                    str(
                        root
                        / "targets/quantization/metal-w8-derived.example.json"
                    ),
                    "--quality",
                    str(
                        root
                        / "targets/quantization/quality-parity-1pct.example.json"
                    ),
                ]
            )

        rendered = json.loads(output.getvalue())
        self.assertEqual(returncode, 0)
        self.assertEqual(
            rendered["artifact_id"], "qwen3-metal-w8-g64-example"
        )
        self.assertEqual(rendered["quality_profile"], "parity")
        self.assertTrue(rendered["training_free"])


if __name__ == "__main__":
    unittest.main()
