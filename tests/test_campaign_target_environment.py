from __future__ import annotations

import unittest

from orchestrate.campaign import dispatch, supervisor


class CampaignTargetEnvironmentTests(unittest.TestCase):
    def test_dispatch_has_no_global_qwen_model_default(self):
        self.assertFalse(hasattr(dispatch, "_DEFAULT_MODEL_DIR"))

    def test_weight_free_verify_environment_is_trusted(self):
        resolved, error = supervisor.trusted_verify_env(
            {
                "verify_env": {
                    "ENGINETAILOR_PYTHON": "/bin/sh",
                    "CUDA_VISIBLE_DEVICES": "0",
                    "TMPDIR": "/tmp/k3",
                }
            }
        )
        self.assertEqual(error, "")
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertNotIn("ENGINETAILOR_MODEL_DIR", resolved)
        self.assertNotIn("ENGINETAILOR_MODEL_REPO", resolved)

    def test_physical_campaign_gpu_lease_is_trusted(self):
        resolved, error = supervisor.trusted_verify_env(
            {
                "verify_env": {
                    "ENGINETAILOR_CAMPAIGN_GPUS": "2,3",
                    "CUDA_VISIBLE_DEVICES": "2,3",
                    "TMPDIR": "/tmp/k3",
                }
            }
        )
        self.assertEqual(error, "")
        assert resolved is not None
        self.assertEqual(resolved["ENGINETAILOR_CAMPAIGN_GPUS"], "2,3")

    def test_model_environment_remains_explicit_when_present(self):
        resolved, error = supervisor.trusted_verify_env(
            {
                "verify_env": {
                    "ENGINETAILOR_MODEL_DIR": "/models/explicit",
                    "ENGINETAILOR_MODEL_REPO": "owner/model",
                    "CUDA_VISIBLE_DEVICES": "0",
                    "TMPDIR": "/tmp/model",
                }
            }
        )
        self.assertEqual(error, "")
        assert resolved is not None
        self.assertEqual(resolved["ENGINETAILOR_MODEL_DIR"], "/models/explicit")
        self.assertEqual(resolved["ENGINETAILOR_MODEL_REPO"], "owner/model")


if __name__ == "__main__":
    unittest.main()
