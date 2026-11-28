"""Derived third-party source must carry its licence apparatus.

`orchestrate/exporter/qualification.py` already refuses to build an engine
whose bundled SGLang runtime has no LICENSE. The repository that ships the
derived kernels needs the same discipline, so this asserts it cheaply.
"""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Files that declare, in their own prose, that they copy or closely follow
# upstream source. Each must name a licence and its upstream.
DERIVED = {
    "enginetailor/kernels/qknorm_rope_store/fused_qknorm_rope_store.cuh": "Apache-2.0",
    "enginetailor/kernels/fused_add_rmsnorm_quant/fused_add_rmsnorm_group_quant.cuh": "Apache-2.0",
    "enginetailor/kernels/deepgemm_swiglu/sm100_store_cd_swiglu.cuh": "MIT",
    "enginetailor/models/pi05/gemma.py": "Apache-2.0",
    "enginetailor/models/pi05/model.py": "Apache-2.0",
}


class ThirdPartyAttribution(unittest.TestCase):
    def test_repository_licence_apparatus_exists(self):
        for name in ("LICENSE", "NOTICE", "licenses/Apache-2.0.txt"):
            with self.subTest(file=name):
                self.assertTrue((ROOT / name).is_file(), f"missing {name}")

    def test_every_derived_file_carries_an_spdx_header(self):
        for relative, spdx in DERIVED.items():
            with self.subTest(path=relative):
                path = ROOT / relative
                self.assertTrue(path.is_file(), f"missing {relative}")
                head = path.read_text(encoding="utf-8")[:1200]
                self.assertIn(
                    f"SPDX-License-Identifier: {spdx}",
                    head,
                    f"{relative} is derived from {spdx} source but declares no SPDX id",
                )

    def test_notice_names_every_derived_file(self):
        notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
        for relative in DERIVED:
            with self.subTest(path=relative):
                self.assertIn(relative, notice, f"NOTICE does not mention {relative}")

    def test_readme_does_not_contradict_the_licence(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for claim in ("No license has been chosen", "all rights are reserved"):
            with self.subTest(claim=claim):
                self.assertNotIn(claim, readme)


if __name__ == "__main__":
    unittest.main()
