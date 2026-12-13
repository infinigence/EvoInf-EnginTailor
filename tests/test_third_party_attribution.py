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

    def test_project_license_matches_citation_and_readmes(self):
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)
        self.assertIn("END OF TERMS AND CONDITIONS", license_text)
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("license: Apache-2.0", citation.splitlines())
        for name in ("README.md", "README.zh-CN.md"):
            with self.subTest(file=name):
                readme = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn("Apache-2.0", readme)
                for claim in ("PolyForm", "No license has been chosen", "all rights are reserved"):
                    self.assertNotIn(claim, readme)

    def test_bundled_mit_licenses_retain_attribution_and_permission(self):
        notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
        for name, author in (("DeepGEMM", "DeepSeek"), ("MLX", "Apple Inc."),
                             ("Open-Oasis", "Etched & Decart")):
            relative = f"licenses/{name}-MIT.txt"
            with self.subTest(file=relative):
                self.assertIn(relative, notice)
                text = (ROOT / relative).read_text(encoding="utf-8")
                self.assertIn(author, text)
                self.assertIn("Permission is hereby granted, free of charge", text)


if __name__ == "__main__":
    unittest.main()
