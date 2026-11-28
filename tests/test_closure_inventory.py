"""Covering test for enginetailor/tools/closure_inventory.py (Phase-0 closure-inventory tool).

CPU-only: exercises the static closure path (``runtime=False``) plus the pure
classification/self-check logic, so it runs without a GPU.  Validates:
  * the reused exporter closure resolves to a non-trivial distribution set,
  * per-distribution installed bytes and license columns are populated,
  * every distribution carries exactly one class from the schema enum,
  * classification is reproducible (same inputs -> same output),
  * the named removal seam is present with recoverable bytes,
  * the emitted object structurally matches the shipped JSON schema.

Pure classification/schema checks are independent of the host's installed
distribution closure. The static integration class still requires the full JIT
environment and preserves errors from the real dependency-closure verifier.
"""

from __future__ import annotations

import json
import importlib.metadata
import unittest
from pathlib import Path

from enginetailor.tools import closure_inventory as ci

_SCHEMA_PATH = Path(ci.__file__).with_name("closure_inventory.schema.json")
_CLASS_ENUM = {"build-only", "startup-only", "steady-state", "unreached", "absent-optional"}


def _has_distribution(name: str) -> bool:
    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _require(node: dict, schema: dict, path: str = "$") -> None:
    """Minimal structural check: required keys present, enums honored."""
    for key in schema.get("required", []):
        assert key in node, f"missing required key {path}.{key}"
    props = schema.get("properties", {})
    for key, sub in props.items():
        if key not in node:
            continue
        value = node[key]
        if "enum" in sub:
            assert value in sub["enum"], f"{path}.{key}={value!r} not in {sub['enum']}"
        if "const" in sub:
            assert value == sub["const"], f"{path}.{key}={value!r} != {sub['const']!r}"
        if sub.get("type") == "object" and isinstance(value, dict):
            _require(value, sub, f"{path}.{key}")
        if sub.get("type") == "array" and isinstance(value, list) and "items" in sub:
            item_schema = sub["items"]
            if item_schema.get("type") == "object":
                for i, item in enumerate(value[:5]):
                    _require(item, item_schema, f"{path}.{key}[{i}]")


class ClosureInventoryPureTest(unittest.TestCase):
    def test_classification_pure_function(self) -> None:
        a = ci._classify("ninja", "1.0", so_mapped=False, import_phase="unknown")
        b = ci._classify("ninja", "1.0", so_mapped=False, import_phase="unknown")
        self.assertEqual(a, b)
        self.assertEqual(a[0], "build-only")
        self.assertEqual(
            ci._classify("nvidia-cuda-nvrtc", "13", True, "boot")[0], "steady-state"
        )
        self.assertEqual(ci._classify("x", None, False, "unknown")[0], "absent-optional")

    def test_schema_class_enum_matches_code(self) -> None:
        schema = json.loads(_SCHEMA_PATH.read_text())
        dist_enum = set(
            schema["properties"]["distributions"]["items"]["properties"]["class"]["enum"]
        )
        self.assertEqual(dist_enum, _CLASS_ENUM)


class ClosureInventoryStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        missing = [
            name
            for name in ("apache-tvm-ffi", "ninja")
            if not _has_distribution(name)
        ]
        if missing:
            raise unittest.SkipTest(
                "closure inventory needs the full JIT qualification environment; "
                f"missing: {', '.join(missing)}"
            )
        cls.inv = ci.build_inventory(runtime=False)

    def test_closure_is_nontrivial(self) -> None:
        self.assertGreaterEqual(self.inv["totals"]["distribution_count"], 50)
        self.assertGreater(self.inv["totals"]["non_weight_installed_bytes"], 0)

    def test_every_distribution_has_one_valid_class(self) -> None:
        for dist in self.inv["distributions"]:
            self.assertIn(dist["class"], _CLASS_ENUM)
            self.assertIsInstance(dist["installed_bytes"], int)
            self.assertIn("evidence", dist)

    def test_classification_is_reproducible(self) -> None:
        other = ci.build_inventory(runtime=False)

        def sig(inv):
            return [
                (d["name"], d["version"], d["installed_bytes"], d["class"])
                for d in inv["distributions"]
            ]

        self.assertEqual(sig(self.inv), sig(other))

    def test_jit_sources_present(self) -> None:
        self.assertTrue(self.inv["jit_sources"]["available"])
        self.assertGreater(self.inv["jit_sources"]["total_bytes"], 0)
        rels = {s["rel"] for s in self.inv["jit_sources"]["sources"]}
        # the four SGL JIT op sources must be inventoried
        for op in ("fused_add_rmsnorm", "kvcache", "qknorm", "rope"):
            self.assertTrue(any(op in r for r in rels), f"missing JIT source {op}")

    def test_removal_seam_named_with_bytes(self) -> None:
        seam = self.inv["removal_seam"]
        self.assertTrue(seam["members"])
        self.assertGreater(seam["recoverable_installed_bytes"], 0)
        names = {m["name"] for m in seam["members"]}
        # the runtime-JIT toolchain must be the named seam
        self.assertIn("apache-tvm-ffi", names)
        self.assertIn("ninja", names)

    def test_self_check_passes(self) -> None:
        self.assertEqual(ci.self_check(), 0)

    def test_matches_shipped_schema(self) -> None:
        schema = json.loads(_SCHEMA_PATH.read_text())
        _require(self.inv, schema)

    def test_json_round_trips(self) -> None:
        text = json.dumps(self.inv, sort_keys=True, indent=2)
        self.assertEqual(json.loads(text)["kind"], ci.KIND)


if __name__ == "__main__":
    unittest.main()
