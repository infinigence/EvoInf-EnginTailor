"""CPU-only adversarial checks for the trusted Clef comparator."""
from copy import deepcopy
from contextlib import ExitStack, redirect_stdout
import io
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import tempfile
import sys
import types
import unittest

import pytest
from unittest.mock import patch

from enginetailor.models.clef_flash import qualify, review


def fixture(count=1, *, teacher=False):
    cases, labels, rows = [], {}, []
    for i in range(count):
        cid = f"billing-{i:03d}-en"
        question = {"type": "choice", "instructions": "Route the refund request.",
                    "criteria": {"billing": "Refunds", "privacy": "Data rights"}}
        case = {"id": cid, "suite": "typed-test" if teacher else "local-dev",
                "record": {"state": "The customer asks for a refund.", "questions": {"route": question}}}
        gold = {"probabilities": {"billing": .5, "privacy": .5}} if teacher else "billing"
        labels[cid] = {"language": "en", "category": "customer_service", "gold": {"route": gold}}
        row = {"id": cid, "status": "ok", "encoded": {"input_ids": [10, 11, 12, 13, 14],
               "questions": [{"question_id": "route", "question_type": 1,
                              "question_span": [1, 2], "option_spans": [[2, 3], [3, 4]],
                              "option_ids": ["billing", "privacy"]}], "media": None}}
        set_distribution(row, .50001 if teacher else .7)
        cases.append(case)
        rows.append(row)
    return cases, labels, rows


def set_distribution(row, billing):
    probabilities = {"billing": billing, "privacy": 1 - billing}
    selected = max(probabilities, key=probabilities.get)
    row["probabilities"] = {"route": probabilities}
    row["logits"] = [[math.log(probabilities[key]) for key in ("billing", "privacy")]]
    row["systemone"] = {"model": "clef-flash-4bit", "answers": {"route": {
        "type": "choice", "choice": selected, "confidence": round(probabilities[selected], 4),
        "probabilities": {key: round(value, 4) for key, value in probabilities.items()}}},
        "usage": {"input_tokens": 5, "output_tokens": 0}}


class ClefMarginRuleTests(unittest.TestCase):
    def test_probability_drift_without_a_flip_passes(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        set_distribution(candidate[0], .66)
        report = qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertTrue(report["passed"])
        self.assertEqual(report["confident_flips"] + report["near_tie_flips"], [])
        self.assertTrue(any("1e-3" in failure for failure in report["probability_rule_failures"]))

    def test_confident_flip_fails(self):
        cases, labels, stock = fixture(3)
        candidate = deepcopy(stock)
        set_distribution(candidate[1], .3)
        report = qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertFalse(report["passed"])
        self.assertEqual([row[:2] for row in report["confident_flips"]], [["billing-001-en", "route"]])

    def test_near_tie_flip_passes_and_is_recorded(self):
        cases, labels, stock = fixture(3)
        set_distribution(stock[2], .505)
        candidate = deepcopy(stock)
        set_distribution(candidate[2], .495)
        report = qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertTrue(report["passed"])
        self.assertEqual([row[:2] for row in report["near_tie_flips"]], [["billing-002-en", "route"]])

    def test_two_lost_correct_decisions_in_a_suite_fail(self):
        cases, labels, stock = fixture(3)
        for row in stock[:2]:
            set_distribution(row, .505)
        candidate = deepcopy(stock)
        for row in candidate[:2]:
            set_distribution(row, .495)
        report = qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertFalse(report["passed"])
        self.assertEqual(report["suite_correct_loss"], {"local-dev": 2})

    def test_invalid_output_still_raises(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        candidate[0]["logits"] = [[0., 0.]]
        with self.assertRaises(ValueError):
            qualify.compare_margin_aware(cases, labels, stock, candidate)

    def test_accepted_confident_flip_passes_and_is_recorded(self):
        cases, labels, stock = fixture(3)
        candidate = deepcopy(stock)
        set_distribution(candidate[1], .3)
        with patch.dict(qualify.ACCEPTED_FLIPS, {("billing-001-en", "route"): "test"}, clear=True):
            report = qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertTrue(report["passed"])
        self.assertEqual(report["confident_flips"], [])
        self.assertEqual([row[:2] + row[3:] for row in report["accepted_flips"]], [["billing-001-en", "route", "test"]])

    def test_confident_flip_outside_the_accepted_list_still_fails(self):
        cases, labels, stock = fixture(3)
        candidate = deepcopy(stock)
        set_distribution(candidate[1], .3)
        set_distribution(candidate[2], .3)
        with patch.dict(qualify.ACCEPTED_FLIPS, {("billing-001-en", "route"): "test"}, clear=True):
            report = qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertFalse(report["passed"])
        self.assertEqual([row[:2] for row in report["confident_flips"]], [["billing-002-en", "route"]])
        self.assertEqual([row[:2] for row in report["accepted_flips"]], [["billing-001-en", "route"]])



class ClefAtRiskScopeTests(unittest.TestCase):
    def test_at_risk_keeps_only_requests_with_a_low_stock_margin(self):
        cases, labels, stock = fixture(3)
        set_distribution(stock[1], .52)   # margin 4%: at risk
        set_distribution(stock[2], .545)  # margin 9%: not at risk
        picked, picked_labels, picked_stock = qualify.at_risk(cases, labels, stock)
        self.assertEqual([c["id"] for c in picked], ["billing-001-en"])
        self.assertEqual(list(picked_labels), ["billing-001-en"])
        self.assertEqual([r["id"] for r in picked_stock], ["billing-001-en"])

    def test_flip_ratio_guard_trips_when_the_band_moves_by_half_its_margin(self):
        cases, labels, stock = fixture(2)
        set_distribution(stock[0], .53)   # margin 6%, inside the 4-8% band
        candidate = deepcopy(stock)
        set_distribution(candidate[0], .51)   # drift 2% = 0.67 of half the margin
        small = qualify.band_flip_ratio(qualify.compare_margin_aware(cases, labels, stock, candidate))
        set_distribution(candidate[0], .502)  # drift 2.8% = 0.93
        large = qualify.band_flip_ratio(qualify.compare_margin_aware(cases, labels, stock, candidate))
        self.assertLess(small, qualify.FLIP_RATIO_GUARD)
        self.assertGreaterEqual(large, qualify.FLIP_RATIO_GUARD)


def load_for_chip(frontier):
    """Fresh copies of chip, protocol_contract and qualify for one chip, without touching the imported ones."""
    import importlib.util
    package = Path(qualify.__file__).parent
    modules = {}
    with patch.dict("os.environ", {"ENGINETAILOR_CLEF_FRONTIER": frontier}), patch.dict(sys.modules):
        for name in ("chip", "protocol_contract", "qualify"):
            full = "enginetailor.models.clef_flash." + name
            spec = importlib.util.spec_from_file_location(full, package / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
            modules[name] = module
    return modules


M1PRO_FLIPS = {("customer_service_000060", "needs_human"), ("agent_trace_observability_000036", "needs_review")}


class ClefM1ProRuleTests(unittest.TestCase):
    """The M1 Pro lane's rule (frontier A04), unchanged."""

    def setUp(self):
        self.qualify = load_for_chip("m1pro_mlp_frontier")["qualify"]

    def test_both_user_accepted_flips_are_named(self):
        self.assertEqual(self.qualify.CHIP, "m1pro")
        self.assertEqual(set(self.qualify.ACCEPTED_FLIPS), M1PRO_FLIPS)

    def test_every_suite_has_the_one_decision_loss_limit_and_the_guard_is_enforced(self):
        self.assertEqual(self.qualify.SUITE_CORRECT_LOSS_LIMITS, {})
        self.assertEqual(self.qualify.MAX_SUITE_CORRECT_LOSS, 1)
        self.assertIsNone(self.qualify.FLIP_RATIO_GUARD_WAIVER)

    def test_two_lost_typed_test_decisions_fail(self):
        cases, labels, stock = fixture(3)
        for case in cases:
            case["suite"] = "typed-test"
        for row in stock[:2]:
            set_distribution(row, .505)
        candidate = deepcopy(stock)
        for row in candidate[:2]:
            set_distribution(row, .495)
        report = self.qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertFalse(report["passed"])
        self.assertEqual(report["rule"], "no change at stock margin >= 0.02; per-suite correct loss <= 1")


class ClefM4RuleTests(unittest.TestCase):
    """The M4 lane's rule (frontier m4_mlp_frontier): the user's 2026-10-18 decisions."""

    def setUp(self):
        self.qualify = load_for_chip("m4_mlp_frontier")["qualify"]

    def test_user_accepted_flips_are_named(self):
        self.assertEqual(self.qualify.CHIP, "m4")
        self.assertEqual(set(self.qualify.ACCEPTED_FLIPS), {("customer_service_000060", "needs_human"),
                                                            ("agent_trace_observability_000036", "needs_review"),
                                                            ("incidents-04-en", "severity")})

    def test_typed_test_alone_has_the_m4_loss_limit(self):
        self.assertEqual(self.qualify.SUITE_CORRECT_LOSS_LIMITS, {"typed-test": 5})
        self.assertEqual(self.qualify.MAX_SUITE_CORRECT_LOSS, 1)
        self.assertIn("0.933", self.qualify.FLIP_RATIO_GUARD_WAIVER)

    def test_typed_test_may_lose_two_but_another_suite_may_not(self):
        cases, labels, stock = fixture(3)
        for row in stock[:2]:
            set_distribution(row, .505)
        candidate = deepcopy(stock)
        for row in candidate[:2]:
            set_distribution(row, .495)
        report = self.qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertFalse(report["passed"])   # local-dev keeps the one-decision limit
        for case in cases:
            case["suite"] = "typed-test"
        report = self.qualify.compare_margin_aware(cases, labels, stock, candidate)
        self.assertTrue(report["passed"])
        self.assertEqual(report["rule"], "no change at stock margin >= 0.02; per-suite correct loss <= 1, typed-test <= 5")


class ClefChipProtocolTests(unittest.TestCase):
    def test_each_chip_binds_its_own_campaign(self):
        m1pro = load_for_chip("m1pro_mlp_frontier")["protocol_contract"]
        m4 = load_for_chip("m4_mlp_frontier")["protocol_contract"]
        self.assertEqual((m1pro.CHIP, m1pro.CAMPAIGN, m1pro.STOCK_COMMIT),
                         ("m1pro", "clef-flash9b-m1pro-mlx-12h-20261010", "ad8bb2c74018db8e20784148fbfc7883962912ed"))
        self.assertEqual((m4.CHIP, m4.CAMPAIGN, m4.STOCK_COMMIT),
                         ("m4", "clef-flash9b-m4-ane-20261018", "fe66a747e3a3f4e654126dc303318db69db56e7d"))
        self.assertEqual(m1pro.TARGET_PATH, m4.TARGET_PATH)
        self.assertTrue(all(path.startswith(("campaigns/clef-flash9b-m1pro-mlx-12h-20261010/", "targets/"))
                            for path in m1pro.BINDINGS))
        m4_campaign = [path for path in m4.BINDINGS if path.startswith("campaigns/clef-flash9b-m4-ane-20261018/")]
        self.assertEqual(len(m4_campaign), 10)
        self.assertEqual(hashlib.sha256(json.dumps(m4.BINDINGS, sort_keys=True).encode()).hexdigest(),
                         "65831679b5881c3b00e04372e4b535b0a77136723a636e28daa2d97f9dbec54e")

    def test_data_root_override_applies_to_either_chip(self):
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"ENGINETAILOR_CLEF_DATA_ROOT": td}):
            for frontier in ("m1pro_mlp_frontier", "m4_mlp_frontier"):
                self.assertEqual(load_for_chip(frontier)["protocol_contract"].DATA_ROOT, Path(td).resolve())


class ClefChipSelectionTests(unittest.TestCase):
    def setUp(self):
        from enginetailor.models.clef_flash import chip
        self.chip = chip
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.dict("os.environ"))
        import os
        os.environ.pop(chip.OVERRIDE, None)

    def fake_mlx(self, device_name):
        mlx = types.ModuleType("mlx")
        mlx.__path__ = []
        mx = types.ModuleType("mlx.core")
        mx.device_info = lambda: {"device_name": device_name, "memory_size": 17179869184}
        mlx.core = mx
        return {"mlx": mlx, "mlx.core": mx}

    def test_mlx_device_name_selects_the_frontier(self):
        for device, frontier in (("Apple M1 Pro", "m1pro_mlp_frontier"), ("Apple M4", "m4_mlp_frontier")):
            with patch.dict(sys.modules, self.fake_mlx(device)):
                self.assertEqual(self.chip.frontier(), frontier)

    def test_other_chips_raise_naming_both_qualified_chips(self):
        for device in ("Apple M2", "Apple M4 Pro", "Apple M1"):
            with patch.dict(sys.modules, self.fake_mlx(device)), self.assertRaises(ValueError) as error:
                self.chip.frontier()
            self.assertIn(repr(device), str(error.exception))
            self.assertIn("Apple M1 Pro (m1pro_mlp_frontier)", str(error.exception))
            self.assertIn("Apple M4 (m4_mlp_frontier)", str(error.exception))

    def test_override_selects_frontier_protocol_and_rule_together(self):
        import os
        for frontier, key in (("m1pro_mlp_frontier", "m1pro"), ("m4_mlp_frontier", "m4")):
            os.environ[self.chip.OVERRIDE] = frontier
            with patch.dict(sys.modules, self.fake_mlx("Apple M2")):
                self.assertEqual(self.chip.frontier(), frontier)
            self.assertEqual(self.chip.key(), key)
        os.environ[self.chip.OVERRIDE] = "c14"
        with self.assertRaises(ValueError):
            self.chip.frontier()

    def test_protocol_key_follows_the_cpu_brand_and_defaults_to_m1pro(self):
        for brand, key in (("Apple M1 Pro\n", "m1pro"), ("Apple M4\n", "m4"), ("Apple M2\n", "m1pro"),
                           ("Intel(R) Xeon(R)\n", "m1pro")):
            with patch.object(self.chip.subprocess, "check_output", return_value=brand):
                self.assertEqual(self.chip.key(), key)
        with patch.object(self.chip.subprocess, "check_output", side_effect=OSError):
            self.assertEqual(self.chip.key(), "m1pro")

    def test_engine_load_installs_the_chip_frontier_with_its_guard(self):
        import enginetailor.models.clef_flash as lane
        from enginetailor.models.clef_flash import engine
        for name in ("ane", "m1pro_mlp_frontier", "m4_mlp_frontier"):   # `from . import x` reads the package attribute first
            if hasattr(lane, name):
                self.patches.enter_context(patch.object(lane, name, None))
                delattr(lane, name)
        shipped = types.SimpleNamespace(_ANE_INT8=5632, _ANE_FP16=1248)
        self.assertEqual(engine.PERSISTENT_SLACK["m1pro_mlp_frontier"](shipped), 64 << 20)
        self.assertEqual(engine.PERSISTENT_SLACK["m4_mlp_frontier"](shipped),
                         32 * (2 * 5408 * 4096 * 2 + 5408 * (512 * 4 + 2 * 64 * 2)) + (64 << 20))
        # The bound tracks the frontier's own split rather than a literal: the 78.125% share
        # shrinks it and the GPU-only rollback grows it, so moving the split cannot leave the
        # guard bounding nothing.
        extended = types.SimpleNamespace(_ANE_INT8=8352, _ANE_FP16=1248)
        gpu_only = types.SimpleNamespace(_ANE_INT8=0, _ANE_FP16=0)
        self.assertLess(engine.PERSISTENT_SLACK["m4_mlp_frontier"](extended),
                        engine.PERSISTENT_SLACK["m4_mlp_frontier"](shipped))
        self.assertGreater(engine.PERSISTENT_SLACK["m4_mlp_frontier"](gpu_only),
                           engine.PERSISTENT_SLACK["m4_mlp_frontier"](shipped))
        # The M4 also installs its vision frontier; the M1 Pro has none and keeps the stock tower.
        for device, installed, label in (("Apple M1 Pro", ["m1pro_mlp_frontier"], "CLEF M1PRO_MLP_FRONTIER STACK SELECTED"),
                                         ("Apple M4", ["m4_mlp_frontier", "m4_vision_frontier"], "CLEF M4_MLP_FRONTIER STACK SELECTED")):
            modules, created, output = self.fake_runtime(device, grown=0)
            with patch.dict(sys.modules, modules), patch.object(engine, "load_stock", self.fake_stock), \
                    redirect_stdout(output):
                engine.load("snapshot")
            self.assertEqual(created, installed)
            self.assertIn(label, output.getvalue())
        # Each frontier's own install check: m4_mlp_frontier's slack would let A04 keep 3 GB.
        modules, created, output = self.fake_runtime(
            "Apple M1 Pro", grown=engine.PERSISTENT_SLACK["m1pro_mlp_frontier"](shipped) + 1)
        with patch.dict(sys.modules, modules), patch.object(engine, "load_stock", self.fake_stock), \
                redirect_stdout(output), self.assertRaisesRegex(ValueError, "Clef M1PRO_MLP_FRONTIER install"):
            engine.load("snapshot")
        modules, created, output = self.fake_runtime("Apple M2", grown=0)
        with patch.dict(sys.modules, modules), patch.object(engine, "load_stock", self.fake_stock), \
                self.assertRaisesRegex(ValueError, "no qualified frontier"):
            engine.load("snapshot")
        self.assertEqual(created, [])

    def test_the_vision_frontier_is_installed_only_where_it_was_measured(self):
        """m4_vision_frontier's owner evidence is the M4 (2026-10-18). The M1 Pro has no such run.

        An absent measurement is an absent frontier. Shipping it on the M1 Pro because the module
        imports cleanly would claim a qualification nobody ran.
        """
        from enginetailor.models.clef_flash import engine
        self.assertEqual(engine.VISION_FRONTIERS, {"m4_mlp_frontier": "m4_vision_frontier"})
        self.assertNotIn("m1pro_mlp_frontier", engine.VISION_FRONTIERS)

    def test_the_m1_pro_keeps_the_stock_tower_untouched(self):
        import enginetailor.models.clef_flash as lane
        from enginetailor.models.clef_flash import engine
        self.unload(lane)
        modules, created, output = self.fake_runtime("Apple M1 Pro", grown=0)
        model, _ = self.fake_stock("snapshot")
        tower = model.backbone.vision_tower
        with patch.dict(sys.modules, modules), patch.object(engine, "load_stock", lambda s: (model, {})), \
                redirect_stdout(output):
            engine.load("snapshot")
        self.assertEqual(created, ["m1pro_mlp_frontier"])
        self.assertIs(model.backbone.vision_tower, tower)       # still the stock tower object
        self.assertNotIn("VISION TOWER SELECTED", output.getvalue())

    def test_a_vision_install_that_copies_the_towers_weights_is_refused(self):
        """The decoder install's rule, applied to the tower: rebind the forward, never the weights.

        A copied tower is a different model, and it would pass every downstream check by being
        self-consistent -- the same reason the decoder guard exists.
        """
        import enginetailor.models.clef_flash as lane
        from enginetailor.models.clef_flash import engine
        self.unload(lane)
        modules, created, output = self.fake_runtime("Apple M4", grown=0)
        model, _ = self.fake_stock("snapshot")
        weights = model.backbone.vision_tower.parameters()
        def copying_create(tower):
            created.append("m4_vision_frontier")
            weights["w"] = object()     # a copy: same keys, new identities
            return types.SimpleNamespace(tower=tower)
        modules["enginetailor.models.clef_flash.m4_vision_frontier"].create = copying_create
        with patch.dict(sys.modules, modules), patch.object(engine, "load_stock", lambda s: (model, {})), \
                redirect_stdout(output), self.assertRaisesRegex(ValueError, "m4_vision_frontier install changed"):
            engine.load("snapshot")

    def unload(self, lane):
        """`from . import x` reads the package attribute first, so drop any real submodule."""
        for name in ("ane", "m1pro_mlp_frontier", "m4_mlp_frontier", "m4_vision_frontier"):
            if hasattr(lane, name):
                self.patches.enter_context(patch.object(lane, name, None))
                delattr(lane, name)

    @staticmethod
    def fake_stock(snapshot):
        layers = [types.SimpleNamespace(is_linear=i % 4 != 3, linear_attn=object()) for i in range(32)]
        # The tower carries stable parameters so the install's id-set check compares something real:
        # a fresh object per call would differ from itself, and an empty tree would never differ.
        weights = {"w": object()}
        tower = types.SimpleNamespace(blocks=[object()] * 27, parameters=lambda: weights)
        model = types.SimpleNamespace(_text_model=types.SimpleNamespace(layers=layers),
                                      backbone=types.SimpleNamespace(parameters=lambda: {}, vision_tower=tower))
        return model, {"model": "CPU fixture"}

    def fake_runtime(self, device, grown):
        modules = self.fake_mlx(device)
        mx = modules["mlx.core"]
        memory = iter((0, grown))
        mx.set_cache_limit = lambda limit: 0
        mx.synchronize = lambda: None
        mx.get_active_memory = lambda: next(memory)
        utils = types.ModuleType("mlx.utils")
        # Flatten a dict for real: the vision install's parameter-identity check reads this, and a
        # stub that always returns [] would make that check pass no matter what the frontier did.
        utils.tree_flatten = lambda tree: list(tree.items()) if isinstance(tree, dict) else []
        nn = types.ModuleType("mlx.nn")
        nn.Module = type("Module", (), {"__init__": lambda self: None})
        created = []
        package = "enginetailor.models.clef_flash"
        ane = types.ModuleType(package + ".ane")
        ane.seal = lambda: None
        ane.COUNTS = {"programs": 32, "compiles": 0, "cache_hits": 32, "weight_bytes": 0}
        modules.update({"mlx.utils": utils, "mlx.nn": nn, package + ".ane": ane})
        for name in ("m1pro_mlp_frontier", "m4_mlp_frontier"):
            frontier = types.ModuleType(package + "." + name)
            frontier.create = lambda stack, name=name: created.append(name)
            # m4_mlp_frontier's persistent-memory bound is derived from its own split, so the fake
            # frontier has to carry one for the guard to be computable at all.
            frontier._ANE_INT8, frontier._ANE_FP16 = 5632, 1248
            modules[frontier.__name__] = frontier
        vision = types.ModuleType(package + ".m4_vision_frontier")
        vision.create = lambda tower: created.append("m4_vision_frontier") or types.SimpleNamespace(tower=tower)
        modules[vision.__name__] = vision
        return modules, created, io.StringIO()


class ClefVisionTowerTests(unittest.TestCase):
    """m4_vision_frontier's whole bet is bit-exactness: it drops the pad from head dim 80 back to the native 72.

    `vision-set-level-1.25x-v1` admits only a candidate bit-exact to stock or strictly more accurate,
    so "close enough" is a rejection, not a pass. This test is the only thing that proves it in-repo.
    It needs Metal, and a skip is not evidence -- see runs/clef-m4_vision_frontier-main-20261116/RESULT.md for the
    M4 run this change was accepted on.
    """

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this host")
    @pytest.mark.device
    def test_m4_vision_frontier_matches_the_stock_tower_bit_for_bit_and_keeps_its_weights(self):
        import mlx.core as mx
        if not mx.metal.is_available():
            self.skipTest("m4_vision_frontier's rope and SDPA kernels need Metal")
        from mlx.utils import tree_flatten
        from mlx_vlm.models.qwen3_5.config import VisionConfig
        from mlx_vlm.models.qwen3_5.vision import VisionModel
        from enginetailor.models.clef_flash import m4_vision_frontier
        # The model's head dim (72) and layout, scaled down: two blocks, two images in one call (cu_seqlens).
        config = VisionConfig(depth=2, hidden_size=144, intermediate_size=64, out_hidden_size=32, num_heads=2,
                              patch_size=16, spatial_patch_size=16, temporal_patch_size=2, spatial_merge_size=2,
                              num_position_embeddings=64)
        mx.random.seed(0)
        tower = VisionModel(config)
        tower.set_dtype(mx.bfloat16)
        grid = mx.array([[1, 4, 4], [1, 4, 6]])
        pixels = (mx.random.normal((40, 3 * 2 * 16 * 16)) * 0.5).astype(mx.bfloat16)
        stock = tower(pixels, grid)[0]
        mx.eval(stock)
        weights = {id(v) for _, v in tree_flatten(tower.parameters())}
        module = m4_vision_frontier.create(tower)
        out, extra = module(pixels, grid)
        self.assertTrue(mx.array_equal(out, stock).item())
        self.assertEqual((out.dtype, extra), (mx.bfloat16, []))
        self.assertIs(module.patch_embed, tower.patch_embed)   # Model.get_input_embeddings reads its dtype
        self.assertEqual({id(v) for _, v in tree_flatten(tower.parameters())}, weights)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this host")
class ClefDownChunkWidthTests(unittest.TestCase):
    """The down projection's conv chunk width is a speed trap, not a correctness one.

    A 4096-wide chunk runs 2.1-2.4x slower on the Neural Engine at every layer and every
    sequence length (#299), while computing the right answer, so no census and no byte
    guard can catch it. These tests stand in for the check that cannot be made at runtime.

    The chunking helper lives in ``m4_mlp_frontier``, which imports MLX at module load, so the
    guard is on the class: MLX cannot be installed on the ubuntu CI runner.
    """

    @staticmethod
    def chunks(n):
        from enginetailor.models.clef_flash.m4_mlp_frontier import _down_chunks
        return _down_chunks(n)

    def test_the_extension_share_splits_three_ways_and_covers_every_neuron(self):
        self.assertEqual(self.chunks(8352), [(0, 2784), (2784, 2784), (5568, 2784)])

    def test_the_collapsing_width_is_refused_rather_than_shipped_silently(self):
        # 8192 is the value #298 picked for being a multiple of the 4096 split, which is
        # exactly what makes it pathological. It must not be reachable without an error.
        with self.assertRaisesRegex(ValueError, "2.1-2.4x slow"):
            self.chunks(8192)
        for n in (4096, 12288):
            with self.assertRaisesRegex(ValueError, "2.1-2.4x slow"):
                self.chunks(n)

    def test_neighbouring_widths_are_allowed(self):
        for n, expected in ((5632, 2816), (7168, 3584), (8448, 2816)):
            self.assertEqual({width for _, width in self.chunks(n)}, {expected})

    def test_an_uneven_share_is_refused_rather_than_dropping_neurons(self):
        with self.assertRaisesRegex(ValueError, "does not split evenly"):
            self.chunks(8353)

    def test_every_chunk_is_contiguous_and_the_set_covers_the_share(self):
        for n in (5632, 7168, 8352, 8448):
            chunks = self.chunks(n)
            self.assertEqual(sum(width for _, width in chunks), n)
            self.assertEqual([start for start, _ in chunks],
                             [sum(w for _, w in chunks[:i]) for i in range(len(chunks))])

    def test_the_gpu_only_share_builds_no_down_chunks(self):
        with self.assertRaisesRegex(ValueError, "GPU-only"):
            self.chunks(0)

    def test_the_default_split_stays_the_shipped_56_percent_and_safe(self):
        from enginetailor.models.clef_flash import m4_mlp_frontier
        # #601's owner review kept #599's 7168/1248 share opt-in; the default is
        # still the shipped 5632/1248 split, itself a safe chunking.
        self.assertEqual((m4_mlp_frontier._ANE_INT8, m4_mlp_frontier._ANE_FP16), (5632, 1248))
        self.assertEqual((m4_mlp_frontier._ANE_INT8 + m4_mlp_frontier._ANE_FP16) / 12288, 6880 / 12288)
        self.assertEqual({w for _, w in self.chunks(m4_mlp_frontier._ANE_INT8)}, {2816})


class ClefAneShareEnvTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this host")
    def test_share_env_vars_parse_and_validate(self):
        import importlib
        import os
        from enginetailor.models.clef_flash import m4_mlp_frontier

        def reloaded(env):
            saved = {k: os.environ.get(k) for k in ("CLEF_ANE_INT8", "CLEF_ANE_FP16", "CLEF_ANE")}
            os.environ.update(env)
            for key in saved:
                if env.get(key) is None:
                    os.environ.pop(key, None)
            try:
                module = importlib.reload(m4_mlp_frontier)
                return module._ANE_INT8, module._ANE_FP16
            finally:
                for key, value in saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                importlib.reload(m4_mlp_frontier)

        self.assertEqual(reloaded({"CLEF_ANE_INT8": "8352"}), (8352, 1248))
        self.assertEqual(reloaded({"CLEF_ANE_INT8": "7168"}), (7168, 1248))
        self.assertEqual(reloaded({"CLEF_ANE_INT8": "5632"}), (5632, 1248))
        self.assertEqual(reloaded({"CLEF_ANE": "off"}), (0, 0))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            reloaded({"CLEF_ANE": "off", "CLEF_ANE_INT8": "8352"})
        with self.assertRaisesRegex(ValueError, "all-or-nothing"):
            reloaded({"CLEF_ANE_INT8": "0"})
        with self.assertRaisesRegex(ValueError, "integer neuron count"):
            reloaded({"CLEF_ANE_INT8": "seventy-eight"})
        with self.assertRaisesRegex(ValueError, "exceeds the 12288"):
            reloaded({"CLEF_ANE_INT8": "12288"})



class ClefImageRequestTests(unittest.TestCase):
    @staticmethod
    def stub_processor(grid=(1, 4, 4)):
        import numpy as np
        tokenizer = lambda text, add_special_tokens=False: types.SimpleNamespace(input_ids=[ord(ch) % 997 for ch in text])
        def image_processor(images, **kwargs):
            return {"pixel_values": np.zeros((len(images) * grid[0] * grid[1] * grid[2], 4), np.float32),
                    "image_grid_thw": np.array([grid] * len(images))}
        image_processor.merge_size = 2
        return types.SimpleNamespace(tokenizer=tokenizer, image_processor=image_processor)

    def record(self, **extra):
        return {"state": {}, "questions": {"answer": {"type": "choice", "instructions": "Which?", "criteria": {"A": "one", "B": "two"}}}, **extra}

    def test_image_records_validate_and_text_records_are_unchanged(self):
        from enginetailor.models.clef_flash.contract import validate_record
        validate_record(self.record())
        validate_record(self.record(images=["/tmp/receipt.png"]))
        validate_record(self.record(images=["data:image/png;base64,iVBORw0KGgo="]))
        for bad in ([], ["relative.png"], ["data:text/plain;base64,aGk="], [1], ["/a.png"] * 5):
            with self.assertRaises(ValueError):
                validate_record(self.record(images=bad))
        with self.assertRaises(ValueError):
            validate_record(self.record(videos=[[0]]))

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this host")
    def test_image_tokens_count_against_the_input_limit(self):
        from PIL import Image
        from enginetailor.models.clef_flash import reference
        processor = self.stub_processor()
        record = self.record(images=[Image.new("RGB", (64, 64))])
        enc = reference.encode_record(processor.tokenizer, record, processor=processor, max_length=4096, truncate=False)
        text = reference.encode_record(processor.tokenizer, self.record(), max_length=4096, truncate=False)
        self.assertGreater(len(enc.input_ids), len(text.input_ids) + 4)   # a 4x4 grid merges to 4 image tokens
        big = self.stub_processor(grid=(1, 140, 140))   # 4900 image tokens
        with self.assertRaises(reference.ContextTooLong):
            reference.encode_record(big.tokenizer, record, processor=big, max_length=4096, truncate=False)

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this host")
    @pytest.mark.device
    def test_prediction_opens_images_and_keeps_pixels_out_of_the_output(self):
        import base64, io
        import mlx.core as mx
        from PIL import Image
        from enginetailor.models.clef_flash import prediction, reference
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        seen = {}

        class Model:
            def logits(self, record, **kwargs):
                seen["images"] = record.get("images")
                media = {"pixel_values": mx.zeros((4, 4)), "image_grid_thw": mx.array([[1, 2, 2]])} if record.get("images") else None
                question = reference.EncodedQuestion("answer", 1, (1, 2), ((2, 3), (3, 4)), ("A", "B"))
                return reference.EncodedRecord((1, 2, 3, 4, 5), (question,), media), [mx.array([1.0, 0.0])]

        text = prediction.predict(Model(), self.record())
        self.assertNotIn("media", text)
        self.assertIsNone(text["encoded"]["media"])
        image = prediction.predict(Model(), self.record(images=[url]))
        self.assertEqual(type(seen["images"][0]).__module__.split(".")[0], "PIL")
        self.assertIsNone(image["encoded"]["media"])
        self.assertEqual(image["media"], {"images": 1, "image_grid_thw": [[1, 2, 2]], "image_tokens": 1})
        json.dumps(image, allow_nan=False)

    def test_vision_corpus_refuses_changed_bytes(self):
        from enginetailor.models.clef_flash import vision_corpus
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "img").mkdir()
            (root / "img" / "a.png").write_bytes(b"image")
            row = {"id": "set:1", "benchmark": "B", "state": {}, "questions": self.record()["questions"], "images": ["img/a.png"],
                   "expected": {"answer": "A"}, "_evaluation": {"payload_sha256": "p"}}
            (root / "requests.jsonl").write_text(json.dumps(row) + "\n")
            pins = {"rows": [{"id": "set:1", "image_sha256": [hashlib.sha256(b"image").hexdigest()], "payload_sha256": "p", "expected": "A"}],
                    "requests_sha256": hashlib.sha256((root / "requests.jsonl").read_bytes()).hexdigest(), "stock_outputs_sha256": None}
            with patch.object(vision_corpus, "manifest", return_value=pins):
                cases, labels = vision_corpus.requests(root)
                self.assertEqual(cases[0]["record"]["images"], [str((root / "img" / "a.png").resolve())])
                self.assertEqual(labels["set:1"]["gold"], {"answer": "A"})
                with self.assertRaises(ValueError):   # not frozen yet
                    vision_corpus.load_vision_experiment(root)
                (root / "img" / "a.png").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    vision_corpus.requests(root)

    def test_frozen_original_is_selected_by_chip_not_directory(self):
        from enginetailor.models.clef_flash import vision_corpus
        pins = {"stock_outputs_sha256": {"m1pro": "a" * 64, "m4": "b" * 64}}
        for chip, expected in (("m1pro", "a" * 64), ("m4", "b" * 64)):
            with patch.object(vision_corpus, "CHIP", chip):
                self.assertEqual(vision_corpus.stock_output_pin(pins), expected)
                self.assertIsNone(vision_corpus.stock_output_pin({"stock_outputs_sha256": {}}))
                self.assertIsNone(vision_corpus.stock_output_pin({"stock_outputs_sha256": "a" * 64}))

    def test_image_guard_is_enforced_even_when_m4_text_guard_is_waived(self):
        cases, labels, stock = fixture(9)
        probe_ids = [0, 8, 8, 0] + [8] * 8
        for frontier, scope, expected in (("m1pro_mlp_frontier", "at-risk", False),
                                         ("m4_mlp_frontier", "at-risk", True),
                                         ("m4_mlp_frontier", "images-at-risk", False)):
            judge = load_for_chip(frontier)["qualify"]
            with self.subTest(frontier=frontier, scope=scope), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "runtime.json").write_text(json.dumps({"source_commit": "a" * 40}))
                (root / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in stock))
                (root / "probes.json").write_text(json.dumps({"overlimit_refused": True,
                    "rows": [dict(stock[i], active=100) for i in probe_ids]}))
                with patch.object(judge, "band_flip_ratio", return_value=1.0), redirect_stdout(io.StringIO()):
                    self.assertEqual(judge.judge(root, cases, labels, stock, "a" * 40,
                                                 scope=scope, corpus=(cases, labels, stock)), expected)
                receipt = json.loads((root / "qualification.json").read_text())
                self.assertEqual(receipt["full_corpus_required"], not expected)

    def test_image_judge_and_corpus_cannot_be_changed_by_candidates(self):
        from orchestrate.change_policy import is_whole_file_protected
        for name in ("qualify.py", "vision_corpus.py", "vision_manifest.json"):
            self.assertTrue(is_whole_file_protected("enginetailor/models/clef_flash/" + name))

class ClefEngineGDNDispatchTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this host")
    @pytest.mark.device
    def test_eval_prefill_uses_the_fast_mixer_and_other_calls_use_stock(self):
        import mlx.core as mx
        import mlx.nn as nn
        from enginetailor.models.clef_flash.engine import prefill_or_stock_gdn_type
        calls = []

        class Mixer(nn.Module):
            def __init__(self, name):
                super().__init__()
                self.name = name

            def __call__(self, x, mask=None, cache=None):
                calls.append(self.name)
                return x

        stock = Mixer("stock")
        stock.eval()
        gdn = prefill_or_stock_gdn_type()(Mixer("fast"), stock)   # a new wrapper starts in training mode
        x = mx.zeros((1, 8, 4), dtype=mx.bfloat16)
        with patch.object(mx, "default_device", return_value=mx.gpu):
            gdn(x)
            gdn(x, cache=object())
            gdn(x[:, :1])
            stock.train()
            gdn(x)
        self.assertEqual(calls, ["fast", "stock", "stock", "stock"])
        stock.eval()
        with patch.object(mx, "default_device", return_value=mx.cpu):
            gdn(x)
        self.assertEqual(calls[-1], "stock")


class ClefComparatorTests(unittest.TestCase):
    def test_equal_outputs_pass(self):
        cases, labels, stock = fixture()
        result = review.compare(cases, labels, stock, deepcopy(stock))
        self.assertTrue(result["passed"])
        self.assertEqual(result["decisions"], 1)

    def test_raw_probabilities_must_come_from_reported_logits(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        candidate[0]["logits"] = [[0., 0.]]
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, candidate)

    def test_encoded_token_types_are_exact(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        candidate[0]["encoded"]["input_ids"][0] = 10.0
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, candidate)

    def test_encoded_question_type_is_not_boolean(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        candidate[0]["encoded"]["questions"][0]["question_type"] = True
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, candidate)

    def test_invalid_original_span_cannot_validate_itself(self):
        cases, labels, stock = fixture()
        stock[0]["encoded"]["questions"][0]["question_span"] = [4, 100]
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, deepcopy(stock))

    def test_empty_original_option_span_is_rejected(self):
        cases, labels, stock = fixture()
        stock[0]["encoded"]["questions"][0]["option_spans"][0] = [2, 2]
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, deepcopy(stock))

    def test_logit_shape_change_is_rejected(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        candidate[0]["logits"][0].append(0.)
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, candidate)

    def test_missing_id_is_rejected(self):
        cases, labels, stock = fixture(2)
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, stock[:1])

    def test_error_row_is_not_removed_from_coverage(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        candidate[0]["status"] = "error"
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, candidate)

    def test_probability_corruption_is_rejected(self):
        cases, labels, stock = fixture()
        for bad in (float("nan"), True, -.1, 1.1):
            candidate = deepcopy(stock)
            candidate[0]["probabilities"]["route"]["billing"] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                review.compare(cases, labels, stock, candidate)

    def test_mean_error_bar_is_independent_of_maximum_bar(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        set_distribution(candidate[0], .7005)
        result = review.compare(cases, labels, stock, candidate)
        self.assertFalse(result["passed"])
        self.assertLess(result["max_abs"], 1e-3)
        self.assertTrue(any("mean absolute" in reason for reason in result["failures"]))

    def test_overall_fidelity_99_percent_boundary(self):
        cases, labels, stock = fixture(100, teacher=True)
        candidate = deepcopy(stock)
        set_distribution(candidate[0], .49999)
        self.assertTrue(review.compare(cases, labels, stock, candidate)["passed"])
        set_distribution(candidate[1], .49999)
        result = review.compare(cases, labels, stock, candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any("overall" in reason for reason in result["failures"]))

    def test_language_loss_cannot_hide_in_overall_99_percent(self):
        cases, labels, stock = fixture(200, teacher=True)
        for i, case in enumerate(cases):
            labels[case["id"]]["language"] = "zh" if i < 50 else "en"
        candidate = deepcopy(stock)
        for i in (0, 1):
            set_distribution(candidate[i], .49999)
        result = review.compare(cases, labels, stock, candidate)
        self.assertEqual(result["fidelity_groups"]["overall"], {"count": 200, "agree": 198})
        self.assertFalse(result["passed"])
        self.assertTrue(any("language/zh" in reason for reason in result["failures"]))

    def test_category_loss_cannot_be_offset_elsewhere(self):
        cases, labels, stock = fixture(200, teacher=True)
        for i, case in enumerate(cases):
            labels[case["id"]]["category"] = "refunds" if i < 100 else "privacy"
        for i in (0, 100):
            labels[cases[i]["id"]]["gold"]["route"] = {"probabilities": {"billing": .7, "privacy": .3}}
        set_distribution(stock[100], .49999)
        candidate = deepcopy(stock)
        set_distribution(candidate[0], .49999)
        set_distribution(candidate[100], .50001)
        result = review.compare(cases, labels, stock, candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any("refunds" in reason for reason in result["failures"]))

    def test_individual_rule_loss_cannot_be_offset_in_same_group(self):
        cases, labels, stock = fixture(200, teacher=True)
        for i in (0, 1):
            labels[cases[i]["id"]]["gold"]["route"] = "billing"
        set_distribution(stock[1], .49999)
        candidate = deepcopy(stock)
        set_distribution(candidate[0], .49999)
        set_distribution(candidate[1], .50001)
        result = review.compare(cases, labels, stock, candidate)
        self.assertFalse(result["passed"])
        self.assertEqual(result["rule_regressions"], [[cases[0]["id"], "route"]])
        self.assertTrue(all(group["stock_correct"] == group["candidate_correct"]
                            for group in result["quality_groups"]))

    def test_type_loss_cannot_hide_in_overall_99_percent(self):
        cases, labels, stock = fixture(200, teacher=True)
        for case, row in zip(cases[50:], stock[50:]):
            case["record"]["questions"]["route"] = {"type": "noul"}
            labels[case["id"]]["gold"]["route"] = {"probabilities": {"true": .5, "false": .5}}
            enc = row["encoded"]["questions"][0]
            enc["question_type"], enc["option_ids"] = 0, ["true", "false"]
            row["probabilities"] = {"route": {"true": .49999, "false": .50001}}
            row["logits"] = [[math.log(.49999), math.log(.50001)]]
            row["systemone"]["answers"] = {"route": {"type": "noul", "noul": .5}}
        candidate = deepcopy(stock)
        for i in (0, 1):
            set_distribution(candidate[i], .49999)
        result = review.compare(cases, labels, stock, candidate)
        self.assertEqual(result["fidelity_groups"]["overall"], {"count": 200, "agree": 198})
        self.assertFalse(result["passed"])
        self.assertTrue(any("type/choice" in reason for reason in result["failures"]))

    def test_actual_style_swap_reaches_probability_fidelity_check(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        set_distribution(candidate[0], .3)
        result = review.compare(cases, labels, stock, candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any(reason.startswith("probability:") for reason in result["failures"]))
        self.assertEqual(result["high_margin_disagreements"], [[cases[0]["id"], "route"]])

    def test_scorer_ties_keep_schema_order(self):
        choice = {"type": "choice", "criteria": {"z-first": "First", "a-second": "Second"}}
        self.assertEqual(review.top_label(choice, {"a-second": .5, "z-first": .5}), "z-first")
        self.assertEqual(review.top_label({"type": "noul"}, {"true": .5, "false": .5}), "false")
        self.assertEqual(review.correctness({"probabilities": {"z-first": .5, "a-second": .5},
                                           "label": "a-second"}, choice,
                                          {"z-first": .6, "a-second": .4})[0], 1)

    def test_serialized_answers_are_checked(self):
        cases, labels, stock = fixture()
        candidate = deepcopy(stock)
        candidate[0]["systemone"]["answers"]["route"]["choice"] = "privacy"
        with self.assertRaises(ValueError):
            review.compare(cases, labels, stock, candidate)


class ClefReviewBindingTests(unittest.TestCase):
    def check_review(self, mutation=None):
        cases, _, rows = fixture()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            pairs = path / "pairs.json"
            pairs.write_text(json.dumps({"original": rows, "candidate": rows}))
            candidate_hash = review.semantic_hash(rows)
            payload = {"schema": "enginetailor.clef_review.v1", "candidate_commit": "a" * 40,
                       "pairs_sha256": review.sha256(pairs), "semantic_output_sha256": candidate_hash,
                       "original_manifest_sha256": "b" * 64,
                       "reviewer": "gpt-6-astra/xhigh CPU test fixture",
                       "method": "Read the full paired decisions and probability vectors.",
                       "cases": [{"id": cases[0]["id"], "verdict": "equivalent",
                                  "reason": "The complete original and candidate decision vectors are identical."}],
                       "category_quality_verdict": "no_substantive_regression",
                       "category_quality_reason": "All category decisions and full probability vectors are identical."}
            if mutation:
                mutation(payload)
            out = path / "review.json"
            out.write_text(json.dumps(payload))
            return review.validate_review(out, candidate_commit="a" * 40, pairs_path=pairs,
                                          candidate_hash=candidate_hash, original_hash="b" * 64, cases=cases)

    def test_bound_complete_review_passes(self):
        self.check_review()

    def test_stale_candidate_commit_rejected(self):
        with self.assertRaises(ValueError):
            self.check_review(lambda p: p.update(candidate_commit="c" * 40))

    def test_stale_full_pair_hash_rejected(self):
        with self.assertRaises(ValueError):
            self.check_review(lambda p: p.update(pairs_sha256="c" * 64))

    def test_stale_semantic_output_hash_rejected(self):
        with self.assertRaises(ValueError):
            self.check_review(lambda p: p.update(semantic_output_sha256="c" * 64))

    def test_uncertain_review_rejected(self):
        with self.assertRaises(ValueError):
            self.check_review(lambda p: p["cases"][0].update(verdict="uncertain"))

    def test_missing_case_review_rejected(self):
        with self.assertRaises(ValueError):
            self.check_review(lambda p: p.update(cases=[]))

    def test_non_string_category_reason_rejected(self):
        with self.assertRaises(ValueError):
            self.check_review(lambda p: p.update(category_quality_reason=True))

    def test_one_character_review_method_rejected(self):
        with self.assertRaises(ValueError):
            self.check_review(lambda p: p.update(method="x"))


class ClefGateLifecycleTests(unittest.TestCase):
    """Run the real CPU controller with isolated collection and timing mocked."""

    def setUp(self):
        from enginetailor.models.clef_flash import gate
        self.gate = gate
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.evidence = self.root / "runs/clef-gate"
        self.commit, self.baseline, self.original_hash = "a" * 40, "b" * 40, "c" * 64
        (self.root / ".task-base").write_text(self.baseline)
        self.cases, self.labels, self.stock = fixture(9)
        self.live = deepcopy(self.stock)
        self.probe_ids = [0, 8, 8, 0] + [8] * 8
        self.identity = {"model": "mlx-community/clef-flash-4bit", "revision": "fixture-revision",
                         "files": {"weights": {"sha256": "f" * 64}}, "backbone_weight_keys": ["backbone"],
                         "head_weight_keys": ["head"], "versions": {"mlx": "fixture-version"},
                         "backend": "vlm", "head_dtype": "bfloat16", "reference_sha256": "d" * 64,
                         "callables": {"model": "enginetailor.models.clef_flash.reference.ClefMLX"}}
        self.runtime_identity = deepcopy(self.identity)
        external = self.root / "data"
        identity_path = external / gate.CAMPAIGN_PATH / "original/identity.json"
        identity_path.parent.mkdir(parents=True)
        identity_path.write_text(json.dumps(self.identity))
        self.bindings = {gate.CAMPAIGN_PATH + "/original/manifest.json": self.original_hash,
                         gate.CAMPAIGN_PATH + "/bootstrap/environment.json": "e" * 64,
                         gate.CAMPAIGN_PATH + "/bootstrap/timing-suite.json": "f" * 64,
                         gate.TARGET_PATH + "/evaluation/MANIFEST.json": "d" * 64}
        self.evidence_bindings = {"environment_sha256": "e" * 64, "inputs_manifest_sha256": "d" * 64,
                                  "timing_suite_sha256": "f" * 64,
                                  "protocol_sha256": hashlib.sha256(review.canonical(self.bindings)).hexdigest()}
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        for name, value in (("ROOT", self.root), ("EVIDENCE", self.evidence),
                            ("BINDINGS", self.bindings)):
            self.patches.enter_context(patch.object(gate, name, value))
        self.patches.enter_context(patch("orchestrate.task_contract.verify_compiled_contract", return_value={
            "policy": {"change_class": "candidate", "integration_policy": "automated"},
            "request_protocol": {"validation_scope": "final_best", "validation_protocol_version": 2,
                                 "best_candidate_commit": self.commit}}))
        self.patches.enter_context(patch.object(gate, "remaining_seconds", side_effect=lambda cap: cap))
        self.patches.enter_context(patch.dict("os.environ", {"ENGINETAILOR_REQUEST_ROLE": "verifier",
                                                           "ENGINETAILOR_REQUEST_BUDGET": ""}))
        engine_source = self.root / "enginetailor/models/clef_flash/engine.py"
        engine_source.parent.mkdir(parents=True)
        engine_source.write_text("# isolated candidate fixture\n")
        self.patches.enter_context(patch.object(gate, "source_commit", return_value=self.commit))
        self.patches.enter_context(patch.object(gate, "data_path", side_effect=lambda name: external / name))
        self.patches.enter_context(patch.object(gate, "load_experiment", side_effect=lambda: (
            deepcopy(self.cases), deepcopy(self.labels), deepcopy(self.stock))))
        self.environment = self.patches.enter_context(patch.object(gate, "validate_environment"))
        self.patches.enter_context(patch.object(gate, "validate_bindings"))
        self.collector = self.patches.enter_context(patch.object(gate, "run_child", side_effect=self.collect))
        self.patches.enter_context(patch.object(gate, "quality_reports", side_effect=self.quality))
        self.performance = self.patches.enter_context(patch.object(gate, "paired", return_value={"stable_gain_passed": True}))
        self.measurement = self.patches.enter_context(patch.object(gate, "measure_current", return_value={"arms": 5}))

    def collect(self, argv, **kwargs):
        out = Path(argv[-1])
        (out / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.live))
        (out / "runtime.json").write_text(json.dumps({"source_commit": self.commit, "identity": self.runtime_identity,
            "actual_callables": {key: "enginetailor.models.clef_flash.reference.Fixture"
                                 for key in ("model", "backbone", "text_model", "joint_head")},
            "selected_logits_callable": "enginetailor.models.clef_flash.reference.ClefMLX.logits"}))
        probes = [dict(deepcopy(self.live[i]), active=100, cache=100) for i in self.probe_ids]
        (out / "probes.json").write_text(json.dumps({"rows": probes, "overlimit_refused": True}))

    def quality(self, cases, stock, candidate, out):
        (out / "quality.json").write_text(json.dumps({"complete": True}))
        return {"complete": True}

    def prepare_review(self, rows=None):
        rows = self.stock if rows is None else rows
        digest = review.semantic_hash(rows)
        folder = self.evidence / "reviews" / self.commit / digest
        folder.mkdir(parents=True, exist_ok=True)
        pairs = "".join(json.dumps({"case": case, "original": review.semantic(a), "candidate": review.semantic(b)},
                                  ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                        for case, a, b in zip(self.cases, self.stock, rows))
        (folder / "pairs.jsonl").write_text(pairs)
        payload = {"schema": "enginetailor.clef_review.v1", "candidate_commit": self.commit,
                   "pairs_sha256": review.sha256(folder / "pairs.jsonl"), "semantic_output_sha256": digest,
                   "original_manifest_sha256": self.original_hash,
                   "evidence_bindings": self.evidence_bindings,
                   "reviewer": "gpt-6-astra/xhigh CPU lifecycle fixture",
                   "method": "Read every complete original and candidate decision-vector pair.",
                   "cases": [{"id": case["id"], "verdict": "equivalent",
                              "reason": "The complete paired decisions and raw probability vectors agree."} for case in self.cases],
                   "category_quality_verdict": "no_substantive_regression",
                   "category_quality_reason": "All category counts and complete distribution comparisons agree."}
        (folder / "review.json").write_text(json.dumps(payload))
        return folder

    def test_cached_review_never_replaces_fresh_collection(self):
        self.prepare_review()
        with redirect_stdout(io.StringIO()):
            self.gate.faithful()
            self.gate.faithful()
        self.assertEqual(self.collector.call_count, 2)
        self.assertEqual(self.performance.call_count, 2)
        self.assertTrue((self.evidence / "latest-faithful.json").is_file())

    def test_same_commit_different_fresh_output_fails_review_reuse(self):
        self.prepare_review()
        set_distribution(self.live[0], .70001)
        with self.assertRaisesRegex(ValueError, "fresh semantic outputs differ"):
            self.gate.faithful()
        self.collector.assert_called_once()
        self.performance.assert_not_called()
        self.assertFalse((self.evidence / "latest-faithful.json").exists())

    def test_performance_failure_cannot_emit_gate_pass(self):
        self.prepare_review()
        self.performance.side_effect = ValueError("independent paired gain failed")
        output = io.StringIO()
        with patch("sys.argv", ["gate"]), redirect_stdout(output), self.assertRaises(SystemExit) as exc:
            self.gate.main()
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("GATE FAIL", output.getvalue())
        self.assertNotIn("GATE PASS", output.getvalue())
        self.assertFalse((self.evidence / "latest-faithful.json").exists())

    def test_missing_review_times_out_without_performance_or_pass(self):
        with patch.object(self.gate, "remaining_seconds", side_effect=lambda cap: 0 if cap == 600 else cap), \
                redirect_stdout(io.StringIO()), self.assertRaises(FileNotFoundError):
            self.gate.faithful()
        self.performance.assert_not_called()
        self.assertFalse((self.evidence / "latest-faithful.json").exists())

    def test_review_can_arrive_during_bounded_wait_without_recollection(self):
        with patch.object(self.gate.time, "sleep", side_effect=lambda _: self.prepare_review()), \
                redirect_stdout(io.StringIO()) as output:
            self.gate.faithful()
        self.assertIn("REVIEW REQUIRED", output.getvalue())
        self.assertIn("GATE PASS", output.getvalue())
        self.collector.assert_called_once()
        self.performance.assert_called_once()

    def test_stale_environment_review_binding_prevents_performance(self):
        folder = self.prepare_review()
        file = folder / "review.json"
        payload = json.loads(file.read_text())
        payload["evidence_bindings"]["environment_sha256"] = "0" * 64
        file.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "source or evidence binding differs"):
            self.gate.faithful()
        self.performance.assert_not_called()

    def test_quality_failure_prevents_review_and_performance(self):
        self.prepare_review()
        set_distribution(self.live[0], .3)
        with self.assertRaisesRegex(ValueError, "full probability comparison failed"):
            self.gate.faithful()
        self.performance.assert_not_called()

    def test_environment_failure_prevents_collection(self):
        self.environment.side_effect = ValueError("environment payload changed")
        with self.assertRaisesRegex(ValueError, "environment"):
            self.gate.faithful()
        self.collector.assert_not_called()

    def test_collector_runtime_identity_mismatch_prevents_pass(self):
        self.prepare_review()
        self.runtime_identity["backend"] = "lm"
        with self.assertRaisesRegex(ValueError, "collector stock-loader identity differs"):
            self.gate.faithful()
        self.performance.assert_not_called()

    def test_measurement_gate_collects_and_measures_without_gain_claim(self):
        self.prepare_review()
        (self.root / ".task-base").write_text(self.commit)
        with patch("orchestrate.task_contract.verify_compiled_contract", return_value={
                "policy": {"change_class": "measurement", "integration_policy": "archive_only"}}), \
                redirect_stdout(io.StringIO()):
            self.gate.faithful()
        self.collector.assert_called_once()
        self.measurement.assert_called_once()
        self.performance.assert_not_called()

    def test_incomplete_probe_schedule_is_rejected(self):
        self.prepare_review()
        self.probe_ids = [0]
        with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            self.gate.faithful()
        self.performance.assert_not_called()

    def test_coherent_controls_accept_reordered_probability_questions(self):
        case, stock = self.cases[0], self.stock[0]
        case["record"]["questions"]["available"] = {"type": "noul"}
        self.labels[case["id"]]["gold"]["available"] = "true"
        stock["encoded"]["questions"].append({"question_id": "available", "question_type": 0,
            "question_span": [0, 1], "option_spans": [[1, 2], [2, 3]], "option_ids": ["true", "false"]})
        stock["logits"].append([math.log(.8), math.log(.2)])
        stock["probabilities"]["available"] = {"true": .8, "false": .2}
        stock["systemone"]["answers"]["available"] = {"type": "noul", "noul": .8}
        actual = deepcopy(self.stock)
        actual[0]["probabilities"] = dict(reversed(list(actual[0]["probabilities"].items())))
        folder = self.evidence / "actual-live"
        folder.mkdir(parents=True)
        payload = "".join(json.dumps(r) + "\n" for r in actual)
        (folder / "outputs.jsonl").write_text(payload)
        receipt = {"candidate_commit": self.commit, "original_manifest_sha256": self.original_hash,
                   "run": folder.name, "files": {"outputs.jsonl": review.sha256(folder / "outputs.jsonl")}}
        (self.evidence / "latest-faithful.json").write_text(json.dumps(receipt))
        output = io.StringIO()
        with redirect_stdout(output):
            self.gate.controls()
        self.assertEqual(output.getvalue().strip(), "CONTROL PASS")
        self.assertEqual((folder / "outputs.jsonl").read_text(), payload)
        outcomes = json.loads(next(folder.glob("controls-*.json")).read_text())
        self.assertEqual([r["mode"] for r in outcomes], ["swap", "nan", "missing_id"])
        self.assertTrue(any(reason.startswith("probability:") for reason in outcomes[0]["failures"]))
        self.collector.assert_not_called()

    def test_empty_protocol_bindings_fail_closed(self):
        from enginetailor.models.clef_flash import protocol_contract
        with patch.object(protocol_contract, "BINDINGS", {}), self.assertRaises(ValueError):
            protocol_contract.validate_bindings()


class ClefMeasurementCadenceTests(unittest.TestCase):
    def check_arm_cadence(self, repeats=None):
        from enginetailor.models.clef_flash import bench
        import enginetailor.models.clef_flash as lane
        cases, _, rows = fixture(8)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            by_state, inputs = {}, []
            for i, (case, row) in enumerate(zip(cases, rows)):
                case["record"]["state"] = f"Complete request {i}"
                by_state[case["record"]["state"]] = row
                encoded = json.dumps(row["encoded"], sort_keys=True, separators=(",", ":")).encode()
                inputs.append({"id": case["id"], "record": case["record"], "stratum": f"stratum-{i}",
                               "encoded_sha256": hashlib.sha256(encoded).hexdigest()})
            path, output = root / "inputs.json", root / "output.json"
            path.write_text(json.dumps(inputs))
            observations, loaded, resets = [], [], []
            timing = {"open": False, "tick": 0}

            def clock():
                timing["open"] = not timing["open"]
                timing["tick"] += 1_000_000
                return timing["tick"]

            def predict(model, record):
                observations.append((record["state"], timing["open"]))
                return deepcopy(by_state[record["state"]])

            engine = types.ModuleType("enginetailor.models.clef_flash.engine")
            engine.__file__ = str(root / "enginetailor/models/clef_flash/engine.py")
            engine.load = lambda snapshot: (loaded.append(snapshot) or object(), {"model": "CPU fixture"})
            run = types.ModuleType("enginetailor.models.clef_flash.run")
            run.predict = predict
            mlx = types.ModuleType("mlx")
            mlx.__path__ = []
            mx = types.ModuleType("mlx.core")
            mx.synchronize = lambda: None
            mx.reset_peak_memory = lambda: resets.append(True)
            mx.get_peak_memory = mx.get_active_memory = mx.get_cache_memory = lambda: 100
            mlx.core = mx
            with patch.dict(sys.modules, {engine.__name__: engine, run.__name__: run, "mlx": mlx, "mlx.core": mx}), \
                    patch.object(lane, "engine", engine, create=True), patch.object(lane, "run", run, create=True), \
                    patch.object(sys, "path", list(sys.path)), patch.object(bench.time, "perf_counter_ns", side_effect=clock), \
                    patch.object(bench.subprocess, "check_output", return_value="a" * 40), redirect_stdout(io.StringIO()):
                if repeats is None:
                    bench.measure_arm(root, path, output)
                else:
                    bench.measure_arm(root, path, output, repeats=repeats)
            count = 1 if repeats is None else repeats
            expected = [(case["record"]["state"], timed) for case in cases for timed in ([False] * 2 + [True] * count)]
            self.assertEqual(observations, expected)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(resets), 8 * count)
            samples = json.loads(output.read_text())["samples"]
            self.assertEqual([(r["id"], r["repeat"]) for r in samples],
                             [(c["id"], i) for c in cases for i in range(count)])
            self.assertTrue(all(r["milliseconds"] == 1 for r in samples))

    def test_read_only_child_loads_once_and_keeps_all_forty_samples(self):
        self.check_arm_cadence(repeats=5)

    def test_paired_child_default_remains_two_warmups_one_sample(self):
        self.check_arm_cadence()

    def test_read_only_parent_uses_geomean_of_case_medians(self):
        from enginetailor.models.clef_flash import bench, protocol_contract
        cases, labels, rows = fixture(8)
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            selection = root / "selection.json"
            selection.write_text(json.dumps({"cases": [{"id": c["id"], "stratum": f"stratum-{i}"} for i, c in enumerate(cases)]}))
            output = root / "measurement"

            def collect(argv, **kwargs):
                self.assertEqual(argv[-2:], ["--repeats", "5"])
                inputs = json.loads(Path(argv[argv.index("--inputs") + 1]).read_text())
                samples = []
                for i, (case, stock) in enumerate(zip(inputs, rows), 1):
                    for repeat, milliseconds in enumerate((1, 2, 3, 4, 100)):
                        samples.append({"id": case["id"], "repeat": repeat, "stratum": case["stratum"],
                                        "milliseconds": milliseconds * i, "encoded_sha256": case["encoded_sha256"],
                                        "probabilities": stock["probabilities"], "peak": 100, "active": 100, "cache": 100})
                Path(argv[argv.index("--output") + 1]).write_text(json.dumps({"source_commit": commit, "samples": samples}))

            with patch.object(protocol_contract, "validate_environment"), \
                    patch.object(protocol_contract, "remaining_seconds", side_effect=lambda cap: cap), \
                    patch.object(protocol_contract, "source_commit", return_value=commit), \
                    patch.object(protocol_contract, "load_experiment", return_value=(cases, labels, rows)), \
                    patch.object(protocol_contract, "data_path", return_value=selection), \
                    patch.object(bench, "run_child", side_effect=collect) as child:
                report = bench.measure_current(root, output)
            child.assert_called_once()
            self.assertEqual(len(report["samples"]), 40)
            self.assertAlmostEqual(report["primary_geomean_ms"], 3 * math.exp(sum(math.log(i) for i in range(1, 9)) / 8))
            self.assertAlmostEqual(report["per_case"][cases[0]["id"]]["descriptive_p95_ms"], 80.8)


if __name__ == "__main__":
    unittest.main()
