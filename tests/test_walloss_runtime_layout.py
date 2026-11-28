"""CPU contracts for the Wall-OSS source split; no Wall-X checkout required."""

from __future__ import annotations

# Frozen digests translated from the verified pre-migration source to the
# canonical namespace; full functions remain frozen, including environment keys.

import ast
import hashlib
import inspect
import json
from pathlib import Path

import pytest
import torch

from enginetailor.models.walloss import contracts, flow, runtime, swiglu


class _NormalizeRelocation(ast.NodeTransformer):
    """Ignore only explicit live-hook qualification and its local import."""

    def visit_ImportFrom(self, node):
        if node.level == 1 and node.module is None and len(node.names) == 1:
            if node.names[0].name == "runtime" and node.names[0].asname == "_runtime":
                return None
        return node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "_runtime":
            return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
        return self.generic_visit(node)

    def visit_Global(self, node):
        if node.names == ["LAST_CONTEXT_STATS"]:
            return None
        return node


def _canonical(node):
    if isinstance(node, ast.AST):
        return [
            type(node).__name__,
            {
                key: _canonical(value)
                for key, value in ast.iter_fields(node)
                if not (key == "type_params" and not value)
            },
        ]
    if isinstance(node, list):
        return [_canonical(value) for value in node]
    if node is Ellipsis:
        return {"constant": "ellipsis"}
    return node


def _digest(node):
    canonical = _canonical(_NormalizeRelocation().visit(node))
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


# Pinned to the pre-extraction implementation. No git history needed in CI.
BASE_DIGESTS = {
    "CandidateResult": "d8c965babd336568b0fc0fb3203c0f8859f986b70d067f22b8197e0c792106fe",
    "NativeWallOSSSwiGLUMLP": "a277bd1e0a54dc5ac62eff09cfb9c824c94009c41922b583b36ebc15249a35ff",
    "ScopeContract": "3f9c844a08ece8bc6a2ee364350dc5608ed5cb0ba09b22dabbbc35d9aad63bac",
    "SwiGLUSwapRecord": "8343cdd2eaf0226a7f7231825bd57e18c26a427a3d721860c3907832951095ae",
    "_finalize_candidate_result": "62b0252cb221aa0629ebf38b851bbbf2ccf392d6ddbd71bdb2f7ffeedc5cb583",
    "_prepare_candidate_context": "603125536a10880aaa84f57fb4c735b9c3e70cbf2b5438140c2bf1a5cd7e48f4",
    "_prepare_context": "67db77c1ed5a7befcc6df541b2254b3f26e1974522de26f770519f63933e3a95",
    "_replace_swiglu": "aba5011305f39f50820e0ea638b158991821bc73ea4b552ebd3264aea8bbf415",
    "_set_or_delete": "25f17eeaba26a47d6f3912fb2b63a85e0865aafce7680dcd0db71e570a715c77",
    "_warm_native_specializations": "9232fbbb2390babfa2b67ff974252d643914aebaf3febb7f01885f766acd9658",
    "cuda_graph_replay": "6e6acf9ba6521a95d159f32d6a06cec1b85106491240dfdbf16a8a08095d52ca",
    "fixed_index_capture": "9bf5fe40181ad8d356cb1d48f7c6cf63914565ae944941548dfbde0e6e02bc81",
    "fixed_index_capture_native_gqa": "0258a4ce81d0f8c109759fe791cde3bb8e2c42170f813c812c32443b9f8aeddb",
    "fixed_index_capture_native_gqa_swiglu": "4dd91d128c6185d87b9398a90cbde89c9351f1f32b6ba7c3f447455850158232",
    "fixed_index_capture_sdpa": "c30870849140c762c55e95055a7cae3433cbcab842d4ebe52686e2fbd4db7529",
    "fixed_index_flat_outer": "7d50bd9a503eaffccadc277bcaa3103b622a9991f1482454555fd7f0a3fbdfce",
    "fixed_index_flat_outer_vision_graph": "0fc41b2b6c7d14a51b5fc2e46cff3b95f2e4865abfca2239c4a598d21ca8a3fd",
    "fixed_index_flat_outer_vision_graph_prepared": "7780661e6a9e4160850a0002e344cc75d2a4f9c86e008ad77a76dcb1fd954ac1",
    "fused_rmsnorm": "fbce9c8a447029b7376f1b8b75e9adc040dee9639cc6aea526caa793b0c5ce60",
    "install_native_walloss_swiglus": "0a1efa1a5de7b5ce6e647778a5faa6e1d319e7a07b08de2dcb75ed1c02e41603",
    "native_walloss_swiglus": "6a30ab1379ba81f274128f777ed5d5fee54d13921a49691cb2b0301e64695b9f",
    "official_eager": "70565603981b50a618519d2bafefffdfaded27ad6fe99683e6c6d0404720cfb7",
    "restore_native_walloss_swiglus": "3787ffb80cfdbdac570ef73554c99966dc69613ff80da7d650e70cce3f3b4561",
    "run_candidate": "8ca6aa93be20e392c260c73035345153b44b245896b7d927360a90521160ba29",
    "select_variant": "72fd7317555c8d3df6f0a80e4cbf28796c831657e66b52f4740f0a1c6da672fd",
}


def test_all_execution_bodies_match_the_dispatch_base():
    found = {}
    for module in (contracts, swiglu, flow, runtime):
        for node in ast.parse(Path(module.__file__).read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert node.name not in found, f"duplicate implementation: {node.name}"
                found[node.name] = _digest(node)
    assert found == BASE_DIGESTS


def test_registry_keeps_real_source_visible_callable_identity():
    assert not hasattr(flow, "CANDIDATE_VARIANTS")
    for name, function in runtime.CANDIDATE_VARIANTS.items():
        assert function is getattr(runtime, name) is getattr(flow, name)
        assert inspect.getsourcefile(function) == flow.__file__
        assert "VERDICT" in function.__doc__
    assert runtime.native_walloss_swiglus is swiglu.native_walloss_swiglus
    assert runtime.CandidateResult is contracts.CandidateResult


def test_official_flow_keeps_live_hooks_and_control_schedule(monkeypatch):
    events = []
    schedule = torch.arange(4)
    original_context = {"times": schedule}

    class Model:
        def _execute_flow_action(self, ctx):
            events.append(("execute", ctx["times"].tolist(), torch.is_grad_enabled()))
            return ["first", "last"], None

        def _finalize_flow_action_output(self, trajectory, ctx):
            events.append(("finalize", trajectory[-1]))
            return {"predict_action": "physical"}

    monkeypatch.setattr(runtime, "_prepare_context", lambda *a, **kw: original_context)
    with torch.no_grad():
        result = runtime.run_candidate(
            Model(),
            {},
            action_horizon=32,
            action_dim=26,
            num_flow_steps=10,
            variant="official_eager",
            negative_control=True,
        )
    assert result == contracts.CandidateResult(
        "last", "physical", "official_eager:skip_final_update"
    )
    assert events == [("execute", [0, 1, 2], False), ("finalize", "last")]
    assert original_context["times"] is schedule
    assert schedule.tolist() == [0, 1, 2, 3]


def test_dispatch_still_rejects_mismatched_result_paths(monkeypatch):
    monkeypatch.setitem(
        runtime.CANDIDATE_VARIANTS,
        "bad",
        lambda *a, **kw: contracts.CandidateResult(None, None, "other"),
    )
    with pytest.raises(RuntimeError, match="inconsistent path"):
        runtime.run_candidate(
            None, {}, action_horizon=32, action_dim=26, num_flow_steps=10, variant="bad"
        )
