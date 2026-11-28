"""CPU-only ownership contracts; no checkpoint or CUDA is required."""

# Frozen digests translated from the verified pre-migration source to the
# canonical namespace; full functions remain frozen, including environment keys.

import ast
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from enginetailor.models.oasis.model import OasisRollout
from enginetailor.models.oasis.runtime import OasisDenoiserRuntime
from enginetailor.models.oasis import graphs, runtime

ROOT = Path(__file__).resolve().parents[1]
# Exact method ASTs from the immutable dispatch base, not calculated from live code.
BASE_METHODS = {
    "__init__": "c4bd3e47767a65e7e76a24bed1031ba8f11d57e302482731c82503c1b0fe6a9b",
    "_build_pointwise_shadows": "bd172a7e7c4cb2c77b50f45f27502bfc78ab3c8e8740b1fd549206b34554e3b4",
    "_build_rotary_tables": "32f5787cacda53e73bfc34d0ddfee6a55caa1af455841bc04ba62c871783e3c5",
    "_build_timestep_table": "e78983bcff06ef03667e07926f3be40c8a62ebf055e83c709e6f848f00f30f22",
    "_context_cache": "aca2ddbb01b4bfca004fcf8909369e9f2f3385f304c6ab8d7efed3e83495b324",
    "_denoiser_module": "9bb251416cf7c08e38ea63999c661be3b150aaaf32fd172b2a14f31bccc2a96b",
    "_fused_ops": "2fdca25249c43b6c27282e31d90eba6209a7ea8b2f82d6a9b08ee802f3b1eb92",
    "_graph_for": "3f5ecbff18a29ef82fd84fe7e6fd2779f89d5693c86a6a46b4cbaf62c0eb1f8b",
    "_rotary_modules": "dcff002991051f75d0243819abb9d44d0b53f515d892b9057b1b2446ddf93e1c",
    "_trig_cache": "a37f5456bfa6ec3bc07a8c2710a6edcb9ecc46f36af7ee8054f2a57e45e2c7c4",
    "alphas_cumprod": "d6bf417391fd52bf35336705460fba821f2aa73e1e29f612cf6dd6225c406ade",
    "candidate_note": "80d1aa5234030ddf73b819ab0cf8ac8550c2e383e93688362d99a74b5c200b31",
    "decode": "ce5a0dcf4c5ca3c79a5d6fe7e7f3d179ca36346c468792d5f8a89b7e6551e757",
    "disable_candidate": "a41680ca39e8348290b48a434f204e83dc96694fdf8ea3a81893036f6a6c6615",
    "enable_candidate": "5bfba64a580c6f9a65febaa201d0ab649164ff73f380d0175dc814505497398b",
    "encode_prompt": "cdc2e6a4413db87b5227b2da25fc0e56e109e7bc444fd6815a2c84712bbe785c",
    "forward_candidate": "5624fb171415b0292ce1ee9fb9508513358372427a28d86e3c658c3ea90ec2e1",
    "forward_eager": "0d47c2b56b77a17fb2915c82a789509b35f9cc44af13833b79c00cd5379d0677",
    "pinned_noise": "e5cf54e438cfef7c0fb61aacdc91dcb5d43ecda0b39b9da862632f84adaef15d",
    "rollout": "84485a94cc8e91b36e541e1b288831f713fa3f983030faaffda3361395a8d62f",
}
BASE_CAPTURE = "540d22278efb22b0675c491133f210de10b299412c644b2e2bbc36b09c74a2b2"


def _canonical(node):
    if isinstance(node, ast.AST):
        return [
            type(node).__name__,
            [
                (name, _canonical(value))
                for name, value in ast.iter_fields(node)
                if not (name == "type_params" and not value)
            ],
        ]
    if isinstance(node, list):
        return [_canonical(value) for value in node]
    if node is Ellipsis:
        return {"literal": "Ellipsis"}
    if isinstance(node, bytes):
        return {"bytes": node.hex()}
    return node


def _ast_hash(node):
    return hashlib.sha256(
        json.dumps(_canonical(node), sort_keys=True).encode()
    ).hexdigest()


def digest(node):
    return _ast_hash(node)


def test_frozen_oracle_and_extracted_candidate_bodies():
    trees = {
        name: ast.parse((ROOT / f"enginetailor/models/oasis/{name}.py").read_text())
        for name in ("model", "runtime", "graphs")
    }
    actual = {}
    for name in ("model", "runtime"):
        cls = next(n for n in trees[name].body if isinstance(n, ast.ClassDef))
        for node in cls.body:
            if isinstance(node, ast.FunctionDef) and not (
                name == "runtime" and node.name == "__init__"
            ):
                actual[node.name] = digest(node)
    assert actual == BASE_METHODS
    capture = next(n for n in trees["graphs"].body if isinstance(n, ast.ClassDef))
    assert digest(capture) == BASE_CAPTURE


def test_compatibility_reaches_one_implementation():
    assert OasisRollout.forward_candidate is OasisDenoiserRuntime.forward_candidate
    assert OasisRollout.enable_candidate is OasisDenoiserRuntime.enable_candidate
    from enginetailor.models.oasis.model import _CapturedDenoiser

    assert _CapturedDenoiser is graphs._CapturedDenoiser
    engine = OasisDenoiserRuntime(SimpleNamespace(max_frames=32), device="cpu")
    assert engine.max_frames == 32
    assert not hasattr(engine, "rollout")


def install_variant_stubs(monkeypatch, events):
    missing = object()
    owner = SimpleNamespace(value="original")
    context = SimpleNamespace()
    glue = SimpleNamespace()

    def build_context(engine, pointwise):
        assert owner.value == "original"
        events.append("context")
        return context, [(owner, "value", "context")]

    def build_glue(engine, **kwargs):
        assert owner.value == "original"
        events.append("glue")
        return glue, [(owner, "value", "glue")]

    monkeypatch.setitem(
        sys.modules,
        "enginetailor.models.oasis.pointwise",
        SimpleNamespace(
            MISSING=missing, all_variants=lambda x: x, pointwise_enabled=lambda: True
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "enginetailor.models.oasis.context",
        SimpleNamespace(
            CONTEXT_VARIANTS=("graph",),
            all_variants=lambda x: x,
            build_context_runtime=build_context,
            context_enabled=lambda: True,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "enginetailor.models.oasis.glue",
        SimpleNamespace(
            ADALN_OFF_VARIANT="graph_noadaln",
            GLUE_VARIANTS=("graph",),
            MSTACK_OFF_VARIANT="graph_nomstack",
            adaln_enabled=lambda: True,
            all_variants=lambda x: x,
            base_variant=lambda x: x,
            build_glue_shadows=build_glue,
            glue_enabled=lambda: True,
            mstack_enabled=lambda: True,
        ),
    )
    return owner, context, glue


def test_pristine_build_order_reversible_shadows_and_variant_keepalive(monkeypatch):
    events = []
    owner, context, glue = install_variant_stubs(monkeypatch, events)
    engine = OasisDenoiserRuntime(SimpleNamespace(max_frames=32), device="cpu")
    negatives = []

    def rotary(**kwargs):
        negatives.append(kwargs["negative_control"])
        assert owner.value == "original"
        events.append("rotary")
        return [(owner, "new", object())]

    engine._build_rotary_tables = rotary
    engine._build_timestep_table = lambda: []
    engine._build_pointwise_shadows = lambda: []
    assert engine.enable_candidate("graph") is engine
    assert events == ["rotary", "context", "glue"]
    assert owner.value == "glue"
    assert glue.context is context and context.glue is glue
    shadows = engine._shadow_cache[("graph", False)]
    engine.disable_candidate()
    assert owner.value == "original" and "new" not in owner.__dict__
    engine.enable_candidate("graph")
    assert engine._shadow_cache[("graph", False)] is shadows
    assert events == ["rotary", "context", "glue"]
    engine.enable_candidate("graph", negative_control=True)
    assert negatives == [False, True]
    assert engine._graph_key == ("graph", True)
    engine.disable_candidate()
    with pytest.raises(ValueError):
        engine.enable_candidate("invalid")


def test_graph_cache_lifetime_and_ramp_policy(monkeypatch):
    calls = []

    def capture(*args, **kwargs):
        result = SimpleNamespace(args=args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(runtime, "_CapturedDenoiser", capture)
    engine = OasisDenoiserRuntime(SimpleNamespace(max_frames=32), device="cpu")
    engine.variant = "graph"
    engine._graph_key = ("graph", False)
    tables = [object()]
    engine._shadow_cache[engine._graph_key] = tables
    assert engine._graph_for(SimpleNamespace(shape=(1, 3)), None, None) is None
    x = SimpleNamespace(shape=(1, 32))
    first = engine._graph_for(x, None, None)
    assert engine._graph_for(x, None, None) is first
    assert first.keepalive is tables and first.warmup == 3
    engine.variant = "compile"
    engine._graph_key = ("compile", False)
    engine._denoiser_module = lambda: "compiled"
    second = engine._graph_for(x, None, None)
    assert second.warmup == 8 and second.args[0] == "compiled"
    assert len(calls) == 2


def test_dispatch_context_graph_and_eager_contexts(monkeypatch):
    events = []

    @contextmanager
    def scope(name):
        events.append(name)
        yield
        events.append("exit " + name)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            no_grad=lambda: scope("no_grad"),
            half="half",
            autocast=lambda device, dtype: scope(f"autocast {device} {dtype}"),
        ),
    )

    class DiT:
        max_frames = 32

        def __call__(self, *args):
            events.append("dit")
            return "eager"

    engine = OasisDenoiserRuntime(DiT(), device="cpu")
    engine._context = SimpleNamespace(forward=lambda *a: "context")
    assert engine.forward_candidate(None, None, None) == "context"
    assert not events
    engine._context.forward = lambda *a: None
    engine.variant = "graph"
    engine._graph_for = lambda *a: (lambda *a: "graph")
    assert engine.forward_candidate(None, None, None) == "graph"
    engine._graph_for = lambda *a: None
    assert engine.forward_candidate(None, None, None) == "eager"
    assert events == [
        "no_grad",
        "autocast cuda half",
        "dit",
        "exit autocast cuda half",
        "exit no_grad",
    ]


def test_context_capture_resolves_graphs_without_rollout_import(monkeypatch):
    # Execute the actual method in isolation: context's optional heavy imports
    # are irrelevant to this dependency boundary and require no CUDA packages.
    tree = ast.parse((ROOT / "enginetailor/models/oasis/context.py").read_text())
    method = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_capture"
    )
    namespace = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), "context._capture", "exec"),
        namespace,
    )
    sentinel = object()
    calls = []
    monkeypatch.setattr(
        graphs, "_CapturedDenoiser", lambda *a, **k: calls.append((a, k)) or sentinel
    )
    monkeypatch.setitem(sys.modules, "enginetailor.models.oasis.model", None)
    state = SimpleNamespace(engine=SimpleNamespace(dit="dit"), keepalive=["tables"])
    assert namespace["_capture"](state, "x", "t", "a") is sentinel
    assert calls == [
        (("dit", "x", "t", "a"), {"warmup": 3, "keepalive": state.keepalive})
    ]
