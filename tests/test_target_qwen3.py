"""Delivery input and selection contracts; actual generation is qualified on SM103."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from orchestrate import target_qwen3 as delivery


def test_delivery_prompt_matches_the_frozen_collector_envelope():
    from orchestrate import semantic_compare as collector
    question = [{"id": "kv", "question": "Explain the current Q and cached KV."}]
    tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=list(text.encode())))
    with mock.patch.object(collector, "evidence_tokenizer", return_value=tokenizer), \
         mock.patch.object(Path, "read_text", return_value=json.dumps({"eos_token_id": [1, 2]})):
        trusted = collector.fixed_inputs({"cases": question}, Path("checkpoint"))
    assert delivery.inputs(question, tokenizer, delivery.GENERATION) == trusted["cases"]


def test_delivery_rejects_duplicate_ids_and_context_overflow():
    tokenizer = SimpleNamespace(encode=lambda _: SimpleNamespace(ids=list(range(2048))))
    with pytest.raises(ValueError, match="unique"):
        delivery.inputs([{"id": "a"}, {"id": "a"}], tokenizer, delivery.GENERATION)
    with pytest.raises(ValueError, match="context"):
        delivery.inputs([{"id": "a", "question": "real question"}], tokenizer, delivery.GENERATION)


def test_published_selection_cannot_inherit_experimental_environment(tmp_path, monkeypatch):
    spec = dict(model_revision=delivery.REVISION, precision="bf16", selected_variant="public",
                delivery=dict(checkpoint=dict(repo_id="Qwen/Qwen3-4B"), generation=delivery.GENERATION))
    path = tmp_path / "target-spec.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setenv("ENGINETAILOR_TARGET_SPEC", str(path))
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", "/weights")
    monkeypatch.setenv("ENGINETAILOR_MLP_BACKEND", "unqualified")
    monkeypatch.setenv("ENGINETAILOR_SWIGLU_NATIVE_SO", "/unbound.so")
    delivery.load()
    import os
    assert "ENGINETAILOR_MLP_BACKEND" not in os.environ
    assert "ENGINETAILOR_SWIGLU_NATIVE_SO" not in os.environ
    assert os.environ["ENGINETAILOR_MODEL_DIR"] == "/weights"
    spec["selected_variant"] = "other"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="public BF16"):
        delivery.load()


def test_derived_prefill_cache_is_bound_outside_immutable_source(tmp_path, monkeypatch):
    import sys
    backend = SimpleNamespace(_VENDOR=Path('/old/source/vendor'), _PKG=Path('/old/source/vendor/deep_gemm_enginetailor'))
    package = SimpleNamespace(dg_swiglu=backend)
    monkeypatch.setitem(sys.modules, 'enginetailor.backends', package)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    result = delivery.bind_cache({'source_commit': 'a'*40})
    assert result is backend
    assert backend._VENDOR == tmp_path/'enginetailor/qwen3'/('a'*40)/'vendor'
    assert backend._PKG.parent == backend._VENDOR
    with pytest.raises(ValueError, match='exact runtime'):
        delivery.bind_cache({'source_commit': '../escape'})


def test_native_prepare_uses_the_selected_python_without_shell_activation(tmp_path, monkeypatch):
    import sys
    import os
    native = SimpleNamespace(source_digest=lambda: 'a'*64, _NATIVE_ROOT=tmp_path/'native',
                             _verify_sm103_artifact=mock.Mock())
    monkeypatch.setitem(sys.modules, 'enginetailor.backends', SimpleNamespace(native_swiglu=native))
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path/'fresh-cache'))
    with mock.patch.object(delivery, 'bind_cache', return_value=SimpleNamespace(build=mock.Mock(), _PKG=tmp_path/'vendor')), \
         mock.patch.object(delivery.subprocess, 'run') as run:
        delivery.prepare({'scope': {'required_native_swiglu': True}})
    env = run.call_args.kwargs['env']
    assert env['CUDA_VISIBLE_DEVICES'] == '-1'
    assert env['PATH'].split(os.pathsep)[0] == str(Path(sys.executable).parent)
