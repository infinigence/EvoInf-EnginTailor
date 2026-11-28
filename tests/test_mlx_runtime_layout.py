"""CPU-only ownership checks; no MLX imports, model load or GPU execution."""
from types import SimpleNamespace

import pytest

from enginetailor.models.mlx import contracts, runner, runtime, snapshot, variants


def test_public_imports_share_owned_objects():
    for owner, names in (
        (contracts, ('MlxWorkload', 'Snapshot', 'Agreement', 'BenchmarkResult')),
        (snapshot, ('resolve_snapshot', 'snapshot_manifest', 'load_tokenizer')),
        (variants, ('MLX_VARIANTS', 'EXTERNAL_MLX_CANDIDATE_MODULES')),
        (runtime, ('MlxSession',)),
    ):
        for name in names:
            assert getattr(runner, name) is getattr(owner, name)


def test_runner_session_factory_remains_patchable(monkeypatch):
    instance = object.__new__(runner.MlxRunner)
    sentinel = object()
    monkeypatch.setattr(runner, 'MlxSession', lambda owner: (owner, sentinel))
    assert instance.new_session() == (instance, sentinel)


def test_session_chunk_boundaries_and_lazy_materialization():
    events = []

    class Logits:
        shape = (7,)

        def __getitem__(self, _index):
            return self

    class Prediction:
        def item(self):
            events.append(('item',))
            return 3

    logits = Logits()
    mx = SimpleNamespace(
        uint32='uint32',
        array=lambda tokens, dtype: tokens,
        eval=lambda *values: events.append(('eval', values)),
        synchronize=lambda: events.append(('sync',)),
        clear_cache=lambda: events.append(('clear',)),
        argmax=lambda value, axis: Prediction(),
    )

    def model(tokens, *, cache):
        events.append(('call', tokens, cache))
        return logits

    owner = SimpleNamespace(
        mx=mx, model=model,
        _make_prompt_cache=lambda model: [SimpleNamespace(state=object())],
    )
    first, second = runtime.MlxSession(owner), runtime.MlxSession(owner)
    assert first.cache is not second.cache
    assert first.cache[0].state is not second.cache[0].state
    with pytest.raises(RuntimeError, match='prefill first'):
        first.decode_logits(1)
    assert first.prefill_logits([1, 2, 3, 4, 5], chunk_size=2) is logits
    assert first.tokens_seen == 5 and second.tokens_seen == 0
    assert [event[0] for event in events] == [
        'call', 'eval', 'sync', 'clear',
        'call', 'eval', 'sync', 'clear', 'call',
    ]
    assert [event[1] for event in events if event[0] == 'call'] == [
        [[1, 2]], [[3, 4]], [[5]],
    ]
    events.clear()
    assert first.top1(logits) == 3
    assert [event[0] for event in events] == ['eval', 'sync', 'item']
    assert events[0][1][1] == [first.cache[0].state]
    with pytest.raises(RuntimeError, match='fresh session'):
        first.prefill_logits([1])
    events.clear()
    assert first.decode_logits(6) is logits
    assert [event[0] for event in events] == ['call']
    assert first.tokens_seen == 6
