"""CPU lifecycle checks for the native-shape lazy prefill owner."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from enginetailor.models.mlx.m4.engine import MlxRunner
from enginetailor.models.mlx.m4.prefill_schedule import LazyPrefillSession
from enginetailor.models.mlx.m4.runtime import MlxSession


class Cache:
    def __init__(self):
        self.offset = 0
        self.keys = self.values = None

    @property
    def state(self):
        return self.keys, self.values


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.mx = SimpleNamespace(
            async_eval=lambda *a: self.events.append(("async", a)),
            eval=lambda *a: self.events.append(("eval", a)),
            synchronize=lambda: self.events.append(("sync",)),
            clear_cache=lambda: self.events.append(("clear",)),
        )
        self.runner = SimpleNamespace(
            mx=self.mx, model=object(), _make_prompt_cache=lambda model: [Cache(), Cache()]
        )
        self.cache_patch = patch.dict(
            "sys.modules", {"mlx_lm.models.cache": SimpleNamespace(KVCache=Cache)}
        )
        self.cache_patch.start()
        self.addCleanup(self.cache_patch.stop)

    def session(self):
        session = LazyPrefillSession(self.runner)

        def call(ids):
            self.events.append(("call", tuple(ids)))
            session.tokens_seen += len(ids)
            for entry in session.cache:
                entry.offset += len(ids)
                entry.keys = ("keys", entry.offset)
                entry.values = ("values", entry.offset)
            return "logits"

        session._call = call
        return session

    def test_final_boundary_materializes_all_state_before_scalar_retirement(self):
        session = self.session()
        scalar = SimpleNamespace(item=lambda: self.events.append(("item",)) or 17)
        self.mx.argmax = lambda value, axis: scalar
        self.assertEqual(session.prefill_top1([1, 2, 3]), 17)
        self.assertEqual([e[0] for e in self.events], ["call", "async", "call", "eval", "sync", "item"])
        self.assertEqual(self.events[0][1], (1, 2))
        self.assertEqual(self.events[2][1], (3,))
        self.assertEqual(self.events[3][1][1], session._cache_state())
        self.assertIsNone(session._prefill_roots)
        self.assertEqual(session.tokens_seen, 3)

    def test_empty_single_boundary_adjacent_and_custom_chunks(self):
        for length, chunk, sizes, drains in (
            (1, 512, [1], 0), (512, 512, [511, 1], 0),
            (513, 512, [512, 1], 0), (514, 512, [512, 1, 1], 2),
            (6, 2, [2, 2, 1, 1], 3),
        ):
            with self.subTest(length=length, chunk=chunk):
                self.events.clear()
                session = self.session()
                session.prefill_logits(list(range(length)), chunk_size=chunk)
                self.assertEqual([len(e[1]) for e in self.events if e[0] == "call"], sizes)
                self.assertEqual(sum(e[0] == "sync" for e in self.events), drains)
                self.assertEqual(session.tokens_seen, length)
                session.close()
        session = self.session()
        with self.assertRaises(ValueError):
            session.prefill_logits([])
        self.assertEqual(session.tokens_seen, 0)

    def test_decode_append_repeat_and_independent_fresh_requests(self):
        first, second = self.session(), self.session()
        first.prefill_logits([1, 2, 3])
        with self.assertRaises(RuntimeError):
            first.prefill_logits([4])
        first.decode_logits(4)
        self.events.clear()
        first.append_logits([5, 6])
        self.assertEqual([e[0] for e in self.events], ["call", "eval", "sync", "clear", "call"])
        self.assertEqual(first.tokens_seen, 6)
        self.assertEqual(second.tokens_seen, 0)
        self.assertIsNot(first.cache[0], second.cache[0])
        first.close()

    def test_partial_construction_failure_preserves_roots_until_runner_drain(self):
        session = self.session()
        original = session._call

        def fail_final(ids):
            if session.tokens_seen:
                raise RuntimeError("injected final construction failure")
            return original(ids)

        session._call = fail_final
        with self.assertRaisesRegex(RuntimeError, "injected"):
            session.prefill_logits([1, 2, 3])
        self.assertEqual(session.tokens_seen, 2)
        self.assertTrue(all(c.keys is not None for c in session.cache))
        self.assertIsNone(session._prefill_roots)
        self.assertEqual(self.events[-1][0], "sync")
        runner = MlxRunner.__new__(MlxRunner)
        runner.mx, runner.model = self.mx, self.runner.model
        runner._instance_class_restores = []
        runner.close()
        self.assertEqual([e[0] for e in self.events][-2:], ["sync", "clear"])

    def test_early_close_retains_submitted_snapshot_through_drain(self):
        session = self.session()
        session.prefill_logits([1, 2, 3])
        roots = session._prefill_roots
        self.assertEqual(roots, (("keys", 2), ("values", 2)) * 2)
        self.assertNotEqual(roots, tuple(r for c in session.cache for r in c.state))
        self.mx.synchronize = lambda: self.assertIs(session._prefill_roots, roots)
        session.close()

    def test_submission_exception_drains_and_unsupported_cache_falls_back(self):
        session = self.session()

        def fail_submit(*roots):
            self.assertEqual(len(roots), 4)
            raise RuntimeError("injected submission failure")

        self.mx.async_eval = fail_submit
        with self.assertRaisesRegex(RuntimeError, "submission failure"):
            session.prefill_logits([1, 2, 3])
        self.assertIsNone(session._prefill_roots)
        self.assertEqual(self.events[-1][0], "sync")
        session = self.session()
        class OtherCache(Cache):
            pass
        session.cache = [OtherCache()]
        self.events.clear()
        session.prefill_logits([1, 2, 3])
        self.assertEqual([e[0] for e in self.events], ["call", "eval", "sync", "clear", "call"])
        self.assertIsNone(session._prefill_roots)
        session.close()

    def test_selection_and_native_rollback(self):
        runner = MlxRunner.__new__(MlxRunner)
        runner.mx, runner.model = self.mx, self.runner.model
        runner._make_prompt_cache = self.runner._make_prompt_cache
        runner._lazy_prefill = True
        self.assertIsInstance(runner.new_session(), LazyPrefillSession)
        runner._lazy_prefill = False
        self.assertIs(type(runner.new_session()), MlxSession)


if __name__ == "__main__":
    unittest.main()
