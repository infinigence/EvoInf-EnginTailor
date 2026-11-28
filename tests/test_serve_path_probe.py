from __future__ import annotations

import os
import types
import unittest
from unittest import mock

from scripts import probe_serve_path

try:
    from enginetailor.serve_openai import Engine
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    Engine = None  # type: ignore[assignment,misc]


def _engine(*, cbatch=None):
    assert Engine is not None
    engine = Engine.__new__(Engine)
    engine.arch = "qwen3"
    engine.model = types.SimpleNamespace(forward_static=object())
    engine.cbatch = cbatch
    engine.paged_kv_storage = None
    engine.b1_graph_requests = 0
    engine.b1_graph_replays = 0
    engine.b1_eager_requests = 0
    engine.eager_decode_forward_calls = 0
    return engine


@unittest.skipIf(Engine is None, "torch is not installed in this interpreter")
class ServePathMetricsTests(unittest.TestCase):
    def test_cbatch_metrics_attest_graph_requests_and_replays(self):
        cbatch = types.SimpleNamespace(
            requests_submitted=3,
            decode_graph_replays=17,
        )
        metrics = _engine(cbatch=cbatch).path_metrics()
        self.assertEqual(metrics["serve_path"], "batched_graph_decode")
        self.assertEqual(metrics["model_path_requests"], 3)
        self.assertEqual(metrics["batched_graph_replays"], 17)
        self.assertEqual(metrics["eager_decode_forward_calls"], 0)

    def test_b1_mode_reports_graph_or_eager_from_runtime_switch(self):
        engine = _engine()
        with mock.patch.dict(os.environ, {"ENGINETAILOR_LLAMA_DECODE": "graph"}):
            self.assertEqual(
                engine.path_metrics()["serve_path"],
                "serialized_graph_decode",
            )
        with mock.patch.dict(os.environ, {"ENGINETAILOR_LLAMA_DECODE": "eager"}):
            self.assertEqual(
                engine.path_metrics()["serve_path"],
                "serialized_eager_decode",
            )


class ServePathProbeTests(unittest.TestCase):
    def test_probe_requires_request_and_replay_delta_without_eager_decode(self):
        responses = [
            {
                "serve_path": "batched_graph_decode",
                "batched_graph_requests": 4,
                "batched_graph_replays": 20,
                "eager_decode_forward_calls": 0,
            },
            {"choices": [{"text": "Watermelon is a fruit."}]},
            {
                "serve_path": "batched_graph_decode",
                "batched_graph_requests": 5,
                "batched_graph_replays": 23,
                "eager_decode_forward_calls": 0,
            },
        ]
        with mock.patch.object(
            probe_serve_path,
            "_json_request",
            side_effect=responses,
        ):
            ok, report = probe_serve_path.probe(
                "http://server",
                expect="batched_graph_decode",
                max_tokens=4,
                timeout=1,
            )
        self.assertTrue(ok, report)

    def test_probe_rejects_eager_decode_fallback(self):
        responses = [
            {
                "serve_path": "batched_graph_decode",
                "batched_graph_requests": 4,
                "batched_graph_replays": 20,
                "eager_decode_forward_calls": 0,
            },
            {"choices": [{"text": "answer"}]},
            {
                "serve_path": "batched_graph_decode",
                "batched_graph_requests": 5,
                "batched_graph_replays": 21,
                "eager_decode_forward_calls": 1,
            },
        ]
        with mock.patch.object(
            probe_serve_path,
            "_json_request",
            side_effect=responses,
        ):
            ok, report = probe_serve_path.probe(
                "http://server",
                expect="batched_graph_decode",
                max_tokens=4,
                timeout=1,
            )
        self.assertFalse(ok)
        self.assertEqual(report["deltas"]["eager_decode_forward_calls"], 1)


if __name__ == "__main__":
    unittest.main()
