from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from enginetailor import sglang_routing_replay_overlay as overlay


def test_overlay_binds_fused_runner_to_exact_layer_context() -> None:
    observed: list[int | None] = []

    class FakeRunner:
        def run(self, value):
            observed.append(overlay._CURRENT_LAYER.get())
            return value

    class FakeMethod:
        def create_moe_runner(self, layer, config):
            del config
            self.runner = FakeRunner()
            return "created"

    fp8_module = SimpleNamespace(Fp8MoEMethod=FakeMethod)
    runner_module = SimpleNamespace(MoeRunner=FakeRunner)
    overlay._patch_fp8(fp8_module)
    overlay._patch_runner(runner_module)

    method = FakeMethod()
    assert method.create_moe_runner(SimpleNamespace(layer_id=17), object()) == "created"
    assert method.runner.run("value") == "value"
    assert observed == [17]
    assert overlay._CURRENT_LAYER.get() is None


def test_overlay_passes_replay_buffer_to_same_flashinfer_call(monkeypatch) -> None:
    captures = []

    class FakeCapturer:
        num_layers = 48
        topk_size = 8

        def capture(self, layer_id, replay):
            captures.append((layer_id, replay))

    capturer = FakeCapturer()
    routed_module = ModuleType("sglang.srt.state_capturer.routed_experts")
    routed_module.get_global_experts_capturer = lambda: capturer
    monkeypatch.setitem(
        sys.modules, "sglang.srt.state_capturer.routed_experts", routed_module
    )

    replay = SimpleNamespace(shape=(5, 8), dtype="int16", device="cuda:0")
    torch_module = ModuleType("torch")
    torch_module.int16 = "int16"
    torch_module.empty = lambda shape, dtype, device: replay
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "same-production-result"

    flashinfer_module = SimpleNamespace(trtllm_fp8_block_scale_moe=original)
    overlay._patch_flashinfer(flashinfer_module)
    token = overlay._CURRENT_LAYER.set(9)
    try:
        result = flashinfer_module.trtllm_fp8_block_scale_moe(
            hidden_states=SimpleNamespace(shape=(5, 64), device="cuda:0"),
            top_k=8,
        )
    finally:
        overlay._CURRENT_LAYER.reset(token)

    assert result == "same-production-result"
    assert calls[0][1]["routing_replay_out"] is replay
    assert captures == [(9, replay)]
