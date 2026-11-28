"""Optional real-CUDA lifecycle checks; not a substitute for the model gate."""

import pytest
import torch
from test_llama_target import cache, old_candidate, tiny

from enginetailor.models.llama.sm103_bf16_b1 import Binding, LlamaB1, PreparedWeights

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a broker-managed CUDA job"
)


def test_cuda_graph_borrowed_output_prefix_and_recapture():
    cfg, w = tiny("cuda")
    engine = LlamaB1(PreparedWeights.prepare(cfg, w), Binding(decode_graph=True))
    old = old_candidate(cfg, w, "cuda")
    baseline = cache("cuda")
    with engine.new_request(16) as state:
        prompt = torch.tensor([1, 2, 3], device="cuda")
        engine.prefill(prompt, state)
        old.forward_fast_eager(prompt, baseline)
        pointers = [x.data_ptr() for x in (*state.cache.k, *state.cache.v)]
        previous = None
        for tok in (4, 5, 6):
            token = torch.tensor([tok], device="cuda")
            got = engine.decode(token, state)
            want = old.forward_fast_eager(token, baseline)
            torch.testing.assert_close(got, want, rtol=0.03, atol=0.002)
            if previous is not None:
                assert got.data_ptr() == previous
            previous = got.data_ptr()
        assert pointers == [x.data_ptr() for x in (*state.cache.k, *state.cache.v)]
        graph = state.graph
        engine.extend(torch.tensor([7, 8], device="cuda"), state)
        assert state.graph is None
        engine.decode(torch.tensor([9], device="cuda"), state)
        assert state.graph is not graph and state.cache.len == 9
