from __future__ import annotations

# ruff: noqa: E402

import pytest

torch = pytest.importorskip("torch")

from enginetailor.runtime import TorchPagedKVStorage


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_flashinfer_storage_decode_path_matches_torch_on_gpu() -> None:
    pytest.importorskip("flashinfer")
    torch.manual_seed(7)
    storage = TorchPagedKVStorage(
        n_layers=1,
        capacity_pages=8,
        page_size=16,
        n_kv_heads=2,
        head_dim=128,
        device="cuda",
        dtype=torch.bfloat16,
        direct_decode=True,
    )
    storage.bind_decode_backend(
        "flashinfer",
        num_qo_heads=8,
        max_pages=8,
    )
    cache = storage.new_cache("gpu-parity")
    prefix_key = torch.randn(37, 2, 128, device="cuda", dtype=torch.bfloat16)
    prefix_value = torch.randn_like(prefix_key)
    cache.append(0, prefix_key, prefix_value)
    cache.advance(37)

    next_key = torch.randn(1, 2, 128, device="cuda", dtype=torch.bfloat16)
    next_value = torch.randn_like(next_key)
    key_view, value_view = cache.append(0, next_key, next_value)
    assert key_view is value_view
    query = torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16)
    decoder = storage.decode_backend.decoder
    graph_query = torch.empty_like(query)
    graph_query.copy_(query)
    stable_pointers = (
        storage.pages.data.data_ptr(),
        decoder.indices.data_ptr(),
        decoder.indptr.data_ptr(),
        decoder.last_page_len.data_ptr(),
        decoder.output.data_ptr(),
        graph_query.data_ptr(),
    )
    actual = key_view.decode_attention(query, scale=128**-0.5)
    key = torch.cat((prefix_key, next_key))
    value = torch.cat((prefix_value, next_value))
    expanded_key = key.repeat_interleave(4, dim=1).transpose(0, 1).unsqueeze(0)
    expanded_value = value.repeat_interleave(4, dim=1).transpose(0, 1).unsqueeze(0)
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            expanded_key,
            expanded_value,
            is_causal=False,
        )
        .squeeze(0)
        .transpose(0, 1)
    )
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    decoder.prepare(cache.block_table, scale=128**-0.5)
    for _ in range(3):
        decoder.run_prepared(graph_query, storage.pages.data[0])
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = decoder.run_prepared(graph_query, storage.pages.data[0])
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_output, expected, atol=2e-2, rtol=2e-2)
    cache.advance(1)

    # Grow from three physical pages to four after capture. Re-planning updates
    # only fixed metadata buffers; replay must consume the new block table.
    growth_key = torch.randn(11, 2, 128, device="cuda", dtype=torch.bfloat16)
    growth_value = torch.randn_like(growth_key)
    cache.append(0, growth_key, growth_value)
    cache.advance(11)
    query = torch.randn_like(query)
    decoder.prepare(cache.block_table, scale=128**-0.5)
    graph_query.copy_(query)
    graph.replay()
    torch.cuda.synchronize()
    actual = graph_output
    key = torch.cat((key, growth_key))
    value = torch.cat((value, growth_value))
    expanded_key = key.repeat_interleave(4, dim=1).transpose(0, 1).unsqueeze(0)
    expanded_value = value.repeat_interleave(4, dim=1).transpose(0, 1).unsqueeze(0)
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            expanded_key,
            expanded_value,
            is_causal=False,
        )
        .squeeze(0)
        .transpose(0, 1)
    )
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    assert stable_pointers == (
        storage.pages.data.data_ptr(),
        decoder.indices.data_ptr(),
        decoder.indptr.data_ptr(),
        decoder.last_page_len.data_ptr(),
        decoder.output.data_ptr(),
        graph_query.data_ptr(),
    )
    cache.close()
    storage.runtime.assert_consistent()
    storage.close()
