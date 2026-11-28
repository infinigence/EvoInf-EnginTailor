from __future__ import annotations

import pytest
import torch

from enginetailor.runtime import (
    KVCapacityError,
    KVPagePool,
    PagedDecodeConfig,
    PagedKVError,
    PagedKVRuntime,
    TorchPagedKVRuntime,
    TorchPagedKVStorage,
    create_paged_decode_backend,
    known_paged_decode_backends,
    register_paged_decode_backend,
)


def test_page_pool_allocates_atomically_and_rejects_double_release() -> None:
    pool = KVPagePool(total_pages=3, page_size=4)
    pages = pool.allocate_many(2)
    assert pages == (0, 1)
    assert pool.stats().free_pages == 1

    with pytest.raises(KVCapacityError, match="requested=2, free=1"):
        pool.allocate_many(2)
    assert pool.stats().free_pages == 1

    pool.retain_many((pages[0],))
    pool.release_many(pages)
    assert pool.refcount(0) == 1
    assert pool.refcount(1) == 0
    pool.release_many((0,))
    with pytest.raises(PagedKVError, match="released too many"):
        pool.release_many((0,))


def test_forked_partial_page_copies_on_write_without_cross_request_alias() -> None:
    copies = []
    runtime = PagedKVRuntime(
        total_pages=4,
        page_size=4,
        copy_page=lambda source, target, valid: copies.append((source, target, valid)),
    )
    parent = runtime.create("parent")
    runtime.append("parent", 3)
    shared_page = parent.pages[0]
    child = runtime.fork("parent", "child")
    assert runtime.pool.refcount(shared_page) == 2

    mutation = runtime.append("child", 1)
    assert mutation.copied_tail is not None
    assert copies == [(shared_page, child.pages[0], 3)]
    assert parent.pages == (shared_page,)
    assert child.pages != parent.pages
    assert parent.physical_location(2) == (shared_page, 2)
    assert child.physical_location(3) == (child.pages[0], 3)
    runtime.assert_consistent()

    assert runtime.release("child")
    assert runtime.release("parent")
    assert runtime.pool.stats().free_pages == 4
    runtime.assert_consistent()


def test_aligned_fork_shares_complete_pages_and_allocates_a_new_tail() -> None:
    runtime = PagedKVRuntime(total_pages=3, page_size=4)
    parent = runtime.create("parent")
    runtime.append("parent", 4)
    child = runtime.fork("parent", "child")

    mutation = runtime.append("child", 1)
    assert mutation.copied_tail is None
    assert child.pages[0] == parent.pages[0]
    assert child.pages[1] != parent.pages[0]
    runtime.assert_consistent()


def test_radix_prefix_lookup_is_longest_match_and_page_backed() -> None:
    runtime = PagedKVRuntime(total_pages=8, page_size=4)
    warm = runtime.create("warm")
    runtime.append("warm", 8)
    tokens = tuple(range(8))
    runtime.cache_prefix("warm", tokens, length=4)
    runtime.cache_prefix("warm", tokens)

    four = runtime.create("four", prefix_tokens=(*tokens[:4], 99))
    eight = runtime.create("eight", prefix_tokens=(*tokens, 99))
    miss = runtime.create("miss", prefix_tokens=(99,))
    assert four.length == 4
    assert four.pages == warm.pages[:1]
    assert eight.length == 8
    assert eight.pages == warm.pages
    assert miss.length == 0 and miss.pages == ()
    runtime.assert_consistent()


def test_lru_prefix_eviction_reclaims_capacity_before_request_allocation() -> None:
    runtime = PagedKVRuntime(total_pages=3, page_size=4)
    runtime.create("warm")
    runtime.append("warm", 8)
    runtime.cache_prefix("warm", range(8))
    runtime.release("warm")
    assert runtime.pool.free_pages == 1
    assert len(runtime.prefixes) == 1

    request = runtime.create("large")
    runtime.append("large", 8)
    assert len(runtime.prefixes) == 0
    assert len(request.pages) == 2
    assert runtime.pool.free_pages == 1
    runtime.assert_consistent()


def test_oom_and_copy_failure_leave_block_table_and_counts_unchanged() -> None:
    runtime = PagedKVRuntime(total_pages=1, page_size=4)
    table = runtime.create("only")
    runtime.append("only", 4)
    before = (table.length, table.pages, runtime.pool.stats())
    with pytest.raises(KVCapacityError):
        runtime.append("only", 1)
    assert (table.length, table.pages, runtime.pool.stats()) == before

    def fail_copy(_source: int, _target: int, _valid: int) -> None:
        raise RuntimeError("copy failed")

    runtime = PagedKVRuntime(total_pages=3, page_size=4, copy_page=fail_copy)
    runtime.create("parent")
    runtime.append("parent", 2)
    child = runtime.fork("parent", "child")
    before = (child.length, child.pages, runtime.pool.stats())
    with pytest.raises(RuntimeError, match="copy failed"):
        runtime.append("child", 1)
    assert (child.length, child.pages, runtime.pool.stats()) == before
    runtime.assert_consistent()


def test_close_reclaims_active_and_cached_references_without_leaks() -> None:
    runtime = PagedKVRuntime(total_pages=12, page_size=4)
    runtime.create("root")
    runtime.append("root", 7)
    runtime.cache_prefix("root", range(7))
    for index in range(5):
        child = runtime.fork("root", f"child-{index}")
        runtime.append(child.request_id, index + 1)
    runtime.assert_consistent()

    runtime.close()
    assert runtime.pool.stats().free_pages == 12
    assert runtime.pool.stats().total_references == 0
    runtime.assert_consistent()


def test_torch_page_storage_preserves_cow_data_and_fixed_addresses() -> None:
    runtime = TorchPagedKVRuntime(
        n_layers=2,
        total_pages=4,
        page_size=4,
        n_kv_heads=2,
        head_dim=3,
        device="cpu",
        dtype=torch.float32,
    )
    storage_pointer = runtime.storage.data.data_ptr()
    parent = runtime.create("parent")
    mutation = runtime.append("parent", 3)
    keys = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
    values = keys + 100
    for layer in range(2):
        runtime.storage.write(layer, parent, mutation.old_length, keys + layer, values)

    child = runtime.fork("parent", "child")
    child_mutation = runtime.append("child", 1)
    new_key = torch.full((1, 2, 3), 999.0)
    new_value = torch.full((1, 2, 3), 1999.0)
    for layer in range(2):
        runtime.storage.write(
            layer,
            child,
            child_mutation.old_length,
            new_key,
            new_value,
        )

    parent_key, parent_value = runtime.storage.read(0, parent)
    child_key, child_value = runtime.storage.read(0, child)
    assert torch.equal(parent_key, keys)
    assert torch.equal(parent_value, values)
    assert torch.equal(child_key[:3], keys)
    assert torch.equal(child_value[:3], values)
    assert torch.equal(child_key[3:], new_key)
    assert torch.equal(child_value[3:], new_value)
    assert runtime.storage.data.data_ptr() == storage_pointer

    page_table = torch.empty(4, dtype=torch.int32)
    table_pointer = page_table.data_ptr()
    runtime.storage.materialize_block_table(child, page_table)
    assert page_table.data_ptr() == table_pointer
    assert page_table.tolist() == [child.pages[0], -1, -1, -1]
    runtime.assert_consistent()


def test_recycled_torch_page_is_cleared_before_new_request_observes_it() -> None:
    runtime = TorchPagedKVRuntime(
        n_layers=1,
        total_pages=1,
        page_size=4,
        n_kv_heads=1,
        head_dim=2,
        device="cpu",
        dtype=torch.float32,
    )
    old = runtime.create("old")
    mutation = runtime.append("old", 2)
    secret = torch.full((2, 1, 2), 7.0)
    runtime.storage.write(0, old, mutation.old_length, secret, secret)
    runtime.release("old")

    new = runtime.create("new")
    runtime.append("new", 1)
    key, value = runtime.storage.read(0, new)
    assert torch.count_nonzero(key) == 0
    assert torch.count_nonzero(value) == 0


def test_reference_decode_attention_consumes_pages_without_kv_gather() -> None:
    runtime = TorchPagedKVRuntime(
        n_layers=1,
        total_pages=4,
        page_size=2,
        n_kv_heads=1,
        head_dim=3,
        device="cpu",
        dtype=torch.float32,
    )
    table = runtime.create("decode")
    mutation = runtime.append("decode", 5)
    key = torch.tensor(
        [
            [[1.0, 0.0, 0.5]],
            [[0.0, 1.0, 0.5]],
            [[1.0, 1.0, 0.0]],
            [[0.5, 0.5, 1.0]],
            [[1.0, -1.0, 0.5]],
        ]
    )
    value = key + 2.0
    runtime.storage.write(0, table, mutation.old_length, key, value)
    query = torch.tensor([[[0.5, 1.0, -0.5], [1.0, -0.5, 0.25]]])

    actual = runtime.storage.decode_attention(0, table, query)
    expanded_key = key.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0)
    expanded_value = value.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0)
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
    torch.testing.assert_close(actual, expected)


def test_kv_cache_adapter_appends_all_layers_across_page_boundaries() -> None:
    storage = TorchPagedKVStorage(
        n_layers=2,
        capacity_pages=4,
        page_size=2,
        n_kv_heads=1,
        head_dim=1,
        device="cpu",
        dtype=torch.float32,
    )
    cache = storage.new_cache("request")
    for layer in range(2):
        key = torch.arange(layer * 10, layer * 10 + 3, dtype=torch.float32).reshape(
            3, 1, 1
        )
        value = key + 100
        key_all, value_all = cache.append(layer, key, value)
        assert torch.equal(key_all, key)
        assert torch.equal(value_all, value)
    cache.advance(3)

    assert cache.len == 3
    assert len(cache.block_table.pages) == 2
    cache.close()
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()


def test_kv_cache_adapter_fork_uses_device_page_copy_on_write() -> None:
    storage = TorchPagedKVStorage(
        n_layers=1,
        capacity_pages=3,
        page_size=4,
        n_kv_heads=1,
        head_dim=1,
        device="cpu",
        dtype=torch.float32,
    )
    parent = storage.new_cache("parent")
    parent_key = torch.tensor([1.0, 2.0]).reshape(2, 1, 1)
    parent.append(0, parent_key, parent_key + 100)
    parent.advance(2)
    shared_page = parent.block_table.pages[0]
    child = parent.fork("child")
    child_key = torch.tensor([3.0]).reshape(1, 1, 1)
    child.append(0, child_key, child_key + 100)
    child.advance(1)

    assert child.block_table.pages[0] != shared_page
    parent_k, parent_v = parent.materialize(0)
    child_k, child_v = child.materialize(0)
    assert parent_k[:, 0, 0].tolist() == [1, 2]
    assert parent_v[:, 0, 0].tolist() == [101, 102]
    assert child_k[:, 0, 0].tolist() == [1, 2, 3]
    assert child_v[:, 0, 0].tolist() == [101, 102, 103]


def test_invalid_kv_cache_append_does_not_allocate_or_open_a_step() -> None:
    storage = TorchPagedKVStorage(
        n_layers=1,
        capacity_pages=2,
        page_size=4,
        n_kv_heads=1,
        head_dim=2,
        device="cpu",
        dtype=torch.float32,
    )
    cache = storage.new_cache("request")
    before = storage.pool.stats()
    invalid = torch.ones(2, 2)
    with pytest.raises(PagedKVError, match="shape"):
        cache.append(0, invalid, invalid)
    assert storage.pool.stats() == before

    key = torch.ones(1, 1, 2)
    cache.append(0, key, key)
    cache.advance(1)
    assert cache.len == 1


def test_direct_decode_cache_returns_page_view_with_attention_parity() -> None:
    storage = TorchPagedKVStorage(
        n_layers=1,
        capacity_pages=3,
        page_size=4,
        n_kv_heads=1,
        head_dim=2,
        device="cpu",
        dtype=torch.float32,
    )
    storage.bind_decode_backend("reference", num_qo_heads=2, max_pages=3)
    cache = storage.new_cache("direct")
    prefix = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]])
    cache.append(0, prefix, prefix + 2)
    cache.advance(3)
    key = torch.tensor([[[0.5, -0.5]]])
    value = key + 2
    key_view, value_view = cache.append(0, key, value)
    assert key_view is value_view
    query = torch.tensor([[[0.25, 1.0], [1.0, -0.25]]])
    actual = key_view.decode_attention(query, scale=2**-0.5)
    materialized_key, materialized_value = storage.pages.read(
        0,
        cache.block_table,
    )
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            materialized_key.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            materialized_value.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            is_causal=False,
        )
        .squeeze(0)
        .transpose(0, 1)
    )
    torch.testing.assert_close(actual, expected)
    cache.advance(1)
    cache.close()
    storage.close()
    storage.runtime.assert_consistent()


def test_paged_decode_registry_is_strict_and_factories_bind_exact_config(
    monkeypatch,
) -> None:
    from enginetailor.runtime import paged_attention

    monkeypatch.setattr(paged_attention, "_BACKENDS", dict(paged_attention._BACKENDS))
    config = PagedDecodeConfig(
        device="cpu",
        dtype=torch.float32,
        num_qo_heads=2,
        num_kv_heads=1,
        head_dim=4,
        page_size=16,
        max_pages=2,
    )
    assert {"reference", "flashinfer"} <= known_paged_decode_backends()
    assert create_paged_decode_backend("reference", config).config == config
    with pytest.raises(PagedKVError, match="unknown paged-decode backend"):
        create_paged_decode_backend("missing", config)

    class InvalidBackend:
        name = "invalid"

        def __init__(self, selected):
            self.config = selected

        def run(self, storage, layer, query, table, *, scale=None):
            return query

    def factory(selected):
        return InvalidBackend(selected)

    register_paged_decode_backend("invalid", factory)
    assert create_paged_decode_backend("invalid", config).config == config
    with pytest.raises(PagedKVError, match="already registered"):
        register_paged_decode_backend("invalid", InvalidBackend)

    def mismatched_factory(selected):
        backend = InvalidBackend(
            PagedDecodeConfig(**{**selected.__dict__, "num_qo_heads": 4})
        )
        backend.name = "mismatched"
        return backend

    register_paged_decode_backend("mismatched", mismatched_factory)
    with pytest.raises(PagedKVError, match="violates its contract"):
        create_paged_decode_backend("mismatched", config)
