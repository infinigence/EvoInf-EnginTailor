"""Shared paged-KV ownership, block tables, and radix-prefix bookkeeping.

This module is intentionally storage-agnostic. It defines the safety-critical
ownership rules that a CUDA/ROCm/other page tensor and paged-attention backend
must obey, and reports copy-on-write operations through an injected copy hook.
"""

from __future__ import annotations

import heapq
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


class PagedKVError(ValueError):
    """A paged-KV operation violates capacity, ownership, or isolation."""


class KVCapacityError(PagedKVError):
    """The page pool cannot satisfy an atomic allocation."""


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PagedKVError(f"{label} must be an integer >= 1")
    return value


def _request_id(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(character in value for character in ("\x00", "\n", "\r"))
    ):
        raise PagedKVError("request_id must be a canonical non-empty string")
    return value


@dataclass(frozen=True)
class PagePoolStats:
    total_pages: int
    free_pages: int
    referenced_pages: int
    total_references: int


class KVPagePool:
    """Deterministic fixed-size page allocator with strict reference counts."""

    def __init__(self, total_pages: int, page_size: int) -> None:
        self.total_pages = _positive_int(total_pages, "total_pages")
        self.page_size = _positive_int(page_size, "page_size")
        self._free = list(range(total_pages))
        heapq.heapify(self._free)
        self._refcounts = [0] * total_pages
        self._lock = threading.RLock()

    def _validate_page(self, page_id: Any) -> int:
        if (
            isinstance(page_id, bool)
            or not isinstance(page_id, int)
            or not 0 <= page_id < self.total_pages
        ):
            raise PagedKVError(f"invalid page id: {page_id!r}")
        return page_id

    @property
    def free_pages(self) -> int:
        with self._lock:
            return len(self._free)

    def refcount(self, page_id: int) -> int:
        page_id = self._validate_page(page_id)
        with self._lock:
            return self._refcounts[page_id]

    def allocate_many(self, count: int) -> tuple[int, ...]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise PagedKVError("allocation count must be an integer >= 0")
        with self._lock:
            if count > len(self._free):
                raise KVCapacityError(
                    f"paged KV exhausted: requested={count}, free={len(self._free)}"
                )
            pages = tuple(heapq.heappop(self._free) for _ in range(count))
            for page_id in pages:
                if self._refcounts[page_id] != 0:
                    raise AssertionError("free page has a non-zero reference count")
                self._refcounts[page_id] = 1
            return pages

    def retain_many(self, pages: Sequence[int]) -> None:
        normalized = tuple(self._validate_page(page_id) for page_id in pages)
        with self._lock:
            for page_id in normalized:
                if self._refcounts[page_id] < 1:
                    raise PagedKVError(f"cannot retain free page {page_id}")
            for page_id in normalized:
                self._refcounts[page_id] += 1

    def release_many(self, pages: Sequence[int]) -> None:
        normalized = tuple(self._validate_page(page_id) for page_id in pages)
        with self._lock:
            pending = list(self._refcounts)
            for page_id in normalized:
                pending[page_id] -= 1
                if pending[page_id] < 0:
                    raise PagedKVError(f"page {page_id} was released too many times")
            for page_id in normalized:
                self._refcounts[page_id] -= 1
                if self._refcounts[page_id] == 0:
                    heapq.heappush(self._free, page_id)

    def stats(self) -> PagePoolStats:
        with self._lock:
            referenced = sum(value > 0 for value in self._refcounts)
            return PagePoolStats(
                total_pages=self.total_pages,
                free_pages=len(self._free),
                referenced_pages=referenced,
                total_references=sum(self._refcounts),
            )


@dataclass(frozen=True)
class PageCopy:
    source_page: int
    target_page: int
    valid_tokens: int


@dataclass(frozen=True)
class BlockMutation:
    allocated_pages: tuple[int, ...]
    copied_tail: PageCopy | None
    old_length: int
    new_length: int


PageCopyHook = Callable[[int, int, int], None]
PagePrepareHook = Callable[[int], None]


class BlockTable:
    """Logical-token to physical-page mapping owned by one request."""

    def __init__(
        self,
        request_id: str,
        pool: KVPagePool,
        *,
        pages: Sequence[int] = (),
        length: int = 0,
        retain: bool = False,
    ) -> None:
        self.request_id = _request_id(request_id)
        if not isinstance(pool, KVPagePool):
            raise TypeError("pool must be a KVPagePool")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise PagedKVError("block-table length must be an integer >= 0")
        self.pool = pool
        self._pages = []
        for page_id in pages:
            pool.refcount(page_id)
            self._pages.append(page_id)
        if len(set(self._pages)) != len(self._pages):
            raise PagedKVError("a block table cannot alias one page twice")
        expected = (length + pool.page_size - 1) // pool.page_size
        if len(self._pages) != expected:
            raise PagedKVError(
                f"block-table page count {len(self._pages)} != required {expected}"
            )
        for page_id in self._pages:
            if pool.refcount(page_id) < 1:
                raise PagedKVError(f"block table references free page {page_id}")
        if retain:
            pool.retain_many(self._pages)
        self.length = length
        self._closed = False

    @property
    def pages(self) -> tuple[int, ...]:
        return tuple(self._pages)

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise PagedKVError(f"block table is closed: {self.request_id}")

    def required_pages_for_append(self, token_count: int) -> int:
        self._require_open()
        if (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 0
        ):
            raise PagedKVError("token_count must be an integer >= 0")
        if token_count == 0:
            return 0
        tail_used = self.length % self.pool.page_size
        copy_on_write = bool(
            tail_used and self._pages and self.pool.refcount(self._pages[-1]) > 1
        )
        final_pages = (
            self.length + token_count + self.pool.page_size - 1
        ) // self.pool.page_size
        additional = final_pages - len(self._pages)
        return additional + int(copy_on_write)

    def append(
        self,
        token_count: int,
        *,
        copy_page: PageCopyHook | None = None,
        prepare_page: PagePrepareHook | None = None,
    ) -> BlockMutation:
        required = self.required_pages_for_append(token_count)
        old_length = self.length
        if token_count == 0:
            return BlockMutation((), None, old_length, old_length)
        allocated = self.pool.allocate_many(required)
        copied_tail = None
        try:
            if prepare_page is not None:
                for page_id in allocated:
                    prepare_page(page_id)
            tail_used = old_length % self.pool.page_size
            needs_cow = bool(
                tail_used and self._pages and self.pool.refcount(self._pages[-1]) > 1
            )
            offset = 0
            if needs_cow:
                source = self._pages[-1]
                target = allocated[0]
                if copy_page is not None:
                    copy_page(source, target, tail_used)
                copied_tail = PageCopy(source, target, tail_used)
                self._pages[-1] = target
                self.pool.release_many((source,))
                offset = 1
            self._pages.extend(allocated[offset:])
            self.length += token_count
            return BlockMutation(
                allocated_pages=allocated,
                copied_tail=copied_tail,
                old_length=old_length,
                new_length=self.length,
            )
        except BaseException:
            self.pool.release_many(allocated)
            raise

    def fork(self, request_id: str) -> BlockTable:
        self._require_open()
        return BlockTable(
            request_id,
            self.pool,
            pages=self._pages,
            length=self.length,
            retain=True,
        )

    def physical_location(self, token_index: int) -> tuple[int, int]:
        self._require_open()
        if (
            isinstance(token_index, bool)
            or not isinstance(token_index, int)
            or not 0 <= token_index < self.length
        ):
            raise PagedKVError("token index is outside the block table")
        logical_page, offset = divmod(token_index, self.pool.page_size)
        return self._pages[logical_page], offset

    def close(self) -> None:
        if self._closed:
            return
        self.pool.release_many(self._pages)
        self._pages.clear()
        self.length = 0
        self._closed = True


@dataclass
class _PrefixEntry:
    tokens: tuple[int, ...]
    pages: tuple[int, ...]
    length: int
    last_used: int


class _RadixNode:
    __slots__ = ("children", "entry")

    def __init__(self) -> None:
        self.children: dict[int, _RadixNode] = {}
        self.entry: _PrefixEntry | None = None


class RadixPrefixIndex:
    """Longest-prefix index whose entries retain shared KV pages, not tensors."""

    def __init__(self, pool: KVPagePool) -> None:
        if not isinstance(pool, KVPagePool):
            raise TypeError("pool must be a KVPagePool")
        self.pool = pool
        self._root = _RadixNode()
        self._clock = 0
        self._entries: dict[tuple[int, ...], _PrefixEntry] = {}

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def insert(
        self,
        tokens: Sequence[int],
        table: BlockTable,
        *,
        length: int | None = None,
    ) -> None:
        table._require_open()
        normalized = tuple(tokens)
        if any(
            isinstance(token, bool) or not isinstance(token, int)
            for token in normalized
        ):
            raise PagedKVError("prefix tokens must be integers")
        selected = len(normalized) if length is None else length
        if (
            isinstance(selected, bool)
            or not isinstance(selected, int)
            or selected < 1
            or selected > len(normalized)
            or selected > table.length
        ):
            raise PagedKVError("prefix length is outside tokens/block table")
        if selected < table.length and selected % self.pool.page_size:
            raise PagedKVError(
                "a partial cached tail must be the request's current tail"
            )
        key = normalized[:selected]
        page_count = (selected + self.pool.page_size - 1) // self.pool.page_size
        pages = table.pages[:page_count]
        existing = self._entries.get(key)
        self.pool.retain_many(pages)
        if existing is not None:
            self.pool.release_many(existing.pages)
        entry = _PrefixEntry(key, pages, selected, self._tick())
        self._entries[key] = entry
        node = self._root
        for token in key:
            node = node.children.setdefault(token, _RadixNode())
        node.entry = entry

    def lookup(self, request_id: str, tokens: Sequence[int]) -> BlockTable | None:
        _request_id(request_id)
        if any(
            isinstance(token, bool) or not isinstance(token, int) for token in tokens
        ):
            raise PagedKVError("prefix tokens must be integers")
        node = self._root
        best = None
        for token in tokens:
            node = node.children.get(token)
            if node is None:
                break
            if node.entry is not None:
                best = node.entry
        if best is None:
            return None
        best.last_used = self._tick()
        return BlockTable(
            request_id,
            self.pool,
            pages=best.pages,
            length=best.length,
            retain=True,
        )

    def evict_one(self) -> bool:
        if not self._entries:
            return False
        key, entry = min(
            self._entries.items(),
            key=lambda item: (item[1].last_used, item[0]),
        )
        node = self._root
        ancestry = []
        for token in key:
            ancestry.append((node, token))
            node = node.children[token]
        node.entry = None
        self._entries.pop(key)
        self.pool.release_many(entry.pages)
        for parent, token in reversed(ancestry):
            child = parent.children[token]
            if child.entry is not None or child.children:
                break
            del parent.children[token]
        return True

    def evict_until_free(self, page_count: int) -> None:
        if (
            isinstance(page_count, bool)
            or not isinstance(page_count, int)
            or page_count < 0
        ):
            raise PagedKVError("page_count must be an integer >= 0")
        while self.pool.free_pages < page_count and self.evict_one():
            pass

    def clear(self) -> None:
        for entry in tuple(self._entries.values()):
            self.pool.release_many(entry.pages)
        self._entries.clear()
        self._root = _RadixNode()

    def __len__(self) -> int:
        return len(self._entries)


class PagedKVRuntime:
    """Own active request tables and coordinate prefix eviction with allocation."""

    def __init__(
        self,
        total_pages: int,
        page_size: int,
        *,
        copy_page: PageCopyHook | None = None,
        prepare_page: PagePrepareHook | None = None,
    ) -> None:
        if copy_page is not None and not callable(copy_page):
            raise TypeError("copy_page must be callable")
        if prepare_page is not None and not callable(prepare_page):
            raise TypeError("prepare_page must be callable")
        self.pool = KVPagePool(total_pages, page_size)
        self.prefixes = RadixPrefixIndex(self.pool)
        self._copy_page = copy_page
        self._prepare_page = prepare_page
        self._tables: dict[str, BlockTable] = {}
        self._lock = threading.RLock()

    def create(
        self,
        request_id: str,
        *,
        prefix_tokens: Sequence[int] | None = None,
    ) -> BlockTable:
        request_id = _request_id(request_id)
        with self._lock:
            if request_id in self._tables:
                raise PagedKVError(f"request already owns a block table: {request_id}")
            table = (
                self.prefixes.lookup(request_id, prefix_tokens)
                if prefix_tokens is not None
                else None
            )
            if table is None:
                table = BlockTable(request_id, self.pool)
            self._tables[request_id] = table
            return table

    def get(self, request_id: str) -> BlockTable:
        with self._lock:
            try:
                return self._tables[request_id]
            except KeyError as exc:
                raise PagedKVError(f"request has no block table: {request_id}") from exc

    def append(self, request_id: str, token_count: int) -> BlockMutation:
        with self._lock:
            table = self.get(request_id)
            required = table.required_pages_for_append(token_count)
            self.prefixes.evict_until_free(required)
            return table.append(
                token_count,
                copy_page=self._copy_page,
                prepare_page=self._prepare_page,
            )

    def fork(self, parent_id: str, child_id: str) -> BlockTable:
        child_id = _request_id(child_id)
        with self._lock:
            if child_id in self._tables:
                raise PagedKVError(f"request already owns a block table: {child_id}")
            child = self.get(parent_id).fork(child_id)
            self._tables[child_id] = child
            return child

    def cache_prefix(
        self,
        request_id: str,
        tokens: Sequence[int],
        *,
        length: int | None = None,
    ) -> None:
        with self._lock:
            self.prefixes.insert(tokens, self.get(request_id), length=length)

    def release(self, request_id: str) -> bool:
        with self._lock:
            table = self._tables.pop(request_id, None)
            if table is None:
                return False
            table.close()
            return True

    def close(self) -> None:
        with self._lock:
            for table in tuple(self._tables.values()):
                table.close()
            self._tables.clear()
            self.prefixes.clear()

    def assert_consistent(self) -> None:
        """Fail if active/cache references and allocator accounting diverge."""
        with self._lock:
            expected = [0] * self.pool.total_pages
            for table in self._tables.values():
                for page_id in table.pages:
                    expected[page_id] += 1
            for entry in self.prefixes._entries.values():
                for page_id in entry.pages:
                    expected[page_id] += 1
            actual = [self.pool.refcount(i) for i in range(self.pool.total_pages)]
            if actual != expected:
                raise AssertionError(
                    f"paged-KV reference mismatch: actual={actual}, expected={expected}"
                )
