"""Paged-KV executor for the execution-neutral :mod:`runtime.scheduler`."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .contracts import DeploymentPolicy
from .paged_kv import PagedKVError
from .scheduler import (
    ScheduleAction,
    SchedulerAdmissionError,
    SchedulerMetrics,
    SchedulerPolicy,
    TerminalReason,
    UnifiedScheduler,
    WorkKind,
)
from .torch_paged_kv import TorchPagedKVCache, TorchPagedKVStorage


class SchedulerCapacityError(SchedulerAdmissionError):
    """Raised when bounded scheduler admission cannot accept more work."""


PagedForward = Callable[[torch.Tensor, TorchPagedKVCache], torch.Tensor]


@dataclass
class _PagedJob:
    request_id: str
    prompt_ids: torch.Tensor
    max_tokens: int
    out: object
    cache: TorchPagedKVCache
    prompt_offset: int
    submitted_ns: int
    first_action_ns: int | None = None
    last_output_ns: int | None = None
    token_id: int | None = None
    n_out: int = 0


class PagedContinuousBatchEngine:
    """Execute unified schedule actions against shared paged-KV ownership."""

    _SENTINEL = object()

    def __init__(
        self,
        *,
        forward: PagedForward,
        tokenizer: Any,
        eos_ids: set[int],
        storage: TorchPagedKVStorage,
        capacity: int,
        max_len: int,
        device: str | torch.device,
        prefix_cache: bool,
        max_queue_size: int | None = None,
        scheduler_policy: SchedulerPolicy | None = None,
    ) -> None:
        if not callable(forward):
            raise TypeError("forward must be callable")
        if not isinstance(storage, TorchPagedKVStorage):
            raise TypeError("storage must be a TorchPagedKVStorage")
        for value, label in ((capacity, "capacity"), (max_len, "max_len")):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{label} must be an integer >= 1")
        queue_limit = capacity * 4 if max_queue_size is None else max_queue_size
        if (
            isinstance(queue_limit, bool)
            or not isinstance(queue_limit, int)
            or queue_limit < 1
        ):
            raise ValueError("max_queue_size must be an integer >= 1")
        if not isinstance(prefix_cache, bool):
            raise TypeError("prefix_cache must be a boolean")
        if scheduler_policy is not None and (
            not isinstance(scheduler_policy, SchedulerPolicy)
            or scheduler_policy.capacity != capacity
        ):
            raise ValueError("scheduler_policy must match executor capacity")

        self.forward = forward
        self.tok = tokenizer
        self.eos_ids = set(eos_ids)
        self.storage = storage
        self.B = capacity
        self.max_len = max_len
        self.device = torch.device(device)
        self.prefix_cache = prefix_cache
        self.policy = DeploymentPolicy(max_queue_size=queue_limit)
        selected = scheduler_policy or SchedulerPolicy(
            capacity=capacity,
            max_queue_size=queue_limit,
        )
        self.scheduler = UnifiedScheduler(selected)
        self._jobs: dict[str, _PagedJob] = {}
        self._condition = threading.Condition(threading.RLock())
        self._accepting = True
        self._stop = False
        self.requests_submitted = 0
        self.requests_completed = 0
        self.requests_cancelled = 0
        self.requests_timed_out = 0
        self.requests_preempted = 0
        self.prefix_hits = 0
        self.prefix_tokens = 0
        self.prefill_forward_calls = 0
        self.decode_forward_calls = 0
        self.requests_failed = 0
        self.max_queue_depth = 0
        self.max_active_requests = 0
        self.max_queue_wait_ms = 0.0
        self.max_ttft_ms = 0.0
        self.max_itl_ms: float | None = None
        self.output_tokens = 0
        self._first_output_ns: int | None = None
        self._last_output_ns: int | None = None
        self.max_kv_cache_utilization = 0.0
        self._thread = threading.Thread(
            target=self._loop,
            name="enginetailor-paged-cbatch",
            daemon=True,
        )
        self._thread.start()

    @property
    def max_queue_size(self) -> int:
        return self.scheduler.policy.max_queue_size

    def configure_policy(self, policy: DeploymentPolicy) -> None:
        """Bind operator policy before admission while retaining work budgets."""
        if not isinstance(policy, DeploymentPolicy):
            raise TypeError("policy must be a DeploymentPolicy")
        with self._condition:
            if self._jobs:
                raise RuntimeError("cannot reconfigure a live paged scheduler")
            current = self.scheduler.policy
            self.policy = policy
            self.scheduler = UnifiedScheduler(
                SchedulerPolicy(
                    capacity=self.B,
                    max_queue_size=policy.max_queue_size,
                    prefill_token_budget=current.prefill_token_budget,
                    decode_token_budget=current.decode_token_budget,
                    max_prefill_chunk_tokens=current.max_prefill_chunk_tokens,
                    request_timeout_ms=policy.request_timeout_ms,
                    priority_levels=policy.priority_levels,
                    priority_aging_ms=current.priority_aging_ms,
                    preempt_lower_priority=current.preempt_lower_priority,
                )
            )

    def submit(
        self,
        prompt_text: str,
        max_tokens: int,
        *,
        deliver: object | None = None,
        request_id: str | None = None,
        priority: int = 0,
    ) -> object:
        if not isinstance(prompt_text, str) or not prompt_text:
            raise ValueError("prompt must be a non-empty string")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens must be an integer >= 1")
        selected_id = request_id or f"paged-{uuid.uuid4().hex}"
        ids = self.tok.encode(prompt_text).ids
        if not ids:
            raise ValueError("empty prompt after tokenize")
        if len(ids) + max_tokens + 8 > self.max_len:
            raise ValueError(
                f"prompt+max_tokens exceeds server max_len={self.max_len} "
                f"(prompt_tokens={len(ids)})"
            )
        output = deliver if deliver is not None else queue.Queue()
        submitted_ns = time.monotonic_ns()
        tokens = tuple(int(token) for token in ids)
        cache = self.storage.new_cache(
            selected_id,
            prefix_tokens=tokens if self.prefix_cache else None,
        )
        remaining = len(tokens) - cache.len
        if remaining < 1:
            cache.close()
            raise PagedKVError("prefix reuse must leave one prefill token")
        job = _PagedJob(
            request_id=selected_id,
            prompt_ids=torch.tensor(ids, dtype=torch.long, device=self.device),
            max_tokens=max_tokens,
            out=output,
            cache=cache,
            prompt_offset=cache.len,
            submitted_ns=submitted_ns,
        )
        try:
            with self._condition:
                if not self._accepting:
                    raise RuntimeError("paged scheduler is draining")
                self.scheduler.submit(
                    selected_id,
                    prompt_tokens=remaining,
                    max_new_tokens=max_tokens,
                    priority=priority,
                    now_ns=submitted_ns,
                )
                self._jobs[selected_id] = job
                self.requests_submitted += 1
                self.max_queue_depth = max(
                    self.max_queue_depth,
                    self.scheduler.queued_count,
                )
                if cache.len:
                    self.prefix_hits += 1
                    self.prefix_tokens += cache.len
                self._condition.notify_all()
        except SchedulerAdmissionError as exc:
            cache.close()
            raise SchedulerCapacityError("paged scheduler admission is full") from exc
        except BaseException:
            cache.close()
            raise
        return output

    def submit_request(
        self,
        request: object,
        *,
        deliver: object | None = None,
    ) -> object:
        from .requests import GenerationRequest

        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        return self.submit(
            request.prompt,
            request.max_tokens,
            deliver=deliver,
            request_id=request.request_id,
            priority=request.priority,
        )

    def cancel(self, request_id: str) -> bool:
        with self._condition:
            cancelled = self.scheduler.cancel(request_id)
            if cancelled:
                self._condition.notify_all()
            return cancelled

    def drain(self, timeout_ms: int | None = None) -> None:
        if timeout_ms is not None and (
            isinstance(timeout_ms, bool)
            or not isinstance(timeout_ms, int)
            or timeout_ms < 0
        ):
            raise ValueError("timeout_ms must be an integer >= 0")
        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        with self._condition:
            self._accepting = False
            while self._jobs:
                if deadline is None:
                    self._condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "paged scheduler drain timed out with "
                        f"{len(self._jobs)} request(s)"
                    )
                self._condition.wait(remaining)

    def close(self) -> None:
        with self._condition:
            if self._stop:
                return
            self._accepting = False
            self._stop = True
            for request_id in tuple(self._jobs):
                self.scheduler.cancel(request_id)
            self._condition.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=10.0)
            if self._thread.is_alive():
                raise TimeoutError("paged scheduler worker did not stop")

    def metrics_snapshot(self) -> SchedulerMetrics:
        with self._condition:
            generation_tps = None
            if (
                self.output_tokens > 1
                and self._first_output_ns is not None
                and self._last_output_ns is not None
                and self._last_output_ns > self._first_output_ns
            ):
                generation_tps = (
                    (self.output_tokens - 1)
                    * 1_000_000_000
                    / (self._last_output_ns - self._first_output_ns)
                )
            return SchedulerMetrics(
                submitted=self.requests_submitted,
                completed=self.requests_completed,
                cancelled=self.requests_cancelled,
                timed_out=self.requests_timed_out,
                preempted=self.requests_preempted,
                failed=self.requests_failed,
                max_queue_depth=self.max_queue_depth,
                max_active_requests=self.max_active_requests,
                max_queue_wait_ms=self.max_queue_wait_ms,
                max_ttft_ms=self.max_ttft_ms,
                max_itl_ms=self.max_itl_ms,
                generation_tps=generation_tps,
                max_kv_cache_utilization=self.max_kv_cache_utilization,
            )

    def _observe_kv_utilization(self) -> None:
        stats = self.storage.pool.stats()
        utilization = (stats.total_pages - stats.free_pages) / stats.total_pages
        self.max_kv_cache_utilization = max(
            self.max_kv_cache_utilization,
            utilization,
        )

    def _put(self, job: _PagedJob, item: object) -> None:
        put = getattr(job.out, "put", None)
        if not callable(put):
            raise TypeError("delivery sink must implement put()")
        put(item)

    def _retire(
        self,
        request_id: str,
        *,
        reason: TerminalReason,
        emit_terminal: bool,
    ) -> None:
        with self._condition:
            job = self._jobs.pop(request_id, None)
        if job is None:
            return
        job.cache.close()
        if emit_terminal:
            self._put(job, ("", reason.value))
        self._put(job, self._SENTINEL)
        if reason is TerminalReason.CANCELLED:
            self.requests_cancelled += 1
        elif reason is TerminalReason.TIMEOUT:
            self.requests_timed_out += 1
        elif reason is TerminalReason.PREEMPTED:
            self.requests_preempted += 1
        with self._condition:
            self.requests_completed += 1
            self._condition.notify_all()

    def _fail(self, request_id: str, exc: BaseException) -> None:
        with self._condition:
            self.scheduler.finish(request_id, TerminalReason.FAILED)
            job = self._jobs.get(request_id)
        if job is not None:
            self._put(job, exc)
            self.requests_failed += 1
        self._retire(
            request_id,
            reason=TerminalReason.FAILED,
            emit_terminal=False,
        )

    def _publish_prefix(self, job: _PagedJob) -> None:
        if not self.prefix_cache:
            return
        tokens = tuple(int(token) for token in job.prompt_ids.tolist())
        cacheable = (
            (len(tokens) - 1)
            // self.storage.pages.page_size
            * self.storage.pages.page_size
        )
        if cacheable:
            self.storage.runtime.cache_prefix(
                job.cache.block_table.request_id,
                tokens,
                length=cacheable,
            )

    def _complete_token(self, job: _PagedJob, token_id: int) -> None:
        now_ns = time.monotonic_ns()
        job.token_id = token_id
        job.n_out += 1
        if job.n_out == 1:
            self.max_ttft_ms = max(
                self.max_ttft_ms,
                (now_ns - job.submitted_ns) / 1_000_000,
            )
        if job.last_output_ns is not None:
            itl_ms = (now_ns - job.last_output_ns) / 1_000_000
            self.max_itl_ms = max(self.max_itl_ms or 0.0, itl_ms)
        job.last_output_ns = now_ns
        self.output_tokens += 1
        if self._first_output_ns is None:
            self._first_output_ns = now_ns
        self._last_output_ns = now_ns
        self._observe_kv_utilization()
        piece = self.tok.decode([token_id], skip_special_tokens=True)
        hit_eos = token_id in self.eos_ids
        hit_length = job.n_out >= job.max_tokens
        hit_context = job.cache.len >= self.max_len - 1
        terminal = hit_eos or hit_length or hit_context
        finish = "stop" if hit_eos else ("length" if terminal else None)
        self._put(job, (piece, finish))
        with self._condition:
            reached_limit = self.scheduler.record_output(job.request_id)
            if terminal or reached_limit:
                self.scheduler.finish(job.request_id)
        if terminal or reached_limit:
            self._retire(
                job.request_id,
                reason=TerminalReason.FINISHED,
                emit_terminal=False,
            )

    def _execute_prefill(self, action: ScheduleAction) -> None:
        job = self._jobs[action.request_id]
        stop = job.prompt_offset + action.token_budget
        chunk = job.prompt_ids[job.prompt_offset:stop]
        logits = self.forward(chunk, job.cache)
        self.prefill_forward_calls += 1
        job.prompt_offset = stop
        with self._condition:
            terminal = self.scheduler.poll_terminal(job.request_id)
        if terminal is not None:
            self._execute_terminal(terminal)
            return
        if job.prompt_offset == int(job.prompt_ids.numel()):
            self._publish_prefix(job)
            self._complete_token(job, int(logits[-1].argmax()))

    def _execute_decode(self, action: ScheduleAction) -> None:
        job = self._jobs[action.request_id]
        if job.token_id is None:
            raise RuntimeError("decode scheduled before prefill produced a token")
        one = torch.tensor([job.token_id], dtype=torch.long, device=self.device)
        logits = self.forward(one, job.cache)
        self.decode_forward_calls += 1
        with self._condition:
            terminal = self.scheduler.poll_terminal(job.request_id)
        if terminal is not None:
            self._execute_terminal(terminal)
            return
        self._complete_token(job, int(logits[-1].argmax()))

    def _execute_terminal(self, action: ScheduleAction) -> None:
        assert action.terminal_reason is not None
        self._retire(
            action.request_id,
            reason=action.terminal_reason,
            emit_terminal=action.terminal_reason
            in {
                TerminalReason.CANCELLED,
                TerminalReason.TIMEOUT,
                TerminalReason.PREEMPTED,
            },
        )

    def _execute(self, action: ScheduleAction) -> None:
        try:
            if action.kind is not WorkKind.TERMINATE:
                job = self._jobs[action.request_id]
                if job.first_action_ns is None:
                    job.first_action_ns = time.monotonic_ns()
                    self.max_queue_wait_ms = max(
                        self.max_queue_wait_ms,
                        (job.first_action_ns - job.submitted_ns) / 1_000_000,
                    )
            if action.kind is WorkKind.PREFILL:
                self._execute_prefill(action)
            elif action.kind is WorkKind.DECODE:
                self._execute_decode(action)
            else:
                self._execute_terminal(action)
        except BaseException as exc:  # noqa: BLE001
            self._fail(action.request_id, exc)

    @torch.inference_mode()
    def _loop(self) -> None:
        try:
            while True:
                with self._condition:
                    if self._stop:
                        break
                    actions = self.scheduler.cycle()
                    self.max_active_requests = max(
                        self.max_active_requests,
                        self.scheduler.active_count,
                    )
                    if not actions:
                        self._condition.wait(timeout=0.01)
                        continue
                for action in actions:
                    self._execute(action)
        finally:
            with self._condition:
                remaining = tuple(self._jobs)
                for request_id in remaining:
                    self.scheduler.finish(request_id, TerminalReason.CANCELLED)
            for request_id in remaining:
                self._retire(
                    request_id,
                    reason=TerminalReason.CANCELLED,
                    emit_terminal=True,
                )


__all__ = ["PagedContinuousBatchEngine", "SchedulerCapacityError"]
