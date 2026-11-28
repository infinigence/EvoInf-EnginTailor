"""OpenAI-compatible HTTP server for the CUDA Llama and Qwen3 engines.

Exposes the shipped Llama (or Qwen3) candidate decode over
``POST /v1/completions`` and ``POST /v1/chat/completions`` with SSE streaming,
so any OpenAI-protocol client or load generator can drive EngineTailor the same
way it drives SGLang. "VibeSys" in this module names an external
accuracy checker and concurrency-16 benchmark used during development; neither
is part of this repository. "c16" means 16 concurrent requests.

Default path (Qwen3 and Llama when ``--capacity > 1``): **continuous batching**
over ``BatchedGraphDecoder`` (capacity slots, mid-flight admit/retire — same
design as ``enginetailor.models.qwen3.scheduler``). Set ``--capacity 1`` or ``ENGINETAILOR_SERVE_CBATCH=0``
to force the serialized B=1 graph path.

Usage::

    export ENGINETAILOR_MODEL_DIR=/path/to/Qwen3-4B
    conda activate sglang
    python -m enginetailor.serve_openai --arch qwen3 --host 127.0.0.1 --port 18133 \\
        --capacity 16 --max-len 2048

    # then, from any OpenAI-protocol client:
    curl http://127.0.0.1:18133/v1/chat/completions -H 'Content-Type: application/json' \\
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Iterable, Optional

import torch
from tokenizers import Tokenizer

try:
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.responses import PlainTextResponse, StreamingResponse
except ModuleNotFoundError:  # optional HTTP-server deps; import inert without them
    FastAPI = HTTPException = Request = Response = PlainTextResponse = StreamingResponse = None

from .engine_plan import (
    DEEPGEMM_FEATURES,
    CapabilitySnapshot,
    ExecutionPlan,
    PlanError,
    TargetSpec,
    assert_runtime_environment,
    compile_execution_plan,
    project_runtime_environment,
)
from enginetailor.models.qwen3.graph_decode import BatchedGraphDecoder, GraphDecoder
from .kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir
from enginetailor.models.qwen3.loader import load_qwen3 as load_hf
from .runtime.contracts import RuntimeContractError
from .runtime.generation import (
    ReferenceTokenSampler,
    StopSequenceMatcher,
    TokenSelection,
)
from .runtime.requests import (
    FinishReason,
    GenerationCapabilities,
    GenerationRequest,
    OutputEvent,
    OutputOptions,
    SamplingParameters,
    StopConditions,
    StructuredOutput,
    TokenLogprob,
    TokenLogprobs,
    Usage,
)
from .runtime.scheduler import (
    SchedulerAdmissionError,
    SchedulerMetrics,
    SchedulerPolicy,
    TerminalReason,
    UnifiedScheduler,
    WorkKind,
)
from .runtime.service_control import (
    AdmissionContext,
    AdmissionError,
    AdmissionGrant,
    AdmissionPermit,
    AdmissionPipeline,
    AuthenticationError,
    RateLimitError,
    RateLimitExceeded,
    ServiceRequestContext,
    TenantAccessError,
    TenantAdmissionController,
)


def _detect_cuda_capabilities() -> CapabilitySnapshot:
    """Observe the replay host, including hardware identity, exactly once."""
    try:
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
    except Exception as exc:  # noqa: BLE001 - startup must fail closed
        raise PlanError(f"cannot observe CUDA target capabilities: {exc}") from exc
    detected = CapabilitySnapshot.detect("cuda")
    attributes = dict(detected.attributes)
    attributes.update(
        {
            "compute_capability": f"{properties.major}.{properties.minor}",
            "cuda_runtime": str(torch.version.cuda or ""),
            "device_name": str(properties.name),
            "total_memory_bytes": str(int(properties.total_memory)),
        }
    )
    return CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=detected.flashinfer,
        sgl_kernel=detected.sgl_kernel,
        sglang_jit=detected.sglang_jit,
        triton=detected.triton,
        fa4=detected.fa4,
        deepgemm=detected.deepgemm,
        attributes=tuple(sorted(attributes.items())),
    )


def _capability_snapshots_match(
    planned: CapabilitySnapshot,
    observed: CapabilitySnapshot,
) -> bool:
    """Compare exactly, except for feature fields unknown to early v1 plans."""
    planned_value = planned.to_dict()
    observed_value = observed.to_dict()
    planned_attributes = planned_value["attributes"]
    observed_attributes = observed_value["attributes"]
    for feature in DEEPGEMM_FEATURES:
        if feature not in planned_attributes:
            observed_attributes.pop(feature, None)
    return planned_value == observed_value


def _model_artifact_binding(model_dir: str) -> tuple[str, set[str], str]:
    """Resolve a local/Hugging Face cache path to model aliases and revision."""
    path = Path(model_dir)
    aliases = {path.name}
    revision = ""
    canonical = path.name
    parts = path.parts
    if "snapshots" in parts:
        index = len(parts) - 1 - tuple(reversed(parts)).index("snapshots")
        if index + 1 < len(parts):
            revision = parts[index + 1]
        for part in reversed(parts[:index]):
            if part.startswith("models--"):
                repo_id = part[len("models--") :].replace("--", "/")
                aliases.update({repo_id, repo_id.rsplit("/", 1)[-1]})
                canonical = repo_id
                break
    config_path = path / "config.json"
    try:
        config = json.loads(config_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        config = {}
    if isinstance(config, dict):
        configured = config.get("_name_or_path")
        if isinstance(configured, str) and configured.strip():
            configured = configured.rstrip("/")
            aliases.update({configured, configured.rsplit("/", 1)[-1]})
        commit = config.get("_commit_hash")
        if isinstance(commit, str) and commit.strip():
            revision = commit.strip()
    return canonical, aliases, revision


def _validate_model_binding(
    target: TargetSpec,
    *,
    aliases: set[str],
    discovered_revision: str,
) -> None:
    planned_model = target.model.rstrip("/")
    inline_revision = ""
    if "@" in planned_model:
        planned_model, inline_revision = planned_model.rsplit("@", 1)
    planned_aliases = {planned_model, planned_model.rsplit("/", 1)[-1]}
    if not {item.casefold() for item in planned_aliases} & {
        item.casefold() for item in aliases
    }:
        raise PlanError(
            "execution plan model does not match model_dir "
            f"({target.model!r} not in {sorted(aliases)!r})"
        )
    requested_revision = target.revision or inline_revision
    if target.revision and inline_revision and target.revision != inline_revision:
        raise PlanError("TargetSpec model@revision disagrees with revision field")
    if requested_revision:
        if not discovered_revision:
            raise PlanError(
                "execution plan pins a model revision, but model_dir does not "
                "expose a verifiable snapshot/_commit_hash"
            )
        if not (
            discovered_revision.startswith(requested_revision)
            or requested_revision.startswith(discovered_revision)
        ):
            raise PlanError(
                "execution plan revision does not match model_dir "
                f"({requested_revision!r} != {discovered_revision!r})"
            )


def _llama_chat_prompt(user: str, system: str | None = None) -> str:
    parts = ["<|begin_of_text|>"]
    if system:
        parts.append(
            f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
        )
    parts.append(
        f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return "".join(parts)


def _qwen_chat_prompt(user: str, system: str | None = None) -> str:
    sys = system or "You are a helpful assistant."
    # Match VibeSys / HF apply_chat_template(..., enable_thinking=False):
    # empty <think></think> steers Qwen3 off the thinking channel so accuracy
    # gates see the final answer, not chain-of-thought.
    return (
        f"<|im_start|>system\n{sys}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _messages_to_prompt(arch: str, messages: list[dict]) -> str:
    system = None
    user_parts: list[str] = []
    for m in messages:
        role = (m.get("role") or "").lower()
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                c.get("text", "") if isinstance(c, dict) else str(c) for c in content
            )
        if role == "system":
            system = str(content)
        elif role == "user":
            user_parts.append(str(content))
        elif role == "assistant":
            # Fold prior turns into the user blob for the thin single-turn template.
            user_parts.append(f"(assistant previously said: {content})")
    user = "\n".join(user_parts) if user_parts else ""
    if arch == "llama":
        return _llama_chat_prompt(user, system)
    return _qwen_chat_prompt(user, system)


def _sse_async_delivery_enabled(
    execution_plan: ExecutionPlan | None = None,
) -> bool:
    """Select the per-request SSE token-delivery path (task
    llama31-sm100-serve-sse-gil-decontention-r3, backlog LS14, cell 10).

    ON  : async-native delivery — the decode thread hands each produced item to
          a per-request ``asyncio.Queue`` via a single
          ``loop.call_soon_threadsafe(q.put_nowait, item)`` and the SSE coroutine
          ``await q.get()``s it natively. No per-token ThreadPoolExecutor hop and
          no per-token ``concurrent.futures.Future`` machinery
          (``set_result`` / ``_call_set_state`` / ``set_running_or_notify_cancel``).
    OFF : byte-identical legacy ``run_in_executor(None, sync_q.get)`` bridge — a
          blocking ``queue.Queue.get()`` on a pool thread per token.

    LS13 attribution (runs/llama31-sm100-serve-scheduler-attribution §§3b-3c):
    c16 is GIL-bound single-process; the per-token executor bridge held 42.3% of
    the one GIL (0.769 ms/step). ON removes that seam. Rollback / OFF arm:
    ``ENGINETAILOR_SERVE_SSE_ASYNC_DELIVERY=0``.
    """
    if execution_plan is not None:
        return execution_plan.serve.sse_async_delivery
    return os.environ.get("ENGINETAILOR_SERVE_SSE_ASYNC_DELIVERY", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


class _AsyncDelivery:
    """GIL-cheap async-native SSE delivery sink for the cbatch decode thread.

    Duck-types the ``.put(item)`` half of the ``queue.Queue`` interface that the
    decode thread already uses via ``_emit`` / ``_finish`` / ``_fail`` — so the
    admit/retire loop is byte-unchanged; only the sink object differs. Each item
    is handed to the event loop with ONE ``call_soon_threadsafe(put_nowait, ...)``
    instead of unblocking a ``run_in_executor`` future per token.

    Thread-safety / ordering (hard service invariants preserved):
    * the decode thread and the asyncio loop run in different threads;
      ``call_soon_threadsafe`` is the correct one-way bridge and ``put_nowait``
      executes on the loop thread, so the ``asyncio.Queue`` is never mutated
      cross-thread;
    * a single producer thread schedules callbacks in FIFO order and the loop
      runs them in that order, so per-token emission order, EOS / max_tokens /
      max-context finish reasons, and per-request counts are identical to OFF;
    * the queue is unbounded (like the legacy ``queue.Queue``), so ``put_nowait``
      never blocks or drops — no token is reordered, duplicated, or lost.

    This mirrors the pattern already used by ``_token_queue_b1`` in this file.
    """

    __slots__ = ("_loop", "_q")

    def __init__(
        self, loop: "asyncio.AbstractEventLoop", q: "asyncio.Queue[object]"
    ) -> None:
        self._loop = loop
        self._q = q

    def put(self, item: object) -> None:
        # call_soon_threadsafe schedules put_nowait on the loop thread (FIFO).
        self._loop.call_soon_threadsafe(self._q.put_nowait, item)


@dataclass
class _Job:
    request_id: str
    prompt_ids: torch.Tensor
    max_tokens: int
    # (text, finish|None) | Exception | None-sentinel. A ``queue.Queue`` on the
    # legacy OFF path; an ``_AsyncDelivery`` sink on the async-native path. The
    # decode thread only ever calls ``.put`` on it, so both duck-type identically.
    out: object
    submitted_ns: int = 0
    first_action_ns: int | None = None
    last_output_ns: int | None = None


@dataclass
class _Slot:
    job: _Job
    n_out: int = 0  # tokens already emitted (incl. prefill-first)


class ContinuousBatchEngine:
    """HTTP-facing continuous batcher on top of BatchedGraphDecoder.

    Same admit/retire loop as ``enginetailor.models.qwen3.scheduler.Scheduler``, but each completed
    token is pushed to the request's queue for SSE streaming (instead of
    buffering until the whole batch drains).
    """

    _SENTINEL = object()

    def __init__(
        self,
        model,
        tok: Tokenizer,
        eos_ids: set[int],
        capacity: int,
        max_len: int,
        *,
        use_llama_g1_prefill: bool = False,
        qwen_two_graph_mode: str = "0",
        execution_plan: ExecutionPlan | None = None,
    ):
        if execution_plan is not None:
            target = execution_plan.target
            if target.capacity != capacity or target.max_len != max_len:
                raise PlanError(
                    "continuous-batch shape does not match the execution plan"
                )
        self.model = model
        self.tok = tok
        self.eos_ids = eos_ids
        self.B = capacity
        self.max_len = max_len
        self.device = model.device
        self.execution_plan = execution_plan
        self.use_llama_g1_prefill = (
            execution_plan.serve.llama_g1_prefill
            if execution_plan is not None
            else bool(use_llama_g1_prefill)
        )
        self.qwen_two_graph_mode = (
            execution_plan.serve.qwen_two_graph_mode
            if execution_plan is not None
            else str(qwen_two_graph_mode)
        )
        self.qwen_two_graph = None

        # Fair mixed-prompt serving: never take the identical-row fast path.
        if execution_plan is None:
            os.environ.setdefault("ENGINETAILOR_IDENTICAL_BATCH_FASTPATH", "0")
            os.environ.setdefault("ENGINETAILOR_UNIFORM_INDEX", "0")
        # Context-scaled (bucketed) decode attention DEFAULT-ON for the served
        # Llama AND Qwen3 cbatch paths. The bucketing/dispatch mechanism in
        # BatchedGraphDecoder is arch-generic (the flag is read
        # arch-generically at graph_decode.py) and forward_static_batched
        # derives its attention key length from k_buf[0].shape[1], so slicing
        # KV to bucket_len propagates through both the SDPA path and any
        # _fi_session(B, max_len) session (keyed by (B, max_len)) with no
        # model.py edit. Llama LS8 WIN (task llama31-sm100-serve-postoverlap-
        # attn-scale): exact opposite-order c16 A/B +8.43%/+5.55%, pooled
        # +9.17%; focused decode saving 0.611 ms/step; 100% graph faithfulness
        # + 40/40 service parity. Qwen S3 transfer (task
        # qwen3-4b-sm100-serve-attn-context-bucket): same finding — real
        # VibeSys c16 per-row context <=190 << max_len=2048 (~90.7% wasted),
        # single 256 bucket covers 100%. Scoped to Llama/Qwen3 via setdefault
        # so bench / gate paths keep the env-default OFF (byte-identical);
        # explicit ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE=0 is the full-max_len rollback.
        if execution_plan is None and type(model).__name__ in ("Llama", "Qwen3"):
            os.environ.setdefault("ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE", "1")
        # Default-ON: uniform-length admit uses forward_prefill_batched.
        self.use_batched_prefill = (
            execution_plan.serve.batched_prefill
            if execution_plan is not None
            else os.environ.get(
                "ENGINETAILOR_SERVE_BATCHED_PREFILL", "1"
            ).strip().lower() not in ("0", "false", "off", "no")
        )
        # Optional coalesce window (ms) before admit when >=2 waiting, so
        # Poisson arrivals can form a same-length micro-batch. 0 = off.
        if execution_plan is not None:
            self.admit_gather_ms = execution_plan.serve.admit_gather_ms
        else:
            try:
                self.admit_gather_ms = float(
                    os.environ.get("ENGINETAILOR_SERVE_ADMIT_GATHER_MS", "0").strip()
                    or "0"
                )
            except ValueError:
                self.admit_gather_ms = 0.0
        # Pad-to-bucket admit (task qwen3-4b-sm100-serve-cbatch-pad): group the
        # leading FIFO prefix of waiting jobs whose real lengths stay within
        # ENGINETAILOR_SERVE_PAD_MAX_RATIO of each other, pad to the group max length,
        # and run ONE batched prefill. Raises effective G under diverse-length
        # arrivals where the S1 exact-same-length prefix was almost always G=1.
        # FIFO wait-order preserved (contiguous prefix, no length reorder = S1
        # ANTI). Kill-switch ENGINETAILOR_SERVE_PAD_BUCKET=0 falls back to S1 exact-len.
        self.use_pad_bucket = (
            execution_plan.serve.pad_bucket
            if execution_plan is not None
            else (
                self.use_batched_prefill
                and os.environ.get(
                    "ENGINETAILOR_SERVE_PAD_BUCKET", "1"
                ).strip().lower() not in ("0", "false", "off", "no")
            )
        )
        if execution_plan is not None:
            self.pad_max_ratio = execution_plan.serve.pad_max_ratio
        else:
            try:
                self.pad_max_ratio = float(
                    os.environ.get("ENGINETAILOR_SERVE_PAD_MAX_RATIO", "2.0").strip()
                    or "2.0"
                )
            except ValueError:
                self.pad_max_ratio = 2.0
        # Admit hit-rate instrumentation: total admit groups and how many had
        # G>=2 (i.e. actually batched). Surfaced on /health.
        self.admit_groups = 0
        self.admit_groups_batched = 0
        self.admit_rows = 0
        self.admit_rows_batched = 0
        # Serve-path attestation. These counters distinguish real
        # BatchedGraphDecoder traffic from an HTTP shortcut or eager fallback.
        self.requests_submitted = 0
        self.requests_completed = 0
        self.requests_cancelled = 0
        self.requests_timed_out = 0
        self.requests_preempted = 0
        self.requests_failed = 0
        self.max_queue_depth = 0
        self.max_active_requests = 0
        self.max_queue_wait_ms = 0.0
        self.max_ttft_ms = 0.0
        self.max_itl_ms: float | None = None
        self.output_tokens = 0
        self._first_output_ns: int | None = None
        self._last_output_ns: int | None = None
        self.decode_graph_replays = 0

        # Device-feedback retirement-overlap decode loop (task
        # llama31-sm100-serve-cbatch-retire-overlap). DEFAULT-ON after the c16 WIN
        # (+51.3% pooled aggregate tok/s, noise-valid opposite-order pairs, GATE
        # PASS, service-semantic parity 32/32). ON = `_loop_overlap`: launch each
        # decode replay with the next input token fed back ON DEVICE and observe
        # the previous step's tokens (detok/SSE/retire) concurrently with the next
        # graph, hiding the measured ~3.7 ms/step host-serialized inter-graph
        # GPU-idle gap (collapsed to ~0.31 ms/step). Rollback to the exact
        # synchronous `_loop`: ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP=0.
        self.use_retire_overlap = (
            execution_plan.serve.retire_overlap
            if execution_plan is not None
            else os.environ.get(
                "ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP", "1"
            ).strip().lower() not in ("0", "false", "off", "no")
        )

        print(
            f"capturing continuous-batch decode graph "
            f"(capacity={capacity}, max_len={max_len}) ...",
            flush=True,
        )
        t0 = time.perf_counter()
        self.dec = BatchedGraphDecoder(
            model,
            capacity,
            max_len,
            graph_plan=(
                execution_plan.graph if execution_plan is not None else None
            ),
        )
        # Capture with empty firsts; idx stays non-uniform-safe (see scheduler.py).
        self.dec.uniform_index_decode = False
        self.dec.identical_batch = False
        self.dec.capture([0] * capacity)
        self.dec.uniform_index_decode = False
        torch.cuda.synchronize()
        print(f"decode graph ready in {time.perf_counter() - t0:.1f}s", flush=True)
        # Candidate Graph A is captured only after Graph B owns its final,
        # address-stable decoder KV.  Mode 0 remains the byte-identical current
        # Qwen singleton path; invalid/unsupported/capture-failed modes fail
        # closed and keep the same exact fallback.
        if type(model).__name__ == "Qwen3":
            from .backends.qwen_two_graph import QwenTwoGraphRuntime

            self.qwen_two_graph = QwenTwoGraphRuntime(
                model, self.dec, self.qwen_two_graph_mode
            )
            if (
                execution_plan is not None
                and self.qwen_two_graph_mode == "1"
                and self.qwen_two_graph.effective_mode != "1"
            ):
                raise PlanError(
                    "planned Qwen two-graph runtime failed to activate: "
                    f"{self.qwen_two_graph.reason}"
                )
        # Pre-touch serve staging KV so the first multi-admit does not allocate.
        if self.use_batched_prefill:
            warm = [
                torch.arange(10, 18, device=model.device, dtype=torch.long),
                torch.arange(20, 28, device=model.device, dtype=torch.long),
            ]
            self.dec.prefill_slots([0, 1], warm)
            if self.use_pad_bucket:
                # Warm the mixed-length pad path too (buffers + last-gather).
                warm_pad = [
                    torch.arange(10, 16, device=model.device, dtype=torch.long),
                    torch.arange(20, 28, device=model.device, dtype=torch.long),
                ]
                self.dec.prefill_slots_padded([0, 1], warm_pad)

        self.incoming: "queue.Queue[Optional[_Job]]" = queue.Queue()
        self.slots: list[Optional[_Slot]] = [None] * capacity
        self.tok_ids = [0] * capacity
        self.pos = [0] * capacity
        self._stop = False
        self._condition = threading.Condition(threading.RLock())
        self._accepting = True
        self._jobs: dict[str, _Job] = {}
        self.deployment_policy = None
        self.scheduler = UnifiedScheduler(
            SchedulerPolicy(
                capacity=capacity,
                max_queue_size=max(capacity * 4, 1),
                prefill_token_budget=capacity * max_len,
                decode_token_budget=capacity,
                max_prefill_chunk_tokens=max_len,
            )
        )
        loop_target = self._loop_overlap if self.use_retire_overlap else self._loop
        self._thread = threading.Thread(
            target=loop_target, name="enginetailor-cbatch", daemon=True
        )
        self._thread.start()

    def submit(
        self,
        prompt_text: str,
        max_tokens: int,
        *,
        deliver: object | None = None,
        request_id: str | None = None,
        priority: int = 0,
    ) -> object:
        selected_id = request_id or f"contiguous-{uuid.uuid4().hex}"
        ids = self.tok.encode(prompt_text).ids
        if not ids:
            raise ValueError("empty prompt after tokenize")
        if len(ids) + max_tokens + 8 > self.max_len:
            raise ValueError(
                f"prompt+max_tokens exceeds server max_len={self.max_len} "
                f"(prompt_tokens={len(ids)})"
            )
        # OFF: a blocking sync queue drained per token by run_in_executor.
        # ON: an _AsyncDelivery sink (created by the caller with the running loop
        # + a per-request asyncio.Queue) — the decode thread's identical
        # ``out.put(...)`` calls then deliver GIL-cheaply via call_soon_threadsafe.
        out: object = deliver if deliver is not None else queue.Queue()
        prompt = torch.tensor(ids, dtype=torch.long, device=self.device)
        submitted_ns = time.monotonic_ns()
        job = _Job(
            request_id=selected_id,
            prompt_ids=prompt,
            max_tokens=max_tokens,
            out=out,
            submitted_ns=submitted_ns,
        )
        try:
            with self._condition:
                if not self._accepting:
                    raise RuntimeError("continuous scheduler is draining")
                self.scheduler.submit(
                    selected_id,
                    prompt_tokens=len(ids),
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
                self.incoming.put(job)
        except SchedulerAdmissionError as exc:
            raise RuntimeError("continuous scheduler admission is full") from exc
        return out

    def submit_request(self, request: GenerationRequest) -> object:
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        return self.submit(
            request.prompt,
            request.max_tokens,
            request_id=request.request_id,
            priority=request.priority,
        )

    def configure_policy(self, policy) -> None:
        from .runtime.contracts import DeploymentPolicy

        if not isinstance(policy, DeploymentPolicy):
            raise TypeError("policy must be a DeploymentPolicy")
        with self._condition:
            if self._jobs:
                raise RuntimeError("cannot reconfigure a live scheduler")
            self.deployment_policy = policy
            self.scheduler = UnifiedScheduler(
                SchedulerPolicy(
                    capacity=self.B,
                    max_queue_size=policy.max_queue_size,
                    prefill_token_budget=self.B * self.max_len,
                    decode_token_budget=self.B,
                    max_prefill_chunk_tokens=self.max_len,
                    request_timeout_ms=policy.request_timeout_ms,
                    priority_levels=policy.priority_levels,
                )
            )

    def cancel(self, request_id: str) -> bool:
        with self._condition:
            return self.scheduler.cancel(request_id)

    def drain(self, timeout_ms: int | None = None) -> None:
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
                        "continuous scheduler drain timed out with "
                        f"{len(self._jobs)} request(s)"
                    )
                self._condition.wait(remaining)

    def close(self) -> None:
        with self._condition:
            self._accepting = False
            self._stop = True
            for request_id in tuple(self._jobs):
                self.scheduler.cancel(request_id)
        self.incoming.put(None)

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
            )

    def _observe_output(self, job: _Job) -> None:
        now_ns = time.monotonic_ns()
        if job.last_output_ns is not None:
            itl_ms = (now_ns - job.last_output_ns) / 1_000_000
            self.max_itl_ms = max(self.max_itl_ms or 0.0, itl_ms)
        job.last_output_ns = now_ns
        self.output_tokens += 1
        if self._first_output_ns is None:
            self._first_output_ns = now_ns
        self._last_output_ns = now_ns

    def _decode_piece(self, token_id: int) -> str:
        return self.tok.decode([token_id], skip_special_tokens=True)

    def _emit(self, job: _Job, piece: str, finish: Optional[str]) -> None:
        job.out.put((piece, finish))

    def _finish(self, job: _Job) -> None:
        with self._condition:
            self.scheduler.finish(job.request_id)
            if self._jobs.pop(job.request_id, None) is not None:
                self.requests_completed += 1
            self._condition.notify_all()
        job.out.put(self._SENTINEL)

    def _fail(self, job: _Job, exc: BaseException) -> None:
        with self._condition:
            self.scheduler.finish(job.request_id, TerminalReason.FAILED)
            self._jobs.pop(job.request_id, None)
            self.requests_failed += 1
            self.requests_completed += 1
            self._condition.notify_all()
        job.out.put(exc)
        job.out.put(self._SENTINEL)

    def _prefill_one(self, slot: int, prompt_ids: torch.Tensor) -> tuple[int, int]:
        """Dispatch Qwen Graph A, then exact Qwen/Llama singleton fallbacks."""
        if self.qwen_two_graph is not None:
            failures_before = int(
                getattr(self.qwen_two_graph, "failure_count", 0)
            )
            result = self.qwen_two_graph.try_prefill(slot, prompt_ids)
            if result is not None:
                return result
            execution_plan = getattr(self, "execution_plan", None)
            if (
                execution_plan is not None
                and execution_plan.serve.qwen_two_graph_mode == "1"
                and int(getattr(self.qwen_two_graph, "failure_count", 0))
                > failures_before
            ):
                raise RuntimeError(
                    "the execution plan binds Qwen two-graph prefill, but its "
                    "replay failed"
                )
        execution_plan = getattr(self, "execution_plan", None)
        if (
            execution_plan is not None
            and execution_plan.target.arch == "qwen3"
        ):
            if execution_plan.graph.prefill_mode == "oracle":
                return self.dec.prefill_slot(
                    slot,
                    prompt_ids,
                    use_forward_prefill=False,
                )
            return self.dec.prefill_slots([slot], [prompt_ids])[0]
        return self.dec.prefill_slot(
            slot,
            prompt_ids,
            use_forward_prefill=self.use_llama_g1_prefill,
        )

    def _install_after_prefill(
        self, slot: int, job: _Job, length: int, first: int
    ) -> None:
        """Emit the prefill-argmax token and either keep or free the slot."""
        self.slots[slot] = _Slot(job=job, n_out=0)
        self.pos[slot] = length
        self.tok_ids[slot] = first
        if self.use_retire_overlap:
            # Overlap loop feeds decode inputs on device; a fresh admit overrides
            # the device-fed argmax for its slot with this prefill's first token.
            self.dec.set_slot_input(slot, first)
        piece = self._decode_piece(first)
        self.slots[slot].n_out = 1
        self._observe_output(job)
        if job.submitted_ns:
            self.max_ttft_ms = max(
                self.max_ttft_ms,
                (time.monotonic_ns() - job.submitted_ns) / 1_000_000,
            )
        with self._condition:
            self.scheduler.record_output(job.request_id)
        if first in self.eos_ids:
            self._emit(job, piece, "stop")
            self._finish(job)
            self.slots[slot] = None
            self.tok_ids[slot], self.pos[slot] = 0, 0
            return
        finish = "length" if job.max_tokens <= 1 else None
        self._emit(job, piece, finish)
        if finish:
            self._finish(job)
            self.slots[slot] = None
            self.tok_ids[slot], self.pos[slot] = 0, 0

    def _drain_incoming(self) -> None:
        while True:
            try:
                item = self.incoming.get_nowait()
            except queue.Empty:
                return
            if item is None:
                self._stop = True
                return
            self._available[item.request_id] = item

    def _terminate_action(self, action) -> None:
        request_id = action.request_id
        job = self._jobs.get(request_id)
        if job is None:
            return
        self._available.pop(request_id, None)
        for slot, current in enumerate(self.slots):
            if current is not None and current.job is job:
                self.slots[slot] = None
                self.tok_ids[slot], self.pos[slot] = 0, 0
                break
        if action.terminal_reason is TerminalReason.CANCELLED:
            self.requests_cancelled += 1
        elif action.terminal_reason is TerminalReason.TIMEOUT:
            self.requests_timed_out += 1
        elif action.terminal_reason is TerminalReason.PREEMPTED:
            self.requests_preempted += 1
        job.out.put(("", action.terminal_reason.value))
        self._finish(job)

    def _poll_job_terminal(self, job: _Job) -> bool:
        with self._condition:
            action = self.scheduler.poll_terminal(job.request_id)
        if action is None:
            return False
        self._terminate_action(action)
        return True

    def _admit(self) -> tuple[frozenset[str], frozenset[str]]:
        """Consume one scheduler cycle and return decode/new-prefill grants.

        The contiguous decoder captures one fixed-capacity graph.  A row that
        is resident but not selected cannot simply be parked: replay would
        overwrite that request's KV at the parked position.  The loop therefore
        launches only when every resident request has a DECODE grant.  Freshly
        prefetched rows are reported separately so the loop can defer the whole
        graph by one cycle without treating that expected boundary as an error.
        """
        self._drain_incoming()
        with self._condition:
            actions = self.scheduler.cycle()
            self.max_active_requests = max(
                self.max_active_requests,
                self.scheduler.active_count,
            )
        selected = []
        decode_grants: set[str] = set()
        for action in actions:
            if action.kind is WorkKind.TERMINATE:
                self._terminate_action(action)
            elif action.kind is WorkKind.PREFILL:
                job = self._available.pop(action.request_id, None)
                if job is None:
                    continue
                if job.first_action_ns is None:
                    job.first_action_ns = time.monotonic_ns()
                    self.max_queue_wait_ms = max(
                        self.max_queue_wait_ms,
                        (job.first_action_ns - job.submitted_ns) / 1_000_000,
                    )
                if action.token_budget != int(job.prompt_ids.numel()):
                    self._fail(
                        job,
                        RuntimeError(
                            "contiguous graph executor requires whole-prompt "
                            "prefill actions"
                        ),
                    )
                    continue
                selected.append(job)
            elif action.kind is WorkKind.DECODE:
                decode_grants.add(action.request_id)
        self._waiting.extend(selected)
        free = [s for s in range(self.B) if self.slots[s] is None]
        if not free or not self._waiting:
            return frozenset(decode_grants), frozenset()

        installed: set[str] = set()

        if (
            self.use_batched_prefill
            and self.admit_gather_ms > 0
            and len(self._waiting) >= 2
            and len(free) >= 2
        ):
            time.sleep(self.admit_gather_ms / 1e3)
            self._drain_incoming()
            free = [s for s in range(self.B) if self.slots[s] is None]
            if not free or not self._waiting:
                return

        if not self.use_batched_prefill:
            while free and self._waiting:
                s = free.pop(0)
                job = self._waiting.pop(0)
                try:
                    length, first = self._prefill_one(s, job.prompt_ids)
                except Exception as exc:  # noqa: BLE001
                    self._fail(job, exc)
                    continue
                if self._poll_job_terminal(job):
                    continue
                self._install_after_prefill(s, job, length, first)
                if self.slots[s] is not None:
                    installed.add(job.request_id)
            return frozenset(decode_grants), frozenset(installed)

        # FIFO opportunistic batching: take the longest same-length prefix of
        # the waiting queue that fits in free slots. Do NOT reorder by length
        # (length-priority reordering regressed e2e vs FIFO tip in S1 cand1).
        # With pad-to-bucket on, the group predicate widens from exact-length to
        # "within pad_max_ratio of the running group min/max", padded to the
        # group max (see BatchedGraphDecoder.prefill_slots_padded).
        while free and self._waiting:
            L0 = int(self._waiting[0].prompt_ids.numel())
            take = 1
            gmin = gmax = L0
            while take < len(free) and take < len(self._waiting):
                Lk = int(self._waiting[take].prompt_ids.numel())
                if self.use_pad_bucket:
                    nmin, nmax = min(gmin, Lk), max(gmax, Lk)
                    # Bound padding waste: only extend the FIFO prefix while the
                    # group's max/min length stays within pad_max_ratio.
                    if nmax > nmin * self.pad_max_ratio:
                        break
                    gmin, gmax = nmin, nmax
                elif Lk != L0:
                    break
                take += 1
            jobs = [self._waiting.pop(0) for _ in range(take)]
            slots = [free.pop(0) for _ in range(take)]
            self.admit_groups += 1
            self.admit_rows += take
            if take >= 2:
                self.admit_groups_batched += 1
                self.admit_rows_batched += take
            try:
                if take == 1:
                    results = [self._prefill_one(slots[0], jobs[0].prompt_ids)]
                elif self.use_pad_bucket:
                    results = self.dec.prefill_slots_padded(
                        slots, [j.prompt_ids for j in jobs]
                    )
                else:
                    results = self.dec.prefill_slots(
                        slots, [j.prompt_ids for j in jobs]
                    )
            except Exception as exc:  # noqa: BLE001
                for j in jobs:
                    self._fail(j, exc)
                continue
            for s, job, (length, first) in zip(slots, jobs, results):
                if self._poll_job_terminal(job):
                    continue
                self._install_after_prefill(s, job, length, first)
                if self.slots[s] is not None:
                    installed.add(job.request_id)
        return frozenset(decode_grants), frozenset(installed)

    def _decode_batch_ready(
        self,
        decode_grants: frozenset[str],
        newly_prefilled: frozenset[str],
    ) -> bool:
        """Fail closed when fixed-row replay cannot honor scheduler grants."""
        active = frozenset(
            slot.job.request_id for slot in self.slots if slot is not None
        )
        unexpected = active - decode_grants - newly_prefilled
        extra = decode_grants - active
        if unexpected or extra:
            detail = []
            if unexpected:
                detail.append(f"ungranted_active={sorted(unexpected)!r}")
            if extra:
                detail.append(f"granted_inactive={sorted(extra)!r}")
            raise RuntimeError(
                "contiguous fixed-capacity graph cannot honor this decode "
                "action set: " + ", ".join(detail)
            )
        # A newly-prefilled resident row has no DECODE grant in this cycle.
        # Defer the entire fixed graph; the next cycle can grant every row.
        return active == decode_grants

    def _busy(self) -> bool:
        return (
            any(sl is not None for sl in self.slots)
            or bool(self._waiting)
            or bool(self._available)
            or bool(self._jobs)
            or not self.incoming.empty()
        )

    def _shutdown_jobs(self) -> None:
        for request_id in tuple(self._jobs):
            job = self._jobs.get(request_id)
            if job is None:
                continue
            job.out.put(("", TerminalReason.CANCELLED.value))
            self._finish(job)

    @torch.inference_mode()
    def _loop(self) -> None:
        self._waiting: list[_Job] = []
        self._available: dict[str, _Job] = {}
        while not self._stop:
            decode_grants, newly_prefilled = self._admit()
            if not any(sl is not None for sl in self.slots):
                # Idle: block briefly for the next job instead of spinning.
                try:
                    item = self.incoming.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                self._available[item.request_id] = item
                continue

            if not self._decode_batch_ready(decode_grants, newly_prefilled):
                continue

            for s in range(self.B):
                if self.slots[s] is None:
                    self.tok_ids[s], self.pos[s] = 0, 0

            nxt = self.dec.replay(self.tok_ids, self.pos)
            self.decode_graph_replays += 1
            for s in range(self.B):
                slot = self.slots[s]
                if slot is None:
                    continue
                job = slot.job
                tid = int(nxt[s])
                if self._poll_job_terminal(job):
                    continue
                self.tok_ids[s] = tid
                self.pos[s] += 1
                slot.n_out += 1
                with self._condition:
                    self.scheduler.record_output(job.request_id)
                piece = self._decode_piece(tid)
                self._observe_output(job)
                if tid in self.eos_ids:
                    self._emit(job, piece, "stop")
                    self._finish(job)
                    self.slots[s] = None
                    self.tok_ids[s], self.pos[s] = 0, 0
                    continue
                hit_len = slot.n_out >= job.max_tokens
                hit_ctx = self.pos[s] >= self.max_len - 1
                finish = "length" if (hit_len or hit_ctx) else None
                self._emit(job, piece, finish)
                if finish:
                    self._finish(job)
                    self.slots[s] = None
                    self.tok_ids[s], self.pos[s] = 0, 0
        self._shutdown_jobs()

    # --- device-feedback retirement-overlap decode loop -----------------------
    @torch.inference_mode()
    def _loop_overlap(self) -> None:
        """Depth-1 pipelined decode loop that hides the host-serialized
        inter-graph gap (task llama31-sm100-serve-cbatch-retire-overlap).

        Per iteration: (1) admit into free slots, (2) LAUNCH the next decode
        replay over the currently-active slots with the next input token fed back
        ON DEVICE (``BatchedGraphDecoder.replay_overlap_launch`` — no host token
        roundtrip), then (3) COMMIT the PREVIOUS launched step (detok / SSE /
        retire) while THIS graph runs on the GPU. So each step's host work
        overlaps the next graph, collapsing the measured p50 3.726 ms/step
        GPU-idle gap toward the graph duration.

        Correctness (see TASK service invariants):
        * token N+1 consumes token N's exact device argmax (input_ids<-next_ids
          on device inside the launch);
        * AT MOST ONE speculative graph step: a step is launched over the active
          set before the previous step's retirements are observed, so a row that
          retires produces exactly one unobserved token. That token is DISCARDED
          by the slot-identity guard in ``_commit_overlap`` (a retired+readmitted
          slot holds a NEW _Slot object) — never emitted, so EOS / max_tokens /
          max-context retire at the same logical boundary as the synchronous loop;
        * a retired row's speculative KV write at its old position is overwritten
          by the next admit's prefill (KV mirror from position 0); active-slot
          positions are host-tracked and only ever +1 for continuing rows;
        * FIFO admission, pad/G=1 policy, prefill, B=1, Qwen and oracle paths are
          untouched (this loop only runs for llama/qwen cbatch with the toggle).

        VERDICT: kept behind ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP; OFF is the exact
        synchronous `_loop`. See RESULT.md for the paired c16 verdict.
        """
        self._waiting = []
        self._available = {}
        dec = self.dec
        pending = None  # (event, parity, snapshot: list[(slot, job, launch_pos)])
        step = 0
        while not self._stop:
            decode_grants, newly_prefilled = self._admit()
            active = [s for s in range(self.B) if self.slots[s] is not None]
            if not active:
                if pending is not None:
                    self._commit_overlap(pending)
                    pending = None
                # Idle: block briefly for the next job instead of spinning.
                try:
                    item = self.incoming.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                self._available[item.request_id] = item
                continue

            if not self._decode_batch_ready(decode_grants, newly_prefilled):
                if pending is not None:
                    self._commit_overlap(pending)
                    pending = None
                continue

            # Park idle slots so their (ignored) row decodes at position 0.
            for s in range(self.B):
                if self.slots[s] is None:
                    self.pos[s] = 0

            parity = step & 1
            ev = dec.replay_overlap_launch(list(self.pos), parity)
            self.decode_graph_replays += 1
            snapshot = [(s, self.slots[s], self.pos[s]) for s in active]
            for s in active:
                self.pos[s] += 1
            new_pending = (ev, parity, snapshot)

            # Observe/commit the PREVIOUS step now — overlaps THIS graph.
            if pending is not None:
                self._commit_overlap(pending)
            pending = new_pending
            step += 1

        if pending is not None:
            self._commit_overlap(pending)
        self._shutdown_jobs()

    def _commit_overlap(self, pending) -> None:
        """Detok / emit / retire one launched step's tokens (previous pipeline
        stage). Discards the speculative token of any slot that has since retired
        or been reassigned (slot-identity guard: a retired+readmitted slot holds a
        NEW _Slot object, so its speculative token is not attributed to the new
        job)."""
        ev, parity, snapshot = pending
        nxt = self.dec.read_pinned(parity)  # blocks on graph + async D2H
        for s, slot_snap, launch_pos in snapshot:
            cur = self.slots[s]
            if cur is None or cur is not slot_snap:
                # retired or reassigned since launch -> speculative token, discard.
                continue
            job = cur.job
            tid = int(nxt[s])
            if self._poll_job_terminal(job):
                continue
            self.tok_ids[s] = tid
            cur.n_out += 1
            with self._condition:
                self.scheduler.record_output(job.request_id)
            piece = self._decode_piece(tid)
            self._observe_output(job)
            if tid in self.eos_ids:
                self._emit(job, piece, "stop")
                self._finish(job)
                self.slots[s] = None
                self.tok_ids[s], self.pos[s] = 0, 0
                continue
            hit_len = cur.n_out >= job.max_tokens
            hit_ctx = (launch_pos + 1) >= self.max_len - 1
            finish = "length" if (hit_len or hit_ctx) else None
            self._emit(job, piece, finish)
            if finish:
                self._finish(job)
                self.slots[s] = None
                self.tok_ids[s], self.pos[s] = 0, 0


class Engine:
    """Loaded model + generate path (continuous-batch or serialized B=1)."""

    def __init__(
        self,
        arch: str,
        model_dir: str,
        max_len: int,
        capacity: int,
        *,
        target_spec: TargetSpec | None = None,
        capabilities: CapabilitySnapshot | None = None,
        execution_plan: ExecutionPlan | None = None,
        environ=None,
        legacy_mode: bool = False,
    ):
        if not isinstance(legacy_mode, bool):
            raise TypeError("legacy_mode must be a boolean")
        if legacy_mode and any(
            value is not None
            for value in (target_spec, capabilities, execution_plan, environ)
        ):
            raise PlanError(
                "legacy_mode cannot be combined with target, capability, plan, "
                "or injected-environment inputs"
            )
        self.arch = arch
        self.model_dir = model_dir
        self.max_len = max_len
        self.capacity = capacity
        self.device = "cuda"
        self.lock = asyncio.Lock()  # used only by the B=1 fallback path
        self.gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="enginetailor-gpu")
        (
            self.model_artifact_id,
            model_aliases,
            discovered_revision,
        ) = _model_artifact_binding(model_dir)
        self.model_id = self.model_artifact_id
        self.execution_plan: ExecutionPlan | None = None
        self.target_spec: TargetSpec | None = None
        self._graph: GraphDecoder | None = None
        self._graph_captured = False
        self.cbatch: Optional[ContinuousBatchEngine] = None
        self.b1_graph_requests = 0
        self.b1_graph_replays = 0
        self.b1_eager_requests = 0
        self.eager_decode_forward_calls = 0
        self._closed = False
        self.paged_kv_storage = None
        self.paged_kv_prefix_hits = 0
        self.paged_kv_prefix_tokens = 0

        # Qwen3 and Llama share one plan-aware construction boundary. Backend-
        # local compatibility selectors are projected once below; they are not
        # allowed to become a second runtime planner.
        if arch in ("qwen3", "llama") and not legacy_mode:
            runtime_env = os.environ if environ is None else environ
            observed_capabilities = _detect_cuda_capabilities()
            if capabilities is not None and not _capability_snapshots_match(
                capabilities,
                observed_capabilities,
            ):
                raise PlanError(
                    "supplied capabilities disagree with observed host capabilities"
                )
            if execution_plan is not None:
                if target_spec is not None and target_spec != execution_plan.target:
                    raise PlanError(
                        "target_spec and execution_plan.target disagree"
                    )
                _validate_model_binding(
                    execution_plan.target,
                    aliases=model_aliases,
                    discovered_revision=discovered_revision,
                )
                if not _capability_snapshots_match(
                    execution_plan.capabilities,
                    observed_capabilities,
                ):
                    raise PlanError(
                        "observed capabilities disagree with "
                        "execution_plan.capabilities"
                    )
                plan = execution_plan
            else:
                if target_spec is None:
                    capability_attributes = dict(
                        observed_capabilities.attributes
                    )
                    hardware = capability_attributes.get(
                        "device_name",
                        "CUDA device",
                    )
                    if arch == "qwen3":
                        precision = (
                            "fp8"
                            if str(
                                runtime_env.get("ENGINETAILOR_PREFILL_GEMM", "bf16")
                            ).strip().lower()
                            in ("fp8", "auto")
                            else "bf16"
                        )
                    else:
                        precision = (
                            "fp8"
                            if str(
                                runtime_env.get(
                                    "ENGINETAILOR_LLAMA_DECODE_GEMM_FP8",
                                    "0",
                                )
                            ).strip().lower()
                            in ("1", "true", "on", "yes")
                            else "bf16"
                        )
                    target_spec = TargetSpec(
                        model=self.model_artifact_id,
                        hardware=hardware,
                        workload="openai-serving",
                        arch=arch,
                        precision=precision,
                        device_kind="cuda",
                        capacity=capacity,
                        max_len=max_len,
                        served_model_name=self.model_artifact_id,
                        revision=discovered_revision,
                    )
                plan = compile_execution_plan(
                    target_spec,
                    observed_capabilities,
                    environ=runtime_env,
                )
            if (
                plan.target.arch != arch
                or plan.target.capacity != capacity
                or plan.target.max_len != max_len
                or plan.target.device_kind != "cuda"
            ):
                raise PlanError(
                    "execution plan target does not match Engine "
                    f"(arch={arch}, capacity={capacity}, max_len={max_len}, "
                    "device_kind=cuda)"
                )
            if execution_plan is None:
                _validate_model_binding(
                    plan.target,
                    aliases=model_aliases,
                    discovered_revision=discovered_revision,
                )
            self.execution_plan = plan
            self.target_spec = plan.target
            self.model_id = (
                plan.target.served_model_name or self.model_artifact_id
            )
            # Transitional backend-local selectors are derived from the plan,
            # never inherited as a second source of truth.  Model/graph/serve
            # selections above consume typed fields directly.
            project_runtime_environment(plan.model.options)
            assert_runtime_environment(plan.model.options)
        elif execution_plan is not None or target_spec is not None:
            raise PlanError(
                "explicit target/execution plans require a registered "
                "plan-aware Engine model family"
            )

        print(f"loading {arch} from {model_dir} ...", flush=True)
        t0 = time.perf_counter()
        cfg, weights = load_hf(model_dir, device=self.device, dtype=torch.bfloat16)
        from .runtime.model_registry import load_model_family

        loaded_family = load_model_family(
            arch,
            cfg,
            weights,
            self.device,
            self.execution_plan,
        )
        self.model = loaded_family.model
        self.eos_ids = set(loaded_family.eos_token_ids)
        if (
            self.execution_plan is not None
            and self.execution_plan.kv_cache.layout == "paged"
        ):
            from .runtime.torch_paged_kv import TorchPagedKVStorage

            paged_attention = self.execution_plan.kv_cache.attention_backend
            self.paged_kv_storage = TorchPagedKVStorage(
                n_layers=self.model.n_layers,
                capacity_pages=self.execution_plan.kv_cache.total_pages,
                page_size=self.execution_plan.kv_cache.page_size,
                n_kv_heads=self.model.n_kv,
                head_dim=self.model.head_dim,
                device=self.device,
                dtype=self.model.dtype,
                direct_decode=paged_attention in {"reference", "flashinfer"},
            )
            if paged_attention == "flashinfer":
                self.paged_kv_storage.bind_decode_backend(
                    "flashinfer",
                    num_qo_heads=self.model.n_heads,
                    max_pages=(
                        self.max_len + self.execution_plan.kv_cache.page_size - 1
                    )
                    // self.execution_plan.kv_cache.page_size,
                )
            elif paged_attention == "reference":
                self.paged_kv_storage.bind_decode_backend(
                    "reference",
                    num_qo_heads=self.model.n_heads,
                    max_pages=(
                        self.max_len + self.execution_plan.kv_cache.page_size - 1
                    )
                    // self.execution_plan.kv_cache.page_size,
                )
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        torch.cuda.synchronize()
        print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)

        use_cbatch = (
            arch in ("qwen3", "llama")
            and capacity > 1
            and (
                self.paged_kv_storage is not None
                or hasattr(self.model, "forward_static_batched")
            )
            and (
                self.execution_plan.serve.continuous_batch
                if self.execution_plan is not None
                else os.environ.get(
                    "ENGINETAILOR_SERVE_CBATCH", "1"
                ).strip().lower() not in ("0", "false", "off", "no")
            )
        )
        # Llama-only LS1 WIN. The explicit zero arm remains a real same-binary
        # rollback to BatchedGraphDecoder.prefill_slot -> model.forward.
        use_llama_g1_prefill = (
            self.execution_plan.serve.llama_g1_prefill
            if self.execution_plan is not None
            else (
                arch == "llama"
                and os.environ.get(
                    "ENGINETAILOR_SERVE_LLAMA_G1_PREFILL", "1"
                ).strip().lower() not in ("0", "false", "off", "no")
            )
        )
        # QS7 two-graph WIN defaults to auto only for the exact
        # Qwen/BF16/c16/T64+K256 contract.  Explicit 0 is the same-binary exact
        # rollback; unsupported contracts fail closed in QwenTwoGraphRuntime.
        qwen_two_graph_mode = (
            self.execution_plan.serve.qwen_two_graph_mode
            if self.execution_plan is not None
            else (
                os.environ.get(
                    "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH", "auto"
                ).strip().lower()
                if arch == "qwen3"
                else "0"
            )
        )
        if use_cbatch and self.paged_kv_storage is not None:
            from .runtime.paged_scheduler import PagedContinuousBatchEngine

            if arch == "qwen3" and hasattr(self.model, "forward_prefill"):
                paged_forward = self.model.forward_prefill
            elif arch == "llama" and hasattr(self.model, "forward_fast_eager"):
                paged_forward = self.model.forward_fast_eager
            else:
                paged_forward = getattr(
                    self.model,
                    "forward_fast",
                    self.model.forward,
                )
            self.cbatch = PagedContinuousBatchEngine(
                forward=paged_forward,
                tokenizer=self.tok,
                eos_ids=self.eos_ids,
                storage=self.paged_kv_storage,
                capacity=capacity,
                max_len=max_len,
                device=self.device,
                prefix_cache=self.execution_plan.kv_cache.prefix_cache,
            )
            print(
                f"serving mode: paged continuous-batch capacity={capacity} "
                f"attention={self.execution_plan.kv_cache.attention_backend}",
                flush=True,
            )
        elif use_cbatch:
            self.cbatch = ContinuousBatchEngine(
                self.model,
                self.tok,
                self.eos_ids,
                capacity,
                max_len,
                use_llama_g1_prefill=use_llama_g1_prefill,
                qwen_two_graph_mode=qwen_two_graph_mode,
                execution_plan=self.execution_plan,
            )
            llama_g1_status = (
                f" llama_g1_prefill="
                f"{'on' if self.cbatch.use_llama_g1_prefill else 'off'}"
                if arch == "llama"
                else ""
            )
            qwen_two_graph_status = (
                f" qwen_two_graph="
                f"{self.cbatch.qwen_two_graph.health()['effective_mode']}"
                if arch == "qwen3" and self.cbatch.qwen_two_graph is not None
                else ""
            )
            print(
                f"serving mode: continuous-batch capacity={capacity} "
                f"batched_prefill={'on' if self.cbatch.use_batched_prefill else 'off'}"
                f"{llama_g1_status}{qwen_two_graph_status} "
                f"(VibeSys c16 path)",
                flush=True,
            )
        else:
            print("serving mode: serialized B=1 graph/eager", flush=True)

    @classmethod
    def from_plan(
        cls,
        execution_plan: ExecutionPlan,
        *,
        model_dir: str,
    ) -> Engine:
        target = execution_plan.target
        return cls(
            target.arch,
            model_dir,
            target.max_len,
            target.capacity,
            execution_plan=execution_plan,
        )

    @classmethod
    def from_target(
        cls,
        target_spec: TargetSpec,
        *,
        model_dir: str,
        capabilities: CapabilitySnapshot | None = None,
        environ=None,
    ) -> Engine:
        return cls(
            target_spec.arch,
            model_dir,
            target_spec.max_len,
            target_spec.capacity,
            target_spec=target_spec,
            capabilities=capabilities,
            environ=environ,
        )

    @classmethod
    def from_runtime_environment(
        cls,
        arch: str,
        model_dir: str,
        max_len: int,
        capacity: int,
    ) -> Engine:
        """Start the strict export-V1 compatibility lane.

        V1 predates ExecutionPlan and must preserve its frozen environment as
        the runtime authority. New callers should use ``from_target`` or
        ``from_plan``; this named constructor exists only for old bundles and
        direct compatibility tests.
        """
        return cls(
            arch,
            model_dir,
            max_len,
            capacity,
            legacy_mode=True,
        )

    def _encode(self, text: str) -> torch.Tensor:
        ids = self.tok.encode(text).ids
        if not ids:
            raise ValueError("empty prompt after tokenize")
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def _decode_piece(self, token_id: int) -> str:
        return self.tok.decode([token_id], skip_special_tokens=True)

    def cancel(self, request_id: str) -> bool:
        """Cancel through the selected request-aware scheduler when available."""
        cancel = getattr(self.cbatch, "cancel", None)
        return bool(cancel(request_id)) if callable(cancel) else False

    def configure_deployment(self, policy) -> None:
        """Bind RuntimeHost deployment policy without rebuilding the Capsule."""
        from .runtime.contracts import DeploymentPolicy

        if not isinstance(policy, DeploymentPolicy):
            raise TypeError("policy must be a DeploymentPolicy")
        configure = getattr(self.cbatch, "configure_policy", None)
        if callable(configure):
            configure(policy)
        self.deployment_policy = policy

    def drain(self, timeout_ms: int | None = None) -> None:
        """Stop admission and wait for scheduler-owned requests to retire."""
        drain = getattr(self.cbatch, "drain", None)
        if callable(drain):
            drain(timeout_ms)

    def close(self) -> None:
        """Release serving threads and executor resources idempotently."""
        if self._closed:
            return
        self._closed = True
        cbatch = self.cbatch
        if cbatch is not None:
            cbatch.close()
            thread = getattr(cbatch, "_thread", None)
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=5.0)
        self.gpu_pool.shutdown(wait=True)
        if self.paged_kv_storage is not None:
            self.paged_kv_storage.close()

    def _b1_graph_enabled(self) -> bool:
        execution_plan = getattr(self, "execution_plan", None)
        planned = (
            execution_plan.serve.serialized_decode_graph
            if execution_plan is not None
            else os.environ.get("ENGINETAILOR_LLAMA_DECODE", "graph").strip().lower()
            not in ("eager", "0", "false", "off", "no")
        )
        return (
            hasattr(self.model, "forward_static")
            and self.arch in ("llama", "qwen3")
            and planned
            and self.paged_kv_storage is None
        )

    def generation_capabilities(self) -> GenerationCapabilities:
        """Declare only the generation semantics active on this exact path.

        Continuous-batch and captured-graph executors currently expose selected
        greedy token ids, so they must not advertise logits-dependent features.
        The serialized eager executor owns full logits and is the reference
        authority for sampling, streaming stops, logprobs, and terminal usage.
        """
        if self.cbatch is not None or self._b1_graph_enabled():
            return GenerationCapabilities()
        vocab_size = getattr(self.model, "vocab_size", 0)
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size < 1
        ):
            raise RuntimeContractError(
                "serialized eager generation requires a positive model vocab_size"
            )
        return GenerationCapabilities(
            sampling=True,
            token_stop=True,
            text_stop=True,
            max_top_logprobs=vocab_size,
            usage=True,
        )

    def path_metrics(self) -> dict[str, int | float | str]:
        """Runtime evidence for the model-backed HTTP execution path."""
        cb = self.cbatch
        if cb is not None and self.paged_kv_storage is not None:
            serve_path = "paged_continuous_decode"
        elif cb is not None:
            serve_path = "batched_graph_decode"
        elif self._b1_graph_enabled():
            serve_path = "serialized_graph_decode"
        elif self.paged_kv_storage is not None:
            serve_path = "serialized_paged_eager_decode"
        else:
            serve_path = "serialized_eager_decode"
        cbatch_requests = int(getattr(cb, "requests_submitted", 0)) if cb else 0
        metrics = {
            "serve_path": serve_path,
            "model_path_requests": (
                cbatch_requests + self.b1_graph_requests + self.b1_eager_requests
            ),
            "batched_graph_requests": cbatch_requests,
            "batched_graph_replays": (
                int(getattr(cb, "decode_graph_replays", 0)) if cb else 0
            ),
            "serialized_graph_requests": self.b1_graph_requests,
            "serialized_graph_replays": self.b1_graph_replays,
            "serialized_eager_requests": self.b1_eager_requests,
            "eager_decode_forward_calls": self.eager_decode_forward_calls,
        }
        if self.paged_kv_storage is not None:
            stats = self.paged_kv_storage.pool.stats()
            scheduler_prefix_hits = int(getattr(cb, "prefix_hits", 0)) if cb else 0
            scheduler_prefix_tokens = (
                int(getattr(cb, "prefix_tokens", 0)) if cb else 0
            )
            metrics.update(
                {
                    "kv_cache_layout": "paged",
                    "kv_pages_total": stats.total_pages,
                    "kv_pages_free": stats.free_pages,
                    "kv_prefix_hits": (
                        self.paged_kv_prefix_hits + scheduler_prefix_hits
                    ),
                    "kv_prefix_tokens": (
                        self.paged_kv_prefix_tokens + scheduler_prefix_tokens
                    ),
                }
            )
        else:
            metrics["kv_cache_layout"] = "contiguous"
        snapshot = getattr(cb, "metrics_snapshot", None) if cb else None
        if callable(snapshot):
            scheduler_metrics = snapshot()
            metrics.update(
                {
                    "scheduler_max_active_requests": (
                        scheduler_metrics.max_active_requests
                    ),
                    "scheduler_max_queue_depth": scheduler_metrics.max_queue_depth,
                    "scheduler_max_queue_wait_ms": (
                        scheduler_metrics.max_queue_wait_ms
                    ),
                    "scheduler_max_ttft_ms": scheduler_metrics.max_ttft_ms,
                    "scheduler_max_itl_ms": scheduler_metrics.max_itl_ms,
                    "scheduler_generation_tps": scheduler_metrics.generation_tps,
                    "scheduler_max_kv_cache_utilization": (
                        scheduler_metrics.max_kv_cache_utilization
                    ),
                    "scheduler_timeouts": scheduler_metrics.timed_out,
                    "scheduler_preemptions": scheduler_metrics.preempted,
                }
            )
        return metrics

    @torch.inference_mode()
    def generate_tokens(
        self, prompt_text: str, max_tokens: int
    ) -> Iterable[tuple[str, str | None]]:
        """B=1 greedy path (Llama / fallback)."""
        if max_tokens <= 0:
            yield "", "length"
            return
        input_ids = self._encode(prompt_text)
        if input_ids.numel() + max_tokens + 8 > self.max_len:
            raise ValueError(
                f"prompt+max_tokens exceeds server max_len={self.max_len} "
                f"(prompt_tokens={int(input_ids.numel())})"
            )
        use_graph = self._b1_graph_enabled()

        if use_graph:
            self.b1_graph_requests += 1
            yield from self._generate_graph(input_ids, max_tokens)
            return

        self.b1_eager_requests += 1
        if self.paged_kv_storage is None:
            prompt_tokens: tuple[int, ...] = ()
            cache = KVCache(
                self.model.n_layers,
                self.max_len,
                self.model.n_kv,
                self.model.head_dim,
                self.device,
                self.model.dtype,
            )
            prefill_ids = input_ids
        else:
            prompt_tokens = tuple(int(value) for value in input_ids.tolist())
            cache = self.paged_kv_storage.new_cache(
                f"b1-{uuid.uuid4().hex}",
                prefix_tokens=prompt_tokens,
            )
            if cache.len:
                self.paged_kv_prefix_hits += 1
                self.paged_kv_prefix_tokens += cache.len
            prefill_ids = input_ids[cache.len :]
        try:
            if (
                self.paged_kv_storage is not None
                and self.arch == "qwen3"
                and hasattr(self.model, "forward_prefill")
            ):
                fwd = self.model.forward_prefill
            elif (
                self.paged_kv_storage is not None
                and self.arch == "llama"
                and hasattr(self.model, "forward_fast_eager")
            ):
                fwd = self.model.forward_fast_eager
            else:
                fwd = getattr(self.model, "forward_fast", self.model.forward)
            self.eager_decode_forward_calls += 1
            logits = fwd(prefill_ids, cache)
            if (
                self.paged_kv_storage is not None
                and self.execution_plan is not None
                and self.execution_plan.kv_cache.prefix_cache
            ):
                cacheable = (
                    (len(prompt_tokens) - 1)
                    // self.execution_plan.kv_cache.page_size
                    * self.execution_plan.kv_cache.page_size
                )
                if cacheable:
                    self.paged_kv_storage.runtime.cache_prefix(
                        cache.block_table.request_id,
                        prompt_tokens,
                        length=cacheable,
                    )
            n_out = 0
            while n_out < max_tokens:
                tid = int(logits[-1].argmax())
                n_out += 1
                piece = self._decode_piece(tid)
                if tid in self.eos_ids:
                    yield piece, "stop"
                    return
                finish = "length" if n_out >= max_tokens else None
                yield piece, finish
                if finish:
                    return
                one = torch.tensor([tid], dtype=torch.long, device=self.device)
                self.eager_decode_forward_calls += 1
                logits = fwd(one, cache)
        finally:
            close = getattr(cache, "close", None)
            if callable(close):
                close()

    @torch.inference_mode()
    def generate_request(self, request: GenerationRequest) -> Iterable[OutputEvent]:
        """Execute the protocol-neutral generation contract.

        The qualified legacy graph and continuous-batch paths currently expose
        selected token ids rather than full logits. They retain their exact
        greedy behavior, while advanced sampling fails closed instead of
        silently switching execution plans. The serialized eager path provides
        the shared reference semantics against which accelerated samplers are
        qualified.
        """
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        if request.legacy_greedy_compatible:
            if self.cbatch is not None:
                output = self.cbatch.submit_request(request)
                index = 0
                while True:
                    try:
                        item = output.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is ContinuousBatchEngine._SENTINEL:
                        return
                    if isinstance(item, BaseException):
                        raise item
                    if not isinstance(item, tuple) or len(item) != 2:
                        raise RuntimeContractError(
                            "continuous executor emitted a malformed output event"
                        )
                    text, raw_finish = item
                    event = OutputEvent(
                        request_id=request.request_id,
                        index=index,
                        text=text,
                        finish_reason=(
                            None if raw_finish is None else FinishReason(raw_finish)
                        ),
                        trace_id=request.trace_id,
                    )
                    yield event
                    index += 1
                    if event.terminal:
                        return
            for index, (text, raw_finish) in enumerate(
                self.generate_tokens(request.prompt, request.max_tokens)
            ):
                yield OutputEvent(
                    request_id=request.request_id,
                    index=index,
                    text=text,
                    finish_reason=(
                        None if raw_finish is None else FinishReason(raw_finish)
                    ),
                    trace_id=request.trace_id,
                )
            return
        if request.output.structured is not None:
            raise RuntimeContractError(
                "structured output requires a registered constraint executor"
            )
        if self.cbatch is not None or self._b1_graph_enabled():
            raise RuntimeContractError(
                "advanced generation requires a qualified logits-capable executor"
            )
        yield from self._generate_request_eager(request)

    def _selection_logprobs(
        self,
        token_id: int,
        token_text: str,
        selection: TokenSelection,
    ) -> TokenLogprobs:
        return TokenLogprobs(
            selected=TokenLogprob(token_id, token_text, selection.logprob),
            alternatives=tuple(
                TokenLogprob(
                    candidate.token_id,
                    self._decode_piece(candidate.token_id),
                    candidate.logprob,
                )
                for candidate in selection.alternatives
            ),
        )

    def _generate_request_eager(
        self, request: GenerationRequest
    ) -> Iterable[OutputEvent]:
        input_ids = self._encode(request.prompt)
        prompt_tokens_count = int(input_ids.numel())
        if prompt_tokens_count + request.max_tokens + 8 > self.max_len:
            raise ValueError(
                f"prompt+max_tokens exceeds server max_len={self.max_len} "
                f"(prompt_tokens={prompt_tokens_count})"
            )

        self.b1_eager_requests += 1
        if self.paged_kv_storage is None:
            prompt_tokens: tuple[int, ...] = ()
            cached_prompt_tokens = 0
            cache = KVCache(
                self.model.n_layers,
                self.max_len,
                self.model.n_kv,
                self.model.head_dim,
                self.device,
                self.model.dtype,
            )
            prefill_ids = input_ids
        else:
            prompt_tokens = tuple(int(value) for value in input_ids.tolist())
            cache = self.paged_kv_storage.new_cache(
                f"b1-{request.request_id}",
                prefix_tokens=prompt_tokens,
            )
            cached_prompt_tokens = cache.len
            if cached_prompt_tokens:
                self.paged_kv_prefix_hits += 1
                self.paged_kv_prefix_tokens += cached_prompt_tokens
            prefill_ids = input_ids[cached_prompt_tokens:]

        sampler = ReferenceTokenSampler()
        matcher = StopSequenceMatcher(
            StopConditions(
                token_ids=tuple(sorted(set(request.stop.token_ids) | self.eos_ids)),
                text=request.stop.text,
            )
        )
        try:
            if (
                self.paged_kv_storage is not None
                and self.arch == "qwen3"
                and hasattr(self.model, "forward_prefill")
            ):
                fwd = self.model.forward_prefill
            elif (
                self.paged_kv_storage is not None
                and self.arch == "llama"
                and hasattr(self.model, "forward_fast_eager")
            ):
                fwd = self.model.forward_fast_eager
            else:
                fwd = getattr(self.model, "forward_fast", self.model.forward)

            self.eager_decode_forward_calls += 1
            logits = fwd(prefill_ids, cache)
            if (
                self.paged_kv_storage is not None
                and self.execution_plan is not None
                and self.execution_plan.kv_cache.prefix_cache
            ):
                cacheable = (
                    (len(prompt_tokens) - 1)
                    // self.execution_plan.kv_cache.page_size
                    * self.execution_plan.kv_cache.page_size
                )
                if cacheable:
                    self.paged_kv_storage.runtime.cache_prefix(
                        cache.block_table.request_id,
                        prompt_tokens,
                        length=cacheable,
                    )

            for output_index in range(request.max_tokens):
                selection = sampler.select(
                    logits[-1].detach().cpu().tolist(),
                    request.sampling,
                    output_index=output_index,
                    top_logprobs=request.output.top_logprobs,
                )
                token_id = selection.token_id
                token_text = self._decode_piece(token_id)
                stop = matcher.observe(token_id, token_text)
                finish_reason = (
                    FinishReason.STOP
                    if stop.should_stop
                    else (
                        FinishReason.LENGTH
                        if output_index + 1 >= request.max_tokens
                        else None
                    )
                )
                emitted_text = stop.emitted_text
                if finish_reason is FinishReason.LENGTH:
                    emitted_text += matcher.flush()
                usage = (
                    Usage(
                        prompt_tokens=prompt_tokens_count,
                        completion_tokens=output_index + 1,
                        cached_prompt_tokens=cached_prompt_tokens,
                    )
                    if request.output.include_usage and finish_reason is not None
                    else None
                )
                yield OutputEvent(
                    request_id=request.request_id,
                    index=output_index,
                    text=emitted_text,
                    finish_reason=finish_reason,
                    token_id=token_id,
                    logprobs=(
                        self._selection_logprobs(
                            token_id, token_text, selection
                        )
                        if request.output.top_logprobs
                        else None
                    ),
                    usage=usage,
                    trace_id=request.trace_id,
                )
                if finish_reason is not None:
                    return
                one = torch.tensor([token_id], dtype=torch.long, device=self.device)
                self.eager_decode_forward_calls += 1
                logits = fwd(one, cache)
        finally:
            close = getattr(cache, "close", None)
            if callable(close):
                close()

    @torch.inference_mode()
    def _generate_graph(
        self, input_ids: torch.Tensor, max_tokens: int
    ) -> Iterable[tuple[str, str | None]]:
        if self._graph is None:
            self._graph = GraphDecoder(
                self.model,
                self.max_len,
                graph_plan=(
                    self.execution_plan.graph
                    if self.execution_plan is not None
                    else None
                ),
            )
        dec = self._graph
        next_id = dec.prefill(input_ids)
        if not self._graph_captured:
            dec.capture(next_id)
            self._graph_captured = True
        n_out = 0
        tid = next_id
        while n_out < max_tokens:
            n_out += 1
            piece = self._decode_piece(tid)
            if tid in self.eos_ids:
                yield piece, "stop"
                return
            finish = "length" if n_out >= max_tokens else None
            yield piece, finish
            if finish:
                return
            tid = dec.step(tid)
            self.b1_graph_replays += 1


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def build_app(
    engine: Engine,
    *,
    admission: AdmissionPipeline | TenantAdmissionController | None = None,
) -> FastAPI:
    runtime_instance = None
    if callable(getattr(engine, "generate", None)) and hasattr(engine, "engine"):
        # Migration seam: a HostedEngineInstance owns lifecycle and normalized
        # request/output contracts while this module remains the HTTP facade.
        runtime_instance = engine
        engine = runtime_instance.engine
    if FastAPI is None:
        raise ModuleNotFoundError(
            "enginetailor.serve_openai requires fastapi + uvicorn; install the optional "
            "server extras to run the OpenAI-compatible endpoint"
        )
    if admission is not None and not isinstance(
        admission, (AdmissionPipeline, TenantAdmissionController)
    ):
        raise TypeError(
            "admission must be an AdmissionPipeline or TenantAdmissionController"
        )
    app = FastAPI(title="enginetailor OpenAI-compatible server", version="0.2")

    def _admit_http(
        request: Request,
        body: dict,
        cost: int,
        request_id: str,
    ) -> AdmissionGrant | AdmissionPermit | None:
        if admission is None:
            return None
        requested_tenant = body.get("tenant_id") or request.headers.get(
            "x-enginetailor-tenant"
        )
        try:
            credential = request.headers.get("authorization")
            if isinstance(admission, TenantAdmissionController):
                return admission.admit(
                    ServiceRequestContext(
                        request_id=request_id,
                        credential=credential,
                        requested_tenant_id=requested_tenant,
                        client_id=request.headers.get("x-client-id"),
                    )
                )
            return admission.admit(
                AdmissionContext(
                    credential=credential,
                    requested_tenant=requested_tenant,
                    cost=cost,
                )
            )
        except AuthenticationError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except TenantAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RateLimitError as exc:
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": str(max(1, exc.retry_after_ms) / 1000)},
            ) from exc
        except RateLimitExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": "1"},
            ) from exc
        except AdmissionError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    def _permit_tenant(permit: AdmissionGrant | AdmissionPermit | None) -> str | None:
        if isinstance(permit, AdmissionPermit):
            return permit.principal.tenant_id
        return None if permit is None else permit.tenant_id

    def _release_admission(permit: AdmissionGrant | AdmissionPermit | None) -> None:
        if isinstance(admission, TenantAdmissionController) and isinstance(
            permit, AdmissionPermit
        ):
            admission.release(permit)

    def _trace_id(request: Request) -> str | None:
        return request.headers.get("traceparent") or request.headers.get("x-request-id")

    def _generation_request(
        request_id: str,
        prompt: str,
        max_tokens: int,
        body: dict,
        *,
        tenant_id: str | None,
        trace_id: str | None,
    ) -> GenerationRequest:
        raw_stop = body.get("stop")
        if raw_stop is None:
            stop_text: tuple[str, ...] = ()
        elif isinstance(raw_stop, str):
            stop_text = (raw_stop,)
        elif isinstance(raw_stop, list) and all(
            isinstance(item, str) for item in raw_stop
        ):
            stop_text = tuple(raw_stop)
        else:
            raise HTTPException(status_code=400, detail="stop must be a string or list")
        raw_stop_ids = body.get("stop_token_ids") or []
        if not isinstance(raw_stop_ids, list):
            raise HTTPException(status_code=400, detail="stop_token_ids must be a list")
        structured = None
        response_format = body.get("response_format")
        if response_format is not None:
            if not isinstance(response_format, dict):
                raise HTTPException(
                    status_code=400, detail="response_format must be an object"
                )
            kind = response_format.get("type")
            if kind == "json_object":
                definition = "{}"
            elif kind == "json_schema":
                definition = json.dumps(
                    response_format.get("json_schema") or {},
                    sort_keys=True,
                    separators=(",", ":"),
                )
            elif kind == "grammar":
                definition = response_format.get("grammar")
            else:
                raise HTTPException(
                    status_code=400, detail="response_format type is unsupported"
                )
            try:
                structured = StructuredOutput(kind, definition)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        stream_options = body.get("stream_options") or {}
        if not isinstance(stream_options, dict):
            raise HTTPException(status_code=400, detail="stream_options must be an object")
        try:
            return GenerationRequest(
                request_id=request_id,
                prompt=prompt,
                max_tokens=max_tokens,
                sampling=SamplingParameters(
                    temperature=float(body.get("temperature", 0.0)),
                    top_p=float(body.get("top_p", 1.0)),
                    top_k=int(body.get("top_k", 0)),
                    seed=body.get("seed"),
                ),
                stop=StopConditions(
                    token_ids=tuple(raw_stop_ids),
                    text=stop_text,
                ),
                output=OutputOptions(
                    top_logprobs=int(body.get("top_logprobs", 0)),
                    include_usage=bool(stream_options.get("include_usage", False)),
                    structured=structured,
                ),
                tenant_id=tenant_id,
                trace_id=trace_id,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/health")
    async def health():
        mode = "cbatch" if engine.cbatch is not None else "b1"
        info = {
            "status": "ok",
            "arch": engine.arch,
            "model": engine.model_id,
            "mode": mode,
            "capacity": engine.capacity if engine.cbatch else 1,
            "serve_path": engine.path_metrics()["serve_path"],
            # SSE token-delivery path selector (task
            # llama31-sm100-serve-sse-gil-decontention-r3): True = async-native
            # (call_soon_threadsafe + asyncio.Queue), False = legacy
            # run_in_executor bridge. Surfaced so the c16 A/B attests each arm.
            "sse_async_delivery": _sse_async_delivery_enabled(
                getattr(engine, "execution_plan", None)
            ),
        }
        execution_plan = getattr(engine, "execution_plan", None)
        if execution_plan is not None:
            info["execution_plan_hash"] = execution_plan.plan_hash
            info["target_spec"] = execution_plan.target.to_dict()
        if runtime_instance is not None:
            snapshot = runtime_instance.snapshot()
            info["capsule_id"] = runtime_instance.identity.capsule_id
            info["runtime_lifecycle"] = snapshot.lifecycle
            info["runtime_live"] = snapshot.live
            info["runtime_ready"] = snapshot.ready
            info["runtime_active_requests"] = snapshot.active_requests
        cb = engine.cbatch
        if cb is not None:
            info["batched_prefill"] = bool(cb.use_batched_prefill)
            if engine.arch == "llama":
                info["llama_g1_prefill"] = bool(cb.use_llama_g1_prefill)
            if engine.arch == "qwen3":
                runtime = getattr(cb, "qwen_two_graph", None)
                info["qwen_two_graph"] = (
                    runtime.health() if runtime is not None else None
                )
            info["retire_overlap"] = bool(getattr(cb, "use_retire_overlap", False))
            if engine.arch == "llama":
                # Served batched-decode fused q+k RoPE toggle
                # (ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED). Surfaced so the c16 A/B can
                # verify each arm's baked-in decode path.
                try:
                    from .backends.rope import llama_batch_rope_enabled
                    info["batch_rope_fused"] = bool(llama_batch_rope_enabled())
                except Exception:
                    info["batch_rope_fused"] = None
            # Served context-scaled decode-attention toggle
            # (ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE, arch-generic). Surfaced for BOTH the
            # Llama and Qwen3 cbatch paths so the c16 A/B can verify each arm
            # baked in the scaled (bucketed) decode path and which context
            # buckets were captured (task qwen3-4b-sm100-serve-attn-context-bucket
            # widened this beyond the original Llama-only gate).
            try:
                dec = getattr(cb, "dec", None)
                info["attn_scale"] = bool(getattr(dec, "use_attn_scale", False))
                info["attn_scale_buckets"] = [
                    int(b) for b, _ in getattr(dec, "attn_scale_graphs", [])
                ]
            except Exception:
                info["attn_scale"] = None
            info["pad_bucket"] = bool(getattr(cb, "use_pad_bucket", False))
            info["pad_max_ratio"] = getattr(cb, "pad_max_ratio", None)
            g = getattr(cb, "admit_groups", 0)
            gb = getattr(cb, "admit_groups_batched", 0)
            info["admit_groups"] = g
            info["admit_groups_batched"] = gb
            info["admit_batched_frac"] = (gb / g) if g else 0.0
            info["admit_rows"] = getattr(cb, "admit_rows", 0)
            info["admit_rows_batched"] = getattr(cb, "admit_rows_batched", 0)
        return info

    @app.get("/health/live")
    async def liveness(response: Response):
        live = True if runtime_instance is None else runtime_instance.snapshot().live
        if not live:
            response.status_code = 503
        return {"status": "live" if live else "closed", "live": live}

    @app.get("/health/ready")
    async def readiness(response: Response):
        ready = True if runtime_instance is None else runtime_instance.snapshot().ready
        if not ready:
            response.status_code = 503
        return {"status": "ready" if ready else "not_ready", "ready": ready}

    @app.get("/metrics")
    async def metrics():
        if runtime_instance is None:
            return PlainTextResponse(
                "enginetailor_runtime_live 1\nenginetailor_runtime_ready 1\n",
                media_type="text/plain; version=0.0.4",
            )
        return PlainTextResponse(
            runtime_instance.prometheus_metrics(),
            media_type="text/plain; version=0.0.4",
        )

    @app.get("/debug/metrics")
    async def debug_metrics():
        """Path-attestation counters used by scripts/probe_serve_path.py."""
        return {"status": "ok", **engine.path_metrics()}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "enginetailor",
                }
            ],
        }

    async def _token_queue_cbatch(
        prompt: str, max_tokens: int
    ) -> AsyncIterator[tuple[str, str | None]]:
        assert engine.cbatch is not None
        loop = asyncio.get_running_loop()

        if _sse_async_delivery_enabled(
            getattr(engine, "execution_plan", None)
        ):
            # Async-native delivery: the decode thread pushes each item to this
            # per-request asyncio.Queue via call_soon_threadsafe(put_nowait); the
            # SSE coroutine awaits it natively. No per-token run_in_executor hop
            # and no per-token futures machinery (removes the 42.3%-GIL seam).
            aq: "asyncio.Queue[object]" = asyncio.Queue()
            deliver = _AsyncDelivery(loop, aq)
            try:
                engine.cbatch.submit(prompt, max_tokens, deliver=deliver)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            while True:
                item = await aq.get()
                if item is ContinuousBatchEngine._SENTINEL:
                    break
                if isinstance(item, Exception):
                    if isinstance(item, ValueError):
                        raise HTTPException(status_code=400, detail=str(item)) from item
                    raise item
                yield item  # type: ignore[misc]
            return

        # OFF (byte-identical legacy path): blocking queue.Queue.get() drained
        # per token on a ThreadPoolExecutor thread.
        try:
            sync_q = engine.cbatch.submit(prompt, max_tokens)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        while True:
            item = await loop.run_in_executor(None, sync_q.get)
            if item is ContinuousBatchEngine._SENTINEL:
                break
            if isinstance(item, Exception):
                if isinstance(item, ValueError):
                    raise HTTPException(status_code=400, detail=str(item)) from item
                raise item
            yield item  # type: ignore[misc]

    async def _token_queue_b1(
        prompt: str, max_tokens: int
    ) -> AsyncIterator[tuple[str, str | None]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        sentinel = object()

        def _producer():
            try:
                for item in engine.generate_tokens(prompt, max_tokens):
                    loop.call_soon_threadsafe(q.put_nowait, item)
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(q.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, sentinel)

        async with engine.lock:
            prod = loop.run_in_executor(engine.gpu_pool, _producer)
            while True:
                item = await q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    await prod
                    if isinstance(item, ValueError):
                        raise HTTPException(status_code=400, detail=str(item)) from item
                    raise item
                yield item  # type: ignore[misc]
            await prod

    async def _token_queue(
        prompt: str,
        max_tokens: int,
        runtime_request: GenerationRequest | None = None,
        disconnected=None,
    ) -> AsyncIterator[tuple[str, str | None] | OutputEvent]:
        if runtime_instance is not None:
            from .runtime.requests import GenerationRequest

            loop = asyncio.get_running_loop()
            generation = runtime_request or GenerationRequest(
                request_id=f"runtime-{uuid.uuid4().hex}",
                prompt=prompt,
                max_tokens=max_tokens,
            )
            request_id = generation.request_id
            aq: asyncio.Queue = asyncio.Queue()
            sentinel = object()

            def _producer() -> None:
                try:
                    for event in runtime_instance.generate(generation):
                        loop.call_soon_threadsafe(aq.put_nowait, event)
                except Exception as exc:  # noqa: BLE001
                    loop.call_soon_threadsafe(aq.put_nowait, exc)
                finally:
                    loop.call_soon_threadsafe(aq.put_nowait, sentinel)

            executor = None if engine.cbatch is not None else engine.gpu_pool
            producer = loop.run_in_executor(executor, _producer)
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(aq.get(), timeout=0.05)
                    except TimeoutError:
                        if disconnected is not None and await disconnected():
                            runtime_instance.cancel(request_id)
                            break
                        continue
                    if item is sentinel:
                        break
                    if isinstance(item, Exception):
                        await producer
                        if isinstance(item, ValueError):
                            raise HTTPException(
                                status_code=400,
                                detail=str(item),
                            ) from item
                        raise item
                    yield item
                await producer
            finally:
                runtime_instance.cancel(request_id)
            return
        if engine.cbatch is not None:
            async for item in _token_queue_cbatch(prompt, max_tokens):
                yield item
        else:
            async for item in _token_queue_b1(prompt, max_tokens):
                yield item

    async def _runtime_events(
        generation: GenerationRequest,
        disconnected=None,
    ) -> AsyncIterator[OutputEvent]:
        """Adapt the retained engine loop to the public runtime event contract."""
        if runtime_instance is None and not generation.legacy_greedy_compatible:
            raise HTTPException(
                status_code=400,
                detail="advanced generation options require a Runtime Host engine",
            )
        index = 0
        async for item in _token_queue(
            generation.prompt,
            generation.max_tokens,
            runtime_request=generation,
            disconnected=disconnected,
        ):
            if isinstance(item, OutputEvent):
                yield item
            else:
                piece, finish = item
                yield OutputEvent(
                    request_id=generation.request_id,
                    index=index,
                    text=piece,
                    finish_reason=(
                        FinishReason(finish) if finish is not None else None
                    ),
                    trace_id=generation.trace_id,
                )
            index += 1

    def _logprobs_payload(event: OutputEvent) -> dict | None:
        if event.logprobs is None:
            return None
        selected = event.logprobs.selected
        values = (selected, *event.logprobs.alternatives)
        return {
            "token": selected.text,
            "token_id": selected.token_id,
            "logprob": selected.logprob,
            "top_logprobs": [
                {
                    "token": value.text,
                    "token_id": value.token_id,
                    "logprob": value.logprob,
                }
                for value in values
            ],
        }

    def _usage_payload(event: OutputEvent) -> dict | None:
        if event.usage is None:
            return None
        return {
            "prompt_tokens": event.usage.prompt_tokens,
            "completion_tokens": event.usage.completion_tokens,
            "total_tokens": event.usage.total_tokens,
            "cached_prompt_tokens": event.usage.cached_prompt_tokens,
        }

    async def _stream_completion_text(
        generation: GenerationRequest,
        permit: AdmissionGrant | AdmissionPermit | None,
        disconnected=None,
    ) -> AsyncIterator[str]:
        created = int(time.time())
        cid = generation.request_id
        try:
            async for event in _runtime_events(generation, disconnected):
                chunk = {
                    "id": cid,
                    "object": "text_completion",
                    "created": created,
                    "model": engine.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": event.text,
                            "finish_reason": (
                                event.finish_reason.value
                                if event.finish_reason is not None
                                else None
                            ),
                        }
                    ],
                }
                logprobs = _logprobs_payload(event)
                if logprobs is not None:
                    chunk["choices"][0]["logprobs"] = logprobs
                usage = _usage_payload(event)
                if usage is not None:
                    chunk["usage"] = usage
                yield _sse(chunk)
            yield "data: [DONE]\n\n"
        finally:
            _release_admission(permit)

    async def _stream_chat(
        generation: GenerationRequest,
        permit: AdmissionGrant | AdmissionPermit | None,
        disconnected=None,
    ) -> AsyncIterator[str]:
        created = int(time.time())
        cid = generation.request_id
        try:
            async for event in _runtime_events(generation, disconnected):
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": event.text},
                            "finish_reason": (
                                event.finish_reason.value
                                if event.finish_reason is not None
                                else None
                            ),
                        }
                    ],
                }
                logprobs = _logprobs_payload(event)
                if logprobs is not None:
                    chunk["choices"][0]["logprobs"] = logprobs
                usage = _usage_payload(event)
                if usage is not None:
                    chunk["usage"] = usage
                yield _sse(chunk)
            yield "data: [DONE]\n\n"
        finally:
            _release_admission(permit)

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt")
        if prompt is None:
            raise HTTPException(status_code=400, detail="prompt is required")
        if isinstance(prompt, list):
            prompt = prompt[0]
        max_tokens = int(body.get("max_tokens") or 16)
        stream = bool(body.get("stream", False))
        if not stream:
            cid = f"cmpl-{uuid.uuid4().hex[:12]}"
            permit = _admit_http(request, body, max_tokens, cid)
            generation = _generation_request(
                cid,
                str(prompt),
                max_tokens,
                body,
                tenant_id=_permit_tenant(permit),
                trace_id=_trace_id(request),
            )
            try:
                events = [
                    item
                    async for item in _runtime_events(
                        generation, request.is_disconnected
                    )
                ]
            finally:
                _release_admission(permit)
            text = "".join(event.text for event in events)
            finish = events[-1].finish_reason if events else FinishReason.LENGTH
            return {
                "id": cid,
                "object": "text_completion",
                "created": int(time.time()),
                "model": engine.model_id,
                "usage": _usage_payload(events[-1]) if events else None,
                "choices": [
                    {
                        "index": 0,
                        "text": text,
                        "finish_reason": (
                            finish.value if finish is not None else "length"
                        ),
                        "logprobs": [
                            payload
                            for event in events
                            if (payload := _logprobs_payload(event)) is not None
                        ]
                        or None,
                    }
                ],
            }
        cid = f"cmpl-{uuid.uuid4().hex[:12]}"
        permit = _admit_http(request, body, max_tokens, cid)
        generation = _generation_request(
            cid,
            str(prompt),
            max_tokens,
            body,
            tenant_id=_permit_tenant(permit),
            trace_id=_trace_id(request),
        )
        return StreamingResponse(
            _stream_completion_text(generation, permit, request.is_disconnected),
            media_type="text/event-stream",
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or 16)
        stream = bool(body.get("stream", False))
        if not stream:
            prompt = _messages_to_prompt(engine.arch, messages)
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            permit = _admit_http(request, body, max_tokens, cid)
            generation = _generation_request(
                cid,
                prompt,
                max_tokens,
                body,
                tenant_id=_permit_tenant(permit),
                trace_id=_trace_id(request),
            )
            try:
                events = [
                    item
                    async for item in _runtime_events(
                        generation, request.is_disconnected
                    )
                ]
            finally:
                _release_admission(permit)
            text = "".join(event.text for event in events)
            finish = events[-1].finish_reason if events else FinishReason.LENGTH
            return {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": engine.model_id,
                "usage": _usage_payload(events[-1]) if events else None,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": (
                            finish.value if finish is not None else "length"
                        ),
                        "logprobs": [
                            payload
                            for event in events
                            if (payload := _logprobs_payload(event)) is not None
                        ]
                        or None,
                    }
                ],
            }
        prompt = _messages_to_prompt(engine.arch, messages)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        permit = _admit_http(request, body, max_tokens, cid)
        generation = _generation_request(
            cid,
            prompt,
            max_tokens,
            body,
            tenant_id=_permit_tenant(permit),
            trace_id=_trace_id(request),
        )
        return StreamingResponse(
            _stream_chat(generation, permit, request.is_disconnected),
            media_type="text/event-stream",
        )

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arch",
        choices=("llama", "qwen3"),
        default=None,
        help="Target family; derived from --execution-plan when supplied",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18132)
    p.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="KV / graph max sequence length (default 2048; raise for long prompts)",
    )
    p.add_argument(
        "--capacity",
        type=int,
        default=None,
        help="Continuous-batch slot count (default 16 concurrent requests) for "
        "qwen3 and llama when forward_static_batched is present. "
        "Set 1 to force serialized B=1.",
    )
    p.add_argument(
        "--model-dir",
        default="",
        help="Override ENGINETAILOR_MODEL_DIR / find_model_dir",
    )
    p.add_argument(
        "--execution-plan",
        default="",
        help="Canonical execution-plan JSON (Qwen3 or Llama plan-aware lane)",
    )
    p.add_argument(
        "--dump-execution-plan",
        default="",
        help="Write the effective canonical execution plan after startup",
    )
    args = p.parse_args(argv)

    execution_plan = None
    if args.execution_plan:
        with open(args.execution_plan, "rb") as f:
            execution_plan = ExecutionPlan.from_json_bytes(f.read())
    if execution_plan is not None:
        target = execution_plan.target
        for name, supplied, planned in (
            ("--arch", args.arch, target.arch),
            ("--max-len", args.max_len, target.max_len),
            ("--capacity", args.capacity, target.capacity),
        ):
            if supplied is not None and supplied != planned:
                raise PlanError(
                    f"{name}={supplied!r} conflicts with execution plan "
                    f"value {planned!r}"
                )
        arch = target.arch
        max_len = target.max_len
        capacity = target.capacity
    else:
        arch = args.arch or "llama"
        max_len = args.max_len if args.max_len is not None else 2048
        capacity = args.capacity if args.capacity is not None else 16

    if args.model_dir:
        os.environ["ENGINETAILOR_MODEL_DIR"] = args.model_dir
    if execution_plan is not None:
        repo = execution_plan.target.model.split("@", 1)[0]
        if "/" not in repo:
            repo = (
                "meta-llama/Llama-3.1-8B-Instruct"
                if arch == "llama"
                else "Qwen/Qwen3-4B"
            )
    else:
        repo = (
            "meta-llama/Llama-3.1-8B-Instruct"
            if arch == "llama"
            else "Qwen/Qwen3-4B"
        )
    model_dir = find_model_dir(repo)
    if execution_plan is not None:
        engine = Engine.from_plan(execution_plan, model_dir=model_dir)
    else:
        engine = Engine(arch, model_dir, max_len, capacity)
    if args.dump_execution_plan:
        if engine.execution_plan is None:
            raise PlanError(
                "--dump-execution-plan requires a plan-enabled target"
            )
        with open(args.dump_execution_plan, "wb") as f:
            f.write(engine.execution_plan.to_json_bytes())
    app = build_app(engine)
    import uvicorn  # lazy: optional server dep, not needed to import this module
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
