from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from enginetailor.runtime import (
    AdmissionPipeline,
    EngineIdentity,
    EngineServiceSnapshot,
    FinishReason,
    FixedWindowRateLimiter,
    GenerationRequest,
    OutputEvent,
    Principal,
    StaticBearerAuth,
    TokenLogprob,
    TokenLogprobs,
    Usage,
)
from enginetailor.serve_openai import build_app


class _Engine:
    cbatch = None
    arch = "llama"
    model_id = "fixture"
    capacity = 1
    execution_plan = None

    def __init__(self) -> None:
        self.gpu_pool = ThreadPoolExecutor(max_workers=1)

    def path_metrics(self):
        return {"serve_path": "fixture"}


class _RuntimeInstance:
    def __init__(self) -> None:
        self.engine = _Engine()
        self.identity = EngineIdentity("capsule", "bundle", "a" * 64, "fixture")
        self.requests: list[GenerationRequest] = []
        self.cancelled: list[str] = []

    def snapshot(self) -> EngineServiceSnapshot:
        return EngineServiceSnapshot(
            identity=self.identity,
            lifecycle="ready",
            live=True,
            ready=True,
            accepting_requests=True,
            active_requests=0,
            scheduler_metrics=None,
            observed_at_ns=1,
        )

    def prometheus_metrics(self) -> str:
        return self.snapshot().to_prometheus()

    def generate(self, request: GenerationRequest):
        self.requests.append(request)
        selected = TokenLogprob(7, " answer", -0.25)
        yield OutputEvent(
            request_id=request.request_id,
            index=0,
            text=" answer",
            finish_reason=FinishReason.STOP,
            token_id=7,
            logprobs=(TokenLogprobs(selected) if request.output.top_logprobs else None),
            usage=(
                Usage(prompt_tokens=1, completion_tokens=1)
                if request.output.include_usage
                else None
            ),
            trace_id=request.trace_id,
        )

    def cancel(self, request_id: str) -> bool:
        self.cancelled.append(request_id)
        return True


def _admission(limit: int = 32) -> AdmissionPipeline:
    return AdmissionPipeline(
        StaticBearerAuth({"secret": Principal("subject", ("tenant-a",), "tenant-a")}),
        FixedWindowRateLimiter(limit, 60),
    )


def test_http_health_metrics_auth_tenant_trace_and_cancellation() -> None:
    runtime = _RuntimeInstance()
    try:
        client = TestClient(build_app(runtime, admission=_admission()))
        assert client.get("/health/live").json()["live"] is True
        assert client.get("/health/ready").json()["ready"] is True
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "enginetailor_runtime_ready{" in metrics.text

        response = client.post(
            "/v1/completions",
            headers={
                "authorization": "Bearer secret",
                "x-enginetailor-tenant": "tenant-a",
                "traceparent": "trace-http",
            },
            json={
                "prompt": "Hello",
                "max_tokens": 2,
                "stop": ["DONE"],
                "top_logprobs": 1,
                "stream_options": {"include_usage": True},
                "response_format": {"type": "json_object"},
            },
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["text"] == " answer"
        assert response.json()["choices"][0]["logprobs"][0]["token_id"] == 7
        assert response.json()["usage"]["total_tokens"] == 2
        generation = runtime.requests[-1]
        assert generation.tenant_id == "tenant-a"
        assert generation.trace_id == "trace-http"
        assert generation.stop.text == ("DONE",)
        assert generation.output.structured.kind == "json_object"
        assert runtime.cancelled[-1] == generation.request_id

        denied = client.post(
            "/v1/completions",
            json={"prompt": "Hello", "max_tokens": 1},
        )
        assert denied.status_code == 401
    finally:
        runtime.engine.gpu_pool.shutdown(wait=True)


def test_http_rate_limit_is_fail_closed() -> None:
    runtime = _RuntimeInstance()
    try:
        client = TestClient(build_app(runtime, admission=_admission(limit=1)))
        headers = {"authorization": "Bearer secret"}
        first = client.post(
            "/v1/completions",
            headers=headers,
            json={"prompt": "Hello", "max_tokens": 1},
        )
        second = client.post(
            "/v1/completions",
            headers=headers,
            json={"prompt": "Hello", "max_tokens": 1},
        )
        assert first.status_code == 200
        assert second.status_code == 429
    finally:
        runtime.engine.gpu_pool.shutdown(wait=True)


def test_streaming_http_disconnect_cancels_runtime_owner() -> None:
    class BlockingRuntime(_RuntimeInstance):
        def __init__(self) -> None:
            super().__init__()
            self.released = threading.Event()

        def generate(self, request: GenerationRequest):
            self.requests.append(request)
            yield OutputEvent(
                request_id=request.request_id,
                index=0,
                text=" first",
                trace_id=request.trace_id,
            )
            self.released.wait(timeout=5)

        def cancel(self, request_id: str) -> bool:
            self.cancelled.append(request_id)
            self.released.set()
            return True

    runtime = BlockingRuntime()
    app = build_app(runtime, admission=_admission())
    body = json.dumps(
        {"prompt": "Hello", "max_tokens": 4, "stream": True}
    ).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/completions",
        "raw_path": b"/v1/completions",
        "query_string": b"",
        "headers": ((b"authorization", b"Bearer secret"),),
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }

    async def exercise_disconnect() -> None:
        request_sent = False
        disconnect = asyncio.Event()

        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if (
                message["type"] == "http.response.body"
                and b" first" in message.get("body", b"")
            ):
                disconnect.set()

        await app(scope, receive, send)

    try:
        asyncio.run(exercise_disconnect())
        assert runtime.cancelled == [runtime.requests[0].request_id]
        assert runtime.released.is_set()
    finally:
        runtime.engine.gpu_pool.shutdown(wait=True)
