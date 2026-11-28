from __future__ import annotations

import asyncio
import json
import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from enginetailor.artifacts import CapsuleCatalog, CapsuleStatus
from enginetailor.control_plane import (
    CatalogDeploymentController,
    CatalogDeploymentSupervisor,
    DeploymentRequestGateway,
)
from enginetailor.openai_gateway import OpenAIGatewayAlias, OpenAIGatewayAsgiApplication
from enginetailor.runtime import (
    AuthenticatedPrincipal,
    DeploymentPolicy,
    FinishReason,
    LocalRuntimeHost,
    OutputEvent,
    StaticTokenAuthenticator,
    TenantAdmissionController,
    TenantPolicy,
)
from tests.test_catalog_deployment_controller import _entry, _load_spec, _Resolver


class _Policies:
    def __init__(self, policy: DeploymentPolicy) -> None:
        self.policy = policy

    def resolve(self, snapshot):
        return {route.alias: self.policy for route in snapshot.routes}


def test_openai_gateway_admits_tenant_then_routes_stable_and_canary() -> None:
    stable = _load_spec("stable")
    canary = _load_spec("canary")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).register(_entry(canary, CapsuleStatus.STAGING)).bind(
        "chat", stable.descriptor.capsule_id
    ).canary("chat", canary.descriptor.capsule_id, 5_000).commit()
    observed_requests = []

    class Engine:
        def __init__(self, label: str) -> None:
            self.label = label

        def generate_request(self, request):
            observed_requests.append((self.label, request))
            yield OutputEvent(
                request.request_id,
                0,
                self.label,
                FinishReason.STOP,
                trace_id=request.trace_id,
            )

        def close(self):
            return None

    host = LocalRuntimeHost(
        engine_factory=lambda _plan, model_dir: Engine(model_dir.rsplit("/", 1)[-1])
    )
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable, canary)),
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=_Policies(DeploymentPolicy()),
    )
    route = catalog.snapshot().route("chat")
    tenant_by_capsule = {}
    for index in range(10_000):
        tenant = f"tenant-{index}"
        tenant_by_capsule.setdefault(route.resolve(tenant), tenant)
        if len(tenant_by_capsule) == 2:
            break
    assert len(tenant_by_capsule) == 2
    principals = {
        f"token-{capsule_id}": AuthenticatedPrincipal(
            subject=f"subject-{capsule_id}",
            tenant_id=tenant,
            scopes=frozenset({"inference.generate"}),
        )
        for capsule_id, tenant in tenant_by_capsule.items()
    }
    admission = TenantAdmissionController(
        authenticator=StaticTokenAuthenticator(principals),
        policies={
            tenant: TenantPolicy(
                max_concurrent_requests=2,
                requests_per_second=100,
                burst=10,
            )
            for tenant in tenant_by_capsule.values()
        },
    )
    gateway = DeploymentRequestGateway(controller)
    app = OpenAIGatewayAsgiApplication(
        gateway,
        aliases=(OpenAIGatewayAlias("chat", "llama"),),
        admission=admission,
    )
    client = TestClient(app)

    assert client.get("/health/ready").status_code == 503
    assert host.loaded_generations() == ()
    supervisor.step()
    assert client.get("/health/ready").status_code == 200
    assert client.get("/v1/models").json()["data"][0]["id"] == "chat"

    unauthorized = client.post(
        "/v1/completions",
        json={"model": "chat", "prompt": "secret", "max_tokens": 1},
    )
    assert unauthorized.status_code == 401
    assert observed_requests == []

    for capsule_id, tenant in tenant_by_capsule.items():
        response = client.post(
            "/v1/completions",
            headers={
                "authorization": f"Bearer token-{capsule_id}",
                "traceparent": f"trace-{tenant}",
            },
            json={"model": "chat", "prompt": "hello", "max_tokens": 1},
        )
        assert response.status_code == 200
        assert response.json()["model"] == "chat"
        assert response.json()["choices"][0]["text"] in {"stable", "canary"}
        label, generation = observed_requests[-1]
        assert label == response.json()["choices"][0]["text"]
        assert generation.tenant_id == tenant
        assert generation.trace_id == f"trace-{tenant}"

    mismatch = client.post(
        "/v1/completions",
        headers={"x-enginetailor-alias": "other"},
        json={"model": "chat", "prompt": "hello", "max_tokens": 1},
    )
    assert mismatch.status_code == 400
    metrics = client.get("/metrics").text
    assert "enginetailor_gateway_ready 1" in metrics
    assert "secret" not in metrics
    assert all(tenant not in metrics for tenant in tenant_by_capsule.values())
    supervisor.shutdown()


def test_openai_gateway_stream_disconnect_cancels_and_releases_tenant() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("chat", stable.descriptor.capsule_id).commit()
    cancelled = []
    released = threading.Event()

    class Engine:
        def generate_request(self, request):
            yield OutputEvent(request.request_id, 0, " first")
            released.wait(timeout=5)

        def cancel(self, request_id):
            cancelled.append(request_id)
            released.set()
            return True

        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=_Policies(DeploymentPolicy()),
    )
    supervisor.step()
    admission = TenantAdmissionController(
        authenticator=StaticTokenAuthenticator(
            {
                "secret": AuthenticatedPrincipal(
                    "subject",
                    "tenant-a",
                    frozenset({"inference.generate"}),
                )
            }
        ),
        policies={
            "tenant-a": TenantPolicy(
                max_concurrent_requests=1,
                requests_per_second=100,
                burst=10,
            )
        },
    )
    gateway = DeploymentRequestGateway(controller)
    app = OpenAIGatewayAsgiApplication(
        gateway,
        aliases=(OpenAIGatewayAlias("chat", "llama"),),
        admission=admission,
    )
    body = json.dumps(
        {
            "model": "chat",
            "prompt": "hello",
            "max_tokens": 4,
            "stream": True,
        }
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

    asyncio.run(exercise_disconnect())
    assert len(cancelled) == 1
    assert released.is_set()
    assert gateway.active_request_count() == 0
    assert admission.active_requests("tenant-a") == 0
    supervisor.shutdown()
