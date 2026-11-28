from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from enginetailor.artifacts import CapsuleCatalog, CapsuleContractError, CapsuleStatus
from enginetailor.control_plane import (
    CatalogDeploymentController,
    CatalogDeploymentSupervisor,
    DeploymentControlError,
    DeploymentHealthConfig,
    DeploymentRequestGateway,
)
from enginetailor.inference_listener import (
    InferenceListenerManifest,
    InferencePrincipalFile,
    InferenceTenantPolicy,
    assemble_inference_listener,
    prepare_inference_listener,
)
from enginetailor.openai_gateway import OpenAIGatewayAlias
from enginetailor.runtime import (
    DeploymentPolicy,
    FinishReason,
    LocalRuntimeHost,
    OutputEvent,
)
from orchestrate.deployment_bootstrap import read_inference_listener_manifest
from tests.test_catalog_deployment_controller import _entry, _load_spec, _Resolver

_TOKEN = "inference-listener-token-0123456789abcdef"


class _Policies:
    def resolve(self, snapshot):
        return {route.alias: DeploymentPolicy() for route in snapshot.routes}


def _manifest(tmp_path, *, listener=None) -> InferenceListenerManifest:
    return InferenceListenerManifest(
        aliases=(OpenAIGatewayAlias("chat", "llama"),),
        principals=(
            InferencePrincipalFile(
                "operator",
                "tenant-a",
                ("inference.generate",),
                (tmp_path / "inference.token").resolve(),
            ),
        ),
        tenant_policies=(
            InferenceTenantPolicy(
                "tenant-a",
                max_concurrent_requests=3,
                requests_per_second=20,
                burst=5,
            ),
        ),
        listener=listener or DeploymentHealthConfig(port=18083),
        default_alias="chat",
        max_request_bytes=32 * 1024,
    )


def _gateway(tmp_path):
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("chat", stable.descriptor.capsule_id).commit()

    class Engine:
        def generate_request(self, request):
            yield OutputEvent(
                request.request_id,
                0,
                " accepted",
                FinishReason.STOP,
            )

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
        policy_resolver=_Policies(),
    )
    return DeploymentRequestGateway(controller), supervisor


def test_inference_listener_manifest_is_canonical_and_credential_free(tmp_path) -> None:
    manifest = _manifest(tmp_path)
    raw = manifest.to_json_bytes()
    assert InferenceListenerManifest.from_json_bytes(raw) == manifest
    assert json.loads(raw)["schema"] == "enginetailor.inference-listener.v1"
    assert b"bearer_token_file" in raw
    assert _TOKEN.encode() not in raw
    path = (tmp_path / "inference.json").resolve()
    path.write_bytes(raw)
    assert read_inference_listener_manifest(path) == manifest

    with pytest.raises(DeploymentControlError, match="not canonical"):
        InferenceListenerManifest.from_json_bytes(
            json.dumps(manifest.to_dict(), indent=2).encode()
        )
    value = manifest.to_dict()
    value["principals"][0]["bearer_token"] = "inline-secret"
    with pytest.raises(DeploymentControlError, match="invalid schema"):
        InferenceListenerManifest.from_json_bytes(
            (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
    with pytest.raises(DeploymentControlError, match="absolute"):
        InferencePrincipalFile(
            "operator",
            "tenant-a",
            ("inference.generate",),
            Path("relative.token"),
        )


def test_inference_listener_assembles_owner_secret_and_routes_after_admission(
    tmp_path,
) -> None:
    manifest = _manifest(tmp_path)
    token_file = manifest.principals[0].bearer_token_file
    token_file.write_text(_TOKEN, encoding="utf-8")
    token_file.chmod(0o600)
    gateway, supervisor = _gateway(tmp_path)
    assembly = assemble_inference_listener(manifest, gateway)
    client = TestClient(assembly.app)

    assert client.get("/health/ready").status_code == 503
    supervisor.step()
    denied = client.post(
        "/v1/completions",
        json={"model": "chat", "prompt": "hello", "max_tokens": 1},
    )
    assert denied.status_code == 401
    response = client.post(
        "/v1/completions",
        headers={"authorization": f"Bearer {_TOKEN}"},
        json={"model": "chat", "prompt": "hello", "max_tokens": 1},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["text"] == " accepted"
    assert assembly.admission.active_requests("tenant-a") == 0
    supervisor.shutdown()

    token_file.chmod(0o644)
    with pytest.raises(CapsuleContractError, match="group or others"):
        assemble_inference_listener(manifest, gateway)


def test_inference_listener_validates_tls_material_before_app_construction(
    tmp_path,
) -> None:
    certificate = (tmp_path / "inference.crt").resolve()
    private_key = (tmp_path / "inference.key").resolve()
    certificate.write_text("certificate", encoding="utf-8")
    private_key.write_text("private", encoding="utf-8")
    private_key.chmod(0o644)
    manifest = _manifest(
        tmp_path,
        listener=DeploymentHealthConfig(
            host="0.0.0.0",
            port=18443,
            tls_certificate=certificate,
            tls_private_key=private_key,
        ),
    )
    manifest.principals[0].bearer_token_file.write_text(_TOKEN, encoding="utf-8")
    manifest.principals[0].bearer_token_file.chmod(0o600)
    gateway, _supervisor = _gateway(tmp_path)
    with pytest.raises(CapsuleContractError, match="group or others"):
        assemble_inference_listener(manifest, gateway)


def test_inference_listener_rejects_incomplete_tenant_intent_and_large_body(
    tmp_path,
) -> None:
    manifest = _manifest(tmp_path)
    with pytest.raises(DeploymentControlError, match="same tenants"):
        replace(
            manifest,
            tenant_policies=(InferenceTenantPolicy("tenant-b", 1, 1, 1),),
        )
    with pytest.raises(DeploymentControlError, match="serving scope"):
        replace(
            manifest,
            principals=(replace(manifest.principals[0], scopes=("read",)),),
        )
    with pytest.raises(DeploymentControlError, match="67108864"):
        replace(manifest, max_request_bytes=64 * 1024 * 1024 + 1)


def test_prepare_inference_listener_rejects_duplicate_secret_values(tmp_path) -> None:
    base = _manifest(tmp_path)
    second = InferencePrincipalFile(
        "operator-b",
        "tenant-a",
        ("inference.generate",),
        (tmp_path / "secondary.token").resolve(),
    )
    manifest = replace(base, principals=(base.principals[0], second))
    for principal in manifest.principals:
        principal.bearer_token_file.write_text("d" * 32 + "\n", encoding="utf-8")
        principal.bearer_token_file.chmod(0o600)
    with pytest.raises(DeploymentControlError, match="unique credentials"):
        prepare_inference_listener(manifest)
