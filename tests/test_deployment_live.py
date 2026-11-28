from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest
from cryptography.hazmat.primitives import serialization

from enginetailor.artifacts import CapsuleCatalog, LocalCatalogStorage, LocalSignedReleaseIndex
from enginetailor.artifacts.catalog_server import create_catalog_app
from enginetailor.artifacts.release_index_server import create_release_index_app
from enginetailor.control_plane import (
    CapsuleModelDirectory,
    DeploymentBootstrapManifest,
    DeploymentHealthConfig,
    DeploymentPolicyAsgiApplication,
    DeploymentPolicyAuthority,
    DeploymentServiceConfig,
    LocalDeploymentPolicyStorage,
    OciBootstrapConfig,
    RemoteAuthorityConfig,
    TrustedKeyFile,
)
from enginetailor.runtime import DeploymentPolicy
from orchestrate.deployment_bootstrap import (
    UvicornDeploymentHealthServer,
    assemble_deployment,
    run_deployment_process,
)
from orchestrate.exporter.common import copy_regular_tree
from orchestrate.exporter.supply_chain import read_signed_supply_chain
from tests.test_local_artifact_resolver import _release


def _port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _start_server(uvicorn, app, port: int):
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="critical",
            access_log=False,
            lifespan="off",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    return server, thread


def _stop_server(server, thread) -> None:
    server.should_exit = True
    thread.join(timeout=10)
    assert not thread.is_alive()


def _token(path: Path, value: str) -> Path:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path.resolve()


def test_live_deployment_reconstructs_from_authorities_and_reuses_cache(
    tmp_path,
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    release_root = tmp_path / "release"
    release_root.mkdir()
    entry, artifact, signer = _release(release_root)
    signed = read_signed_supply_chain(artifact.statement)
    public_key = (tmp_path / "capsule-root.pem").resolve()
    public_key.write_bytes(
        signer.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    trust_store = {"capsule-root": signer.public_key()}
    catalog_token_value = "catalog-live-token-0123456789abcdef"
    release_token_value = "release-live-token-0123456789abcdef"
    policy_token_value = "policy-live-token-0123456789abcdef"
    catalog_token = _token(tmp_path / "catalog.token", catalog_token_value)
    release_token = _token(tmp_path / "release.token", release_token_value)
    policy_token = _token(tmp_path / "policy.token", policy_token_value)

    catalog_root = (tmp_path / "catalog").resolve()
    catalog = CapsuleCatalog(LocalCatalogStorage(catalog_root))
    catalog.transaction().register(entry).bind(
        "fixture", entry.descriptor.capsule_id
    ).commit()
    index_root = (tmp_path / "release-index").resolve()
    LocalSignedReleaseIndex(index_root, trust_store=trust_store).publish(entry, signed)
    original_policy = DeploymentPolicy(max_queue_size=8, drain_timeout_ms=10_000)
    replacement_policy = DeploymentPolicy(
        max_queue_size=19,
        drain_timeout_ms=10_000,
    )
    policy_root = (tmp_path / "deployment-policy").resolve()
    policy_authority = DeploymentPolicyAuthority(
        LocalDeploymentPolicyStorage(policy_root)
    )
    policy_authority.transaction(catalog_revision=1).bind(
        "fixture", original_policy
    ).commit()
    catalog_port, release_port, policy_port = _port(), _port(), _port()
    while len({catalog_port, release_port, policy_port}) != 3:
        release_port, policy_port = _port(), _port()
    catalog_server, catalog_thread = _start_server(
        uvicorn,
        create_catalog_app(
            catalog_root,
            bearer_token_file=catalog_token,
        ),
        catalog_port,
    )
    release_server, release_thread = _start_server(
        uvicorn,
        create_release_index_app(
            index_root,
            bearer_token_file=release_token,
            trust_store=trust_store,
        ),
        release_port,
    )
    policy_server, policy_thread = _start_server(
        uvicorn,
        DeploymentPolicyAsgiApplication(
            LocalDeploymentPolicyStorage(policy_root),
            bearer_token=policy_token_value,
        ),
        policy_port,
    )

    environment_file = (tmp_path / "oci-env.json").resolve()
    environment_file.write_bytes(
        (
            json.dumps({"PATH": os.environ.get("PATH", "")}, separators=(",", ":"))
            + "\n"
        ).encode()
    )
    environment_file.chmod(0o600)
    docker = (tmp_path / "docker").resolve()
    docker.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    docker.chmod(0o700)
    cache_root = (tmp_path / "cache").resolve()
    transport_calls = []
    lifecycle_events = []
    old_drain_started = threading.Event()
    release_old_drain = threading.Event()

    class CopyTransport:
        def materialize(self, *, image, platform, destination):
            transport_calls.append((image, platform))
            copy_regular_tree(artifact.capsule, destination / "capsule")
            copy_regular_tree(artifact.wheelhouse, destination / "wheelhouse")

    class Engine:
        policy = None

        def configure_deployment(self, policy):
            self.policy = policy

        def drain(self, _timeout_ms):
            if self.policy == original_policy:
                old_drain_started.set()
                assert release_old_drain.wait(10)

        def close(self):
            lifecycle_events.append("engine-close")

    def engine_factory(_plan, _model_dir):
        lifecycle_events.append("engine-create")
        return Engine()

    def manifest(health_port: int) -> DeploymentBootstrapManifest:
        return DeploymentBootstrapManifest(
            catalog=RemoteAuthorityConfig(
                f"http://127.0.0.1:{catalog_port}",
                catalog_token,
                allow_insecure=True,
            ),
            release_index=RemoteAuthorityConfig(
                f"http://127.0.0.1:{release_port}",
                release_token,
                allow_insecure=True,
            ),
            policy_authority=RemoteAuthorityConfig(
                f"http://127.0.0.1:{policy_port}",
                policy_token,
                allow_insecure=True,
            ),
            capsule_trust_keys=(TrustedKeyFile("capsule-root", public_key),),
            provider_plugin_trust_keys=(),
            oci=OciBootstrapConfig(
                cache_root=cache_root,
                docker_executable=docker,
                environment_file=environment_file,
                model_directories=(
                    CapsuleModelDirectory(
                        entry.descriptor.capsule_id,
                        artifact.model_dir.resolve(),
                    ),
                ),
            ),
            policies=(),
            service=DeploymentServiceConfig(
                poll_interval_ms=50,
                initial_backoff_ms=10,
                max_backoff_ms=100,
                jitter_ratio=0,
            ),
            health=DeploymentHealthConfig(port=health_port),
        )

    try:
        for restart in range(2):
            health_port = _port()
            config = manifest(health_port)
            assembly = assemble_deployment(
                config,
                oci_transport=CopyTransport(),
                engine_factory=engine_factory,
            )
            observations = []
            observer_errors = []

            def observe_and_stop(
                port=health_port,
                observed=observations,
                restart_index=restart,
                deployment=assembly,
                errors=observer_errors,
            ) -> None:
                try:
                    deadline = time.monotonic() + 20
                    updated = restart_index != 0
                    while time.monotonic() < deadline:
                        try:
                            with urlopen(
                                f"http://127.0.0.1:{port}/ready",
                                timeout=1,
                            ) as response:
                                if response.status != 200:
                                    continue
                                status = json.loads(response.read())
                                applied_policy_revision = status["supervisor"][
                                    "applied_policy_revision"
                                ]
                                if not updated and applied_policy_revision == 1:
                                    policy_authority.transaction(
                                        catalog_revision=1
                                    ).bind("fixture", replacement_policy).commit()
                                    updated = True
                                    assert old_drain_started.wait(10)
                                    routed = deployment.controller.route(
                                        "fixture",
                                        "during-live-policy-drain",
                                        replacement_policy,
                                    )
                                    assert routed.binding.instance.identity.capsule_id == (
                                        entry.descriptor.capsule_id
                                    )
                                    generations = deployment.host.loaded_generations()
                                    assert len(generations) == 2
                                    with urlopen(
                                        f"http://127.0.0.1:{port}/metrics",
                                        timeout=1,
                                    ) as metrics:
                                        cutover_metrics = metrics.read().decode()
                                    for _capsule_id, generation in generations:
                                        assert f'generation="{generation}"' in (
                                            cutover_metrics
                                        )
                                    ready_lines = [
                                        line
                                        for line in cutover_metrics.splitlines()
                                        if line.startswith("enginetailor_runtime_ready{")
                                    ]
                                    assert len(ready_lines) == 2
                                    assert {line.rsplit(" ", 1)[1] for line in ready_lines} == {
                                        "0",
                                        "1",
                                    }
                                    release_old_drain.set()
                                    continue
                                if updated and applied_policy_revision == 2:
                                    observed.append(status)
                                    with urlopen(
                                        f"http://127.0.0.1:{port}/metrics",
                                        timeout=1,
                                    ) as metrics:
                                        observed.append(metrics.read().decode())
                                    assert len(deployment.host.loaded_generations()) == 1
                                    os.kill(os.getpid(), signal.SIGTERM)
                                    return
                        except (URLError, TimeoutError):
                            pass
                        time.sleep(0.02)
                    raise AssertionError("deployment did not converge policy")
                except Exception as exc:  # noqa: BLE001 - return thread failure
                    errors.append(exc)
                    release_old_drain.set()
                    os.kill(os.getpid(), signal.SIGTERM)

            observer = threading.Thread(target=observe_and_stop, daemon=True)
            observer.start()
            outcome = run_deployment_process(
                assembly,
                config.health,
                health_server=UvicornDeploymentHealthServer(
                    assembly.health_app,
                    config.health,
                    log_level="critical",
                ),
            )
            observer.join(timeout=5)
            assert not observer.is_alive()
            assert observer_errors == []
            assert outcome.pending_capsule_ids == ()
            assert observations[0]["ready"] is True
            assert "enginetailor_deployment_service_ready 1" in observations[1]
            assert "enginetailor_deployment_applied_policy_revision 2" in observations[1]
            assert not assembly.host.health_snapshot().live
            expected_engines = 2 if restart == 0 else 3
            assert lifecycle_events.count("engine-create") == expected_engines
            assert lifecycle_events.count("engine-close") == expected_engines
        assert len(transport_calls) == 1
    finally:
        _stop_server(policy_server, policy_thread)
        _stop_server(release_server, release_thread)
        _stop_server(catalog_server, catalog_thread)
