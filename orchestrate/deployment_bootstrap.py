"""Assemble an owner deployment manifest into the ENGINETAILOR control plane."""

from __future__ import annotations

import argparse
import json
import signal
import ssl
import stat
import sys
import threading
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from enginetailor.artifacts import (
    CapsuleCatalog,
    CapsuleContractError,
    CatalogHttpTransport,
    HttpCatalogStorage,
    HttpSignedReleaseStatementResolver,
    ReleaseIndexHttpTransport,
)
from enginetailor.artifacts.catalog_server import read_bearer_token_file
from enginetailor.control_plane import (
    AuthorityDeploymentPolicyResolver,
    CatalogDeploymentController,
    CatalogDeploymentService,
    CatalogDeploymentSupervisor,
    DeploymentBootstrapManifest,
    DeploymentControlError,
    DeploymentHealthConfig,
    DeploymentPolicyAuthority,
    DeploymentPolicyError,
    DeploymentPolicyHttpTransport,
    DeploymentRequestGateway,
    DeploymentServiceAsgiApplication,
    HttpDeploymentPolicyStorage,
    HttpReplicaMembershipStorage,
    ReclamationOutcome,
    RemoteReplicaEndpointResolver,
    ReplicaGatewayAsgiApplication,
    ReplicaGatewayHttpTransport,
    ReplicaMembershipConverger,
    ReplicaMembershipHttpTransport,
    StaticDeploymentPolicyResolver,
    UrllibReplicaGatewayTransport,
    UrllibReplicaMembershipTransport,
)
from enginetailor.control_plane.replica_gateway_server import (
    create_replica_gateway_app,
    read_replica_gateway_bearer_token_file,
)
from enginetailor.control_plane.replica_server import (
    read_replica_membership_bearer_token_file,
)
from enginetailor.inference_listener import (
    InferenceListenerManifest,
    PreparedInferenceListener,
    prepare_inference_listener,
)
from enginetailor.openai_gateway import OpenAIGatewayAsgiApplication
from enginetailor.runtime import LocalRuntimeHost

from .exporter.artifact_materializer import (
    DockerOciArtifactTransport,
    OciArtifactTransport,
    SignedOciArtifactMaterializer,
)
from .exporter.artifact_resolver import OciSignedArtifactResolver
from .exporter.contract import ExportError
from .exporter.supply_chain import load_ed25519_public_key

_MAX_ENVIRONMENT_BYTES = 1024 * 1024


def _regular_path(path: Path, *, label: str, directory: bool, owner_only: bool) -> Path:
    if not isinstance(path, Path) or not path.is_absolute() or path.is_symlink():
        raise DeploymentControlError(f"{label} must be an absolute non-symlink path")
    resolved = path.resolve()
    valid = resolved.is_dir() if directory else resolved.is_file()
    if not valid:
        kind = "directory" if directory else "file"
        raise DeploymentControlError(f"{label} must be a regular {kind}: {resolved}")
    if owner_only and stat.S_IMODE(resolved.stat().st_mode) & 0o077:
        raise DeploymentControlError(
            f"{label} must not be accessible by group or others"
        )
    return resolved


def read_oci_environment_file(path: Path) -> dict[str, str]:
    """Read a canonical owner-only subprocess environment without inheritance."""
    resolved = _regular_path(
        path,
        label="OCI environment file",
        directory=False,
        owner_only=True,
    )
    try:
        raw = resolved.read_bytes()
    except OSError as exc:
        raise DeploymentControlError("cannot read OCI environment file") from exc
    if len(raw) > _MAX_ENVIRONMENT_BYTES:
        raise DeploymentControlError("OCI environment file exceeds the size limit")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DeploymentControlError("OCI environment file is not valid JSON") from exc
    if not isinstance(value, dict) or any(
        not isinstance(name, str)
        or not name
        or "=" in name
        or "\x00" in name
        or not isinstance(item, str)
        or "\x00" in item
        for name, item in value.items()
    ):
        raise DeploymentControlError(
            "OCI environment file must be a string-to-string object"
        )
    canonical = (
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    if raw != canonical:
        raise DeploymentControlError("OCI environment file JSON is not canonical")
    return dict(value)


def read_deployment_bootstrap_manifest(path: str | Path) -> DeploymentBootstrapManifest:
    candidate = Path(path).expanduser()
    resolved = _regular_path(
        candidate,
        label="deployment bootstrap manifest",
        directory=False,
        owner_only=False,
    )
    try:
        return DeploymentBootstrapManifest.from_json_bytes(resolved.read_bytes())
    except OSError as exc:
        raise DeploymentControlError(
            "cannot read deployment bootstrap manifest"
        ) from exc


def read_inference_listener_manifest(path: str | Path) -> InferenceListenerManifest:
    candidate = Path(path).expanduser()
    resolved = _regular_path(
        candidate,
        label="inference listener manifest",
        directory=False,
        owner_only=False,
    )
    try:
        return InferenceListenerManifest.from_json_bytes(resolved.read_bytes())
    except OSError as exc:
        raise DeploymentControlError(
            "cannot read inference listener manifest"
        ) from exc


def _trust_store(records, *, label: str) -> dict[str, Any]:
    result = {}
    for record in records:
        path = _regular_path(
            record.path,
            label=f"{label} public key",
            directory=False,
            owner_only=False,
        )
        try:
            result[record.key_id] = load_ed25519_public_key(path)
        except ExportError as exc:
            raise DeploymentControlError(f"cannot load {label} public key") from exc
    return result


@dataclass(frozen=True)
class DeploymentAssembly:
    """Fully wired but not yet running deployment ownership unit."""

    catalog: CapsuleCatalog
    host: LocalRuntimeHost
    controller: CatalogDeploymentController
    gateway: DeploymentRequestGateway
    supervisor: CatalogDeploymentSupervisor
    service: CatalogDeploymentService
    health_app: DeploymentServiceAsgiApplication
    policy_authority: DeploymentPolicyAuthority | None = None
    generation_gateway: Any | None = None
    replica_converger: ReplicaMembershipConverger | None = None
    replica_poll_interval_ms: int | None = None
    process_operations: DeploymentProcessOperations | None = None


class DeploymentProcessOperations:
    """Sanitized lifecycle registry for process-owned listeners and pollers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._components: dict[str, dict[str, object]] = {}

    def configure(self, components: Mapping[str, str]) -> None:
        if (
            not isinstance(components, Mapping)
            or not components
            or any(
                not isinstance(name, str)
                or not name
                or any(character not in "abcdefghijklmnopqrstuvwxyz-" for character in name)
                or kind not in {"listener", "poller"}
                for name, kind in components.items()
            )
        ):
            raise DeploymentControlError("deployment process components are invalid")
        with self._lock:
            if self._components:
                raise DeploymentControlError(
                    "deployment process components are already configured"
                )
            self._components = {
                name: {
                    "kind": kind,
                    "state": "starting",
                    "failures": 0,
                    "last_error_type": None,
                }
                for name, kind in sorted(components.items())
            }

    def _set_state(self, name: str, state: str) -> None:
        with self._lock:
            try:
                component = self._components[name]
            except KeyError as exc:
                raise DeploymentControlError(
                    "deployment process component is not configured"
                ) from exc
            if component["state"] != "failed":
                component["state"] = state

    def running(self, name: str) -> None:
        self._set_state(name, "running")

    def stopping(self) -> None:
        with self._lock:
            for component in self._components.values():
                if component["state"] in {"starting", "running"}:
                    component["state"] = "stopping"

    def stopped(self, name: str) -> None:
        self._set_state(name, "stopped")

    def failed(self, name: str, exc: BaseException) -> None:
        error_type = type(exc).__name__[:128]
        error_type = "".join(
            character if character.isascii() and character.isalnum() else "_"
            for character in error_type
        ) or "Exception"
        with self._lock:
            try:
                component = self._components[name]
            except KeyError as missing:
                raise DeploymentControlError(
                    "deployment process component is not configured"
                ) from missing
            component["state"] = "failed"
            component["failures"] = int(component["failures"]) + 1
            component["last_error_type"] = error_type

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            components = [
                {"name": name, **component}
                for name, component in sorted(self._components.items())
            ]
        return {"components": components}

    def render_metrics(self) -> str:
        lines = [
            "# TYPE enginetailor_deployment_process_component_info gauge",
            "# TYPE enginetailor_deployment_process_component_failures_total counter",
        ]
        for component in self.snapshot()["components"]:
            labels = (
                f'component="{component["name"]}",'
                f'kind="{component["kind"]}",'
                f'state="{component["state"]}"'
            )
            lines.append(
                f"enginetailor_deployment_process_component_info{{{labels}}} 1"
            )
            lines.append(
                "enginetailor_deployment_process_component_failures_total"
                f'{{component="{component["name"]}",kind="{component["kind"]}"}} '
                f'{component["failures"]}'
            )
        return "\n".join(lines) + "\n"


@runtime_checkable
class DeploymentHealthServer(Protocol):
    """Blocking health server controlled by the deployment process."""

    def run(self) -> None: ...

    def request_stop(self) -> None: ...


class _UvicornDeploymentServer(DeploymentHealthServer):
    def __init__(
        self,
        app: Any,
        config: DeploymentHealthConfig,
        *,
        service_name: str,
        log_level: str = "info",
    ) -> None:
        if not isinstance(config, DeploymentHealthConfig):
            raise TypeError("config must be a DeploymentHealthConfig")
        if log_level not in {"critical", "error", "warning", "info", "debug"}:
            raise DeploymentControlError(f"{service_name} server log_level is invalid")
        try:
            import uvicorn
        except ImportError as exc:
            raise DeploymentControlError(
                f"running deployment {service_name} requires uvicorn"
            ) from exc
        self._server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=config.host,
                port=config.port,
                log_level=log_level,
                proxy_headers=False,
                server_header=False,
                date_header=False,
                ssl_certfile=(
                    None
                    if config.tls_certificate is None
                    else str(config.tls_certificate)
                ),
                ssl_keyfile=(
                    None
                    if config.tls_private_key is None
                    else str(config.tls_private_key)
                ),
                workers=1,
            )
        )

    def run(self) -> None:
        self._server.run()

    def request_stop(self) -> None:
        self._server.should_exit = True


class UvicornDeploymentHealthServer(_UvicornDeploymentServer):
    """Hardened single-process Uvicorn adapter for the read-only health app."""

    def __init__(
        self,
        app: DeploymentServiceAsgiApplication,
        config: DeploymentHealthConfig,
        *,
        log_level: str = "info",
    ) -> None:
        if not isinstance(app, DeploymentServiceAsgiApplication):
            raise TypeError("app must be a DeploymentServiceAsgiApplication")
        super().__init__(
            app,
            config,
            service_name="health",
            log_level=log_level,
        )


class UvicornDeploymentInferenceServer(_UvicornDeploymentServer):
    """Hardened Uvicorn owner for the authenticated OpenAI data plane."""

    def __init__(
        self,
        app: OpenAIGatewayAsgiApplication,
        config: DeploymentHealthConfig,
        *,
        log_level: str = "info",
    ) -> None:
        if not isinstance(app, OpenAIGatewayAsgiApplication):
            raise TypeError("app must be an OpenAIGatewayAsgiApplication")
        super().__init__(
            app,
            config,
            service_name="inference",
            log_level=log_level,
        )


class UvicornDeploymentReplicaGatewayServer(_UvicornDeploymentServer):
    """Hardened Uvicorn owner for the authenticated internal data plane."""

    def __init__(
        self,
        app: ReplicaGatewayAsgiApplication,
        config: DeploymentHealthConfig,
        *,
        log_level: str = "info",
    ) -> None:
        if not isinstance(app, ReplicaGatewayAsgiApplication):
            raise TypeError("app must be a ReplicaGatewayAsgiApplication")
        super().__init__(
            app,
            config,
            service_name="replica gateway",
            log_level=log_level,
        )


def assemble_deployment(
    manifest: DeploymentBootstrapManifest,
    *,
    catalog_transport: CatalogHttpTransport | None = None,
    release_transport: ReleaseIndexHttpTransport | None = None,
    policy_transport: DeploymentPolicyHttpTransport | None = None,
    replica_membership_transport: ReplicaMembershipHttpTransport | None = None,
    replica_gateway_transport: ReplicaGatewayHttpTransport | None = None,
    oci_transport: OciArtifactTransport | None = None,
    engine_factory=None,
) -> DeploymentAssembly:
    """Validate all local authority first, then connect remote control planes."""
    if not isinstance(manifest, DeploymentBootstrapManifest):
        raise TypeError("manifest must be a DeploymentBootstrapManifest")

    # All local credentials, trust roots, paths, and policy are admitted before
    # the first remote Catalog read. No target package is imported here.
    catalog_token = read_bearer_token_file(manifest.catalog.bearer_token_file)
    release_token = read_bearer_token_file(manifest.release_index.bearer_token_file)
    policy_token = (
        None
        if manifest.policy_authority is None
        else read_bearer_token_file(manifest.policy_authority.bearer_token_file)
    )
    replica_membership_token = (
        None
        if manifest.replica_client is None
        else read_replica_membership_bearer_token_file(
            manifest.replica_client.membership_authority.bearer_token_file
        )
    )
    replica_gateway_token = (
        None
        if manifest.replica_client is None
        else read_replica_gateway_bearer_token_file(
            manifest.replica_client.gateway_bearer_token_file
        )
    )
    if manifest.replica_gateway_listener is not None:
        read_replica_gateway_bearer_token_file(
            manifest.replica_gateway_listener.bearer_token_file
        )
    capsule_trust = _trust_store(manifest.capsule_trust_keys, label="Capsule")
    provider_trust = _trust_store(
        manifest.provider_plugin_trust_keys,
        label="Provider plugin",
    )
    environment = read_oci_environment_file(manifest.oci.environment_file)
    model_dirs = {
        item.capsule_id: _regular_path(
            item.path,
            label="Capsule model root",
            directory=True,
            owner_only=False,
        )
        for item in manifest.oci.model_directories
    }
    if manifest.health.tls_certificate is not None:
        _regular_path(
            manifest.health.tls_certificate,
            label="health TLS certificate",
            directory=False,
            owner_only=False,
        )
        _regular_path(
            manifest.health.tls_private_key,
            label="health TLS private key",
            directory=False,
            owner_only=True,
        )
    replica_ssl_context = None
    if (
        manifest.replica_client is not None
        and manifest.replica_client.tls_ca_certificate is not None
    ):
        replica_ca = _regular_path(
            manifest.replica_client.tls_ca_certificate,
            label="replica TLS CA certificate",
            directory=False,
            owner_only=False,
        )
        try:
            replica_ssl_context = ssl.create_default_context(cafile=str(replica_ca))
        except (OSError, ssl.SSLError) as exc:
            raise DeploymentControlError("cannot load replica TLS CA certificate") from exc
    if manifest.replica_gateway_listener is not None:
        listener = manifest.replica_gateway_listener.listener
        if listener.tls_certificate is not None:
            _regular_path(
                listener.tls_certificate,
                label="replica gateway TLS certificate",
                directory=False,
                owner_only=False,
            )
            _regular_path(
                listener.tls_private_key,
                label="replica gateway TLS private key",
                directory=False,
                owner_only=True,
            )

    selected_oci_transport = oci_transport or DockerOciArtifactTransport(
        manifest.oci.docker_executable,
        environment=environment,
    )
    materializer = SignedOciArtifactMaterializer(
        cache_root=manifest.oci.cache_root,
        transport=selected_oci_transport,
        trust_store=capsule_trust,
    )
    release_resolver = HttpSignedReleaseStatementResolver(
        manifest.release_index.base_url,
        trust_store=capsule_trust,
        bearer_token=release_token,
        timeout_seconds=manifest.release_index.timeout_ms / 1000,
        max_response_bytes=manifest.release_index.max_response_bytes,
        transport=release_transport,
        allow_insecure=manifest.release_index.allow_insecure,
    )
    artifact_resolver = OciSignedArtifactResolver(
        release_resolver=release_resolver,
        model_dirs=model_dirs,
        materializer=materializer,
        capsule_trust_store=capsule_trust,
        provider_plugin_trust_store=provider_trust,
    )
    host_kwargs = {
        "supply_chain_trust_store": capsule_trust,
        "provider_plugin_trust_store": provider_trust,
        "require_signed_capsules": True,
    }
    if engine_factory is not None:
        host_kwargs["engine_factory"] = engine_factory
    with ExitStack() as startup:
        host = LocalRuntimeHost(**host_kwargs)
        startup.callback(host.close)
        storage = HttpCatalogStorage(
            manifest.catalog.base_url,
            bearer_token=catalog_token,
            timeout_seconds=manifest.catalog.timeout_ms / 1000,
            transport=catalog_transport,
            allow_insecure=manifest.catalog.allow_insecure,
            max_response_bytes=manifest.catalog.max_response_bytes,
        )
        try:
            catalog = CapsuleCatalog(storage)
        except CapsuleContractError as exc:
            raise DeploymentControlError("remote Catalog startup failed") from exc
        controller = CatalogDeploymentController(
            catalog=catalog,
            host=host,
            resolver=artifact_resolver,
        )
        gateway = DeploymentRequestGateway(controller)
        replica_converger = None
        generation_gateway = gateway
        if manifest.replica_client is not None:
            replica_config = manifest.replica_client
            membership = replica_config.membership_authority
            selected_membership_transport = (
                replica_membership_transport
                or UrllibReplicaMembershipTransport(ssl_context=replica_ssl_context)
            )
            membership_storage = HttpReplicaMembershipStorage(
                membership.base_url,
                bearer_token=replica_membership_token,
                timeout_seconds=membership.timeout_ms / 1000,
                max_response_bytes=membership.max_response_bytes,
                transport=selected_membership_transport,
                allow_insecure=membership.allow_insecure,
            )
            selected_replica_transport = (
                replica_gateway_transport
                or UrllibReplicaGatewayTransport(ssl_context=replica_ssl_context)
            )
            endpoint_resolver = RemoteReplicaEndpointResolver(
                default_bearer_token=replica_gateway_token,
                transport=selected_replica_transport,
                timeout_seconds=replica_config.timeout_ms / 1000,
                max_response_bytes=replica_config.max_response_bytes,
                max_event_bytes=replica_config.max_event_bytes,
                max_stream_bytes=replica_config.max_stream_bytes,
                circuit_failure_threshold=(
                    replica_config.circuit_failure_threshold
                ),
                circuit_reset_seconds=replica_config.circuit_reset_ms / 1000,
            )
            replica_converger = ReplicaMembershipConverger(
                membership_storage,
                endpoint_resolver,
                max_affinity_entries=replica_config.max_affinity_entries,
            )
            generation_gateway = replica_converger.gateway
        policy_authority = None
        if manifest.policy_authority is None:
            policy_resolver = StaticDeploymentPolicyResolver(
                {item.alias: item.policy for item in manifest.policies}
            )
        else:
            policy_storage = HttpDeploymentPolicyStorage(
                manifest.policy_authority.base_url,
                bearer_token=policy_token,
                timeout_seconds=manifest.policy_authority.timeout_ms / 1000,
                transport=policy_transport,
                allow_insecure=manifest.policy_authority.allow_insecure,
                max_response_bytes=manifest.policy_authority.max_response_bytes,
            )
            try:
                policy_authority = DeploymentPolicyAuthority(policy_storage)
            except DeploymentPolicyError as exc:
                raise DeploymentControlError(
                    "remote DeploymentPolicy startup failed"
                ) from exc
            policy_resolver = AuthorityDeploymentPolicyResolver(policy_authority)
        supervisor = CatalogDeploymentSupervisor(
            controller=controller,
            policy_resolver=policy_resolver,
        )
        service = CatalogDeploymentService(
            supervisor=supervisor,
            config=manifest.service,
        )
        process_operations = DeploymentProcessOperations()

        def operations_status() -> dict[str, object]:
            service_state = service.status()
            process_state = process_operations.snapshot()
            listener_down = any(
                component["kind"] == "listener"
                and component["state"] != "running"
                for component in process_state["components"]
            )
            replica_state = None
            availability_alert = not service_state.ready or listener_down
            drain_alert = False
            recovery_alert = False
            saturation_alert = False
            if replica_converger is not None:
                convergence = replica_converger.status()
                replica_set = replica_converger.gateway.status()
                active_members = [
                    member
                    for member in replica_set.members
                    if member.lifecycle.value == "active"
                ]
                availability_alert = availability_alert or not active_members or all(
                    member.circuit_open is True for member in active_members
                )
                drain_alert = any(
                    member.lifecycle.value == "draining"
                    for member in replica_set.members
                )
                recovery_alert = not convergence.converged or any(
                    member.circuit_open is True for member in active_members
                )
                saturation_alert = bool(active_members) and all(
                    member.saturated for member in active_members
                )
                replica_state = {
                    "convergence": convergence.to_dict(),
                    "set": replica_set.to_dict(),
                }
            return {
                "kind": "enginetailor.deployment-operations",
                "schema_version": 1,
                "service": service_state.to_dict(),
                "process": process_state,
                "replica": replica_state,
                "slo_alerts": {
                    "availability": availability_alert,
                    "drain": drain_alert,
                    "recovery": recovery_alert,
                    "saturation": saturation_alert,
                },
            }

        def operations_metrics() -> str:
            metrics = controller.prometheus_metrics()
            if replica_converger is not None:
                metrics += replica_converger.render_metrics()
            metrics += process_operations.render_metrics()
            metrics += "# TYPE enginetailor_deployment_slo_alert gauge\n"
            for objective, alert in operations_status()["slo_alerts"].items():
                metrics += (
                    f'enginetailor_deployment_slo_alert{{objective="{objective}"}} '
                    f"{int(alert)}\n"
                )
            return metrics

        assembly = DeploymentAssembly(
            catalog=catalog,
            host=host,
            controller=controller,
            gateway=gateway,
            supervisor=supervisor,
            service=service,
            health_app=DeploymentServiceAsgiApplication(
                service,
                controller_metrics=operations_metrics,
                runtime_metrics=host.prometheus_metrics,
                operations_status=operations_status,
            ),
            policy_authority=policy_authority,
            generation_gateway=generation_gateway,
            replica_converger=replica_converger,
            replica_poll_interval_ms=(
                None
                if manifest.replica_client is None
                else manifest.replica_client.poll_interval_ms
            ),
            process_operations=process_operations,
        )
        startup.pop_all()
        return assembly


def run_deployment_process(
    assembly: DeploymentAssembly,
    health_config: DeploymentHealthConfig,
    *,
    health_server: DeploymentHealthServer | None = None,
    inference_server: DeploymentHealthServer | None = None,
    replica_gateway_server: DeploymentHealthServer | None = None,
) -> ReclamationOutcome:
    """Run control/data listeners under one signal and shutdown owner."""
    if not isinstance(assembly, DeploymentAssembly):
        raise TypeError("assembly must be a DeploymentAssembly")
    if not isinstance(health_config, DeploymentHealthConfig):
        raise TypeError("health_config must be a DeploymentHealthConfig")
    if threading.current_thread() is not threading.main_thread():
        raise DeploymentControlError(
            "deployment process must run in the main thread for signal ownership"
        )
    selected_server = health_server or UvicornDeploymentHealthServer(
        assembly.health_app,
        health_config,
    )
    if not isinstance(selected_server, DeploymentHealthServer):
        raise TypeError("health_server must implement DeploymentHealthServer")
    if inference_server is not None and not isinstance(
        inference_server,
        DeploymentHealthServer,
    ):
        raise TypeError("inference_server must implement DeploymentHealthServer")
    if replica_gateway_server is not None and not isinstance(
        replica_gateway_server,
        DeploymentHealthServer,
    ):
        raise TypeError(
            "replica_gateway_server must implement DeploymentHealthServer"
        )
    servers = [("health", selected_server)]
    if inference_server is not None:
        servers.append(("inference", inference_server))
    if replica_gateway_server is not None:
        servers.append(("replica-gateway", replica_gateway_server))

    process_operations = assembly.process_operations
    if process_operations is None:
        raise DeploymentControlError("deployment process operations are unavailable")
    process_operations.configure(
        {
            **{label: "listener" for label, _server in servers},
            **(
                {"replica-convergence": "poller"}
                if assembly.replica_converger is not None
                else {}
            ),
        }
    )

    process_stop = threading.Event()
    server_failures: list[tuple[str, BaseException]] = []

    def serve(label: str, server: DeploymentHealthServer) -> None:
        process_operations.running(label)
        try:
            server.run()
        except Exception as exc:  # noqa: BLE001 - isolate arbitrary server adapters
            server_failures.append((label, exc))
            process_operations.failed(label, exc)
        finally:
            if not process_stop.is_set() and not server_failures:
                failure = DeploymentControlError(
                    f"deployment {label} server exited"
                )
                server_failures.append((label, failure))
                process_operations.failed(label, failure)
            elif process_stop.is_set():
                process_operations.stopped(label)
            assembly.service.request_stop()

    def stop_from_signal(_signum, _frame) -> None:
        process_stop.set()
        process_operations.stopping()
        assembly.service.request_stop()

    previous = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    server_threads = [
        threading.Thread(
            target=serve,
            args=(label, server),
            name=f"enginetailor-deployment-{label}",
            daemon=True,
        )
        for label, server in servers
    ]
    convergence_thread = None
    if assembly.replica_converger is not None:
        if assembly.replica_poll_interval_ms is None:
            raise DeploymentControlError("replica poll interval is unavailable")

        def converge_membership() -> None:
            interval = assembly.replica_poll_interval_ms / 1000
            process_operations.running("replica-convergence")
            try:
                while not process_stop.is_set():
                    assembly.replica_converger.step()
                    if process_stop.wait(interval):
                        return
            except Exception as exc:  # noqa: BLE001 - stop the ownership unit
                server_failures.append(("replica-convergence", exc))
                process_operations.failed("replica-convergence", exc)
                assembly.service.request_stop()
            finally:
                if process_stop.is_set():
                    process_operations.stopped("replica-convergence")

        convergence_thread = threading.Thread(
            target=converge_membership,
            name="enginetailor-deployment-replica-convergence",
            daemon=True,
        )
    started_threads: list[threading.Thread] = []
    try:
        for signum in previous:
            signal.signal(signum, stop_from_signal)
        for server_thread in server_threads:
            server_thread.start()
            started_threads.append(server_thread)
        if convergence_thread is not None:
            convergence_thread.start()
        outcome = assembly.service.run()
    finally:
        process_stop.set()
        process_operations.stopping()
        for label, server in servers:
            try:
                server.request_stop()
            except Exception as exc:  # noqa: BLE001 - isolate server adapters
                server_failures.append((label, exc))
                process_operations.failed(label, exc)
        for server_thread in started_threads:
            server_thread.join(timeout=30)
            if server_thread.is_alive():
                label = server_thread.name.removeprefix("enginetailor-deployment-")
                server_failures.append(
                    (
                        label,
                        DeploymentControlError(
                            f"deployment {label} server did not stop within 30 seconds"
                        ),
                    )
                )
                process_operations.failed(label, server_failures[-1][1])
        if convergence_thread is not None:
            convergence_thread.join(timeout=30)
            if convergence_thread.is_alive():
                server_failures.append(
                    (
                        "replica-convergence",
                        DeploymentControlError(
                            "deployment replica convergence did not stop within "
                            "30 seconds"
                        ),
                    )
                )
                process_operations.failed(
                    "replica-convergence",
                    server_failures[-1][1],
                )
            else:
                process_operations.stopped("replica-convergence")
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if server_failures:
        label, failure = server_failures[0]
        raise DeploymentControlError(
            f"deployment {label} server failed: " + type(failure).__name__
        ) from failure
    return outcome


def run_deployment_from_manifest(
    manifest_path: str | Path,
    *,
    inference_manifest_path: str | Path | None = None,
    log_level: str = "info",
) -> ReclamationOutcome:
    """Assemble and run one production deployment ownership unit."""
    manifest = read_deployment_bootstrap_manifest(manifest_path)
    prepared_inference: PreparedInferenceListener | None = None
    if inference_manifest_path is not None:
        prepared_inference = prepare_inference_listener(
            read_inference_listener_manifest(inference_manifest_path)
        )
        if prepared_inference.manifest.listener.port == manifest.health.port:
            raise DeploymentControlError(
                "health and inference listeners must use different ports"
            )
        if (
            manifest.replica_gateway_listener is not None
            and prepared_inference.manifest.listener.port
            == manifest.replica_gateway_listener.listener.port
        ):
            raise DeploymentControlError(
                "inference and replica gateway listeners must use different ports"
            )
    with ExitStack() as lifecycle:
        assembly = assemble_deployment(manifest)
        lifecycle.callback(assembly.service.shutdown)
        health_server = UvicornDeploymentHealthServer(
            assembly.health_app,
            manifest.health,
            log_level=log_level,
        )
        inference_server = None
        if prepared_inference is not None:
            inference = prepared_inference.bind(
                assembly.generation_gateway or assembly.gateway
            )
            inference_server = UvicornDeploymentInferenceServer(
                inference.app,
                inference.listener,
                log_level=log_level,
            )
        replica_gateway_server = None
        if manifest.replica_gateway_listener is not None:
            replica_listener = manifest.replica_gateway_listener
            replica_app = create_replica_gateway_app(
                assembly.gateway,
                bearer_token_file=replica_listener.bearer_token_file,
                max_request_bytes=replica_listener.max_request_bytes,
                max_event_bytes=replica_listener.max_event_bytes,
                max_stream_bytes=replica_listener.max_stream_bytes,
                max_route_leases=replica_listener.max_route_leases,
                route_ttl_seconds=replica_listener.route_ttl_ms / 1000,
            )
            replica_gateway_server = UvicornDeploymentReplicaGatewayServer(
                replica_app,
                replica_listener.listener,
                log_level=log_level,
            )
        return run_deployment_process(
            assembly,
            manifest.health,
            health_server=health_server,
            inference_server=inference_server,
            replica_gateway_server=replica_gateway_server,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m orchestrate.deployment_bootstrap",
        description="run one owner-configured ENGINETAILOR Catalog deployment unit",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--inference-manifest",
        type=Path,
        help="credential-free OpenAI inference listener manifest",
    )
    parser.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug"),
        default="info",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_deployment_from_manifest(
            args.manifest,
            inference_manifest_path=args.inference_manifest,
            log_level=args.log_level,
        )
    except KeyboardInterrupt:
        return 130
    except (DeploymentControlError, OSError, ValueError) as exc:
        print(f"ENGINETAILOR deployment: FAIL — {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "DeploymentAssembly",
    "DeploymentHealthServer",
    "DeploymentProcessOperations",
    "UvicornDeploymentHealthServer",
    "UvicornDeploymentInferenceServer",
    "UvicornDeploymentReplicaGatewayServer",
    "assemble_deployment",
    "build_parser",
    "main",
    "read_deployment_bootstrap_manifest",
    "read_inference_listener_manifest",
    "read_oci_environment_file",
    "run_deployment_from_manifest",
    "run_deployment_process",
]


if __name__ == "__main__":
    raise SystemExit(main())
