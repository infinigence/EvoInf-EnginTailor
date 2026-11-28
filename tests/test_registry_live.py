"""Opt-in live gate for authenticated Capsule publication to an OCI Registry."""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import (
    CapsuleCatalogEntry,
    CapsuleStatus,
    CatalogRoute,
    CatalogSnapshot,
)
from enginetailor.control_plane import (
    CapsuleModelDirectory,
    DeploymentBootstrapManifest,
    DeploymentHealthConfig,
    DeploymentPolicyAuthority,
    DeploymentPolicySnapshot,
    DeploymentServiceConfig,
    OciBootstrapConfig,
    RemoteAuthorityConfig,
    TrustedKeyFile,
)
from enginetailor.runtime import DeploymentPolicy
from orchestrate.deployment_bootstrap import assemble_deployment
from orchestrate.exporter.artifact_materializer import (
    DockerOciArtifactTransport,
    SignedOciArtifactMaterializer,
)
from orchestrate.exporter.capsule import seal_bundle
from orchestrate.exporter.contract import ExportError
from orchestrate.exporter.supply_chain import (
    build_push_and_sign_capsule_release,
    verify_capsule_supply_chain,
)
from tests.test_export_v2_bundle import _make_v2_bundle

pytestmark = pytest.mark.skipif(
    os.environ.get("ENGINETAILOR_RUN_REGISTRY_LIVE") != "1",
    reason="set ENGINETAILOR_RUN_REGISTRY_LIVE=1 for the Docker Registry gate",
)

_FIXTURE_DISTRIBUTIONS = (
    "fastapi",
    "safetensors",
    "tokenizers",
    "torch",
    "uvicorn",
)


def _run(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        timeout=timeout,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"command failed ({completed.returncode}): {command!r}\n"
            f"{completed.stdout[-4000:]}"
        )
    return completed


def _fixture_wheel(path: Path, distribution: str) -> None:
    package = distribution.replace("-", "_")
    dist_info = f"{package}-1.0.dist-info"
    records = (
        f"{package}/__init__.py,,\n"
        f"{dist_info}/METADATA,,\n"
        f"{dist_info}/WHEEL,,\n"
        f"{dist_info}/RECORD,,\n"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{package}/__init__.py", '__version__ = "1.0"\n')
        archive.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 1.0\n",
        )
        archive.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\n"
            "Generator: enginetailor-registry-live-gate\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n",
        )
        archive.writestr(f"{dist_info}/RECORD", records)


def _registry_password_hash(
    docker: str,
    username: str,
    password: str,
    env: dict[str, str],
) -> str:
    completed = subprocess.run(
        [
            docker,
            "run",
            "--rm",
            "--interactive",
            "--entrypoint",
            "htpasswd",
            "httpd:2-alpine",
            "-niB",
            username,
        ],
        input=password + "\n",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        timeout=180,
    )
    if completed.returncode != 0:
        raise AssertionError("cannot generate Registry bcrypt credential")
    credential = next(
        (
            line
            for line in reversed(completed.stdout.splitlines())
            if line.startswith(username + ":")
        ),
        "",
    )
    identity, separator, password_hash = credential.partition(":")
    if not separator or identity != username or not password_hash.startswith("$2"):
        raise AssertionError("htpasswd did not emit one bcrypt credential")
    return password_hash


def _registry_status(
    registry: str,
    certificate: Path,
    *,
    authorization: str | None = None,
) -> int:
    request = urllib.request.Request(f"https://{registry}/v2/")
    if authorization is not None:
        request.add_header("Authorization", authorization)
    context = ssl.create_default_context(cafile=certificate)
    try:
        with urllib.request.urlopen(request, context=context, timeout=2) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def _qualify_bootstrap_against_registry(
    tmp_path: Path,
    *,
    signed,
    model_dir: Path,
    docker_wrapper: Path,
    docker_environment: dict[str, str],
    public_key,
) -> None:
    descriptor = signed.statement.descriptor
    provenance = signed.statement.provenance
    assert provenance is not None
    entry = CapsuleCatalogEntry(
        descriptor=descriptor,
        status=CapsuleStatus.PRODUCTION,
        uri=f"oci://{provenance.image_reference}@{signed.statement.oci_digest}",
    )
    snapshot = CatalogSnapshot(
        1,
        (entry,),
        (CatalogRoute("registry-fixture", descriptor.capsule_id),),
    )

    class CatalogTransport:
        def request(self, _method, url, _headers, _body, _timeout):
            observed = (
                CatalogSnapshot(0, (), ())
                if url.endswith("/v1/catalog/revisions/0")
                else snapshot
            )
            return 200, observed.to_json_bytes()

    release_calls = []

    class ReleaseTransport:
        def request(self, *_args):
            release_calls.append(True)
            return 200, signed.to_json_bytes()

    token = "registry-deployment-token-0123456789abcdef"
    catalog_token = tmp_path / "deployment-catalog.token"
    release_token = tmp_path / "deployment-release.token"
    policy_token = tmp_path / "deployment-policy.token"
    for path in (catalog_token, release_token, policy_token):
        path.write_text(token + "\n", encoding="utf-8")
        path.chmod(0o600)
    public_key_path = tmp_path / "deployment-capsule-root.pem"
    public_key_path.write_bytes(
        public_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    environment_path = tmp_path / "deployment-oci-environment.json"
    environment_path.write_bytes(
        (
            json.dumps(
                docker_environment,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
    )
    environment_path.chmod(0o600)
    invocation_log = tmp_path / "deployment-docker-invocations.jsonl"
    logged_wrapper = tmp_path / "deployment-docker-wrapper"
    logged_wrapper.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        f"log = pathlib.Path({str(invocation_log)!r})\n"
        "with log.open('a') as handle:\n"
        "    handle.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"target = {str(docker_wrapper)!r}\n"
        "os.execv(target, [target, *sys.argv[1:]])\n"
    )
    logged_wrapper.chmod(0o700)
    cache_root = tmp_path / "deployment-artifact-cache"
    engine_events = []
    original_policy = DeploymentPolicy(max_queue_size=8)
    replacement_policy = DeploymentPolicy(max_queue_size=19)
    policy_authority = DeploymentPolicyAuthority()
    policy_authority.transaction(catalog_revision=1).bind(
        "registry-fixture", original_policy
    ).commit()

    class PolicyTransport:
        def request(self, method, url, headers, _body, _timeout):
            assert method == "GET"
            assert headers["Authorization"] == f"Bearer {token}"
            observed = (
                DeploymentPolicySnapshot(0, 0, ())
                if url.endswith("/v1/deployment-policies/revisions/0")
                else policy_authority.snapshot()
            )
            return 200, observed.to_json_bytes()

    class Engine:
        policy = None

        def configure_deployment(self, policy):
            self.policy = policy

        def close(self):
            engine_events.append(("close", self.policy))

    def engine_factory(_plan, _model_dir):
        engine_events.append(("create", None))
        return Engine()

    manifest = DeploymentBootstrapManifest(
        catalog=RemoteAuthorityConfig(
            "http://127.0.0.1:18081",
            catalog_token.resolve(),
            allow_insecure=True,
        ),
        release_index=RemoteAuthorityConfig(
            "http://127.0.0.1:18082",
            release_token.resolve(),
            allow_insecure=True,
        ),
        policy_authority=RemoteAuthorityConfig(
            "http://127.0.0.1:18083",
            policy_token.resolve(),
            allow_insecure=True,
        ),
        capsule_trust_keys=(TrustedKeyFile(signed.key_id, public_key_path.resolve()),),
        provider_plugin_trust_keys=(),
        oci=OciBootstrapConfig(
            cache_root=cache_root.resolve(),
            docker_executable=logged_wrapper.resolve(),
            environment_file=environment_path.resolve(),
            model_directories=(
                CapsuleModelDirectory(descriptor.capsule_id, model_dir.resolve()),
            ),
        ),
        policies=(),
        service=DeploymentServiceConfig(),
        health=DeploymentHealthConfig(),
    )

    first_transport_count = None
    for restart in range(2):
        before = len(engine_events)
        assembly = assemble_deployment(
            manifest,
            catalog_transport=CatalogTransport(),
            release_transport=ReleaseTransport(),
            policy_transport=PolicyTransport(),
            engine_factory=engine_factory,
        )
        assert len(engine_events) == before
        first = assembly.supervisor.step()
        assert first.applied
        if restart == 0:
            first_transport_count = len(invocation_log.read_text().splitlines())
            assert first_transport_count >= 2
            policy_authority.transaction(catalog_revision=1).bind(
                "registry-fixture", replacement_policy
            ).commit()
            rebound = assembly.supervisor.step()
            assert rebound.applied
            assert rebound.observed_policy_revision == 2
            assert len(invocation_log.read_text().splitlines()) == (
                first_transport_count
            )
            assert len(assembly.host.loaded_generations()) == 1
        assembly.service.shutdown()
        expected = 4 if restart == 0 else 2
        assert len(engine_events[before:]) == expected
        invocations = invocation_log.read_text().splitlines()
        if restart != 0:
            assert len(invocations) == first_transport_count
    assert len(release_calls) == 3


def _wait_for_registry(registry: str, certificate: Path) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if _registry_status(registry, certificate) == 401:
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.2)
    raise AssertionError("authenticated Registry did not become ready")


def _base_image_digest(docker: str, env: dict[str, str]) -> str:
    reference = os.environ.get(
        "ENGINETAILOR_REGISTRY_GATE_BASE_IMAGE",
        "docker.io/library/python:3.11-slim",
    )
    completed = _run(
        [
            docker,
            "buildx",
            "imagetools",
            "inspect",
            reference,
            "--format",
            "{{json .Manifest.Digest}}",
        ],
        env=env,
    )
    digest = json.loads(completed.stdout.strip())
    assert isinstance(digest, str) and digest.startswith("sha256:")
    return f"{reference}@{digest}"


def test_authenticated_registry_retry_and_post_push_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = shutil.which("docker")
    openssl = shutil.which("openssl")
    if docker is None or openssl is None:
        pytest.skip("docker and openssl are required")

    suffix = uuid.uuid4().hex[:12]
    registry_container = f"enginetailor-registry-live-{suffix}"
    builder_name = f"enginetailor-registry-live-{suffix}"
    network_name = f"enginetailor-registry-live-{suffix}"
    docker_config = tmp_path / "docker-config"
    auth = tmp_path / "auth"
    tls = tmp_path / "tls"
    for directory in (docker_config, auth, tls):
        directory.mkdir()

    username = "enginetailor-live-gate"
    password = uuid.uuid4().hex
    isolated_env = os.environ.copy()
    isolated_env["DOCKER_CONFIG"] = str(docker_config)
    password_hash = _registry_password_hash(
        docker,
        username,
        password,
        isolated_env,
    )
    (auth / "htpasswd").write_text(f"{username}:{password_hash}\n")

    registry_started = False
    builder_started = False
    network_started = False
    try:
        _run([docker, "pull", "registry:3"], env=isolated_env)
        _run([docker, "network", "create", network_name], env=isolated_env)
        network_started = True
        gateway = _run(
            [
                docker,
                "network",
                "inspect",
                network_name,
                "--format",
                "{{(index .IPAM.Config 0).Gateway}}",
            ],
            env=isolated_env,
        ).stdout.strip()
        assert gateway and ":" not in gateway
        _run(
            [
                openssl,
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                f"subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{gateway}",
                "-keyout",
                str(tls / "domain.key"),
                "-out",
                str(tls / "domain.crt"),
            ]
        )
        _run(
            [
                docker,
                "run",
                "--detach",
                "--name",
                registry_container,
                "--network",
                network_name,
                "--publish",
                f"{gateway}::5000",
                "--volume",
                f"{auth}:/auth:ro",
                "--volume",
                f"{tls}:/certs:ro",
                "--env",
                "REGISTRY_AUTH=htpasswd",
                "--env",
                "REGISTRY_AUTH_HTPASSWD_REALM=ENGINETAILOR live gate",
                "--env",
                "REGISTRY_AUTH_HTPASSWD_PATH=/auth/htpasswd",
                "--env",
                "REGISTRY_HTTP_TLS_CERTIFICATE=/certs/domain.crt",
                "--env",
                "REGISTRY_HTTP_TLS_KEY=/certs/domain.key",
                "registry:3",
            ],
            env=isolated_env,
        )
        registry_started = True
        port_output = _run(
            [docker, "port", registry_container, "5000/tcp"],
            env=isolated_env,
        ).stdout.strip()
        host, separator, port = port_output.rpartition(":")
        assert separator and host == gateway and port.isdigit()
        registry = f"{gateway}:{port}"
        _wait_for_registry(registry, tls / "domain.crt")

        authorization = (
            "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()
        )
        assert _registry_status(registry, tls / "domain.crt") == 401
        assert (
            _registry_status(
                registry,
                tls / "domain.crt",
                authorization=authorization,
            )
            == 200
        )

        buildkit_config = tmp_path / "buildkitd.toml"
        buildkit_config.write_text(
            f'[registry."{registry}"]\n  ca = ["{tls / "domain.crt"}"]\n'
        )
        _run(
            [
                docker,
                "buildx",
                "create",
                "--name",
                builder_name,
                "--driver",
                "docker-container",
                "--driver-opt",
                f"network={network_name}",
                "--buildkitd-config",
                str(buildkit_config),
                "--bootstrap",
            ],
            env=isolated_env,
        )
        builder_started = True
        isolated_env["BUILDX_BUILDER"] = builder_name
        monkeypatch.setenv("DOCKER_CONFIG", str(docker_config))
        monkeypatch.setenv("BUILDX_BUILDER", builder_name)

        base_image = _base_image_digest(docker, isolated_env)
        export_root = tmp_path / "export"
        export_root.mkdir()
        bundle, _plan = _make_v2_bundle(export_root)
        capsule = seal_bundle(bundle, tmp_path / "capsule")
        wheelhouse = (tmp_path / "wheelhouse").resolve()
        wheelhouse.mkdir()
        for distribution in _FIXTURE_DISTRIBUTIONS:
            _fixture_wheel(
                wheelhouse / f"{distribution}-1.0-py3-none-any.whl",
                distribution,
            )

        private_key = Ed25519PrivateKey.generate()
        unauthenticated_output = tmp_path / "unauthenticated.json"
        with pytest.raises(ExportError, match="OCI build/push failed") as denied:
            build_push_and_sign_capsule_release(
                capsule,
                wheelhouse=wheelhouse,
                package_index_url="https://pypi.org/simple",
                base_image=base_image,
                image_reference=f"{registry}/enginetailor/transport-fixture:unauthenticated",
                platform="linux/amd64",
                builder_executable=docker,
                key_id="enginetailor-live-gate",
                private_key=private_key,
                output=unauthenticated_output,
            )
        assert any(
            marker in str(denied.value).lower()
            for marker in ("unauthorized", "authentication required", "401")
        ), str(denied.value)
        assert not unauthenticated_output.exists()

        (docker_config / "config.json").write_text(
            json.dumps(
                {
                    "auths": {
                        registry: {
                            "auth": base64.b64encode(
                                f"{username}:{password}".encode()
                            ).decode()
                        }
                    }
                }
            )
        )
        retry_marker = tmp_path / "transport-interrupted"
        with socket.socket() as unavailable_endpoint:
            unavailable_endpoint.bind(("127.0.0.1", 0))
            unavailable_port = unavailable_endpoint.getsockname()[1]
        inspection_marker = tmp_path / "registry-digest-inspected"
        wrapper = tmp_path / "docker-with-one-outage"
        wrapper.write_text(
            "#!/usr/bin/env python3\n"
            "import base64, json, os, pathlib, socket, ssl, sys, urllib.request\n"
            f"docker = {docker!r}\n"
            f"marker = pathlib.Path({str(retry_marker)!r})\n"
            f"inspection_marker = pathlib.Path({str(inspection_marker)!r})\n"
            f"docker_config = pathlib.Path({str(docker_config)!r})\n"
            f"certificate = {str(tls / 'domain.crt')!r}\n"
            f"registry = {registry!r}\n"
            f"host = '127.0.0.1'; unavailable_port = {unavailable_port!r}\n"
            "args = sys.argv[1:]\n"
            "if args[:2] == ['buildx', 'build'] and not marker.exists():\n"
            "    try:\n"
            "        socket.create_connection((host, unavailable_port), timeout=1)\n"
            "    except OSError:\n"
            "        marker.write_text('confirmed endpoint outage\\n')\n"
            "    else:\n"
            "        raise SystemExit('fault endpoint unexpectedly accepted traffic')\n"
            "    print('confirmed registry transport interruption')\n"
            "    raise SystemExit(75)\n"
            "if args[:3] == ['buildx', 'imagetools', 'inspect']:\n"
            "    image = args[3]\n"
            "    authority, remainder = image.split('/', 1)\n"
            "    if authority != registry:\n"
            "        raise SystemExit('unexpected Registry authority')\n"
            "    tagged, digest = remainder.rsplit('@', 1)\n"
            "    repository = tagged.rsplit(':', 1)[0]\n"
            "    config = json.loads((docker_config / 'config.json').read_text())\n"
            "    encoded = config['auths'][registry]['auth']\n"
            "    request = urllib.request.Request(\n"
            "        f'https://{registry}/v2/{repository}/manifests/{digest}',\n"
            "        method='HEAD',\n"
            "        headers={\n"
            "            'Authorization': 'Basic ' + encoded,\n"
            "            'Accept': 'application/vnd.oci.image.index.v1+json',\n"
            "        },\n"
            "    )\n"
            "    context = ssl.create_default_context(cafile=certificate)\n"
            "    with urllib.request.urlopen(request, context=context, timeout=10) as response:\n"
            "        observed = response.headers['Docker-Content-Digest']\n"
            "    inspection_marker.write_text(observed + '\\n')\n"
            "    print(json.dumps(observed))\n"
            "    raise SystemExit(0)\n"
            "os.execv(docker, [docker, *args])\n"
        )
        wrapper.chmod(0o755)

        output = tmp_path / "release.supply-chain.json"
        output_path, signed = build_push_and_sign_capsule_release(
            capsule,
            wheelhouse=wheelhouse,
            package_index_url="https://pypi.org/simple",
            base_image=base_image,
            image_reference=f"{registry}/enginetailor/transport-fixture:release",
            platform="linux/amd64",
            builder_executable=wrapper,
            key_id="enginetailor-live-gate",
            private_key=private_key,
            output=output,
            max_push_attempts=2,
        )
        assert retry_marker.is_file()
        assert inspection_marker.read_text().strip() == signed.statement.oci_digest
        assert output_path == output
        assert signed.statement.oci_digest.startswith("sha256:")
        verified = verify_capsule_supply_chain(
            capsule,
            signed=signed,
            wheelhouse=wheelhouse,
            trust_store={"enginetailor-live-gate": private_key.public_key()},
        )
        assert verified.oci_digest == signed.statement.oci_digest

        materializer = SignedOciArtifactMaterializer(
            cache_root=tmp_path / "artifact-cache",
            transport=DockerOciArtifactTransport(
                wrapper,
                environment=isolated_env,
            ),
            trust_store={"enginetailor-live-gate": private_key.public_key()},
        )
        cached = materializer.materialize(signed)
        assert materializer.materialize(signed) == cached
        verify_capsule_supply_chain(
            cached.capsule,
            signed=signed,
            wheelhouse=cached.wheelhouse,
            trust_store={"enginetailor-live-gate": private_key.public_key()},
        )
        cached_wheel = next(cached.wheelhouse.glob("*.whl"))
        cached_wheel.write_bytes(cached_wheel.read_bytes() + b"tamper")
        with pytest.raises(ExportError, match="supply-chain verification failed"):
            materializer.materialize(signed)
        assert materializer.prune(retain_digests=set(), max_remove=1) == (
            signed.statement.oci_digest,
        )
        restored = materializer.materialize(signed)
        verify_capsule_supply_chain(
            restored.capsule,
            signed=signed,
            wheelhouse=restored.wheelhouse,
            trust_store={"enginetailor-live-gate": private_key.public_key()},
        )
        deployment_model = tmp_path / "deployment-model"
        deployment_model.mkdir()
        _qualify_bootstrap_against_registry(
            tmp_path,
            signed=signed,
            model_dir=deployment_model,
            docker_wrapper=wrapper,
            docker_environment=isolated_env,
            public_key=private_key.public_key(),
        )
    finally:
        if builder_started:
            removed_builder = subprocess.run(
                [docker, "buildx", "rm", "--force", builder_name],
                env=isolated_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                timeout=60,
            )
            assert removed_builder.returncode == 0, removed_builder.stdout[-2000:]
        if registry_started:
            removed_registry = subprocess.run(
                [docker, "rm", "--force", "--volumes", registry_container],
                env=isolated_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                timeout=60,
            )
            assert removed_registry.returncode == 0, removed_registry.stdout[-2000:]
        if network_started:
            removed_network = subprocess.run(
                [docker, "network", "rm", network_name],
                env=isolated_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                timeout=60,
            )
            assert removed_network.returncode == 0, removed_network.stdout[-2000:]

    if builder_started:
        assert (
            subprocess.run(
                [docker, "buildx", "inspect", builder_name],
                env=isolated_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            != 0
        )
    if registry_started:
        names = subprocess.run(
            [docker, "ps", "--all", "--format", "{{.Names}}"],
            env=isolated_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        assert names.returncode == 0
        assert registry_container not in names.stdout.splitlines()
    if network_started:
        assert (
            subprocess.run(
                [docker, "network", "inspect", network_name],
                env=isolated_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            != 0
        )
