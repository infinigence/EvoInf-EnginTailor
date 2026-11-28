from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import (
    CapsuleDescriptor,
    SignatureVerificationError,
    SignedSupplyChainStatement,
    SupplyChainError,
    SupplyChainProvenance,
    SupplyChainStatement,
    WheelhouseLock,
    sign_supply_chain_statement,
    verify_supply_chain_statement,
)
from enginetailor.artifacts.plugin_package import (
    PluginEntrypoint,
    PluginPackageManifest,
    sign_plugin_package_manifest,
)
from enginetailor.engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    ParallelExecutionPlan,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.plugin_sdk import PLUGIN_SDK_VERSION
from enginetailor.runtime import (
    CURRENT_RUNTIME_ABI,
    ENGINE_PROVIDER_API,
    CapsuleLoadSpec,
    DeploymentPolicy,
    RuntimeContractError,
)
from orchestrate.exporter.contract import ExportError
from orchestrate.exporter.supply_chain import (
    admit_signed_provider_capsule,
    load_ed25519_private_key,
    load_ed25519_public_key,
    publish_signed_supply_chain,
    read_signed_supply_chain,
    resolve_signed_provider_capsule,
)


def _descriptor() -> CapsuleDescriptor:
    digest = "a" * 64
    return CapsuleDescriptor(
        capsule_id=f"fixture/{digest}",
        bundle_id="bundle-fixture",
        manifest_sha256=digest,
        qualification_receipt_sha256="b" * 64,
        plan_hash="c" * 64,
        runtime_abi=CURRENT_RUNTIME_ABI,
        model="fixture",
        revision="d" * 64,
        hardware="SM100",
        workload="serve",
        precision="bf16",
        arch="llama",
        capacity=4,
        max_len=128,
    )


@dataclass(frozen=True)
class _LoadSpecProbe:
    execution_plan: object
    supply_chain: object | None = None
    wheelhouse_dir: str | None = None
    provider_package: object | None = None
    provider_wheelhouse_dir: str | None = None


def test_signed_provider_resolution_establishes_trust_before_target_import(
    tmp_path,
    monkeypatch,
) -> None:
    order: list[str] = []
    plan = object()
    provider = object()

    class Bootstrap:
        class ModelPlan:
            arch = "llama"

        model_plan = ModelPlan()
        engine_provider = provider

        def activate_model_plan(self):
            order.append("activate-codec")

    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain.verify_capsule_supply_chain",
        lambda *_args, **_kwargs: order.append("verify-capsule"),
    )

    def discover(*_args, **_kwargs):
        order.append("verify-discover-plugin")
        return (object(),)

    def resolve_bootstrap(_discovered):
        order.append("join-bootstrap")
        return Bootstrap()

    monkeypatch.setattr("enginetailor.plugin_sdk.discover_plugin_package", discover)
    monkeypatch.setattr(
        "enginetailor.plugin_sdk.resolve_engine_provider_bootstrap",
        resolve_bootstrap,
    )

    def resolve(*_args, **_kwargs):
        order.append("parse-full-plan")
        return _LoadSpecProbe(plan)

    monkeypatch.setattr("orchestrate.exporter.supply_chain.resolve_capsule", resolve)

    def require_support(actual_provider, actual_plan):
        assert actual_provider is provider
        assert actual_plan is plan
        order.append("check-provider-support")

    monkeypatch.setattr(
        "enginetailor.runtime.providers.require_engine_provider_support",
        require_support,
    )
    capsule_wheels = tmp_path / "capsule-wheels"
    plugin_wheels = tmp_path / "plugin-wheels"
    capsule_wheels.mkdir()
    plugin_wheels.mkdir()

    class DependencyLock:
        def verify(self, path):
            assert Path(path) == plugin_wheels.resolve()
            order.append("verify-plugin-wheelhouse")

    class Manifest:
        dependency_lock = DependencyLock()

    class EmbeddedPlugin:
        manifest = Manifest()

    embedded_plugin = EmbeddedPlugin()
    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain._read_embedded_provider_package",
        lambda *_args: order.append("read-embedded-plugin")
        or (embedded_plugin, plugin_wheels.resolve()),
    )
    load_spec, bootstrap = resolve_signed_provider_capsule(
        tmp_path / "capsule",
        model_dir=tmp_path / "model",
        signed=object(),
        wheelhouse=capsule_wheels,
        trust_store={},
        signed_plugin=embedded_plugin,
        plugin_wheelhouse=plugin_wheels,
        plugin_trust_store={},
    )
    assert bootstrap.engine_provider is provider
    assert load_spec.execution_plan is plan
    assert load_spec.wheelhouse_dir == str(capsule_wheels.resolve())
    assert order == [
        "verify-capsule",
        "read-embedded-plugin",
        "verify-plugin-wheelhouse",
        "verify-capsule",
        "verify-discover-plugin",
        "join-bootstrap",
        "parse-full-plan",
        "check-provider-support",
    ]


def test_signed_provider_resolution_rejects_statement_substitution_before_import(
    tmp_path,
    monkeypatch,
) -> None:
    embedded = object()
    supplied = object()
    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain.verify_capsule_supply_chain",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain._read_embedded_provider_package",
        lambda *_args: (embedded, tmp_path),
    )
    monkeypatch.setattr(
        "enginetailor.plugin_sdk.discover_plugin_package",
        lambda *_args, **_kwargs: pytest.fail(
            "substituted Provider statement reached target discovery"
        ),
    )
    wheelhouse = tmp_path / "capsule-wheelhouse"
    wheelhouse.mkdir()

    with pytest.raises(ExportError, match="differs from the verified Capsule"):
        resolve_signed_provider_capsule(
            tmp_path / "capsule",
            model_dir=tmp_path / "model",
            signed=object(),
            wheelhouse=wheelhouse,
            trust_store={},
            signed_plugin=supplied,
            plugin_trust_store={},
        )


def test_signed_provider_resolution_never_discovers_after_capsule_trust_failure(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain.verify_capsule_supply_chain",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ExportError("untrusted Capsule")
        ),
    )
    monkeypatch.setattr(
        "enginetailor.plugin_sdk.discover_plugin_package",
        lambda *_args, **_kwargs: pytest.fail(
            "target plugin discovery ran before Capsule trust"
        ),
    )
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    with pytest.raises(ExportError, match="untrusted Capsule"):
        resolve_signed_provider_capsule(
            tmp_path / "capsule",
            model_dir=tmp_path / "model",
            signed=object(),
            wheelhouse=wheelhouse,
            trust_store={},
            signed_plugin=object(),
            plugin_wheelhouse=wheelhouse,
            plugin_trust_store={},
        )


def test_signed_provider_admission_enters_host_before_provider_construction(
    tmp_path,
    monkeypatch,
) -> None:
    events: list[str] = []
    target = TargetSpec(
        model="fixture",
        revision="d" * 64,
        hardware="SM100",
        workload="serve",
        arch="llama",
        precision="bf16",
        device_kind="cuda",
        capacity=4,
        max_len=128,
        served_model_name="fixture",
    )
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_LLAMA_DECODE": "eager"}),
        parallel=ParallelExecutionPlan(provider="fixture-provider"),
    )
    descriptor = replace(_descriptor(), plan_hash=plan.plan_hash)
    unsigned_load_spec = CapsuleLoadSpec(descriptor, plan, "/models/fixture")

    class Engine:
        def close(self):
            events.append("close-engine")

    class Provider:
        name = "fixture-provider"
        api_version = ENGINE_PROVIDER_API

        def supports(self, actual_plan):
            events.append("host-support")
            return actual_plan is plan

        def create(self, actual_plan, model_dir):
            assert actual_plan is plan
            assert model_dir == "/models/fixture"
            events.append("create-provider")
            return Engine()

    provider = Provider()

    class Bootstrap:
        class ModelPlan:
            arch = "llama"

        model_plan = ModelPlan()
        engine_provider = provider

        def activate_model_plan(self):
            events.append("activate-codec")

    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain.verify_capsule_supply_chain",
        lambda *_args, **_kwargs: events.append("verify-capsule"),
    )
    monkeypatch.setattr(
        "enginetailor.plugin_sdk.discover_plugin_package",
        lambda *_args, **_kwargs: (
            events.append("verify-discover-plugin") or (object(),)
        ),
    )
    monkeypatch.setattr(
        "enginetailor.plugin_sdk.resolve_engine_provider_bootstrap",
        lambda _discovered: events.append("join-bootstrap") or Bootstrap(),
    )
    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain.resolve_capsule",
        lambda *_args, **_kwargs: events.append("parse-full-plan")
        or unsigned_load_spec,
    )
    monkeypatch.setattr(
        "enginetailor.runtime.providers.require_engine_provider_support",
        lambda actual_provider, actual_plan: events.append("resolver-support"),
    )

    capsule_wheelhouse = tmp_path / "capsule-wheelhouse"
    capsule_wheelhouse.mkdir()
    (capsule_wheelhouse / "runtime-1.0-py3-none-any.whl").write_bytes(b"wheel")
    capsule_lock = WheelhouseLock.from_directory(capsule_wheelhouse)
    capsule_key = Ed25519PrivateKey.generate()
    signed = sign_supply_chain_statement(
        SupplyChainStatement(
            descriptor=descriptor,
            wheelhouse=capsule_lock,
            oci_digest="sha256:" + "e" * 64,
            provenance=SupplyChainProvenance(
                package_index_url="https://packages.example/simple",
                base_image="registry.example/runtime@sha256:" + "f" * 64,
                image_reference="registry.example/fixture:release",
                platform="linux/amd64",
            ),
        ),
        key_id="capsule-root",
        private_key=capsule_key,
    )
    original_verify = verify_supply_chain_statement

    def host_verify(statement, trust_store):
        events.append("host-verify-capsule")
        return original_verify(statement, trust_store)

    monkeypatch.setattr(
        "enginetailor.artifacts.supply_chain.verify_supply_chain_statement",
        host_verify,
    )
    original_host_support = __import__(
        "enginetailor.runtime.host", fromlist=["require_engine_provider_support"]
    ).require_engine_provider_support

    def host_support(actual_provider, actual_plan):
        events.append("host-require-provider")
        return original_host_support(actual_provider, actual_plan)

    monkeypatch.setattr(
        "enginetailor.runtime.host.require_engine_provider_support",
        host_support,
    )

    plugin_wheelhouse = tmp_path / "plugin-wheelhouse"
    plugin_wheelhouse.mkdir()

    plugin_wheel = plugin_wheelhouse / "fixture_provider-1.0-py3-none-any.whl"
    plugin_wheel.write_bytes(b"provider-wheel")
    plugin_lock = WheelhouseLock.from_directory(plugin_wheelhouse)
    plugin_manifest = PluginPackageManifest(
        distribution="fixture-provider",
        version="1.0",
        sdk_version=PLUGIN_SDK_VERSION,
        runtime_abi=CURRENT_RUNTIME_ABI,
        dependency_lock=plugin_lock,
        wheel=plugin_lock.records[0],
        entrypoints=(
            PluginEntrypoint(
                "engine_provider",
                "fixture-provider",
                "fixture_provider",
                "ENGINE_PROVIDER",
            ),
            PluginEntrypoint(
                "model_plan",
                "llama",
                "fixture_provider",
                "MODEL_PLAN",
            ),
        ),
    )
    plugin_key = Ed25519PrivateKey.generate()
    embedded_plugin = sign_plugin_package_manifest(
        plugin_manifest,
        key_id="provider-root",
        private_key=plugin_key,
    )
    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain._read_embedded_provider_package",
        lambda *_args: events.append("read-embedded-plugin")
        or (embedded_plugin, plugin_wheelhouse.resolve()),
    )
    host, instance, bootstrap = admit_signed_provider_capsule(
        tmp_path / "capsule",
        model_dir="/models/fixture",
        signed=signed,
        wheelhouse=capsule_wheelhouse,
        trust_store={"capsule-root": capsule_key.public_key()},
        signed_plugin=embedded_plugin,
        plugin_wheelhouse=plugin_wheelhouse,
        plugin_trust_store={"provider-root": plugin_key.public_key()},
        policy=DeploymentPolicy(),
    )
    assert bootstrap.engine_provider is provider
    assert host.get(instance.identity.capsule_id) is instance
    assert host.unload(instance.identity.capsule_id)
    assert host.loaded_identities() == ()
    host.close()
    assert events == [
        "verify-capsule",
        "read-embedded-plugin",
        "verify-capsule",
        "verify-discover-plugin",
        "join-bootstrap",
        "parse-full-plan",
        "resolver-support",
        "host-verify-capsule",
        "verify-discover-plugin",
        "join-bootstrap",
        "host-require-provider",
        "host-support",
        "create-provider",
        "close-engine",
    ]


def test_signed_provider_admission_rechecks_capsule_before_provider_create(
    tmp_path,
    monkeypatch,
) -> None:
    target = TargetSpec(
        model="fixture",
        revision="d" * 64,
        hardware="SM100",
        workload="serve",
        arch="llama",
        precision="bf16",
        device_kind="cuda",
        capacity=4,
        max_len=128,
        served_model_name="fixture",
    )
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_LLAMA_DECODE": "eager"}),
        parallel=ParallelExecutionPlan(provider="fixture-provider"),
    )
    descriptor = replace(_descriptor(), plan_hash=plan.plan_hash)
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    wheel = wheelhouse / "runtime-1.0-py3-none-any.whl"
    wheel.write_bytes(b"trusted-wheel")
    lock = WheelhouseLock.from_directory(wheelhouse)
    key = Ed25519PrivateKey.generate()
    signed = sign_supply_chain_statement(
        SupplyChainStatement(
            descriptor=descriptor,
            wheelhouse=lock,
            oci_digest="sha256:" + "e" * 64,
            provenance=SupplyChainProvenance(
                package_index_url="https://packages.example/simple",
                base_image="registry.example/runtime@sha256:" + "f" * 64,
                image_reference="registry.example/fixture:release",
                platform="linux/amd64",
            ),
        ),
        key_id="capsule-root",
        private_key=key,
    )
    load_spec = CapsuleLoadSpec(
        descriptor,
        plan,
        "/models/fixture",
        supply_chain=signed,
        wheelhouse_dir=str(wheelhouse.resolve()),
    )
    calls: list[str] = []

    class Provider:
        name = "fixture-provider"
        api_version = ENGINE_PROVIDER_API

        def supports(self, _plan):
            calls.append("supports")
            return True

        def create(self, _plan, _model_dir):
            calls.append("create")
            return object()

    class Bootstrap:
        engine_provider = Provider()

    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain.resolve_signed_provider_capsule",
        lambda *_args, **_kwargs: (load_spec, Bootstrap()),
    )
    wheel.write_bytes(b"tampered-wheel")
    with pytest.raises(RuntimeContractError, match="supply-chain verification failed"):
        admit_signed_provider_capsule(
            tmp_path / "capsule",
            model_dir="/models/fixture",
            signed=signed,
            wheelhouse=wheelhouse,
            trust_store={"capsule-root": key.public_key()},
            signed_plugin=object(),
            plugin_wheelhouse=wheelhouse,
            plugin_trust_store={},
            policy=DeploymentPolicy(),
        )
    assert calls == []


def test_wheelhouse_lock_is_sorted_reproducible_and_fail_closed(tmp_path) -> None:
    root = (tmp_path / "wheelhouse").resolve()
    root.mkdir()
    (root / "zeta-1.0-py3-none-any.whl").write_bytes(b"zeta-wheel")
    (root / "alpha-1.0-py3-none-any.whl").write_bytes(b"alpha-wheel")

    lock = WheelhouseLock.from_directory(root)
    assert [record.filename for record in lock.records] == [
        "alpha-1.0-py3-none-any.whl",
        "zeta-1.0-py3-none-any.whl",
    ]
    assert WheelhouseLock.from_dict(lock.to_dict()) == lock
    lock.verify(root)

    (root / "alpha-1.0-py3-none-any.whl").write_bytes(b"tampered")
    with pytest.raises(SupplyChainError, match="differs"):
        lock.verify(root)
    (root / "README").write_text("not part of a sealed wheelhouse")
    with pytest.raises(SupplyChainError, match="regular .whl"):
        WheelhouseLock.from_directory(root)


def test_signed_supply_chain_statement_binds_capsule_wheels_and_oci(tmp_path) -> None:
    root = (tmp_path / "wheelhouse").resolve()
    root.mkdir()
    (root / "fixture-1.0-py3-none-any.whl").write_bytes(b"wheel")
    statement = SupplyChainStatement(
        _descriptor(),
        WheelhouseLock.from_directory(root),
        "sha256:" + "e" * 64,
    )
    private_key = Ed25519PrivateKey.generate()
    signed = sign_supply_chain_statement(
        statement,
        key_id="release-2026",
        private_key=private_key,
    )

    encoded = signed.to_json_bytes()
    assert encoded.endswith(b"\n")
    decoded = SignedSupplyChainStatement.from_json_bytes(encoded)
    assert (
        verify_supply_chain_statement(
            decoded, {"release-2026": private_key.public_key()}
        )
        == statement
    )

    with pytest.raises(SignatureVerificationError, match="not trusted"):
        verify_supply_chain_statement(decoded, {})
    tampered = SignedSupplyChainStatement(
        replace(statement, oci_digest="sha256:" + "f" * 64),
        signed.key_id,
        signed.signature,
    )
    with pytest.raises(SignatureVerificationError, match="invalid"):
        verify_supply_chain_statement(
            tampered, {"release-2026": private_key.public_key()}
        )


def test_supply_chain_wire_contract_rejects_noncanonical_or_invalid_values(
    tmp_path,
) -> None:
    root = (tmp_path / "wheelhouse").resolve()
    root.mkdir()
    (root / "fixture.whl").write_bytes(b"wheel")
    statement = SupplyChainStatement(
        _descriptor(), WheelhouseLock.from_directory(root), "sha256:" + "e" * 64
    )
    private_key = Ed25519PrivateKey.generate()
    signed = sign_supply_chain_statement(
        statement, key_id="release", private_key=private_key
    )
    noncanonical = json.dumps(signed.to_dict()).encode()
    with pytest.raises(SupplyChainError, match="not canonical"):
        SignedSupplyChainStatement.from_json_bytes(noncanonical)
    with pytest.raises(SupplyChainError, match="oci_digest"):
        SupplyChainStatement(_descriptor(), WheelhouseLock(()), "latest")
    with pytest.raises(TypeError, match="must be bytes"):
        SignedSupplyChainStatement.from_json_bytes("{}")


def test_release_key_loading_and_atomic_statement_publication(tmp_path) -> None:
    wheelhouse = (tmp_path / "wheelhouse").resolve()
    wheelhouse.mkdir()
    (wheelhouse / "fixture.whl").write_bytes(b"wheel")
    private_key = Ed25519PrivateKey.generate()
    private_path = tmp_path / "release-private.pem"
    public_path = tmp_path / "release-public.pem"
    private_path.write_bytes(
        private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    public_path.write_bytes(
        private_key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    loaded_private = load_ed25519_private_key(private_path)
    loaded_public = load_ed25519_public_key(public_path)
    statement = SupplyChainStatement(
        _descriptor(),
        WheelhouseLock.from_directory(wheelhouse),
        "sha256:" + "e" * 64,
    )
    signed = sign_supply_chain_statement(
        statement,
        key_id="release",
        private_key=loaded_private,
    )
    output = publish_signed_supply_chain(signed, tmp_path / "statement.json")
    assert read_signed_supply_chain(output) == signed
    assert verify_supply_chain_statement(signed, {"release": loaded_public}) == statement
    with pytest.raises(FileExistsError):
        publish_signed_supply_chain(signed, output)


def test_v2_supply_chain_statement_binds_build_and_index_provenance(tmp_path) -> None:
    wheelhouse = (tmp_path / "wheelhouse-v2").resolve()
    wheelhouse.mkdir()
    (wheelhouse / "fixture.whl").write_bytes(b"wheel")
    provenance = SupplyChainProvenance(
        package_index_url="https://packages.example/simple",
        base_image="registry.example/cuda@sha256:" + "a" * 64,
        image_reference="registry.example/enginetailor/fixture:release",
        platform="linux/amd64",
    )
    statement = SupplyChainStatement(
        _descriptor(),
        WheelhouseLock.from_directory(wheelhouse),
        "sha256:" + "e" * 64,
        provenance,
    )
    assert statement.to_dict()["schema_version"] == 2
    assert SupplyChainStatement.from_dict(statement.to_dict()) == statement
    with pytest.raises(SupplyChainError, match="credential-free HTTPS"):
        replace(provenance, package_index_url="https://user:pass@example.com/simple")
    with pytest.raises(SupplyChainError, match="pinned by digest"):
        replace(provenance, base_image="registry.example/cuda:latest")


def test_unsigned_capsule_contract_import_does_not_load_cryptography() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = """
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'cryptography' or name.startswith('cryptography.'):
        raise RuntimeError('cryptography import is forbidden')
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from enginetailor.artifacts.capsule import CapsuleDescriptor
print(CapsuleDescriptor.__name__)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CapsuleDescriptor"
