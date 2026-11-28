"""Build one verified, target-specific enginetailor deployment bundle.

The exporter is deliberately separate from the optimization manager.  It does
not select a model path or recommend a backend; it compiles an owner-selected
target and a release qualification receipt into an immutable directory.
"""

from importlib import import_module

_EXPORT_MODULES = {
    "DockerOciArtifactTransport": ".artifact_materializer",
    "ExportError": ".contract",
    "LocalSignedArtifactResolver": ".artifact_resolver",
    "LocalSignedCapsuleArtifact": ".artifact_resolver",
    "MaterializedOciArtifact": ".artifact_materializer",
    "OciArtifactTransport": ".artifact_materializer",
    "OciSignedArtifactResolver": ".artifact_resolver",
    "ProviderPluginReleaseRequest": ".release_request",
    "admit_signed_provider_capsule": ".supply_chain",
    "build_and_push_capsule_oci": ".supply_chain",
    "build_push_and_sign_capsule_release": ".supply_chain",
    "materialize_capsule_wheelhouse": ".supply_chain",
    "fulfill_provider_plugin_release_request": ".release_request",
    "load_provider_plugin_release_request": ".release_request",
    "publish_signed_plugin_package": ".supply_chain",
    "publish_signed_supply_chain": ".supply_chain",
    "resolve_capsule": ".capsule",
    "resolve_signed_capsule": ".supply_chain",
    "resolve_signed_provider_capsule": ".supply_chain",
    "seal_bundle": ".capsule",
    "sign_plugin_package": ".supply_chain",
    "sign_capsule_supply_chain": ".supply_chain",
    "SignedOciArtifactMaterializer": ".artifact_materializer",
    "verify_capsule": ".capsule",
    "verify_capsule_supply_chain": ".supply_chain",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _EXPORT_MODULES)

__all__ = [
    "DockerOciArtifactTransport",
    "ExportError",
    "LocalSignedArtifactResolver",
    "LocalSignedCapsuleArtifact",
    "MaterializedOciArtifact",
    "OciArtifactTransport",
    "OciSignedArtifactResolver",
    "ProviderPluginReleaseRequest",
    "SignedOciArtifactMaterializer",
    "admit_signed_provider_capsule",
    "build_and_push_capsule_oci",
    "build_push_and_sign_capsule_release",
    "fulfill_provider_plugin_release_request",
    "load_provider_plugin_release_request",
    "materialize_capsule_wheelhouse",
    "publish_signed_plugin_package",
    "publish_signed_supply_chain",
    "resolve_capsule",
    "resolve_signed_capsule",
    "resolve_signed_provider_capsule",
    "seal_bundle",
    "sign_capsule_supply_chain",
    "sign_plugin_package",
    "verify_capsule",
    "verify_capsule_supply_chain",
]
