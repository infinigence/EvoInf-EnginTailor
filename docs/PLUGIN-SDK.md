# ENGINETAILOR public plugin SDK

The public SDK is stable infrastructure. A target optimization task may produce
a target-specific plugin and its evidence, but it must not regenerate the SDK,
registries, conformance logic, Runtime Host, or service control plane.

Import extension contracts only from `enginetailor.plugin_sdk`. The SDK descriptor
currently identifies `enginetailor.plugin/1.3` and binds the compatible Runtime ABI.
An SDK version describes the extension API; the Runtime ABI describes whether
an immutable Engine Capsule can be loaded by a Host. They are related but are
not interchangeable version numbers.

## Supported extension boundaries

The SDK exports contracts and conformance helpers for:

- model-family construction (`ModelFamilyPlugin`);
- canonical model-plan compilation and decoding (`ModelPlanPlugin`);
- paged-decode execution (`PagedDecodeBackend`);
- structured-output compilation (`StructuredOutputCompiler` and constraint);
- authentication (`AuthAdapter`);
- admission failure semantics (`AuthAdapter` plus `RateLimitAdapter`);
- ordered request tracing (`TraceSink` and `RequestTraceEvent`);
- local or remote Catalog persistence (`CatalogStorage`);
- plan-bound external/scale-out execution (`EngineProviderPlugin`).

Model-plan, model-family, paged-decode, and structured-output plugins have
explicit registration functions. Register them once during process startup.
Do not register or replace plugins from a request path, and do not use a plugin
registry as a hidden target planner.

`ModelPlanPlugin` closes the portable-plan boundary for model families not
built into the shared Host. It supplies a deterministic compiler and strict
canonical JSON reader for its `arch`. Run `check_model_plan_plugin`, then call
`register_model_plan_plugin` before resolving a Capsule that carries that arch.
The reader must reconstruct the exact plan slice; unknown, unregistered, or
compile-only arch registrations fail closed. This lets a target package carry
only its model-plan codec and provider while the ExecutionPlan schema and Host
remain shared infrastructure.

An engine provider receives the already-hashed `ExecutionPlan`; it may realize
that plan through an external executor such as SGLang, but it cannot change the
provider, world size, tensor-parallel size, or collective backend. The Runtime
Host rejects an absent provider or a provider that does not explicitly support
the selected target cell before engine construction.

Provider qualification must also originate from a TASK whose compiled
`target.accelerator_count` equals the plan and registered intake. The campaign
control plane leases that physical accelerator set atomically and verification
reacquires the identical ordered set; a provider cannot turn a single-device
lease into an unrecorded TP process group.

`check_admission_plugin` drives the canonical Host-owned `AdmissionPipeline`;
an adapter must return the exact admitted grant and fail with the public
authentication, tenant-isolation, and rate-limit error classes. It does not let
the plugin replace the pipeline policy state machine. `check_trace_lifecycle_plugin`
requires identity-preserving, timestamp-monotonic, densely indexed output
events ending in terminal, error, or abandoned state. Runtime Host emits that
same public `RequestTraceEvent` contract to sinks; its smaller internal trace
buffer remains a compatibility/debug journal, not the plugin API.

## Conformance before registration

Run the matching `check_*_plugin` helper against an isolated fixture, call
`report.require()`, and retain the report with the plugin's qualification
evidence. Conformance failures are data: they do not register the plugin and
must not be converted into warnings or fallbacks.

`check_paged_decode_plugin` compares the backend result with a caller-supplied
oracle tensor. `check_structured_output_plugin` checks constraint shape,
terminal behavior, an invalid completion, and the reference JSON validator when
applicable. `check_catalog_storage_plugin` deliberately commits one empty
revision and tests stale-writer rejection, so it must run against a disposable,
isolated Catalog namespace.

Conformance proves the public interface for the supplied fixtures. Target
qualification remains authoritative for the complete `(model, hardware,
workload SLA)` cell and must additionally prove correctness, lifecycle cleanup,
and its declared `GenerationCapabilities`.

## Packaging and trust

A qualified plugin is packaged as part of the Capsule's verified dependency
closure or wheelhouse. Its version and bytes are therefore release inputs, not
ambient Host state. The signed supply-chain statement binds the complete
wheelhouse and Capsule descriptor before `LocalRuntimeHost` constructs the
engine.

External packages use `PluginPackageManifest` and
`SignedPluginPackageManifest`. The canonical manifest binds the complete
wheelhouse dependency lock, identifies one wheel from that lock as the plugin
distribution, binds its distribution/version, SDK version, Runtime ABI, and a
sorted set of `kind + public name + top-level module + attribute` entrypoints.
Sign and then exercise the installed package with:

```bash
python -m orchestrate.export_engine sign-plugin-package \
  dist/my-plugin.manifest.json \
  --key-id plugin-publisher-2026 \
  --private-key keys/plugin-private.pem \
  --output dist/my-plugin.signed.json

python -m orchestrate.export_engine discover-plugin-package \
  --statement dist/my-plugin.signed.json \
  --wheelhouse dist/wheelhouse \
  --trusted-key plugin-publisher-2026=keys/plugin-public.pem
```

`discover_plugin_package` does not enumerate Python entry-point metadata or
scan installed packages. It verifies the publisher key, SDK/ABI compatibility,
the exact locked wheelhouse, the installed distribution/version, every
installed executable-code path against the identified signed wheel, and the
declared bootstrap origin before importing it. Wheels containing startup
`.pth` files are rejected because they can execute before discovery establishes
trust. Discovery returns objects but never registers them. Run the matching
conformance helper and register explicitly during single-threaded process
startup. Discovery executes trusted package code and must never run in a
request path. The Capsule/OCI release statement remains the authority that the
locked dependencies were installed into the immutable runtime image; discovery
is an identity and admission boundary, not a Python sandbox.

The fail-closed rules are:

- unknown plugin names are rejected;
- unsigned, ABI-incompatible, dependency-drifted, byte-drifted, startup-hook,
  or ambient-origin packages are rejected;
- duplicate registrations from different implementations are rejected;
- malformed return types or identity/config drift are rejected;
- advanced generation options require an exact executable capability claim;
- target-specific acceleration may replace an implementation, never the
  reference oracle or qualification authority.
