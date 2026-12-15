# EngineTailor inference-engine platform north star

**Scope:** this roadmap governs shared serving and deployment infrastructure.
The repository's [target engine architecture](ARCHITECTURE.md) governs how
each model/workload implementation is organized. A standalone target need not
load the Host, Catalog or service control plane; a serving target reuses their
existing lifecycle and state contracts rather than generating private copies.
The roadmap's milestone claims concern those facilities, not certification
that every package under `enginetailor/models/` is a standalone qualified engine.

> Status: ACTIVE. This is the durable architecture goal for evolving EngineTailor from
> an engine-generation substrate into an open inference-engine platform. The
> machine-readable progress ledger is
> [`enginetailor-engine-platform-progress.json` (archived)](ARCHIVE.md).

## Locked objective

ENGINETAILOR will become an **Engine Foundry + stable Runtime Host + immutable Engine
Capsules + service/artifact control plane**.

The platform may become broad and operationally complete. Every generated
target engine must remain narrow: it contains only the model path, selected
kernels/assets, immutable execution decisions, and evidence required by one
qualified `(model revision, hardware, precision, workload/SLA)` target.

This objective extends, rather than replaces, the existing compilation path:

```text
TargetSpec -> CapabilitySnapshot -> ExecutionPlan -> Engine Capsule
                                                        |
                                                        v
                                              stable Runtime Host
                                                        |
                                                        v
                                           service/deployment control
```

## Non-negotiable boundary

| Public platform infrastructure | Generated or selected per target |
|---|---|
| Runtime ABI and host lifecycle | canonical `ExecutionPlan` |
| request lifecycle, cancellation, drain, and backpressure | model-family binding |
| scheduler framework and admission machinery | kernel/backend selections |
| paged KV pool, block tables, prefix index, eviction | target-specific kernel or AOT assets |
| protocol adapters, metrics, tracing, routing, and rollout | graph buckets and target performance policy |
| Capsule format, verification, catalog, and compatibility | qualification receipt and immutable Capsule |

A target-optimization task may select parameters or implement a target-specific
plugin. It must not generate a private HTTP server, scheduler, allocator,
metrics system, artifact format, or request lifecycle.

Changing public infrastructure is a separate infrastructure-evolution task. It
requires cross-model conformance and compatibility validation; a speedup on one
target alone does not authorize promotion into the shared platform.

## Architecture

### 1. Engine Foundry

The existing Agent campaign, oracle, gates, benchmark method, experience
retrieval, target compiler, and exporter remain the production mechanism. The
Foundry produces verified decisions; it never enters the online token loop.

### 2. Engine Capsule

An Engine Capsule is the immutable deployment unit. Its stable identity is
derived from the target identity and qualified plan, not from a campaign or
task branch name. A Capsule contains:

- canonical target and execution plan;
- Runtime ABI requirement and selected model-family plugin identity;
- selected runtime source, kernels, JIT/AOT/native assets, and dependency lock;
- a compiler-specialization manifest binding every reached tensor ABI
  (`dtype`, rank/shape class, layout/stride, alignment, index width), compile-time
  constant and flag to the retained source, IR chain, final binary, compiler
  identity, and resource usage;
- external weight contract;
- qualification receipt, gate evidence, and machine-checked performance
  envelope;
- complete file inventory, hashes, provenance, and rollback relationship.

`runs/`, `recipes/`, rejected implementations, Manager state, and search
history never ship in the Capsule.

Source identity alone is insufficient. If an ABI field changes generated code,
it is Capsule identity even when high-level outputs still look valid. The Host
must verify the specialization manifest before loading and must not silently
recompile a missing binary from ambient caches. Foundry tasks may produce the
target-specific values and assets, but the manifest schema, verifier, cache
isolation, compatibility decision, and load failure behavior are shared
infrastructure built once.

### 3. Stable Runtime Host

The Runtime Host loads a compatible Capsule and owns mutable serving state:

```text
RuntimeHost
  -> EngineInstance lifecycle
  -> bounded admission + request state
  -> scheduler policy
  -> KVPagePool + per-request BlockTable
  -> model executable: prefill / decode / sample
  -> cancellation / timeout / drain
  -> metrics and runtime attestation
```

The Runtime Host does not re-plan kernels or silently reinterpret a Capsule.
Compatibility is decided once at load time through a versioned Runtime ABI and
observed hardware capabilities.

### 4. Service and deployment control

OpenAI and future protocol surfaces are adapters around the Runtime Host. Auth,
rate limits, tenant policy, queue limits, routing, autoscaling, rollout, and
draining are deployment policy. They must remain outside the immutable
performance plan.

### 5. Capsule Catalog

The Catalog indexes immutable Capsules through lifecycle states such as
`candidate`, `qualified`, `staging`, `production`, and `deprecated`. Git refs
retain source provenance; they are not the production discovery API.

## State separation

Three forms of state must never collapse into one configuration object:

- **ExecutionPlan**: immutable, hashed performance and execution decisions.
- **DeploymentPolicy**: operator-controlled queue, timeout, priority, tenant,
  routing, and drain policy; changeable without rebuilding the Capsule.
- **RuntimeState**: active requests, block tables, prefix nodes, graph instances,
  and counters; process-local and never serialized into the plan.

Numeric workload/SLA fields will move from prose-only task metadata into a
typed `SLAEnvelope`. Qualification must eventually parse benchmark output and
prove that envelope, not merely record a successful command.

## Milestones

### M0 — Existing trustworthy foundation

Retain the oracle/gate, three-plane split, target lifecycle, canonical
ExecutionPlan, strict exporter, receipts, dependency closure, and immutable
publication. This milestone is complete; later milestones build on it.

### M1 — Runtime ABI and Capsule contract

- versioned Runtime ABI with fail-closed compatibility;
- public `DeploymentPolicy` separated from `ExecutionPlan`;
- Capsule descriptor and Catalog record schemas;
- exported artifacts declare their required Runtime ABI;
- Qwen3 and Llama use the same plan-aware construction boundary.

### M2 — Runtime Host and model executable boundary

- split request protocol, engine lifecycle, scheduling, execution, output, and
  HTTP adaptation out of the current monolithic serving module;
- introduce one model-family executable contract without runtime `arch`
  condition ladders;
- preserve the existing server as a compatibility facade during migration.

Implemented in `enginetailor/runtime/host.py`, `requests.py`, and
`model_registry.py`. The host verifies Capsule ABI and plan identity before
construction, owns instance lifecycle/cancellation/drain, and normalizes output
events. `serve_openai.py` remains the compatibility protocol adapter while both
Qwen3 and Llama load through the same discoverable model-family contract.

### M3 — Shared paged KV memory runtime

- GPU block pool and explicit capacity accounting;
- per-request block tables, refcounts, fork/copy-on-write, free, and eviction;
- block-backed radix prefix cache;
- paged attention/store integration and graph-safe address semantics;
- capacity, fragmentation, leak, cancellation, and cross-request isolation
  tests.

Complete: `enginetailor/runtime/paged_kv.py` provides the storage-independent
page pool, request block tables, fork/COW, block-backed radix prefix reuse, LRU
eviction, and reference-accounting audit. `torch_paged_kv.py` binds those page
identities to fixed-address device tensors and provides both a contiguous
compatibility adapter and direct page-backed decode views. ExecutionPlan schema
V3 binds layout, page size, capacity, prefix reuse, and attention backend while
retaining byte-stable V1/V2 readers. The serialized eager lane now allocates
from the shared page pool, reuses page-aligned radix prefixes, and exposes
page/prefix counters. `paged_attention.py` supplies the backend contract and
registry; `flashinfer_paged.py` adapts ENGINETAILOR block tables to FlashInfer without
gathering K/V. The plan-selected FlashInfer path is wired through `Engine`, the
shared storage/cache adapter, and Qwen3/Llama candidate attention, with BF16
parity verified on SM100. Its preallocated workspace, block-table metadata, and
output addresses remain stable across a real SM100 CUDA Graph capture/replay;
metadata planning is explicitly separated from the capturable attention run.
The SM100 gate re-plans fixed metadata after the captured BlockTable grows from
three physical pages to four, then replays the same graph with parity. This
qualifies the shared fixed-address attention contract; full-model graph capture
remains a target executable optimization rather than a Runtime Host lifecycle
responsibility.
The shared paged scheduler consumes this completed memory-runtime boundary;
M4 scheduling policy and SLA qualification are complete without moving KV
ownership back into target-generated code.

Runtime ABI `enginetailor.runtime/1.1` is the first host contract that includes the
protocol-neutral request lifecycle and paged-KV ownership APIs. Its same-major
minor compatibility rule keeps Capsules requiring `1.0` loadable. ABI `1.2`
adds the registered paged-decode and fixed-address replay contracts; ABI `1.3`
adds scheduler policy binding and protocol-neutral timeout/preemption finish
reasons. ABI `1.4` adds cross-executor metrics and fail-closed projection of the
immutable target SLA envelope. ABI `1.5` adds typed protocol-neutral sampling,
stop, usage, token-logprob, structured-output, tenant, and trace request/event
contracts. Legacy greedy executors remain compatible, while advanced options
fail closed unless the executable implements `generate_request()`.

### M4 — Unified SLA-aware scheduler

- bounded admission and backpressure;
- prefill/decode token budgets and chunked prefill;
- cancellation, timeout, priority/fairness, preemption, and KV reclamation;
- workload-derived graph buckets and observable selection;
- TTFT, ITL, throughput, queue, and memory SLA gates.

Complete: `scheduler.py` defines the execution-neutral bounded state
machine for chunked-prefill/decode budgets, timeout, priority aging, fairness,
and optional fail-visible preemption. Priority `0` is highest; larger values are
lower priorities, with FIFO tie-breaking and optional aging. `paged_scheduler.py`
no longer carries a parallel policy state machine: it consumes shared
`PREFILL`, `DECODE`, and `TERMINATE` actions directly against the M3 BlockTable
ownership runtime. Prefix reuse is credited before scheduling; chunk
completion, output accounting, cancellation, timeout, preemption, failure,
drain, and close all retire the same cache object. The contiguous executor now
consumes the same admission, request identity, priority, cancellation, timeout,
and termination authority while retaining its qualified whole-prompt batching,
pad buckets, and CUDA Graph retire-overlap hot path. Its fixed-capacity graph
launches only when every resident row has a `DECODE` grant: a newly-prefilled
row defers the graph by one scheduler cycle, while an unsupported partial grant
fails closed instead of parking the row and corrupting its contiguous KV.
ExecutionPlan schema V4 stores a typed `SLAEnvelope` in `TargetSpec` while
preserving byte-stable V1/V2/V3 readers and keeping mutable `DeploymentPolicy`
outside the plan. `SchedulerMetrics`,
`SchedulerSLA`, and `evaluate_scheduler_sla` make queue depth, queue wait,
TTFT, ITL, output/request throughput, timeout rate, KV utilization, and
accelerator-memory limits machine-checkable. Missing required observations fail
as `observed=unavailable`. `scripts/gate_runtime_scheduler.py` now projects its
limits from the plan-bound target envelope and passed on SM100
with a real Llama 3.2 1B executable for both paged+FlashInfer and
contiguous+CUDA Graph execution; exact cross-executor evidence is retained in
`runs/enginetailor-platform-m4-sm100-live-scheduler/`.

### M5 — Service hardening

- protocol-independent request semantics and sampling;
- stop sequences, logprobs, structured output hooks, usage accounting;
- readiness/liveness, graceful drain, Prometheus-compatible metrics, tracing;
- auth/rate-limit/tenant adapters and disconnect-driven cancellation.

Complete: Runtime ABI `1.5` carries immutable sampling, token/text stop,
token-logprob, usage, structured-output, tenant, and trace contracts with
strict, fail-closed transport-neutral wire round trips. Runtime
Host preserves enriched native events and fails closed when a legacy greedy
executor receives unsupported options. Host/Engine lifecycle snapshots,
Prometheus-compatible scheduler metrics, bounded request traces, liveness,
readiness, and drain state are shared infrastructure in `enginetailor/runtime/`.
`service_control.py` is the canonical authentication and admission module: it
supports a lightweight credential/tenant/cost pipeline and a scoped controller
with per-tenant token-bucket and concurrent-request permits. `admission.py`
only preserves import compatibility and does not own a second policy state
machine. The OpenAI facade accepts either controller, compiles transport fields
into `GenerationRequest`, propagates tenant and trace identity, maps access
failures to HTTP status, releases scoped permits after normal, failed, or
disconnected streams, and asks the Runtime Host to cancel disconnected work so
KV reclaim remains scheduler-owned. `generation.py` now supplies a deterministic
CPU reference authority for greedy/temperature/top-k/top-p selection,
logprob alternatives, and text/token stop matching across decoded-piece
boundaries; the serialized eager Engine now executes that authority against
real model logits and declares its exact capabilities to Runtime Host. Legacy
continuous batching remains scheduler-owned, while captured-graph, batched,
and structured-output requests fail closed until their executors qualify.
Accelerated executables must conform to the same authority. The export-inclusive
M1-M5 selected suite passes 283 tests with one optional FastAPI skip; the
FastAPI conformance was then run explicitly (3 passed), and the combined
platform lane with FastAPI and live GPU enabled passes 267 tests with 14 Torch
deprecation warnings. Accelerated sampling, structured output, and advanced
decoding remain target-driven executable extensions under M6; the stable Host
hooks, reference authority, and fail-closed compatibility boundary are
complete here.

### M6 — Open distribution and scale-out

- local/remote Capsule Catalog, aliases, promotion, canary, and rollback;
- signed receipts/manifests, hash-pinned wheelhouse, and pinned OCI digest;
- public model/backend/plugin SDK plus conformance suite;
- TP/PP/EP, multi-GPU, speculative decoding, and adapters only when demanded by
  registered target/SLA cells.

In progress: `enginetailor/artifacts/catalog.py` now provides one transactional Catalog
authority across in-memory, local-durable, and remote-HTTP storage. Local
commits use process locking, canonical immutable revision files, atomic rename,
directory `fsync`, and compare-and-swap; the HTTPS adapter reuses the same
canonical snapshot schema and maps `If-Match` conflicts into the same stale
writer contract. Promotion, deterministic basis-point canary routing, and
rollback remain monotonic and auditable across reopen and remote writers.
`enginetailor.control_plane.CatalogDeploymentController` now closes the boundary from
that rollout intent to a Runtime Host without moving control policy into the
Capsule. It resolves stable/canary choices against one immutable Catalog
revision, enforces production versus staging lifecycle admission, delegates
materialization through a public `CapsuleArtifactResolver`, verifies the
Catalog descriptor against both the resolved load spec and loaded engine
identity, de-duplicates concurrent loads, and never mutates a resident
`DeploymentPolicy` silently. When an exact revision-wide policy map changes,
the controller deactivates only affected aliases, drains and unloads each
resident with its old bound timeout, then admits a fresh instance under the new
policy without restarting the ownership process. A drain failure keeps the
route deactivated and the cleanup retryable; aliases selecting one shared
Capsule with conflicting policies fail before any runtime mutation. Direct
request routing still rejects caller-supplied policy drift. Its revision-bound reconcile
path first resolves and loads the complete new stable/canary set, then drains
and unloads Capsules made stale by that alias using the operator-owned drain
timeout. Request routing reads only the last successfully activated immutable
revision: publishing a Catalog revision cannot cut traffic over by itself.
After the complete new route is resident, the controller atomically publishes
that routing view before draining the old instances, so new requests do not
wait behind the drain. A preload failure leaves both the previous service and
its routing view intact, rollback uses the same ordered path, and a Capsule
still active under another alias is protected from reclamation. For Catalog
transactions spanning multiple aliases, `reconcile_revision` pins one snapshot
and requires an exact alias-to-policy map, preloads the complete revision, then
publishes all routing views under one lock. A failure during any alias preload
publishes none; success also deactivates removed aliases and cleans stale or
warm residents using the policy actually bound to each resident rather than a
new deployment policy. `CatalogDeploymentSupervisor` turns that primitive into
one deterministic observation/apply step outside target Capsules. It tracks
observed and applied revisions separately, resolves an exact operator policy
map, and treats a step as a no-op only when routes, policies, residents,
reclamation state, and lifecycle all match. Optimistic revision checks before
preload and immediately before publication reject Catalog changes during
policy resolution or artifact/Host loading with zero stale-route cutover; a
later step reuses or reclaims any verified warm resident while converging to
the newest snapshot. `CatalogDeploymentService` supplies an interruptible poll
loop, bounded jittered exponential retry, sanitized health/readiness/metrics,
and coordinated shutdown. It never persists a mutable applied-state
checkpoint: restart creates a fresh Service+Supervisor+Controller+Host unit
that reconstructs current intent from the Catalog and verified artifacts
before reporting ready. Operator bootstrap still owns credentials, policy,
artifact roots, OS signals, network serving, alerting, and restart policy.

Deployment policy is now durable control-plane intent rather than only a
startup map. `enginetailor/control_plane/policy.py` defines canonical immutable policy
revisions, each bound to one exact Catalog revision and containing a sorted,
unique, exact alias-policy set. The local authority retains contiguous
process-locked history with atomic rename, directory `fsync`, CAS, restart
recovery, and monotonic rollback; the HTTPS adapter and authenticated ASGI
authority preserve the same read/history/`If-Match` contract. The resolver
joins both authorities and exposes observed/applied policy revisions in health
and metrics. Its guard runs after artifact admission and Host load but
immediately before atomic route publication, so a policy commit racing a slow
load cannot publish stale policy. Retry observes the new revision, drains any
differently bound resident with its old timeout, reloads it, and converges
without restarting the process. Hosts without generation support retain the
safe deactivate/drain/reload fallback. The production `GenerationRuntimeHost`
path instead preloads the new same-Capsule policy generation while the old
route remains active, atomically publishes every alias only after all desired
residents pass admission, and then drains the retired generation with its old
policy timeout. A failed preload leaves the old route untouched; a failed old
drain leaves the new route serving and exposes an independently retryable
generation identity. Shared aliases reuse one prepared generation, and policy
rollback reloads a retired generation fresh rather than adopting a draining
instance. The backward-compatible Host extension keeps legacy
`load/get/unload` addressing the `default` generation, while
`load_generation/get_generation/unload_generation` can own and reclaim two
instances of the same immutable Capsule independently. Generation is carried
through engine health snapshots, Prometheus labels, trace-sink events, and the
Host's explicit loaded-generation inventory, so parallel residents never
collapse into duplicate or unattributable telemetry series. Controller status,
bindings, and reclamation outcomes now carry generation identity while legacy
Capsule-id summaries remain compatible.

The deployment process composes Service convergence, Controller ownership, and
Runtime Host health into one read-only Prometheus surface. Metric namespaces
remain disjoint: service revision/readiness series use `enginetailor_deployment_*`,
Controller resident ownership reports each exact `(capsule_id, generation)` as
`active`, `staged`, or `retired`, and Runtime health uses `enginetailor_host_*` and
`enginetailor_runtime_*`. Pending reclamation exports attempt count plus a sanitized
error type and an explicit failure gauge, so an old-generation drain failure is
alertable while the new active generation remains independently observable.
The canonical `GET /v1/operations` document composes that service state with
process-owned listener/poller lifecycle, replica authority convergence lag,
per-replica active/capacity/saturation state, remote endpoint circuit health,
and four immediate SLO alert inputs: availability, drain, recovery, and
saturation. The same facts have disjoint Prometheus gauges. These booleans are
duration-free breach inputs; the operator's alert manager owns environment-
specific evaluation windows. Endpoint URLs, prompts, tenants, request ids,
credentials, target output, and exception text are never exposed.

The protocol-neutral deployment data plane lives in
`enginetailor/control_plane/gateway.py`. `DeploymentRequestGateway` accepts only the
normalized `GenerationRequest` contract and resolves an alias/routing key
through the Controller's already-published immutable view. Requests cannot
submit DeploymentPolicy or trigger Catalog reconciliation. Each admitted
`request_id` is globally pinned to the selected stable/canary binding and exact
EngineInstance until terminal output, error, abandonment, or cancellation;
policy/Capsule cutover therefore affects only later requests. Raw routing keys
are discarded after the Controller produces their SHA-256 route proof.
Protocol adapters such as OpenAI HTTP remain outside both the gateway and every
Engine Capsule.

`enginetailor/openai_gateway.py` now binds the retained OpenAI-compatible HTTP surface
to that gateway without reimplementing its request/response semantics. The
bounded top-level ASGI dispatcher selects a configured Catalog alias from the
OpenAI `model` field or `x-enginetailor-alias`, while the host-owned
`TenantAdmissionController` authenticates scope, tenant, rate, and concurrency
before any Controller route is read. The admitted tenant id is the stable/
canary routing key and is never exported in metrics. Each alias reuses one
cached HTTP app with an operator-owned chat architecture; generation and SSE
disconnect cancellation flow only through `DeploymentRequestGateway`. Health,
model inventory, and gateway metrics contain aliases and counts but no prompt,
credential, tenant, raw routing key, or target output.

`enginetailor/inference_listener.py` makes that data plane deployable without moving
secrets or protocol code into an Engine Capsule. Its canonical
`enginetailor.inference-listener.v1` document contains alias/chat-template intent,
tenant admission budgets, listener/TLS policy, request-size bounds, and only
absolute bearer-token file paths. Token contents and TLS private keys remain
external owner inputs. All credentials, file permissions, TLS inputs, schema,
and health/data port separation are validated before deployment assembly can
contact a remote Catalog. `python -m orchestrate.deployment_bootstrap` accepts
the listener through `--inference-manifest`; health and inference Uvicorn
servers then share one SIGINT/SIGTERM and shutdown owner. Unexpected exit of
either listener stops convergence, drains requests, releases tenant permits,
unloads every resident generation, and closes the Runtime Host. Both servers
disable proxy trust and server/date identity headers and remain single-worker
process-local owners; non-loopback inference requires TLS unless the manifest
records an explicit insecure opt-in.

Horizontal request placement is a separate Host-owned layer in
`enginetailor/control_plane/replica_set.py`. A `ReplicaMembership` is an immutable,
monotonically versioned process snapshot published with contiguous CAS. Each
member supplies an explicit concurrent-admission ceiling and a two-phase
`ReplicaGateway` adapter: resolution may fail over before Engine work starts,
but generation is never replayed after admission. Selection first preserves a
bounded SHA-256 affinity entry, then chooses the least-loaded eligible member
with deterministic rendezvous hashing as its tie-breaker. Raw tenant/session
keys, prompts, and request ids never enter status or metrics.

Removing a member immediately stops new admission while existing requests stay
pinned to that exact replica, deployment generation, and EngineInstance until
terminal output, error, cancellation, or abandonment. The member remains
explicitly `draining` until its last owner releases; cancellation races during
remote resolution are retained and replayed after generation admission. The
OpenAI listener consumes a structural `OpenAIGenerationGateway`, so the same
HTTP/auth/TLS surface can front either one Deployment Gateway or a ReplicaSet.
Replica membership revision, lifecycle, bounded capacity, active counts, and
sanitized pre-admission resolution failures are composed into `/metrics`.
The Host stream wrapper also releases an admitted request closed before its
first iteration; it records `ABANDONED` instead of relying on an unstarted
Python generator to execute `finally`, so replica drains cannot hang on a
request that never emitted a token.

`enginetailor/control_plane/replica_authority.py` now defines the durable intent side
without embedding executable Gateway objects. Canonical snapshots contain only
a monotonic revision, sorted replica ids, HTTPS endpoint origins, explicit
admission ceilings, and optional rollback provenance. Credentials, TLS private
keys, health state, request data, and Capsule identities are absent. The local
authority persists immutable contiguous history under `flock`, uses atomic
rename plus file/directory `fsync`, rejects symlinks and noncanonical bytes,
enforces compare-and-swap, and rolls forward exactly one fully written revision
after an interrupted current-pointer update. Turning a snapshot into executable
membership requires an explicit Host-owned endpoint resolver.

`enginetailor/control_plane/replica_http.py` and `replica_server.py` make that intent
authority independently deployable. The dependency-free ASGI service exposes
authenticated canonical current/history reads and `If-Match` CAS, bounded
request bodies, ETags, public liveness/readiness, and fail-closed storage error
mapping. Its production entrypoint reuses the shared single-worker hardened
listener, requires an owner-only bearer-token file, defaults to loopback, and
requires TLS or an explicit unsafe opt-in for public exposure. The HTTPS-first
client bounds both socket reads and accepted response bytes, rejects
noncanonical snapshots and revision drift, and transports no executable
Gateway, credential, request, or target code. A real Uvicorn stop/restart gate
proves CAS history survives a fresh server ownership unit. Remote two-phase
generation is implemented separately in
`enginetailor/control_plane/replica_gateway_http.py`. Resolve sends only the alias and a
SHA-256 routing-key digest, performs no Engine work, and receives a bounded,
short-lived, one-use opaque lease for the exact server-side route. Generate
atomically consumes that lease and streams canonical `OutputEvent` values over
bounded SSE; the client rejects wrong request identities, malformed frames,
wrong content types, oversized events/streams, and routes created by a
different Gateway. Closing or disconnecting cancels the pinned remote owner,
while failures after admission are surfaced and never replayed on another
replica. HTTPS/Bearer is the default, private CA context remains Host config,
and an endpoint-scoped circuit breaker affects only pre-admission selection.
An explicit resolver joins credential-free endpoint records to external
per-replica tokens and preserves Gateway object identity across membership
revisions without placing secrets in snapshots or status.
`replica_gateway_server.py` binds an already assembled local Gateway to the
shared owner-only-token, single-worker, loopback/TLS hardened server runtime.
Bootstrap convergence, coordinated worker-listener lifecycle wiring, and real
multi-process HTTPS scale-out/drain qualification remain later
Host/control-plane work; none belongs in a target Capsule or one target Agent
task.

`enginetailor/control_plane/replica_convergence.py` is the deterministic bridge from
durable membership intent to the live ReplicaSet. Startup materializes one
current snapshot through the external-credential resolver without contacting
an Engine. Each later step observes the authority and applies every missing
immutable revision in order; it never jumps directly to the newest view and
therefore cannot bypass removal/drain ownership. Authority, credential, or
materialization failure leaves the last applied ReplicaSet serving and records
only a sanitized exception type plus observed/applied/attempt/failure metrics.
A replica removed while active cannot be re-added under the same id until its
last pinned request drains; the next convergence step then resumes from the
partially applied revision. Poll-loop ownership and bootstrap/server lifecycle
wiring remain the next layer.

Deployment bootstrap schema v3 adds the credential-free declaration for that
next layer while preserving v1/v2 parsing. `ReplicaClientConfig` names the
membership authority, an external shared gateway-token file, optional private
CA file, polling/circuit parameters, and all response/event/stream/affinity
bounds. `ReplicaGatewayListenerConfig` names an external server-token file,
hardened listener/TLS intent, route-lease TTL/capacity, and wire bounds. No
token value or private key enters canonical JSON, and health plus replica data
ports cannot collide. The endpoint resolver supports either explicit
per-replica tokens or this external cluster token without exposing either in
its representation. The production assembler validates every token/CA/TLS
path before replica or Catalog network access, builds the remote membership
storage, resolver, and converger without target execution, exposes convergence
metrics, and binds inference to the resulting ReplicaSet. The process owner
runs the convergence poller and optional hardened worker listener beside health
and inference, then stops and joins all of them under the same signal/shutdown
lifecycle. Both the membership and ReplicaGateway urllib transports receive
the same optional Host-owned private-CA context; system trust remains the
default when no CA is configured. The first worker-boundary gate starts two
independent Uvicorn processes behind a private CA and advances durable intent
through `A -> A+B -> B -> B restart -> zero`. An admitted stream on A stays
pinned while A is draining; B receives the next capacity spill, a stopped B
fails during resolution without replay, and the same endpoint recovers after
its circuit cooldown and fresh process start. This gate uses the real HTTPS
ReplicaGateway wire and converger, but keeps membership storage in the parent
test process and uses synthetic Gateways. The full bootstrap-v3 process gate
is preceded by an independent-authority qualification: membership runs in its
own authenticated Uvicorn process while two private-CA synthetic workers and a
live production-equivalent polling thread advance `A -> A+B -> B -> B restart
-> zero`. That gate proves stopped-B failure without replay, same-endpoint
recovery, joined worker/authority SIGTERM handling, and durable reconstruction
of revision 4 plus immutable revision 1/3 history from a fresh authority. Its
explicit lane passed in 11.01 seconds, with 46 related replica/bootstrap tests
passing and one upstream Starlette warning. The full bootstrap-v3 process gate
then deploys the membership authority as its own private-CA HTTPS process and
an edge bootstrap ownership unit with the production membership client,
convergence poller, ReplicaSet, health listener, and authenticated OpenAI
listener. It proves live `revision 1 -> scale-to-zero revision 2 -> republish
revision 3`, three remote generations, a joined zero-error SIGTERM exit, an
abrupt authority stop, durable history recovery, and same-port authority plus
edge reconstruction. This closes the control-plane process boundary; the
worker remains a synthetic Gateway, so production target execution,
credentials, owner release, and the two-SM100 lifecycle remain separate M6
qualification work.
Supervisor reconcile/shutdown serialization is separate from its short state
snapshot lock. A retired generation blocked in drain therefore cannot block
the health server: the live cutover gate reads old-generation `ready=0` and
replacement-generation `ready=1` before allowing reclamation to finish.

`python -m enginetailor.control_plane.policy_server` makes the policy authority
independently deployable with the same hardened single-worker ASGI runtime as
Catalog and the release index. It requires an owner-only token file, rejects
relative or symlinked storage, defaults to loopback, requires TLS (or an
explicit unsafe override) for public listeners, validates durable history
before serving, and retains real HTTP CAS, history, rollback, and restart
semantics.

Drain/unload failure is a distinct typed outcome after successful cutover: the
stale Capsule remains explicitly pending with its
original timeout, attempt count, and sanitized exception type. Operators can
inspect a deterministic non-executable deployment snapshot and retry only
reclamation without reading Catalog state or resolving target artifacts
again. A pending Capsule may be
draining and therefore cannot be reused during rollback; it must first be
unloaded, after which normal reconcile loads a fresh instance. Explicit alias
deactivation atomically removes its active routing view before reclamation,
protects Capsules shared by other aliases, and leaves an in-memory tombstone so
Catalog binding alone cannot lazily resurrect a retired service. Deactivation
is idempotent; only an explicit activate/reconcile removes the tombstone. The
joined `retire` workflow makes that intent durable: it compare-and-swaps a
Catalog `unbind` revision before touching Runtime state, then deactivates and
reclaims. Stale Catalog writers leave Runtime untouched; cleanup failure after
commit reports both the durable retirement revision and pending Host outcome,
so restart cannot restore the route even while reclamation needs retry. The
coordinated shutdown contract handles process lifecycle separately from
retirement: it transitions `open -> shutting_down -> closed`, atomically stops
all routing, drains every verified resident using its bound policy (including
warm residents left by partial preload), and calls `RuntimeHost.close` only
after unload succeeds. Drain or Host-close failure leaves a typed, sanitized,
retryable `shutting_down` state; Catalog intent remains unchanged so a fresh
Controller+Host ownership unit can reconcile it. The controller never guesses
the policy of ambient residents owned by an earlier process. It is deliberately
outside the target runtime source closure: operators deploy it once, while
target Agents continue to emit only immutable plans, assets, evidence, and
Capsules.
The first owner-bootstrap contract is now canonical and credential-free:
`enginetailor.deployment-bootstrap.v1` binds remote Catalog/release authorities through
owner-only token-file paths, explicit public trust-key paths, digest-cache and
OCI transport paths, exact Capsule model roots, alias policies, retry policy,
and hardened health-listener policy. It rejects inline secrets, ambiguous or
duplicate identities, ambient policy overrides, relative paths, noncanonical
JSON, insecure remote authorities, and public health exposure without TLS or
explicit opt-in. This manifest is the stable wiring input for the production
component assembler and signal/server entrypoint; it is not emitted by target
Agents and is never treated as deployment truth after restart. The production
`orchestrate.deployment_bootstrap` entrypoint now consumes it: local
credentials, public trust, explicit OCI environment, model roots, and TLS are
all admitted before remote Catalog access; assembly itself performs no release
fetch, OCI pull, Provider discovery, or engine construction. First convergence
preserves release verification -> OCI materialization -> signed-only Host
verification -> engine creation. Startup unwinds a partially created Host,
while `SIGINT`, `SIGTERM`, or health-server loss coordinates service stop,
resident drain/unload, Host close, server stop, and signal-handler restoration.
The health server disables proxy/server/date headers and uses one ownership
process.
`enginetailor.deployment-bootstrap.v2` retains the v1 reader while replacing static
alias policies with an authenticated remote policy-authority URL and an
owner-only bearer-token-file path. Static v1 and remote v2 policy modes are
mutually exclusive. Assembly validates the third credential before network
access and the Supervisor then continuously observes policy revisions; target
Agents neither emit nor mutate this manifest or authority.

A nonempty in-process qualification additionally drives one immutable Catalog
revision through authenticated signed-release discovery, exact OCI
materialization, the signed-only Host, active routing, idempotent supervisor
convergence, and coordinated unload. It proves the assembled components close
the real artifact-to-route chain rather than only starting against an empty
Catalog; its signer, transport, and engine remain test fixtures.
An explicit Uvicorn loopback qualification now joins durable authenticated
Catalog, release-index, and DeploymentPolicy authorities to bootstrap v2. The
first ownership unit reaches policy revision 1, observes a revision-2 policy
commit, proves the new generation routes while the old generation is blocked
in drain, then converges to one resident and revision-aware metrics. After
`SIGTERM`, a second fresh unit reconstructs revision 2 from the authorities and
reuses the verified digest cache without another materialization. Every
engine, Host, and server closes. The signer and Capsule are test-only and the
OCI transport is a local copier, so this is live control-plane/restart
evidence, not live Registry or production-release evidence.
The existing authenticated Registry 3 gate now drives bootstrap v2. Its first
ownership unit performs real digest inspection and BuildKit extraction before
signed-only Host load, then advances the policy authority and completes a
same-Capsule generation cutover with zero additional Docker commands. Its
second unit re-fetches policy/release intent and
verifies the release statement and cached bytes but issues no Docker command.
Both engines close, and postconditions prove the builder, Registry container,
and isolated network are absent. This uses an ephemeral test signing key, not
owner production authority.
`CatalogAsgiApplication` is the dependency-free deployable authority for that
wire contract: it enforces Bearer authentication, canonical JSON, request-size
bounds, ETag/`If-Match` CAS, historical reads, and non-disclosing storage error
mapping. Its in-process end-to-end gate drives the real HTTP client through the
ASGI authority into local durable storage, including rollback and concurrent
writer conflict serialization. `catalog_server.py` adds the production entry
point with owner-only token files, safe listener/TLS policy, startup storage
validation, liveness/readiness, and hardened Uvicorn settings. The durable
store serializes independent processes and rolls forward only one canonical
fsynced revision left by an interrupted pointer update; timeout, disconnect,
malformed-response, oversize-response, crash/restart, and cross-process CAS
gates fail closed. Operational rules are fixed in `docs/CAPSULE-CATALOG.md`.

`enginetailor/artifacts/supply_chain.py` adds canonical wheelhouse hash locks and an
Ed25519-signed statement binding the Capsule descriptor (and therefore its
manifest and qualification receipt hashes), wheel set, and immutable OCI
digest. `LocalRuntimeHost` can require a trusted signed statement and verifies
the signature and wheelhouse before constructing the engine. Cryptography is
loaded only when signing or signed-Capsule enforcement is used, so unsigned
runtime contracts do not acquire an ambient dependency.
`orchestrate/exporter/supply_chain.py` and the `sign-capsule` /
`verify-capsule-supply-chain` commands verify the Capsule first, load explicit
Ed25519 PEM keys, hash-lock the exact wheelhouse, bind a caller-supplied OCI
digest, atomically publish the canonical release envelope, and resolve it into
the signed Runtime Host path. `materialize-wheelhouse` now verifies the Capsule
again and atomically downloads its exact dependency lock using isolated pip,
no dependency re-resolution, wheel-only artifacts, and an explicit
credential-free HTTPS index. `publish-capsule` closes the local provenance and
digest contract: it stages a verified Capsule
snapshot and exact wheelhouse, builds offline from a digest-pinned base, asks
BuildKit for SBOM/maximal provenance, pushes, reads the emitted digest from
builder metadata, resolves the pushed manifest through Registry inspection,
rechecks the source Capsule and wheelhouse, and only then publishes the Ed25519
V2 statement binding index/base/image/platform provenance. Retries are explicit
and bounded; deterministic gates prove authentication-style failure, retry
exhaustion, malformed metadata/inspection, digest mismatch, and failed
post-push inspection never emit a signed statement.
`tests/test_registry_live.py` now exercises the complete transport lane against
an ephemeral Registry 3 instance with self-signed TLS, bcrypt authentication,
isolated Docker credentials, an isolated BuildKit network/builder, one
confirmed transient connection failure, bounded retry, an authenticated OCI
Registry HEAD, and signed-statement verification. Private-CA inspection is
performed by the explicit builder wrapper and still returns the independent
Registry digest to the same production comparison. The fixture qualifies
release transport only; its synthetic wheels are not a model/runtime target
qualification. The mechanism has been reproduced twice; the second run is
retained in `runs/enginetailor-platform-m6-registry-live/RESULT.md` with exact source
hashes, Docker/image identities, outcome, and cleanup audit. M6 remains
incomplete because target-driven scale-out acceptance is still open.

Runtime ABI `1.6` also adds an executable capability handshake for sampling,
stop, logprobs, usage, and structured-output kinds. The Host rejects advanced
requests when an executable does not declare exact support. Structured output
is a public compiler-plugin boundary with fail-closed reference validation for
JSON object and a documented JSON-Schema subset; target-specific accelerated
compilers must register explicitly and conform to the same terminal validator.

Runtime ABI `1.7` and ExecutionPlan schema V5 add the first target-driven
scale-out boundary. `TargetSpec.accelerator_count` must equal the immutable
`ParallelExecutionPlan.world_size`; the plan binds provider API, world size,
tensor-parallel size, and collective backend. The Runtime Host does not infer or
re-plan those values: it requires the named `EngineProviderPlugin`, verifies
support for the exact plan, and only then delegates construction. Missing,
misnamed, incompatible, or refusing providers fail before engine creation. This
is the stable runtime seam.

Runtime ABI `1.8` adds the optional, fail-closed compiler-specialization
Capsule contract. A canonical `CompilerSpecializationManifest` binds each
selected kernel's runtime tensor ABI, compiler constants/flags/toolchain,
source, retained IR chain, final binary, cache key, and resource usage. Its
artifacts are verified for safe relative paths, exact sizes, and SHA-256 before
Capsule identity is derived. Specialized Capsules use Descriptor schema V2 and
bind the manifest digest into their semantic identity; Capsules without this
contract retain byte-compatible Descriptor V1. The specialization manifest's
Runtime ABI must exactly equal the enclosing Capsule ABI. This is a public
artifact/load contract, while its concrete entries remain target-generated.
`CapsuleLoadSpec` carries the parsed manifest and canonical artifact root; the
Runtime Host rechecks both at construction and immediately before engine
creation, so direct construction, missing evidence, and post-resolution byte
changes fail before target code runs.

The V3 release producer now carries this contract end to end. Export `init`
accepts an explicit target-generated manifest and artifact root, but embeds
only the manifest digest in the portable export contract. Release
qualification re-parses the canonical manifest, checks its Runtime ABI and
every source/IR/binary byte, and snapshots the closure under the reserved
`assets/compiler-specializations/` namespace. The builder materializes only
`config/compiler-specializations.json` and
`runtime/compiler-specializations/**`; verifier admission rejoins the export
contract, qualification receipt, bundle manifest, engine config, exact
artifact inventory, and Runtime ABI. Local paths never become Capsule
identity, unrequested specialization state is rejected, and a changed cubin
fails before sealing or engine construction. This is shared release
infrastructure; a target Agent supplies the entries and bytes, not the
producer, verifier, or load policy.

The campaign control plane now carries the same multiplicity instead of
collapsing TP2 back to a single physical lease. Versioned TASK contracts expose
`target.accelerator_count`; an ecosystem-policy campaign requires it to equal
the registered intake target. Dispatch atomically reserves the complete ordered
GPU set, records both the rank-0 compatibility field and the full lease, exports
one ordered `CUDA_VISIBLE_DEVICES`, holds every per-device flock for the worker
lifetime, and independent verification reacquires the same complete set before
running the gate. Partial reservation failure rolls back the whole set and all
terminal paths release every device. Historical single-GPU state remains
readable. The first registered live cell is
`qwen35-122b-a10b-fp8-sm100-tp2`: its interrupted lifecycle worktree was safely
reconstructed from the pinned substrate, and its canonical reviewed intake now
binds the exact Qwen revision, SGLang commit, two SM100 GPUs, TP2 workload, and eight
bounded upstream candidates. Provider qualification is still open. Preflight
first reproduced a concrete undefined-symbol failure because ambient
`~/.local` torch 2.13 shadowed the conda environment's torch 2.11 and its
`sgl_kernel`. Campaign loop, manager, supervisor, dispatch probe, worker, and
verification launchers now force `PYTHONNOUSERSITE=1`; the sealed SGLang
environment reports the pinned torch commit and imports `sgl_kernel 0.4.4`.
`scripts/gate_provider_environment.py` now turns that closure into a
machine-checked, target-configured receipt: the clean source commit, exact
torch/SGLang-kernel/FlashInfer/DeepGEMM/Triton/Transformers/NCCL versions,
checkpoint config/index hashes, CUDA 13.0 imports, and two explicitly selected
idle SM100 SM100 GPUs all pass. The read-only inventory incident recorded in
`P0-PREFLIGHT-INCIDENT.md` is excluded from qualification. P0 must still run
the leased two-rank correctness, capacity, cleanup, and SLA gate before any
provider or performance result is admitted.

The missing qualification authority is now implemented as protected shared
infrastructure in `enginetailor/gate_qwen35_sglang_tp2.py` and explicitly registered by
`orchestrate/gate_registry.py`. It is a provider gate, not another model
runtime: the faithful lane admits exactly two ordered physical devices from
`0,1,2`, never enumerates GPU3, verifies the hard-digest-bound provider config
and preflight receipt, fixed interpreter/packages/checkpoint, and a clean
SGLang commit bound by the trusted contract (the P0 default is exactly the
pinned base), then launches TP2 with the explicit
DeepGEMM FP8 backend. Checkpoint admission hashes all indexed weight shards
and the tokenizer, not only the snapshot path or index. The owner-reviewed
provider facts live in the protected contract module so the gate remains
executable from minimal `base`, where target/run evidence is intentionally
excluded; when those evidence files are present their raw digests must still
match. Every mutable fact is re-probed live. Reference capture first runs the
existing protected ENGINETAILOR-native Qwen3.5-MoE slow semantic oracle in a short-lived
one-GPU subprocess, proves that process fully releases CUDA state, and
content-binds the result in a restartable native cache before the explicit
FlashInfer TensorRT-LLM FP8 parity backend runs on TP2. This two-phase owner
transaction prevents shared-box scheduling collisions from forcing repeated
115 GiB native-model loads; only the final combined snapshot is accepted by the
public gate. The judge requires both batched and cold-cache sequential
execution forms of the provider and parity arm to retain at least 98%
teacher-forced top-1 agreement with the independent native oracle, bounded
top-1 logprob drift, Paris, and exact cold-reset/warm-prefix-reuse branch
behavior. Direct batch/sequential and undersized nine-token prefix ratios
remain diagnostic: each execution form is judged independently against
authority so disjoint near-tie flips are not counted twice. DeepGEMM is also
compared directly with the protected FlashInfer parity snapshot for the
non-UE8M0 warning. Loaded
NCCL/provider DSOs are
content-hashed from the admitted process ancestry. The independent negative
lane mechanically corrupts every native teacher token and must convict without
launching a model. Capture is deliberately excluded from the registered gate
command surface. The native cache is live-qualified with 256 teacher-forced
positions and SHA-256
`957607cbf79b07d6236cd8b99b134f82a396a02f070efa623c2855590984892a`.
FlashInfer TP2 has loaded successfully under an atomic lease. The latest owner
capture was correctly rejected instead of publishing a reference: direct
FlashInfer-versus-native teacher-forced agreement was 247/256 (96.484%), below
the frozen 98% bar, while the nine post-branch prefix positions agreed 9/9 and
cold-reset versus warm-prefix-reuse agreed 9/9. Paris tokens were exact, mean
top-1 logprob delta was 0.0422, and the largest delta was 1.7071. The failed
candidate snapshot remains diagnostic evidence only. A separately labelled
native-FP8 diagnostic lane has now completed under an exclusive one-SM100 lock
and released all GPU memory. Its immutable diagnostic SHA-256 is
`104d784c1add6a1724e7165600bb59eb13f2d48bd81391324c2ed28670de29e6`.
The three-way result is conclusive about admission but not yet about root
cause: slow-native versus native-FP8 is 249/256 (97.266%), slow-native versus
SGLang FlashInfer is 247/256 (96.484%), and native-FP8 versus SGLang
FlashInfer is 249/256 (97.266%). All three answer Paris exactly, but no pair
meets the frozen 98% bar, and several disagreements carry large top-1
confidence shifts rather than near-tie noise. Therefore neither accelerated
path may replace the independent oracle. The next bounded diagnostic must
localize routing, FP8 dense/MoE, GDN, attention, and prompt-chunk boundaries
before any semantic correction.

That localization has now advanced on a second, non-substitutive schema-v2
workload containing 32 natural prompts and 416 teacher-forced positions. It
also failed closed: SGLang FlashInfer agreed with slow-native on 399/416
(95.913%), with exact Paris and mean/max top-1 logprob drift of
0.0321/0.1600. The v2 cache and failed diagnostic are bound by SHA-256
`20562c7c6897160cc9c740ed32e5efa81ca32f97ed983973e2a45a72da31bea8`
and `da08b5900b1fd6a9fd06b06b70110b37060a89704f9faca18cac39879b02f6de`.
This proves the discrepancy is not only long-trajectory accumulation, but v2
does not erase or replace the v1 failure.

A one-load component ablation then reproduced the slow path exactly when all
four component seams used reference math. With exactly one accelerated seam,
dense FP8 reached 397/416, routed-MoE 405/416, GDN 406/416, and full-attention
405/416 against slow-native. Replacing dense and routed-MoE together reached
407/416 (97.837%), still below the bar. A separate actual-route audit found no
Top-8 identity or order differences, excluding router selection as the primary
cause. The checkpoint declares dynamic block-FP8 activation quantization, so
the next authority decision must compare an independent checkpoint-native FP8
implementation rather than silently promoting either current accelerated path
or treating dequantized-BF16 arithmetic as bit-level FP8 truth.

Schema v3 resolves the metric mismatch without lowering the 98% bar. The
independent native oracle generates eight continuation tokens for each of the
same 32 frozen natural prompts; those 256 tokens become the immutable teacher
trajectory, and every provider is evaluated on that exact trajectory. This is
the same teacher-forced meaning used by the original native bring-up, unlike
v1's repeated 257-token prompt and v2's prompt-token prediction. The reusable
native cache has SHA-256
`ba9045dac76a9059be7210561c2867aa6708ddf5a6951e40f8916e085728aeb0`.
The v3 FlashInfer TP2 reference passed native parity at 254/256 (99.219%) with
mean/max top-1 logprob drift 0.0265/0.2541, exact Paris tokens, 9/9
post-branch batched/sequential agreement, 9/9 cold-reset/warm-prefix-reuse
agreement, and 24 content-recorded runtime artifacts. Its digest is
`7d7693f8bef42663ca931a195ad58252301208f6c72d4cde8b04a7b6e479eec9`, and
the mechanically derived negative lane passed through the registered
acceptance runner.

The first registered DeepGEMM faithful lane then exposed that the nine-token
prefix batch/sequential comparison was an invalid 98% acceptance denominator:
one near-tie produced 8/9 even though both execution paths remained plausible.
Schema v4 therefore adds 32 cold-cache, one-prompt teacher observations over
the same frozen 256-token native trajectory. The captured diagnostic has
SHA-256
`fc08af131d7b14a5a7dd511dc49b45be578742f97d4ff6bddc99e440ba8a12dd`:
FlashInfer batch versus native is 254/256 (99.219%), sequential versus native
is 252/256 (98.438%), while batch versus sequential is 250/256 (97.656%). The
two independently valid paths disagree on disjoint low-margin positions, so
the contract now enforces each execution form against its path-relative
protected oracle and retains their mutual ratio as diagnostic evidence. It
does not lower the 98% bar. The official schema-v4 reference is now sealed at
SHA-256
`de1f7fcb24473e75368eb0bb08ccc443a99fc2767d954472291c5fcf3c875652`.
The registered negative control convicts the mechanically corrupted oracle.
The final DeepGEMM faithful run on physical SM100 GPUs 0 and 2 passes: graph and
eager each agree with native on 254/256 positions (99.219%), cold-cache
sequential agrees on 256/256, graph/eager agree on 256/256, and DeepGEMM agrees
with the protected FlashInfer arm on 254/256. Paris is exact, prefix
reset/reuse is 9/9, and the retained direct batch/sequential diagnostic is
254/256. The frozen B108 capacity cell returns 108 rows of 64 tokens from
1024-token inputs in 2.55 seconds. Both model processes terminate, GPU memory
returns to zero, and the two device locks are released. The machine-readable
gate receipt is
`runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/faithful-gate-v4.json`; focused
contract/judge/lease tests pass 27 tests plus 13 subtests. Phase-0 authority is
therefore green; the next legal step is immutable base projection and campaign
recovery before the frozen baseline benchmark is dispatched.

Campaign dispatch now records `ENGINETAILOR_PYTHON` in the immutable `verify_env` at
the same boundary as model path and complete GPU visibility. The deterministic
supervisor may remain in its lightweight controller environment, but
`verify.sh` and `acceptance_runner.py` use the dispatch-pinned provider
interpreter. Historical task records retain the old supervisor-Python fallback;
every new dispatch carries the stronger pin.

The sealed CPU/control-plane closure now passes the complete repository test
set (1019 passed, 91 hardware/optional skips, 27 subtests), script syntax,
compileall, critical JSON validation, severe-error lint, diff-check, and the
CPU smoke harness. Model import no longer initializes the retained optional
RMSNorm Inductor candidate: compilation happens only when that candidate is
actually selected. Oasis cache allocation guards similarly consult CUDA graph
capture only for CUDA tensors, so offline Capsule/control-plane inspection does
not implicitly initialize a device runtime.

The durable `qwen35-122b-a10b-fp8-sm100-tp2` campaign loop is active with the
required Codex manager/worker model, high reasoning, Fast disabled, the sealed
provider venv, and the physical-device allowlist `0,1,2`. The schema-v4
authority has been projected into immutable base and P0 is open. One initial
worker dispatch was provenance-refused before CUDA because its immutable
`verify_env` inherited an unrelated Qwen3-4B path; that failed attempt is
retained in campaign history and cannot contribute measurement evidence.

The owner-controlled frozen matrix then exposed a separate executable-contract
bug: SGLang rejects an input whose length reaches `context_length - 6`, so the
required 32767-token cell could not run at the old 32768 server limit. The
workload was not shortened and auto-truncation remains forbidden. Benchmark
servers now use context length 32774, which adds only the seven-token admission
headroom while gate/reference servers retain their sealed 32768 configuration.
The first complete matrix, SHA-256
`f162666a8cfbcfc9a3b01f1d576914996dd002f074a04b30936888e051743134`,
is retained but rejected: repeated deterministic inputs inherited SGLang
prefix-cache state, exposed by B108's third-round jump from about 2.7K to
4.76K tokens/s. The benchmark now flushes server prefix state before every
retained case without changing the workload. The cache-isolated v2 matrix
passes all 21 samples under an atomic GPU0/2 lease and has SHA-256
`96fcbbc43c6404ab90e6042673b3224df6c48a9aac9a68aa55fc4f18d4f592b7`.
Decode B1/B8/B32/B108 p50 throughput is respectively 201.32, 1027.86,
2030.21, and 2711.37 generated tokens/s, with a decode-bucket geomean of
1033.08 tokens/s. Prefill 1K/8K/32767 p50 throughput is 20570.43, 46877.36,
and 29239.08 input tokens/s, with a 30436.17 geomean. B108, all process audits,
23 loaded-runtime artifact records, cleanup, and post-run zero-memory checks
pass. P0 is now evidence-closed by the owner-controlled archive described
below. The campaign's original worker record remains a terminal provenance
failure because its immutable dispatch environment named the wrong model; it
is not rewritten into a successful task. The independently produced evidence,
clean source-neutral worktree, and `HANDOFF READY` receipt instead disposition
the P0 direction as `tested_stop/MEASURED_STOP`, record the correctness floor
complete, and advance the campaign to `path_bringup` without counting a win,
enable, or verified worker stop.

Expert-route evidence is now fail-closed against backend execution form. The
first B1/I1024/O64 probe proved that production `flashinfer_trtllm` uses
`BypassedTopKOutput`: the generic SGLang capturer returned a shape-correct but
zero-initialized tensor, so the probe is sealed as a negative control rather
than accepted from count totals alone. The route contract now requires eight
distinct expert IDs for every token/layer. The isolated
`flashinfer_trtllm_routed` observation form was retained as an early paired-path
diagnostic, but it is not the accepted seven-cell evidence. The final
repository-owned lazy overlay observes the exact production
`flashinfer_trtllm` fused call through FlashInfer's public
`routing_replay_out`, without modifying the pinned SGLang checkout or replacing
top-k. Probe SHA-256
`756a25e3360f6e08ef3de586140712f751914e9a8db0cf3d5b2d99c3bcd50946`
passes all seven graph-off cases against their exact graph-off mapping records.
Every retained histogram has shape `48 x 256`, closes its assignment count,
and includes prefill/decode/combined plus uniform and bounded adversarial-top-8
controls. Per-layer assignments are 8,696/69,568/278,272/939,168 for decode
B1/B8/B32/B108 and 8,192/65,536/262,136 for prefill 1K/8K/32767. B108 records
the execution-form distinction explicitly: graph-off mapping/routing SHA-256
`cd0f5314...` differs from graph-on formal/frozen `0c8c42d5...` for the same
input. Strict join v1 SHA-256 `02c77508...` therefore remains sealed `FAIL`;
the controller does not weaken the owner-frozen equal-output rule. A controlled
bucket diagnostic SHA-256 `f31acb66...` proves that eager B108 and an exact-108
CUDA Graph produce the same `cd0f5314...` output and the same route-histogram
SHA-256 `332c8e98...`, while the capacity-clamped production graph pads B108 to
batch 109 and produces `0c8c42d5...`. All 108 first generated tokens match;
the continuation later diverges in 41 request rows.

The replacement B108 mapping is graph-native rather than graph-off. SGLang's
own CUDA-Graph capture profiler records the actual batch-109 graph body on both
TP ranks, then the same server returns the exact formal/frozen output and exact
production routes. Probe SHA-256 `030e1e93...` binds mapping-trace SHA-256
`368fa47a...` and `f560f16b...`, output `0c8c42d5...`, histogram
`7ec2ac5d...`, provider artifacts, and zero-memory cleanup. Strict join v2
SHA-256 `79721d0b...` passes 7/7 without changing the oracle, workload, output,
or lifecycle: six cells use output-identical eager mapping; B108 uses the
output-identical production graph mapping. The failed eager B108 mapping is
retained rather than relabelled.

The first valid single-trace triage remains diagnostic only. It has now been
superseded by seven paired analyses: six output-identical graph-off profiles
and the B108 graph-native capture supply mapping, while separately isolated
graph-on profiles supply production timing and overlap. Formal arm SHA-256
`ca8026bde7ff5486b5a82994b7efd971e0ca8dfa05bc9c93b344470ad353d04d`
contains 7/7 frozen input/output matches and 14 complete rank-local traces. A
sealed pre-sample foreign-process collision used the contract's single retry;
the retry completed and released GPU0/2 to zero.

The resulting non-overlap ledger SHA-256
`6b447b6d192fa9c3657302cbc413651503b910e6c043cf57e518abab13869947`
assigns every first-to-last GPU event interval exactly once across TP
communication, routed MoE, dense/shared DeepGEMM, full attention, GDN,
quant/copy/pointwise, other GPU, and host/graph gaps. It retains overlap-inclusive
kernel duration separately but never sums it as wall time. B108 assigns 29.48%
of the window to TP communication and 30.86% to routed MoE; B32 assigns 39.65%
to routed MoE; prefill 8K/32767 assign 20.19%/46.87% to full attention. These
are recoverable-exposure upper bounds, not headroom or predicted speedups. P1
NCU and same-session end-to-end recovery remain mandatory. Complete tables,
source/DSO hashes, recipe outcomes, RESULT, and reopening conditions are under
`runs/qwen35-tp2-p0-provider-gate-baseline/`.

Both exact P1 NCU lanes are now closed without changing the target. The MoE-B
x16 replay binds real checkpoint weights, the closed P0 route histogram,
TP2-local shape, exact production DSO, and production TP0 autotune cache; NCU
supports one isolated P2 tactic/scheduling experiment. The independent
DeepGEMM shared-expert down M16 replay binds the real TP0 checkpoint slice,
production requantization, exact SGLang high-level call, deterministic
input/output, generated JIT source, cubin, and loaded `_C.so`. Its 7.872 us
kernel is shared-memory-limited to one CTA/SM, has 93.20% no-eligible cycles,
and is led by barrier stalls and `UCGABAR_WAIT` samples. This admits only an
isolated P3 schedule/configuration portfolio; neither lane is a WIN before the
unchanged schema-v4 oracle and same-session end-to-end recovery pass.

DeepGEMM also exposed a historical P0 provenance gap: P0 bound the loaded DSO
but not its generated JIT source/cubin. P1 explicitly does not claim historical
byte identity. The platform contract is therefore strengthened: tactic and
autotune caches, generated JIT source, cubins, and their compiler inputs are
immutable, hash-bound Capsule assets rather than ambient host state. Complete
reports and six-dimension diagnoses are under
`profile/qwen35-tp2-p1-clean-ncu-census/analysis/`.

The first B108 communication-native audit refuses to dispatch from P0's
29.48% TP-communication row. Pairing all 686 exact NCCL ring launches across
the two hash-bound formal TP traces shows that TP0's 968.95 ms raw sum contains
one 812.11 ms first-collective wait: TP1 arrives 811.70 ms later, yet both ranks
finish within 2.94 us. That one pair contributes 83.81% of the TP0 raw sum;
the remaining TP0/TP1 sums are 156.84/148.89 ms. The seven metadata-bearing
representatives close the exact 110,592-token prefill chunks, but CUDA Graph
replay omits message metadata for another 679 launches. Therefore the original
lane ceiling is retained as contaminated historical evidence, no NCCL
direction is admitted, and a synchronized-rank capture with warmed graphs,
algorithm/protocol/topology identity, exact message metadata, profiler-overhead
control, and a same-session no-profiler arm is mandatory.

That replacement capture now passes. After an in-profiler warmup, the measured
B108 request matches the frozen output, adds only 2.91% profiler overhead over
three same-session controls, and reduces the first-pair rank skew from 811.70
ms to 4.59 ms. Its 686 paired NCCL launches occupy 182.14 ms of critical span,
or 6.956% of profiled E2E. NCCL binds a two-rank 721.8 GB/s NVLink topology and
32 channels while the reached RING/LL chunks deliver 333--420 GB/s. This admits
only an isolated P4 protocol/algorithm/channel portfolio; it is not a WIN and
must recover at least 3% in unchanged three-round same-session service gates.

The next routed-MoE census is also closed without dispatching from an aggregate
percentage. Machine result SHA-256 `b58b847e...` binds the sealed P0 ledger,
paired mapping-formal reports, exact provider source, profiler catalogs, B32
formal trace, and synchronized B108 trace. The clean B108 trace contains one
profiled warmup and one measured request: its 41,568 routed-MoE events divide
at the unique 227.584 ms request gap into two equal 20,784-event halves with
identical launch counts for all 12 symbols. The measured half contains
1,110.742 ms overlap-inclusive routed-MoE time, or 42.421% of its 2.618389 s
profiled E2E; B32 retains 472.306 ms raw and 413.192 ms non-overlap owner
exposure, or 39.653% of its formal kernel window. These are ceilings and
prioritization signals, never predicted speedup.

The exact decomposition admits six and only six grouped-GEMM efficiency lanes:
MoE-A and MoE-B at x8, x16-u2, and x64. B32 supplies x8 and x64; clean B108
supplies x16-u2 and the same x64 symbols. Every symbol clears 3% of at least one
clean case denominator. The x16-u2 production symbols are distinct from the
previous B1 x16 `schedS` kernel and cannot inherit its NCU diagnosis. Full
three-table triage also closes the negative space: routing/top-k and
`act_and_mul` are already 100%/98% hidden in the B32 dependency model, while
router, activation+quant, dispatch/combine, shared-expert append, and
shared/routed overlap all match existing or upstream catalog families. No
generic MoE fusion, support-kernel rewrite, product WIN, or headroom claim is
admitted. The machine census, analyzer, and diagnosis are under
`profile/qwen35-tp2-p1-clean-ncu-census/`.

The subsequent full-attention preflight closed a previously unbound
Triton specialization input without weakening P1. P0's 8K case contains 12
`[1,16,128]` launches at 2,905.313 us mean. The 32767 case contains 12
no-prefix `[1,16,256]` launches at 11,060.160 us and 12 prefix16K launches at
41,023.704 us; those two runtime states are not averaged. Production creates
`qo_indptr` as int64. Reconstructing it as int32 produced a semantically valid
but wrong 202-register specialization; int64 reproduces 222 registers,
65,544-byte dynamic shared memory, eight warps, one stage, zero spills, and
cubin SHA-256 `06cb3b13...`. The exact 32767-prefix16K SourceCounters replay
measures 41,091.872 us, +0.166% from service, and attributes 54.51% of PC
samples to long-scoreboard, led by the prefix K-buffer load. Preflight result
SHA-256 `a35d30ed...` explicitly kept full+PM for both shapes and 8K source
evidence pending at that stage; it admitted no portfolio or WIN.

The formal-v4 census now closes that pending evidence without changing the
target or service authority. Exact full+PM and source reports bind the same
production int64 specialization for self-causal 8K, self-causal 16K, and the
32767 prefix16K continuation. NCU/service per-launch deltas are +0.366%,
+0.171%, and -0.039%. All three run at approximately 12.5% achieved occupancy;
8K/16K/continuation have 74.58%/74.56%/80.53% no-eligible cycles and
41.13%/41.13%/54.50% long-scoreboard samples, while neither SM nor memory
throughput reaches 25%. Machine diagnosis SHA-256 `5f50bbee...` admits one
ABI-bound Triton schedule/layout/loop portfolio evaluated against all three
runtime states. It rejects a generic attention rewrite and remains
`MEASURED_DIAGNOSTIC`: unchanged schema-v4 semantics and three same-session
service rounds with at least 3% recovery are still required before `WIN`.

The first two of those six symbols now have exact launch-geometry NCU closure.
B32 MoE-A x8-u2 reproduces the service grid/block/register/shared-memory
geometry and measures 42.688 us versus 42.033 us per service launch; B108
MoE-A x16-u2 likewise reproduces grid `[8,294,1]`, block 512, 128 registers,
and 119216 bytes dynamic shared memory. Both are memory-side and
long-scoreboard dominated: DRAM/SM throughput is 61.61%/28.51% and
76.42%/32.01%, with 73.15%/71.83% no-eligible cycles. B108's NCU multi-pass
duration is 32.83% above its clean service mean, so that mismatch is retained
and NCU duration is not promoted to service timing. One isolated
tactic/layout portfolio is admitted; no WIN exists before unchanged semantic
and same-session recovery gates. The remaining exact symbols are MoE-B x8,
MoE-B x16-u2, and the shared MoE-A/MoE-B x64 pair.

MoE-B x8-u2 and x16-u2 are now closed as well. Their NCU/service durations are
26.592/23.321 us and 53.536/36.280 us respectively; both retain exact service
grid, block, register, and shared-memory geometry, while the multi-pass timing
gaps remain explicit. Memory throughput is 50.06%/70.98%, SM throughput is
23.06%/28.99%, and no-eligible cycles are 69.36%/66.07%, again led by
long-scoreboard latency. All four decode A/B symbols are therefore measured.
Only the common prefill x64 A/B pair remains in the routed-MoE NCU census.

That common prefill pair is now closed, completing all six routed-MoE grouped
GEMM symbols. A and B bind the same real-weight 16,384-token B32 route
projection, exact DSO, and byte-identical production TP0 autotune cache. The
cache has no 16K key, so the replay uses the provider's fallback tactic and
accepts it only because the reached symbols and service launch geometries
match exactly: `[8,2300,1]` with 164,016 bytes dynamic shared memory for A and
`[24,2300,1]` with 172,208 bytes for B. NCU records 958.528/523.904 us versus
B32 service means 987.594/561.462 us and B108 means 962.180/546.989 us; these
small negative gaps remain diagnostic. Both lanes are one-block-resident and
lose roughly half of scheduler cycles to no eligible warp, with long-scoreboard
the largest sampled stall class. A has 62% excessive global sectors; B uses
only 4/32 bytes per global-load sector and has material shared-memory bank
conflicts. This admits only a production-cache-keyed x64 tactic/layout
portfolio. It is not a WIN, and the next separate P1 census is 8K/32767 full
attention.

The hash-bound machine diagnosis is `2506eec3...`; two independent reruns are
byte-identical. Its analyzer, replay receipts, complete metric dumps, SASS
correlation, rules, and reports are retained under
`profile/qwen35-tp2-p1-clean-ncu-census/`.

`enginetailor/plugin_sdk.py` is the versioned public SDK 1.3 surface. It exports
standalone conformance reports for model-family loaders, paged-decode
backends, authentication adapters, and trace sinks so an extension can be
checked without importing orchestration internals. The SDK now also exports
registration and conformance boundaries for structured-output compilers,
Catalog storage, and the plan-bound `EngineProviderPlugin`; the Catalog helper
deliberately uses an isolated namespace to prove round-trip history and
stale-CAS rejection. `docs/PLUGIN-SDK.md` defines the
versioning, startup registration, packaging, trust, and target-qualification
rules. SDK 1.2 added canonical admission conformance for authentication,
cross-tenant, and rate-limit failures plus ordered lifecycle conformance for
public `RequestTraceEvent` sinks. Runtime Host now adapts its internal trace
journal into that full public event instead of leaking the smaller internal
record. `enginetailor/artifacts/plugin_package.py` adds a canonical Ed25519-signed
external-package manifest binding a complete dependency lock, one identified
plugin wheel, distribution/version, SDK/Runtime ABI, and explicit public
entrypoints. Discovery never scans ambient entry-point metadata: it verifies
the exact locked wheelhouse, rejects startup `.pth` execution, and checks the
installed distribution, full executable-code inventory, and bootstrap origin
before returning unregistered objects for conformance. Exporter CLI commands
atomically sign and explicitly discover these packages; the runtime export
profile carries the implementation. This establishes package identity and
admission, while the immutable signed Capsule/OCI remains the dependency
execution boundary. SDK 1.3 closes the new-family plan portability gap with
`ModelPlanPlugin`: a signed target package supplies one deterministic compiler
and strict canonical reader, conformance runs before explicit startup
registration, and `ExecutionPlan.from_json_bytes()` fails closed for unknown
or compile-only arch registrations. Qwen3.5 can therefore keep its codec and
SGLang Provider target-specific without pretending to be Qwen3 or copying the
shared plan schema into each Capsule.

The first real SDK 1.3 target package is now materialized under
`targets/qwen35-122b-a10b-fp8-sm100-tp2/provider_plugin/`. It contains only the
canonical `qwen35_moe` plan codec and `sglang-qwen35-tp2` Engine Provider. The
plan binds exact model/SGLang revisions, SM100/CUDA 13/FP8 capabilities,
FlashInfer/DeepGEMM choices, TP2/NCCL topology, schema-v4 authorities,
capacity, and context limits. The Provider refuses identity, capability,
topology, or workload drift and requires exactly two distinct Host-leased
visible devices before starting localhost SGLang. Two clean builds produce
the same wheel SHA-256 `f5c5df76...`.
`runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1/` is a deterministic
Capsule-input tree with plan hash `cd49ef7e...`, compiler-specialization
manifest `68ef99ba...`, the production int64 source/IR/cubin chain, provider
wheel, and schema-v4/reference/provider/attention authority hashes. It is a
qualified baseline input with `product_win=false`; Export-V3 sealing and
publisher-key signing remain the next trust step.

The target input now also contains a canonical `PluginPackageManifest`
(SHA-256 `17e47250...`). It names only the `qwen35_moe` plan codec and
`sglang-qwen35-tp2` Provider, and binds SDK 1.3, Runtime ABI 1.8, the exact
wheel, and its complete wheelhouse lock. This is deliberately unsigned target
output. A release owner, not an optimization Agent, applies the publisher
signature.

The same target input now contains canonical `release-request.json` (SHA-256
`5055bbbf...`). It freezes the unsigned manifest hash, complete wheelhouse
lock, entrypoints, Runtime ABI, requested Ed25519 publisher role, output name,
private-key handling policy, and the remaining Export-V3/Capsule/Host sequence.
It contains no key material, remains `product_win=false`, and is coordination
metadata rather than qualification or release evidence.

The shared control plane now consumes that handoff through
`load_provider_plugin_release_request()` and
`fulfill_provider_plugin_release_request()`, exposed as
`inspect-provider-release-request` and `fulfill-provider-release-request`.
Inspection accepts only the exact canonical schema, re-hashes the manifest,
reconstructs its typed semantics, verifies the complete wheelhouse lock, and
rejects unsafe or symlinked paths without importing target code. Fulfillment
requires the request's exact output path, replaces the placeholder with an
explicit owner key id, reloads all unsigned inputs before atomic no-overwrite
publication, and accepts the Ed25519 private key only as an external in-memory
object. The private key and its path are never copied into target output. This
turns the Agent-produced request into a machine-checked owner ceremony without
turning target code into release authority; it still does not constitute an
owner-signed release or a product WIN.

The corresponding public Export-V3 extension is a generic `provider-host`
lane, not a central Qwen3.5 runtime profile. Its trust sequence is fixed:

1. verify the Capsule inventory and signed supply-chain statement without
   importing target code;
2. verify the embedded signed plugin-package statement and locked wheelhouse;
3. discover only its explicit `model_plan` and `engine_provider` entrypoints,
   pass the admitted codec directly into canonical ExecutionPlan parsing without
   mutating a process-global registry;
4. require the plan arch, target identity, Provider name, Runtime ABI,
   compiler-specialization manifest, and Capsule descriptor to join exactly;
5. construct the Provider through `LocalRuntimeHost`, which owns device leases,
   admission, request lifecycle, draining, observability, and unload.

This ordering avoids the bootstrap trap in the current built-in exporter:
unknown target plans cannot be parsed before their codec is admitted, while
untrusted plugin code must never be imported merely to inspect a Capsule.
Therefore the unsigned bundle verifier must remain byte/shape based until the
publisher trust root is established; semantic plan/Provider loading happens
only afterward. Gate module and model-family details are frozen target
qualification evidence, not new entries in a growing central switch.

Plugin SDK now exposes `resolve_engine_provider_bootstrap` for step 3. It
accepts only objects returned after signed package discovery, rejects unrelated
or duplicate entrypoints, requires exactly one `ModelPlanPlugin` and one
`EngineProviderPlugin`, joins their declared entrypoint names to the codec arch
and Provider name, and returns an inert typed bootstrap. `ExecutionPlan` accepts
that codec as a per-parse authority, uses it for strict model-slice decoding and
semantic recompilation, and never installs it in the global plan registry. Two
Capsules can therefore carry different versions of the same Provider without
sharing mutable codec or Provider state. This keeps signature/origin
verification, semantic joining, plan validation, and Host activation as
separately testable phases.

`enginetailor.artifacts.ExecutionPlanEnvelope` now closes the pre-import Capsule
identity step for plan schemas V1--V5. It checks canonical JSON, recomputes the
semantic plan hash, validates the shared target/model-kind/provider topology,
and reconstructs the stable target identity without consulting the registered
model codecs. `verify_capsule()` derives the descriptor from this envelope;
an unknown external model can therefore be byte- and identity-verified before
publisher trust is established. Full `ExecutionPlan` parsing remains a later,
post-plugin-admission semantic check.

`resolve_signed_provider_capsule()` now implements the corresponding trusted
resolution order independently of the exporter prototype. It verifies the
signed Capsule descriptor and Capsule wheelhouse first; only then does it
verify/discover the signed plugin package, join the typed bootstrap, parse the
full ExecutionPlan with that explicit codec, and require exact Provider
support. It attaches the signed Provider package and exact locked wheelhouse to
the returned `CapsuleLoadSpec`; the bootstrap return value is diagnostic and
does not become ambient Host registration state.
Capsule trust failure is tested to prevent any target discovery call.

`admit_signed_provider_capsule()` closes the production handoff. It consumes
that resolved join, creates a `LocalRuntimeHost` with signed-Capsule enforcement
and external Provider trust roots, then calls `Host.load()`. The Host
independently re-verifies the Capsule signature and wheelhouse, re-verifies and
discovers the per-Capsule Provider package, rejoins its entrypoints, and only
then checks Provider support and constructs the engine. A failed load closes
the newly created Host. Wrong Host-side plugin trust and post-resolution byte
tampering are rejected before `supports()` or `create()` can run.

Commit `af0a23c4` joins this path to Catalog deployment. The public
`LocalSignedArtifactResolver` maps an immutable Catalog descriptor to explicit
operator-materialized local Capsule/model/statement/wheelhouse paths, rejects
symlinked or missing roots, requires V2 OCI provenance, joins the Catalog URI
exactly to `image_reference@digest`, and re-verifies the complete trust chain on
every resolution. The resulting signed `CapsuleLoadSpec` passes through
`CatalogDeploymentController` into the normal signed-Capsule-enforcing Host.
This is the first production resolver for pre-materialized artifacts. Commit
`6ccd7b78` adds its remote counterpart without introducing another trust
format. Release images now retain the exact Capsule and wheelhouse under
`/opt/enginetailor-release/` as well as remaining directly runnable. The
`SignedOciArtifactMaterializer` verifies the external signed V2 statement
before network access, independently inspects the exact OCI digest through an
explicitly configured BuildKit environment, extracts only the retained release
snapshot with a `type=local` exporter, verifies the Capsule descriptor and
wheel lock, and atomically publishes it into a digest-addressed local cache.
Cache hits are re-verified rather than trusted; corruption fails closed without
overwriting evidence. Per-digest process locks serialize concurrent fills, and
explicit garbage collection is retain-set driven and bounded by a
caller-supplied removal count. `OciSignedArtifactResolver` then reuses the same
local resolver and Host path, so cache and transport never become release
authorities. Commit `3d57780e` extends the authenticated ephemeral Registry
gate through private-CA BuildKit publication, remote digest inspection,
extraction, cache reuse, corruption rejection, bounded removal, fresh
re-materialization, and final supply-chain verification; it passes in 36.63
seconds. The expanded non-live plan/plugin/supply-chain/V2/V3
export/Catalog/Host regression is 230 passed, with ruff clean. No production
signing key, owner release, live two-SM100 qualification, or product WIN is
claimed, so M6 remains `in_progress`.

Commits `ae69ca04` and `44760ddd` remove the remaining in-process release-map
assumption. `SignedReleaseStatementResolver` is now the public discovery
boundary. Its compatibility map, durable local index, and HTTPS/Bearer client
all parse canonical bytes, verify the external Ed25519 publisher root, and join
the descriptor plus V2 OCI provenance to the exact Catalog entry before the
OCI materializer may perform Registry traffic. The durable index uses
`sha256(capsule_id)` as its only path key, atomic no-overwrite publication,
process locking, symlink rejection, bounded reads, and real readiness checks.
Its dependency-free ASGI authority exposes only authenticated, hash-addressed
GETs plus public liveness/readiness; the production entrypoint loads explicit
`KEY_ID=PEM_PATH` trust roots and an owner-only token file. Catalog and release
index now share one hardened ASGI process runtime for loopback/TLS listener
policy, private-key permissions, Uvicorn headers, and single-worker ownership
instead of duplicating service infrastructure. A real HTTP gate resolves the
same signed release through two Uvicorn restarts. Release-index attacks and
service gates pass 22 and 19 focused tests respectively; the expanded M6
impact regression is 259 passed with ruff clean. Target Agents still emit only
the signed release handoff and Capsule bytes; they do not generate this index,
HTTP authority, credential loader, or service lifecycle.

Export-V3 now admits `engine-provider` as shared platform infrastructure. The
portable contract binds the exact wheelhouse, canonical signed plugin-package
statement, publisher key id and trusted public-key fingerprint. Spec loading
verifies the explicit Ed25519 trust root and complete wheel lock before target
codec activation; qualification re-hashes and snapshots all three trust inputs
before its provider-admission smoke. The immutable bundle embeds the locked
wheelhouse and signed statement, but not an artifact-supplied authority key.
Its offline verifier uses `ExecutionPlanEnvelope` and non-executing package
inspection only. The generated provider launcher permits inspection and weight
checks, but `serve` and `generate` fail closed without
`resolve_signed_provider_capsule()` followed by `LocalRuntimeHost.load()`.
Tests cover valid explicit trust, an untrusted signature, wheel tampering, and
the absence of target imports or engine construction on unsigned paths. This
supersedes the earlier prototype audit; commit `94d2e35b` is M6 evidence.

The shared `engine-provider` profile is also target agnostic as of commit
`69274b03`: it no longer freezes Qwen/SGLang observed packages, source-SwiGLU
dependencies, or TP2 as platform semantics. Exact dependency closure comes
from the signed plugin wheelhouse, while provider name and parallel topology
come from the immutable ExecutionPlan. Commit `898fc5ab` further narrows this
profile to the plan wire format plus Runtime ABI/control-plane sources; it no
longer packages the local `serve_openai`, loader, graph, KV, or operator path.
The offline verifier uses its controller-owned `ExecutionPlanEnvelope` parser,
so plan inspection executes no Python from the unsigned bundle and does not
initialize the heavy Runtime package or target code.

The real-path integration gate builds and seals an Export-V3 bundle from the
actual Qwen3.5 plan and provider wheel, applies ephemeral test-only plugin and
Capsule signatures, rejects each wrong trust root, then resolves the correct
dual trust chain and completes `LocalRuntimeHost` load/unload with a fake engine
factory. This closes the mechanism, not the owner release: its qualification
receipt and keys are test fixtures, no production key is synthesized, and no
WIN is claimed. The related platform/target regression is 133 passed with one
optional-dependency skip. The next acceptance step remains owner-signed, live
unchanged schema-v4 qualification.

The owner-signing handoff is now executable rather than advisory. Ten focused
request tests cover the real Qwen3.5 target bytes, canonical/schema validation,
manifest and wheel tampering, wrong trust roots, unsafe/symlinked inputs,
wrong output placement, key-placeholder rejection, atomic no-overwrite
failure, CLI use, and absence of private-key residue. Together with the
existing supply-chain suite, 20 focused tests pass; the surrounding
Exporter/Provider/plugin/Capsule/Host impact regression is 111 passed. No
production key was generated or stored, so M6 remains `in_progress` pending
the owner-authorized release and live two-SM100 lifecycle gate.

The M6 authority transport now has one protocol owner. Catalog,
DeploymentPolicy, and ReplicaMembership previously repeated the same
dependency-free ASGI bearer authentication, liveness/readiness, canonical
snapshot reads, ETag/If-Match CAS, bounded-body/disconnect handling, and safe
response headers. `VersionedSnapshotAsgiApplication` owns that wire behavior;
the three domain adapters retain only their storage/schema/error bindings and
domain-specific validation/status mapping. This reduces the boundary from 711
to 402 lines while preserving the public classes and wire contract. The full
repository gate passes 1176 tests, 94 optional/hardware skips, and 37 subtests;
68 focused authority/export tests, real Uvicorn round trips, the reviewed base
projection, and generated-base smoke also pass. No oracle, authority state,
production key, owner release, or two-SM100 qualification changed, so M6
correctly remains `in_progress`.

## Progress discipline

1. Read this document and the JSON ledger before every platform change.
2. Keep one `current_milestone`; work must map to one of its acceptance items.
3. Update the ledger in the same change as material progress. A milestone may
   become `complete` only with linked code/tests/evidence.
4. Target experiments do not count as platform progress unless their mechanism
   is promoted through the public contract with cross-model validation.
5. Preserve compatibility adapters while callers migrate; do not add new
   ambient environment-variable planning paths.
6. Oracle semantics and target qualification authority remain unchanged.
7. Replan only when evidence invalidates a milestone dependency. Record the
   decision in this document and the ledger instead of silently changing the
   north star.

## Immediate implementation sequence

1. Continue the clean P1 census from the closed exact MoE-B M16 and DeepGEMM
   M16 lanes. The warmed synchronized B108 NCCL replacement now admits only an
   isolated P4 portfolio; the B32/B108 routed-MoE census now admits six exact
   A/B x8/x16-u2/x64 NCU lanes. All six routed-MoE symbols are now measured;
   The 8K/16K/32767 attention states are now closed as separate fixed-shape
   lanes. Evaluate only the admitted ABI-bound attention and bounded
   production-cache-keyed MoE portfolios under their unchanged service gates. Use
   communication-native evidence for NCCL rather than forcing a compute-kernel
   NCU interpretation, and never dispatch directly from aggregate percentages.
2. Qualify the resulting provider through Runtime Host and Capsule admission;
   add accelerated sampling and advanced decoding only by the same registered
   target-driven rule.
3. Keep M6 `in_progress` until catalog rollback, supply-chain verification,
   plugin conformance, and target-driven scale-out have machine-checked gates.
