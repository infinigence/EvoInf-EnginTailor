from __future__ import annotations

from enginetailor.runtime import DeploymentPolicy, LocalRuntimeHost
from tests.test_catalog_deployment_controller import _load_spec


def test_parallel_generations_have_distinct_health_and_metric_identity() -> None:
    spec = _load_spec("stable")

    class Engine:
        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    first = host.load_generation(spec, DeploymentPolicy(), "policy-1")
    second = host.load_generation(
        spec,
        DeploymentPolicy(max_queue_size=17),
        "policy-2",
    )

    assert first.generation == "policy-1"
    assert second.generation == "policy-2"
    assert host.loaded_generations() == (
        (spec.descriptor.capsule_id, "policy-1"),
        (spec.descriptor.capsule_id, "policy-2"),
    )
    snapshots = host.health_snapshot().engines
    assert tuple(item.generation for item in snapshots) == ("policy-1", "policy-2")

    metrics = host.prometheus_metrics()
    assert metrics.count('capsule_id="' + spec.descriptor.capsule_id + '"') == 6
    assert metrics.count('generation="policy-1"') == 3
    assert metrics.count('generation="policy-2"') == 3
    assert len(
        {
            line.split(" ", 1)[0]
            for line in metrics.splitlines()
            if line.startswith("enginetailor_runtime_")
        }
    ) == 6

    host.close()
