"""enginetailor — One Model One Engine.

A substrate for building the best inference engine for one specific
(model, hardware, workload) target. Trusted harness + reference oracle live
here; agents optimize per-target winners in a worktree.
"""

__all__ = [
    "CapabilitySnapshot",
    "ExecutionPlan",
    "RuntimeOptions",
    "PlanError",
    "TargetSpec",
    "assert_runtime_environment",
    "compile_execution_plan",
    "project_runtime_environment",
]


def __getattr__(name):
    # Keep the established public API, without requiring the full plan/compiler
    # module merely to import an independent target or the checkpoint reader.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(".engine_plan", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
