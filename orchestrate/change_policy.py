"""Shared source-change policy for task preflight and the oracle guard.

The ordinary campaign worker path is for candidate code.  Judges and
measurement infrastructure remain owner-controlled: a task that intends to
change one of these files must be rejected before a worker slot or accelerator
lease is consumed.  The post-hoc guard imports the same classifier so dispatch
and verification cannot drift.

This is the single source of truth for whole-file protection on both the Mac
(MLX/Metal) and GPU (CUDA/serve) lines.  The pattern set is the union of both:
Mac measurement scripts (e.g. ``scripts/quiescent_metal_measure.py``) and the
GPU/serve stack (``scripts/measure_sglang.py``, ``scripts/probe_serve_path.py``, the
``orchestrate/**`` control plane, vendor import-shadow trees like ``torch/``).
"""

from __future__ import annotations

import fnmatch

from enginetailor.models import _manifest


# Exact paths + globs, matched against repository-relative POSIX paths.
# The union of the Mac and GPU/serve protected-path sets.
_GLOBAL_PATTERNS = (
    "enginetailor/harness.py",
    # Ordinary candidates cannot broaden the generated base or rewrite its checks.
    "enginetailor/substrate.py",
    "base-manifest.*",
    "scripts/make_base.sh",
    "docs/SUBSTRATE.md",
    "environments/requirements-substrate.txt",
    # Relocated readers/state still feed the trusted reference execution.
    "enginetailor/checkpoint.py",
    # Per-family relocated state and measurement semantics live in each family
    # manifest (enginetailor/models/<family>/family.py), appended below.
    "enginetailor/models/__init__.py",
    # Model lanes moved under enginetailor/models/<lane>/; the judge/measurement files
    # inside them keep whole-file protection at their new paths.
    "enginetailor/models/*/gate*.py",
    "enginetailor/models/*/bench*.py",
    "enginetailor/models/*/loader*.py",
    "enginetailor/models/*/reference*.py",
    "enginetailor/models/*/run.py",
    "enginetailor/models/*/run_*.py",
    "enginetailor/models/*/*_contract.py",
    "enginetailor/models/*/gemma*.py",
    "enginetailor/models/*/profile*.py",
    "enginetailor/models/*/tour*.py",
    "enginetailor/models/*/smoke*.py",
    "enginetailor/models/*/testdata/**",
    "enginetailor/__init__.py",
    "enginetailor/__main__.py",
    "enginetailor/bench_*.py",
    "enginetailor/profile.py",
    "enginetailor/profile_*.py",
    "enginetailor/roofline.py",
    "enginetailor/smoke.py",
    "enginetailor/gate.py",
    "enginetailor/gate_*.py",
    "enginetailor/loader_*.py",
    "enginetailor/run_*.py",
    "enginetailor/tour.py",
    "enginetailor/kv_cache.py",
    "enginetailor/loader.py",
    "enginetailor/perf_metrics.py",
    "scripts/measure_vllm.py",
    "scripts/measure_sglang.py",
    # Root-level site/user customization hooks shadow stdlib/third-party imports
    # before the gate reaches any judge code.
    "sitecustomize.py",
    "usercustomize.py",
    # Vendor import-shadow trees: a worker may consume but never rewrite these.
    "torch/**",
    "tokenizers/**",
    "transformers/**",
    "mlx/**",
    "mlx_lm/**",
    "safetensors/**",
    "scripts/bench_progress.sh",
    "scripts/progress_record.py",
    "scripts/probe_serve_path.py",
    "scripts/quiescent_metal_measure.py",
    "scripts/check_m4_packaging.py",
    "scripts/check_m4_packaging_confidence.py",
    "scripts/check_m4_reference.py",
    "scripts/audit_m4_closure.py",
    # Worker branches may consume but never rewrite the control plane. Changes
    # here require a separate owner-reviewed infrastructure landing.
    "orchestrate/**",
    "orchestrate/change_policy.py",
    "orchestrate/guard.py",
    "orchestrate/verify.sh",
    "orchestrate/verify_config.py",
    "orchestrate/acceptance_runner.py",
    "orchestrate/gate_registry.py",
    "AGENTS.md",
    "docs/PHILOSOPHY.md",
    "CLAUDE.md",
    # Judge inputs / fixtures — editing these moves the acceptance bar.
    "enginetailor/testdata/**",
    "tests/fixtures/**",
    "targets/qwen3-06b-m4-bf16/optimization-qa.json",
    "tests/test_gate*.py",
    "tests/test_perf_metrics.py",
)

# Per-family additions (relocated readers/state and family-specific
# measurement semantics). See enginetailor/models/<family>/family.py.
WHOLE_FILE_PATTERNS = _GLOBAL_PATTERNS + _manifest.protected_paths()


def is_whole_file_protected(path: str) -> bool:
    """Return whether *path* is trusted as an inseparable whole file."""

    # A new root-level Python/extension module can shadow stdlib or third-party
    # imports before the gate reaches any judge code.
    if "/" not in path and path.endswith((".py", ".so")):
        return True

    for pattern in WHOLE_FILE_PATTERNS:
        if fnmatch.fnmatch(path, pattern):
            return True
        if "**" in pattern:
            # ``fnmatch`` does not give ``**`` special path semantics.
            approximation = pattern.replace("/**", "/*").replace("**", "*")
            if fnmatch.fnmatch(path, approximation):
                return True
    return False
