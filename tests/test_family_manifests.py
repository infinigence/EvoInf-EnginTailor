"""The per-family manifests are the single registration source.

Adding a family is its package plus its target; the control plane reads
``enginetailor/models/<family>/family.py`` instead of a central table.  Two
invariants protect that boundary: discovery must stay dependency-light (so the
gate registry, guard, change policy and exporter import it without torch/mlx),
and every manifest must be well-formed and uniquely registered.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

from enginetailor.models import _manifest

ROOT = Path(__file__).resolve().parents[1]


def test_discovery_does_not_import_heavy_dependencies():
    """A fresh interpreter blocks torch/mlx and must still build the tables."""
    program = (
        "import sys, importlib.abc\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "BLOCKED = {'torch', 'mlx', 'mlx_lm', 'transformers', 'safetensors'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError('blocked heavy import: ' + name)\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import orchestrate.change_policy\n"
        "import orchestrate.gate_registry as gate_registry\n"
        "import orchestrate.guard as guard\n"
        "from orchestrate.exporter import profiles\n"
        "assert gate_registry.GATES and guard.MODEL_SPECS and profiles.PROFILES\n"
        "leaked = [m for m in sys.modules if m.split('.')[0] in BLOCKED]\n"
        "assert not leaked, 'discovery imported ' + repr(leaked)\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_manifests_are_named_for_their_directory():
    found = {m.name for m in _manifest.family_manifests()}
    directories = {
        path.parent.name for path in (ROOT / "enginetailor/models").glob("*/family.py")
    }
    assert found == directories, "every family directory must ship a manifest"


def test_gate_modules_are_unique_across_families():
    seen: dict[str, str] = {}
    for manifest in _manifest.family_manifests():
        for module, _capability in manifest.gates:
            assert module not in seen, f"{module} registered twice"
            seen[module] = manifest.name


def test_registered_verification_sources_exist():
    for family in _manifest.family_manifests():
        assert family.gates, f"{family.name} has no acceptance gate"
        for module, capability in family.gates:
            for entry in (module, capability.smoke_module, capability.semantic_module):
                if entry:
                    source = ROOT.joinpath(*entry.split("."))
                    assert source.with_suffix(".py").is_file() or (source / "__init__.py").is_file(), entry
        for path, _functions in family.oracles:
            assert (ROOT / path).is_file(), path


def test_every_registered_family_resolves_its_loader():
    for spec in _manifest.model_families():
        module_name, _, attribute = spec.loader.partition(":")
        family_module = importlib.import_module(module_name)
        assert callable(getattr(family_module, attribute)), spec
        assert importlib.import_module(f"enginetailor.models.{spec.name}.model")
