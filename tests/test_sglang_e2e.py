from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrate.ecosystem_snapshot import (
    EcosystemSnapshot, EcosystemSnapshotError, load_snapshot, write_snapshot,
)
from orchestrate.optimization_intake import (
    ArtifactPin,
    OptimizationIntake,
    OptimizationIntakeError,
    load_intake,
    write_intake,
)
from orchestrate.sglang_e2e_contract import (
    FilePin,
    SGLangE2EError,
    SGLangE2EManifest,
    load_manifest,
    preflight_manifest,
    write_manifest,
)
from orchestrate.sglang_e2e_runner import run_manifest


def _git(repository: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr or result.stdout)
    return result.stdout.strip()


def _repository(path: Path) -> tuple[str, str]:
    path.mkdir()
    _git(path, "init", "--initial-branch=main")
    _git(path, "config", "user.name", "EngineTailor Test")
    _git(path, "config", "user.email", "enginetailor@example.invalid")
    package = path / "sglang"
    package.mkdir()
    (package / "__init__.py").write_text("__version__ = '0.test'\n")
    _git(path, "add", "sglang/__init__.py")
    _git(path, "commit", "-m", "base")
    base = _git(path, "rev-parse", "HEAD")
    return base, _git(path, "rev-parse", "HEAD")


def _candidate_repository(path: Path, baseline: Path) -> tuple[str, str]:
    result = subprocess.run(
        ["git", "clone", "--quiet", str(baseline), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr or result.stdout)
    _git(path, "config", "user.name", "EngineTailor Test")
    _git(path, "config", "user.email", "enginetailor@example.invalid")
    base = _git(path, "rev-parse", "HEAD")
    (path / "sglang" / "candidate.py").write_text("ENABLED = True\n")
    _git(path, "add", "sglang/candidate.py")
    _git(path, "commit", "-m", "candidate")
    return base, _git(path, "rev-parse", "HEAD")


def _tool(path: Path, name: str, body: str) -> Path:
    destination = path / name
    destination.write_text(body)
    return destination


class FakeSGLangTarget:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.baseline_root = self.root / "baseline"
        self.candidate_root = self.root / "candidate"
        self.kernel_root = self.root / "kernel"
        self.baseline_base, self.baseline_revision = _repository(self.baseline_root)
        self.candidate_base, self.candidate_revision = _candidate_repository(
            self.candidate_root, self.baseline_root
        )
        self.kernel_base, self.kernel_revision = _repository(self.kernel_root)
        self.control = self.root / "control"
        self.control.mkdir()
        self.python = str(Path(sys.executable).resolve(strict=True))
        self.server = _tool(
            self.control,
            "server.py",
            "import http.server, os\n"
            "address = ('127.0.0.1', int(os.environ['PORT']))\n"
            "server = http.server.ThreadingHTTPServer("
            "address, http.server.SimpleHTTPRequestHandler)\n"
            "server.serve_forever()\n",
        )
        self.gate = _tool(self.control, "gate.py", "print('GATE PASS — fake')\n")
        self.control_gate = _tool(
            self.control, "control.py", "print('CONTROL PASS — convicted')\n"
        )
        self.bench = _tool(
            self.control,
            "bench.py",
            "import json, os\n"
            "value = 100.0 if os.environ['ENGINETAILOR_RUNTIME_VARIANT'] == 'baseline' else 90.0\n"
            "payload = {'metrics': {'latency_ms': value}, 'correct': True}\n"
            "print(json.dumps(payload, sort_keys=True))\n",
        )
        sglang_target = {
            "model": "acme/model",
            "model_revision": "3" * 40,
            "runtime": "sglang",
            "runtime_revision": self.baseline_revision,
            "accelerator": "test-gpu",
            "accelerator_count": 1,
            "compute_capability": "sm-test",
            "cuda_version": "test",
            "precision": "bf16",
            "workload": "fake-p8-o2-c1@sha256:" + "4" * 64,
            "architecture_features": ["mha"],
        }
        discovery_target = {
            key: sglang_target[key]
            for key in (
                "model",
                "model_revision",
                "runtime",
                "runtime_revision",
                "accelerator",
                "accelerator_count",
                "precision",
                "workload",
                "architecture_features",
            )
        }
        discovery_target["hardware_features"] = [
            f"compute-capability={sglang_target['compute_capability']}"
        ]
        discovery_target["software_stack"] = [
            f"cuda={sglang_target['cuda_version']}"
        ]
        snapshot_data = {
            "schema_version": 2,
            "kind": "enginetailor.ecosystem-snapshot",
            "generated_at": "2026-08-01T00:00:00Z",
            "expires_at": "2026-08-08T00:00:00Z",
            "coverage": "complete",
            "target": discovery_target,
            "queries": ["official fake kernel"],
            "candidates": [
                {
                    "id": "fake-kernel",
                    "name": "Fake kernel",
                    "repository": "https://github.com/example/fake-kernel",
                    "revision": self.kernel_revision,
                    "role": "kernel_library",
                    "license_spdx": "MIT",
                    "fit_status": "plausible",
                    "mechanisms": ["fake"],
                    "support_claims": ["test fixture"],
                    "evidence_urls": ["https://github.com/example/fake-kernel"],
                    "risks": [],
                }
            ],
        }
        self.snapshot_path = self.root / "ecosystem.json"
        write_snapshot(
            self.snapshot_path,
            EcosystemSnapshot.from_dict(snapshot_data),
        )
        self.review_evidence = self.root / "ecosystem-review.md"
        self.review_evidence.write_text("Fixture candidate reviewed for a bounded trial.\n")
        self.intake_path = self.root / "optimization-intake.json"
        intake_data = {
            "schema_version": 1,
            "kind": "enginetailor.optimization-intake",
            "target": discovery_target,
            "snapshots": [
                {
                    "stage": "broad",
                    **ArtifactPin.from_path(self.snapshot_path).to_dict(),
                }
            ],
            "reviewed_at": "2026-08-02T00:00:00Z",
            "decisions": [
                {
                    "candidate_id": "fake-kernel",
                    "status": "admitted_for_trial",
                    "reason": "Primary evidence is plausible; run a bounded local trial.",
                    "evidence": [ArtifactPin.from_path(self.review_evidence).to_dict()],
                }
            ],
        }
        write_intake(
            self.intake_path,
            OptimizationIntake.from_dict(intake_data, validate_artifacts=True),
        )
        self.data = {
            "schema_version": 2,
            "kind": "enginetailor.sglang-e2e-target",
            "target": {
                "id": "fake-sglang-e2e",
                **sglang_target,
                "weights_identity": "manifest-sha256:" + "5" * 64,
                "primary_metric": "latency_ms",
                "metric_direction": "lower",
                "min_relative_gain": 0.05,
            },
            "optimization_intake": FilePin.from_path(self.intake_path).to_dict(),
            "repositories": [
                {
                    "name": "sglang-baseline",
                    "role": "runtime",
                    "variant": "baseline",
                    "root": str(self.baseline_root),
                    "base_revision": self.baseline_base,
                    "revision": self.baseline_revision,
                    "allowed_change_paths": [],
                    "discovery_candidate_id": "",
                },
                {
                    "name": "sglang-candidate",
                    "role": "runtime",
                    "variant": "candidate",
                    "root": str(self.candidate_root),
                    "base_revision": self.candidate_base,
                    "revision": self.candidate_revision,
                    "allowed_change_paths": ["sglang/candidate.py"],
                    "discovery_candidate_id": "",
                },
                {
                    "name": "fake-kernel",
                    "role": "kernel_library",
                    "variant": "shared",
                    "root": str(self.kernel_root),
                    "base_revision": self.kernel_base,
                    "revision": self.kernel_revision,
                    "allowed_change_paths": [],
                    "discovery_candidate_id": "fake-kernel",
                },
            ],
            "runtimes": {
                "baseline": self._runtime(self.baseline_root, 18761),
                "candidate": self._runtime(self.candidate_root, 18762),
            },
            "gate": self._command(self.gate, timeout=10.0),
            "negative_control": self._command(self.control_gate, timeout=10.0),
            "benchmark": {
                "command": self._command(self.bench, timeout=10.0),
                "repeats": 3,
                "metric_key": "metrics.latency_ms",
                "correctness_key": "correct",
            },
        }

    def _command(
        self,
        script: Path,
        *,
        timeout: float,
        env: dict[str, str] | None = None,
    ) -> dict[str, object]:
        return {
            "argv": [self.python, str(script)],
            "cwd": str(self.control),
            "env": env or {},
            "inherit_env": [],
            "timeout_seconds": timeout,
        }

    def _runtime(self, repository: Path, port: int) -> dict[str, object]:
        return {
            "python_executable": self.python,
            "command": self._command(
                self.server,
                timeout=30.0,
                env={"PORT": str(port), "PYTHONPATH": str(repository)},
            ),
            "health_url": f"http://127.0.0.1:{port}/",
            "ready_timeout_seconds": 10.0,
            "shutdown_timeout_seconds": 5.0,
            "import_assertions": [
                {
                    "module": "sglang",
                    "expected_root": str(repository),
                    "expected_version": "0.test",
                }
            ],
            "artifact_pins": [],
        }

    def manifest(self, data: dict[str, object] | None = None) -> SGLangE2EManifest:
        return SGLangE2EManifest.from_dict(self.data if data is None else data)


def test_full_e2e_runner_checks_sources_imports_gate_control_and_win_bar(
    tmp_path: Path,
) -> None:
    target = FakeSGLangTarget(tmp_path)
    manifest = target.manifest()
    manifest_path = tmp_path / "manifest.json"
    digest = write_manifest(manifest_path, manifest)

    loaded = load_manifest(manifest_path, expected_sha256=digest)
    preflight = preflight_manifest(loaded, environ={})
    receipt = run_manifest(loaded, environ={})

    assert preflight["optimization_intake"]["admitted_for_trial"] == ["fake-kernel"]
    assert len(preflight["repositories"]) == 3
    assert preflight["imports"]["candidate"][0]["origin"].startswith(
        str(target.candidate_root)
    )
    assert receipt["baseline"]["samples"] == [100.0, 100.0, 100.0]
    assert receipt["candidate"]["samples"] == [90.0, 90.0, 90.0]
    assert receipt["relative_gain"] == pytest.approx(0.1)
    assert receipt["verdict"] == "WIN"
    assert receipt["candidate"]["negative_control"]["returncode"] == 0


def test_preflight_rejects_site_package_or_wrong_worktree_import(tmp_path: Path) -> None:
    target = FakeSGLangTarget(tmp_path)
    data = copy.deepcopy(target.data)
    data["runtimes"]["candidate"]["import_assertions"][0]["expected_root"] = str(
        target.baseline_root
    )
    manifest = target.manifest(data)

    with pytest.raises(SGLangE2EError, match="imported from"):
        preflight_manifest(manifest, environ={})


def test_preflight_rejects_committed_diff_outside_allowlist(tmp_path: Path) -> None:
    target = FakeSGLangTarget(tmp_path)
    data = copy.deepcopy(target.data)
    data["repositories"][1]["allowed_change_paths"] = []
    manifest = target.manifest(data)

    with pytest.raises(SGLangE2EError, match="outside contract"):
        preflight_manifest(manifest, environ={})


def test_execution_cannot_reference_unreviewed_discovery_candidate(tmp_path: Path) -> None:
    target = FakeSGLangTarget(tmp_path)
    intake_data = json.loads(target.intake_path.read_text())
    intake_data["decisions"][0]["status"] = "rejected"
    intake_data["decisions"][0]["evidence"] = []
    replacement = target.root / "unreviewed.json"
    write_intake(
        replacement,
        OptimizationIntake.from_dict(intake_data, validate_artifacts=True),
    )
    data = copy.deepcopy(target.data)
    data["optimization_intake"] = FilePin.from_path(replacement).to_dict()

    with pytest.raises(SGLangE2EError, match="not admitted for trial"):
        target.manifest(data)


def test_adapter_rejects_stale_generic_intake(tmp_path: Path) -> None:
    target = FakeSGLangTarget(tmp_path)
    intake_data = json.loads(target.intake_path.read_text())
    intake_data["reviewed_at"] = "2026-08-09T00:00:00Z"
    replacement = target.root / "stale-intake.json"
    # Intake policy itself rejects the stale review before the adapter can own
    # or duplicate that policy.
    with pytest.raises(OptimizationIntakeError, match="validity window"):
        write_intake(
            replacement,
            OptimizationIntake.from_dict(intake_data, validate_artifacts=True),
        )


def test_adapter_rejects_intake_pin_drift(tmp_path: Path) -> None:
    target = FakeSGLangTarget(tmp_path)
    data = copy.deepcopy(target.data)
    data["optimization_intake"]["sha256"] = "0" * 64

    with pytest.raises(SGLangE2EError, match="file pin mismatch"):
        target.manifest(data)


def test_command_contract_rejects_shell_indirection(tmp_path: Path) -> None:
    target = FakeSGLangTarget(tmp_path)
    shell = Path("/bin/sh").resolve(strict=True)
    data = copy.deepcopy(target.data)
    data["gate"]["argv"] = [str(shell), "-c", "echo GATE PASS"]

    with pytest.raises(SGLangE2EError, match="direct argv"):
        target.manifest(data)


@pytest.mark.parametrize("reader,error,label", [
    (load_snapshot, EcosystemSnapshotError, "ecosystem snapshot"),
    (load_intake, OptimizationIntakeError, "optimization intake"),
    (load_manifest, SGLangE2EError, "manifest"),
])
def test_pinned_json_preserves_format_errors_and_checks_digest_first(tmp_path, reader, error, label):
    path = tmp_path / "malformed.json"
    path.write_bytes(b"\xff")
    with pytest.raises(error, match=f"{label} SHA-256 mismatch"):
        reader(path, expected_sha256="0" * 64)
    with pytest.raises(error, match=f"invalid {label} JSON"):
        reader(path)
