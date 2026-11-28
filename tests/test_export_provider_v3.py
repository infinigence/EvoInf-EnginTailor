from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts.plugin_package import (
    PluginPackageManifest,
    SignedPluginPackageManifest,
    sign_plugin_package_manifest,
)
from enginetailor.runtime.abi import CURRENT_RUNTIME_ABI
from enginetailor.runtime.contracts import DeploymentPolicy, RuntimeContractError
from enginetailor.runtime.host import LocalRuntimeHost
from orchestrate.exporter.builder import _launcher_v3, build
from orchestrate.exporter.capsule import seal_bundle
from orchestrate.exporter.common import canonical_json_bytes, sha256_file
from orchestrate.exporter.contract import ExportError, load_spec, render_spec
from orchestrate.exporter.profiles import (
    profile,
    profile_descriptor,
    profile_for_source,
)
from orchestrate.exporter.qualification import (
    _api_smoke_script,
    _validate_api_smoke_script,
    _validate_execution_plan_receipt,
)
from orchestrate.exporter.source import resolve_commit
from orchestrate.exporter.supply_chain import (
    resolve_signed_provider_capsule,
    sign_capsule_supply_chain,
)
from orchestrate.exporter.verifier import _verify_provider_plugin_binding
from orchestrate.task_contract import compile_task_contract
from tests import test_export_engine as export_fixture

ROOT = Path(__file__).resolve().parents[1]
INPUTS = (
    ROOT / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1"
)
PLAN = INPUTS / "execution-plan.json"
_WHEELS = sorted((INPUTS / "wheelhouse").glob("*.whl"))
if not _WHEELS:  # capsule-admission fixture is not bundled in the public release
    import unittest as _ut
    raise _ut.SkipTest("capsule-admission-v1 wheelhouse fixture is not bundled")
WHEEL = _WHEELS[0]
PLAN_HASH = "cd49ef7e3114edd7e5b54da70d2d6ff5b45b7e767dadbd212382756df197ab39"


def _plugin() -> dict[str, str]:
    return {
        "wheel": str(WHEEL),
        "sha256": sha256_file(WHEEL),
        "distribution": "enginetailor-qwen35-sglang-tp2-provider",
        "version": "0.1.0",
        "module": "enginetailor_qwen35_sglang_tp2",
        "model_plan_attribute": "MODEL_PLAN",
        "engine_provider_attribute": "ENGINE_PROVIDER",
    }


def _script() -> str:
    return _api_smoke_script(
        ROOT,
        arch="qwen35_moe",
        model_dir=Path("/unused"),
        capacity=108,
        max_len=32768,
        served_model_name="qwen35-122b-a10b-fp8",
        execution_plan=PLAN,
        execution_plan_hash=PLAN_HASH,
        execution_mode="engine-provider",
        provider_plugin=_plugin(),
    )


def _provider_spec(
    tmp_path: Path,
    *,
    signer: Ed25519PrivateKey,
    trusted_key: Ed25519PrivateKey,
    repo: Path = ROOT,
    commit: str = "a" * 40,
    evidence: Path | None = None,
) -> Path:
    plan = json.loads(PLAN.read_bytes())
    target = plan["target_spec"]
    attributes = plan["capability_snapshot"]["attributes"]
    create_evidence = evidence is None
    evidence = tmp_path / "run" if evidence is None else evidence
    if create_evidence:
        evidence.mkdir()
    task_base = evidence / ".task-base"
    task = evidence / "TASK.md"
    task_contract = evidence / ".task-contract.json"
    result = evidence / "RESULT.md"
    if create_evidence:
        task_base.write_text("a" * 40 + "\n")
        task.write_text("fixture task\n")
        task_contract.write_text("{}\n")
        result.write_text("fixture result\n")

    plugin_manifest = PluginPackageManifest.from_json_bytes(
        (INPUTS / "plugin-package-manifest.json").read_bytes()
    )
    key_id = "fixture-provider-root"
    statement = tmp_path / "provider-plugin.signed.json"
    statement.write_bytes(
        sign_plugin_package_manifest(
            plugin_manifest,
            key_id=key_id,
            private_key=signer,
        ).to_json_bytes()
    )
    public_key = tmp_path / "provider-plugin-root.pem"
    public_key.write_bytes(
        trusted_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    output = tmp_path / "deploy" / "provider.toml"
    output.parent.mkdir()
    output.write_text(
        render_spec(
            output=output,
            name="fixture-provider",
            profile_name="engine-provider",
            repo=repo,
            commit=commit,
            main_ref="main",
            task_base=task_base,
            task=task,
            task_contract=task_contract,
            result=result,
            model=target["model"],
            hardware=target["hardware"],
            workload=target["workload"],
            precision=target["precision"],
            served_model_name=target["served_model_name"],
            gpu_name=attributes["device_name"],
            compute_capability=attributes["compute_capability"],
            cuda_version=attributes["cuda_runtime"],
            host="0.0.0.0",
            port=8000,
            capacity=target["capacity"],
            max_len=target["max_len"],
            model_mount="/models/model",
            receipt=tmp_path / "receipt.json",
            runtime_environment=plan["compatibility"]["runtime_environment"],
            execution_plan=PLAN,
            runtime_abi=CURRENT_RUNTIME_ABI,
            provider_plugin=WHEEL,
            provider_plugin_statement=statement,
            provider_plugin_trusted_key=public_key,
            provider_plugin_key_id=key_id,
            provider_plugin_distribution=plugin_manifest.distribution,
            provider_plugin_version=plugin_manifest.version,
            provider_plugin_module="enginetailor_qwen35_sglang_tp2",
            provider_model_plan_attribute="MODEL_PLAN",
            provider_engine_attribute="ENGINE_PROVIDER",
        )
    )
    return output


def test_provider_profile_freezes_external_execution_semantics() -> None:
    selected = profile("engine-provider")
    descriptor = profile_descriptor(selected)
    assert selected.execution_mode == "engine-provider"
    assert descriptor["schema_version"] == 2
    assert descriptor["execution_mode"] == "engine-provider"
    assert "enginetailor.models.qwen35.gate_sglang_tp2" in selected.gate_modules
    assert selected.model_types == ("*",)


def test_provider_api_smoke_is_canonical_and_never_builds_local_engine() -> None:
    script = _script()
    assert "Engine.from_plan" not in script
    assert "provider.create" not in script
    assert "require_engine_provider_support(provider,plan)" in script
    _validate_api_smoke_script(
        script,
        schema_version=3,
        arch="qwen35_moe",
        capacity=108,
        max_len=32768,
        served_model_name="qwen35-122b-a10b-fp8",
        expected_plan_hash=PLAN_HASH,
        execution_mode="engine-provider",
        provider_plugin=_plugin(),
    )
    with pytest.raises(ExportError, match="canonical lane"):
        _validate_api_smoke_script(
            script.replace(
                "require_engine_provider_support(provider,plan)",
                "assert provider.name",
            ),
            schema_version=3,
            arch="qwen35_moe",
            capacity=108,
            max_len=32768,
            served_model_name="qwen35-122b-a10b-fp8",
            expected_plan_hash=PLAN_HASH,
            execution_mode="engine-provider",
            provider_plugin=_plugin(),
        )


def test_provider_api_smoke_executes_without_starting_sglang() -> None:
    if importlib.util.find_spec("tokenizers") is None:
        pytest.skip("controller environment lacks the qualified HTTP dependencies")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", _script()],
        cwd=ROOT.parent,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines().count(
        "API SMOKE PASS provider-admission"
    ) == 1


def test_unsigned_provider_launcher_never_imports_or_constructs_target() -> None:
    launcher = _launcher_v3(execution_mode="engine-provider")
    compile(launcher, "<provider-launcher>", "exec")
    assert "Engine.from_plan" not in launcher
    assert "provider.create(" not in launcher
    assert "import_module" not in launcher
    assert "ExecutionPlanEnvelope" in launcher
    assert "resolve_signed_provider_capsule" in launcher
    assert "LocalRuntimeHost.load()" in launcher


def test_bundle_provider_inspection_is_non_executing_and_lock_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheelhouse = tmp_path / "bundle/plugins/wheelhouse"
    wheelhouse.mkdir(parents=True)
    copied_wheel = wheelhouse / WHEEL.name
    shutil.copyfile(WHEEL, copied_wheel)
    manifest = PluginPackageManifest.from_json_bytes(
        (INPUTS / "plugin-package-manifest.json").read_bytes()
    )
    signed = SignedPluginPackageManifest(
        manifest=manifest,
        key_id="test-provider-owner",
        signature=base64.b64encode(bytes(64)).decode(),
    )
    statement = tmp_path / "bundle/config/provider-plugin.json"
    statement.parent.mkdir(parents=True)
    statement.write_bytes(signed.to_json_bytes())
    semantic = {
        "sha256": sha256_file(copied_wheel),
        "statement_sha256": sha256_file(statement),
        "trusted_key_sha256": "1" * 64,
        "key_id": signed.key_id,
        "distribution": manifest.distribution,
        "version": manifest.version,
        "module": "enginetailor_qwen35_sglang_tp2",
        "model_plan_attribute": "MODEL_PLAN",
        "engine_provider_attribute": "ENGINE_PROVIDER",
    }
    binding = {
        "statement_path": "config/provider-plugin.json",
        "wheelhouse_path": "plugins/wheelhouse",
        "wheel_filename": copied_wheel.name,
        **semantic,
    }
    records = {
        "config/provider-plugin.json": {"sha256": sha256_file(statement)},
        f"plugins/wheelhouse/{copied_wheel.name}": {
            "sha256": sha256_file(copied_wheel)
        },
    }
    receipt = {
        "provider_plugin": {
            "wheel_path": "provider-plugin-wheelhouse/" + copied_wheel.name,
            "wheelhouse_path": "provider-plugin-wheelhouse",
            "statement_path": "provider-plugin.signed.json",
            "trusted_key_path": "provider-plugin-trusted-key.pem",
            **semantic,
        }
    }
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda _name: pytest.fail("bundle inspection imported target code"),
    )
    _verify_provider_plugin_binding(
        tmp_path / "bundle",
        {"provider_plugin": binding},
        records,
        {"provider_plugin": semantic},
        receipt,
        profile("engine-provider"),
    )

    copied_wheel.write_bytes(copied_wheel.read_bytes() + b"tamper")
    with pytest.raises(ExportError, match="wheel differs|wheelhouse differs"):
        _verify_provider_plugin_binding(
            tmp_path / "bundle",
            {"provider_plugin": binding},
            records,
            {"provider_plugin": semantic},
            receipt,
            profile("engine-provider"),
        )


def test_provider_export_contract_requires_a_valid_explicit_trust_root(
    tmp_path: Path,
) -> None:
    signing_key = Ed25519PrivateKey.generate()
    spec = load_spec(
        _provider_spec(
            tmp_path,
            signer=signing_key,
            trusted_key=signing_key,
        )
    )
    assert spec.data["provider_plugin"]["key_id"] == "fixture-provider-root"
    assert spec.provider_plugin == WHEEL.resolve()


def test_provider_export_contract_rejects_an_untrusted_signature(
    tmp_path: Path,
) -> None:
    with pytest.raises(ExportError, match="signed provider plugin admission failed"):
        load_spec(
            _provider_spec(
                tmp_path,
                signer=Ed25519PrivateKey.generate(),
                trusted_key=Ed25519PrivateKey.generate(),
            )
        )


def test_provider_receipt_revalidation_stays_non_executing(tmp_path: Path) -> None:
    signing_key = Ed25519PrivateKey.generate()
    spec = load_spec(
        _provider_spec(
            tmp_path,
            signer=signing_key,
            trusted_key=signing_key,
        )
    )
    sidecar = spec.receipt.parent / "execution-plan.json"
    sidecar.write_bytes(PLAN.read_bytes())
    plan = _validate_execution_plan_receipt(
        spec,
        {
            "execution_plan": {
                "plan_hash": PLAN_HASH,
                "sha256": sha256_file(sidecar),
            }
        },
    )
    assert type(plan).__name__ == "ExecutionPlanEnvelope"


def _sealed_provider_capsule(
    tmp_path: Path,
    *,
    plugin_key: Ed25519PrivateKey,
) -> tuple[Path, object, object]:
    fixture_root = tmp_path / "fixture"
    fixture_root.mkdir()
    helper = export_fixture.ExportEngineTests(methodName="runTest")
    repo, run = helper._repo(fixture_root, profile_name="engine-provider")
    selected = profile_for_source(
        "engine-provider",
        schema_version=3,
        source_exists=lambda _path: True,
    )
    for relative in selected.source_files:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        source = ROOT / relative
        if source.is_file():
            shutil.copyfile(source, path)
        elif not path.exists():
            path.write_text(
                f'"""fixture {relative}"""\n'
                if path.suffix == ".py"
                else f"// fixture {relative}\n"
            )
    (repo / "enginetailor/gate_qwen35_sglang_tp2.py").write_text(
        "print('GATE PASS — fixture')\n"
    )
    helper._git(repo, "add", "enginetailor")
    helper._git(repo, "commit", "-m", "provider runtime closure")
    commit = resolve_commit(repo, "main")

    plan_value = json.loads(PLAN.read_bytes())
    target = plan_value["target_spec"]
    task = (
        export_fixture.TASK.replace("Fixture-1B", target["model"])
        .replace("Fixture GPU sm_100", target["hardware"])
        .replace("service concurrency=4 max_len=256", target["workload"])
        .replace("gate_module: enginetailor.models.llama.gate", "gate_module: enginetailor.models.qwen35.gate_sglang_tp2")
        .replace(
            'gate_command: "python -m enginetailor.models.llama.gate 128"',
            'gate_command: "ENGINETAILOR_PREFILL_GEMM=fp8 python -m '
            'enginetailor.models.qwen35.gate_sglang_tp2 '
            '--fp8-baseline-attr=sglang_checkpoint_native_block_fp8"',
        )
        .replace("precision: bf16", "precision: fp8")
        .replace(
            "fp8_baseline_attr:\n",
            "fp8_baseline_attr: sglang_checkpoint_native_block_fp8\n",
        )
    )
    (run / "TASK.md").write_text(task)
    compiled = compile_task_contract(run / "TASK.md", strict=True, repo_root=repo)
    (run / ".task-contract.json").write_bytes(canonical_json_bytes(compiled))

    contract_root = tmp_path / "contract"
    contract_root.mkdir()
    spec_path = _provider_spec(
        contract_root,
        signer=plugin_key,
        trusted_key=plugin_key,
        repo=repo,
        commit=commit,
        evidence=run,
    )
    receipt_path = helper._receipt(spec_path)
    loaded = load_spec(spec_path)
    receipt_root = receipt_path.parent
    plan_sidecar = receipt_root / "execution-plan.json"
    plan_sidecar.write_bytes(PLAN.read_bytes())
    receipt_wheelhouse = receipt_root / "provider-plugin-wheelhouse"
    shutil.copytree(WHEEL.parent, receipt_wheelhouse)
    statement_sidecar = receipt_root / "provider-plugin.signed.json"
    if loaded.provider_plugin_statement != statement_sidecar:
        shutil.copyfile(loaded.provider_plugin_statement, statement_sidecar)
    shutil.copyfile(
        loaded.provider_plugin_trusted_key,
        receipt_root / "provider-plugin-trusted-key.pem",
    )
    receipt = json.loads(receipt_path.read_bytes())
    receipt["schema_version"] = 3
    receipt["runtime_abi"] = CURRENT_RUNTIME_ABI.to_dict()
    receipt["target"] = loaded.data["target"]
    receipt["runtime"] = {
        "profile": "engine-provider",
        "arch": target["arch"],
        "environment": plan_value["compatibility"]["runtime_environment"],
        "jit_policy": "runtime",
    }
    receipt["environment"]["hardware"] = {
        "gpu_name": "NVIDIA SM100",
        "gpu_capability": [10, 0],
        "torch_cuda": "13.0",
    }
    hardware_log = receipt_root / receipt["checks"]["hardware"]["log"]
    hardware_log.write_text(
        json.dumps(receipt["environment"]["hardware"], sort_keys=True)
        + "\nHARDWARE PASS\n"
    )
    hardware_log_sha256 = sha256_file(hardware_log)
    receipt["checks"]["hardware"]["output_sha256"] = hardware_log_sha256
    receipt["checks"]["hardware"]["log_sha256"] = hardware_log_sha256
    hardware_log = receipt_root / "logs/hardware.log"
    hardware_log.write_text(
        json.dumps(receipt["environment"]["hardware"], sort_keys=True)
        + "\nHARDWARE PASS\n"
    )
    receipt["checks"]["hardware"]["output_sha256"] = sha256_file(hardware_log)
    receipt["checks"]["hardware"]["log_sha256"] = sha256_file(hardware_log)
    binding = loaded.data["provider_plugin"]
    provider_metadata = {
        name: binding[name]
        for name in (
            "sha256",
            "distribution",
            "version",
            "module",
            "model_plan_attribute",
            "engine_provider_attribute",
        )
    }
    receipt["checks"]["api_smoke"]["argv"] = [
        sys.executable,
        "-I",
        "-c",
        _api_smoke_script(
            repo / "fixture-worktree",
            arch=target["arch"],
            model_dir=Path("/models/model"),
            capacity=target["capacity"],
            max_len=target["max_len"],
            served_model_name=target["served_model_name"],
            execution_plan=plan_sidecar,
            execution_plan_hash=PLAN_HASH,
            execution_mode="engine-provider",
            provider_plugin={
                "wheel": str(receipt_wheelhouse / WHEEL.name),
                **provider_metadata,
            },
        ),
    ]
    receipt["execution_plan"] = {
        "plan_hash": PLAN_HASH,
        "sha256": sha256_file(plan_sidecar),
    }
    receipt["provider_plugin"] = {
        "wheel_path": "provider-plugin-wheelhouse/" + WHEEL.name,
        "wheelhouse_path": "provider-plugin-wheelhouse",
        "statement_path": "provider-plugin.signed.json",
        "trusted_key_path": "provider-plugin-trusted-key.pem",
        **{
            name: binding[name]
            for name in (
                "sha256",
                "statement_sha256",
                "trusted_key_sha256",
                "key_id",
                "distribution",
                "version",
                "module",
                "model_plan_attribute",
                "engine_provider_attribute",
            )
        },
    }
    receipt_path.write_bytes(canonical_json_bytes(receipt))
    bundle = build(
        load_spec(spec_path, require_receipt=True),
        tmp_path / "provider-bundle",
        validate_control=False,
        import_check=True,
    )
    capsule = seal_bundle(bundle, tmp_path / "provider-capsule")
    signed_plugin = SignedPluginPackageManifest.from_json_bytes(
        loaded.provider_plugin_statement.read_bytes()
    )
    return capsule, signed_plugin, plugin_key.public_key()


def test_real_provider_capsule_reaches_local_runtime_host_after_both_trust_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin_key = Ed25519PrivateKey.generate()
    capsule, signed_plugin, plugin_public_key = _sealed_provider_capsule(
        tmp_path,
        plugin_key=plugin_key,
    )
    capsule_wheelhouse = tmp_path / "capsule-wheelhouse"
    capsule_wheelhouse.mkdir()
    (capsule_wheelhouse / "runtime-1.0-py3-none-any.whl").write_bytes(b"runtime")
    capsule_key = Ed25519PrivateKey.generate()
    signed_capsule = sign_capsule_supply_chain(
        capsule,
        wheelhouse=capsule_wheelhouse,
        oci_digest="sha256:" + "e" * 64,
        key_id="test-capsule-owner",
        private_key=capsule_key,
    )

    installed = tmp_path / "installed-provider"
    installed.mkdir()
    with zipfile.ZipFile(WHEEL) as archive:
        archive.extractall(installed)
    monkeypatch.syspath_prepend(str(installed))
    for module_name in tuple(sys.modules):
        if module_name == "enginetailor_qwen35_sglang_tp2" or module_name.startswith(
            "enginetailor_qwen35_sglang_tp2."
        ):
            monkeypatch.delitem(sys.modules, module_name)
    importlib.invalidate_caches()
    from enginetailor import engine_plan as engine_plan_registry

    monkeypatch.delitem(
        engine_plan_registry._REGISTERED_ARCH_PLANS,
        "qwen35_moe",
        raising=False,
    )
    monkeypatch.delitem(
        engine_plan_registry._REGISTERED_ARCH_READERS,
        "qwen35_moe",
        raising=False,
    )

    common = {
        "capsule": capsule,
        "model_dir": tmp_path / "weights",
        "signed": signed_capsule,
        "wheelhouse": capsule_wheelhouse,
        "signed_plugin": signed_plugin,
        "plugin_wheelhouse": WHEEL.parent,
    }
    with pytest.raises(ExportError, match="Capsule supply-chain verification failed"):
        resolve_signed_provider_capsule(
            **common,
            trust_store={"test-capsule-owner": Ed25519PrivateKey.generate().public_key()},
            plugin_trust_store={"fixture-provider-root": plugin_public_key},
        )
    with pytest.raises(ExportError, match="Provider Capsule admission failed"):
        resolve_signed_provider_capsule(
            **common,
            trust_store={"test-capsule-owner": capsule_key.public_key()},
            plugin_trust_store={
                "fixture-provider-root": Ed25519PrivateKey.generate().public_key()
            },
        )
    load_contract, bootstrap = resolve_signed_provider_capsule(
        **{
            name: value
            for name, value in common.items()
            if name not in {"signed_plugin", "plugin_wheelhouse"}
        },
        trust_store={"test-capsule-owner": capsule_key.public_key()},
        plugin_trust_store={"fixture-provider-root": plugin_public_key},
    )

    class FakeProviderEngine:
        def configure_deployment(self, policy: DeploymentPolicy) -> None:
            self.policy = policy

        def generate_tokens(self, _prompt: str, _max_tokens: int):
            yield "ok", "stop"

        def close(self) -> None:
            self.closed = True

    bootstrap.engine_provider._engine_factory = (
        lambda _plan, _model_dir: FakeProviderEngine()
    )
    untrusted_host = LocalRuntimeHost(
        runtime_abi=CURRENT_RUNTIME_ABI,
        supply_chain_trust_store={
            "test-capsule-owner": capsule_key.public_key()
        },
        provider_plugin_trust_store={
            "fixture-provider-root": Ed25519PrivateKey.generate().public_key()
        },
        require_signed_capsules=True,
    )
    with pytest.raises(RuntimeContractError, match="Provider package verification"):
        untrusted_host.load(load_contract, DeploymentPolicy())
    untrusted_host.close()
    host = LocalRuntimeHost(
        runtime_abi=CURRENT_RUNTIME_ABI,
        supply_chain_trust_store={
            "test-capsule-owner": capsule_key.public_key()
        },
        provider_plugin_trust_store={"fixture-provider-root": plugin_public_key},
        require_signed_capsules=True,
    )
    instance = host.load(load_contract, DeploymentPolicy())
    assert instance.identity.plan_hash == PLAN_HASH
    assert instance.identity.model == "Qwen/Qwen3.5-122B-A10B-FP8"
    assert host.unload(instance.identity.capsule_id)
    host.close()
