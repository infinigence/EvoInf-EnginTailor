from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enginetailor.models.qwen35 import gate_sglang_tp2 as gate
from orchestrate.gate_registry import validate_invocation


def _reference() -> dict:
    tokens = gate.TEACHER_BATCH_SIZE * gate.TEACHER_GENERATION_STEPS
    top_ids = list(range(1000, 1000 + tokens))
    top_values = [-float(index) / 100 for index in range(tokens)]
    prefix_outputs = [[21, 22], [31, 32]]
    return {
        "schema_version": gate.REFERENCE_SCHEMA_VERSION,
        "kind": "enginetailor.qwen35-sglang-tp2-reference",
        "identity": {
            "model_revision": gate.MODEL_REVISION,
            "sglang_base_commit": gate.BASE_SGLANG_COMMIT,
            "sglang_capture_commit": gate.BASE_SGLANG_COMMIT,
            "reference_backend": gate.NATIVE_ORACLE,
            "parity_backend": gate.PARITY_BACKEND,
            "tp_size": 2,
            "kv_cache_dtype": "bf16",
            "checkpoint_manifest_sha256": gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256,
        },
        "inputs": {
            "teacher_forced_ids": [
                list(range(row, row + gate.TEACHER_PROMPT_TOKENS))
                for row in range(gate.TEACHER_BATCH_SIZE)
            ],
            "teacher_continuation_ids": [
                top_ids[start : start + gate.TEACHER_GENERATION_STEPS]
                for start in range(0, tokens, gate.TEACHER_GENERATION_STEPS)
            ],
            "paris_ids": [1, 2, 3],
            "paris_max_new_tokens": 2,
            "prefix_batch_ids": [[4, 5], [4, 6]],
            "prefix_max_new_tokens": 2,
        },
        "native_teacher_top1_ids": copy.deepcopy(top_ids),
        "expected": {
            "teacher_forced": {
                "batch_size": gate.TEACHER_BATCH_SIZE,
                "prompt_tokens": gate.TEACHER_PROMPT_TOKENS,
                "teacher_steps": gate.TEACHER_GENERATION_STEPS,
                "top1_ids": top_ids,
                "top1_logprobs": top_values,
            },
            "paris": {"output_ids": [10, 11], "text": "Paris"},
            "prefix_batch": {
                "batch_output_ids": prefix_outputs,
                "sequential_output_ids": copy.deepcopy(prefix_outputs),
                "batch_teacher_top1": [[101, 102], [103, 104]],
                "sequential_teacher_top1": [[101, 102], [103, 104]],
                "prefix_reuse_teacher_top1": [[101, 102], [103, 104]],
                "shared_prefix_length": 1,
            },
        },
        "backend_reference": {
            "teacher_forced": {
                "batch_size": gate.TEACHER_BATCH_SIZE,
                "prompt_tokens": gate.TEACHER_PROMPT_TOKENS,
                "teacher_steps": gate.TEACHER_GENERATION_STEPS,
                "top1_ids": copy.deepcopy(top_ids),
                "top1_logprobs": copy.deepcopy(top_values),
                "sequential_top1_ids": copy.deepcopy(top_ids),
                "sequential_top1_logprobs": copy.deepcopy(top_values),
            },
            "paris": {"output_ids": [10, 11], "text": "Paris"},
            "prefix_batch": {
                "batch_output_ids": copy.deepcopy(prefix_outputs),
                "sequential_output_ids": copy.deepcopy(prefix_outputs),
                "batch_teacher_top1": [[101, 102], [103, 104]],
                "sequential_teacher_top1": [[101, 102], [103, 104]],
                "prefix_reuse_teacher_top1": [[101, 102], [103, 104]],
                "shared_prefix_length": 1,
            },
        },
        "parity_runtime_artifacts": [
            {"path": "/trusted/libnccl.so", "size": 1, "sha256": "b" * 64}
        ],
    }


class SGLangTp2GateTests(unittest.TestCase):
    def test_server_measurement_prefix_is_argument_safe(self):
        command = ["python", "-m", "sglang.launch_server"]
        self.assertEqual(
            gate._apply_command_prefix(
                command, ["ncu", "--target-processes", "all"]
            ),
            ["ncu", "--target-processes", "all", *command],
        )
        with self.assertRaisesRegex(gate.GateError, "argument sequence"):
            gate._apply_command_prefix(command, "ncu")
        with self.assertRaisesRegex(gate.GateError, "invalid argument"):
            gate._apply_command_prefix(command, ["ncu", ""])

    def test_top1_skips_only_the_semantically_empty_first_prompt_row(self):
        ids, values = gate._top1([None, [[-0.1, 7]], [[-0.2, 9]]])
        self.assertEqual(ids, [7, 9])
        self.assertEqual(values, [-0.1, -0.2])
        with self.assertRaisesRegex(gate.GateError, "empty row at 1"):
            gate._top1([None, [], [[-0.2, 9]]])

    def test_teacher_observation_flattens_batched_rows_in_stable_order(self):
        positions = gate.TEACHER_PROMPT_TOKENS + gate.TEACHER_GENERATION_STEPS - 1
        response = []
        for offset in (100, 200):
            response.append(
                {
                    "meta_info": {
                        "input_top_logprobs": [None]
                        + [
                            [[-float(index) / 10, offset + index]]
                            for index in range(positions)
                        ]
                    }
                }
            )
        observation = gate._teacher_observation(response, batch_size=2)
        start = positions - gate.TEACHER_GENERATION_STEPS
        self.assertEqual(
            observation["top1_ids"],
            list(range(100 + start, 100 + positions))
            + list(range(200 + start, 200 + positions)),
        )

    def test_prefix_proof_ignores_shared_reduction_but_binds_each_branch(self):
        proof = {
            "shared_prefix_length": 4,
            "batch_teacher_top1": [[1, 2, 3, 10, 11], [1, 2, 3, 20, 21]],
            "sequential_teacher_top1": [
                [8, 9, 7, 10, 11],
                [8, 9, 7, 20, 21],
            ],
        }
        report = gate._prefix_agreement(proof, required=True)
        self.assertEqual(report["branch_ratio"], 1.0)
        self.assertLess(report["ratio"], 1.0)

        proof["sequential_teacher_top1"][0][-1] = 99
        with self.assertRaisesRegex(gate.GateError, "prefix branch"):
            gate._prefix_agreement(proof, required=True)

    def test_teacher_batch_sequential_uses_full_256_token_denominator(self):
        reference = _reference()
        teacher = reference["backend_reference"]["teacher_forced"]
        teacher["sequential_top1_ids"][0:5] = list(range(7, 12))
        report = gate._teacher_batch_sequential_agreement(teacher, required=True)
        self.assertEqual(report["matches"], 251)
        teacher["sequential_top1_ids"][5] = 99
        with self.assertRaisesRegex(gate.GateError, "teacher batch/sequential"):
            gate._teacher_batch_sequential_agreement(teacher, required=True)

    def test_registered_faithful_command_is_narrow(self):
        capability = validate_invocation(
            "enginetailor.models.qwen35.gate_sglang_tp2",
            [
                "python",
                "-m",
                "enginetailor.models.qwen35.gate_sglang_tp2",
                f"--fp8-baseline-attr={gate.EXPECTED_ATTR}",
            ],
            precision="fp8",
            fp8_baseline_attr=gate.EXPECTED_ATTR,
        )
        self.assertEqual(capability.precisions, frozenset({"fp8"}))

        with self.assertRaisesRegex(ValueError, "does not register gate flag"):
            validate_invocation(
                "enginetailor.models.qwen35.gate_sglang_tp2",
                [
                    "python",
                    "-m",
                    "enginetailor.models.qwen35.gate_sglang_tp2",
                    f"--fp8-baseline-attr={gate.EXPECTED_ATTR}",
                    "--capture-reference=/tmp/reference.json",
                ],
                precision="fp8",
                fp8_baseline_attr=gate.EXPECTED_ATTR,
            )

        with self.assertRaisesRegex(ValueError, "does not register gate flag"):
            validate_invocation(
                "enginetailor.models.qwen35.gate_sglang_tp2",
                [
                    "python",
                    "-m",
                    "enginetailor.models.qwen35.gate_sglang_tp2",
                    f"--fp8-baseline-attr={gate.EXPECTED_ATTR}",
                    "--capture-native-candidate=/tmp/diagnostic.json",
                ],
                precision="fp8",
                fp8_baseline_attr=gate.EXPECTED_ATTR,
            )

    def test_native_candidate_diagnostic_cannot_become_semantic_cache(self):
        reference = _reference()
        inputs = reference["inputs"]
        diagnostic = {
            "schema": gate.NATIVE_CANDIDATE_SCHEMA,
            "source_commit": gate.BASE_SGLANG_COMMIT,
            "checkpoint_manifest_sha256": gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256,
            "inputs_sha256": gate._inputs_sha256(inputs),
            "expected": reference["expected"],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "native-candidate.json"
            path.write_text(json.dumps(diagnostic), encoding="utf-8")
            with self.assertRaisesRegex(gate.GateError, "wrong schema"):
                gate._validated_native_cache(
                    path,
                    inputs=inputs,
                    checkpoint_sha256=gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256,
                )

    def test_lease_is_exactly_two_allowed_distinct_physical_devices(self):
        self.assertEqual(gate.validate_lease("2,0", "2,0"), (2, 0))
        for lease, visible in (
            ("0,1", "1,0"),
            ("0", "0"),
            ("0,0", "0,0"),
            ("0,3", "0,3"),
            ("0,4", "0,4"),
            ("0,x", "0,x"),
        ):
            with (
                self.subTest(lease=lease, visible=visible),
                self.assertRaises(gate.GateError),
            ):
                gate.validate_lease(lease, visible)

    def test_judge_accepts_threshold_and_backend_logprob_parity(self):
        reference = _reference()
        observation = copy.deepcopy(reference["expected"])
        # Five of 256 differ: 98.047% remains over the frozen 98% floor.
        observation["teacher_forced"]["top1_ids"][0:5] = list(range(7, 12))
        observation["teacher_forced"]["top1_logprobs"] = [
            value + 0.1 for value in observation["teacher_forced"]["top1_logprobs"]
        ]
        report = gate.judge(
            observation,
            reference,
            allow_native_observation=True,
        )
        self.assertEqual(report["teacher_forced_matches"], 251)
        self.assertAlmostEqual(report["teacher_forced_agreement"], 251 / 256)

    def test_judge_rejects_quality_backend_and_scheduler_regressions(self):
        reference = _reference()
        cases = []

        low_agreement = copy.deepcopy(reference["expected"])
        low_agreement["teacher_forced"]["top1_ids"][0:6] = list(range(7, 13))
        cases.append((low_agreement, "agreement"))

        bad_logprobs = copy.deepcopy(reference["expected"])
        bad_logprobs["teacher_forced"]["top1_logprobs"][0] += 4.0
        cases.append((bad_logprobs, "logprob parity"))

        bad_paris = copy.deepcopy(reference["expected"])
        bad_paris["paris"]["text"] = "Lyon"
        cases.append((bad_paris, "Paris"))

        for observation, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(gate.GateError, message),
            ):
                gate.judge(
                    observation,
                    reference,
                    allow_native_observation=True,
                )

    def test_judge_rejects_full_teacher_batch_sequential_regression(self):
        reference = _reference()
        observation = copy.deepcopy(reference["backend_reference"])
        observation["teacher_forced"]["sequential_top1_ids"][0:6] = list(range(7, 13))
        with self.assertRaisesRegex(gate.GateError, "sequential teacher-forced"):
            gate.judge(observation, reference)

    def test_judge_accepts_distinct_batch_and_sequential_near_ties(self):
        reference = _reference()
        observation = copy.deepcopy(reference["backend_reference"])
        observation["teacher_forced"]["top1_ids"][0:5] = list(range(7, 12))
        observation["teacher_forced"]["sequential_top1_ids"][5:10] = list(range(17, 22))
        report = gate.judge(observation, reference)
        self.assertAlmostEqual(report["teacher_forced_agreement"], 251 / 256)
        self.assertAlmostEqual(report["sequential_teacher_forced_agreement"], 251 / 256)
        self.assertAlmostEqual(report["teacher_batch_sequential_agreement"], 246 / 256)

    def test_negative_control_is_cpu_only_and_convicts(self):
        reference = _reference()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reference.json"
            path.write_text(json.dumps(reference), encoding="utf-8")
            with (
                mock.patch.object(gate, "_REFERENCE", path),
                mock.patch.object(
                    gate,
                    "run_faithful",
                    side_effect=AssertionError("negative control launched provider"),
                ),
            ):
                self.assertEqual(
                    gate.main(
                        [
                            f"--fp8-baseline-attr={gate.EXPECTED_ATTR}",
                            "--negative-control",
                        ]
                    ),
                    0,
                )

    def test_committed_reference_loads(self):
        # The reference is a tracked, change-policy-protected file; Git, not a
        # file digest, identifies it (docs/HASHING.md).
        reference = gate._load_protected_reference()
        self.assertEqual(reference["kind"], "enginetailor.qwen35-sglang-tp2-reference")

    def test_provider_contract_is_bound_by_hardcoded_digests(self):
        config = gate.load_provider_contract()
        self.assertEqual(config["source_commit"], gate.BASE_SGLANG_COMMIT)
        self.assertEqual(Path(config["model_root"]).name, gate.MODEL_REVISION)

    def test_embedded_provider_contract_survives_minimal_base_projection(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "excluded-from-base.json"
            with (
                mock.patch.object(gate, "_PROVIDER_CONFIG", missing),
                mock.patch.object(gate, "_PROVIDER_RECEIPT", missing),
            ):
                config = gate.load_provider_contract()
        self.assertEqual(config["source_commit"], gate.BASE_SGLANG_COMMIT)
        self.assertEqual(config["distributions"]["torch"], "2.11.0")

    def test_reference_capture_commit_is_exactly_the_protected_base(self):
        reference = _reference()
        reference["identity"]["sglang_capture_commit"] = "f" * 40
        with self.assertRaisesRegex(gate.GateError, "sglang_capture_commit"):
            gate.validate_reference(reference)

    def test_reference_continuation_is_exactly_the_native_teacher_trajectory(self):
        reference = _reference()
        reference["inputs"]["teacher_continuation_ids"][0][0] += 1
        with self.assertRaisesRegex(gate.GateError, "teacher continuation"):
            gate.validate_reference(reference)

    def test_server_info_binds_both_fp8_and_moe_backends(self):
        info = {
            "tp_size": 2,
            "model_path": "/model",
            "kv_cache_dtype": "bf16",
            "context_length": 32768,
            "quantization": "fp8",
            "fp8_gemm_runner_backend": gate.CANDIDATE_BACKEND,
            "moe_runner_backend": "flashinfer_trtllm",
        }
        gate._validate_server_info(
            info,
            model_root=Path("/model"),
            backend=gate.CANDIDATE_BACKEND,
        )
        benchmark_info = copy.deepcopy(info)
        benchmark_info["context_length"] = 32774
        gate._validate_server_info(
            benchmark_info,
            model_root=Path("/model"),
            backend=gate.CANDIDATE_BACKEND,
            context_length=32774,
        )
        eager = copy.deepcopy(info)
        eager["disable_cuda_graph"] = True
        gate._validate_server_info(
            eager,
            model_root=Path("/model"),
            backend=gate.CANDIDATE_BACKEND,
            disable_cuda_graph=True,
        )
        info["moe_runner_backend"] = "auto"
        with self.assertRaisesRegex(gate.GateError, "MoE backend"):
            gate._validate_server_info(
                info,
                model_root=Path("/model"),
                backend=gate.CANDIDATE_BACKEND,
            )

        base = copy.deepcopy(eager)
        cases = (
            ("context_length", 16384, "context length"),
            ("quantization", None, "checkpoint-native FP8"),
            ("fp8_gemm_runner_backend", "auto", "FP8 backend"),
            ("disable_cuda_graph", False, "CUDA Graph mode"),
        )
        for key, value, message in cases:
            broken = copy.deepcopy(base)
            broken[key] = value
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(gate.GateError, message),
            ):
                gate._validate_server_info(
                    broken,
                    model_root=Path("/model"),
                    backend=gate.CANDIDATE_BACKEND,
                    disable_cuda_graph=True,
                )

    def test_capacity_response_requires_complete_b108_outputs(self):
        response = [{"output_ids": list(range(64)), "text": "x"} for _ in range(108)]
        outputs = gate._capacity_response(
            response,
            batch_size=108,
            output_length=64,
        )
        self.assertEqual(len(outputs), 108)
        self.assertTrue(all(len(row) == 64 for row in outputs))

        with self.assertRaisesRegex(gate.GateError, "107 rows"):
            gate._capacity_response(
                response[:-1],
                batch_size=108,
                output_length=64,
            )
        short = copy.deepcopy(response)
        short[0]["output_ids"].pop()
        with self.assertRaisesRegex(gate.GateError, "output length"):
            gate._capacity_response(
                short,
                batch_size=108,
                output_length=64,
            )

    def test_checkpoint_manifest_hashes_every_indexed_shard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tokenizer.json").write_bytes(b"tokenizer")
            (root / "a.safetensors").write_bytes(b"first")
            (root / "b.safetensors").write_bytes(b"second")
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "layer.0": "a.safetensors",
                            "layer.1": "b.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            tokenizer_digest = hashlib.sha256(b"tokenizer").hexdigest()
            with mock.patch.object(gate, "TOKENIZER_SHA256", tokenizer_digest):
                manifest = gate.checkpoint_manifest(root)
            self.assertEqual(
                [row["name"] for row in manifest["shards"]],
                ["a.safetensors", "b.safetensors"],
            )
            self.assertEqual(
                manifest["shards"][0]["sha256"], hashlib.sha256(b"first").hexdigest()
            )

            (root / "b.safetensors").write_bytes(b"tampered")
            with mock.patch.object(gate, "TOKENIZER_SHA256", tokenizer_digest):
                tampered = gate.checkpoint_manifest(root)
            self.assertNotEqual(
                manifest["manifest_sha256"], tampered["manifest_sha256"]
            )

    def test_runtime_artifact_manifest_is_content_and_mapping_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            artifact = root / "provider.so"
            artifact.write_bytes(b"frozen-provider")
            manifest = root / "runtime-artifacts.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema": "enginetailor.runtime-artifact-manifest/1",
                        "artifacts": [
                            {
                                "path": str(artifact),
                                "size": artifact.stat().st_size,
                                "sha256": hashlib.sha256(
                                    artifact.read_bytes()
                                ).hexdigest(),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                gate.validate_runtime_artifact_manifest(manifest, [artifact]),
                [
                    {
                        "path": str(artifact),
                        "size": artifact.stat().st_size,
                        "sha256": hashlib.sha256(
                            artifact.read_bytes()
                        ).hexdigest(),
                    }
                ],
            )
            with self.assertRaisesRegex(gate.GateError, "not mapped"):
                gate.validate_runtime_artifact_manifest(manifest, [])

            artifact.write_bytes(b"drifted-provider")
            with self.assertRaisesRegex(gate.GateError, "content mismatch"):
                gate.validate_runtime_artifact_manifest(manifest, [artifact])

    def test_native_cache_is_content_bound_and_reusable(self):
        reference = _reference()
        inputs = reference["inputs"]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "native.json"
            gate._atomic_write_json(
                path,
                {
                    "schema": gate.NATIVE_CACHE_SCHEMA,
                    "source_commit": gate.BASE_SGLANG_COMMIT,
                    "checkpoint_manifest_sha256": (
                        gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256
                    ),
                    "inputs_sha256": gate._inputs_sha256(inputs),
                    "expected": reference["expected"],
                },
            )
            self.assertEqual(
                gate._validated_native_cache(
                    path,
                    inputs=inputs,
                    checkpoint_sha256=gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256,
                ),
                reference["expected"],
            )
            cache = json.loads(path.read_text())
            cache["inputs_sha256"] = "0" * 64
            path.write_text(json.dumps(cache), encoding="utf-8")
            with self.assertRaisesRegex(gate.GateError, "workload identity"):
                gate._validated_native_cache(
                    path,
                    inputs=inputs,
                    checkpoint_sha256=gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256,
                )


if __name__ == "__main__":
    unittest.main()
