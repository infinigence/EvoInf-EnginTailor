"""Contract tests for the MiniMax-H3 lane. CPU only: no weights, no Metal.

They must fail on real defects: a perturbed vendored byte, a reverted D1, a drifted cell, a
frame-level mismatch the gate would otherwise accept.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil

import pytest

from enginetailor.models.minimax_h3 import build, contracts, gate, profile_parse, smoke


def test_smoke_passes():
    assert smoke.main() == 0


def test_vendor_record_declares_d1():
    # The baseline deviation is recorded; the vendored shader itself is candidate-editable.
    text = (contracts.VENDOR_DIR.parent / "VENDOR.md").read_text()
    assert "### D1" in text and "threadgroup_barrier(mem_flags::mem_threadgroup);" in text


def test_smoke_tolerates_a_candidate_kernel_edit(tmp_path, monkeypatch):
    copy_dir = tmp_path / "h3c"
    shutil.copytree(contracts.VENDOR_DIR, copy_dir)
    (copy_dir / "h3_dit.c").write_text((copy_dir / "h3_dit.c").read_text() + "\n/* candidate */\n")
    monkeypatch.setattr(contracts, "VENDOR_DIR", copy_dir)
    monkeypatch.setattr(smoke.contracts, "VENDOR_DIR", copy_dir)
    (tmp_path / "VENDOR.md").write_text((contracts.LANE_DIR / "vendor" / "VENDOR.md").read_text())
    assert smoke.main() == 0


def test_smoke_refuses_a_makefile_edit(tmp_path, monkeypatch):
    copy_dir = tmp_path / "h3c"
    shutil.copytree(contracts.VENDOR_DIR, copy_dir)
    (copy_dir / "Makefile").write_text((copy_dir / "Makefile").read_text() + "\nCFLAGS += -Ofast\n")
    monkeypatch.setattr(smoke.contracts, "VENDOR_DIR", copy_dir)
    (tmp_path / "VENDOR.md").write_text((contracts.LANE_DIR / "vendor" / "VENDOR.md").read_text())
    assert smoke.main() == 1


def test_source_digest_detects_a_perturbed_vendored_byte(tmp_path):
    copy_dir = tmp_path / "h3c"
    shutil.copytree(contracts.VENDOR_DIR, copy_dir)
    before = build.source_digest(copy_dir)
    path = copy_dir / "h3_dit.c"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    assert build.source_digest(copy_dir) != before


def test_source_digest_ignores_make_products(tmp_path):
    copy_dir = tmp_path / "h3c"
    shutil.copytree(contracts.VENDOR_DIR, copy_dir)
    before = build.source_digest(copy_dir)
    for name in ("h3", "h3.o", "h3.d", "libh3.a", "h3_tests"):
        (copy_dir / name).write_bytes(b"x")
    assert build.source_digest(copy_dir) == before


def test_expanded_shader_binds_shared_source_and_cached_build(tmp_path, monkeypatch):
    import metalinfer

    vendor = tmp_path / "vendor"
    vendor.mkdir()
    shader = vendor / "h3_shaders.metal"
    shader.write_bytes(b'#include "metalinfer/h3_qkv_rope_bf16_coop.metal"\n')
    cached = tmp_path / "build"
    source = cached / "src"
    source.mkdir(parents=True)
    compiled = source / shader.name
    compiled.write_bytes(build.render(shader.read_bytes()))
    assert b"metalinfer/" not in compiled.read_bytes()
    assert b"args.heads" in compiled.read_bytes()
    digest = build.source_digest(vendor)
    assert build.source_digest(source) == digest
    binary = source / "h3"
    binary.write_bytes(b"executable")
    record = {"cwd": str(source), "source_digest": digest, "binary": str(binary),
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "shader": str(compiled), "shader_sha256": hashlib.sha256(compiled.read_bytes()).hexdigest()}
    (cached / "build.json").write_text(json.dumps(record))
    assert build.build(cached, vendor) == record
    original = metalinfer.read_gpu_source
    monkeypatch.setattr(metalinfer, "read_gpu_source", lambda name: original(name) + "\n")
    assert build.source_digest(vendor) != digest
    monkeypatch.setattr(metalinfer, "read_gpu_source", original)
    compiled.write_bytes(shader.read_bytes())
    with pytest.raises(RuntimeError, match="shader source changed"):
        build.build(cached, vendor)


def test_cell_argv_is_exact_defaults_and_pinned():
    for cell_id in contracts.cell_ids():
        argv = contracts.cell_argv("h3", cell_id, "/tmp/f", "/tmp/o.mp4")
        assert argv[argv.index("--seed") + 1] == "42"
        assert argv[argv.index("--steps") + 1] == "20"
        assert not set(contracts.FORBIDDEN_CELL_FLAGS) & set(argv)
    with pytest.raises(ValueError):
        contracts.pinned_env({"PATH": "/evil"})


def test_profile_parser_reads_a_real_line():
    line = ("h3 profile: Qwen text encoder        total          wall=   4.712s encode=  0.668s "
            "wait=   1.449s root-gpu=  0.173s peak=  3.647GiB alloc= 46.874GiB submissions=51 "
            "direct=451 linear=350 conv=0 attention=0")
    record = profile_parse.parse_line(line)
    assert record["stage"] == "text_encoder" and record["wall_s"] == 4.712 and record["submissions"] == 51


def _frozen_and_record():
    capture = gate.load_capture()
    frozen = capture["cells"]["s1-establish"]
    record = {"cell": "s1-establish", "exit_code": 0, "frame_count": frozen["frame_count"],
              "frame_dims": frozen["frame_dims"], "frames": copy.deepcopy(frozen["frames"]),
              "audio_pcm_f32le_sha256": frozen["audio_pcm_f32le_sha256"],
              "suspicious_stderr": [], "peak_footprint_bytes": 20 * 2**30}
    return frozen, record


@pytest.mark.skipif(not contracts.CAPTURE_PATH.exists(), reason="capture not frozen")
def test_gate_accepts_the_frozen_capture_itself():
    frozen, record = _frozen_and_record()
    assert gate.judge_cell(record, frozen)["exact"]


@pytest.mark.skipif(not contracts.CAPTURE_PATH.exists(), reason="capture not frozen")
@pytest.mark.parametrize("defect", ["one_frame", "audio", "dims", "stderr", "footprint", "exit"])
def test_gate_convicts_each_single_defect(defect):
    frozen, record = _frozen_and_record()
    if defect == "one_frame":
        record["frames"][7]["sha256"] = "0" * 64
    elif defect == "audio":
        record["audio_pcm_f32le_sha256"] = "0" * 64
    elif defect == "dims":
        record["frame_dims"] = [512, 256]
    elif defect == "stderr":
        record["suspicious_stderr"] = ["h3: cannot compile h3_shaders.metal"]
    elif defect == "footprint":
        record["peak_footprint_bytes"] = contracts.FOOTPRINT_CEILING_BYTES + 1
    elif defect == "exit":
        record["exit_code"] = 1
    assert not gate.judge_cell(record, frozen)["exact"]


@pytest.mark.skipif(not contracts.CAPTURE_PATH.exists(), reason="capture not frozen")
def test_capture_refuses_edited_cases(tmp_path, monkeypatch):
    cases = json.loads(contracts.CASES_PATH.read_text())
    cases["cells"][0]["prompt"] += " "
    edited = tmp_path / "h3-cases.json"
    edited.write_text(json.dumps(cases))
    monkeypatch.setattr(contracts, "CASES_PATH", edited)
    with pytest.raises(RuntimeError, match="differs from the cases"):
        gate.load_capture()
