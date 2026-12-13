import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_cross_engine_transfer.py"


@pytest.fixture
def catalog(tmp_path):
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    index = ["| id | op | bottleneck | verdict | hook |", "|---|---|---|---|---|"]
    for name, technique, verdict in [("screen", "screening", "CONDITIONAL"),
                                     ("timing", "measurement-discipline", "WIN"),
                                     ("retry", "scheduling", "ANTI")]:
        index.append(f"| [{name}]({name}.md) | head | bandwidth | {verdict} | Check |")
        (recipes / f"{name}.md").write_text(f"""---
id: {name}
op: head
technique: {technique}
bottleneck: bandwidth
hardware: test device
regime: greedy
verdict: {verdict}
effect: measured on the source only
evidence: trial 61
source: test run
date: 2026-11-26
preconditions: argmax only
failure-modes: near ties
---
Adapted from ApxInf. Check model.rs and score.metal.
""", encoding="utf-8")
    (recipes / "INDEX.md").write_text("\n".join(index), encoding="utf-8")
    return tmp_path


def audit(root, *args):
    return subprocess.run([sys.executable, "-S", str(SCRIPT), "--root", str(root), *args],
                          text=True, capture_output=True)


@pytest.mark.parametrize("engine,check", [("apxinf", "prefix-cached"), ("sglang", "negative control"),
                                         ("vllm", "measure_vllm.py")])
def test_single_recipe_handoff(catalog, engine, check):
    report = catalog / "review.json"
    result = audit(catalog, "--engine", engine, "--recipe", "screen", "--json", str(report))
    assert result.returncode == 0, result.stderr
    assert check in result.stdout
    assert "trial 61" in result.stdout and "argmax only" in result.stdout
    assert "CONDITIONAL" in result.stdout and "near ties" in result.stdout
    row, = json.loads(report.read_text())
    assert row["id"] == "screen"
    assert row["provenance"] == ("REVIEW" if engine == "apxinf" else "NONE")


def test_filename_hits_are_not_proof_of_execution(catalog):
    engine = catalog / "engine"
    engine.mkdir()
    for name in ("model.rs", "score.metal"):
        (engine / name).touch()
    result = audit(catalog, "--engine", "apxinf", "--recipe", "screen", "--engine-root", str(engine))
    assert result.returncode == 0, result.stderr
    assert "Filename matches only" in result.stdout
    assert "`model.rs`" in result.stdout and "`score.metal`" in result.stdout


def test_engine_checkout_excludes_ignored_experiments(catalog):
    engine = catalog / "engine"
    subprocess.run(["git", "init", "-q", str(engine)], check=True)
    (engine / ".gitignore").write_text("devlocal/\n")
    (engine / "devlocal").mkdir()
    (engine / "devlocal/model.rs").touch()
    (engine / "score.metal").touch()
    result = audit(catalog, "--engine", "apxinf", "--recipe", "screen", "--engine-root", str(engine))
    assert result.returncode == 0, result.stderr
    assert "`score.metal`" in result.stdout and "devlocal" not in result.stdout


def test_method_and_negative_recipes_do_not_imply_wins(catalog):
    method = audit(catalog, "--engine", "vllm", "--recipe", "timing")
    assert "measurement method" in method.stdout and "Target checks" not in method.stdout
    negative = audit(catalog, "--engine", "sglang", "--recipe", "retry")
    assert "negative result" in negative.stdout


def test_unknown_id_does_not_replace_previous_report(catalog):
    report = catalog / "review.md"
    report.write_text("prior review")
    result = audit(catalog, "--engine", "apxinf", "--recipe", "typo", "--out", str(report))
    assert result.returncode == 2 and "unknown recipe" in result.stderr
    assert report.read_text() == "prior review"
