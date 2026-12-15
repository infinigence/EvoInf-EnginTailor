"""Behavior of the skills-index gate: it reads the index against the trees it
claims, on a fixture and on the repository's own tree."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_skills_index as index

FIXTURE = (
    "# Skills\n"
    "\n"
    "## Index\n"
    "\n"
    "| Skill | Use when |\n"
    "|---|---|\n"
    "| [`good-skill`](good-skill/SKILL.md) | ok |\n"
    "| `vendored-skill` *(vendored)* | ok |\n"
    "| [`gone-skill`](gone-skill/SKILL.md) | broken |\n"
)


def _fixture(root: Path) -> None:
    (root / "skills" / "good-skill").mkdir(parents=True)
    (root / "skills" / "good-skill" / "SKILL.md").write_text("ok\n", encoding="utf-8")
    (root / ".agents" / "skills" / "vendored-skill").mkdir(parents=True)
    (root / ".agents" / "skills" / "vendored-skill" / "SKILL.md").write_text("ok\n", encoding="utf-8")
    (root / "skills" / "README.md").write_text(FIXTURE, encoding="utf-8")


def test_reports_the_row_whose_skill_resolves_to_no_tree(tmp_path, capsys):
    _fixture(tmp_path)

    assert index.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert ":9\tgone-skill" in out
    assert "good-skill" not in out
    assert "vendored-skill" not in out


def test_repository_skills_index_reconciles(capsys):
    assert index.main([]) == 0
    assert "every presented skill resolves" in capsys.readouterr().out
