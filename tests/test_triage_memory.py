"""Tests for conservative recipe auto-triage (`direction_inventory.triage_unassessed` + `cli triage-memory`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import cli, direction_inventory, state


class RecipeTriageTest(unittest.TestCase):
    def _seed_recipes(self, root: Path) -> None:
        rdir = root / "recipes"
        rdir.mkdir(parents=True)
        recipes = {
            "cuda-fp8-only": (
                "---\nid: cuda-fp8-only\nop: prefill.gemm\n"
                "hardware: SM100 (sm_100, CUDA 12.9, DeepGEMM)\n"
                "model-scope: autoregressive LLM\n---\nCUDA only.\n"
            ),
            "metal-g17d-only": (
                "---\nid: metal-g17d-only\nop: e2e.pipeline\n"
                "hardware: applegpu_g17d (M5 Ultra, Metal 4, MLX)\n"
                "model-scope: any\n---\nMetal only.\n"
            ),
            "diffusion-vae-only": (
                "---\nid: diffusion-vae-only\nop: e2e.pipeline\n"
                "hardware: any\n"
                "regime: single-shot video diffusion (DiT + VAE)\n"
                "model-scope: diffusion-transformer\n---\nDiffusion only.\n"
            ),
            "neutral-method": (
                "---\nid: neutral-method\nop: campaign.method\n"
                "hardware: M5 Ultra\n"
                "model-scope: any\n---\nGeneral method.\n"
            ),
            "generic-llm": (
                "---\nid: generic-llm\nop: decode.attention\n"
                "hardware: any\n"
                "model-scope: any\n---\nGeneric.\n"
            ),
        }
        index_lines = ["# Index\n", "| id | op | bottleneck | verdict | hook |", "|---|---|---|---|---|"]
        for rid, body in recipes.items():
            (rdir / f"{rid}.md").write_text(body, encoding="utf-8")
            index_lines.append(f"| [{rid}]({rid}.md) | op | bn | WIN | hook |")
        (rdir / "INDEX.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    def test_conservative_triage_preserves_neutral_and_same_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_recipes(root)
            with mock.patch.object(cli, "REPO", root), \
                 mock.patch.object(state, "REPO", root), \
                 mock.patch.object(state, "CAMPAIGNS_DIR", root / "campaigns"):
                st = state.CampaignState("lane")
                direction_inventory.sync(st, repo_root=root)
                state.save(st)

                # Dry run must not mutate state
                dry = direction_inventory.triage_unassessed(
                    st, backend="cuda", modality="llm", dry_run=True, repo_root=root
                )
                self.assertEqual(dry["triaged_count"], 2)
                self.assertEqual(
                    {item["recipe_id"] for item in dry["triaged"]},
                    {"metal-g17d-only", "diffusion-vae-only"},
                )
                self.assertTrue(all(rec["status"] == "unassessed" for rec in st.memory_inventory.values()))

                # Real CLI run classifies only the 2 unambiguous mismatches
                args = cli.build_parser().parse_args([
                    "triage-memory", "--name", "lane", "--backend", "cuda", "--modality", "llm",
                ])
                self.assertEqual(cli.cmd_triage_memory(args), 0)
                updated = state.load("lane")
                self.assertEqual(updated.memory_inventory["metal-g17d-only"]["status"], "not_applicable")
                self.assertEqual(updated.memory_inventory["metal-g17d-only"]["reason_code"], "TARGET_MISMATCH")
                self.assertEqual(updated.memory_inventory["diffusion-vae-only"]["status"], "not_applicable")
                # Same-backend, general methodology, and neutral recipes stay unassessed!
                for keep in ("cuda-fp8-only", "neutral-method", "generic-llm"):
                    self.assertEqual(updated.memory_inventory[keep]["status"], "unassessed", keep)

    def test_real_repo_recipes_triage_dry_run_is_clean(self):
        repo_root = Path(__file__).resolve().parents[1]
        st = state.CampaignState("probe")
        direction_inventory.sync(st, repo_root=repo_root)
        res_metal = direction_inventory.triage_unassessed(
            st, backend="metal", modality="llm", dry_run=True, repo_root=repo_root
        )
        res_cuda = direction_inventory.triage_unassessed(
            st, backend="cuda", modality="llm", dry_run=True, repo_root=repo_root
        )
        self.assertGreater(res_metal["triaged_count"], 0)
        self.assertGreater(res_cuda["triaged_count"], 0)
        self.assertGreater(res_metal["remaining_unassessed_count"], 0)
        self.assertGreater(res_cuda["remaining_unassessed_count"], 0)


if __name__ == "__main__":
    unittest.main()
