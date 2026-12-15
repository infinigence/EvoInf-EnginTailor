from __future__ import annotations

from unittest import mock

from enginetailor.smoke import _missing_optional_dependency


def test_recipe_index_distinguishes_evidence_links_from_recipe_entries(tmp_path):
    from enginetailor import smoke
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    index = recipes / "INDEX.md"
    index.write_text("[Evidence](../runs/example/RESULT.md)\n")
    with mock.patch.object(smoke, "__file__", str(tmp_path / "enginetailor" / "smoke.py")):
        (tmp_path / "enginetailor").mkdir()
        assert smoke._check_recipes() == []
        index.write_text("[Missing recipe](missing.md)\n")
        errors = smoke._check_recipes()
        assert len(errors) == 1
        assert str(errors[0][1]) == "stale: missing.md"


def test_published_runtime_smoke_excludes_only_research_recipe_checks():
    from enginetailor import smoke
    import pytest
    with mock.patch.object(smoke, "_import_all", return_value=[]), \
         mock.patch.object(smoke, "_check_ops", return_value=[]), \
         mock.patch.object(smoke, "_check_recipes", return_value=[]) as recipes:
        with pytest.raises(SystemExit) as result:
            smoke.main(["--runtime-only"])
        assert result.value.code == 0
        recipes.assert_not_called()
        with pytest.raises(SystemExit):
            smoke.main([])
        recipes.assert_called_once()
    with mock.patch.object(smoke, "_import_all", return_value=[("bad", ImportError("broken"))]), \
         mock.patch.object(smoke, "_check_ops", return_value=[]):
        with pytest.raises(SystemExit) as result:
            smoke.main(["--runtime-only"])
        assert result.value.code == 1


def _triton_language_missing() -> ModuleNotFoundError:
    error = ModuleNotFoundError("No module named 'triton.language'")
    error.name = "triton.language"
    return error


def test_smoke_skips_only_declared_missing_dependency_roots() -> None:
    # Pin the absent-root observation; the host may have Triton installed.
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", return_value=None):
        assert _missing_optional_dependency(_triton_language_missing()) == "triton"

        internal = ModuleNotFoundError("No module named 'enginetailor.misspelled'")
        internal.name = "enginetailor.misspelled"
        assert _missing_optional_dependency(internal) is None

        undeclared = ModuleNotFoundError("No module named 'accidental_dependency'")
        undeclared.name = "accidental_dependency"
        assert _missing_optional_dependency(undeclared) is None


def test_smoke_skips_a_missing_declared_metalinfer_adapter() -> None:
    # The Inkling-2 vendor adapters import `metalinfer` at module level. A host
    # with the declared adapter absent must SKIP those imports, not fail the gate.
    error = ModuleNotFoundError("No module named 'metalinfer'")
    error.name = "metalinfer"
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", return_value=None):
        assert _missing_optional_dependency(error) == "metalinfer"
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", return_value=object()):
        assert _missing_optional_dependency(error) is None


def test_smoke_does_not_hide_broken_installed_optional_dependency() -> None:
    assert _missing_optional_dependency(ImportError("missing exported symbol")) is None
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", return_value=object()):
        assert _missing_optional_dependency(_triton_language_missing()) is None


def test_smoke_does_not_hide_unresolvable_optional_dependency_spec() -> None:
    # A broken spec lookup does not prove that the dependency is absent.
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", side_effect=ValueError):
        assert _missing_optional_dependency(_triton_language_missing()) is None
