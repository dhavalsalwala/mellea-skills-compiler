"""Unit tests for Scanner."""

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mellea_skills_compiler.extensions import MSC_SCANNERS_GROUP
from mellea_skills_compiler.scan import scanner as scanner_module
from mellea_skills_compiler.scan.scanner import Scanner, skill_scanner
from mellea_skills_compiler.scan.taxonomy_registry import (
    TaxonomyRegistry,
    TaxonomySourceType,
    taxonomy_registry,
)


@pytest.fixture
def taxonomy_pkg(tmp_path, monkeypatch) -> str:
    name = f"scan_tax_{uuid.uuid4().hex[:8]}"
    root = tmp_path / "pkgs" / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "t.json").write_text('{"label": "description"}')
    monkeypatch.syspath_prepend(str(tmp_path / "pkgs"))
    return name


@pytest.fixture
def registry(taxonomy_pkg) -> TaxonomyRegistry:
    registry = TaxonomyRegistry()
    registry.register("demo", TaxonomySourceType.JSON, "t.json", "fake", taxonomy_pkg)
    return registry


@pytest.fixture
def skills_dir(tmp_path) -> Path:
    skills = tmp_path / "work" / "skills"
    (skills / "a").mkdir(parents=True)
    (skills / "a" / "SKILL.md").write_text("# a")
    (skills / "b").mkdir()
    (skills / "b" / "spec.md").write_text("# b")
    return skills


@pytest.fixture
def ext_fn(monkeypatch) -> MagicMock:
    """Replace entry-point loading with a recording fake extension."""
    fn = MagicMock(name="extension")
    loader = MagicMock(return_value=fn)
    monkeypatch.setattr(scanner_module, "load_extension", loader)
    fn.loader = loader
    return fn


class TestScan:
    def test_calls_extension_with_expected_arguments(self, registry, skills_dir, ext_fn):
        Scanner(registry).scan(skills_dir, "demo", provider="ollama", model="m1")

        ext_fn.loader.assert_called_once_with("fake", group=MSC_SCANNERS_GROUP)
        ext_fn.assert_called_once()
        kwargs = ext_fn.call_args.kwargs
        assert kwargs["corpus_dir"] == skills_dir
        assert kwargs["taxonomy"] == {"label": "description"}
        assert kwargs["provider"] == "ollama"
        assert kwargs["model"] == "m1"

    def test_provider_and_model_default_to_none(self, registry, skills_dir, ext_fn):
        Scanner(registry).scan(skills_dir, "demo")
        assert ext_fn.call_args.kwargs["provider"] is None
        assert ext_fn.call_args.kwargs["model"] is None

    def test_output_dir_is_timestamped_under_report(self, registry, skills_dir, ext_fn):
        Scanner(registry).scan(skills_dir, "demo")
        output_dir = ext_fn.call_args.kwargs["output_dir"]
        assert output_dir.is_dir()
        assert output_dir.parent == skills_dir.parent / "report"
        # dd-mm-YYYY_HH-MM-SS
        assert len(output_dir.name) == 19 and output_dir.name[2] == "-"

    def test_unknown_mode(self, registry, skills_dir, ext_fn):
        with pytest.raises(KeyError, match=r"Unknown scan mode 'nope'.*\['demo'\]"):
            Scanner(registry).scan(skills_dir, "nope")
        ext_fn.assert_not_called()
        assert not (skills_dir.parent / "report").exists()

    def test_loose_files_in_target_are_ignored(self, registry, skills_dir, ext_fn):
        (skills_dir / "README.md").write_text("not a skill")
        Scanner(registry).scan(skills_dir, "demo")
        ext_fn.assert_called_once()

    def test_extension_not_installed_propagates(self, registry, skills_dir, monkeypatch):
        monkeypatch.setattr(
            scanner_module, "load_extension", MagicMock(side_effect=LookupError("nope"))
        )
        with pytest.raises(LookupError, match="nope"):
            Scanner(registry).scan(skills_dir, "demo")

    def test_extension_errors_propagate(self, registry, skills_dir, ext_fn):
        ext_fn.side_effect = RuntimeError("scan failed")
        with pytest.raises(RuntimeError, match="scan failed"):
            Scanner(registry).scan(skills_dir, "demo")

    def test_taxonomy_load_errors_propagate(self, taxonomy_pkg, skills_dir, ext_fn):
        registry = TaxonomyRegistry()
        registry.register("bad", TaxonomySourceType.JSON, "missing.json", "fake", taxonomy_pkg)
        with pytest.raises(FileNotFoundError):
            Scanner(registry).scan(skills_dir, "bad")
        ext_fn.assert_not_called()


class TestTargetValidation:
    def test_file_target_rejected(self, registry, tmp_path, ext_fn):
        f = tmp_path / "SKILL.md"
        f.write_text("# x")
        with pytest.raises(ValueError, match="must be a directory"):
            Scanner(registry).scan(f, "demo")

    def test_missing_target_rejected(self, registry, tmp_path, ext_fn):
        with pytest.raises(ValueError, match="must be a directory"):
            Scanner(registry).scan(tmp_path / "does-not-exist", "demo")

    def test_skill_folder_without_spec(self, registry, skills_dir, ext_fn):
        (skills_dir / "empty").mkdir()
        with pytest.raises(FileNotFoundError, match="No SKILL.md or spec.md"):
            Scanner(registry).scan(skills_dir, "demo")
        ext_fn.assert_not_called()

    def test_target_is_validated_before_mode(self, registry, tmp_path, ext_fn):
        with pytest.raises(ValueError, match="must be a directory"):
            Scanner(registry).scan(tmp_path / "missing", "unknown-mode")

    def test_empty_target_directory_is_accepted(self, registry, tmp_path, ext_fn):
        empty = tmp_path / "empty"
        empty.mkdir()
        Scanner(registry).scan(empty, "demo")
        ext_fn.assert_called_once()


class TestDefaults:
    def test_default_scanner_uses_default_registry(self):
        assert skill_scanner.registry is taxonomy_registry
        assert Scanner().registry is taxonomy_registry
