"""Unit tests for SkillScanner."""

import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mellea_skills_compiler.extensions import MSC_SKILL_SCANNERS_GROUP
from mellea_skills_compiler.scan import scanner as scanner_module
from mellea_skills_compiler.scan.scanner import SkillScanner, skill_scanner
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
    """Replace entry-point loading with a fake extension that writes a scan report."""

    def fake(**kwargs):
        report = kwargs["output_dir"] / "scan_report.json"
        report.write_text(json.dumps({"skills": [{"skill": "a", "violations": 1}]}))
        return {"report_path": str(report), "summary": {}}

    fn = MagicMock(name="extension", side_effect=fake)
    loader = MagicMock(return_value=fn)
    monkeypatch.setattr(scanner_module, "load_extension", loader)
    fn.loader = loader
    return fn


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    """Keep the working directory and the shared cache inside tmp_path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scanner_module, "CACHE_DIR", tmp_path / "cache")


class TestScan:
    def test_calls_extension_with_expected_arguments(self, registry, skills_dir, ext_fn):
        SkillScanner(registry).scan(skills_dir, "demo", provider="ollama", model="m1")

        ext_fn.loader.assert_called_once_with(name="fake", group=MSC_SKILL_SCANNERS_GROUP)
        ext_fn.assert_called_once()
        kwargs = ext_fn.call_args.kwargs
        assert kwargs["corpus_dir"] == skills_dir
        assert kwargs["taxonomy"] == {"label": "description"}
        assert kwargs["provider"] == "ollama"
        assert kwargs["model"] == "m1"

    def test_cache_dir_is_shared_and_outside_the_output(self, registry, skills_dir, ext_fn, tmp_path):
        SkillScanner(registry).scan(skills_dir, "demo", output_dir=tmp_path / "custom")
        assert ext_fn.call_args.kwargs["cache_dir"] == (tmp_path / "cache" / "scan-reports" / "fake").resolve()

    def test_returns_report_path(self, registry, skills_dir, ext_fn):
        report = SkillScanner(registry).scan(skills_dir, "demo")
        assert report.name == "scan_report.json" and report.is_file()

    def test_provider_and_model_default_to_none(self, registry, skills_dir, ext_fn):
        SkillScanner(registry).scan(skills_dir, "demo")
        assert ext_fn.call_args.kwargs["provider"] is None
        assert ext_fn.call_args.kwargs["model"] is None

    def test_default_output_dir_is_timestamped_under_cwd(self, registry, skills_dir, ext_fn, tmp_path):
        SkillScanner(registry).scan(skills_dir, "demo")
        output_dir = ext_fn.call_args.kwargs["output_dir"]
        assert output_dir.is_dir()
        assert output_dir.parent == (skills_dir / "scan-reports" / "demo").resolve()
        # dd-mm-YYYY_HH-MM-SS
        assert len(output_dir.name) == 19 and output_dir.name[2] == "-"

    def test_explicit_output_dir(self, registry, skills_dir, ext_fn, tmp_path):
        out = tmp_path / "my-report"
        report = SkillScanner(registry).scan(skills_dir, "demo", output_dir=out)
        assert ext_fn.call_args.kwargs["output_dir"] == out.resolve()
        assert report.parent == out.resolve()

    def test_missing_report_is_an_error(self, registry, skills_dir, ext_fn):
        ext_fn.side_effect = lambda **kw: {}
        with pytest.raises(FileNotFoundError, match="scan_report.json"):
            SkillScanner(registry).scan(skills_dir, "demo")

    def test_unknown_mode(self, registry, skills_dir, ext_fn, tmp_path):
        with pytest.raises(KeyError, match=r"Unknown scan mode 'nope'.*\['demo'\]"):
            SkillScanner(registry).scan(skills_dir, "nope")
        ext_fn.assert_not_called()
        assert not (tmp_path / "scan-reports").exists()

    def test_loose_files_in_target_are_ignored(self, registry, skills_dir, ext_fn):
        (skills_dir / "README.md").write_text("not a skill")
        SkillScanner(registry).scan(skills_dir, "demo")
        ext_fn.assert_called_once()

    def test_extension_not_installed_propagates(self, registry, skills_dir, monkeypatch, tmp_path):
        monkeypatch.setattr(
            scanner_module, "load_extension", MagicMock(side_effect=LookupError("nope"))
        )
        with pytest.raises(LookupError, match="nope"):
            SkillScanner(registry).scan(skills_dir, "demo")
        assert not (tmp_path / "scan-reports").exists()

    def test_scanner_overrides_the_mode_default(self, registry, skills_dir, ext_fn):
        SkillScanner(registry).scan(skills_dir, "demo", scanner="other")
        ext_fn.loader.assert_called_once_with(name="other", group=MSC_SKILL_SCANNERS_GROUP)

    def test_mode_without_default_scanner(self, taxonomy_pkg, skills_dir, ext_fn, tmp_path, monkeypatch):
        registry = TaxonomyRegistry()
        registry.register("shared", TaxonomySourceType.JSON, "t.json", None, taxonomy_pkg)
        monkeypatch.setattr(scanner_module, "discover_extensions", lambda group: {"fake": None})
        with pytest.raises(LookupError, match=r"no default scanner.*--scanner.*installed scanners: fake"):
            SkillScanner(registry).scan(skills_dir, "shared")
        ext_fn.assert_not_called()
        assert not (tmp_path / "scan-reports").exists()

        SkillScanner(registry).scan(skills_dir, "shared", scanner="fake")
        ext_fn.loader.assert_called_once_with(name="fake", group=MSC_SKILL_SCANNERS_GROUP)

    def test_scanner_options_are_passed_through(self, registry, skills_dir, ext_fn):
        SkillScanner(registry).scan(skills_dir, "demo", options={"runs": "3"})
        assert ext_fn.call_args.kwargs["runs"] == "3"

    def test_scanner_options_cannot_override_scan_arguments(self, registry, skills_dir, ext_fn):
        with pytest.raises(ValueError, match=r"can't set \['model'\]"):
            SkillScanner(registry).scan(skills_dir, "demo", options={"model": "x"})
        ext_fn.assert_not_called()

    def test_extension_errors_propagate(self, registry, skills_dir, ext_fn):
        ext_fn.side_effect = RuntimeError("scan failed")
        with pytest.raises(RuntimeError, match="scan failed"):
            SkillScanner(registry).scan(skills_dir, "demo")

    def test_taxonomy_load_errors_propagate(self, taxonomy_pkg, skills_dir, ext_fn):
        registry = TaxonomyRegistry()
        registry.register("bad", TaxonomySourceType.JSON, "missing.json", "fake", taxonomy_pkg)
        with pytest.raises(FileNotFoundError):
            SkillScanner(registry).scan(skills_dir, "bad")
        ext_fn.assert_not_called()


class TestTargetValidation:
    def test_file_target_rejected(self, registry, tmp_path, ext_fn):
        f = tmp_path / "SKILL.md"
        f.write_text("# x")
        with pytest.raises(ValueError, match="must be a skill folder"):
            SkillScanner(registry).scan(f, "demo")

    def test_missing_target_rejected(self, registry, tmp_path, ext_fn):
        with pytest.raises(ValueError, match="must be a skill folder"):
            SkillScanner(registry).scan(tmp_path / "does-not-exist", "demo")

    def test_single_skill_folder_is_accepted(self, registry, skills_dir, ext_fn):
        (skills_dir / "a" / "scripts").mkdir()   # sub-folders of a skill are not skills
        SkillScanner(registry).scan(skills_dir / "a", "demo")
        assert ext_fn.call_args.kwargs["corpus_dir"] == skills_dir / "a"

    def test_folder_without_spec_is_skipped(self, registry, skills_dir, ext_fn):
        (skills_dir / "report").mkdir()
        assert SkillScanner.find_skills(skills_dir) == [skills_dir / "a", skills_dir / "b"]
        SkillScanner(registry).scan(skills_dir, "demo")
        ext_fn.assert_called_once()

    def test_target_is_validated_before_mode(self, registry, tmp_path, ext_fn):
        with pytest.raises(ValueError, match="must be a skill folder"):
            SkillScanner(registry).scan(tmp_path / "missing", "unknown-mode")

    def test_target_without_skills_rejected(self, registry, tmp_path, ext_fn):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="contains no skill"):
            SkillScanner(registry).scan(empty, "demo")
        ext_fn.assert_not_called()


class TestDefaults:
    def test_default_scanner_uses_default_registry(self):
        assert skill_scanner.registry is taxonomy_registry
        assert SkillScanner().registry is taxonomy_registry
