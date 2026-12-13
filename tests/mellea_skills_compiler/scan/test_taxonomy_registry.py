"""Unit tests for TaxonomyEntry and TaxonomyRegistry."""

import uuid
from unittest.mock import MagicMock, patch

import pytest

from mellea_skills_compiler.scan.taxonomy_registry import (
    TaxonomyEntry,
    TaxonomyRegistry,
    TaxonomySourceType,
)


JSON = TaxonomySourceType.JSON
YAML = TaxonomySourceType.YAML
ENUM = TaxonomySourceType.ENUM
ATLAS = TaxonomySourceType.AI_ATLAS_NEXUS


@pytest.fixture
def pkg(tmp_path, monkeypatch) -> str:
    """A throw-away importable package holding taxonomy files and enums."""
    name = f"tax_pkg_{uuid.uuid4().hex[:8]}"
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "t.json").write_text('{"a": 1}')
    (root / "t.yaml").write_text("a:\n  - x\n  - y\n")
    (root / "sub").mkdir()
    (root / "sub" / "n.json").write_text("[1, 2]")
    (root / "bad.json").write_text("{bad")
    (root / "bad.yaml").write_text("k: [")
    (root / "bin.json").write_bytes(b"\xff\xfe")
    (root / "enums.py").write_text(
        "from enum import Enum\n"
        "class Color(Enum):\n    RED = 'red'\n"
        "NOT_AN_ENUM = 3\n"
        "class Plain:\n    pass\n"
    )
    (root / "needs_dep.py").write_text("import not_a_real_dependency_zzz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def entry(source_type, resource, package=None, extension="ext", mode="m"):
    return TaxonomyEntry(mode, source_type, resource, extension, package)


class TestSourceType:
    def test_values(self):
        assert TaxonomySourceType.AI_ATLAS_NEXUS == "ai_atlas_nexus"
        assert TaxonomySourceType.YAML == "yaml"
        assert TaxonomySourceType.JSON == "json"
        assert TaxonomySourceType.ENUM == "enum"


class TestEntryValidation:
    @pytest.mark.parametrize("extension", ["", "   "])
    def test_blank_extension_rejected(self, extension):
        with pytest.raises(ValueError, match="scanner name or None"):
            entry(JSON, "t.json", "pkg", extension=extension)

    def test_extension_optional(self):
        assert entry(JSON, "t.json", "pkg", extension=None).extension is None

    @pytest.mark.parametrize("package", [None, "", "  "])
    def test_package_required_for_non_atlas(self, package):
        for source_type in (JSON, YAML, ENUM):
            with pytest.raises(ValueError, match="package is required"):
                entry(source_type, "x", package)

    def test_package_optional_for_atlas(self):
        assert entry(ATLAS, "ibm-risk-atlas").package is None

    @pytest.mark.parametrize(
        "resource",
        ["", "../x.json", "a/../../x.json", "a/..", "/etc/x.json", "C:/x.json", "a\\..\\x.json"],
    )
    def test_rejects_path_traversal(self, resource):
        with pytest.raises(ValueError, match="relative path"):
            entry(JSON, resource, "pkg")

    @pytest.mark.parametrize("resource", ["t.json", "sub/t.json", "sub/dir/t.json", "a..b.json"])
    def test_accepts_relative_resources(self, resource):
        assert entry(JSON, resource, "pkg").resource == resource

    def test_entry_is_frozen(self):
        e = entry(JSON, "t.json", "pkg")
        with pytest.raises(Exception):
            e.resource = "other.json"  # type: ignore[misc]


class TestLoadFiles:
    def test_json(self, pkg):
        assert entry(JSON, "t.json", pkg).load() == {"a": 1}

    def test_yaml(self, pkg):
        assert entry(YAML, "t.yaml", pkg).load() == {"a": ["x", "y"]}

    def test_nested_resource(self, pkg):
        assert entry(JSON, "sub/n.json", pkg).load() == [1, 2]

    def test_invalid_json(self, pkg):
        with pytest.raises(ValueError, match="not valid JSON"):
            entry(JSON, "bad.json", pkg).load()

    def test_invalid_yaml(self, pkg):
        with pytest.raises(ValueError, match="not valid YAML"):
            entry(YAML, "bad.yaml", pkg).load()

    def test_undecodable_file(self, pkg):
        with pytest.raises(ValueError, match="cannot read taxonomy file"):
            entry(JSON, "bin.json", pkg).load()

    def test_missing_file(self, pkg):
        with pytest.raises(FileNotFoundError, match="not found"):
            entry(JSON, "missing.json", pkg).load()

    def test_missing_package(self):
        with pytest.raises(ModuleNotFoundError, match="is not installed"):
            entry(JSON, "t.json", "no_such_package_zzz").load()

    def test_unsupported_source_type(self, pkg):
        with pytest.raises(ValueError, match="unsupported source type"):
            entry("toml", "t.json", pkg).load()  # type: ignore[arg-type]


class TestLoadEnum:
    def test_returns_enum_class(self, pkg):
        color = entry(ENUM, "Color", f"{pkg}.enums").load()
        assert color.RED.value == "red"

    def test_missing_attribute(self, pkg):
        with pytest.raises(LookupError, match="no attribute 'Nope'"):
            entry(ENUM, "Nope", f"{pkg}.enums").load()

    @pytest.mark.parametrize("name", ["NOT_AN_ENUM", "Plain"])
    def test_not_an_enum(self, pkg, name):
        with pytest.raises(TypeError, match="not an Enum class"):
            entry(ENUM, name, f"{pkg}.enums").load()

    def test_module_not_installed(self):
        with pytest.raises(ModuleNotFoundError, match="is not installed"):
            entry(ENUM, "Color", "no_such_package_zzz.enums").load()

    def test_missing_dependency_is_not_reported_as_package_missing(self, pkg):
        with pytest.raises(ModuleNotFoundError) as exc:
            entry(ENUM, "X", f"{pkg}.needs_dep").load()
        assert exc.value.name == "not_a_real_dependency_zzz"
        assert "is not installed" not in str(exc.value)


class TestLoadAtlas:
    def test_returns_risks(self):
        risks = [object(), object()]
        fake = MagicMock()
        fake.return_value.get_all_risks.return_value = risks
        with patch("ai_atlas_nexus.AIAtlasNexus", fake):
            assert entry(ATLAS, "ibm-risk-atlas").load() == risks
        fake.return_value.get_all_risks.assert_called_once_with(taxonomy="ibm-risk-atlas")

    def test_unknown_taxonomy_id(self):
        fake = MagicMock()
        fake.return_value.get_all_risks.return_value = []
        with patch("ai_atlas_nexus.AIAtlasNexus", fake):
            with pytest.raises(LookupError, match="no taxonomy with id 'nope'"):
                entry(ATLAS, "nope").load()


class TestRegistry:
    def test_starts_empty(self):
        registry = TaxonomyRegistry()
        assert len(registry) == 0
        assert list(registry) == []
        assert registry.mode_types() == []

    def test_register_and_get(self):
        registry = TaxonomyRegistry()
        e = registry.register("m", JSON, "t.json", "ext", "pkg")
        assert registry.get("m") is e
        assert "m" in registry and "other" not in registry
        assert e.extension == "ext" and e.package == "pkg"

    def test_mode_types_and_iter_are_sorted(self):
        registry = TaxonomyRegistry()
        for name in ("b", "c", "a"):
            registry.register(name, JSON, "t.json", "ext", "pkg")
        assert registry.mode_types() == ["a", "b", "c"]
        assert list(registry) == ["a", "b", "c"]
        assert len(registry) == 3

    def test_duplicate_registration_rejected(self):
        registry = TaxonomyRegistry()
        registry.register("m", JSON, "t.json", "ext", "pkg")
        with pytest.raises(ValueError, match="already registered"):
            registry.register("m", JSON, "t.json", "ext", "pkg")

    def test_unregister(self):
        registry = TaxonomyRegistry()
        registry.register("m", JSON, "t.json", "ext", "pkg")
        registry.unregister("m")
        assert "m" not in registry
        registry.unregister("m")  # unknown mode types are ignored
        registry.register("m", JSON, "t.json", "ext", "pkg")  # can be re-registered

    def test_get_unknown_lists_registered(self):
        registry = TaxonomyRegistry()
        registry.register("a", JSON, "t.json", "ext", "pkg")
        with pytest.raises(KeyError, match=r"No taxonomy registered.*\['a'\]"):
            registry.get("zzz")

    def test_registration_is_lazy_by_default(self):
        # Nothing is resolved at registration time, so a missing package is fine.
        registry = TaxonomyRegistry()
        registry.register("m", JSON, "t.json", "ext", "no_such_package_zzz")
        assert "m" in registry

    def test_validate_loads_the_taxonomy(self, pkg):
        registry = TaxonomyRegistry()
        registry.register("m", JSON, "t.json", "ext", pkg, validate=True)
        assert "m" in registry

    def test_failed_validation_does_not_register(self, pkg):
        registry = TaxonomyRegistry()
        with pytest.raises(FileNotFoundError):
            registry.register("m", JSON, "missing.json", "ext", pkg, validate=True)
        assert "m" not in registry
        assert len(registry) == 0

    def test_invalid_entry_does_not_register(self):
        registry = TaxonomyRegistry()
        with pytest.raises(ValueError):
            registry.register("m", JSON, "../x.json", "ext", "pkg")
        assert "m" not in registry
