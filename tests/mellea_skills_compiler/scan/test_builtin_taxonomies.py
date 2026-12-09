"""Unit tests for the built-in taxonomy registrations."""

from mellea_skills_compiler.scan._builtin_taxonomies import register_builtins
from mellea_skills_compiler.scan.taxonomy_registry import (
    TaxonomyRegistry,
    TaxonomySourceType,
    taxonomy_registry,
)


class TestRegisterBuiltins:
    def test_registers_on_given_registry(self):
        registry = TaxonomyRegistry()
        register_builtins(registry)
        assert registry.mode_types() == ["privacy", "risk"]

    def test_risk_entry(self):
        registry = TaxonomyRegistry()
        register_builtins(registry)
        risk = registry.get("risk")
        assert risk.source_type == TaxonomySourceType.AI_ATLAS_NEXUS
        assert risk.resource == "ibm-risk-atlas"
        assert risk.extension is None  # shared taxonomy, no default scanner yet

    def test_privacy_entry(self):
        registry = TaxonomyRegistry()
        register_builtins(registry)
        privacy = registry.get("privacy")
        assert privacy.source_type == TaxonomySourceType.ENUM
        assert privacy.resource == "Harm"
        assert privacy.package == "skillprivus.shared.data_move"
        assert privacy.extension == "skillprivus"

    def test_does_not_touch_the_default_registry(self):
        before = taxonomy_registry.mode_types()
        register_builtins(TaxonomyRegistry())
        assert taxonomy_registry.mode_types() == before

    def test_package_import_registers_defaults(self):
        import mellea_skills_compiler.scan  # noqa: F401

        assert {"risk", "privacy"} <= set(taxonomy_registry)
