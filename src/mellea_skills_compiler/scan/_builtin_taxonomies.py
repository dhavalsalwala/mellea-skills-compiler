"""Built-in taxonomies shipped with the scanner.

Kept separate from ``scan/__init__.py`` so that ``__init__`` stays an index of
exports and tests can use a fresh ``TaxonomyRegistry`` without the defaults.
"""

from __future__ import annotations

from mellea_skills_compiler.enums import TaxonomySourceType
from mellea_skills_compiler.scan.taxonomy_registry import (
    TaxonomyRegistry,
    taxonomy_registry,
)


def register_builtins(registry: TaxonomyRegistry = taxonomy_registry) -> None:
    """Register the built-in taxonomies on ``registry``."""
    builtins: List = [
        dict(
            mode_type="risk",
            source_type=TaxonomySourceType.AI_ATLAS_NEXUS,
            resource="ibm-risk-atlas",
            # Shared taxonomy with no default scanner yet: choose one per scan with
            # --scanner. SkillPrivus only labels privacy harms and rejects it.
            extension=None,
        ),
        dict(
            mode_type="privacy",
            source_type=TaxonomySourceType.ENUM,
            resource="Harm",
            package="skillprivus.shared.data_move",
            extension="skillprivus",
        ),
    ]
    for spec in builtins:
        registry.register(**spec)  # type: ignore[arg-type]
