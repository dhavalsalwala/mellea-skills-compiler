"""Scan a skill specification against a registered taxonomy.

Flow: resolve the skill spec -> look up the taxonomy for ``mode`` in the
taxonomy registry -> ask an LLM which taxonomy labels apply -> write the
findings as JSON.
"""

from __future__ import annotations

from datetime import datetime
from logging import Logger
from pathlib import Path
from typing import Optional

from mellea_skills_compiler.enums import SpecFileFormat
from mellea_skills_compiler.extensions import MSC_SCANNERS_GROUP, load_extension
from mellea_skills_compiler.scan.taxonomy_registry import (
    TaxonomyRegistry,
    taxonomy_registry,
)
from mellea_skills_compiler.toolkit.logging import configure_logger


LOGGER: Logger = configure_logger()


class SkillScanner:
    """Scan a skill specification against the taxonomy of a mode type."""

    def __init__(self, registry: TaxonomyRegistry = taxonomy_registry) -> None:
        self.registry = registry

    def scan(
        self,
        target: Path,
        mode: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Path:
        """Run a scan and return the path of the JSON report.

        Args:
            target: A skill ``SKILL.md`` / ``spec.md`` file, or a skills directory.
            mode: Taxonomy mode type registered in the taxonomy registry.
            provider: Inference engine, ``ollama`` (default) or ``vllm``.
            model: Model name; defaults to the engine's risk model.

        Raises:
            FileNotFoundError: no spec file found at ``target``.
            KeyError: ``mode`` is not registered.
            ValueError: unknown ``provider`` or an unparsable model response.
        """
        # Validate the target first so we fail before touching the registry or disk.
        self._resolve_target_skill_dir(target)

        # The mode must be registered in the taxonomy registry (e.g. 'risk', 'privacy').
        if mode not in self.registry:
            raise KeyError(
                f"Unknown scan mode '{mode}'. Available modes: {self.registry.mode_types()}"
            )

        # Entry only: where the taxonomy lives and which extension scans it.
        # The taxonomy itself is loaded lazily, right before it is handed over.
        taxonomy_entry = self.registry.get(mode)
        LOGGER.info(
            f"Scanning {target} against {mode}, taxonomy: {taxonomy_entry.resource}"
        )

        # Each run writes to a fresh timestamped folder next to the skills directory:
        # <target parent>/report/<dd-mm-YYYY_HH-MM-SS>
        output_dir = (
            target.parent / "report" / datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        # Resolve the scanner extension named by the taxonomy entry through its
        # entry point (group MSC_SCANNERS_GROUP). Raises LookupError if it is not
        # installed and ImportError if it is installed but fails to import.
        ext_fn = load_extension(taxonomy_entry.extension, group=MSC_SCANNERS_GROUP)

        # Hand over the skills directory, the loaded taxonomy and the inference
        # settings; the extension writes its results into output_dir.
        ext_fn(
            corpus_dir=target,
            taxonomy=taxonomy_entry.load(),
            provider=provider,
            model=model,
            output_dir=output_dir,
        )

    @staticmethod
    def _resolve_target_skill_dir(target: Path) -> Path:
        # The target must be a directory that contains one sub-directory per skill.
        if target.is_dir():
            # Only immediate sub-directories count as skills; loose files are ignored.
            skill_dirs = [skill for skill in target.iterdir() if skill.is_dir()]
            # Every skill folder must contain a SKILL.md or spec.md.
            for skill_dir in skill_dirs:
                if (skill_dir / SpecFileFormat.SKILL_FILE_MD).is_file() or (
                    skill_dir / SpecFileFormat.SPEC_FILE_MD
                ).is_file():
                    continue  # valid skill folder
                raise FileNotFoundError(
                    f"No {SpecFileFormat.SKILL_FILE_MD} or {SpecFileFormat.SPEC_FILE_MD} in {skill_dir}."
                )
        else:
            # A single file (or a missing path) is not accepted.
            raise ValueError(f"target: {target} must be a directory containing skills.")


skill_scanner = SkillScanner()
