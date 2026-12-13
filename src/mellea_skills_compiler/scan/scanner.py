"""Scan skill specifications against a registered taxonomy.

Flow: validate the target (one skill, or a folder of skills) -> look up the taxonomy for
``mode`` -> load the scanner (``scanner`` if given, else the mode's default) -> the scanner
scans and writes its files plus a normalized ``scan_report.json`` into the output directory.

Taxonomies belong to modes, not to scanners: any installed scanner can be run against any
mode. A scanner that cannot use the taxonomy it is given raises ``ValueError``.

Scanner extension contract (entry-point group ``mellea_skills_compiler.scanners``)::

    def scan(corpus_dir: Path, taxonomy, provider: str | None, model: str | None,
             output_dir: Path, cache_dir: Path, **options) -> dict   # {"report_path": str, ...}

``cache_dir`` (``./scan-reports/.cache/<scanner>``) is where the scanner may keep results it
can reuse across scans; it sits outside the timestamped output folders so later scans find it.

``options`` are scanner-specific settings from ``--scanner-option KEY=VALUE`` (string values;
the scanner converts and validates them, and should warn about keys it doesn't know).

``scan_report.json`` follows the ``mellea-skills-compiler/scan-report/0.1`` shape: one entry per
skill with ``status`` and ``findings`` (each pinned to ``evidence.file`` / ``evidence.lines``).
"""

from __future__ import annotations

import json
from datetime import datetime
from logging import Logger
from pathlib import Path
from typing import Dict, List, Optional

from mellea_skills_compiler import CACHE_DIR
from mellea_skills_compiler.enums import SpecFileFormat
from mellea_skills_compiler.extensions import (
    MSC_SCANNERS_GROUP,
    discover_extensions,
    load_extension,
)
from mellea_skills_compiler.scan.taxonomy_registry import (
    TaxonomyRegistry,
    taxonomy_registry,
)
from mellea_skills_compiler.toolkit.logging import configure_logger


LOGGER: Logger = configure_logger()

SCAN_REPORT_FILE = "scan_report.json"
_RESERVED_OPTIONS = ("corpus_dir", "taxonomy", "provider", "model", "output_dir", "cache_dir")
SCAN_REPORTS_DIR = "scan-reports"
SPEC_FILES = (SpecFileFormat.SKILL_FILE_MD, SpecFileFormat.SPEC_FILE_MD)

def is_skill_dir(path: Path) -> bool:
    """A skill folder holds a SKILL.md or a spec.md."""
    return path.is_dir() and any((path / name).is_file() for name in SPEC_FILES)


class SkillScanner:
    """Scan skill specifications against the taxonomy of a mode type."""

    def __init__(self, registry: TaxonomyRegistry = taxonomy_registry) -> None:
        self.registry = registry

    def scan(
        self,
        target: Path,
        mode: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        output_dir: Optional[Path] = None,
        scanner: Optional[str] = None,
        options: Optional[Dict[str, str]] = None,
    ) -> Path:
        """Run a scan and return the path of the scan report.

        Args:
            target: A skill folder (with ``SKILL.md`` or ``spec.md``), or a folder of skill folders.
            mode: Taxonomy mode type registered in the taxonomy registry (e.g. ``privacy``).
            provider: Inference provider, passed to the extension as is (the extension
                validates it; for SkillPrivus see its README).
            model: Model id for that provider; ``None`` = the extension's default.
            output_dir: Where the extension writes. Default:
                ``./scan-reports/<mode>/<dd-mm-YYYY_HH-MM-SS>``.
            scanner: Scanner extension to run; ``None`` = the mode's default scanner.
            options: Scanner-specific settings passed through as keyword arguments
                (e.g. ``{"runs": "3"}`` for SkillPrivus).

        Raises:
            ValueError: ``target`` is not a directory, or contains no skill.
            KeyError: ``mode`` is not registered.
            LookupError: no ``scanner`` given and the mode has no default scanner.
            LookupError / ImportError: the extension is not installed / fails to import.
            FileNotFoundError: the extension did not write a scan report.
        """
        # Validate the target first so we fail before touching the registry or disk.
        skills = self.find_skills(target)
        options = dict(options or {})
        clash = sorted(set(options) & set(_RESERVED_OPTIONS))
        if clash:
            raise ValueError(
                f"Scanner options can't set {clash}; use the matching scan arguments instead."
            )

        if mode not in self.registry:
            raise KeyError(
                f"Unknown scan mode '{mode}'. Available modes: {self.registry.mode_types()}"
            )
        taxonomy_entry = self.registry.get(mode)

        scanner_name = scanner or taxonomy_entry.extension
        if not scanner_name:
            installed = sorted(discover_extensions(MSC_SCANNERS_GROUP)) or "none"
            raise LookupError(
                f"Mode '{mode}' has no default scanner; choose one with --scanner "
                f"(installed scanners: {installed})."
            )
        # Resolve the extension before creating any output (fails fast if not installed).
        ext_fn = load_extension(scanner_name, group=MSC_SCANNERS_GROUP)
        taxonomy = taxonomy_entry.load()

        output_dir = Path(
            output_dir
            or target
            / SCAN_REPORTS_DIR
            / mode
            / datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
        ).resolve()
        # Shared across scans (and outside any --output), so unchanged skills are reused.
        cache_dir = (CACHE_DIR / SCAN_REPORTS_DIR / scanner_name).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        LOGGER.info(
            f"Scanning {len(skills)} skill(s) in {target} with '{scanner_name}' "
            f"(mode: {mode}, taxonomy: {taxonomy_entry.resource})"
        )
        LOGGER.info(f"Output directory: {output_dir}")
        LOGGER.info(f"Cache directory: {cache_dir}")

        result = ext_fn(
            corpus_dir=target,
            taxonomy=taxonomy,
            provider=provider,
            model=model,
            output_dir=output_dir,
            cache_dir=cache_dir,
            **options,
        )

        report_path = Path(
            (result or {}).get("report_path") or output_dir / SCAN_REPORT_FILE
        )
        if not report_path.is_file():
            raise FileNotFoundError(
                f"Scanner '{scanner_name}' finished without writing "
                f"{SCAN_REPORT_FILE} in {output_dir}."
            )
        self._log_summary(report_path)
        return report_path

    @staticmethod
    def find_skills(target: Path) -> List[Path]:
        """Return the skill folders to scan: ``target`` itself, or its skill sub-folders.

        Sub-folders without a SKILL.md / spec.md (e.g. a report folder) are skipped with a
        warning rather than failing the whole scan.
        """
        target = Path(target)
        if not target.is_dir():
            raise ValueError(f"target: {target} must be a skill folder or a folder of skills.")
        if is_skill_dir(target):
            return [target]
        skills, ignored = [], []
        for sub in sorted(p for p in target.iterdir() if p.is_dir()):
            (skills if is_skill_dir(sub) else ignored).append(sub)
        if ignored:
            LOGGER.warning(
                f"Ignoring {len(ignored)} folder(s) without {' or '.join(SPEC_FILES)}: "
                + ", ".join(p.name for p in ignored[:10])
                + (" ..." if len(ignored) > 10 else "")
            )
        if not skills:
            raise ValueError(
                f"target: {target} contains no skill (no sub-folder with "
                f"{' or '.join(SPEC_FILES)})."
            )
        return skills

    @staticmethod
    def _log_summary(report_path: Path) -> None:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            LOGGER.warning(f"Could not read scan report {report_path}: {e}")
            return
        skills = report.get("skills", [])
        flagged = [s for s in skills if s.get("violations")]
        LOGGER.info(
            f"Scanned {len(skills)} skill(s): {len(flagged)} with potential violations, "
            f"{sum(1 for s in skills if s.get('status') == 'skipped')} skipped, "
            f"{sum(1 for s in skills if s.get('status') == 'error')} errored."
        )
        for s in flagged:
            LOGGER.info(f"  {s.get('skill')}: {s.get('violations')} potential violation(s)")
        LOGGER.info(f"Scan report: {report_path}")


skill_scanner = SkillScanner()
