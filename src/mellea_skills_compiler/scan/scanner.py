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
from enum import Enum
from logging import Logger
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ai_atlas_nexus.ai_risk_ontology.datamodel.ai_risk_ontology import Risk
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel

from mellea_skills_compiler import CACHE_DIR
from mellea_skills_compiler.enums import SpecFileFormat
from mellea_skills_compiler.extensions import (
    MSC_SKILL_SCANNERS_GROUP,
    discover_extensions,
    load_extension,
)
from mellea_skills_compiler.scan.taxonomy_registry import (
    TaxonomyEntry,
    TaxonomyRegistry,
    taxonomy_registry,
)
from mellea_skills_compiler.toolkit.logging import configure_logger


console: Console = Console(log_time=True)

LOGGER: Logger = configure_logger()

SCAN_REPORTS_DIR = "scan-reports"
SCAN_REPORT_FILE = "scan_report.json"
_RESERVED_OPTIONS = ("corpus_dir", "taxonomy", "provider", "model", "output_dir", "cache_dir")


def _is_skill_dir(path: Path) -> bool:
    """A skill folder holds a SKILL.md or a spec.md."""
    return path.is_dir() and any((path / name).is_file() for name in SpecFileFormat.list())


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

        # clears screen
        console.clear(home=False)

        # print skill scanner header
        console.rule(
            title=f"[bold yellow] Mellea Skills Compiler - Skill Scanner[/]"
        )
        console.print(
            f"[bold blue] \nTarget: {str(target)}[/]", justify="center"
        )
        console.print()

        # Validate the target first so we fail before touching the registry or disk.
        skills: List[Path] = self.find_skills(target)

        # set scanner config options if available
        options: Dict[str, str] = dict(options or {})

        clash: List[str] = sorted(set(options) & set(_RESERVED_OPTIONS))
        if clash:
            raise ValueError(
                f"Scanner options can't set {clash}; use the matching scan arguments instead."
            )

        # The mode type must be registered in the taxonomy registry (e.g. 'risk', 'privacy')
        if mode not in self.registry:
            raise KeyError(
                f"Unknown scan mode '{mode}'. Available modes: {self.registry.mode_types()}"
            )

        # Entry only: where the taxonomy lives and which extension scans it.
        # The taxonomy itself is loaded lazily, right before it is handed over.
        taxonomy_entry: TaxonomyEntry = self.registry.get(mode_type=mode)

        # Use the explicitly requested scanner, or fall back to the mode's default scanner.
        scanner_name: Optional[str] = scanner or taxonomy_entry.extension
        if not scanner_name:
            installed: str = ", ".join(sorted(discover_extensions(group=MSC_SKILL_SCANNERS_GROUP))) or "none"
            raise LookupError(
                f"Mode '{mode}' has no default scanner; choose one with --scanner "
                f"(installed scanners: {installed})."
            )

        # Resolve the extension before creating any output (fails fast if not installed).
        ext_fn: Callable[..., object] = load_extension(name=scanner_name, group=MSC_SKILL_SCANNERS_GROUP)
        taxonomy: Union[ List[Risk], type[Enum], Dict[str, Any], List[Any]] = taxonomy_entry.load()

        # if output_dir is None, each run writes to a fresh timestamped folder next to the skills directory:
        # <target>/scan-reports/<mode>/<dd-mm-YYYY_HH-MM-SS>
        output_dir: Path = Path(
            output_dir
            or target
            / SCAN_REPORTS_DIR
            / mode
            / datetime.now().strftime(format="%d-%m-%Y_%H-%M-%S")
        ).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        # Shared across scans (and outside any --output), so unchanged skills are reused.
        cache_dir: Path = (CACHE_DIR / SCAN_REPORTS_DIR / scanner_name).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)

        LOGGER.info(
            msg=f"Scanning {len(skills)} skill(s) in {target} with '{scanner_name}' "
            f"(mode: {mode}, taxonomy: {taxonomy_entry.resource})"
        )
        LOGGER.info(msg=f"Output directory: {output_dir}")
        LOGGER.info(msg=f"Cache directory: {cache_dir}")
        console.print()

        result: Any = ext_fn(
            corpus_dir=target,
            taxonomy=taxonomy,
            provider=provider,
            model=model,
            output_dir=output_dir,
            cache_dir=cache_dir,
            **options,
        )

        report_path: Path = Path(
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
        target: Path = Path(target)
        if not target.is_dir():
            raise ValueError(f"target: {target} must be a skill folder or a folder of skills.")
        if _is_skill_dir(path=target):
            return [target]
        skills, ignored = [], []
        for sub in sorted(p for p in target.iterdir() if p.is_dir() and p.name != SCAN_REPORTS_DIR):
            (skills if _is_skill_dir(path=sub) else ignored).append(sub)
        if ignored:
            LOGGER.warning(
                msg=f"Ignoring {len(ignored)} folder(s) without {' or '.join(SpecFileFormat.list())}: "
                + ", ".join(p.name for p in ignored[:10])
                + (" ..." if len(ignored) > 10 else "")
            )
        if not skills:
            raise ValueError(
                f"target: {target} contains no skill (no sub-folder with "
                f"{' or '.join(SpecFileFormat.list())})."
            )
        return skills

    @staticmethod
    def _log_summary(report_path: Path) -> None:
        try:
            report = json.loads(s=report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            LOGGER.warning(msg=f"Could not read scan report {report_path}: {e}")
            return
        skills = report.get("skills", [])
        flagged: List[Any] = [s for s in skills if s.get("violations")]
        LOGGER.info(
            msg=f"Scanned {len(skills)} skill(s): {len(flagged)} with potential violations, "
            f"{sum(1 for s in skills if s.get('status') == 'skipped')} skipped, "
            f"{sum(1 for s in skills if s.get('status') == 'error')} errored."
        )
        for s in flagged:
            LOGGER.info(msg=f"  {s.get('skill')}: {s.get('violations')} potential violation(s)")
        LOGGER.info(msg=f"Scan report: {report_path}")


skill_scanner: SkillScanner = SkillScanner()
