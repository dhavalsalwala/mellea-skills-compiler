"""Registry mapping a mode type to the taxonomy that describes it.

Each entry names a ``package`` and a ``resource``:

* ``ai_atlas_nexus`` - ``resource`` is a taxonomy id (e.g. ``"ibm-risk-atlas"``);
  ``load()`` returns the list of ``Risk`` objects.
* ``ENUM`` - ``resource`` is an ``Enum`` class in the module ``package``. ``load()``
  returns the enum class.
* ``JSON`` / ``YAML`` - ``resource`` is a file inside the package; ``load()``
  returns the parsed data.

Example:
    registry = TaxonomyRegistry()
    registry.register("risk", TaxonomySourceType.AI_ATLAS_NEXUS, "ibm-risk-atlas", "skillprivus")

    taxonomy_entry = registry.get(mode_type="risk")
    taxonomy = taxonomy_entry.load("risk")  # List[Risk]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from importlib import import_module, resources
from importlib.resources.abc import Traversable
from pathlib import PureWindowsPath
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Union

import yaml  # type: ignore[import-untyped]

from mellea_skills_compiler.enums import TaxonomySourceType


if TYPE_CHECKING:
    from ai_atlas_nexus.ai_risk_ontology.datamodel.ai_risk_ontology import (  # type: ignore[import-untyped]
        Risk,
    )


@dataclass(frozen=True)
class TaxonomyEntry:
    """Where the taxonomy for a given mode type lives."""

    mode_type: str
    source_type: TaxonomySourceType
    resource: str
    """Path to the Taxonomy file."""
    extension: Optional[str] = None
    """Default scanner for this mode: an entry-point name in ``mellea_skills_compiler.scanners``.

    ``None`` = no default; any installed scanner can still be chosen per scan (``--scanner``).
    The taxonomy belongs to the mode, not to one scanner, so several scanners can share it.
    """
    package: Optional[str] = None
    """Fully qualified importable package name that contains ``resource``.

    Required for every source type except ``ai_atlas_nexus``, where ``resource``
    is a taxonomy id rather than a file or class inside a package.
    """

    def __post_init__(self) -> None:
        if self.extension is not None and not self.extension.strip():
            raise ValueError(
                f"Mode type '{self.mode_type}': extension must be a scanner name or None."
            )
        if self.source_type != TaxonomySourceType.AI_ATLAS_NEXUS and (
            not self.package or not self.package.strip()
        ):
            raise ValueError(
                f"Mode type '{self.mode_type}': package is required for taxonomy registration."
            )
        # Reject resources that could escape the package root (path traversal).
        normalised: str = self.resource.replace("\\", "/")
        if (
            not normalised
            or normalised.startswith("/")
            or PureWindowsPath(self.resource).drive
            or ".." in normalised.split(sep="/")
        ):
            raise ValueError(
                f"Mode type '{self.mode_type}': resource '{self.resource}' must be a "
                "relative path without '..' segments."
            )

    def load(self) -> Union["List[Risk]", type[Enum], Dict[str, Any], List[Any]]:
        """Verify the taxonomy exists and return it.

        * ``ai_atlas_nexus``: ``resource`` is a taxonomy id; return a list of
          ``Risk`` objects from ``get_all_risks()``.
        * ``ENUM``: ``package`` is the importable module and ``resource`` is the
          name of the ``Enum`` class in it (e.g. ``skillprivus.shared.data_move``
          and ``Harm``); returns the ``Enum`` class.
        * ``JSON`` / ``YAML``: ``resource`` is a file inside ``package``; it is
          parsed and returned as data.

        Raises:
            ModuleNotFoundError: the package is not installed.
            TypeError: ``package`` is a module, not a package.
            LookupError: ``package`` has no taxonomy with the given resource id.
            FileNotFoundError: the file does not exist in the package.
            LookupError: (ENUM) the module has no attribute named ``resource``.
            TypeError: (ENUM) ``resource`` is not an ``Enum`` subclass.
            ValueError: the file cannot be read or is not valid JSON / YAML, or the
                source type is not supported.
        """

        if TaxonomySourceType.AI_ATLAS_NEXUS == self.source_type:
            try:
                from ai_atlas_nexus import AIAtlasNexus  # type: ignore[import-untyped]

                taxonomy_risks: List[Any] = AIAtlasNexus().get_all_risks(taxonomy=self.resource)
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    f"Mode type '{self.mode_type}': package 'ai-atlas-nexus' is not installed."
                ) from e
            if not taxonomy_risks:
                raise LookupError(
                    f"Mode type '{self.mode_type}': no taxonomy with id "
                    f"'{self.resource}' in ai-atlas-nexus."
                )
            return taxonomy_risks

        if TaxonomySourceType.ENUM == self.source_type:
            try:
                module: ModuleType = import_module(name=self.package)
            except ModuleNotFoundError as e:
                if e.name and self.package.split(sep=".")[0] == e.name.split(sep=".")[0]:
                    raise ModuleNotFoundError(
                        f"Mode type '{self.mode_type}': package '{self.package}' is not installed."
                    ) from e
                raise  # a dependency of the package is missing
            taxonomy_enum: Optional[Any] = getattr(module, self.resource, None)
            if taxonomy_enum is None:
                raise LookupError(
                    f"Mode type '{self.mode_type}': '{self.package}' has no "
                    f"attribute '{self.resource}'."
                )
            if not (
                isinstance(taxonomy_enum, type) and issubclass(taxonomy_enum, Enum)
            ):
                raise TypeError(
                    f"Mode type '{self.mode_type}': '{self.package}.{self.resource}' "
                    "is not an Enum class."
                )
            return taxonomy_enum

        if self.source_type not in (TaxonomySourceType.JSON, TaxonomySourceType.YAML):
            raise ValueError(
                f"Mode type '{self.mode_type}': unsupported source type '{self.source_type}'."
            )

        try:
            root: Traversable = resources.files(self.package)
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"Mode type '{self.mode_type}': package '{self.package}' is not installed."
            ) from e
        except TypeError as e:
            # Raised when the name is a module, not a package.
            raise TypeError(
                f"Mode type '{self.mode_type}': '{self.package}' is not a package; "
                "provide the package that contains the taxonomy file."
            ) from e
        path: Traversable = root.joinpath(self.resource)

        if not path.is_file():
            raise FileNotFoundError(
                f"Mode type '{self.mode_type}': taxonomy file not found at {path}."
            )

        try:
            with path.open("r", encoding="utf-8") as f:
                if self.source_type == TaxonomySourceType.JSON:
                    taxonomy_json_yaml = json.load(fp=f)
                elif self.source_type == TaxonomySourceType.YAML:
                    taxonomy_json_yaml = yaml.safe_load(stream=f)
                return taxonomy_json_yaml
        except (json.JSONDecodeError, yaml.YAMLError) as e:
            raise ValueError(
                f"Mode type '{self.mode_type}': taxonomy file '{self.resource}' "
                f"is not valid {self.source_type.upper()}: {e}"
            ) from e
        except (OSError, UnicodeDecodeError) as e:
            raise ValueError(
                f"Mode type '{self.mode_type}': cannot read taxonomy file: {e}"
            ) from e


class TaxonomyRegistry:
    """Maintains a mapping of mode type -> taxonomy and loads taxonomies lazily."""

    def __init__(self) -> None:
        self._entries: Dict[str, TaxonomyEntry] = {}
        self._cache: Dict[str, Any] = {}

    # ── Registration ────────────────────────────────────────────────

    def register(
        self,
        mode_type: str,
        source_type: TaxonomySourceType,
        resource: str,
        extension: Optional[str],
        package: Optional[str] = None,
        *,
        validate: bool = False,
    ) -> TaxonomyEntry:
        """Register a LinkML file located in (or relative to) the scan folder.

        By default registration is lazy: nothing is resolved until the taxonomy
        is first used, so imports stay cheap. Pass ``validate=True`` to resolve
        the file immediately and fail fast on typos (missing package or file).
        The entry is not registered if validation fails.
        """
        if mode_type in self._entries:
            raise ValueError(f"Mode type '{mode_type}' is already registered.")
        entry: TaxonomyEntry = TaxonomyEntry(mode_type, source_type, resource, extension, package)
        if validate:
            entry.load()  # raises ModuleNotFoundError / LookupError / FileNotFoundError
        self._entries[entry.mode_type] = entry
        self._cache.pop(entry.mode_type, None)
        return entry

    def unregister(self, mode_type: str) -> None:
        self._entries.pop(mode_type, None)
        self._cache.pop(mode_type, None)

    # ── Lookup ──────────────────────────────────────────────────────

    def __contains__(self, mode_type: str) -> bool:
        return mode_type in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        """Iterate over registered mode types in sorted order."""
        return iter(self.mode_types())

    def mode_types(self) -> List[str]:
        return sorted(self._entries)

    def get(self, mode_type: str) -> TaxonomyEntry:
        try:
            return self._entries[mode_type]
        except KeyError:
            raise KeyError(
                f"No taxonomy registered for mode type '{mode_type}'. "
                f"Registered: {self.mode_types()}"
            ) from None


# Shared default registry. Register built-in mode types here.
taxonomy_registry: TaxonomyRegistry = TaxonomyRegistry()
