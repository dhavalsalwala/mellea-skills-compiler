"""Generic loader for extensions discovered through Python entry points.

An extension is a separately installed distribution that plugs a callable into
``msc``. It advertises itself in its own ``pyproject.toml`` under an
*entry-point group*, which names the kind of extension and the contract its
callables must satisfy::

    [project.entry-points."<group>"]
    <name> = "<module>:<callable>"

* The *group* selects the extension point, e.g. ``MSC_SCANNERS_GROUP``
  (``"mellea_skills_compiler.scanners"``). Every function here takes the group
  explicitly, so new extension points need no change to this module.
* The entry-point *name* is the identifier callers use to refer to the extension.
* The entry-point *value* must resolve to a callable. Its signature is defined by
  the group, not by this module, so ``msc`` never needs to know the extension's
  internal module layout.

Lookup is cheap and import-free (``discover_extensions``, ``require_extension``);
the extension's code is imported only by ``load_extension``.

Example, for the scanners group::

    [project.entry-points."mellea_skills_compiler.scanners"]
    skillprivus = "skillprivus.scanner:scan"

    # contract of the scanners group (see mellea_skills_compiler.scan.scanner)
    def scan(corpus_dir: Path, taxonomy, provider: str | None, model: str | None,
             output_dir: Path, **kwargs) -> dict   # {"report_path": ..., "summary": ...}
"""

from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points
from typing import Callable, Dict


MSC_SCANNERS_GROUP = "mellea_skills_compiler.scanners"


def discover_extensions(group: str) -> Dict[str, EntryPoint]:
    return {ep.name: ep for ep in entry_points(group=group)}


def require_extension(name: str, group: str) -> EntryPoint:
    """Return the entry point for ``name`` without importing it.

    Cheap check used to fail fast, before any taxonomy is loaded or output written.

    Raises:
        LookupError: no installed distribution registers ``name``.
    """
    extensions = discover_extensions(group)
    try:
        return extensions[name]
    except KeyError:
        installed = sorted(extensions) or "none"
        raise LookupError(
            f"Extension '{name}' is not installed (entry-point group "
            f"'{group}'; installed: {installed}). "
            f"Install the package that provides it."
        ) from None


def load_extension(name: str, group: str) -> Callable[..., object]:
    """Import and return the callable registered under ``name``.

    Raises:
        LookupError: the extension is not installed.
        TypeError: the entry point does not resolve to a callable.
        ImportError: the extension is installed but fails to import; the original
            error is chained so a missing dependency of the extension is visible.
    """
    extension = require_extension(name, group)
    try:
        fn = extension.load()
    except ImportError as e:
        raise ImportError(
            f"Extension '{name}' ({extension.value}) is installed but failed to import: {e}"
        ) from e
    if not callable(fn):
        raise TypeError(
            f"Extension '{name}' ({extension.value}) must resolve to a callable, "
            f"got {type(fn).__name__}."
        )
    return fn
