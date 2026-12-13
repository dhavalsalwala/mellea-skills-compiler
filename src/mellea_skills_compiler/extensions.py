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

import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional


MSC_SCANNERS_GROUP = "mellea_skills_compiler.scanners"


@dataclass(frozen=True)
class KnownExtension:
    """An extension that ``mellea-skills install <name>`` knows where to find.

    Extensions live in their own repositories and are installed as Python packages into
    the compiler's environment; once installed, their entry point makes them available.
    """

    name: str
    package: str
    group: str
    source: Optional[str]
    """Default pip source (e.g. ``git+https://github.com/<org>/<repo>.git``); None = not
    published yet, so ``--source`` is required."""
    extras: str = ""


KNOWN_EXTENSIONS: Dict[str, KnownExtension] = {
    "skillprivus": KnownExtension(
        name="skillprivus",
        package="skillprivus",
        group=MSC_SCANNERS_GROUP,
        # TODO: set to the public GitHub repository once SkillPrivus is published there.
        source=None,
        extras="anthropic",
    ),
}


def pip_requirement(ext: KnownExtension, source: Optional[str] = None) -> str:
    """Build the pip requirement for ``ext`` from ``source`` (a folder, a git/https URL,
    or a full requirement) or from the extension's default source."""
    src: Optional[str] = source or ext.source
    if not src:
        raise LookupError(
            f"'{ext.name}' has no published location yet; pass --source with a folder or "
            f"git URL (e.g. --source git+https://github.com/<org>/{ext.package}.git)."
        )
    extras: str = f"[{ext.extras}]" if ext.extras else ""
    if Path(src).expanduser().is_dir():
        return f"{Path(src).expanduser().resolve()}{extras}"
    if " @ " in src:  # already a full requirement
        return src
    if src.startswith(("git+", "https://", "http://", "file://")):
        url: str = src if src.startswith(("git+", "file://")) or src.endswith((".whl", ".tar.gz", ".zip")) else f"git+{src}"
        return f"{ext.package}{extras} @ {url}"
    raise ValueError(f"--source must be a folder or a URL, got '{src}'.")


def install_extension(
    name: str,
    source: Optional[str] = None,
    upgrade: bool = False,
    editable: bool = False,
    runner: Callable[[List[str]], int] = lambda argv: subprocess.call(argv),
) -> EntryPoint:
    """pip-install a known extension into this Python environment and return its entry point.

    ``upgrade`` reinstalls the extension (also for git/folder sources, whose version may not
    change); ``editable`` installs a local folder in development mode.

    Raises:
        LookupError: unknown extension, no source, or installed but not registered.
        RuntimeError: pip failed.
    """
    try:
        ext: KnownExtension = KNOWN_EXTENSIONS[name]
    except KeyError:
        raise LookupError(
            f"Unknown extension '{name}'. Known extensions: {sorted(KNOWN_EXTENSIONS)}."
        ) from None
    requirement: str = pip_requirement(ext, source)
    pip: List[str] = [sys.executable, "-m", "pip", "install"]
    if editable:
        if not Path(requirement.split(sep="[")[0]).is_dir():
            raise ValueError("--editable needs --source pointing to a local folder.")
        steps = [pip + ["--editable", requirement]]
    elif upgrade:
        # Reinstall the extension itself, then let pip add any new dependencies.
        steps = [pip + ["--upgrade", "--force-reinstall", "--no-deps", requirement],
                 pip + [requirement]]
    else:
        steps = [pip + [requirement]]
    for argv in steps:
        if runner(argv) != 0:
            raise RuntimeError(f"pip failed: {' '.join(argv)}")
    return require_extension(ext.name, ext.group)


def discover_extensions(group: str) -> Dict[str, EntryPoint]:
    return {ep.name: ep for ep in entry_points(group=group)}


def require_extension(name: str, group: str) -> EntryPoint:
    """Return the entry point for ``name`` without importing it.

    Cheap check used to fail fast, before any taxonomy is loaded or output written.

    Raises:
        LookupError: no installed distribution registers ``name``.
    """
    extensions: Dict[str, EntryPoint] = discover_extensions(group)
    try:
        return extensions[name]
    except KeyError:
        installed: Union[List[str], Literal['none']] = sorted(extensions) or "none"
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
    extension: EntryPoint = require_extension(name, group)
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
