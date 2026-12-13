"""Unit tests for the generic entry-point extension loader."""

from importlib.metadata import EntryPoint
from typing import List

import pytest

from mellea_skills_compiler import extensions
from mellea_skills_compiler.extensions import (
    MSC_SKILL_SCANNERS_GROUP,
    discover_extensions,
    load_extension,
    require_extension,
)


OTHER_GROUP = "mellea_skills_compiler.other"


def _patch_entry_points(monkeypatch: pytest.MonkeyPatch, eps: List[EntryPoint]) -> None:
    """Make ``extensions.entry_points(group=...)`` return only ``eps`` of that group."""
    monkeypatch.setattr(
        extensions,
        "entry_points",
        lambda *, group: [ep for ep in eps if ep.group == group],
    )


class TestDiscoverExtensions:
    def test_group_constant(self):
        assert MSC_SKILL_SCANNERS_GROUP == "mellea_skills_compiler.scanners"

    def test_maps_names_to_entry_points(self, monkeypatch):
        a = EntryPoint("a", "os.path:join", MSC_SKILL_SCANNERS_GROUP)
        b = EntryPoint("b", "os.path:split", MSC_SKILL_SCANNERS_GROUP)
        _patch_entry_points(monkeypatch, [a, b])
        assert discover_extensions(MSC_SKILL_SCANNERS_GROUP) == {"a": a, "b": b}

    def test_only_returns_requested_group(self, monkeypatch):
        a = EntryPoint("a", "os.path:join", MSC_SKILL_SCANNERS_GROUP)
        o = EntryPoint("o", "os.path:join", OTHER_GROUP)
        _patch_entry_points(monkeypatch, [a, o])
        assert list(discover_extensions(OTHER_GROUP)) == ["o"]

    def test_empty_group(self, monkeypatch):
        _patch_entry_points(monkeypatch, [])
        assert discover_extensions(MSC_SKILL_SCANNERS_GROUP) == {}


class TestRequireExtension:
    def test_returns_entry_point_without_importing(self, monkeypatch):
        # The target module does not exist: require_extension must not import it.
        ep = EntryPoint("ghost", "no_such_module_xyz:fn", MSC_SKILL_SCANNERS_GROUP)
        _patch_entry_points(monkeypatch, [ep])
        assert require_extension("ghost", MSC_SKILL_SCANNERS_GROUP) is ep

    def test_unknown_name_raises_lookup_error(self, monkeypatch):
        _patch_entry_points(
            monkeypatch, [EntryPoint("a", "os.path:join", MSC_SKILL_SCANNERS_GROUP)]
        )
        with pytest.raises(LookupError) as exc:
            require_extension("missing", MSC_SKILL_SCANNERS_GROUP)
        message = str(exc.value)
        assert "'missing'" in message
        assert MSC_SKILL_SCANNERS_GROUP in message
        assert "installed: a" in message  # lists what is installed

    def test_no_extensions_installed_says_none(self, monkeypatch):
        _patch_entry_points(monkeypatch, [])
        with pytest.raises(LookupError, match="installed: none"):
            require_extension("x", MSC_SKILL_SCANNERS_GROUP)

    def test_name_in_other_group_is_not_found(self, monkeypatch):
        _patch_entry_points(
            monkeypatch, [EntryPoint("a", "os.path:join", OTHER_GROUP)]
        )
        with pytest.raises(LookupError):
            require_extension("a", MSC_SKILL_SCANNERS_GROUP)


class TestLoadExtension:
    def test_returns_the_callable(self, monkeypatch):
        import os.path

        _patch_entry_points(
            monkeypatch, [EntryPoint("join", "os.path:join", MSC_SKILL_SCANNERS_GROUP)]
        )
        assert load_extension("join", MSC_SKILL_SCANNERS_GROUP) is os.path.join

    def test_not_installed_raises_lookup_error(self, monkeypatch):
        _patch_entry_points(monkeypatch, [])
        with pytest.raises(LookupError):
            load_extension("nope", MSC_SKILL_SCANNERS_GROUP)

    def test_non_callable_raises_type_error(self, monkeypatch):
        _patch_entry_points(
            monkeypatch, [EntryPoint("sep", "os:sep", MSC_SKILL_SCANNERS_GROUP)]
        )
        with pytest.raises(TypeError, match="must resolve to a callable.*str"):
            load_extension("sep", MSC_SKILL_SCANNERS_GROUP)

    def test_import_failure_is_chained(self, monkeypatch):
        _patch_entry_points(
            monkeypatch,
            [EntryPoint("broken", "no_such_module_xyz:fn", MSC_SKILL_SCANNERS_GROUP)],
        )
        with pytest.raises(ImportError, match="installed but failed to import") as exc:
            load_extension("broken", MSC_SKILL_SCANNERS_GROUP)
        assert isinstance(exc.value.__cause__, ImportError)
        assert "no_such_module_xyz" in str(exc.value)


# ── install / update ──────────────────────────────────────────────────────────

import sys as _sys

from mellea_skills_compiler import extensions as _ext


class TestInstallExtension:
    def _run(self, monkeypatch, tmp_path=None, **kw):
        calls = []
        monkeypatch.setattr(_ext, "require_extension", lambda name, group: name)
        result = _ext.install_extension("skillprivus", runner=lambda argv: calls.append(argv) or 0, **kw)
        return result, calls

    def test_unknown_extension(self):
        with pytest.raises(LookupError, match="Unknown extension 'nope'"):
            _ext.install_extension("nope", runner=lambda argv: 0)

    def test_unpublished_needs_source(self, monkeypatch):
        monkeypatch.setitem(_ext.KNOWN_EXTENSIONS, "skillprivus", _ext.KNOWN_EXTENSIONS["skillprivus"].__class__(
            name="skillprivus", package="skillprivus", group=_ext.MSC_SKILL_SCANNERS_GROUP, source=None))
        with pytest.raises(LookupError, match="--source"):
            _ext.install_extension("skillprivus", runner=lambda argv: 0)

    def test_git_source(self, monkeypatch):
        _, calls = self._run(monkeypatch, source="https://github.com/org/skillprivus.git")
        assert calls == [[_sys.executable, "-m", "pip", "install",
                          "skillprivus[anthropic] @ git+https://github.com/org/skillprivus.git"]]

    def test_folder_source_editable(self, monkeypatch, tmp_path):
        _, calls = self._run(monkeypatch, source=str(tmp_path), editable=True)
        assert calls == [[_sys.executable, "-m", "pip", "install", "--editable",
                          f"{tmp_path.resolve()}[anthropic]"]]

    def test_update_reinstalls_then_adds_deps(self, monkeypatch, tmp_path):
        _, calls = self._run(monkeypatch, source=str(tmp_path), upgrade=True)
        assert calls[0][4:7] == ["--upgrade", "--force-reinstall", "--no-deps"]
        assert calls[1][4:] == [f"{tmp_path.resolve()}[anthropic]"]

    def test_pip_failure(self, monkeypatch, tmp_path):
        with pytest.raises(RuntimeError, match="pip failed"):
            _ext.install_extension("skillprivus", source=str(tmp_path), runner=lambda argv: 1)

    def test_editable_needs_folder(self, monkeypatch):
        with pytest.raises(ValueError, match="local folder"):
            _ext.install_extension("skillprivus", source="https://github.com/org/x.git",
                                   editable=True, runner=lambda argv: 0)
