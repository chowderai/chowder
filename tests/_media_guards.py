"""Dependency-free guards for tests of native media paths."""

import builtins
import sys

import pytest


def forbid_pyav(monkeypatch: pytest.MonkeyPatch) -> None:
    """After fixture creation, reject PyAV imports and already-loaded container opens."""
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "av" or name.startswith("av."):
            pytest.fail("native media path attempted to import PyAV")
        return original_import(name, *args, **kwargs)

    def forbidden_open(*args, **kwargs):
        pytest.fail("native media path attempted to open PyAV")

    loaded = sys.modules.get("av")
    if loaded is not None:
        monkeypatch.setattr(loaded, "open", forbidden_open)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
