"""The no-PyAV assertion itself must not depend on installing PyAV."""

import sys
from types import SimpleNamespace

import pytest

from tests._media_guards import forbid_pyav


def test_guard_without_pyav_installed(monkeypatch):
    monkeypatch.delitem(sys.modules, "av", raising=False)
    forbid_pyav(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match="import PyAV"):
        __import__("av")
    assert __import__("math").sqrt(4) == 2


def test_guard_blocks_already_loaded_pyav(monkeypatch):
    loaded = SimpleNamespace(open=lambda: None)
    monkeypatch.setitem(sys.modules, "av", loaded)
    forbid_pyav(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match="open PyAV"):
        loaded.open()
