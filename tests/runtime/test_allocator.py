"""``limit_malloc_arenas`` is process-wide and one-shot; these tests drive it through a reset."""

from __future__ import annotations

import platform

import pytest
from chowder.runtime import allocator


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(allocator, "_decided", False)
    monkeypatch.setattr(allocator, "_applied", None)
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.delenv(allocator.ENV, raising=False)


@pytest.mark.skipif(platform.system() != "Linux", reason="glibc only")
def test_default_caps_arenas_on_glibc(fresh: None) -> None:
    applied = allocator.limit_malloc_arenas()
    # None when unsupported, unavailable, or refused by the allocator.
    assert applied in (allocator.DEFAULT_ARENAS, None)
    assert allocator.limit_malloc_arenas() == applied


def test_zero_disables(fresh: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(allocator.ENV, "0")
    assert allocator.limit_malloc_arenas() is None


def test_operator_setting_wins(fresh: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MALLOC_ARENA_MAX", "2")
    assert allocator.limit_malloc_arenas() is None


def test_off_linux_is_a_no_op(fresh: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(allocator.platform, "system", lambda: "Darwin")
    assert allocator.limit_malloc_arenas() is None
