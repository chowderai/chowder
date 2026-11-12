"""Tests for ``Tagged[T]`` — the branching envelope."""

from __future__ import annotations

import dataclasses

import pytest
from chowder.pipeline import Tagged


def test_tagged_holds_channel_and_value() -> None:
    t: Tagged[int] = Tagged(channel="FAST", value=42)
    assert t.channel == "FAST"
    assert t.value == 42


def test_tagged_is_frozen() -> None:
    t: Tagged[int] = Tagged(channel="FAST", value=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.channel = "HYBRID"  # type: ignore[misc]


def test_tagged_is_generic_over_value_type() -> None:
    int_t: Tagged[int] = Tagged(channel="A", value=1)
    str_t: Tagged[str] = Tagged(channel="A", value="x")
    assert int_t.value == 1
    assert str_t.value == "x"
