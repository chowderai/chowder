"""Tests for ``WorkUnit[T]`` — the generic carrier."""

from __future__ import annotations

import pytest
from chowder._cancel import QueryCancelledError
from chowder.pipeline import WorkUnit


@pytest.mark.parametrize(
    "error_type", [RuntimeError, QueryCancelledError, KeyboardInterrupt, SystemExit]
)
def test_unit_id_factory_failure_never_becomes_an_empty_identity(monkeypatch, error_type):
    import uuid

    error = error_type("unit identity unavailable")

    def fail():
        raise error

    monkeypatch.setattr(uuid, "uuid4", fail)
    with pytest.raises(error_type, match="unit identity unavailable"):
        WorkUnit(payload=1, parent_id="p")
    # Explicit IDs remain independent of the default factory.
    assert WorkUnit(payload=1, parent_id="p", unit_id="explicit").unit_id == "explicit"


def test_work_unit_constructs_with_required_fields() -> None:
    unit: WorkUnit[int] = WorkUnit(payload=42, parent_id="doc-1")
    assert unit.payload == 42
    assert unit.parent_id == "doc-1"
    assert unit.sequence == 0
    assert unit.total_in_parent == 1
    assert unit.metadata == {}
    assert unit.unit_id


def test_work_unit_unit_id_is_unique() -> None:
    a: WorkUnit[int] = WorkUnit(payload=1, parent_id="p")
    b: WorkUnit[int] = WorkUnit(payload=2, parent_id="p")
    assert a.unit_id != b.unit_id


def test_work_unit_is_frozen() -> None:
    unit: WorkUnit[int] = WorkUnit(payload=1, parent_id="p")
    # The native carrier raises AttributeError on mutation; immutability is the contract.
    with pytest.raises(AttributeError):
        unit.payload = 2  # type: ignore[misc]


def test_work_unit_is_generic_over_payload_type() -> None:
    int_unit: WorkUnit[int] = WorkUnit(payload=1, parent_id="p")
    str_unit: WorkUnit[str] = WorkUnit(payload="hi", parent_id="p")
    list_unit: WorkUnit[list[int]] = WorkUnit(payload=[1, 2, 3], parent_id="p")

    assert int_unit.payload == 1
    assert str_unit.payload == "hi"
    assert list_unit.payload == [1, 2, 3]


def test_work_unit_metadata_is_per_instance() -> None:
    a: WorkUnit[int] = WorkUnit(payload=1, parent_id="p")
    b: WorkUnit[int] = WorkUnit(payload=2, parent_id="p")
    a.metadata["x"] = 1
    assert "x" not in b.metadata
