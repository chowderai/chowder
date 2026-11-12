"""Structural-predicate pushdown bounds (mechanism #3) — ``src/pushdown_bounds.rs``.

``_grid_bounds`` (video/audio sampling grid) and ``_size_bounds`` (``read_images`` byte size) turn
pushed ``(column, op, literal)`` triples into a range the source may skip outside of.

These are worth a table of their own because their failure mode is SILENT. The predicates are
pushed ``Inexact``, so a ``FilterExec`` above re-checks every row: over-emitting is merely slower,
but under-emitting drops rows that should have matched, and nothing downstream can notice. Every
case below where the expectation is "doesn't constrain" is guarding that asymmetry, not an edge
case for its own sake.

The expected values were frozen from the Python implementations these replaced, after a 3036-case
differential run over the awkward literals showed zero divergence.
"""

from __future__ import annotations

from typing import Any

import pytest
from chowder.arrow._producer.image import _size_bounds
from chowder.arrow._producer.media._decode import _grid_bounds

# (filters, window_s, expected (k_lo, k_hi))
GRID_CASES: list[tuple[Any, float, tuple[int, int | None]]] = [
    ([("frame_timestamp_s", ">=", 10)], 5.0, (1, None)),
    ([("frame_timestamp_s", "<=", 20)], 5.0, (0, 5)),
    ([("frame_timestamp_s", ">=", 10), ("frame_timestamp_s", "<=", 20)], 5.0, (1, 5)),
    # end_s is an END-of-window time: window k ends at (k+1)*window_s.
    ([("end_s", "<", 30)], 3.0, (0, 10)),
    ([("start_s", ">", 5)], 1.0, (4, None)),
    # SQL-facing numbers are one-based; the returned private grid bounds remain zero-based.
    ([("window_number", ">=", 7)], 1.0, (6, None)),
    ([("window_number", "<=", 4)], 2.0, (0, 3)),
    ([("frame_timestamp_s", "!=", 10)], 5.0, (0, None)),
    ([("nope", ">=", 10)], 5.0, (0, None)),
    ([("frame_timestamp_s", ">=", "abc")], 5.0, (0, None)),
    # ...but a numeric STRING does, because the Python this replaced used float().
    ([("frame_timestamp_s", ">=", "12")], 4.0, (2, None)),
    # Without a usable window size a time predicate can't map to an index at all.
    ([("frame_timestamp_s", ">=", 10)], 0.0, (0, None)),
    ([("frame_timestamp_s", ">=", 10)], -1.0, (0, None)),
    # Negative times clamp at the low end rather than going below the grid.
    ([("frame_timestamp_s", ">=", -100)], 5.0, (0, None)),
    ([("end_s", "<", 0)], 5.0, (0, 0)),
    (None, 5.0, (0, None)),
    ([], 5.0, (0, None)),
    # Finite literals can overflow the grid calculation or its safety margin.
    ([("start_s", "<", 1e300)], 1.0, (0, 2**63 - 1)),
    ([("start_s", ">", -1e300)], 1.0, (0, None)),
    ([("start_s", "<", 1e300)], 1e-300, (0, 2**63 - 1)),
]

# (filters, expected (lo, hi))
SIZE_CASES: list[tuple[Any, tuple[int, int | None]]] = [
    ([("size_bytes", ">", 100)], (101, None)),
    ([("size_bytes", ">=", 100)], (100, None)),
    ([("size_bytes", "<", 1000)], (0, 999)),
    ([("size_bytes", "<=", 1000)], (0, 1000)),
    ([("size_bytes", "=", 512)], (512, 512)),
    ([("size_bytes", ">", 100), ("size_bytes", "<", 1000)], (101, 999)),
    ([("size_bytes", "<", 1000), ("size_bytes", "<=", 500)], (0, 500)),
    ([("size_bytes", "!=", 100)], (0, None)),
    # A NON-INTEGRAL float must not constrain: `int()` truncates, which would flip `<` -> v-1 from
    # conservative to under-inclusive and drop a 1000-byte file that `< 1000.5` should keep.
    ([("size_bytes", "<", 1000.5)], (0, None)),
    ([("size_bytes", "<", 1000.0)], (0, 999)),
    # `bool` is an `int` subclass — a boolean literal is a type confusion, never a bound.
    ([("size_bytes", ">=", True)], (0, None)),
    ([("size_bytes", ">=", None)], (0, None)),
    ([("other", ">", 1)], (0, None)),
    (None, (0, None)),
    ([], (0, None)),
    # Inexact bounds may over-emit at the integer limits, never wrap or panic.
    ([("size_bytes", ">", 2**63 - 1)], (2**63 - 1, None)),
    ([("size_bytes", "<", -(2**63))], (0, -(2**63))),
]


@pytest.mark.parametrize(("filters", "window_s", "expected"), GRID_CASES)
def test_grid_bounds(filters: Any, window_s: float, expected: tuple[int, int | None]) -> None:
    assert _grid_bounds(filters, window_s) == expected


@pytest.mark.parametrize(("filters", "expected"), SIZE_CASES)
def test_size_bounds(filters: Any, expected: tuple[int, int | None]) -> None:
    assert _size_bounds(filters) == expected


def test_bounds_never_narrow_on_an_unparseable_literal() -> None:
    """The property the individual cases encode, stated once: a literal the bound can't interpret
    must widen to unbounded, never narrow. A narrower range here silently drops matching rows."""
    for junk in ("abc", None, True, object(), [1], {"a": 1}):
        assert _size_bounds([("size_bytes", "<", junk)]) == (0, None), junk
        assert _grid_bounds([("frame_timestamp_s", ">=", junk)], 5.0) == (0, None), junk
