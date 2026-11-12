"""Parity tests for native ``absorb_marker_only_rows``.

The marker-only-row absorption (fold a thin orphan row whose only content is a
short col-0 marker into the row above, chaining through already-absorbed rows) is
implemented natively. It must match the reference exactly, including resulting cell text.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder._native import absorb_marker_only_rows
from chowder.pdf.types import BBoxPx, TableGrid


def _grid(row_seps: list[float], n_cols: int) -> TableGrid:
    return TableGrid(
        n_rows=len(row_seps) - 1,
        n_cols=n_cols,
        row_separators=tuple(row_seps),
        col_separators=tuple(float(i) for i in range(n_cols + 1)),
        cells=(),
        table_bbox=BBoxPx((0, 0, 100, 100)),
        image_width=100,
        image_height=100,
    )


_MARKER = (
    _grid([0.0, 12.0, 15.0], 2),  # row 0 height 12 (normal), row 1 height 3 (thin)
    {(0, 0): "Revenue", (0, 1): "1,234", (1, 0): "(1)", (1, 1): ""},
)
_CHAIN = (
    _grid([0.0, 12.0, 15.0, 18.0], 2),
    {
        (0, 0): "Cash",
        (0, 1): "500",
        (1, 0): "(1)",
        (1, 1): "",
        (2, 0): "(2)",
        (2, 1): "",
    },
)
_HAS_OTHER = (
    _grid([0.0, 12.0, 15.0], 2),
    {(0, 0): "A", (0, 1): "x", (1, 0): "(1)", (1, 1): "data"},
)
_SINGLE = (_grid([0.0, 12.0], 2), {(0, 0): "(1)", (0, 1): ""})

_CASES = {
    "marker": _MARKER,
    "chain": _CHAIN,
    "has_other": _HAS_OTHER,
    "single": _SINGLE,
}


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "absorb_markers.json").read_text())


@pytest.mark.parametrize("name", list(_CASES), ids=list(_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    grid, cell_text = _CASES[name]
    got = absorb_marker_only_rows(grid, dict(cell_text))
    assert {f"{k[0]},{k[1]}": v for k, v in got.items()} == _GOLDENS[name]


def test_result_is_immutable_and_can_feed_the_same_native_contract() -> None:
    grid, cell_text = _MARKER
    original = dict(cell_text)
    got = absorb_marker_only_rows(grid, original)
    with pytest.raises(TypeError):
        got[(0, 0)] = "changed"
    assert original == cell_text
    assert absorb_marker_only_rows(grid, got) == got
