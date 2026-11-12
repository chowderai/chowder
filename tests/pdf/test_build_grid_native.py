"""Parity tests for native ``build_grid`` cell construction.

The deterministic Steps 3/4 (base-cell Cartesian tiling + spanning-cell
absorption + per-row role flags) must produce an identical
``TableGrid`` — same cells (bbox, row/col span, role flags), same order.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder._native import build_grid
from chowder.pdf.types import (
    BBoxPx,
    TableDetection,
    TableLabel,
    TableStructureResult,
    TextLine,
    TextToken,
)


def _det(label: TableLabel, l: float, t: float, r: float, b: float) -> TableDetection:
    return TableDetection(label=label, bbox=BBoxPx((l, t, r, b)), confidence=0.9)


def _line(y: float, h: float = 12) -> TextLine:
    tok = TextToken(bbox=BBoxPx((10, y, 100, y + h)), text="a")
    return TextLine(bbox=BBoxPx((10, y, 100, y + h)), chars=(tok.bbox,), tokens=(tok,))


def _result(dets: list[TableDetection], w: int = 600, h: int = 400) -> TableStructureResult:
    return TableStructureResult(detections=tuple(dets), image_width=w, image_height=h)


# Three columns, three text rows, a column header on row 0, and a colspan over the header.
_COLS = [
    _det(TableLabel.TABLE_COLUMN, 0, 0, 200, 400),
    _det(TableLabel.TABLE_COLUMN, 200, 0, 400, 400),
    _det(TableLabel.TABLE_COLUMN, 400, 0, 600, 400),
]
_FULL = (
    _result(
        [
            *_COLS,
            _det(TableLabel.TABLE_COLUMN_HEADER, 0, 0, 600, 40),
            _det(TableLabel.TABLE_SPANNING_CELL, 0, 0, 600, 40),
        ]
    ),
    [_line(10), _line(60), _line(120)],
)
# A projected-row-header (section) row.
_PRH = (
    _result([*_COLS, _det(TableLabel.TABLE_PROJECTED_ROW_HEADER, 0, 100, 600, 130)]),
    [_line(10), _line(110), _line(200)],
)
# A rowspan (single column, multiple rows) → dropped (colspans only).
_ROWSPAN = (
    _result([*_COLS, _det(TableLabel.TABLE_SPANNING_CELL, 0, 0, 200, 400)]),
    [_line(10), _line(60), _line(120)],
)
_EMPTY = (_result([]), [])

_CASES = {
    "full": _FULL,
    "prh_section": _PRH,
    "rowspan_dropped": _ROWSPAN,
    "empty": _EMPTY,
}


def _snapshot(grid) -> tuple:
    return (
        grid.n_rows,
        grid.n_cols,
        tuple(round(v, 4) for v in grid.row_separators),
        tuple(round(v, 4) for v in grid.col_separators),
        tuple(
            (
                c.row_start,
                c.row_end,
                c.col_start,
                c.col_end,
                tuple(round(v, 4) for v in c.bbox),
                c.is_column_header,
                c.is_section_header,
                c.is_spanning,
            )
            for c in grid.cells
        ),
    )


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "build_grid.json").read_text())


@pytest.mark.parametrize("name", list(_CASES), ids=list(_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    from chowder._native import derive_column_separators

    res, lines = _CASES[name]
    col_seps = derive_column_separators(res, lines)
    got = _snapshot(build_grid(res, lines, col_separators=col_seps))
    assert json.loads(json.dumps(got)) == _GOLDENS[name]
