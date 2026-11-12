"""Parity tests for native ``assign_ocr_tokens_to_grid``.

The OCR-path assignment reuses the same native char→cell centroid scan as the
pdfium path. Native (y, x) sorting and cell-text assembly are checked against frozen
expected results without loading models or requiring a PDFium text session.
"""

from __future__ import annotations

import json
from pathlib import Path

from chowder._native import assign_ocr_tokens_to_grid
from chowder.pdf.types import BBoxPx, TableCell, TableGrid, TextToken


def _grid(row_seps: list[float], col_seps: list[float]) -> TableGrid:
    cells = tuple(
        TableCell(
            row_start=i,
            row_end=i + 1,
            col_start=j,
            col_end=j + 1,
            bbox=BBoxPx((col_seps[j], row_seps[i], col_seps[j + 1], row_seps[i + 1])),
        )
        for i in range(len(row_seps) - 1)
        for j in range(len(col_seps) - 1)
    )
    w, h = col_seps[-1], row_seps[-1]
    return TableGrid(
        n_rows=len(row_seps) - 1,
        n_cols=len(col_seps) - 1,
        row_separators=tuple(row_seps),
        col_separators=tuple(col_seps),
        cells=cells,
        table_bbox=BBoxPx((0, 0, w, h)),
        image_width=int(w),
        image_height=int(h),
    )


def _tok(x: float, y: float, text: str) -> TextToken:
    return TextToken(bbox=BBoxPx((x, y, x + 6, y + 10)), text=text)


def _snapshot(tokens: list[TextToken], ta) -> tuple:
    pos = {id(t): i for i, t in enumerate(tokens)}
    return (
        dict(ta.cell_text),
        tuple(sorted(pos[id(t)] for t in ta.unassigned)),
        ta.n_chars_in_table,
        ta.n_chars_in_cells,
    )


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "assign_ocr_grid.json").read_text())


def test_matches_the_frozen_reference() -> None:
    grid = _grid([0.0, 50.0, 100.0], [0.0, 100.0, 200.0])
    offset = (30.0, 20.0)
    # Two OCR spans in one cell (ordered by y then x), one in another, one outside.
    tokens = [
        _tok(30 + 60, 20 + 25, "world"),
        _tok(30 + 10, 20 + 25, "hello"),  # same cell (0,0), left of "world"
        _tok(30 + 150, 20 + 75, "value"),  # cell (1,1)
        _tok(30 + 500, 20 + 25, "outside"),  # far outside → unassigned/not-in-table
    ]

    got = _snapshot(tokens, assign_ocr_tokens_to_grid(tokens, offset, grid))
    want = [{f"{k[0]},{k[1]}": v for k, v in got[0].items()}, *got[1:]]
    # JSON has no tuples: normalize both sides the same way.
    assert json.loads(json.dumps(want)) == _GOLDENS
    assert got[0][(0, 0)] == "hello world"
