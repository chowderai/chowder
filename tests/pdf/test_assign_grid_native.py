"""Parity tests for ``assign_text_to_grid``'s native character-to-cell scan.

``assign_grid_indices`` exposes the scan alone, so the geometry is validated against a small
reference implementation without requiring a pdfium context. The tolerance is the grid's
``GRID_CONTAINMENT_TOLERANCE_PX`` (``src/pdf/table/pipeline.rs``).
"""

from __future__ import annotations

from chowder._native import assign_grid_indices
from chowder.pdf.types import BBoxPx, TableCell, TableGrid, TextToken

_TOL = 1.5


def _py_scan(
    page_chars: list[TextToken],
    grid: TableGrid,
    table_l: float,
    table_t: float,
    table_r: float,
    table_b: float,
    tol: float,
) -> list[int]:
    out: list[int] = []
    for ch in page_chars:
        l, t, r, b = ch.bbox
        cx_p = (l + r) / 2
        cy_p = (t + b) / 2
        if not (table_l - tol <= cx_p <= table_r + tol and table_t - tol <= cy_p <= table_b + tol):
            out.append(-2)
            continue
        cxc = cx_p - table_l
        cyc = cy_p - table_t
        hit = -1
        for idx, cell in enumerate(grid.cells):
            cl, ct, cr, cb = cell.bbox
            if cl - tol <= cxc <= cr + tol and ct - tol <= cyc <= cb + tol:
                hit = idx
                break
        out.append(hit)
    return out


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


def _tok(x: float, y: float) -> TextToken:
    return TextToken(bbox=BBoxPx((x, y, x + 6, y + 10)), text="a")


def test_native_scan_matches_an_independent_oracle() -> None:
    """``_py_scan`` above is a reference implementation written IN THIS TEST, not the production
    reference implementation. This remains a real differential test."""
    grid = _grid([0.0, 50.0, 100.0], [0.0, 100.0, 200.0])
    offset = (30.0, 20.0)
    table_l, table_t = offset
    table_r = table_l + grid.image_width
    table_b = table_t + grid.image_height
    # Chars in each cell and two outside the table, including one past the right edge.
    chars = [
        _tok(30 + 50, 20 + 25),  # cell (0,0)
        _tok(30 + 150, 20 + 25),  # cell (0,1)
        _tok(30 + 50, 20 + 75),  # cell (1,0)
        _tok(30 + 200 + 1, 20 + 25),  # centroid is 4 px past the right edge: outside tolerance
        _tok(30 + 500, 20 + 25),  # far outside → -2
    ]
    nat = assign_grid_indices(chars, offset, grid)
    py = _py_scan(chars, grid, table_l, table_t, table_r, table_b, _TOL)
    assert nat == py
