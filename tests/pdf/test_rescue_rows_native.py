"""Parity tests for native ``table_grid.rescue_undersegmented_merged_lines``.

Native boundary selection, line splitting and character partitioning are checked
against frozen expected results. The fixtures cover gaps between text lines and
under-segmented lines without retaining a second executable implementation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder._native import rescue_undersegmented_merged_lines
from chowder.pdf.types import BBoxPx, TableDetection, TableLabel, TextLine, TextToken


def _line(x: float, y: float, w: float, h: float) -> TextLine:
    n = max(1, int(w) // 15)
    toks = tuple(
        TextToken(bbox=BBoxPx((x + i * 10, y, x + i * 10 + 8, y + h)), text="a") for i in range(n)
    )
    return TextLine(
        bbox=BBoxPx((x, y, x + w, y + h)), chars=tuple(t.bbox for t in toks), tokens=toks
    )


def _row(t: float, b: float, conf: float) -> TableDetection:
    return TableDetection(label=TableLabel.TABLE_ROW, bbox=BBoxPx((0, t, 300, b)), confidence=conf)


def _snapshot(out: list[TextLine]) -> list[tuple]:
    return [(tuple(round(v, 4) for v in o.bbox), len(o.chars), len(o.tokens)) for o in out]


def test_tall_rows_include_wrapped_column_when_rescuing_bottom_aligned_cells() -> None:
    """Rescue operates on whole text rows, not one column's short cell bbox."""
    lines = [
        _line(150, 110, 100, 10),
        _line(150, 150, 100, 10),
        _line(10, 185, 100, 10),
        _line(150, 210, 100, 10),
        _line(150, 250, 100, 10),
        _line(10, 285, 100, 10),
    ]
    merged = TextLine(
        bbox=BBoxPx((10, 110, 250, 295)),
        chars=tuple(ch for line in lines for ch in line.chars),
        tokens=tuple(tok for line in lines for tok in line.tokens),
    )
    result = rescue_undersegmented_merged_lines(
        [merged], lines, [_row(100, 200, 0.99), _row(200, 300, 0.99)]
    )
    assert [line.bbox for line in result] == [(10, 110, 250, 200), (10, 200, 250, 295)]
    assert [len(line.tokens) for line in result] == [18, 18]


# A tall merged line spanning two TATR rows with a clean gap between visual lines → split.
_SPLIT = (
    [_line(10, 10, 100, 60)],
    [_line(10, 12, 100, 12), _line(10, 44, 100, 12)],  # visual lines with a gap at ~y=30
    [_row(8, 26, 0.9), _row(38, 56, 0.9)],
)
# Heavily-overlapping TATR rows → boundary rejected → no split.
_OVERLAP = (
    [_line(10, 10, 100, 60)],
    [_line(10, 12, 100, 12), _line(10, 44, 100, 12)],
    [_row(8, 40, 0.9), _row(36, 56, 0.9)],
)
# Fewer than 2 confident rows → no rescue.
_NO_ROWS = ([_line(10, 10, 100, 60)], [_line(10, 12, 100, 12)], [_row(8, 26, 0.1)])
_EMPTY = ([], [_line(10, 12, 100, 12)], [_row(8, 26, 0.9)])

_CASES = {
    "split": _SPLIT,
    "overlap": _OVERLAP,
    "no_rows": _NO_ROWS,
    "empty": _EMPTY,
}


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "rescue_rows.json").read_text())


@pytest.mark.parametrize("name", list(_CASES), ids=list(_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    merged, text_lines, rows = _CASES[name]
    got = _snapshot(rescue_undersegmented_merged_lines(merged, text_lines, rows))
    # JSON has no tuples: normalize both sides the same way.
    assert json.loads(json.dumps(got)) == _GOLDENS[name]


@pytest.mark.parametrize(
    "first_band,second_band",
    [((379, 455), (458, 502)), ((379, 455), (458, 478)), ((436, 455), (458, 502))],
)
def test_shifted_neighbor_bands_do_not_split_wrapped_text(
    first_band: tuple[int, int], second_band: tuple[int, int]
) -> None:
    """A divider alone cannot establish two rows inside a wrapped text row.

    Reduced from the cross-platform World Bank page-12 render: both predicted
    row centers belong outside the text row, despite their divider crossing it.
    Either neighboring row alone is enough to invalidate the proposed split.
    """
    lines = [_line(10, 435, 100, 16), _line(10, 463, 100, 16)]
    merged = TextLine(
        bbox=BBoxPx((10, 435, 110, 479)),
        chars=tuple(ch for line in lines for ch in line.chars),
        tokens=tuple(tok for line in lines for tok in line.tokens),
    )
    rows = [_row(*first_band, 0.99), _row(*second_band, 0.99)]
    result = rescue_undersegmented_merged_lines([merged], lines, rows)
    assert len(result) == 1
    assert result[0].bbox == merged.bbox
    assert len(result[0].tokens) == len(merged.tokens)
