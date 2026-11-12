"""Parity tests for native ``derive_column_separators``.

The column-separator derivation (Steps 0/1/1b: stretch outermost columns, build
separators via edge clustering, validate against text continuity) must match the reference exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder._native import derive_column_separators
from chowder.pdf.types import (
    BBoxPx,
    TableDetection,
    TableLabel,
    TableStructureResult,
    TextLine,
    TextToken,
)


def _col(l: float, r: float) -> TableDetection:
    return TableDetection(
        label=TableLabel.TABLE_COLUMN, bbox=BBoxPx((l, 0, r, 380)), confidence=0.9
    )


def _line(chars: list[tuple[float, float, str]]) -> TextLine:
    """A TextLine from ``(char_left, char_right, text)`` triples (chars ∥ tokens)."""
    cbs = tuple(BBoxPx((l, 0, r, 12)) for l, r, _ in chars)
    toks = tuple(TextToken(bbox=BBoxPx((l, 0, r, 12)), text=t) for l, r, t in chars)
    lo = min((c[0] for c in cbs), default=0.0)
    hi = max((c[2] for c in cbs), default=1.0)
    return TextLine(bbox=BBoxPx((lo, 0, hi, 12)), chars=cbs, tokens=toks)


def _result(dets: list[TableDetection], w: int = 1000, h: int = 400) -> TableStructureResult:
    return TableStructureResult(detections=tuple(dets), image_width=w, image_height=h)


# Two clean columns with a real gap between the text on each side.
_TWO_COL = (
    _result([_col(50, 400), _col(420, 900)]),
    [
        _line([(60, 70, "a"), (80, 90, "b"), (500, 510, "1"), (520, 530, "2")]),
        _line([(60, 72, "c"), (500, 512, "3")]),
    ],
)
# A dot-leader row (label ..... value) — leader dots must not vote "crossing".
_LEADER = (
    _result([_col(50, 400), _col(420, 900)]),
    [
        _line([(60, 70, "D"), (72, 82, "e"), (200, 205, "."), (250, 255, "."), (500, 510, "$")]),
    ],
)
_NO_COLS = (_result([]), [_line([(60, 70, "a")])])
_NO_TEXT = (_result([_col(50, 400), _col(420, 900)]), [])

_CASES = {
    "two_col": _TWO_COL,
    "leader_dots": _LEADER,
    "no_cols": _NO_COLS,
    "no_text": _NO_TEXT,
}


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "column_separators.json").read_text())


@pytest.mark.parametrize("name", list(_CASES), ids=list(_CASES))
@pytest.mark.parametrize("validate", [True, False], ids=["validate", "novalidate"])
@pytest.mark.parametrize("skip_dots", [True, False], ids=["skipdots", "keepdots"])
def test_matches_the_frozen_reference(name: str, validate: bool, skip_dots: bool) -> None:
    res, lines = _CASES[name]
    got = derive_column_separators(
        res, lines, validate_columns=validate, skip_leader_dots=skip_dots
    )
    assert got == _GOLDENS[f"{name}|{validate}|{skip_dots}"]
