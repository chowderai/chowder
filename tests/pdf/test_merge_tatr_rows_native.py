"""Parity tests for native ``merge_text_lines_by_tatr_rows``.

The TATR-row-band table row-merge (confidence filter + greedy IoU-NMS + row-band
assignment + per-band typography subgroup) must match the reference exactly: same merged rows
(bbox + tokens).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder._native import merge_text_lines_by_tatr_rows
from chowder.pdf.types import BBoxPx, TableDetection, TableLabel, TextLine, TextToken


def _line(
    x: float, y: float, w: float, h: float, weight: int | None = None, fname: str | None = None
) -> TextLine:
    tok = TextToken(
        bbox=BBoxPx((x, y, x + w, y + h)), text="a", font_weight=weight, font_name=fname
    )
    return TextLine(bbox=BBoxPx((x, y, x + w, y + h)), chars=(tok.bbox,), tokens=(tok,))


def _row(t: float, b: float, conf: float) -> TableDetection:
    return TableDetection(label=TableLabel.TABLE_ROW, bbox=BBoxPx((0, t, 300, b)), confidence=conf)


def _snapshot(lines: list[TextLine], out: list[TextLine]) -> list[tuple]:
    pos = {id(t): i for i, ln in enumerate(lines) for t in ln.tokens}
    return [
        (tuple(round(v, 4) for v in o.bbox), tuple(sorted(pos[id(t)] for t in o.tokens)))
        for o in out
    ]


# Two lines in one row band → merge; a third in its own band; plus an unmatched line.
_BASIC = (
    [
        _line(10, 10, 100, 12),
        _line(10, 24, 100, 12),
        _line(10, 60, 100, 12),
        _line(10, 200, 100, 12),
    ],
    [_row(5, 40, 0.9), _row(55, 75, 0.9)],
)
# A bold + regular pair inside one TATR band → font subgroup splits them.
_FONT_SPLIT = (
    [_line(10, 10, 100, 12, 700, "Arial-Bold"), _line(10, 24, 100, 12, 400, "Arial")],
    [_row(5, 40, 0.9)],
)
# Overlapping rows → NMS drops the lower-confidence duplicate.
_NMS = (
    [_line(10, 10, 100, 12), _line(10, 24, 100, 12)],
    [_row(5, 40, 0.9), _row(8, 42, 0.5)],
)
# No rows survive the confidence filter → lines unchanged.
_NO_ROWS = ([_line(10, 10, 100, 12)], [_row(5, 40, 0.1)])
_EMPTY = ([], [_row(5, 40, 0.9)])

_CASES = {
    "basic": _BASIC,
    "font_split": _FONT_SPLIT,
    "nms": _NMS,
    "no_rows": _NO_ROWS,
    "empty": _EMPTY,
}


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "merge_tatr_rows.json").read_text())


@pytest.mark.parametrize("name", list(_CASES), ids=list(_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    lines, rows = _CASES[name]
    got = _snapshot(lines, merge_text_lines_by_tatr_rows(lines, rows))
    # JSON has no tuples: normalize both sides the same way.
    assert json.loads(json.dumps(got)) == _GOLDENS[name]


@pytest.mark.parametrize(
    ("left", "right", "count"),
    [
        ((None, None), (400, "Arial"), 1),
        ((400, "Arial"), (400, "Arial"), 1),
        ((400, None), (700, None), 2),
        ((None, "Arial"), (None, "Courier"), 2),
        ((None, "Arial"), (400, "Arial"), 1),
    ],
)
def test_typography_splits_only_known_differences(left, right, count):
    lines = [_line(10, 10, 100, 12, *left), _line(10, 24, 100, 12, *right)]
    assert len(merge_text_lines_by_tatr_rows(lines, [_row(5, 40, 0.9)])) == count
