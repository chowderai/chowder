"""Frozen-output tests for native ``chowder.pdf.text.detect_text_lines``.

Protect line bboxes, per-char tight crops, token identity and ordering without
retaining a second implementation as a test oracle.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder.pdf.text import detect_text_lines
from chowder.pdf.types import BBoxPx, TextLine, TextToken


def _tok(l: float, t: float, r: float, b: float, *, loose_pad: float | None = 2.0) -> TextToken:
    bb = BBoxPx((l, t, r, b))
    loose = BBoxPx((l, t - loose_pad, r, b + loose_pad)) if loose_pad is not None else None
    return TextToken(bbox=bb, text="x", bbox_loose=loose)


# Two stacked visual lines (four chars each), a big vertical gap between them.
_TWO_LINES = [_tok(x, 100, x + 8, 112) for x in (10, 20, 30, 40)] + [
    _tok(x, 130, x + 8, 142) for x in (10, 20, 30, 40)
]
# Single line — all chars on one baseline.
_ONE_LINE = [_tok(x, 50, x + 8, 62) for x in (10, 20, 30, 40, 50)]
# Some chars fall OUTSIDE the table bbox (centroid filter drops them).
_PARTIAL = [_tok(x, 50, x + 8, 62) for x in (10, 20)] + [_tok(x, 50, x + 8, 62) for x in (500, 510)]
# Tight-bbox fallback (no bbox_loose).
_TIGHT = [_tok(x, 50, x + 8, 62, loose_pad=None) for x in (10, 20, 30)]

_CASES = {
    "two_lines": (_TWO_LINES, (0.0, 0.0), BBoxPx((0, 0, 200, 200)), 0.5),
    "one_line": (_ONE_LINE, (0.0, 0.0), BBoxPx((0, 0, 200, 200)), 0.5),
    "partial_in_table": (_PARTIAL, (0.0, 0.0), BBoxPx((0, 0, 100, 100)), 0.5),
    "with_offset": (_TWO_LINES, (5.0, 7.0), BBoxPx((0, 0, 200, 200)), 0.5),
    "tight_fallback": (_TIGHT, (0.0, 0.0), BBoxPx((0, 0, 200, 200)), 0.5),
    "empty": ([], (0.0, 0.0), BBoxPx((0, 0, 200, 200)), 0.5),
}


def _snapshot(
    chars: list[TextToken], lines: list[TextLine]
) -> list[tuple[BBoxPx, tuple[BBoxPx, ...], tuple[int, ...]]]:
    pos = {id(c): i for i, c in enumerate(chars)}
    return [(ln.bbox, tuple(ln.chars), tuple(pos[id(t)] for t in ln.tokens)) for ln in lines]


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "detect_text_lines.json").read_text())


@pytest.mark.parametrize("name", list(_CASES), ids=list(_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    chars, offset, table_bbox, line_overlap = _CASES[name]
    got = _snapshot(chars, detect_text_lines(chars, offset, table_bbox, line_overlap=line_overlap))
    # JSON has no tuples: normalize both sides the same way.
    assert json.loads(json.dumps(got)) == _GOLDENS[name]


def test_every_case_is_covered_by_a_golden() -> None:
    assert set(_GOLDENS) == set(_CASES)
