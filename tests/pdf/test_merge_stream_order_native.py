"""Parity tests for native ``merge_text_lines_by_stream_order``.

The content-stream-order table row-merge (union-find over consecutive lines gated
by a per-column stream-contiguity check + the single-column un-merge post-pass) is
implemented natively. It must match the reference exactly: same merged rows (bbox +
constituent tokens). Uses SHARED token objects between the lines and the stream
list (the algorithm maps chars to lines by object identity).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder._native import merge_text_lines_by_stream_order
from chowder.pdf.types import BBoxPx, TextLine, TextToken


def _tok(
    x: float, y: float, w: float, text: str, weight: int | None = None, fname: str | None = None
) -> TextToken:
    return TextToken(
        bbox=BBoxPx((x, y, x + w, y + 12)), text=text, font_weight=weight, font_name=fname
    )


def _line(tokens: list[TextToken]) -> TextLine:
    x0 = min(t.bbox[0] for t in tokens)
    y0 = min(t.bbox[1] for t in tokens)
    x1 = max(t.bbox[2] for t in tokens)
    y1 = max(t.bbox[3] for t in tokens)
    chars = tuple(t.bbox for t in tokens)
    return TextLine(bbox=BBoxPx((x0, y0, x1, y1)), chars=chars, tokens=tuple(tokens))


def _snapshot(lines: list[TextLine], out: list[TextLine]) -> list[tuple]:
    pos = {id(t): i for i, ln in enumerate(lines) for t in ln.tokens}
    return [
        (tuple(round(v, 4) for v in o.bbox), tuple(sorted(pos[id(t)] for t in o.tokens)))
        for o in out
    ]


def _two_col_wrap() -> tuple[list[TextLine], list[TextToken], list[float]]:
    """A label that wraps across two lines, ending with a value in col 1 (row-major stream)."""
    r0 = [_tok(10, 100, 8, "L"), _tok(20, 100, 8, "a")]  # col 0
    r1 = [_tok(10, 116, 8, "b"), _tok(140, 116, 8, "9")]  # col 0 wrap + col 1 value
    lines = [_line(r0), _line(r1)]
    stream = r0 + r1  # row-major → per-column contiguous
    return lines, stream, [0.0, 120.0, 260.0]


def _section_header() -> tuple[list[TextLine], list[TextToken], list[float]]:
    """A bold col-0 banner above a regular multi-col row → distinct fonts → no merge."""
    r0 = [_tok(10, 100, 8, "A", 700, "Arial-Bold"), _tok(20, 100, 8, "s", 700, "Arial-Bold")]
    r1 = [_tok(10, 116, 8, "p", 400, "Arial"), _tok(140, 116, 8, "$", 400, "Arial")]
    lines = [_line(r0), _line(r1)]
    return lines, r0 + r1, [0.0, 120.0, 260.0]


def _col_major() -> tuple[list[TextLine], list[TextToken], list[float]]:
    """Two multi-col rows emitted column-major with a loose gap → col-major guard rejects."""
    r0 = [_tok(10, 100, 8, "a"), _tok(140, 100, 8, "1")]
    r1 = [_tok(10, 140, 8, "b"), _tok(140, 140, 8, "2")]
    lines = [_line(r0), _line(r1)]
    stream = [r0[0], r1[0], r0[1], r1[1]]  # col-major
    return lines, stream, [0.0, 120.0, 260.0]


_CASES = {
    "two_col_wrap": _two_col_wrap(),
    "section_header": _section_header(),
    "col_major": _col_major(),
}


# Frozen reference outputs guard the single native implementation.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "merge_stream_order.json").read_text())


@pytest.mark.parametrize("name", list(_CASES), ids=list(_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    lines, stream, seps = _CASES[name]
    got = _snapshot(
        lines,
        merge_text_lines_by_stream_order(
            lines, stream, col_separators=seps, table_offset=(0.0, 0.0)
        ),
    )
    # JSON has no tuples: normalize both sides the same way.
    assert json.loads(json.dumps(got)) == _GOLDENS[name]
