"""Pure-function tests for the native segmentation entries (``src/pdf/layout/segmentation.rs``).

Hand-built char layouts so the geometry is obvious from the test input.
No PDFs, no I/O — just bbox arithmetic.

Thresholds are font-size-relative ratios:

  - **y-cut**: ``ratio × min(bottommost_char_h, next_char_h)``.
    The ``min`` rule catches font-size shrink transitions
    (header→body) by sizing the threshold to the smaller font.
  - **x-cut**: ``ratio × max(running_max_h, next_char_h)``.
    The ``max`` rule scales the threshold with the larger font so
    title-internal word gaps and body column gutters both work.

Segmentation consumes the loose geometry stored alongside tight boxes by
``extract_page_tokens``. With synthetic chars of height 10 and the ratios below:

    x_gap_ratio=0.5  → ~5 px gap   (split at >= 5)
    x_gap_ratio=0.67 → ~6.7 px gap (split at >= 6.7)
    y_gap_ratio=1.0  → ~10 px gap  (split at >= 10)
    y_gap_ratio=2.0  → ~20 px gap
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder._native import (
    partition_by_x_gaps,
    partition_by_y_gaps,
    split_chars_into_cells,
)
from chowder.pdf.types import BBoxPx, TextToken


def _tok(l: float, t: float, r: float, b: float, text: str = "x") -> TextToken:
    return TextToken(bbox=BBoxPx((l, t, r, b)), text=text)


def test_y_gaps_empty_input() -> None:
    assert partition_by_y_gaps([], min_gap_ratio=1.0) == []


def test_y_gaps_single_char_returns_one_band() -> None:
    [t] = [_tok(0, 0, 5, 10)]
    assert partition_by_y_gaps([t], min_gap_ratio=1.0) == [[t]]


def test_y_gaps_no_split_when_chars_touch() -> None:
    """Chars stacked with small gaps relative to char height stay together."""
    chars = [_tok(0, 0, 5, 10), _tok(0, 12, 5, 22), _tok(0, 24, 5, 34)]
    bands = partition_by_y_gaps(chars, min_gap_ratio=1.0)
    assert len(bands) == 1
    assert bands[0] == chars


def test_y_gaps_splits_on_large_gap() -> None:
    """A 50-px y-gap > 1.0 × 10-px char_height = 10 px → new band."""
    top = _tok(0, 0, 5, 10)
    bottom = _tok(0, 60, 5, 70)
    bands = partition_by_y_gaps([top, bottom], min_gap_ratio=1.0)
    assert bands == [[top], [bottom]]


def test_y_gaps_does_not_split_when_gap_below_ratio() -> None:
    """Gap of 8 px < 1.0 × 10 px char_height → stay together."""
    top = _tok(0, 0, 5, 10)
    middle = _tok(0, 18, 5, 28)
    bands = partition_by_y_gaps([top, middle], min_gap_ratio=1.0)
    assert len(bands) == 1


def test_y_gaps_threshold_scales_with_font_size() -> None:
    """Same absolute gap that splits small chars must NOT split big
    chars when they're paired with chars of the same size."""
    # Big-on-big: 30-px gap between 100-px-tall chars. Threshold
    # = 1.0 × min(100, 100) = 100; gap < 100 → no split.
    big_top = _tok(0, 0, 50, 100)
    big_bottom = _tok(0, 130, 50, 230)
    bands_big = partition_by_y_gaps([big_top, big_bottom], min_gap_ratio=1.0)
    assert len(bands_big) == 1, "30-px gap should NOT split 100-px chars"

    # Small-on-small: 20-px gap between 10-px chars. Threshold
    # = 1.0 × min(10, 10) = 10; gap ≥ 10 → split.
    small_top = _tok(0, 0, 5, 10)
    small_bottom = _tok(0, 30, 5, 40)
    bands_small = partition_by_y_gaps([small_top, small_bottom], min_gap_ratio=1.0)
    assert len(bands_small) == 2, "20-px gap should split 10-px chars"


def test_y_gaps_uses_min_height_for_section_break_detection() -> None:
    """When a tall char is followed by a short char (header → body),
    the threshold uses the MIN of the two heights so the section
    break is detected at the body's scale, not the header's."""
    # 40-px tall header followed by 10-px tall body, 15-px gap.
    # min(40, 10) = 10; threshold = 1.0 × 10 = 10. Gap 15 ≥ 10 → split.
    header = _tok(0, 0, 50, 40)
    body = _tok(0, 55, 50, 65)
    bands = partition_by_y_gaps([header, body], min_gap_ratio=1.0)
    assert len(bands) == 2, "header → body transition with gap > body-font-size must split"


def test_y_gaps_loose_bbox_protects_against_underscore_shatter() -> None:
    """Real-world regression: an underscore in body text used to
    shatter identifiers like ``MYSQL_AUDIT_MESSAGE_USER`` because the
    tight char bbox of an underscore (height ~1 px, top below
    baseline) collapsed ``min(bottommost_h, char_h)`` to ~1 px and
    every underscore opened its own band.

    The fix is at the source: ``extract_page_tokens`` stores tight and loose bboxes; segmentation
    uses the loose geometry. This fixture models uniform y-extents. With uniform heights, ``min``
    doesn't collapse — the
    underscore enters this function with the same 14-px height as
    its surrounding letters. This test guards the y-cut behavior
    assuming that input contract is honored upstream."""
    # All chars 14 px tall (loose-bbox semantics): letters and "_"
    # share top/bottom on the line.
    line = [_tok(i * 10, 0, i * 10 + 8, 14) for i in range(5)]
    underscore = _tok(50, 0, 60, 14, text="_")
    bands = partition_by_y_gaps([*line, underscore], min_gap_ratio=1.0)
    assert len(bands) == 1, "with loose-bbox-uniform heights the line must stay merged"
    assert underscore in bands[0]


def test_y_gaps_running_max_handles_overlap() -> None:
    """Char at y=0..30 and char at y=10..40 overlap → same band even
    though the second sweeps past 30. Running max-bottom must extend
    to 40."""
    a = _tok(0, 0, 5, 30)
    b = _tok(0, 10, 5, 40)
    c = _tok(0, 35, 5, 45)  # below max-bottom=40 (no gap)
    bands = partition_by_y_gaps([a, b, c], min_gap_ratio=1.0)
    assert len(bands) == 1


def test_y_gaps_returns_bands_top_to_bottom() -> None:
    bottom = _tok(0, 100, 5, 110)
    middle = _tok(0, 50, 5, 60)
    top = _tok(0, 0, 5, 10)
    bands = partition_by_y_gaps([bottom, middle, top], min_gap_ratio=1.0)
    assert bands == [[top], [middle], [bottom]]


def test_x_gaps_empty_input() -> None:
    assert partition_by_x_gaps([], min_gap_ratio=0.67) == []


def test_x_gaps_single_char_returns_one_column() -> None:
    [t] = [_tok(0, 0, 5, 10)]
    assert partition_by_x_gaps([t], min_gap_ratio=0.67) == [[t]]


def test_x_gaps_splits_on_column_gutter() -> None:
    """Two columns of multi-line text with 30-px gutter → split.

    Multi-line evidence is required for column detection (single-
    baseline bands are tab-spacing, not columns — Issue #4). Two
    chars per side stacked across two lines provides the
    multi-baseline signal."""
    left_l1 = _tok(0, 0, 5, 10)
    left_l2 = _tok(0, 12, 5, 22)
    right_l1 = _tok(35, 0, 40, 10)
    right_l2 = _tok(35, 12, 40, 22)
    cols = partition_by_x_gaps([left_l1, left_l2, right_l1, right_l2], min_gap_ratio=0.67)
    assert len(cols) == 2
    assert set(cols[0]) == {left_l1, left_l2}
    assert set(cols[1]) == {right_l1, right_l2}


def test_x_gaps_does_not_split_within_word_spacing() -> None:
    """Word spacing (~5 px gap) for 10-px-tall chars → 5 < 6.7 → no split.

    Uses multi-line input so the single-baseline guard doesn't
    pre-empt the word-spacing check we're trying to exercise."""
    chars = [
        # line 1: three "words" with 5-px gaps
        _tok(0, 0, 10, 10),
        _tok(15, 0, 25, 10),
        _tok(30, 0, 40, 10),
        # line 2: same x positions for column-evidence absence
        _tok(0, 12, 10, 22),
        _tok(15, 12, 25, 22),
        _tok(30, 12, 40, 22),
    ]
    cols = partition_by_x_gaps(chars, min_gap_ratio=0.67)
    assert len(cols) == 1


def test_x_gaps_three_columns() -> None:
    # Each column: two lines stacked vertically.
    a_chars = [_tok(0, 0, 50, 10), _tok(0, 12, 50, 22)]
    b_chars = [_tok(70, 0, 120, 10), _tok(70, 12, 120, 22)]
    c_chars = [_tok(140, 0, 190, 10), _tok(140, 12, 190, 22)]
    cols = partition_by_x_gaps(a_chars + b_chars + c_chars, min_gap_ratio=0.67)
    assert len(cols) == 3
    assert set(cols[0]) == set(a_chars)
    assert set(cols[1]) == set(b_chars)
    assert set(cols[2]) == set(c_chars)


def test_x_gaps_threshold_scales_with_font_size_avoids_title_word_split() -> None:
    """Big-display title with wide word-spacing must NOT word-fragment.

    Mirrors the Guide-to-BI failure mode: 100-px-tall chars with
    30-px word gaps. Threshold = 0.67 × 100 = 67 px, way above the
    30-px gap → stays as one column. With a fixed pixel threshold of
    say 15 px, this would falsely split into word-blocks. Uses
    multi-line input so the single-baseline guard doesn't dominate
    the assertion."""
    # Two lines of title chars; word gaps within each line.
    title_chars = [
        _tok(0, 0, 100, 100),
        _tok(130, 0, 200, 100),  # gap = 30 px
        _tok(230, 0, 320, 100),  # gap = 30 px
        _tok(0, 120, 100, 220),
        _tok(130, 120, 200, 220),
        _tok(230, 120, 320, 220),
    ]
    cols = partition_by_x_gaps(title_chars, min_gap_ratio=0.67)
    assert len(cols) == 1, "large-font title with normal word gaps must NOT split"


def test_x_gaps_threshold_scales_with_font_size_still_splits_real_columns() -> None:
    """Even with the adaptive threshold, a real column gutter on
    body-sized chars still splits cleanly. Body chars are 10 px tall;
    word gaps are 5 px (< 0.67 × 10 = 6.7); column gutter is 25 px
    (> 6.7) → expect exactly 2 columns. Multi-line per column
    provides the column-evidence signal."""
    # Left column: two words on line 1, then a second line.
    body_left = [
        _tok(0, 0, 50, 10),
        _tok(55, 0, 100, 10),
        _tok(0, 12, 50, 22),
        _tok(55, 12, 100, 22),
    ]
    # Right column starts after a 25-px gutter; same internal structure.
    body_right = [
        _tok(125, 0, 175, 10),
        _tok(180, 0, 220, 10),
        _tok(125, 12, 175, 22),
        _tok(180, 12, 220, 22),
    ]
    cols = partition_by_x_gaps(body_left + body_right, min_gap_ratio=0.67)
    assert len(cols) == 2
    assert set(cols[0]) == set(body_left)
    assert set(cols[1]) == set(body_right)


def test_x_gaps_single_baseline_keeps_footnote_marker_with_body() -> None:
    """Footnote-marker fragmentation (Issue #4): a missed-by-heron
    footnote line like ``(2) Negative balances ...`` has chars at
    the marker (x=68-85) and at the body (x=111-911) on one baseline.
    Without the single-baseline guard, the 26-px gap exceeds
    threshold = 0.5 × 15 = 7.5 and the marker becomes its own
    column → tiny orphan ``(2)`` separated from its body."""
    # 15-px-tall chars; marker chars + body chars on one baseline.
    marker = [
        _tok(68, 1202, 73, 1217),
        _tok(73, 1202, 78, 1217),
        _tok(78, 1202, 85, 1217),
    ]
    body = [
        _tok(111, 1202, 121, 1217),
        _tok(121, 1202, 131, 1217),
        _tok(131, 1202, 141, 1217),
    ]
    # 26-px gap between marker right (85) and body left (111).
    cols = partition_by_x_gaps(marker + body, min_gap_ratio=0.5)
    assert len(cols) == 1, "single-baseline marker + body must stay together"
    assert set(cols[0]) == set(marker + body)


def test_x_gaps_two_chars_on_one_line_no_split_even_with_huge_gap() -> None:
    """Single-baseline guard short-circuits even huge gaps. Tab-
    spacing in a TOC line (``Title.....page#``) or a banner
    (``[Header L]    [Header R]``) emits as one stream rather than
    two phantom columns. The guard deliberately requires multiple baselines as evidence for
    a column split; a real layout with one line per column may remain unsplit."""
    left = _tok(0, 0, 5, 10)
    right = _tok(500, 0, 510, 10)  # 495-px gap, normally a column split
    cols = partition_by_x_gaps([left, right], min_gap_ratio=0.67)
    assert cols == [[left, right]]


def test_split_empty_input() -> None:
    assert split_chars_into_cells([], y_gap_ratio=1.0, x_gap_ratio=0.67) == []


def test_split_single_column_single_section_one_cell() -> None:
    chars = [
        _tok(0, 0, 50, 10),
        _tok(0, 12, 50, 22),
        _tok(0, 24, 50, 34),
    ]
    cells = split_chars_into_cells(chars, y_gap_ratio=1.0, x_gap_ratio=0.67)
    assert cells == [chars]


def test_split_two_column_body_no_header() -> None:
    left = [_tok(0, 0, 50, 10), _tok(0, 12, 50, 22)]
    right = [_tok(70, 0, 120, 10), _tok(70, 12, 120, 22)]
    cells = split_chars_into_cells(left + right, y_gap_ratio=1.0, x_gap_ratio=0.67)
    assert len(cells) == 2
    assert set(cells[0]) == set(left)
    assert set(cells[1]) == set(right)


def test_split_academic_paper_layout() -> None:
    """Title (full width) + 2-col body + spanning footer.

    Geometry (all chars are 10 px tall; gaps chosen so the math is
    obvious with y_gap_ratio=1.0 and x_gap_ratio=0.67):
        title at y=0..10,    x=0..200            (full width)
        ── y-gap 30 (≥ 10) ──
        body left at y=40..50,  x=0..50
        body left at y=55..65,  x=0..50          (intra-column y-gap 5)
        body right at y=40..50, x=70..120        (column gutter x-gap 20)
        body right at y=55..65, x=70..120
        ── y-gap 15 (≥ 10) ──
        footer at y=80..90, x=50..150
    """
    title = _tok(0, 0, 200, 10, text="title")
    body_left_1 = _tok(0, 40, 50, 50, text="bl1")
    body_left_2 = _tok(0, 55, 50, 65, text="bl2")
    body_right_1 = _tok(70, 40, 120, 50, text="br1")
    body_right_2 = _tok(70, 55, 120, 65, text="br2")
    footer = _tok(50, 80, 150, 90, text="footer")

    chars = [title, body_left_1, body_left_2, body_right_1, body_right_2, footer]
    cells = split_chars_into_cells(chars, y_gap_ratio=1.0, x_gap_ratio=0.67)

    assert len(cells) == 4
    assert cells[0] == [title]
    assert set(cells[1]) == {body_left_1, body_left_2}
    assert set(cells[2]) == {body_right_1, body_right_2}
    assert cells[3] == [footer]


def test_split_paragraph_breaks_below_threshold_stay_in_one_cell() -> None:
    """A small y-gap (paragraph break, e.g. 8 px on 10-px chars) inside
    a single column must NOT split into separate cells — that's the
    job of the downstream paragraph clusterer, not the y-cut pre-pass."""
    chars = [
        _tok(0, 0, 50, 10),
        _tok(0, 12, 50, 22),
        _tok(0, 30, 50, 40),  # gap of 8 px — paragraph break, < 1.0 × 10
        _tok(0, 42, 50, 52),
    ]
    cells = split_chars_into_cells(chars, y_gap_ratio=1.0, x_gap_ratio=0.67)
    assert len(cells) == 1
    assert cells[0] == chars


def test_split_large_font_title_does_not_word_fragment() -> None:
    """Regression for the Guide-to-BI failure mode: a single line of
    100-px-tall chars with 30-px word gaps must produce one cell, not
    word-fragments."""
    title_chars = [
        _tok(0, 0, 100, 100),
        _tok(130, 0, 200, 100),
        _tok(230, 0, 320, 100),
        _tok(350, 0, 420, 100),
    ]
    cells = split_chars_into_cells(title_chars, y_gap_ratio=1.0, x_gap_ratio=0.67)
    assert len(cells) == 1
    assert cells[0] == title_chars


def _lt(l: float, t: float, r: float, b: float, *, loose: bool = True) -> TextToken:
    bb = BBoxPx((l, t, r, b))
    return TextToken(bbox=bb, text="x", bbox_loose=(bb if loose else None))


def _index_partition(part: list[list[TextToken]], order: list[TextToken]) -> list[list[int]]:
    pos = {id(c): i for i, c in enumerate(order)}
    return [[pos[id(c)] for c in group] for group in part]


# Layouts exercising selected geometry paths: two-column/two-row (x split), title+body
# (y split), single-baseline guard (no x split), tight-bbox fallback, and empty.
_TWO_COL = [
    _lt(l, 100 + row * 20, l + 9, 100 + row * 20 + 12)
    for row in range(2)
    for l in (50, 60, 70, 80, 300, 310, 320, 330)
]
_TITLE_BODY = [_lt(l, 10, l + 25, 50) for l in (50, 80, 110)] + [
    _lt(l, 120, l + 9, 132) for l in (50, 60, 70, 80, 90)
]
_SINGLE_BASELINE = [_lt(l, 200, l + 9, 212) for l in (20, 40, 120, 130, 140, 150)]
_TIGHT = [_lt(l, 100, l + 9, 112, loose=False) for l in (10, 20, 30, 200, 210)]

_PARITY_CASES = {
    "two_col": _TWO_COL,
    "title_body": _TITLE_BODY,
    "single_baseline": _SINGLE_BASELINE,
    "tight_bbox": _TIGHT,
    "empty": [],
}


# Frozen reference outputs guard the single native implementation.

_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "segmentation.json").read_text())


@pytest.mark.parametrize("name", list(_PARITY_CASES), ids=list(_PARITY_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    """y-gap, x-gap, and the composed cell split, for selected geometry cases."""
    chars = _PARITY_CASES[name]
    got = [
        _index_partition(partition_by_y_gaps(chars, min_gap_ratio=1.0), chars),
        _index_partition(partition_by_x_gaps(chars, min_gap_ratio=0.5), chars),
        _index_partition(split_chars_into_cells(chars, y_gap_ratio=1.0, x_gap_ratio=0.5), chars),
    ]
    assert got == _GOLDENS[name]


def test_every_case_is_covered_by_a_golden() -> None:
    assert set(_GOLDENS) == set(_PARITY_CASES)
