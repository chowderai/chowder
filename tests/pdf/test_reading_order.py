"""Unit tests for ``chowder.pdf.reading_order`` — XY-Cut++ block ordering.

The algorithm is purely geometric, so these tests use synthetic
ContentBlocks with known bboxes and label-style names. Each test
asserts the OUTPUT ORDER, not internal structure — XY-Cut++ is a
black-box sort from the caller's perspective.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder.pdf.reading_order import (
    order_blocks,
)
from chowder.pdf.types import BBoxPx, ContentBlock

# Default test page dims — large enough that bbox sizes in tests are
# always well below the 0.5 × page_w / 0.5 × page_h cross-layout
# thresholds unless a test deliberately uses a wide block.
_PAGE_W = 1200
_PAGE_H = 1600


def _block(
    name: str,
    l: float,
    t: float,
    r: float,
    b: float,
    *,
    kind: str = "text",
) -> ContentBlock:
    """Synthesize a ContentBlock with ``name`` stuffed into ``text``
    so test assertions can identify which block came back where."""
    return ContentBlock(
        kind=kind,
        text=name,
        bbox=(l, b, r, t),  # BBoxPt: (l, b, r, t) y-up — irrelevant here
        bbox_px=BBoxPx((l, t, r, b)),
        source="text_extract",
        confidence=None,
    )


def _order(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Helper: call order_blocks with the default test page dims."""
    return order_blocks(blocks, page_width_px=_PAGE_W, page_height_px=_PAGE_H)


def test_empty_input_returns_empty() -> None:
    assert _order([]) == []


@pytest.mark.parametrize("edge_delta", [-0.1, -0.01, 0.0, 0.00354, 0.01, 0.1])
def test_near_touching_sidebar_does_not_change_reading_order(edge_delta: float) -> None:
    """Real page geometry: a subpixel footer overlap must not reclassify a sidebar.

    Model output, labels and membership stay fixed; no model/runtime is needed.
    The observed Mac/CUDA footer-left difference was only 0.00354 render pixels.
    """
    boxes = [
        (1345.507324, 218.052750, 1851.745605, 1077.721436),
        (1530.697876, -177.228271, 1970.587646, 262.661377),
        (1760.195435, 30.725883, 1813.613403, 62.777210),
        (146.738251, 38.646290, 1754.556152, 59.891651),
        (1823.339722, 41.251587, 1843.319702, 53.653564),
        (145.407654, 102.324516, 1675.267578, 202.097031),
        (142.271255, 243.462067, 941.868530, 268.165100),
        (140.218384, 314.906281, 1264.842896, 830.593384),
        (140.625580, 860.012878, 1034.226440, 882.815369),
        (140.509735, 890.935242, 1090.664062, 913.639832),
        (140.228546, 922.029968, 964.302856, 944.535950),
        (141.251282, 951.965332, 440.831268, 974.953186),
        (141.576263, 1020.485535, 383.113770, 1035.247833),
        (141.576263, 1035.247833, 383.113770, 1050.010132),
        (1877.109863, 472.294525, 1894.950195, 971.581177),
        (1878.601807, 475.207031, 1893.861694, 970.166878),
        (1851.743408 + edge_delta, 990.880127, 1917.259033, 1078.830933),
    ]
    blocks = [
        _block(str(i), *box, kind="page_header" if i in {3, 12, 13, 14, 15} else "text")
        for i, box in enumerate(boxes)
    ]
    ordered = order_blocks(blocks, page_width_px=1920, page_height_px=1080)
    assert [int(block.text) for block in ordered] == [
        1,
        2,
        3,
        4,
        5,
        0,
        6,
        7,
        14,
        15,
        8,
        9,
        10,
        11,
        16,
        12,
        13,
    ]


def test_single_block_returns_unchanged() -> None:
    [b] = [_block("only", 0, 0, 100, 100)]
    assert [x.text for x in _order([b])] == ["only"]


def test_two_stacked_blocks_top_to_bottom() -> None:
    """Two single-column blocks should come back in y-order."""
    out = _order([_block("bot", 0, 100, 100, 200), _block("top", 0, 0, 100, 100)])
    assert [b.text for b in out] == ["top", "bot"]


def test_two_column_layout_orders_full_columns_left_then_right() -> None:
    """A 2-column page with 2 paragraphs per column. Pre-fix, naive
    (top, left) sort interleaved them: c1-row1, c2-row1, c1-row2,
    c2-row2. Post-fix, XY-Cut++ reads full column 1 then full
    column 2."""
    blocks = [
        _block("c1-p1", 50, 100, 250, 300),
        _block("c2-p1", 350, 100, 550, 300),
        _block("c1-p2", 50, 320, 250, 520),
        _block("c2-p2", 350, 320, 550, 520),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["c1-p1", "c1-p2", "c2-p1", "c2-p2"]


def test_three_column_layout_orders_columns_left_to_right() -> None:
    """Three-column page with one block per column at varying y."""
    blocks = [
        _block("c2", 250, 50, 400, 200),
        _block("c1", 50, 100, 200, 250),
        _block("c3", 450, 0, 600, 150),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["c1", "c2", "c3"]


def test_two_column_with_aligned_paragraph_breaks_stays_column_major() -> None:
    """World Bank PREFACE p7 pattern: both columns' first paragraphs
    happen to end near the same y, and second paragraphs start near
    the same y. A naive 'largest gap wins' would do a Y-cut at that
    aligned paragraph break (gap ≈ 34 px) over the structural
    column gutter (gap ≈ 24 px), interleaving the columns into
    [c1-p1, c2-p1, c1-p2, c2-p2, ...]. The paper-aligned density-
    driven axis choice keeps column-major flow even when the y-gap
    nominally exceeds the x-gap.

    This regression pins the density-driven axis choice.
    """
    # Model the real WB p7 gap relationship by tightening the column gutter:
    # y-gap=80 > x-gap=10. The density-driven axis must still pick X.
    tight_blocks = [
        _block("c1-p1", 100, 100, 400, 200),
        _block("c1-p2", 100, 280, 400, 400),  # y-gap = 80 from c1-p1
        _block("c2-p1", 410, 100, 750, 200),  # x-gap = 10 from c1
        _block("c2-p2", 410, 280, 750, 400),
    ]
    out = [b.text for b in _order(tight_blocks)]
    assert out == ["c1-p1", "c1-p2", "c2-p1", "c2-p2"]


def test_full_width_title_lands_above_columns() -> None:
    """A title kind goes through cross-layout reinsertion regardless
    of width. By y-center, it lands first."""
    blocks = [
        _block("title", 0, 0, 600, 50, kind="title"),
        _block("c1", 0, 100, 290, 300),
        _block("c2", 310, 100, 600, 300),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["title", "c1", "c2"]


def test_wide_block_above_columns_orders_first_by_y_sort() -> None:
    """A wide block at the top of a 2-column body. Under the paper's
    predicate it's NOT cross-layout — it doesn't 2D-overlap the body
    blocks below it. Reading order still ends up correct because
    natural y-sort places the wide block above the column body and
    column-major handles the columns."""
    blocks = [
        _block("abstract", 0, 0, 800, 50),
        _block("c1", 0, 100, 290, 300),
        _block("c2", 310, 100, 600, 300),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["abstract", "c1", "c2"]


def test_full_width_footer_lands_below_columns() -> None:
    """A page_footer kind comes last when its y-center is below all
    column-bounded blocks."""
    blocks = [
        _block("c1", 0, 0, 290, 200),
        _block("c2", 310, 0, 600, 200),
        _block("footer", 0, 250, 600, 280, kind="page_footer"),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["c1", "c2", "footer"]


def test_title_columns_footer_full_layout() -> None:
    """Real-world layout: title (full-width) + 2 body columns +
    footer (full-width). Title is pre-masked via the kind fallback;
    footer flows through XY-Cut and lands at end-of-order via the
    clear body→footer y-gap (100→200 px in real docs)."""
    blocks = [
        _block("c2-p2", 310, 220, 600, 300),
        _block("c1-p1", 0, 100, 290, 200),
        _block("title", 0, 0, 600, 80, kind="title"),
        # Realistic body→footer gap (300 → 500) so the body Y-cut at
        # the row break (200 → 220, gap=20) loses to the body→footer
        # Y-cut (300 → 500, gap=200). After the cleaner Y-cut, the
        # body region X-cuts into column-major order.
        _block("footer", 0, 500, 600, 530, kind="page_footer"),
        _block("c2-p1", 310, 100, 600, 200),
        _block("c1-p2", 0, 220, 290, 300),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["title", "c1-p1", "c1-p2", "c2-p1", "c2-p2", "footer"]


def test_multi_fragment_footer_band_orders_left_to_right() -> None:
    """Cross-modal-matching reinsertion (arXiv:2504.10258 §4.3):
    multiple page-footer fragments at roughly the same y-band must
    land in left-to-right order at the end of the reading order.

    Real-world case: IEEE-style article with 4 page_footer fragments
    (page number, journal title, ISSN, copyright) on the same line
    with sub-pixel y-jitter from layout detection. Without the
    y-band sort + snapshot positional override, the cost function's
    leftmost-φ₄ + direction-mismatch dynamic w₁ would scatter them
    based on which body block each one happened to direction-match
    against (typically the smallest body fragment)."""
    blocks = [
        _block("body1", 50, 100, 600, 1300),
        # Four footer fragments at y≈1476 with deliberate sub-px
        # jitter mirroring real layout output, intentionally fed in
        # right-to-left order to confirm the sort is doing the work.
        _block("ftr-871", 871, 1476.4, 1040, 1488, kind="page_footer"),
        _block("ftr-523", 523, 1475.7, 701, 1489, kind="page_footer"),
        _block("ftr-188", 188, 1476.2, 404, 1491, kind="page_footer"),
        _block("ftr-44", 44, 1476.8, 56, 1488, kind="page_footer"),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["body1", "ftr-44", "ftr-188", "ftr-523", "ftr-871"]


def test_page_spanning_image_pulled_aside_by_2d_overlap() -> None:
    """A wide picture that 2D-overlaps the body's column-bound blocks
    is cross-layout via the paper's geometric predicate (width >
    1.3 × median AND overlap-count ≥ 2). Reinserted via the cost
    function (§4.3): all body candidates trigger direction mismatch
    (φ₁=1), so ranking falls to φ₃ (smallest candidate top wins) —
    c1 has the smallest top, so watermark inherits c1's Index=0.
    Per Algorithm 1 line 21, the watermark sorts BEFORE c1 at the
    same Index (lower LabelPriority value wins ties): cross-layout
    label = 0, other label = 2. The body still reads column-major
    because the watermark was pulled aside before XY-Cut."""
    blocks = [
        # Wide picture (400 px) covering both body columns (240 px
        # each). Median width = 290; 1.3 × 290 = 377 < 400 ✓.
        # 2D-overlaps all 4 body blocks ✓.
        _block("watermark", 0, 0, 400, 1500, kind="picture"),
        _block("c1", 50, 100, 290, 300),
        _block("c2", 310, 100, 600, 300),
        _block("c1-p2", 50, 400, 290, 600),
        _block("c2-p2", 310, 400, 600, 600),
    ]
    out = [b.text for b in _order(blocks)]
    assert out == ["watermark", "c1", "c2", "c1-p2", "c2-p2"]


def test_order_is_a_permutation_of_input() -> None:
    """The output must contain exactly the input blocks — no
    duplicates, no losses, no synthesized ones."""
    blocks = [
        _block(f"b{i}", (i * 50) % 600, i * 30, (i * 50) % 600 + 100, i * 30 + 80)
        for i in range(20)
    ]
    out = _order(blocks)
    assert len(out) == len(blocks)
    assert {id(b) for b in out} == {id(b) for b in blocks}


def _perm(blocks: list[ContentBlock], out: list[ContentBlock]) -> list[int]:
    pos = {id(b): i for i, b in enumerate(blocks)}
    return [pos[id(b)] for b in out]


# Layouts exercising every phase: single column, two columns, a full-width
# banner crossing columns (cross-layout pre-mask + reinsertion), a title banner,
# and a page_header/footer (title-family reinsertion labels).
_TWO_COL = [
    _block("l1", 50, 100, 300, 140),
    _block("l2", 50, 150, 300, 190),
    _block("r1", 400, 100, 650, 140),
    _block("r2", 400, 150, 650, 190),
]
_BANNER = [
    _block("banner", 40, 40, 660, 90, kind="title"),
    _block("l1", 50, 120, 300, 160),
    _block("r1", 400, 120, 650, 160),
    _block("l2", 50, 170, 300, 210),
    _block("r2", 400, 170, 650, 210),
]
_WITH_FURNITURE = [
    _block("hdr", 40, 10, 660, 40, kind="page_header"),
    _block("body1", 50, 100, 650, 300),
    _block("body2", 50, 320, 650, 500),
    _block("ftr", 40, 780, 660, 810, kind="page_footer"),
]

_PARITY_CASES = {
    "two_col": _TWO_COL,
    "banner": _BANNER,
    "furniture": _WITH_FURNITURE,
    "single": [_block("only", 50, 50, 300, 90)],
    "empty": [],
}


# Frozen reference outputs guard the single native implementation.

_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "reading_order.json").read_text())


@pytest.mark.parametrize("name", list(_PARITY_CASES), ids=list(_PARITY_CASES))
def test_matches_the_frozen_reference(name: str) -> None:
    blocks = _PARITY_CASES[name]
    assert _perm(blocks, _order(blocks)) == _GOLDENS[name]


def test_every_case_is_covered_by_a_golden() -> None:
    assert set(_GOLDENS) == set(_PARITY_CASES)
