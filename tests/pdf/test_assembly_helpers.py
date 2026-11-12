"""Unit tests for native OCR assembly helpers:

- ``group_ocr_spans_into_rows`` (Issue #9): group rows before sorting by x so
  sub-pixel y-noise from PP-OCRv4 does not scramble horizontal word order.
- ``is_redundant_to_layout_text`` (Issue #8): suppress bitmap-rect emission
  where heron has detected enough structure inside the rect.
"""

from __future__ import annotations

import math

import pytest
from chowder._native import (
    build_orphan_text_block,
    build_rotated_text_blocks,
    cluster_lines_to_paragraphs,
    deviation_from_horizontal,
    group_ocr_spans_into_rows,
    has_minimum_readable_chars,
    is_degenerate_bbox,
    is_redundant_to_layout_text,
    line_style_changed,
    ocr_rows_for_region,
    orphan_band_is_table,
    orphan_band_table_block,
    orphan_ocr_span_blocks,
    partition_chars_by_region,
    partition_rotated_chars,
    rotated_char_runs,
    tight_bbox_of_chars,
)
from chowder.pdf.coords import PageCoords
from chowder.pdf.stages.assembly import AssemblyConfig, AssemblyStage
from chowder.pdf.stages.ocr_spans import (
    filter_ocr_spans_overlapping_chars,
    ocr_region_at_dpi,
)
from chowder.pdf.text import PageTextCtx, open_page_text
from chowder.pdf.types import (
    BBoxPt,
    BBoxPx,
    ContentBlock,
    ImagePayload,
    LayoutDetection,
    LayoutLabel,
    OCRResult,
    OCRSpan,
    OCRTarget,
    TextLine,
    TextToken,
)
from chowder.pipeline import ErrorEnvelope
from PIL import Image


def test_tight_bbox_uses_shared_token_geometry() -> None:
    first = TextToken(text="a", bbox=BBoxPx((10.0, 20.0, 30.0, 40.0)))
    second = TextToken(text="b", bbox=BBoxPx((-5.0, 25.0, 15.0, 50.0)))
    assert tight_bbox_of_chars([]) is None
    assert tight_bbox_of_chars([first]) == first.bbox
    assert tight_bbox_of_chars([first, second]) == (-5.0, 20.0, 30.0, 50.0)
    assert tight_bbox_of_chars([second, first]) == (-5.0, 20.0, 30.0, 50.0)
    with pytest.raises(TypeError):
        tight_bbox_of_chars([object()])


def test_ocr_overlap_filter_ignores_sanitized_geometry_placeholders() -> None:
    """A placeholder cannot win over readable OCR text covering the same pixels."""
    result = OCRResult(
        spans=(OCRSpan(text="rescued", bbox=BBoxPx((0.0, 0.0, 20.0, 20.0)), confidence=0.9),),
        image_width=20,
        image_height=20,
    )
    target = OCRTarget(bbox_px=BBoxPx((100.0, 100.0, 120.0, 120.0)), reason="picture")
    placeholder = TextToken(
        text="",
        bbox=BBoxPx((100.0, 100.0, 120.0, 120.0)),
        sanitized=True,
    )

    assert (
        filter_ocr_spans_overlapping_chars(result, target=target, page_chars=(placeholder,))
        == result
    )


def test_ocr_overlap_filter_still_prefers_readable_pdfium_text() -> None:
    result = OCRResult(
        spans=(OCRSpan(text="duplicate", bbox=BBoxPx((0.0, 0.0, 20.0, 20.0)), confidence=0.9),),
        image_width=20,
        image_height=20,
    )
    target = OCRTarget(bbox_px=BBoxPx((100.0, 100.0, 120.0, 120.0)), reason="picture")
    readable = TextToken(text="x", bbox=BBoxPx((100.0, 100.0, 120.0, 120.0)))

    filtered = filter_ocr_spans_overlapping_chars(result, target=target, page_chars=(readable,))

    assert filtered.spans == ()


def test_table_ocr_gate_counts_only_readable_pdfium_chars() -> None:
    placeholders = [
        TextToken(text="", bbox=BBoxPx((float(i), 0.0, float(i + 1), 1.0)), sanitized=True)
        for i in range(5)
    ]
    readable = TextToken(text="x", bbox=BBoxPx((10.0, 0.0, 11.0, 1.0)))

    assert not has_minimum_readable_chars(placeholders, 5)
    assert has_minimum_readable_chars([*placeholders, readable], 1)


def test_ocr_sort_empty_input() -> None:
    assert _reading_order_texts([]) == []


def test_ocr_sort_single_span() -> None:
    assert _reading_order_texts([((0.0, 0.0, 50.0, 10.0), "hello")]) == ["hello"]


def test_ocr_sort_same_baseline_sorts_by_x() -> None:
    """All spans on one row → sorted left-to-right by x_left."""
    spans = [
        ((100.0, 10.0, 150.0, 25.0), "c"),
        ((0.0, 10.0, 50.0, 25.0), "a"),
        ((50.0, 10.0, 100.0, 25.0), "b"),
    ]
    assert _reading_order_texts(spans) == ["a", "b", "c"]


def test_ocr_sort_distinct_rows_top_to_bottom() -> None:
    """Disjoint y-extents (real separate lines) → rows ordered top-down."""
    spans = [
        ((0.0, 50.0, 50.0, 65.0), "row2-left"),
        ((60.0, 10.0, 110.0, 25.0), "row1-right"),
        ((0.0, 10.0, 50.0, 25.0), "row1-left"),
        ((60.0, 50.0, 110.0, 65.0), "row2-right"),
    ]
    assert _reading_order_texts(spans) == [
        "row1-left",
        "row1-right",
        "row2-left",
        "row2-right",
    ]


def test_ocr_sort_sub_pixel_jitter_does_not_scramble() -> None:
    """PP-OCRv4 same-row y-jitter must not scramble horizontal word order (Issue #9).

    Strict (y_top, x_left) sorting emits "Newberry, one is Oregon," on the first
    row. Grouping by row before sorting x preserves "Newberry, Oregon, is one";
    the second row remains below the first in either ordering.
    """
    spans = [
        ((0.0, 10.0, 30.0, 22.0), "Newberry,"),
        ((40.0, 11.2, 80.0, 23.2), "Oregon,"),
        ((90.0, 10.5, 120.0, 22.5), "is"),
        ((130.0, 10.0, 150.0, 22.0), "one"),
        ((0.0, 25.0, 20.0, 37.0), "of"),
        ((30.0, 26.1, 90.0, 38.1), "largest"),
    ]
    assert _reading_order_texts(spans) == [
        "Newberry,",
        "Oregon,",
        "is",
        "one",
        "of",
        "largest",
    ]


def test_ocr_sort_partial_overlap_is_same_row() -> None:
    """Adjacent spans whose y-extents overlap by >= 50% of the
    smaller height count as one row even if the overlap isn't 100%."""
    # 12-px-tall spans, second offset by 4 px (overlap = 8 px = 0.67 × 12).
    spans = [
        ((50.0, 4.0, 100.0, 16.0), "b"),
        ((0.0, 0.0, 50.0, 12.0), "a"),
    ]
    assert _reading_order_texts(spans) == ["a", "b"]


def _reading_order_texts(spans: list[tuple[BBoxPx, str]]) -> list[str]:
    """The texts of ``group_ocr_spans_into_rows`` flattened row by row (the old
    ``_sort_ocr_spans_reading_order``)."""
    return [text for row in group_ocr_spans_into_rows(spans) for _, text in row]


def _det(label: LayoutLabel, bbox: BBoxPx, *, conf: float = 0.9) -> LayoutDetection:
    return LayoutDetection(label=label, bbox=bbox, confidence=conf)


def test_redundancy_no_detections_returns_false() -> None:
    assert is_redundant_to_layout_text((0.0, 0.0, 1000.0, 1000.0), [], min_count=3) is False


def test_redundancy_below_threshold_returns_false() -> None:
    """Two text detections inside the rect → 2 < 3 → not redundant."""
    rect = (0.0, 0.0, 1000.0, 1000.0)
    dets = [
        _det(LayoutLabel.TEXT, (100.0, 100.0, 200.0, 150.0)),
        _det(LayoutLabel.SECTION_HEADER, (100.0, 200.0, 200.0, 250.0)),
    ]
    assert is_redundant_to_layout_text(rect, dets, min_count=3) is False


def test_redundancy_at_or_above_threshold_returns_true() -> None:
    """Three+ text detections inside the rect → redundant → suppress."""
    rect = (0.0, 0.0, 1000.0, 1000.0)
    dets = [
        _det(LayoutLabel.TEXT, (100.0, 100.0, 200.0, 150.0)),
        _det(LayoutLabel.SECTION_HEADER, (100.0, 200.0, 200.0, 250.0)),
        _det(LayoutLabel.LIST_ITEM, (100.0, 300.0, 200.0, 350.0)),
    ]
    assert is_redundant_to_layout_text(rect, dets, min_count=3) is True


def test_redundancy_picture_and_table_detections_do_not_count() -> None:
    """PICTURE and TABLE have their own builders; they don't signal
    "heron has captured the text content" — exclude from the count."""
    rect = (0.0, 0.0, 1000.0, 1000.0)
    dets = [
        _det(LayoutLabel.PICTURE, (100.0, 100.0, 900.0, 900.0)),
        _det(LayoutLabel.TABLE, (100.0, 100.0, 900.0, 900.0)),
        _det(LayoutLabel.PICTURE, (100.0, 100.0, 900.0, 900.0)),
    ]
    assert is_redundant_to_layout_text(rect, dets, min_count=3) is False


def test_redundancy_detection_outside_rect_does_not_count() -> None:
    """Centroid-in-rect — a text detection whose centroid is outside
    the bitmap rect doesn't contribute to the redundancy count."""
    rect = (0.0, 0.0, 500.0, 500.0)
    dets = [
        _det(LayoutLabel.TEXT, (100.0, 100.0, 200.0, 150.0)),
        _det(LayoutLabel.TEXT, (100.0, 200.0, 200.0, 250.0)),
        _det(LayoutLabel.TEXT, (600.0, 100.0, 700.0, 150.0)),  # outside (cx=650)
    ]
    assert is_redundant_to_layout_text(rect, dets, min_count=3) is False


def test_degenerate_underline_rule_block() -> None:
    """Canonical Issue #3 case: a 12×1 px text block containing a
    single ``_`` glyph (an extracted underline rule, not real text).
    The fomc-minutes top-right page-number-underline pattern."""
    bbox: BBoxPx = (1108.0, 97.0, 1120.0, 98.0)  # 12 wide, 1 tall
    assert is_degenerate_bbox(bbox, max_dim_px=2.0) is True


def test_degenerate_horizontal_rule_block() -> None:
    """A wide-but-thin horizontal rule between text sections."""
    bbox: BBoxPx = (40.0, 398.0, 359.0, 399.0)  # 319 wide, 1 tall
    assert is_degenerate_bbox(bbox, max_dim_px=2.0) is True


def test_degenerate_thin_decoration_block() -> None:
    """The bcg p25 bullet-stem decoration: 5×2 ``-`` blocks."""
    bbox: BBoxPx = (621.0, 422.0, 626.0, 424.0)  # 5 wide, 2 tall
    assert is_degenerate_bbox(bbox, max_dim_px=2.0) is True


def test_normal_text_block_not_degenerate() -> None:
    """A small-but-real text block (single line of body text at
    144 DPI, ~14 px tall) must NOT be classified as degenerate."""
    bbox: BBoxPx = (68.0, 1202.0, 911.0, 1217.0)  # 843 wide, 15 tall
    assert is_degenerate_bbox(bbox, max_dim_px=2.0) is False


def test_block_at_threshold_is_degenerate() -> None:
    """``<= max_dim_px`` is inclusive: a 2-px-tall block is dropped."""
    bbox: BBoxPx = (0.0, 0.0, 100.0, 2.0)
    assert is_degenerate_bbox(bbox, max_dim_px=2.0) is True


def test_block_just_above_threshold_kept() -> None:
    """A 3-px-tall block survives (sits above the 2-px threshold)."""
    bbox: BBoxPx = (0.0, 0.0, 100.0, 3.0)
    assert is_degenerate_bbox(bbox, max_dim_px=2.0) is False


def _dummy_coords() -> PageCoords:
    """Coords good enough to exercise ``px_to_pt`` — only the
    conversion runs; output values are not asserted on."""
    return PageCoords(cropbox=(0.0, 0.0, 612.0, 792.0), dpi=144.0)


def _block_at(bbox: BBoxPx) -> ContentBlock:
    """A minimal text block parked at the given pixel bbox; only
    ``bbox_px`` matters for the claim check."""
    return ContentBlock(
        kind="text",
        text="x",
        bbox=BBoxPt((0.0, 0.0, 0.0, 0.0)),
        bbox_px=bbox,
        source="text_extract",
    )


def test_group_ocr_spans_preserves_row_structure() -> None:
    """``group_ocr_spans_into_rows`` clusters OCR spans for per-row block emission
    on full-page-scan forms. Heron can label the whole page as one ``form``
    region; without per-row blocks, visual lines collapse into one paragraph."""
    spans = [
        ((0.0, 0.0, 50.0, 10.0), "row1-left"),
        ((60.0, 0.0, 110.0, 10.0), "row1-right"),
        ((0.0, 30.0, 50.0, 40.0), "row2-left"),
        ((60.0, 30.0, 110.0, 40.0), "row2-right"),
    ]
    rows = group_ocr_spans_into_rows(spans)
    assert len(rows) == 2
    assert [t for _, t in rows[0]] == ["row1-left", "row1-right"]
    assert [t for _, t in rows[1]] == ["row2-left", "row2-right"]


def test_orphan_ocr_span_outside_all_blocks_is_emitted() -> None:
    """A span whose centroid lies outside every existing block's
    bbox is the case heron missed on scanned PDFs — emit a
    standalone text block at the span's bbox so the content
    survives reading-order assembly."""
    blocks = [_block_at(BBoxPx((0.0, 0.0, 100.0, 100.0)))]
    # Span centroid at (500, 500) — far outside the one block.
    span_bbox = BBoxPx((480.0, 480.0, 520.0, 520.0))
    spans = [(span_bbox, "Decedent: PERRY, MATTHEW LANGFORD")]
    out = orphan_ocr_span_blocks(blocks, spans, _dummy_coords())
    assert len(out) == 1
    assert out[0].text == "Decedent: PERRY, MATTHEW LANGFORD"
    assert out[0].kind == "text"
    assert out[0].source == "ocr"
    assert out[0].bbox_px == span_bbox


def test_orphan_ocr_span_claimed_by_block_is_not_re_emitted() -> None:
    """An existing block claims a span whose centroid lies inside its bbox;
    do not emit the same span again as an orphan."""
    blocks = [_block_at(BBoxPx((400.0, 400.0, 600.0, 600.0)))]
    span_bbox = BBoxPx((480.0, 480.0, 520.0, 520.0))  # centroid 500,500 inside
    spans = [(span_bbox, "Inside heron region")]
    assert orphan_ocr_span_blocks(blocks, spans, _dummy_coords()) == []


def test_orphan_ocr_span_whitespace_only_dropped() -> None:
    """A whitespace-only OCR span isn't content worth recovering."""
    blocks = [_block_at(BBoxPx((0.0, 0.0, 100.0, 100.0)))]
    span_bbox = BBoxPx((480.0, 480.0, 520.0, 520.0))
    spans = [(span_bbox, "   \t  ")]
    assert orphan_ocr_span_blocks(blocks, spans, _dummy_coords()) == []


def test_orphan_ocr_span_outside_all_claim_bboxes_is_emitted() -> None:
    """A span whose centroid lies outside every block's bbox is
    emitted as an orphan even when the only block on the page sits
    far away — the claim union doesn't reach the span."""
    far_block = ContentBlock(
        kind="text",
        text="far away",
        bbox=BBoxPt((0.0, 0.0, 10.0, 10.0)),
        bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
        source="text_extract",
    )
    span_bbox = BBoxPx((480.0, 480.0, 520.0, 520.0))
    spans = [(span_bbox, "Recover me")]
    out = orphan_ocr_span_blocks([far_block], spans, _dummy_coords())
    assert len(out) == 1
    assert out[0].text == "Recover me"


def _styled_line(
    y0: float,
    y1: float,
    *,
    font_size_px: float | None = None,
    font_weight: int | None = None,
    font_name: str | None = None,
) -> TextLine:
    """Build a single-token TextLine with optional font metadata."""
    bbox = BBoxPx((0.0, y0, 100.0, y1))
    loose = BBoxPx((0.0, y0, 100.0, y0 + font_size_px)) if font_size_px is not None else None
    tok = TextToken(
        bbox=bbox,
        text="x",
        bbox_loose=loose,
        font_weight=font_weight,
        font_name=font_name,
    )
    return TextLine(bbox=bbox, chars=(bbox,), tokens=(tok,))


def test_line_style_same_font_no_split() -> None:
    """Body→body at identical font: no split."""
    a = _styled_line(0, 10, font_size_px=10.0, font_weight=400)
    b = _styled_line(12, 22, font_size_px=10.0, font_weight=400)
    assert line_style_changed(a, b) is False


def test_line_style_size_step_splits() -> None:
    """Size jump ≥ 1.2× → split."""
    a = _styled_line(0, 10, font_size_px=10.0, font_weight=400)
    b = _styled_line(12, 32, font_size_px=20.0, font_weight=400)
    assert line_style_changed(a, b) is True


def test_line_style_size_minor_variation_no_split() -> None:
    """Sub-1.2× variation (e.g., 10.0 → 11.5) doesn't split (real
    rendering noise + small italics adjustments)."""
    a = _styled_line(0, 10, font_size_px=10.0, font_weight=400)
    b = _styled_line(12, 23.5, font_size_px=11.5, font_weight=400)
    # ratio = 1.15 → no split
    assert line_style_changed(a, b) is False


def test_line_style_weight_step_splits() -> None:
    """Regular → bold at the same size → split. This catches academic
    section heads (same point size as body, bolder)."""
    a = _styled_line(0, 10, font_size_px=10.0, font_weight=400)
    b = _styled_line(12, 22, font_size_px=10.0, font_weight=700)
    assert line_style_changed(a, b) is True


def test_line_style_no_font_data_no_split() -> None:
    """Lines without ``bbox_loose`` / weight degrade to no-split
    (default weight=400 on both sides → no weight step)."""
    bbox_a = BBoxPx((0.0, 0.0, 100.0, 10.0))
    bbox_b = BBoxPx((0.0, 12.0, 100.0, 22.0))
    tok_a = TextToken(bbox=bbox_a, text="x")
    tok_b = TextToken(bbox=bbox_b, text="x")
    a = TextLine(bbox=bbox_a, chars=(bbox_a,), tokens=(tok_a,))
    b = TextLine(bbox=bbox_b, chars=(bbox_b,), tokens=(tok_b,))
    assert line_style_changed(a, b) is False


def _rendered_text(raw: str) -> str:
    """Observe smart-punctuation normalization through the production markdown entry point."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock

    block = ContentBlock(
        kind="text",
        text=raw,
        bbox=BBoxPt((0.0, 0.0, 0.0, 0.0)),
        bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
    )
    out = render_block_markdown(block)
    assert out is not None
    return out


def test_normalize_punct_curly_quotes_to_ascii() -> None:
    assert _rendered_text("Don’t") == "Don't"
    assert _rendered_text("‘a’") == "'a'"
    assert _rendered_text("“b”") == '"b"'


def test_normalize_punct_preserves_em_dash() -> None:
    """Em / en dashes are semantically distinct from hyphens; we
    preserve them rather than collapsing to ``-``."""
    assert _rendered_text("a — b") == "a — b"
    assert _rendered_text("a – b") == "a – b"


def test_normalize_punct_ellipsis_to_dots() -> None:
    assert _rendered_text("wait… stop") == "wait... stop"


def test_normalize_punct_nbsp_to_space() -> None:
    assert _rendered_text("a\xa0b") == "a b"


def test_render_block_table_format_markdown_emits_pipe_table() -> None:
    """Default ``table_format='markdown'`` re-renders the block's
    grid as a GFM pipe-table from ``block.table`` rather than
    passing through the HTML in ``block.text``."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock, TableCell, TableContent, TableGrid

    cells = (
        TableCell(
            row_start=0,
            row_end=1,
            col_start=0,
            col_end=1,
            bbox=BBoxPx((0, 0, 50, 20)),
            is_column_header=True,
        ),
        TableCell(
            row_start=0,
            row_end=1,
            col_start=1,
            col_end=2,
            bbox=BBoxPx((50, 0, 100, 20)),
            is_column_header=True,
        ),
        TableCell(
            row_start=1,
            row_end=2,
            col_start=0,
            col_end=1,
            bbox=BBoxPx((0, 20, 50, 40)),
        ),
        TableCell(
            row_start=1,
            row_end=2,
            col_start=1,
            col_end=2,
            bbox=BBoxPx((50, 20, 100, 40)),
        ),
    )
    grid = TableGrid(
        n_rows=2,
        n_cols=2,
        row_separators=(0.0, 20.0, 40.0),
        col_separators=(0.0, 50.0, 100.0),
        cells=cells,
        table_bbox=BBoxPx((0, 0, 100, 40)),
        image_width=100,
        image_height=40,
    )
    table = TableContent(
        grid=grid,
        cell_text={(0, 0): "Col1", (0, 1): "Col2", (1, 0): "a", (1, 1): "b"},
        n_chars_in_cells=8,
        n_chars_unassigned=0,
    )
    block = ContentBlock(
        kind="table",
        text="<table>SHOULD-NOT-BE-USED-IN-MD-MODE</table>",
        bbox=BBoxPt((0, 0, 100, 40)),
        bbox_px=BBoxPx((0, 0, 100, 40)),
        table=table,
    )
    md = render_block_markdown(block)
    # Pipe-table is auto-formatted (columns padded to max-width). Cell
    # content widths: "Col1"/"Col2" = 4, "a"/"b" = 1. Per-column width
    # max(4, 4) = 4 for both columns (above the 3-min divider floor).
    assert "| Col1 | Col2 |" in md
    assert "| ---- | ---- |" in md
    assert "| a    | b    |" in md
    assert "<table>" not in md


def test_pipe_table_cell_collapses_mid_value_wrap_without_space() -> None:
    """Pdfium's narrow-cell extraction returns multi-line values like
    ``28,663\\r\\n,827`` (the value visually wrapped within the cell).
    The pipe-table renderer must rejoin these WITHOUT inserting a
    space — naive ``\\s+ → ' '`` collapse produces ``28,663 ,827``,
    corrupted numeric text.

    Models Form 10-Q Medallion Stockholders' Equity table.
    Rule: line-break followed by non-alphabetic (digit, comma, ``$``,
    paren) → mid-token wrap → drop the break with no space inserted."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock, TableCell, TableContent, TableGrid

    cells = (
        TableCell(
            row_start=0,
            row_end=1,
            col_start=0,
            col_end=1,
            bbox=BBoxPx((0, 0, 50, 20)),
            is_column_header=True,
        ),
        TableCell(
            row_start=0,
            row_end=1,
            col_start=1,
            col_end=2,
            bbox=BBoxPx((50, 0, 100, 20)),
            is_column_header=True,
        ),
        TableCell(
            row_start=1,
            row_end=2,
            col_start=0,
            col_end=1,
            bbox=BBoxPx((0, 20, 50, 40)),
        ),
        TableCell(
            row_start=1,
            row_end=2,
            col_start=1,
            col_end=2,
            bbox=BBoxPx((50, 20, 100, 40)),
        ),
    )
    grid = TableGrid(
        n_rows=2,
        n_cols=2,
        row_separators=(0.0, 20.0, 40.0),
        col_separators=(0.0, 50.0, 100.0),
        cells=cells,
        table_bbox=BBoxPx((0, 0, 100, 40)),
        image_width=100,
        image_height=40,
    )
    table = TableContent(
        grid=grid,
        cell_text={
            (0, 0): "Label",
            (0, 1): "Amount",
            (1, 0): "Total",
            # Wrapped numeric: comma-leading continuation → no space
            (1, 1): "28,663\r\n,827",
        },
        n_chars_in_cells=20,
        n_chars_unassigned=0,
    )
    block = ContentBlock(
        kind="table",
        text="",
        bbox=BBoxPt((0, 0, 100, 40)),
        bbox_px=BBoxPx((0, 0, 100, 40)),
        table=table,
    )
    md = render_block_markdown(block)
    assert "28,663,827" in md, f"mid-value soft wrap must rejoin without space; got {md!r}"
    assert "28,663 ,827" not in md, "no spurious space at comma boundary"


def test_pipe_table_cell_preserves_word_boundary_space_on_wrap() -> None:
    """Symmetric guard: when a multi-line cell wraps at a true word
    boundary (next line starts with alphabetic character), the
    soft-wrap collapse must insert a space (``Common\\r\\nStock`` →
    ``Common Stock``). Without this, the renderer would mangle
    multi-word cell labels into single words."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock, TableCell, TableContent, TableGrid

    cells = (
        TableCell(
            row_start=0,
            row_end=1,
            col_start=0,
            col_end=1,
            bbox=BBoxPx((0, 0, 100, 20)),
            is_column_header=True,
        ),
    )
    grid = TableGrid(
        n_rows=1,
        n_cols=1,
        row_separators=(0.0, 20.0),
        col_separators=(0.0, 100.0),
        cells=cells,
        table_bbox=BBoxPx((0, 0, 100, 20)),
        image_width=100,
        image_height=20,
    )
    table = TableContent(
        grid=grid,
        cell_text={(0, 0): "Common\r\nStock\r\nShares"},
        n_chars_in_cells=15,
        n_chars_unassigned=0,
    )
    block = ContentBlock(
        kind="table",
        text="",
        bbox=BBoxPt((0, 0, 100, 20)),
        bbox_px=BBoxPx((0, 0, 100, 20)),
        table=table,
    )
    md = render_block_markdown(block)
    assert "Common Stock Shares" in md, (
        f"alpha-leading wrap must preserve word boundary as space; got {md!r}"
    )


def test_render_block_list_item_preserves_numbered_marker() -> None:
    """A ``list_item`` whose text already starts with an original
    numbering marker (``5.`` / ``5)`` / ``(5)`` / ``a.``) renders the
    text as-is — the source already supplies a list-item marker; adding
    ``- `` on top of it produces ugly ``- 5. text`` double-marking.

    Mirrors docling's ``OrigListItemMarkerMode.AUTO``: preserve
    original ordering markers rather than adding another prefix.
    The Pascal User Manual p.134 ``5. If Ch is a variable …`` clause
    is the canonical case."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    for text in (
        "5. If Ch is a variable of type Char, then Read assigns the character.",
        "42. A long-numbered item",
        "5) Numeric with paren",
        "(5) Parenthesized number",
        "[3] Bracketed footnote-style",
        "a. Lower-case lettered",
        "A. Upper-case lettered",
        "iv. Roman numeral",
    ):
        block = ContentBlock(
            kind="list_item",
            text=text,
            bbox=BBoxPt((0, 0, 100, 30)),
            bbox_px=BBoxPx((0, 0, 100, 30)),
        )
        md = render_block_markdown(block)
        assert md == text, (
            f"numbered/lettered marker must be preserved as-is; got {md!r} for input {text!r}"
        )


def test_render_block_list_item_strips_leading_bullet_glyph() -> None:
    """``list_item`` text starting with a PDF-extracted bullet glyph
    (U+2022 BULLET, with or without trailing space) must have the
    glyph stripped — chowder's renderer prepends ``- `` as the markdown
    list marker, so the glyph would otherwise double up.

    Mirrors ATT 10-K MD&A page where pdfium extracts ``•Mobility
    provides...`` and chowder previously rendered
    ``- •Mobility provides...``."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    block = ContentBlock(
        kind="list_item",
        text="•Mobility provides nationwide wireless service.",
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )
    md = render_block_markdown(block)
    assert md == "- Mobility provides nationwide wireless service."


def test_render_block_list_item_strips_leading_bullet_with_space() -> None:
    """Same as above but with one space between bullet and content
    (``• Item`` instead of ``•Item``). Common in PDFs that put a
    visible kerning space between the bullet glyph and the text."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    block = ContentBlock(
        kind="list_item",
        text="• Item content",
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )
    assert render_block_markdown(block) == "- Item content"


def test_render_block_list_item_strips_leading_dash_marker() -> None:
    """Conventional ASCII-dash and en-dash list markers also get
    stripped — PDFs sometimes use ``- Item`` or ``– Item`` as
    typeset markers instead of bullet glyphs."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    for raw in ("- Apple", "– Apple", "— Apple", "* Apple"):
        block = ContentBlock(
            kind="list_item",
            text=raw,
            bbox=BBoxPt((0, 0, 100, 30)),
            bbox_px=BBoxPx((0, 0, 100, 30)),
        )
        assert render_block_markdown(block) == "- Apple", f"failed for {raw!r}"


def test_render_block_list_item_preserves_mid_text_bullets() -> None:
    """Only the LEADING marker is stripped. Bullet glyphs mid-text
    (in ``A • B • C`` for example) are content, not markers, and
    must be preserved."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    block = ContentBlock(
        kind="list_item",
        text="• A • B • C",
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )
    # Leading "• " stripped once; mid-line bullets preserved.
    assert render_block_markdown(block) == "- A • B • C"


def test_render_block_list_item_strip_does_not_emit_empty() -> None:
    """A list_item whose ONLY content is a bullet glyph (no actual
    text) becomes empty after stripping and must return ``None`` so
    no empty ``- `` line leaks into the markdown output."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    block = ContentBlock(
        kind="list_item",
        text="•",
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )
    assert render_block_markdown(block) is None


def test_render_block_checkbox_emits_text_as_is() -> None:
    """Checkbox blocks render as plain text — the glyph ``☐`` /
    ``☒`` already in the extracted text is the visible indicator,
    so the markdown line is faithful to the PDF without ``- [x]`` /
    ``- [ ]`` markup. Mirrors how the Form 10-Q ``Smaller reporting
    company ☒`` line should look in the output."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    selected = ContentBlock(
        kind="checkbox_selected",
        text="Accelerated filer ☒",
        bbox=BBoxPt((0, 0, 200, 30)),
        bbox_px=BBoxPx((0, 0, 200, 30)),
    )
    unselected = ContentBlock(
        kind="checkbox_unselected",
        text="Large accelerated filer ☐",
        bbox=BBoxPt((0, 0, 200, 30)),
        bbox_px=BBoxPx((0, 0, 200, 30)),
    )
    assert render_block_markdown(selected) == "Accelerated filer ☒"
    assert render_block_markdown(unselected) == "Large accelerated filer ☐"


def test_render_block_checkbox_passes_through_when_heron_misclassifies() -> None:
    """Heron sometimes mis-classifies the checkbox region (selected
    vs unselected), but the GLYPH in the text is deterministic from
    the PDF char stream and authoritative for the reader. Since we
    render plain text, the heron class doesn't introduce any wrong
    markup — the visible glyph speaks for itself.

    Mirrors Form 10-Q where heron tagged ``Smaller reporting company
    ☒`` as ``checkbox_unselected`` but the visible glyph is ☒."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock

    misclassified = ContentBlock(
        kind="checkbox_unselected",
        text="Smaller reporting company ☒",
        bbox=BBoxPt((0, 0, 200, 30)),
        bbox_px=BBoxPx((0, 0, 200, 30)),
    )
    # Plain-text rendering means the misclassification doesn't leak
    # into the output — the reader sees the correct ``☒`` glyph.
    assert render_block_markdown(misclassified) == "Smaller reporting company ☒"


def test_pipe_table_divider_after_first_header_row_only() -> None:
    """GFM pipe-tables allow exactly one header row before the
    divider. When TATR detects multi-row headers (a ``Percent
    Change`` super-column spanning two sub-columns), the divider
    must go after the FIRST header row; subsequent header rows
    appear as body rows. Without this, the markdown is malformed
    GFM and strict parsers misinterpret it."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock, TableCell, TableContent, TableGrid

    # 3-row header + 1 body row, 3 cols. Mirrors the ATT 10-K
    # "Operating Revenues" 3-level header.
    cells = (
        # Row 0 header — only col 2 has content (super-column label).
        TableCell(
            row_start=0,
            row_end=1,
            col_start=0,
            col_end=1,
            bbox=BBoxPx((0, 0, 50, 20)),
            is_column_header=True,
        ),
        TableCell(
            row_start=0,
            row_end=1,
            col_start=1,
            col_end=2,
            bbox=BBoxPx((50, 0, 100, 20)),
            is_column_header=True,
        ),
        TableCell(
            row_start=0,
            row_end=1,
            col_start=2,
            col_end=3,
            bbox=BBoxPx((100, 0, 150, 20)),
            is_column_header=True,
        ),
        # Row 1 header — sub-headers.
        TableCell(
            row_start=1,
            row_end=2,
            col_start=0,
            col_end=1,
            bbox=BBoxPx((0, 20, 50, 40)),
            is_column_header=True,
        ),
        TableCell(
            row_start=1,
            row_end=2,
            col_start=1,
            col_end=2,
            bbox=BBoxPx((50, 20, 100, 40)),
            is_column_header=True,
        ),
        TableCell(
            row_start=1,
            row_end=2,
            col_start=2,
            col_end=3,
            bbox=BBoxPx((100, 20, 150, 40)),
            is_column_header=True,
        ),
        TableCell(row_start=2, row_end=3, col_start=0, col_end=1, bbox=BBoxPx((0, 40, 50, 60))),
        TableCell(row_start=2, row_end=3, col_start=1, col_end=2, bbox=BBoxPx((50, 40, 100, 60))),
        TableCell(row_start=2, row_end=3, col_start=2, col_end=3, bbox=BBoxPx((100, 40, 150, 60))),
    )
    grid = TableGrid(
        n_rows=3,
        n_cols=3,
        row_separators=(0.0, 20.0, 40.0, 60.0),
        col_separators=(0.0, 50.0, 100.0, 150.0),
        cells=cells,
        table_bbox=BBoxPx((0, 0, 150, 60)),
        image_width=150,
        image_height=60,
    )
    table = TableContent(
        grid=grid,
        cell_text={
            (0, 0): "",
            (0, 1): "",
            (0, 2): "Percent Change",
            (1, 0): "Label",
            (1, 1): "2020",
            (1, 2): "2020 vs. 2019",
            (2, 0): "Communications",
            (2, 1): "$138,850",
            (2, 2): "(2.5)%",
        },
        n_chars_in_cells=50,
        n_chars_unassigned=0,
    )
    block = ContentBlock(
        kind="table",
        text="",
        bbox=BBoxPt((0, 0, 150, 60)),
        bbox_px=BBoxPx((0, 0, 150, 60)),
        table=table,
    )
    md = render_block_markdown(block)
    lines = md.splitlines()
    # Tables are auto-formatted (padded). Col widths driven by widest
    # cell per col: 14 (Communications), 8 ($138,850), 14 (Percent Change).
    # Row 0 first, then divider, then row 1 and row 2 as body.
    assert lines[0] == "|                |          | Percent Change |", lines[0]
    assert lines[1] == "| -------------- | -------- | -------------- |", lines[1]
    assert lines[2] == "| Label          | 2020     | 2020 vs. 2019  |", lines[2]
    assert lines[3] == "| Communications | $138,850 | (2.5)%         |", lines[3]
    assert sum(1 for ln in lines if ln.lstrip().startswith("| --")) == 1


def test_render_block_table_format_html_renders_from_block_table() -> None:
    """``table_format='html'`` renders an ``<table>`` from
    ``block.table.grid``. ``block.text`` is no longer the carrier
    for table rendering output — ``markdown_export`` owns the render."""
    from chowder.pdf.markdown_export import render_block_markdown
    from chowder.pdf.types import BBoxPt, ContentBlock, TableCell, TableContent, TableGrid

    grid = TableGrid(
        n_rows=2,
        n_cols=2,
        col_separators=(0.0, 50.0, 100.0),
        row_separators=(0.0, 20.0, 40.0),
        cells=(
            TableCell(
                row_start=0,
                row_end=1,
                col_start=0,
                col_end=1,
                bbox=BBoxPx((0.0, 0.0, 50.0, 20.0)),
                is_column_header=True,
            ),
            TableCell(
                row_start=0,
                row_end=1,
                col_start=1,
                col_end=2,
                bbox=BBoxPx((50.0, 0.0, 100.0, 20.0)),
                is_column_header=True,
            ),
            TableCell(
                row_start=1,
                row_end=2,
                col_start=0,
                col_end=1,
                bbox=BBoxPx((0.0, 20.0, 50.0, 40.0)),
            ),
            TableCell(
                row_start=1,
                row_end=2,
                col_start=1,
                col_end=2,
                bbox=BBoxPx((50.0, 20.0, 100.0, 40.0)),
            ),
        ),
        table_bbox=BBoxPx((0.0, 0.0, 100.0, 40.0)),
        image_width=100,
        image_height=40,
    )
    table = TableContent(
        grid=grid,
        cell_text={(0, 0): "Col1", (0, 1): "Col2", (1, 0): "a", (1, 1): "b"},
        n_chars_in_cells=8,
        n_chars_unassigned=0,
    )
    block = ContentBlock(
        kind="table",
        text="",
        bbox=BBoxPt((0, 0, 100, 40)),
        bbox_px=BBoxPx((0, 0, 100, 40)),
        table=table,
    )
    md = render_block_markdown(block, table_format="html")
    assert md is not None
    assert md.startswith("<table>")
    assert "<td> Col1 </td>" in md
    assert "<td> a </td>" in md


def test_cluster_paragraphs_splits_on_style_transition() -> None:
    """Heading line followed by body lines: cluster split at the
    style transition even when vertical gap is small (tight leading
    common in academic-paper layouts)."""
    heading = _styled_line(0, 14, font_size_px=14.0, font_weight=700)
    body = [
        _styled_line(16 + i * 12, 26 + i * 12, font_size_px=10.0, font_weight=400) for i in range(5)
    ]
    clusters = cluster_lines_to_paragraphs([heading, *body])
    assert len(clusters) == 2
    assert len(clusters[0]) == 1
    assert len(clusters[1]) == 5


def _run_line(y0: float, y1: float, runs: list[tuple[str, str, float, float]]) -> TextLine:
    """A TextLine whose tokens are ``(text, font_name, left, right)`` runs at the declared weight
    used for the non-bold PDFium 153 faces in these fixtures (400), in the given (content-stream)
    order."""
    toks = tuple(
        TextToken(
            bbox=BBoxPx((left, y0, right, y1)),
            text=text,
            bbox_loose=BBoxPx((left, y0, right, y0 + 10.0)),
            font_weight=400,
            font_name=name,
        )
        for text, name, left, right in runs
    )
    return TextLine(
        bbox=BBoxPx((0.0, y0, 300.0, y1)), chars=tuple(t.bbox for t in toks), tokens=toks
    )


def test_medium_subheading_splits_from_book_body_at_equal_declared_weight() -> None:
    """Book and Medium both report /FontWeight 400; the font name ranks Medium heavier."""
    heading = _run_line(0, 10, [("Types of State Boards", "FuturaBT-Medium", 0, 200)])
    body = [
        _run_line(12 + 12 * i, 22 + 12 * i, [("body", "FuturaBT-Book", 0, 300)]) for i in range(3)
    ]
    assert line_style_changed(heading, body[0]) is True
    assert [len(c) for c in cluster_lines_to_paragraphs([heading, *body])] == [1, 3]


def test_run_in_lead_continuing_in_body_weight_does_not_split() -> None:
    """A Medium lead-in whose sentence continues in Book across the line join stays one paragraph,
    whatever order the content stream draws the runs in."""
    lead = _run_line(
        0,
        10,
        [
            ("promotion", "FuturaBT-Book", 180, 240),
            ("Research and Innovation:", "FuturaBT-Medium", 10, 170),
            ("\uf076", "FDFJEG+Wingdings-Regular", 0, 6),
        ],
    )
    body = _run_line(12, 22, [("of research through programs", "FuturaBT-Book", 10, 240)])
    assert line_style_changed(lead, body) is False


def test_italic_emphasis_does_not_split_but_bold_italic_heading_does() -> None:
    body = _run_line(0, 10, [("As a", "FuturaBT-Book", 0, 300)])
    emphasis = _run_line(12, 22, [("general observation", "FuturaBT-MediumItalic", 0, 300)])
    assert line_style_changed(body, emphasis) is False
    heading = _styled_line(
        30, 40, font_size_px=10.0, font_weight=1244, font_name="TimesNewRomanPS-BoldItalicMT"
    )
    text = _styled_line(42, 52, font_size_px=10.0, font_weight=550, font_name="TimesNewRomanPSMT")
    assert line_style_changed(heading, text) is True


def test_upright_heading_over_italic_body_splits() -> None:
    """Italic exempts emphasis (a heavier italic line), not an upright heading over italic body."""
    heading = _run_line(0, 10, [("Abstract", "FuturaBT-Medium", 0, 120)])
    body = _run_line(12, 22, [("an italic abstract body line", "FuturaBT-BookItalic", 0, 300)])
    assert line_style_changed(heading, body) is True


def test_superscript_marker_does_not_decide_the_join() -> None:
    """A regular-weight footnote marker at the end of a bold heading does not hide the heading."""
    marker = TextToken(
        bbox=BBoxPx((121.0, 0.0, 125.0, 5.0)),
        text="1",
        bbox_loose=BBoxPx((121.0, 0.0, 125.0, 5.0)),
        font_weight=400,
        font_name="Calibri",
    )
    chars = [
        TextToken(
            bbox=BBoxPx((10.0 * i, 0.0, 10.0 * i + 9.0, 10.0)),
            text=c,
            bbox_loose=BBoxPx((10.0 * i, 0.0, 10.0 * i + 9.0, 10.0)),
            font_weight=700,
            font_name="Calibri-Bold",
        )
        for i, c in enumerate("Introduction")
    ]
    toks = (*chars, marker)
    heading = TextLine(
        bbox=BBoxPx((0.0, 0.0, 125.0, 10.0)), chars=tuple(t.bbox for t in toks), tokens=toks
    )
    body = _run_line(12, 22, [("Body text starts here", "Calibri", 0, 300)])
    assert line_style_changed(heading, body) is True


class _FakeOcrCrop:
    closed = False

    def close(self) -> None:
        self.closed = True


class _FakeOcrPage:
    """Records the crop box requested and returns a sentinel image.
    ``size`` is large so the far-edge clamp in ``ocr_region_at_dpi`` is
    a no-op for these fixtures."""

    def __init__(self, size: tuple[int, int] = (100000, 100000)) -> None:
        self.crop_box: tuple[int, int, int, int] | None = None
        self.size = size
        self.cropped = _FakeOcrCrop()

    def crop(self, box: tuple[int, int, int, int]) -> _FakeOcrCrop:
        self.crop_box = box
        return self.cropped


class _FakeOcrStage:
    """``_run_ocr`` returns fixed spans in the higher-DPI crop's coords."""

    def __init__(self, result: OCRResult) -> None:
        self._result = result
        self.received: ImagePayload | None = None

    def _run_ocr(self, image: ImagePayload) -> OCRResult:
        self.received = image
        return self._result


def testocr_region_at_dpi_scales_crop_and_spans_back() -> None:
    """At ``scale=2.0`` the region is cropped from the 2x page render
    (bbox doubled), and the spans + image dims come back divided by the
    scale so they live in base-DPI crop-local coords — coordinate-
    identical to OCRing a base-DPI crop, but recognized from sharp
    higher-DPI glyphs."""
    hi_dpi_result = OCRResult(
        spans=(
            OCRSpan(text="Aircraft", bbox=BBoxPx((20.0, 40.0, 60.0, 80.0)), confidence=0.9),
            OCRSpan(text="Alloy", bbox=BBoxPx((20.0, 100.0, 80.0, 140.0)), confidence=0.8),
        ),
        image_width=200,
        image_height=120,
    )
    page = _FakeOcrPage()
    stage = _FakeOcrStage(hi_dpi_result)

    out = ocr_region_at_dpi(
        stage,  # type: ignore[arg-type]
        ocr_page_image=page,
        scale=2.0,
        bbox_px=BBoxPx((10.0, 20.0, 110.0, 70.0)),
    )

    # Crop taken at the scaled (2x) bbox.
    assert page.crop_box == (20, 40, 220, 140)
    assert stage.received is not None and stage.received.data is page.cropped
    assert page.cropped.closed
    assert len(out.spans) == 2
    # Spans divided by the scale back to base-DPI crop-local coords.
    assert out.spans[0].bbox == BBoxPx((10.0, 20.0, 30.0, 40.0))
    assert out.spans[0].text == "Aircraft"
    assert out.spans[1].bbox == BBoxPx((10.0, 50.0, 40.0, 70.0))
    assert out.image_width == 100
    assert out.image_height == 60


def test_ocr_region_closes_crop_on_failure() -> None:
    page = _FakeOcrPage()

    class FailingStage:
        def _run_ocr(self, image):
            assert not image.data.closed
            raise ValueError("OCR failed")

    with pytest.raises(ValueError, match="OCR failed"):
        ocr_region_at_dpi(
            FailingStage(),  # type: ignore[arg-type]
            ocr_page_image=page,
            scale=1.0,
            bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
        )
    assert page.cropped.closed


def testocr_region_at_dpi_scale_one_is_passthrough() -> None:
    """``scale=1.0`` (re-render disabled / page already high-DPI) crops
    the base ``page_image`` at the round() origin and returns the OCR
    result untouched."""
    base_result = OCRResult(
        spans=(OCRSpan(text="x", bbox=BBoxPx((1.0, 2.0, 3.0, 4.0)), confidence=0.5),),
        image_width=50,
        image_height=25,
    )
    page = _FakeOcrPage()
    stage = _FakeOcrStage(base_result)

    out = ocr_region_at_dpi(
        stage,  # type: ignore[arg-type]
        ocr_page_image=page,
        scale=1.0,
        bbox_px=BBoxPx((5.0, 6.0, 55.0, 31.0)),
    )

    assert page.crop_box == (5, 6, 55, 31)
    assert out is base_result
    assert len(out.spans) == 1


def testocr_region_at_dpi_fractional_bbox_uses_round_origin() -> None:
    """A FRACTIONAL heron bbox crops at ``round(l * scale)`` (closest grid
    point to the true sub-pixel origin) — NOT ``int(l) * scale``. Pins the
    rounding mode that integer-bbox tests can't see; an int()-anchor here
    scores marginally worse on bench table TEDS."""
    hi = OCRResult(
        spans=(OCRSpan(text="t", bbox=BBoxPx((10.0, 10.0, 30.0, 30.0)), confidence=0.9),),
        image_width=200,
        image_height=120,
    )
    # scale=2.0, l=10.7 -> round(10.7*2) = round(21.4) = 21 (NOT int(10.7)*2 = 20).
    page2 = _FakeOcrPage()
    out2 = ocr_region_at_dpi(
        _FakeOcrStage(hi),  # type: ignore[arg-type]
        ocr_page_image=page2,
        scale=2.0,
        bbox_px=BBoxPx((10.7, 20.3, 110.4, 70.9)),
    )
    assert page2.crop_box == (21, 41, round(110.4 * 2), round(70.9 * 2))
    assert out2.spans[0].bbox == BBoxPx((5.0, 5.0, 15.0, 15.0))  # (10,10,30,30) / 2

    # scale=1.0, l=10.7 -> round(10.7) = 11 (NOT int(10.7)=10).
    page1 = _FakeOcrPage()
    out1 = ocr_region_at_dpi(
        _FakeOcrStage(hi),  # type: ignore[arg-type]
        ocr_page_image=page1,
        scale=1.0,
        bbox_px=BBoxPx((10.7, 20.3, 110.4, 70.9)),
    )
    assert page1.crop_box == (11, 20, round(110.4), round(70.9))
    assert out1 is hi


def testocr_region_at_dpi_clamps_far_edge_to_image_bounds() -> None:
    """A non-exact 2x render can leave the scaled far edge 1px past the
    image; the crop box is clamped to the page image size."""
    hi = OCRResult(spans=(), image_width=10, image_height=10)
    page = _FakeOcrPage(size=(200, 150))
    out = ocr_region_at_dpi(
        _FakeOcrStage(hi),  # type: ignore[arg-type]
        ocr_page_image=page,
        scale=2.0,
        bbox_px=BBoxPx((0.0, 0.0, 110.0, 90.0)),  # 2x -> (0,0,220,180) > (200,150)
    )
    assert page.crop_box == (0, 0, 200, 150)
    assert len(out.spans) == 0


_ORPHAN_PAGE_BBOX = BBoxPx((0.0, 0.0, 1000.0, 1000.0))


def _grid_token(x0: float, y0: float, w: float, h: float = 8.0) -> TextToken:
    return TextToken(text="ab", bbox=BBoxPx((x0, y0, x0 + w, y0 + h)))


def _grid_band(
    col_row_counts: list[int],
    *,
    col_pitch: float = 200.0,
    row_pitch: float = 20.0,
    narrow_w: float = 20.0,
    wide_w: float = 120.0,
    y_off_nonref: float = 0.0,
    fill_all: bool = False,
) -> list[TextToken]:
    """Build orphan-band tokens: one column per entry in
    ``col_row_counts`` (value = number of rows). Row 0 of each column is
    ``wide_w`` so the column's measured width exceeds a narrow cell (giving
    a low cell-fill ratio); other rows are ``narrow_w`` unless ``fill_all``.
    ``y_off_nonref`` shifts non-first columns vertically to break the
    cross-column baseline correspondence."""
    toks: list[TextToken] = []
    for c, nrows in enumerate(col_row_counts):
        x0 = 10.0 + c * col_pitch
        off = y_off_nonref if c > 0 else 0.0
        for r in range(nrows):
            y0 = 10.0 + r * row_pitch + off
            w = wide_w if (fill_all or r == 0) else narrow_w
            toks.append(_grid_token(x0, y0, w))
    return toks


def test_orphan_band_is_table_fires_on_aligned_grid() -> None:
    """A 3-column band with equal per-column line counts, 1:1 baseline
    correspondence, and non-wrapping cells IS a table — count assertion
    on the recovered columns + lines (mortgage_96 fingerprint)."""
    band = _grid_band([6, 6, 6])
    out = orphan_band_is_table(band, _ORPHAN_PAGE_BBOX, AssemblyConfig())
    assert out is not None
    cols, full_band_lines = out
    assert len(cols) == 3
    assert len(full_band_lines) == 6


def test_orphan_band_not_table_single_column() -> None:
    """Gate 1: a single-column band (bullet list / paragraph / equation
    stack) never becomes a table."""
    assert orphan_band_is_table(_grid_band([6]), _ORPHAN_PAGE_BBOX, AssemblyConfig()) is None


def test_orphan_band_not_table_too_few_lines() -> None:
    """Gate 2: 2-line columns can't establish a row correspondence."""
    assert orphan_band_is_table(_grid_band([2, 2, 2]), _ORPHAN_PAGE_BBOX, AssemblyConfig()) is None


def test_orphan_band_not_table_drifting_counts() -> None:
    """Gate 3: unequal per-column line counts (independent paragraph
    breaks = 2-column prose) are rejected."""
    assert orphan_band_is_table(_grid_band([6, 3, 6]), _ORPHAN_PAGE_BBOX, AssemblyConfig()) is None


def test_orphan_band_not_table_misaligned_baselines() -> None:
    """Gate 4: equal counts but no cross-column baseline correspondence
    (independent leading) is rejected."""
    band = _grid_band([6, 6, 6], y_off_nonref=12.0)
    assert orphan_band_is_table(band, _ORPHAN_PAGE_BBOX, AssemblyConfig()) is None


def test_orphan_band_not_table_wrapped_prose_cells() -> None:
    """Gate 5 (the grafted guard): a shared-baseline three-column body
    whose cells WRAP to fill their column (fill ~1.0) is prose, not a
    table — this is the case the rejected grid-validation design got
    wrong (medical_healthcare_41)."""
    band = _grid_band([6, 6, 6], fill_all=True)
    assert orphan_band_is_table(band, _ORPHAN_PAGE_BBOX, AssemblyConfig()) is None


def test_orphan_band_is_table_fires_on_two_column_boundary() -> None:
    """Positive boundary case: the minimum ``orphan_table_min_cols`` (2)
    aligned grid still fires (the gate tests otherwise only cover the
    3-column case)."""
    out = orphan_band_is_table(_grid_band([6, 6]), _ORPHAN_PAGE_BBOX, AssemblyConfig())
    assert out is not None
    cols, lines = out
    assert len(cols) == 2
    assert len(lines) == 6


def _blank_page_text_ctx(dpi: float) -> PageTextCtx:
    """A real ``PageTextCtx`` over a blank 612x792 pt page: the native grid needs a live
    ``PageTextSession`` for its per-cell text queries (which all answer ``""`` here), while cell
    COUNTS come from the centroid pass over the synthetic band."""
    import io

    import pypdfium2 as pdfium
    from chowder.pdf._pdfium import pdfium_lock

    with pdfium_lock():
        pdf = pdfium.PdfDocument.new()
        pdf.new_page(612.0, 792.0)
        buf = io.BytesIO()
        pdf.save(buf)
        pdf.close()
    return open_page_text(buf.getvalue(), dpi)


def test_try_orphan_grid_as_table_routes_and_tallies_losslessly() -> None:
    """End-to-end on the synthesis path (not just the gate): a firing
    band yields one ``table`` block with a 3-col grid AND credits EVERY
    band char to a cell (lossless tally — would have caught the
    1-column-separator bug). Count assertions per the repository engineering invariants."""

    band = _grid_band([6, 6, 6])
    coords = PageCoords(cropbox=(0.0, 0.0, 612.0, 792.0), dpi=144.0)

    text_ctx = _blank_page_text_ctx(coords.dpi)
    try:
        result = orphan_band_table_block(
            band, _ORPHAN_PAGE_BBOX, 1000, 1000, text_ctx, AssemblyConfig()
        )
    finally:
        text_ctx.close()
    assert result is not None
    block, n_in_cells = result

    assert block is not None
    assert block.kind == "table"
    assert block.source == "table_grid"
    assert block.table is not None
    assert block.table.grid.n_cols == 3
    assert block.table.grid.n_rows == 6
    assert n_in_cells == len(band) == 18
    assert block.table.n_chars_in_cells == 18


def test_tatr_failure_warns_before_emitting_an_empty_table() -> None:
    crops = []

    class FailingTableStage:
        @staticmethod
        def run(stream):  # type: ignore[no-untyped-def]
            [item] = list(stream)
            crops.append(item.payload.data)
            return [
                ErrorEnvelope(
                    item=item,
                    exception=RuntimeError("synthetic TATR failure"),
                    stage_name="table",
                )
            ]

    stage = AssemblyStage(
        AssemblyConfig(),
        ocr_stage=object(),  # type: ignore[arg-type]
        table_stage=FailingTableStage(),  # type: ignore[arg-type]
    )
    det = _det(LayoutLabel.TABLE, BBoxPx((0.0, 0.0, 20.0, 20.0)))
    coords = PageCoords(cropbox=(0.0, 0.0, 20.0, 20.0), dpi=72.0)

    with pytest.warns(RuntimeWarning, match="synthetic TATR failure"):
        block = stage._build_table_block(
            det=det,
            page_image=Image.new("RGB", (20, 20)),
            chars_in_region=[],
            text_ctx=object(),  # type: ignore[arg-type]
            coords=coords,
            get_ocr_page=lambda: pytest.fail("TATR failure must not enter OCR fallback"),
        )

    assert block.kind == "table"
    assert block.source == "none"
    assert block.text == ""
    assert len(crops) == 1
    with pytest.raises(ValueError, match="closed image"):
        crops[0].getpixel((0, 0))


# Italic skew must remain horizontal; treating scattered italic titles as rotated
# runs can produce a page-spanning union bbox and duplicate content.


def _tok(angle: float) -> TextToken:
    return TextToken(bbox=BBoxPx((0.0, 0.0, 5.0, 10.0)), text="x", angle=angle)


def test_build_orphan_text_block_spans_the_cluster_and_reads_per_line() -> None:
    """A ragged cluster — a right-indented first line + a left-aligned continuation — yields one
    block over the cluster's union bbox. Its text is read PER LINE, never through the union bbox
    (which reaches left under line 1 and would re-read a neighbouring region's chars): that query
    discipline is pinned natively in ``src/pdf/assembly/orphans.rs``; here a blank page answers
    every query empty, so the block degrades to ``source="none"``."""
    line1 = TextLine(
        bbox=BBoxPx((812.0, 100.0, 1070.0, 118.0)),  # right-indented tail
        chars=(BBoxPx((812.0, 100.0, 1070.0, 118.0)),),
        tokens=(TextToken(text="tail", bbox=BBoxPx((812.0, 100.0, 1070.0, 118.0))),),
    )
    line2 = TextLine(
        bbox=BBoxPx((145.0, 120.0, 1070.0, 138.0)),  # left-aligned continuation
        chars=(BBoxPx((145.0, 120.0, 1070.0, 138.0)),),
        tokens=(TextToken(text="rest", bbox=BBoxPx((145.0, 120.0, 1070.0, 138.0))),),
    )
    text_ctx = _blank_page_text_ctx(144.0)
    try:
        block = build_orphan_text_block([line2, line1], text_ctx)
        assert build_orphan_text_block([], text_ctx) is None
    finally:
        text_ctx.close()

    assert block is not None
    assert block.kind == "text"
    assert block.bbox_px == BBoxPx((145.0, 100.0, 1070.0, 138.0))
    assert block.text == ""
    assert block.source == "none"


def test_deviation_from_horizontal_normalizes_angle() -> None:
    # italic skew (~12°) is near horizontal; a full turn collapses to 0;
    # quarter/three-quarter turns and a half turn are far from horizontal.
    # abs_tol (not the default rel_tol) so the 2π → 0.0 case compares cleanly.
    dev = deviation_from_horizontal
    assert math.isclose(dev(math.radians(12)), math.radians(12), abs_tol=1e-9)
    assert math.isclose(dev(2 * math.pi), 0.0, abs_tol=1e-9)
    assert math.isclose(dev(math.pi / 2), math.pi / 2, abs_tol=1e-9)
    assert math.isclose(dev(-math.pi / 2), math.pi / 2, abs_tol=1e-9)
    assert math.isclose(dev(3 * math.pi / 2), math.pi / 2, abs_tol=1e-9)
    assert math.isclose(dev(math.pi), math.pi, abs_tol=1e-9)


def test_partition_rotated_chars_italic_skew_stays_horizontal() -> None:
    italics = [_tok(math.radians(12)) for _ in range(40)]
    horizontal, rotated = partition_rotated_chars(italics)
    assert len(rotated) == 0
    assert len(horizontal) == 40


def test_partition_rotated_chars_vertical_stamp_is_rotated() -> None:
    stamp = [_tok(math.pi / 2) for _ in range(20)]
    horizontal, rotated = partition_rotated_chars(stamp)
    assert len(rotated) == 20
    assert len(horizontal) == 0


def test_partition_rotated_chars_full_turn_is_horizontal() -> None:
    # An angle of 2π (≈360°) is a full turn = horizontal, not maximally
    # rotated — a plain abs() would wrongly bucket it as rotated.
    full_turn = [_tok(2 * math.pi) for _ in range(10)]
    horizontal, rotated = partition_rotated_chars(full_turn)
    assert len(rotated) == 0
    assert len(horizontal) == 10


def _vtok(left: float, top: float) -> TextToken:
    """A π/2 vertical stamp char ~8×10 px at (left, top)."""
    return TextToken(bbox=BBoxPx((left, top, left + 8.0, top + 10.0)), text="x", angle=math.pi / 2)


def test_rotated_char_runs_splits_far_apart_runs() -> None:
    # Two vertical stamps far apart (a left-margin and a right-margin run) in ONE angle
    # bucket must split into two runs — so neither block's union bbox spans the body text
    # between them (the silent-duplication bug).
    left = [_vtok(10.0, y) for y in range(100, 220, 12)]  # left margin
    right = [_vtok(580.0, y) for y in range(100, 220, 12)]  # right margin
    runs = rotated_char_runs(left + right)
    assert len(runs) == 2
    assert {len(r) for r in runs} == {len(left)}


def test_rotated_char_runs_keeps_one_contiguous_run_together() -> None:
    run = [_vtok(10.0, y) for y in range(100, 280, 12)]
    assert len(rotated_char_runs(run)) == 1


def test_build_rotated_text_blocks_reads_each_run_over_its_own_bbox() -> None:
    """Two far-apart same-angle runs (a stamp in each margin) are two runs, each read over its
    OWN tight bbox and never over the page-spanning union — which a bounded-text query would fill
    with the horizontal body text between them. The run split and the per-run bboxes are pinned
    natively (``src/pdf/assembly/rotated.rs``); here a blank page answers every query empty, so
    no block survives, and the runs themselves are checked through ``rotated_char_runs``."""
    left = [_vtok(10.0, y) for y in range(100, 220, 12)]
    right = [_vtok(580.0, y) for y in range(100, 220, 12)]
    runs = rotated_char_runs(left + right)
    assert len(runs) == 2
    assert {len(run) for run in runs} == {10}
    text_ctx = _blank_page_text_ctx(144.0)
    try:
        assert build_rotated_text_blocks(left + right, text_ctx) == []
        assert build_rotated_text_blocks([], text_ctx) == []
    finally:
        text_ctx.close()


# Below-baseline underscores need loose-centroid recovery when their tight ink
# falls outside a cropped text region.


def test_partition_chars_by_region_first_match_and_miss() -> None:
    dets = [
        _det(LayoutLabel.TABLE, (0.0, 0.0, 100.0, 20.0)),
        _det(LayoutLabel.TEXT, (0.0, 40.0, 100.0, 60.0)),
    ]
    regions = [d.bbox for d in dets]
    chars = [
        TextToken(bbox=BBoxPx((10.0, 5.0, 20.0, 15.0)), text="a"),  # centroid (15, 10): region 0
        TextToken(bbox=BBoxPx((45.0, 45.0, 55.0, 55.0)), text="b"),  # centroid (50, 50): region 1
        TextToken(bbox=BBoxPx((45.0, 25.0, 55.0, 35.0)), text="c"),  # centroid (50, 30): the gap
    ]
    assert partition_chars_by_region(regions, chars) == [0, 1, -1]


def test_below_baseline_glyph_tight_orphans_but_loose_reclaims_region() -> None:
    # Region's bottom is the letter baseline (y=20). A trailing underscore's
    # TIGHT ink sits below it (cy ~22.5 > 20 + 1px tol) -> tight centroid
    # orphans. Its LOOSE font-cell is baseline-anchored (same as the letters)
    # -> loose centroid (cy 16) lands inside the region, reclaiming it.
    region = [_det(LayoutLabel.TABLE, (0.0, 0.0, 100.0, 20.0))]
    regions = [d.bbox for d in region]
    tight_only = TextToken(bbox=BBoxPx((30.0, 22.0, 40.0, 23.0)), text="_")
    assert partition_chars_by_region(regions, [tight_only]) == [-1], (
        "below-baseline tight centroid must orphan (the bug)"
    )
    underscore = TextToken(
        bbox=BBoxPx((30.0, 22.0, 40.0, 23.0)),  # tight: ~1px tall, below baseline
        text="_",
        bbox_loose=BBoxPx((30.0, 8.0, 40.0, 24.0)),  # loose font cell, baseline-anchored
    )
    assert partition_chars_by_region(regions, [underscore]) == [0], (
        "loose font-cell centroid must reclaim the region (the fix)"
    )


def test_ocr_rows_for_region_slack_matches_the_partition_claim() -> None:
    """A span whose centroid sits in the HERON_CENTROID_SLACK_PX band JUST outside a region edge is
    claimed by native region partitioning (tol=slack). The block builders must re-filter
    with the SAME slack, or the span is dropped from the region's rows and re-emitted as a
    fragmenting orphan. A bare column (tol=0) call still excludes it."""
    from chowder.pdf.bbox import HERON_CENTROID_SLACK_PX
    from chowder.pdf.types import BBoxPx

    region = BBoxPx((0.0, 0.0, 100.0, 100.0))
    # Span centered at x=100.5 — 0.5 px past the right edge, inside the 1 px slack band.
    span = (BBoxPx((100.0, 49.0, 101.0, 51.0)), "word")
    spans = [span]

    assert ocr_rows_for_region(region, spans) == []
    rows = ocr_rows_for_region(region, spans, tol=HERON_CENTROID_SLACK_PX)
    assert [t for row in rows for _, t in row] == ["word"]
