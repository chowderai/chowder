"""Table-grid character accounting across diverse real table shapes.

Require ``n_chars_in_table == n_chars_in_cells + len(unassigned)`` with no unassigned
characters. The corpus includes a narrow income statement, a multi-table page and a
wide rate-sensitivity table to exercise header and spanning-cell variants.
Managed Heron/TATR artifacts require HF_TOKEN while the release bucket is private.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder._native import (
    absorb_marker_only_rows,
    assign_text_to_grid,
    build_grid,
    derive_column_separators,
    merge_text_lines_by_stream_order,
    merge_text_lines_by_tatr_rows,
    rescue_undersegmented_merged_lines,
)
from chowder._native import validate_column_separators as _validate_column_separators
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.rendering import render_page_to_image
from chowder.pdf.stages.layout import LayoutStage
from chowder.pdf.stages.table import TableStage
from chowder.pdf.text import detect_text_lines, extract_page_tokens, open_page_text
from chowder.pdf.types import (
    BBoxPx,
    ImagePayload,
    LayoutLabel,
    LayoutResult,
    TableDetection,
    TableGrid,
    TableLabel,
    TableStructureResult,
    TextLine,
    TextToken,
    TokenAssignment,
)
from chowder.pipeline import ErrorEnvelope, WorkUnit

from tests._pdf_corpus import corpus_pdf, requires_pdf_corpus

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_FORM_10Q = corpus_pdf("Form 10-Q Medallion Financial Corp.pdf")
_RENDER_DPI = 144.0

# TATR's graph, external weights, and metadata are one release-catalog install group.
# ``ensure_tatr_weights()`` resolves and verifies all three lazily before TableStage opens the
# graph.
# ``HF_TOKEN`` is required until that repository becomes public.


@pytest.fixture(scope="module")
def layout_stage() -> LayoutStage:
    """Reuse a lazy LayoutStage fixture. Runtime acquisition uses the managed
    model bundle/cache, and native pools manage initialized sessions."""
    return LayoutStage()


@pytest.fixture(scope="module")
def table_stage() -> TableStage:
    """Reuse a lazy TableStage fixture. When absent, its managed TATR graph,
    external data and metadata are acquired together from HF; private
    repository access requires ``HF_TOKEN``. Native pools manage sessions."""
    if not os.environ.get("HF_TOKEN"):
        pytest.skip(
            "TATR bundle download requires HF_TOKEN (private release bucket). "
            "Set HF_TOKEN to run TableStage-dependent tests."
        )
    return TableStage()


# Pipeline helper — returns
# the per-table TokenAssignment objects so tests can inspect the invariant.


def _extract_page_bytes(src: pdfium.PdfDocument, page_no_0idx: int) -> bytes:
    dst = pdfium.PdfDocument.new()
    dst.import_pages(src, [page_no_0idx])
    buf = io.BytesIO()
    dst.save(buf)
    dst.close()
    return buf.getvalue()


def _build_table_assignments(
    pdf_path: Path,
    page_no_0idx: int,
    layout_stage: LayoutStage,
    table_stage: TableStage,
) -> list[tuple[TokenAssignment, TableGrid]]:
    """Run the full layout → table → grid → centroid-assign pipeline
    on one page; return one ``(TokenAssignment, TableGrid)`` per detected
    TABLE region. Empty list if the page has no tables."""
    with pdfium_lock():
        src = pdfium.PdfDocument(str(pdf_path))
    try:
        with pdfium_lock():
            page_bytes = _extract_page_bytes(src, page_no_0idx)
        pil = render_page_to_image(page_bytes, dpi=_RENDER_DPI)

        text_ctx = open_page_text(page_bytes, _RENDER_DPI)
        page_chars, _, _ = extract_page_tokens(page_bytes, _RENDER_DPI, session=text_ctx.session)

        try:
            unit: WorkUnit[ImagePayload] = WorkUnit(
                payload=ImagePayload(data=pil),
                parent_id=pdf_path.stem,
                sequence=page_no_0idx,
            )
            [layout_out] = list(layout_stage.run(iter([unit])))
            assert not isinstance(layout_out, ErrorEnvelope), (
                f"LayoutStage failed on {pdf_path.name} p{page_no_0idx + 1}: "
                f"{layout_out.exception!r}"
            )
            lr: LayoutResult = layout_out.payload
            tables = [d for d in lr.detections if d.label is LayoutLabel.TABLE]

            assignments: list[tuple[TokenAssignment, TableGrid]] = []
            for tdet in tables:
                l, t, r, b = tdet.bbox
                if r - l < 10 or b - t < 10:
                    continue
                crop = pil.crop((int(l), int(t), int(r), int(b)))
                crop_unit: WorkUnit[ImagePayload] = WorkUnit(
                    payload=ImagePayload(data=crop),
                    parent_id=pdf_path.stem,
                )
                [ts_out] = list(table_stage.run(iter([crop_unit])))
                assert not isinstance(ts_out, ErrorEnvelope), (
                    f"TableStage failed on {pdf_path.name} "
                    f"p{page_no_0idx + 1} t={tdet.bbox}: {ts_out.exception!r}"
                )
                raw: TableStructureResult = ts_out.payload

                layout_bbox = BBoxPx((0.0, 0.0, float(crop.width), float(crop.height)))
                text_lines = (
                    detect_text_lines(
                        page_chars,
                        table_offset=(float(int(l)), float(int(t))),
                        table_bbox=layout_bbox,
                    )
                    if page_chars
                    else []
                )
                grid = build_grid(raw, text_lines, layout_table_bbox=layout_bbox)
                with pdfium_lock():
                    assignment = assign_text_to_grid(
                        text_ctx,
                        page_chars,
                        table_offset=(float(int(l)), float(int(t))),
                        grid=grid,
                    )
                assignments.append((assignment, grid))
        finally:
            text_ctx.close()
    finally:
        with pdfium_lock():
            src.close()

    return assignments


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
@pytest.mark.parametrize(
    ("page_no_0idx", "expected_min_tables"),
    [
        # Numbers verified against rendered table grids.
        # Asserting *minimum* table count (not exact) so a small layout-
        # detection variation across model versions doesn't break the
        # test — but a complete miss (zero tables on an obviously-table-
        # heavy page) does.
        pytest.param(4, 1, id="p5-income-statement-wide"),
        pytest.param(17, 5, id="p18-multi-table-page"),
        pytest.param(60, 1, id="p61-rate-sensitivity-large"),
    ],
)
def test_grid_lossless_invariant_holds_on_form10q(
    page_no_0idx: int,
    expected_min_tables: int,
    layout_stage: LayoutStage,
    table_stage: TableStage,
) -> None:
    """For every TABLE region on the page, the table-grid algorithm's
    own correctness contract — every in-table char lands in exactly
    one cell — must hold. ``unassigned == 0`` per table."""
    assignments = _build_table_assignments(_FORM_10Q, page_no_0idx, layout_stage, table_stage)

    assert len(assignments) >= expected_min_tables, (
        f"Form 10-Q p{page_no_0idx + 1}: expected ≥{expected_min_tables} "
        f"tables, got {len(assignments)}. Layout model may have regressed "
        f"or the page-no offset is wrong."
    )

    for i, (a, _grid) in enumerate(assignments):
        assert a.n_chars_in_table == a.n_chars_in_cells + len(a.unassigned), (
            f"p{page_no_0idx + 1} t{i}: bookkeeping broken — "
            f"n_chars_in_table={a.n_chars_in_table}, "
            f"n_chars_in_cells={a.n_chars_in_cells}, "
            f"unassigned={len(a.unassigned)}. "
            f"This is internally inconsistent in TokenAssignment itself."
        )
        # These fixtures are expected to cover every in-table token with a grid cell.
        # Nonzero unassigned counts require inspecting coverage and coordinate geometry.
        assert len(a.unassigned) == 0, (
            f"p{page_no_0idx + 1} t{i}: lossless invariant violated — "
            f"{len(a.unassigned)} chars landed in the table region but in "
            f"no cell. Sample tokens: "
            f"{[(tk.text, tk.bbox) for tk in a.unassigned[:5]]}. "
            f"Likely causes: (1) build_grid produced overlapping cells; "
            f"(2) cell bboxes don't tile the table region; "
            f"(3) coordinate-frame regression in text_extract."
        )
        assert a.n_chars_in_table > 0, (
            f"p{page_no_0idx + 1} t{i}: zero chars in table region. "
            f"Not necessarily wrong (could be a vector-only signature "
            f"block), but on Form 10-Q this is suspicious."
        )


# Pin row counts as well as lossless character accounting; accounting alone
# cannot detect merged rows caused by using loose instead of tight bboxes.


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
@pytest.mark.parametrize(
    ("page_no_0idx", "table_idx", "expected_rows", "expected_cols"),
    [
        # Numbers verified against rendered table grids
        # on the original tight-charbox baseline. If the dual-storage
        # ``TextToken`` accidentally feeds loose bboxes to
        # ``detect_text_lines`` (or any other bbox consumer), tightly-set
        # rows merge and these counts drop. Pinning catches that swap.
        pytest.param(4, 0, 41, 3, id="p5-balance-sheet"),
        pytest.param(7, 0, 51, 11, id="p8-equity-changes"),
        pytest.param(60, 0, 33, 9, id="p61-rate-sensitivity"),
    ],
)
def test_grid_row_count_pinned_to_tight_bbox_baseline(
    page_no_0idx: int,
    table_idx: int,
    expected_rows: int,
    expected_cols: int,
    layout_stage: LayoutStage,
    table_stage: TableStage,
) -> None:
    """Row counts on representative Form 10-Q tables must match the
    original tight-charbox baseline.

    Why this is a separate test from the lossless invariant above:
    the lossless test checks ``n_chars_in_table == n_chars_in_cells
    + unassigned`` — i.e., every char is accounted for. It does NOT
    check that rows are *correctly separated*. Under loose bboxes
    fed to ``detect_text_lines``, adjacent tightly-set rows merge
    into single grid rows (their loose y-extents touch); chars
    still all land in some cell, the lossless invariant still
    holds, but cell text is concatenated across what should be
    separate rows. The dual-storage ``TextToken`` solves this by
    feeding ``c.bbox`` (tight) to ``detect_text_lines``; this test
    pins the shape so a future regression that inadvertently swaps
    bbox flavors is caught before it ships.
    """
    assignments = _build_table_assignments(_FORM_10Q, page_no_0idx, layout_stage, table_stage)
    assert table_idx < len(assignments), (
        f"p{page_no_0idx + 1}: expected at least {table_idx + 1} table(s), "
        f"got {len(assignments)}. Layout-detection regression?"
    )
    _assignment, grid = assignments[table_idx]

    assert grid.n_rows == expected_rows, (
        f"p{page_no_0idx + 1} t{table_idx}: expected {expected_rows} rows, "
        f"got {grid.n_rows}. Likely cause: detect_text_lines started reading "
        f"c.bbox_loose (loose bboxes touch in tight typography → row merge). "
        f"It should read c.bbox (tight)."
    )
    assert grid.n_cols == expected_cols, (
        f"p{page_no_0idx + 1} t{table_idx}: expected {expected_cols} cols, "
        f"got {grid.n_cols}. Layout / column-detection regression."
    )


def test_column_separators_never_collapse_to_zero_columns() -> None:
    """When ``tolerance`` exceeds the column pitch, single-linkage clustering chains
    every edge into ONE cluster. Forcing that lone separator to ``table_left`` then
    ``table_right`` would yield ``[table_right]`` -> ``n_cols=0`` and the whole table
    would render as an empty string (silent data loss). The builder must degrade to a
    single column spanning the table instead."""

    def _seps(n_cols: int, tolerance: float) -> list[float]:
        dets = tuple(
            TableDetection(
                label=TableLabel.TABLE_COLUMN,
                bbox=BBoxPx((float(i * 14), 0.0, float(i * 14 + 14), 20.0)),
                confidence=0.9,
            )
            for i in range(n_cols)
        )
        dets += (
            TableDetection(
                label=TableLabel.TABLE,
                bbox=BBoxPx((0.0, 0.0, 140.0, 20.0)),
                confidence=0.9,
            ),
        )
        result = TableStructureResult(detections=dets, image_width=140, image_height=20)
        return derive_column_separators(
            result,
            [],
            column_separator_tolerance_px=tolerance,
            validate_columns=False,
        )

    # 10 columns, 14px pitch, tolerance 15 > pitch -> everything clusters into one.
    seps = _seps(10, 15.0)
    assert seps == [0.0, 140.0]
    assert len(seps) - 1 == 1

    seps2 = _seps(10, 2.0)
    assert len(seps2) - 1 == 10
    assert seps2[0] == 0.0 and seps2[-1] == 140.0

    assert _seps(0, 5.0) == [0.0, 140.0]


def test_build_grid_handles_empty_table_result() -> None:
    """A TATR result with zero detections + no text lines must produce
    an empty grid without crashing. Catches a regression where the
    early-return path stops handling the degenerate input."""
    empty = TableStructureResult(
        detections=(),
        image_width=400,
        image_height=200,
    )
    grid = build_grid(empty, text_lines=[])

    assert grid.n_rows == 0
    assert grid.n_cols == 0
    assert grid.cells == ()
    assert grid.row_separators == ()
    assert grid.col_separators == ()
    assert grid.image_width == 400
    assert grid.image_height == 200


def _mktoken(x0: float, y0: float, x1: float, y1: float, text: str = "x") -> TextToken:
    return TextToken(bbox=BBoxPx((x0, y0, x1, y1)), text=text)


def _mkline(tokens: list[TextToken]) -> TextLine:
    """Build a TextLine from tokens. Mirrors ``detect_text_lines``'s
    output: bbox is the union of token tight bboxes; ``chars`` are
    those tight bboxes (used by col-sep validation); ``tokens`` are
    the original refs (used by stream-order merge for authoritative
    cluster membership)."""
    bboxes = [t.bbox for t in tokens]
    x0 = min(b[0] for b in bboxes)
    y0 = min(b[1] for b in bboxes)
    x1 = max(b[2] for b in bboxes)
    y1 = max(b[3] for b in bboxes)
    return TextLine(
        bbox=BBoxPx((x0, y0, x1, y1)),
        chars=tuple(bboxes),
        tokens=tuple(tokens),
    )


def test_merge_text_lines_by_stream_order_merges_column_major_wrap() -> None:
    """A two-column row that wraps with column-major content-stream
    authoring (each cell drawn as one text run, top-to-bottom): per
    column, line A's chars are stream-adjacent to line B's, and other
    columns' chars don't sit between them in the index range. Should
    merge into one logical row."""
    line_a_col1 = [_mktoken(10, 0, 30, 10), _mktoken(30, 0, 50, 10)]
    line_b_col1 = [_mktoken(10, 12, 30, 22), _mktoken(30, 12, 50, 22)]
    line_a_col2 = [_mktoken(110, 0, 130, 10), _mktoken(130, 0, 150, 10)]
    line_b_col2 = [_mktoken(110, 12, 130, 22), _mktoken(130, 12, 150, 22)]

    text_lines = [_mkline(line_a_col1 + line_a_col2), _mkline(line_b_col1 + line_b_col2)]

    # Stream order: col1 fully (A then B as one wrap), then col2 fully.
    chars = line_a_col1 + line_b_col1 + line_a_col2 + line_b_col2
    col_seps = [0.0, 100.0, 200.0]

    merged = merge_text_lines_by_stream_order(
        text_lines,
        chars,
        col_separators=col_seps,
        table_offset=(0.0, 0.0),
    )

    assert len(merged) == 1
    assert merged[0].bbox[1] == 0
    assert merged[0].bbox[3] == 22


def test_merge_text_lines_by_stream_order_rejects_separate_rows() -> None:
    """A Cash-style false positive: two genuinely separate rows where
    pdfium drew line A fully then line B fully. The (1) footnote
    markers happen to be stream-consecutive across the line boundary
    with small dx, so dx-only would call this a wrap. The per-column
    contiguity check rejects: line A and line B both have chars in
    every column, but in each column line A's chars and line B's
    chars are interrupted in the stream by the OTHER columns'
    content. No merge."""
    # Line A: label at col 0, value at col 1, value at col 2, '(1)' marker.
    line_a_chars = [
        _mktoken(10, 0, 50, 10),  # col 0 label
        _mktoken(110, 0, 140, 10),  # col 1 value
        _mktoken(210, 0, 240, 10),  # col 2 value
        _mktoken(60, 0, 70, 10),  # col 0 (1) marker
    ]
    line_b_chars = [
        _mktoken(60, 12, 70, 22),  # col 0 (1) marker  ← stream-adjacent to line A's
        _mktoken(10, 12, 50, 22),  # col 0 label
        _mktoken(110, 12, 140, 22),  # col 1 value
        _mktoken(210, 12, 240, 22),  # col 2 value
    ]
    text_lines = [_mkline(line_a_chars), _mkline(line_b_chars)]

    # Stream order: full line A (label, val, val, (1)), then full line B
    # ((1), label, val, val). The two (1) markers are stream-adjacent
    # with small dx, so this pair will be a candidate. But within col 1,
    # line A's value and line B's value are separated in the stream by
    # line A's (1), line B's (1), and line B's label.
    chars = line_a_chars + line_b_chars
    col_seps = [0.0, 100.0, 200.0, 300.0]

    merged = merge_text_lines_by_stream_order(
        text_lines,
        chars,
        col_separators=col_seps,
        table_offset=(0.0, 0.0),
    )

    assert len(merged) == 2


def test_merge_text_lines_by_stream_order_yoverlap_merges_vertically_centered() -> None:
    """v4 y-overlap edge source: when cells are vertically centered,
    a single-line cell (e.g. ``Award``) sits between a multi-line
    cell's wraps (``Date of`` / ``ceremony``) in y-sort order. After
    y-sorting the lines are 0=Date of (top), 1=Award (centered, in
    a different column), 2=ceremony (bottom). Stream-order alone
    misses the wrap because it requires Δline=+1 while ``Date of``
    → ``ceremony`` is Δ=+2. The y-overlap edge source plus union-
    component contiguity must merge all three into one logical row.

    Models the SW Wiki p1 header-band case."""
    # Line 0: "Date of" in col 0, y=[0, 10]
    # Line 1: "Award" in col 1, y=[7, 18] — y-overlaps both 0 and 2
    # Line 2: "ceremony" in col 0, y=[16, 26]
    line0_chars = [_mktoken(10, 0, 30, 10, text="D")]  # 1 char, col 0
    line1_chars = [_mktoken(110, 7, 130, 18, text="A")]  # 1 char, col 1
    line2_chars = [_mktoken(10, 16, 35, 26, text="c")]  # 1 char, col 0

    text_lines = [_mkline(line0_chars), _mkline(line1_chars), _mkline(line2_chars)]
    # Stream order: line 1 first (Award/Cat/etc are drawn before
    # Date of/ceremony in pdfium's order), then line 0, then line 2.
    chars = [line1_chars[0], line0_chars[0], line2_chars[0]]
    col_seps = [0.0, 100.0, 200.0]

    merged = merge_text_lines_by_stream_order(
        text_lines,
        chars,
        col_separators=col_seps,
        table_offset=(0.0, 0.0),
    )

    # All three lines collapse to one logical row via:
    #   - y-overlap (0, 1) → vacuous pass (no shared cols) → merge {0, 1}
    #   - y-overlap (1, 2) → vacuous pass (no shared cols) AND
    #     union-component check on col 0 (lines 0 and 2 both have content,
    #     idx 1 → idx 2 stream-adjacent → contiguous) → merge {0, 1, 2}
    assert len(merged) == 1
    assert merged[0].bbox[1] == 0
    assert merged[0].bbox[3] == 26


def test_merge_text_lines_by_stream_order_union_catches_transitive_conflict() -> None:
    """v4 union-component validation catches transitive cross-row
    chains that pair-wise checks miss. Models the World Bank p34
    case where:
      - lines 0, 1 are part of row A (col 1 wrap, contiguous)
      - lines 2, 3 are part of row B (different cell, different
        TJ block in col 1)
      - line 1 has col-2 content stream-contiguous to line 2's
        col-2 content (column-major-author bridging across rows)
    Pair-wise (v3 semantics) would chain (0,1) → (1,2) → (2,3)
    via col 2's bridge, even though col 1's content from row A
    and row B is genuinely different. v4's union-component
    contiguity check sees lines 0, 1, 3 all have col 1 content
    and rejects the merge because the combined col 1 indices
    aren't stream-contiguous."""
    line0_chars = [_mktoken(10, 0, 30, 10, text="M")]  # col 1, "Mun"
    line1_chars = [
        _mktoken(10, 12, 30, 22, text="i"),  # col 1, "ities" wrap of "Mun-ities"
        _mktoken(110, 12, 130, 22, text="E"),
    ]  # col 2, "Evolve" start of col 2
    line2_chars = [_mktoken(110, 24, 130, 34, text="r")]  # col 2, "release" continuation
    line3_chars = [_mktoken(10, 36, 30, 46, text="A")]  # col 1, "All" (different row)

    text_lines = [
        _mkline(line0_chars),
        _mkline(line1_chars),
        _mkline(line2_chars),
        _mkline(line3_chars),
    ]

    # Stream order — column-major-author style: col 1 of row A walked
    # down, then col 2 of row A walked down, then col 1 of row B.
    chars = [
        line0_chars[0],  # idx 0  col 1, line 0
        line1_chars[0],  # idx 1  col 1, line 1 (wrap)
        line1_chars[1],  # idx 2  col 2, line 1
        line2_chars[0],  # idx 3  col 2, line 2 (wrap)
        line3_chars[0],  # idx 4  col 1, line 3 (next row)
    ]
    col_seps = [0.0, 100.0, 200.0]

    merged = merge_text_lines_by_stream_order(
        text_lines,
        chars,
        col_separators=col_seps,
        table_offset=(0.0, 0.0),
    )

    # Lines 0+1+2 merge; line 3 stays separate because combined col-1 indexes
    # [0,1,4] are not contiguous in the proposed union.
    assert len(merged) == 2, f"expected 2 logical rows, got {len(merged)}: {merged}"


def test_merge_text_lines_single_col_unmerge_blocks_worksheet_collapse() -> None:
    """Worksheet-style sparse table: 5 labels in col 0, empty col 1.
    Pdfium emits the labels stream-sequentially (one per row, top to
    bottom), so the per-column contiguity check passes (col 0 chars
    form one stream block) and the greedy merge collapses all 5 into
    one group. The post-merge single-column un-merge guard then
    reverts a single-column group when its row spacing exceeds
    the wrap threshold — i.e., no second column anchors a "this is really a
    wrap" signal. Output: all 5 originals preserved.

    Models opendataloader-bench docs 149 / 165 — the canonical
    sparse-table failure mode. The fix doesn't require a TATR-row
    signal: column structure and spacing discriminate the worksheet
    case from a genuine multi-column wrap."""
    # Use realistic row spacing: 10px line height, 20px row gap
    # → gap/height ≈ 2.0, well above the wrap threshold (0.5).
    rows_tokens = [_mktoken(10, 30 * i, 50, 30 * i + 10) for i in range(5)]
    text_lines = [_mkline([t]) for t in rows_tokens]
    chars = list(rows_tokens)  # stream order = top-to-bottom.
    col_seps = [0.0, 100.0, 200.0]  # col 1 always empty.

    merged = merge_text_lines_by_stream_order(
        text_lines, chars, col_separators=col_seps, table_offset=(0.0, 0.0)
    )
    assert len(merged) == 5, (
        f"single-col guard must preserve all 5 worksheet rows; "
        f"got {len(merged)}: {[ln.bbox for ln in merged]}"
    )


def test_merge_text_lines_single_col_wrap_stays_merged_when_tight_leading() -> None:
    """Single-column wrap continuation: two visual lines in the same
    column with tight leading (gap << line height) should stay
    merged as one logical row, not split by the single-col guard.

    Models opendataloader-bench doc 119's body wrap: a row label
    that doesn't fit in one visual line and wraps to a second line
    (e.g., ``# chromosomes in parent`` / ``cells``). Without the
    gap-aware guard, the whole group would un-merge to two rows,
    incorrectly treating the wrap as a separate row."""
    # Two tightly-leaded lines, both col 0: height 10, gap 2
    # → ratio 0.2 < 0.5 → keep merged.
    line_a = _mktoken(10, 0, 50, 10)
    line_b = _mktoken(10, 12, 30, 22)  # gap = 12 - 10 = 2px
    text_lines = [_mkline([line_a]), _mkline([line_b])]
    chars = [line_a, line_b]
    col_seps = [0.0, 100.0, 200.0]

    merged = merge_text_lines_by_stream_order(
        text_lines, chars, col_separators=col_seps, table_offset=(0.0, 0.0)
    )
    assert len(merged) == 1, (
        f"tight-leading single-col wrap must stay merged; got {len(merged)} rows"
    )


def test_merge_text_lines_single_col_unmerge_preserves_wrap_with_values() -> None:
    """Genuine multi-line wrap that ends with values in other
    columns — e.g., an S-1 selling-stockholder row where the trust
    name wraps over N visual lines and the dollar values appear on
    the LAST wrap line. The union spans col 0 (multi-line wrap
    continuation) plus cols 1+ (single-line values on the last
    line). Single-column un-merge does NOT fire because the union
    has content in 2+ columns. Output: one merged row.

    Models opendataloader-bench's dense financial tables (S-1,
    10-K, 10-Q, 20-F) where the wrap-into-values pattern is the
    norm."""
    # 4 wrap-only lines (col 0 only) + 1 line with col 0 wrap + values.
    line_chars: list[list[TextToken]] = []
    for i in range(4):
        # Each wrap line has 1-2 chars in col 0 only.
        line_chars.append([_mktoken(10 + i, 12 * i, 50 + i, 12 * i + 10, text=f"w{i}")])
    # Final line: col 0 wrap continuation + values in cols 1, 2.
    last_col0 = _mktoken(10, 48, 50, 58, text="end")
    val1 = _mktoken(110, 48, 140, 58, text="100")
    val2 = _mktoken(210, 48, 240, 58, text="200")
    line_chars.append([last_col0, val1, val2])

    text_lines = [_mkline(toks) for toks in line_chars]
    # Stream order: col 0 across all wraps (one Tj run), then values.
    chars = [toks[0] for toks in line_chars] + [val1, val2]
    col_seps = [0.0, 100.0, 200.0, 300.0]

    merged = merge_text_lines_by_stream_order(
        text_lines, chars, col_separators=col_seps, table_offset=(0.0, 0.0)
    )
    assert len(merged) == 1, (
        f"wrap-with-values must merge to a single row (multi-col "
        f"union triggers the keep-merged path); got {len(merged)}"
    )


def _mktoken_font(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    weight: int | None = None,
    name: str | None = None,
    text: str = "x",
) -> TextToken:
    return TextToken(
        bbox=BBoxPx((x0, y0, x1, y1)),
        text=text,
        font_weight=weight,
        font_name=name,
    )


def test_merge_text_lines_rejects_section_header_via_font_signal() -> None:
    """Issue #6: a col-0-only line above a multi-col line has the same
    structural signature as a legitimate wrap-into-values, but in
    financial filings the section header is bold while the data row
    is regular weight. The font-typography rejection rule distinguishes
    them: same col-set asymmetry, distinct fonts → reject merge.

    Models Form 11-K p4 — ``Assets`` (Arial-BoldMT, weight 380) above
    ``Plan cash held by Microsoft Corporation $...`` (ArialMT, weight
    225)."""
    # L0: 'Assets' in col 0, bold.
    bold_a = _mktoken_font(10, 0, 50, 10, weight=700, name="Arial-Bold")
    # L1: data row spanning all three cols, regular weight.
    reg_label = _mktoken_font(10, 12, 50, 22, weight=400, name="Arial")
    reg_val1 = _mktoken_font(110, 12, 140, 22, weight=400, name="Arial")
    reg_val2 = _mktoken_font(210, 12, 240, 22, weight=400, name="Arial")
    text_lines = [_mkline([bold_a]), _mkline([reg_label, reg_val1, reg_val2])]
    # Row-major stream order — same per-col contiguity as a legit wrap.
    chars = [bold_a, reg_label, reg_val1, reg_val2]
    col_seps = [0.0, 100.0, 200.0, 300.0]

    merged = merge_text_lines_by_stream_order(
        text_lines, chars, col_separators=col_seps, table_offset=(0.0, 0.0)
    )
    assert len(merged) == 2, (
        f"section header above data row must stay separate when fonts differ; got {len(merged)}"
    )


def test_merge_text_lines_allows_wrap_into_values_with_matching_font() -> None:
    """Same col-set asymmetry as the section-header case (col-0 ⊊
    cols 0+1+2) but tokens carry the SAME font weight/name throughout.
    The rejection rule must NOT fire — this is a legitimate
    label-wrap-into-values pattern (long row label wrapping over
    multiple lines ending in dollar values on the last line).

    Companion to ``test_merge_text_lines_single_col_unmerge_preserves_wrap_with_values``
    but with explicit font info to exercise the same-font code path."""
    # 4 col-0-only wrap continuations + 1 line with col-0 wrap + values,
    # all in regular Arial.
    wraps = [_mktoken_font(10, 12 * i, 50, 12 * i + 10, weight=400, name="Arial") for i in range(4)]
    last_col0 = _mktoken_font(10, 48, 50, 58, weight=400, name="Arial")
    val1 = _mktoken_font(110, 48, 140, 58, weight=400, name="Arial")
    val2 = _mktoken_font(210, 48, 240, 58, weight=400, name="Arial")
    text_lines = [_mkline([w]) for w in wraps] + [_mkline([last_col0, val1, val2])]
    chars = [*wraps, last_col0, val1, val2]
    col_seps = [0.0, 100.0, 200.0, 300.0]

    merged = merge_text_lines_by_stream_order(
        text_lines, chars, col_separators=col_seps, table_offset=(0.0, 0.0)
    )
    assert len(merged) == 1, (
        f"wrap-into-values with matching fonts must merge to one row; got {len(merged)}"
    )


def test_build_grid_unmerged_input_one_row_per_text_line() -> None:
    """``build_grid`` no longer merges internally — merging is the
    caller's responsibility. When given unmerged text-lines, each
    becomes its own row."""
    # 2 visual lines, single column.
    text_lines = [
        _mkline([_mktoken(10, 0, 50, 10)]),
        _mkline([_mktoken(10, 12, 50, 22)]),
    ]
    result = TableStructureResult(detections=(), image_width=200, image_height=40)
    grid = build_grid(
        result,
        text_lines,
        layout_table_bbox=BBoxPx((0.0, 0.0, 200.0, 40.0)),
    )
    assert grid.n_rows == 2


def _row_det(y0: float, y1: float, *, confidence: float = 0.9) -> TableDetection:
    return TableDetection(
        label=TableLabel.TABLE_ROW,
        bbox=BBoxPx((0.0, y0, 200.0, y1)),
        confidence=confidence,
    )


def test_rescue_splits_at_tatr_boundary_inside_merged_line() -> None:
    """A merged_line whose y-extent spans two TATR rows is split at
    the boundary between them. The chars are partitioned per band."""
    # 4 chars: 2 above the boundary, 2 below.
    tokens = [
        _mktoken(10, 5, 30, 15),
        _mktoken(50, 5, 70, 15),
        _mktoken(10, 105, 30, 115),
        _mktoken(50, 105, 70, 115),
    ]
    merged_line = TextLine(
        bbox=BBoxPx((0.0, 0.0, 200.0, 120.0)),
        chars=tuple(t.bbox for t in tokens),
        tokens=tuple(tokens),
    )
    # Two near-contiguous TATR rows, boundary at y=50.
    tatr_rows = [_row_det(0.0, 50.0), _row_det(50.0, 120.0)]
    # A text-line gap is required to validate the boundary: text-lines
    # don't overlap y=50. Provide two text-lines bracketing the gap.
    text_lines = [
        _mkline([_mktoken(10, 5, 70, 15)]),
        _mkline([_mktoken(10, 105, 70, 115)]),
    ]
    out = rescue_undersegmented_merged_lines([merged_line], text_lines, tatr_rows)
    assert len(out) == 2
    assert len(out[0].chars) == 2
    assert len(out[1].chars) == 2
    for ln in out:
        assert len(ln.chars) == len(ln.tokens)


def test_rescue_skips_when_tatr_rows_overlap_heavily() -> None:
    """TATR rows that overlap by > 5% of the previous row's height
    signal model uncertainty at the boundary — rescue should not
    fire to avoid injecting a spurious row separator."""
    tokens = [_mktoken(10, 5, 30, 15), _mktoken(10, 105, 30, 115)]
    merged_line = TextLine(
        bbox=BBoxPx((0.0, 0.0, 200.0, 120.0)),
        chars=tuple(t.bbox for t in tokens),
        tokens=tuple(tokens),
    )
    # TATR rows overlap by 30% — model uncertain about boundary.
    tatr_rows = [_row_det(0.0, 70.0), _row_det(50.0, 120.0)]
    text_lines = [
        _mkline([_mktoken(10, 5, 30, 15)]),
        _mkline([_mktoken(10, 105, 30, 115)]),
    ]
    out = rescue_undersegmented_merged_lines([merged_line], text_lines, tatr_rows)
    assert len(out) == 1
    assert out[0] is merged_line


def test_rescue_skips_when_boundary_cuts_through_a_text_line() -> None:
    """A TATR boundary that lies within a text-line's y-range is
    rejected — splitting there would produce a mid-word break."""
    tokens = [
        _mktoken(10, 5, 30, 15),
        _mktoken(10, 45, 30, 55),  # text-line spans y=45-55
    ]
    merged_line = TextLine(
        bbox=BBoxPx((0.0, 0.0, 200.0, 60.0)),
        chars=tuple(t.bbox for t in tokens),
        tokens=tuple(tokens),
    )
    # Near-contiguous TATR rows with boundary at y=50 (inside the
    # second text-line's y-range).
    tatr_rows = [_row_det(0.0, 50.0), _row_det(50.0, 60.0)]
    text_lines = [
        _mkline([_mktoken(10, 5, 30, 15)]),
        _mkline([_mktoken(10, 45, 30, 55)]),  # ← contains y=50
    ]
    out = rescue_undersegmented_merged_lines([merged_line], text_lines, tatr_rows)
    assert len(out) == 1
    assert out[0] is merged_line


def test_rescue_no_op_when_no_tatr_rows() -> None:
    tokens = [_mktoken(10, 5, 30, 15)]
    merged_line = TextLine(
        bbox=BBoxPx((0.0, 0.0, 200.0, 20.0)),
        chars=tuple(t.bbox for t in tokens),
        tokens=tuple(tokens),
    )
    out = rescue_undersegmented_merged_lines(
        [merged_line], [_mkline([_mktoken(10, 5, 30, 15)])], []
    )
    assert out == [merged_line]


def test_rescue_skips_boundary_in_edge_buffer() -> None:
    """A TATR boundary that lies within the 20%-from-edge buffer of
    a merged_line is rejected. The buffer rejects boundaries that
    arise from slight TATR/merged-line y-offset — splitting there
    would carve off a tiny leakage as its own "row"."""
    tokens = [_mktoken(10, 5, 30, 100)]
    merged_line = TextLine(
        bbox=BBoxPx((0.0, 0.0, 200.0, 100.0)),
        chars=tuple(t.bbox for t in tokens),
        tokens=tuple(tokens),
    )
    # Boundary at y=15 — in the top 20% of the merged_line (0-20).
    tatr_rows = [_row_det(0.0, 15.0), _row_det(15.0, 100.0)]
    text_lines = [_mkline([_mktoken(10, 5, 30, 100)])]
    out = rescue_undersegmented_merged_lines([merged_line], text_lines, tatr_rows)
    assert len(out) == 1
    assert out[0] is merged_line


def test_merge_by_tatr_rows_subgroups_by_font_within_one_band() -> None:
    """The "mild-over-segment guard" in AssemblyStage runs the stream-
    order output through ``merge_text_lines_by_tatr_rows`` when
    there are at least two high-confidence rows, fewer than merged lines,
    and ``len(merged_lines) <= n_high + 2``. TATR's row bands
    sometimes envelop two visually-distinct rows (a section banner
    and the data row directly below it) when the banner is short and
    leaves the band's lower half empty. Naive re-bucketing would
    re-fuse the section banner with its data row — recreating the
    same issue-#6 bug the stream-order font guard rejects.
    Typography-aware sub-grouping must split the band's text-lines
    by dominant font signature.

    Models Form 11-K p4: TATR row 1 covers y=[32..63] but only
    ``Assets`` (bold) at y~32-45 sits in it; the regular-weight
    ``Plan cash...`` line at y~50-68 has its centroid (59.7) inside
    row 1's band even though it's a structurally separate row.
    Both must remain separate output lines."""
    bold_line = _mkline([_mktoken_font(10, 5, 50, 15, weight=700, name="Arial-Bold")])
    reg_line = _mkline([_mktoken_font(10, 18, 80, 28, weight=400, name="Arial")])
    # One TATR row band swallows both lines' y-centroids (10 and 23).
    tatr_rows = [_row_det(0.0, 30.0)]

    merged = merge_text_lines_by_tatr_rows([bold_line, reg_line], tatr_rows)
    assert len(merged) == 2, (
        f"typographically-distinct lines must stay separate even when "
        f"TATR groups them; got {len(merged)}"
    )


def test_merge_by_tatr_rows_merges_same_font_within_one_band() -> None:
    """Companion to the sub-grouping test: when text-lines inside a
    TATR row band share the same font (or have no font info — OCR
    path), they merge into one row as before. Guards against an
    overzealous sub-grouping rule that would break the existing
    OCR-path and same-font wrap-merge contracts."""
    a = _mkline([_mktoken_font(10, 5, 50, 15, weight=400, name="Arial")])
    b = _mkline([_mktoken_font(60, 5, 90, 15, weight=400, name="Arial")])
    tatr_rows = [_row_det(0.0, 30.0)]

    merged = merge_text_lines_by_tatr_rows([a, b], tatr_rows)
    assert len(merged) == 1, f"same-font lines in one TATR band must merge; got {len(merged)}"


def _grid(
    n_rows: int,
    n_cols: int,
    row_separators: tuple[float, ...],
    col_separators: tuple[float, ...],
    cells: tuple,
) -> TableGrid:
    return TableGrid(
        n_rows=n_rows,
        n_cols=n_cols,
        row_separators=row_separators,
        col_separators=col_separators,
        cells=cells,
        table_bbox=BBoxPx((0.0, row_separators[0], col_separators[-1], row_separators[-1])),
        image_width=int(col_separators[-1]),
        image_height=int(row_separators[-1] - row_separators[0]),
    )


def _row1_cell(r: int, c: int, x0: float, y0: float, x1: float, y1: float):
    from chowder.pdf.types import TableCell

    return TableCell(
        row_start=r,
        row_end=r + 1,
        col_start=c,
        col_end=c + 1,
        bbox=BBoxPx((x0, y0, x1, y1)),
    )


def test_absorb_marker_only_rows_merges_thin_footnote_row_into_row_above() -> None:
    """Form 10-Q Balance Sheet pattern: a thin row (height much
    smaller than median) containing only short col-0 text (a
    footnote marker like ``(1)``) gets absorbed into the row above
    via text concatenation; the marker row's cell is cleared so the
    fully-empty-row guard in the native pipe-table renderer skips it."""
    # 3 rows: normal (h=20), thin marker (h=8), normal (h=20). Median = 20.
    # Marker row threshold = 0.5 × 20 = 10. Thin row at 8 < 10 → absorb.
    cells = (
        _row1_cell(0, 0, 0, 0, 100, 20),
        _row1_cell(0, 1, 100, 0, 200, 20),
        _row1_cell(1, 0, 0, 20, 100, 28),
        _row1_cell(1, 1, 100, 20, 200, 28),
        _row1_cell(2, 0, 0, 28, 100, 48),
        _row1_cell(2, 1, 100, 28, 200, 48),
    )
    grid = _grid(
        n_rows=3,
        n_cols=2,
        row_separators=(0.0, 20.0, 28.0, 48.0),
        col_separators=(0.0, 100.0, 200.0),
        cells=cells,
    )
    cell_text = {
        (0, 0): "Intangible assets, net",
        (0, 1): "21,315",
        (1, 0): "(1)",
        (1, 1): "",
        (2, 0): "Loan collateral in process of foreclosure",
        (2, 1): "16,803",
    }
    out = absorb_marker_only_rows(grid, cell_text)
    assert out[(0, 0)] == "Intangible assets, net (1)", (
        f"thin marker row absorbed into row above; got {out[(0, 0)]!r}"
    )
    assert out[(1, 0)] == "", "absorbed marker cell cleared"
    assert out[(2, 0)] == "Loan collateral in process of foreclosure", (
        "row below the marker is untouched"
    )


def test_absorb_marker_only_rows_skips_thin_row_with_long_text() -> None:
    """A row that's thin but contains LONG col-0 text isn't a
    footnote marker (could be a wrapped real label). The length cap
    keeps absorbtion scoped to marker-shaped content."""
    cells = (
        _row1_cell(0, 0, 0, 0, 100, 20),
        _row1_cell(0, 1, 100, 0, 200, 20),
        _row1_cell(1, 0, 0, 20, 100, 28),
        _row1_cell(1, 1, 100, 20, 200, 28),
    )
    grid = _grid(
        n_rows=2,
        n_cols=2,
        row_separators=(0.0, 20.0, 28.0),
        col_separators=(0.0, 100.0, 200.0),
        cells=cells,
    )
    cell_text = {
        (0, 0): "Row above",
        (0, 1): "100",
        (1, 0): "Long row label that wraps to multiple lines or something",
        (1, 1): "",
    }
    out = absorb_marker_only_rows(grid, cell_text)
    assert out[(1, 0)] == cell_text[(1, 0)], (
        "long col-0 text in thin row not absorbed (above marker length cap)"
    )


def test_absorb_marker_only_rows_skips_thin_row_with_other_col_content() -> None:
    """A thin row with content in cols other than col-0 isn't a
    footnote marker — it's a sparse data row. Don't absorb."""
    cells = (
        _row1_cell(0, 0, 0, 0, 100, 20),
        _row1_cell(0, 1, 100, 0, 200, 20),
        _row1_cell(1, 0, 0, 20, 100, 28),
        _row1_cell(1, 1, 100, 20, 200, 28),
    )
    grid = _grid(
        n_rows=2,
        n_cols=2,
        row_separators=(0.0, 20.0, 28.0),
        col_separators=(0.0, 100.0, 200.0),
        cells=cells,
    )
    cell_text = {
        (0, 0): "Row above",
        (0, 1): "100",
        (1, 0): "(1)",
        (1, 1): "*",
    }
    out = absorb_marker_only_rows(grid, cell_text)
    assert out[(1, 0)] == "(1)", "thin row with non-col-0 content preserved"
    assert out[(1, 1)] == "*"


def test_absorb_marker_only_rows_preserves_normal_height_rows() -> None:
    """A row at >= median height is a normal row even if it contains
    short col-0 text. Geometric guard (height) is the discriminator."""
    cells = (
        _row1_cell(0, 0, 0, 0, 100, 20),
        _row1_cell(0, 1, 100, 0, 200, 20),
        _row1_cell(1, 0, 0, 20, 100, 40),  # normal-height row
        _row1_cell(1, 1, 100, 20, 200, 40),
    )
    grid = _grid(
        n_rows=2,
        n_cols=2,
        row_separators=(0.0, 20.0, 40.0),
        col_separators=(0.0, 100.0, 200.0),
        cells=cells,
    )
    cell_text = {
        (0, 0): "Row above",
        (0, 1): "100",
        (1, 0): "(1)",  # short, looks marker-like
        (1, 1): "",
    }
    out = absorb_marker_only_rows(grid, cell_text)
    assert out[(1, 0)] == "(1)", (
        "normal-height row with short col-0 text NOT absorbed (height "
        "is the structural discriminator)"
    )


# Separator validation assumes glyph-sized boxes. OCR span boxes cross several
# columns and must bypass that default check; pin both behaviors.


def _col_det(x0: float, x1: float, *, confidence: float = 0.9) -> TableDetection:
    """Synthetic TATR TABLE_COLUMN detection spanning x∈[x0, x1]."""
    return TableDetection(
        label=TableLabel.TABLE_COLUMN,
        bbox=BBoxPx((x0, 0.0, x1, 100.0)),
        confidence=confidence,
    )


def _four_column_result() -> TableStructureResult:
    """4 TATR columns including a narrow pair: [0,50] | [60,110] | [120,250] | [260,400].
    Internal separators midpoint at ≈ {55, 115, 255}."""
    return TableStructureResult(
        detections=(
            _col_det(0, 50),
            _col_det(60, 110),
            _col_det(120, 250),
            _col_det(260, 400),
        ),
        image_width=400,
        image_height=100,
    )


def test_derive_column_separators_per_char_bboxes_preserve_all_seps() -> None:
    """When ``chars`` are per-glyph bboxes that don't cross any
    separator, validation correctly keeps all 3 internal separators.
    Pins the pdfium-path contract."""
    result = _four_column_result()
    # Tokens evenly spread inside each column, well clear of separators.
    line = _mkline(
        [
            _mktoken(5, 5, 15, 15, "a"),
            _mktoken(20, 5, 30, 15, "b"),
            _mktoken(35, 5, 45, 15, "c"),
            _mktoken(65, 5, 75, 15, "d"),
            _mktoken(80, 5, 90, 15, "e"),
            _mktoken(95, 5, 105, 15, "f"),
            _mktoken(125, 5, 145, 15, "g"),
            _mktoken(200, 5, 240, 15, "h"),
            _mktoken(265, 5, 320, 15, "i"),
            _mktoken(340, 5, 390, 15, "j"),
        ]
    )
    seps = derive_column_separators(result, [line], layout_table_bbox=BBoxPx((0, 0, 400, 100)))
    assert len(seps) == 5, f"per-char bboxes with clear gaps should keep all separators; got {seps}"


def test_derive_column_separators_span_granular_bbox_mis_rejects_seps() -> None:
    """A single span-granular bbox (banner row) trivially crosses every
    internal separator. With ``validate_columns=True`` (default), the
    crossing-vote drops all of them. This is the bug observed in the
    OCR-fallback path on finance_1.pdf (LOSS HISTORY). Pinning it as a
    test makes the failure mode visible if a future caller defaults to
    True with span-granular input."""
    result = _four_column_result()
    # One token whose bbox covers the entire row (mimics a TATR-detected
    # banner-row or an OCR-detected multi-word line). ``chars`` is the
    # single union bbox — span-granular, not per-glyph.
    line = _mkline([_mktoken(0, 5, 400, 15, "ENTER ALL CLAIMS")])
    seps = derive_column_separators(result, [line], layout_table_bbox=BBoxPx((0, 0, 400, 100)))
    assert len(seps) == 2, (
        f"span-granular bbox should expose the per-char-bbox contract "
        f"violation by collapsing to table edges only; got {seps}"
    )


def test_derive_column_separators_span_granular_validate_false_preserves_seps() -> None:
    """The fix: ``validate_columns=False`` skips the crossing-vote rule,
    so span-granular callers (the OCR-fallback path) preserve TATR's
    column structure. Regression for finance_1.pdf p1 t1 LOSS HISTORY
    (8 cols → 7 cols pre-fix, 8 cols post-fix)."""
    result = _four_column_result()
    line = _mkline([_mktoken(0, 5, 400, 15, "ENTER ALL CLAIMS")])
    seps = derive_column_separators(
        result,
        [line],
        layout_table_bbox=BBoxPx((0, 0, 400, 100)),
        validate_columns=False,
    )
    assert len(seps) == 5, (
        f"with validate_columns=False, all TATR-derived separators "
        f"survive on span-granular input; got {seps}"
    )


def _dot_leader_rows(sep_x: float = 110.0) -> list[TextLine]:
    """Build financial-statement rows with dot leaders between the label and
    right-aligned value. Dots span x=50..108 with six-pixel gaps; the
    separator argument does not alter this fixture’s geometry."""
    rows: list[TextLine] = []
    for r in range(4):
        y0, y1 = 5 + r * 20, 15 + r * 20
        toks = [
            _mktoken(10, y0, 20, y1, "D"),
            _mktoken(22, y0, 32, y1, "e"),
            _mktoken(34, y0, 44, y1, "p"),  # label ends at x=44
        ]
        # Leader dots occupy x=50..108, with six-pixel gaps.
        for dx in range(50, 112, 8):
            toks.append(_mktoken(dx, y0 + 6, dx + 2, y1, "."))
        toks += [
            _mktoken(125, y0, 140, y1, "1"),  # value starts at x=125
            _mktoken(142, y0, 160, y1, "2"),
        ]
        rows.append(_mkline(toks))
    return rows


def test_validate_column_separators_keeps_sep_split_only_by_dot_leader() -> None:
    """Dot leaders must be excluded when evaluating label/value separators.
    In this fixture, excluding the dots reveals the label-end to value-start
    gap (44→125). This models financial statements and dot-leader TOCs
    without requiring a dot to straddle the candidate separator."""
    col_seps = [0.0, 110.0, 250.0]
    kept = _validate_column_separators(col_seps, _dot_leader_rows())
    assert kept == [0.0, 110.0, 250.0], (
        f"dot-leader-only separator must survive the crossing vote; got {kept}"
    )


def test_validate_column_separators_still_drops_sep_crossed_by_real_text() -> None:
    """Guard: the dot-leader skip must NOT make the validator keep a
    separator that real (non-dot) glyphs genuinely span — a word
    straddling the candidate x should still vote crossing and drop it."""
    col_seps = [0.0, 110.0, 250.0]
    rows: list[TextLine] = []
    for r in range(4):
        y0, y1 = 5 + r * 20, 15 + r * 20
        # A single wide glyph spanning the separator on every row.
        rows.append(_mkline([_mktoken(80, y0, 160, y1, "W")]))
    kept = _validate_column_separators(col_seps, rows)
    assert kept == [0.0, 250.0], f"a separator crossed by real text must still drop; got {kept}"


# Intra-word column-split veto (defect b): a separator that lands mid-word on
# a wrapped header (Private Uti|lity) survives the gap-fraction TIE because a
# different wrap line votes "gap" at the real boundary. reject_intra_word_
# separators drops it (data tables only) without merging real narrow columns.


def _intra_word_split_rows() -> list[TextLine]:
    """Two header wrap-lines. Line A: one word's glyphs straddle sep=110 via a
    sub-3px inter-char gap (the ``Uti|lity`` cut). Line B: two words with a
    wide gap at the same x (the real boundary, e.g. ``Impact | Comment``)."""
    word_line = _mkline([_mktoken(90, 5, 109, 15, "i"), _mktoken(111, 5, 130, 15, "l")])
    boundary_line = _mkline(
        [_mktoken(10, 25, 50, 35, "Impact"), _mktoken(160, 25, 200, 35, "Comment")]
    )
    return [word_line, boundary_line]


def test_validate_column_separators_default_keeps_intra_word_tie() -> None:
    kept = _validate_column_separators([0.0, 110.0, 250.0], _intra_word_split_rows())
    assert kept == [0.0, 110.0, 250.0]


def test_validate_column_separators_rejects_intra_word_split() -> None:
    kept = _validate_column_separators(
        [0.0, 110.0, 250.0], _intra_word_split_rows(), reject_intra_word_separators=True
    )
    assert kept == [0.0, 250.0]


def test_validate_column_separators_veto_keeps_wide_gap_majority() -> None:
    # Guard: a genuine narrow column with a tight cross on ONE line but a
    # wide-gap MAJORITY (docs 64/170 case) is KEPT even with the veto on —
    # n_gap > n_crossing, so the tie-break never fires.
    # 1 tight intra-word cross:
    rows = [_mkline([_mktoken(90, 5, 109, 15, "i"), _mktoken(111, 5, 130, 15, "l")])]
    for r in range(3):  # 3 wide-gap votes
        y0 = 25 + r * 20
        rows.append(
            _mkline([_mktoken(10, y0, 50, y0 + 10, "a"), _mktoken(160, y0, 200, y0 + 10, "b")])
        )
    kept = _validate_column_separators([0.0, 110.0, 250.0], rows, reject_intra_word_separators=True)
    assert kept == [0.0, 110.0, 250.0]
