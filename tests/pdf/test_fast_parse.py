"""``FastParseStage`` unit tests.

Covers:
- Real-page extraction: produces ContentBlocks with non-empty text.
- Multi-column layout: chars from separate columns produce separate
  blocks (regression for the y-then-x segmentation pre-pass).
- Upstream ErrorEnvelope forwarded untouched.
- Bad-bytes input → own ErrorEnvelope with correct stage_name.
- Multi-page PDF rejected (contract: FastParseStage consumes single-page
  output from DecomposeStage).
- PageResult records worker_id and a non-zero elapsed_s.
- WorkUnit identity (parent_id / sequence / total_in_parent / unit_id)
  preserved — only payload changes from Page to PageResult.
"""

from __future__ import annotations

import io
from pathlib import Path

import chowder.pdf.stages.fast_parse as fast_parse_module
import pypdfium2 as pdfium
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.stages import FastParseStage
from chowder.pdf.stages.fast_parse import _extract_content_blocks
from chowder.pdf.types import ContentBlock, Page, PageResult
from chowder.pipeline import ErrorEnvelope, WorkUnit

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RECSYS = DATA_DIR / "synthetic-cropbox-7-pages.pdf"
DOCLAYNET = DATA_DIR / "synthetic-identifiers-one-page.pdf"
FORM_11K = DATA_DIR / "synthetic-text-10-pages.pdf"


def _page_bytes(path: Path, page_index: int) -> bytes:
    """Extract one page of ``path`` as standalone single-page PDF bytes."""
    src = pdfium.PdfDocument(str(path))
    try:
        new = pdfium.PdfDocument.new()
        try:
            new.import_pages(src, [page_index])
            buf = io.BytesIO()
            new.save(buf)
            return buf.getvalue()
        finally:
            new.close()
    finally:
        src.close()


def _page_unit(path: Path, page_index: int) -> WorkUnit[Page]:
    return WorkUnit(
        payload=Page(pdf_bytes=_page_bytes(path, page_index)),
        parent_id=path.stem,
        sequence=page_index,
        total_in_parent=1,
    )


def test_extract_content_blocks_returns_non_empty_on_text_page() -> None:
    from chowder.pdf.stages.fast_parse import FastParseConfig

    page = Page(pdf_bytes=_page_bytes(RECSYS, 0))
    blocks = _extract_content_blocks(page, FastParseConfig()).blocks

    assert blocks, "expected at least one ContentBlock on a text-heavy page"
    assert all(isinstance(b, ContentBlock) for b in blocks)
    # FAST now emits 'section_header' too via the font-statistics
    # heading classifier; either kind is valid on a text-heavy page.
    assert all(b.kind in ("text", "section_header") for b in blocks)
    assert all(b.text.strip() for b in blocks)
    assert all(b.bbox is not None for b in blocks)
    assert all(b.bbox_px is not None for b in blocks)


def test_extract_content_blocks_splits_multi_column_into_separate_blocks() -> None:
    """The recsys IEEE 2-col paper page should produce *multiple* blocks
    spanning different x-ranges — regression for the y-then-x x-cut step.

    Without column detection, body text from both columns at the same
    y would y-overlap-merge into one mega-block. With ``split_chars_into_cells``
    splitting at the column gutter first, blocks from different columns
    end up with distinct x-extents."""
    from chowder.pdf.stages.fast_parse import FastParseConfig

    page = Page(pdf_bytes=_page_bytes(RECSYS, 0))
    blocks = _extract_content_blocks(page, FastParseConfig()).blocks

    # Page is 2-column. We expect at least one block whose tight x-extent
    # is in the left half AND at least one in the right half.
    page_image_w = max(b.bbox_px[2] for b in blocks if b.bbox_px is not None)
    midpoint = page_image_w / 2.0

    has_left = any(b.bbox_px is not None and b.bbox_px[2] <= midpoint for b in blocks)
    has_right = any(b.bbox_px is not None and b.bbox_px[0] >= midpoint for b in blocks)
    assert has_left and has_right, (
        f"expected blocks on both sides of x={midpoint:.0f}; "
        f"got {[(int(b.bbox_px[0]), int(b.bbox_px[2])) for b in blocks if b.bbox_px is not None]}"
    )


def test_extract_content_blocks_keeps_underscored_identifiers_intact() -> None:
    """Regression for the underscore-shatter bug.

    Pdfium reports underscore glyphs with *tight* bboxes ~1 px tall,
    positioned below baseline. The per-char ``min(bottommost_h,
    char_h)`` rule in ``partition_by_y_gaps`` collapsed to ~1 px
    when an underscore arrived in a band of letters, splitting
    snake_case identifiers into one block per word piece.

    With the dual-storage TextToken (``bbox_loose`` populated by
    ``extract_page_chars``), ``partition_by_y_gaps`` reads loose
    bboxes for its threshold computation. Loose bboxes give every
    char on a line the same y-extent, so the underscore no longer
    forces a band split.

    The authored identifier fixture has a body paragraph with several
    underscored MySQL audit-log identifiers
    (``MYSQL_AUDIT_MESSAGE_USER`` etc.). Without the fix, the
    paragraph fragments into ~16 separate blocks.
    """
    from chowder.pdf.stages.fast_parse import FastParseConfig

    page = Page(pdf_bytes=_page_bytes(DOCLAYNET, 0))
    blocks = _extract_content_blocks(page, FastParseConfig()).blocks

    # Find the block containing the prose paragraph; it should be a
    # single block containing all four MYSQL_AUDIT_* identifiers
    # plus the surrounding prose, on consecutive lines.
    expected_substrings = (
        "audit_api_message_emit_udf",
        "MYSQL_AUDIT_MESSAGE_CLASS",
        "MYSQL_AUDIT_MESSAGE_USER",
        "MYSQL_AUDIT_MESSAGE_INTERNAL",
        "audit_log filtering rules",
    )
    matching = [b for b in blocks if all(sub in b.text for sub in expected_substrings)]
    assert len(matching) == 1, (
        f"expected exactly one block containing all underscored identifiers "
        f"in one paragraph; got {len(matching)} matching blocks. "
        f"Underscore-shatter regression — partition_by_y_gaps may have "
        f"swapped from c.bbox_loose back to c.bbox."
    )


def test_extract_content_blocks_rejects_multi_page_pdf() -> None:
    from chowder.pdf.stages.fast_parse import FastParseConfig

    whole_pdf_bytes = RECSYS.read_bytes()
    page_payload = Page(pdf_bytes=whole_pdf_bytes)
    # A multi-page input violates the stage contract and must raise a clear error;
    # DecomposeStage should have split it first.
    try:
        _extract_content_blocks(page_payload, FastParseConfig())
    except (ValueError, RuntimeError) as e:
        assert "single-page" in str(e).lower()
    else:
        raise AssertionError("expected an error for multi-page input")


def test_stage_emits_page_result_with_content() -> None:
    stage = FastParseStage()
    unit = _page_unit(RECSYS, 0)
    out = list(stage.run([unit]))

    assert len(out) == 1
    result_unit = out[0]
    assert isinstance(result_unit, WorkUnit)
    result = result_unit.payload
    assert isinstance(result, PageResult)
    assert result.content, "content should be non-empty on a text page"
    assert result.route == "FAST"
    assert result.worker_id.startswith("fast-")
    assert result.elapsed_s > 0.0


def test_stage_reports_fully_assigned_character_accounting_for_text_fixture() -> None:
    result = next(iter(FastParseStage().run([_page_unit(RECSYS, 0)]))).payload

    assert result.n_chars_in_page > 0, "a text-heavy FAST page must report a non-zero tally"
    assert result.n_chars_unassigned == 0
    assert result.n_chars_assigned == result.n_chars_in_page


def test_char_free_page_reports_a_closed_zero_tally() -> None:
    from chowder.pdf.stages.fast_parse import FastParseConfig

    with pdfium_lock():
        blank = pdfium.PdfDocument.new()
        try:
            blank.new_page(612.0, 792.0)
            buf = io.BytesIO()
            blank.save(buf)
        finally:
            blank.close()

    out = _extract_content_blocks(Page(pdf_bytes=buf.getvalue()), FastParseConfig())
    assert out.blocks == []
    assert (out.n_chars_in_page, out.n_chars_assigned, out.n_chars_unassigned) == (0, 0, 0)


def test_fast_uses_native_rounded_render_dimensions() -> None:
    """FAST must publish the same rounded frame that native rendering and HYBRID use.

    This page has fractional dimensions at 144 DPI: recomputing CropBox × scale and truncating
    produced 1189×1683, while pdfium's rendered frame is 1190×1684.
    """
    from chowder.pdf.stages.fast_parse import FastParseConfig

    out = _extract_content_blocks(Page(pdf_bytes=_page_bytes(FORM_11K, 0)), FastParseConfig())
    assert (out.page_w_px, out.page_h_px) == (1190, 1684)


def test_stage_preserves_workunit_identity() -> None:
    """Only the payload flips from Page → PageResult; all other
    WorkUnit fields must carry through so downstream Stages can still
    group by parent_id / sequence."""
    stage = FastParseStage()
    unit = _page_unit(RECSYS, 0)
    out = list(stage.run([unit]))
    routed = out[0]

    assert routed.parent_id == unit.parent_id
    assert routed.sequence == unit.sequence
    assert routed.total_in_parent == unit.total_in_parent
    assert routed.unit_id == unit.unit_id
    assert type(routed.payload).__name__ == "PageResult"


def test_stage_passes_upstream_envelope_through_untouched() -> None:
    stage = FastParseStage()
    upstream_env: ErrorEnvelope[WorkUnit[bytes]] = ErrorEnvelope(
        item=WorkUnit(payload=b"bogus", parent_id="bad"),
        exception=RuntimeError("upstream failed"),
        stage_name="DecomposeStage",
    )

    out = list(stage.run([upstream_env]))
    assert out == [upstream_env]


def test_stage_wraps_unparseable_bytes_in_envelope() -> None:
    stage = FastParseStage()
    bad_unit: WorkUnit[Page] = WorkUnit(
        payload=Page(pdf_bytes=b"not a PDF"),
        parent_id="doc",
        sequence=0,
        total_in_parent=1,
    )

    out = list(stage.run([bad_unit]))
    assert len(out) == 1
    env = out[0]
    assert isinstance(env, ErrorEnvelope)
    assert env.stage_name == "FastParseStage"
    assert env.item is bad_unit


def test_stage_isolates_a_malformed_python_result_and_continues(monkeypatch) -> None:
    original = fast_parse_module._extract_content_blocks
    calls = 0

    def malformed_once(page: Page, config: fast_parse_module.FastParseConfig) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ()
        return original(page, config)

    monkeypatch.setattr(fast_parse_module, "_extract_content_blocks", malformed_once)
    first = _page_unit(RECSYS, 0)
    second = _page_unit(RECSYS, 0)

    out = list(FastParseStage().run([first, second]))

    assert isinstance(out[0], ErrorEnvelope)
    assert out[0].item is first
    assert isinstance(out[1], WorkUnit)
    assert isinstance(out[1].payload, PageResult)


def test_fast_page_result_carries_real_page_geometry() -> None:
    """FAST computes real page geometry (CropBox × the DPI scale — the same frame HYBRID's
    raster dimensions anchor) and must ship it on the PageResult: document-level positional
    passes (boilerplate banding) run on the TRUE ruler on both routes, not a max-block-bottom
    estimate that diverges between FAST and HYBRID pages of one document."""
    from chowder.pdf.stages.fast_parse import FastParseConfig

    config = FastParseConfig()
    [result] = list(FastParseStage(config).run([_page_unit(RECSYS, 0)]))
    assert isinstance(result, WorkUnit)
    page = result.payload
    assert isinstance(page, PageResult)
    assert page.page_width_px > 0 and page.page_height_px > 0, (
        "FAST must populate the real render-pixel page dims"
    )
    assert page.render_dpi == config.dpi
    # The dims anchor the same coord frame as every block bbox_px.
    for block in page.content:
        assert block.bbox_px[2] <= page.page_width_px + 1
        assert block.bbox_px[3] <= page.page_height_px + 1
