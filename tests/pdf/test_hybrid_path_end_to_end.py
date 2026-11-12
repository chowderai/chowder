"""Full HYBRID pipeline over real table and outlined-text PDF fixtures.

Verify nonempty structured tables, OCR rescue, lossless character counts and parent
identity. Scans share the HYBRID branch. Managed model cases require HF_TOKEN while
the release bucket is private; TATR resolves lazily on the first table.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder._native import run_pipeline
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.stages import (
    EMPTY_CHANNEL,
    ERROR_CHANNEL,
    FAST_CHANNEL,
    HYBRID_CHANNEL,
    AssemblyStage,
    BitmapRectsStage,
    DecomposeStage,
    EmptyPageStage,
    FastParseStage,
    LayoutStage,
    PageRouterStage,
    ReducerStage,
    RenderStage,
    TextExtractStage,
    TriageStage,
)
from chowder.pdf.types import ContentBlock, DocumentEnvelope, PageResult
from chowder.pipeline import ErrorEnvelope, IdentityStage, Pipeline, WorkUnit
from chowder.pipeline.pipeline import DagNode

from tests._pdf_corpus import corpus_pdf, requires_pdf_corpus

# HYBRID tests require HF_TOKEN for triage and TATR artifacts in the release bucket.
pytestmark = [
    pytest.mark.skipif(
        not os.environ.get("HF_TOKEN"),
        reason=(
            "HYBRID e2e needs private HF artifacts (triage CNN + TATR bundle); set HF_TOKEN to run."
        ),
    ),
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# Pages with no extractable characters; kept out of the text-bearing render goldens in DATA_DIR.
NO_TEXT_DIR = DATA_DIR / "no-text"
ATT_MDA = corpus_pdf("ATT-management-discussion-and-analysis-2020.pdf")
BCG = corpus_pdf("bcg_020a258b3fce_p0000.pdf")
FORM_10Q = corpus_pdf("Form 10-Q Medallion Financial Corp.pdf")
FORM_11K = corpus_pdf("Form 11-K for Microsoft Corp filed 20260324.pdf")
RECSYS = corpus_pdf("History of Recommendation Systems at Amazon.pdf")
KV_SUMMIT = corpus_pdf("KV-Summit-2025_Nail-Your-Raise.v2-1-1-1.pdf")
GUIDE_BI = corpus_pdf("Guide to BI in the Agentic Era.pdf")


def _build_hybrid_pipeline() -> Pipeline:
    """Exercise FAST and HYBRID page results through the document reducer.

    SCAN pages enter HYBRID; EMPTY pages use EmptyPageStage and also reach the reducer.
    This harness leaves ERROR items on a separate IdentityStage output.
    """
    return Pipeline.from_dag(
        {
            "decompose": DagNode(DecomposeStage()),
            "triage": DagNode(TriageStage(), after=("decompose",)),
            "router": DagNode(PageRouterStage(), after=("triage",)),
            "fast": DagNode(FastParseStage(), after=("router",), channel=FAST_CHANNEL),
            "render": DagNode(RenderStage(), after=("router",), channel=HYBRID_CHANNEL),
            "text_extract": DagNode(TextExtractStage(), after=("render",)),
            "bitmap_rects": DagNode(BitmapRectsStage(), after=("text_extract",)),
            "layout": DagNode(LayoutStage(), after=("bitmap_rects",)),
            "assembly": DagNode(AssemblyStage(), after=("layout",)),
            "reduce": DagNode(
                ReducerStage(),
                after=("assembly", "fast", "empty"),
            ),
            "empty": DagNode(EmptyPageStage(), after=("router",), channel=EMPTY_CHANNEL),
            "errors": DagNode(IdentityStage(), after=("router",), channel=ERROR_CHANNEL),
        }
    )


def _run(pdf_bytes: bytes, parent_id: str) -> list[object]:
    return list(
        run_pipeline(
            _build_hybrid_pipeline(), iter([WorkUnit(payload=pdf_bytes, parent_id=parent_id)])
        )
    )


def _extract_pages(pdf_path: Path, page_indices: list[int]) -> bytes:
    """Pull the given (0-indexed) pages out of a PDF as standalone
    multi-page bytes so the HYBRID e2e test can exercise the full
    DAG on a manageable subset. Reduces the model workload."""
    with pdfium_lock():
        src = pdfium.PdfDocument(str(pdf_path))
        try:
            dst = pdfium.PdfDocument.new()
            dst.import_pages(src, page_indices)
            buf = io.BytesIO()
            dst.save(buf)
            dst.close()
            return buf.getvalue()
        finally:
            src.close()


def _extract_single_page(pdf_path: Path, page_no_0idx: int) -> bytes:
    """Convenience wrapper around ``_extract_pages`` for the single-
    page tests."""
    return _extract_pages(pdf_path, [page_no_0idx])


def _envelopes(items: list[object]) -> list[WorkUnit[DocumentEnvelope]]:
    return [
        item
        for item in items
        if isinstance(item, WorkUnit) and isinstance(item.payload, DocumentEnvelope)
    ]


def _pages(items: list[object]) -> list[PageResult]:
    """Flatten all PageResults out of all DocumentEnvelopes in the
    output stream. Single-page test PDFs produce one envelope with
    one page; multi-page PDFs produce one envelope with N pages."""
    out: list[PageResult] = []
    for env_unit in _envelopes(items):
        out.extend(env_unit.payload.pages)
    return out


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
def test_form10q_table_page_emits_table_content_block() -> None:
    """Form 10-Q page 6 is a dense balance-sheet table. AssemblyStage
    should produce a ``PageResult`` with at least one
    ``ContentBlock(kind='table', source='table_grid')`` whose
    ``table`` field carries a non-empty cell grid."""
    one_page = _extract_single_page(FORM_10Q, page_no_0idx=5)
    out = _run(one_page, parent_id=f"{FORM_10Q.stem}-p6")
    pages = _pages(out)
    assert pages, f"Expected ≥1 PageResult; got {[type(o).__name__ for o in out]}"

    page = pages[0]
    assert page.route == "HYBRID"
    assert page.content, "PageResult.content is empty — assembly produced no blocks"

    table_blocks = [b for b in page.content if b.kind == "table"]
    assert table_blocks, (
        f"Expected ≥1 table ContentBlock on Form 10-Q p6 (balance sheet). "
        f"Got kinds: {[b.kind for b in page.content]}"
    )

    tb = table_blocks[0]
    assert tb.source == "table_grid", (
        f"Table block source should be 'table_grid'; got {tb.source!r}"
    )
    # ``block.text`` is empty for tables — rendering is owned by
    # ``markdown_export``, which picks HTML or pipe-table from
    # ``block.table.grid`` based on ``table_format``. The structured
    # grid is what consumers actually read.
    assert tb.table is not None, "Table block missing structured TableContent"
    assert tb.table.grid.n_rows > 0 and tb.table.grid.n_cols > 0


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
def test_form10q_p5_footnote_5_recovered_as_layout_block() -> None:
    """Form 10-Q p5 has 6 footnotes. heron detects all 6 — including
    footnote (5) at ``conf=0.615 list_item bbox=(65.66, 1070.17,
    1059.06, 1087.39)``. Footnote (5)'s bbox touches footnote (4)'s
    bottom edge at y=1070.17 / y=1070.18 (0.01 px sub-pixel overlap
    from heron's float bbox regression).

    Pre-fix: strict any-intersection dedup treated this as overlap and
    dropped footnote (5). Its chars became orphan and clustered with
    footnote (4)'s trailing period into an L-shape paragraph whose
    bounding rect overlapped Block 7 — surfacing footnote (4)'s body
    text in both blocks (the original Issue #6 duplication).

    Post-fix: sub-pixel-tolerant intersection in native layout dedup
    with a 1 px tolerance keeps footnote (5) as a layout-detected
    text block. No char becomes orphan, no L-shape forms, no
    duplication."""
    one_page = _extract_single_page(FORM_10Q, page_no_0idx=4)
    out = _run(one_page, parent_id=f"{FORM_10Q.stem}-p5")
    pages = _pages(out)
    assert pages
    page = pages[0]

    # The footnote (5) block must be present as a LAYOUT-DETECTED text
    # block (i.e., confidence is not None). Identifying by content:
    # footnote (5) is the one about "short-term portion of lease
    # liabilities of $2.2 million".
    fn5_blocks = [
        b
        for b in page.content
        if b.kind == "text"
        and b.confidence is not None
        and "short-term portion of lease liabilities" in (b.text or "")
    ]
    assert len(fn5_blocks) == 1, (
        f"Expected exactly 1 layout-detected text block containing "
        f"footnote (5)'s body; got {len(fn5_blocks)}. This indicates "
        f"the sub-pixel-tolerant dedup regressed and footnote (5) "
        f"got dropped (falling back to orphan recovery)."
    )

    fn4_target = "Includes $28.0 million of borrowings through the Federal Reserve discount window"
    fn4_blocks = [b for b in page.content if fn4_target in (b.text or "")]
    assert len(fn4_blocks) == 1, (
        f"Footnote (4) body text appears in {len(fn4_blocks)} blocks; "
        f"expected 1. Sub-pixel dedup regression?"
    )


@requires_pdf_corpus("ATT-management-discussion-and-analysis-2020.pdf")
def test_att_p6_sparse_table_detected() -> None:
    """ATT p6 has two tables: COMMUNICATIONS SEGMENT (top, dense)
    and Selected Subscribers and Connections (bottom, 4 rows of
    subscriber counts with only outer horizontal rules — visually
    sparse). heron emits both at conf > 0.9, but the bottom region
    also attracts a cloud of low-confidence text/section_header
    fragment detections.

    Pins the layout dedup behavior: confidence-first ordering keeps
    the high-confidence TABLE detection over the overlapping
    low-confidence noise. The prior smallest-first ordering dropped
    the sparse TABLE because tiny low-conf detections were kept
    first and the larger TABLE intersected them — producing 4
    column-aligned but unrelated text blocks instead of one table.
    See ``tests/pdf/test_hybrid_path_end_to_end.py`` (issue #1)."""
    one_page = _extract_single_page(ATT_MDA, page_no_0idx=5)
    out = _run(one_page, parent_id=f"{ATT_MDA.stem}-p6")
    pages = _pages(out)
    assert pages
    page = pages[0]

    table_blocks = [b for b in page.content if b.kind == "table"]
    assert len(table_blocks) >= 2, (
        f"Expected ≥2 tables on ATT p6 (COMMUNICATIONS SEGMENT + "
        f"Selected Subscribers); got {len(table_blocks)}. "
        f"Kinds: {[b.kind for b in page.content]}"
    )

    # The sparse table lives in the lower half of the page
    # (y > 1050 px at 144 DPI on this page's 1188×1548 image).
    sparse_tables = [b for b in table_blocks if b.bbox_px is not None and b.bbox_px[1] > 1050]
    assert len(sparse_tables) == 1, (
        f"Expected exactly one TABLE in the lower-page region; got {len(sparse_tables)}"
    )

    # Table text lives in structured cells; rendering reads them without populating block.text.
    table_content = sparse_tables[0].table
    assert table_content is not None, "Sparse table missing structured grid"
    body = " ".join(table_content.cell_text.values())
    # Row-label phrases that uniquely identify the Selected Subscribers
    # table content. If the table got fragmented back into column-texts,
    # these labels would still exist on the page but NOT inside a
    # kind='table' block.
    for phrase in (
        "Mobility subscribers",
        "Total domestic broadband connections",
        "Network access lines in service",
        "U-verse VoIP connections",
    ):
        assert phrase in body, (
            f"Sparse table missing expected row label {phrase!r}; "
            f"either TATR didn't cell-assign the row or the TABLE "
            f"region itself was lost. Table body: {body[:300]!r}..."
        )


@requires_pdf_corpus("ATT-management-discussion-and-analysis-2020.pdf")
def test_att_p10_column_continuation_keeps_right_column_geometry() -> None:
    """A paragraph wraps from the lower-left into the lower-right column on ATT page 10.

    Heron emits two correct visual regions. Paragraph-continuation rendering may remove the
    artificial blank line between their text, but the reducer must not absorb the right region into
    the left block: doing so drops its bbox and makes the page visualization/citation model claim
    that this text was never detected.
    """
    one_page = _extract_single_page(ATT_MDA, page_no_0idx=9)
    out = _run(one_page, parent_id=f"{ATT_MDA.stem}-p10")
    pages = _pages(out)
    assert len(pages) == 1

    matches = [block for block in pages[0].content if "with plans offering HBO Max" in block.text]
    assert len(matches) == 1
    right_column = matches[0]
    assert right_column.kind == "text"
    assert right_column.bbox[0] > 300.0
    assert "our subscribers." in right_column.text


@requires_pdf_corpus("bcg_020a258b3fce_p0000.pdf")
def test_bcg_outlined_logos_produce_ocr_sourced_block() -> None:
    """``bcg_*.pdf``'s logo regions render as vector paths, not text
    objects — text-extract returns nothing for them, so rule 2 fires
    and OCR rescues the text. AssemblyStage should produce at least
    one ``ContentBlock(source='ocr')`` for that page."""
    out = _run(BCG.read_bytes(), parent_id=BCG.stem)
    pages = _pages(out)
    assert pages

    for page in pages:
        ocr_blocks = [b for b in page.content if b.source == "ocr"]
        if ocr_blocks:
            assert any(b.text.strip() for b in ocr_blocks), (
                "Found OCR-sourced blocks but all are empty — RapidOCR returned no text "
                "for an outlined-logo region."
            )
            return
    pytest.fail(
        "No ContentBlock with source='ocr' produced for BCG outlined-logos page. "
        "Either rule 2 didn't fire or OCR returned nothing for the targeted regions."
    )


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
def test_page_result_lossless_invariant() -> None:
    """The page-wide invariant from ``page-assembly.md``:
    ``n_chars_in_page == n_chars_assigned + n_chars_unassigned``.
    This checks assignment bookkeeping, including count mismatches and
    double-counting; it does not prove that coordinates or final text are correct."""
    one_page = _extract_single_page(FORM_10Q, page_no_0idx=5)
    out = _run(one_page, parent_id=f"{FORM_10Q.stem}-p6-invariant")
    pages = _pages(out)
    assert pages

    p = pages[0]
    assert p.n_chars_in_page == p.n_chars_assigned + p.n_chars_unassigned, (
        f"Lossless invariant violated: n_chars_in_page={p.n_chars_in_page}, "
        f"n_chars_assigned={p.n_chars_assigned}, n_chars_unassigned={p.n_chars_unassigned}. "
        f"Sum={p.n_chars_assigned + p.n_chars_unassigned}."
    )
    # Form 10-Q p6 is dense text — sanity-check we actually saw a nontrivial number of chars.
    assert p.n_chars_in_page >= 500


@requires_pdf_corpus("Form 11-K for Microsoft Corp filed 20260324.pdf")
def test_form11k_p1_unknown_layout_label_does_not_double_count_chars() -> None:
    """Form 11-K p1 has a ``☐ TRANSITION REPORT…`` line that the
    heron model labels as ``checkbox_unselected`` (not in our
    text-ish kinds). The Unknown-layout-label dispatch branch
    releases those chars to the orphan pool — must clear the
    region's char list at the same time, otherwise the
    lossless-invariant accounting double-counts:
    ``n_claimed`` keeps the released chars AND
    ``n_orphan_in_lines`` re-counts them, producing a negative
    ``n_chars_unassigned``. Pre-fix this page reported
    ``n_chars_unassigned = -71``. Regression for that exact
    accounting bug — assert sum positivity and zero unassigned."""
    one_page = _extract_single_page(FORM_11K, page_no_0idx=0)
    out = _run(one_page, parent_id=f"{FORM_11K.stem}-p1-checkbox")
    pages = _pages(out)
    assert pages

    p = pages[0]
    # Guard the accounting invariants below from passing vacuously at zero chars: Form 11-K p1 is
    # text-rich, so a text-extraction regression that drops every char must FAIL, not satisfy 0>=0.
    assert p.n_chars_in_page > 0
    assert p.n_chars_unassigned >= 0, (
        f"Negative n_chars_unassigned={p.n_chars_unassigned} indicates "
        f"chars are double-counted across layout regions and orphan pool. "
        f"n_chars_in_page={p.n_chars_in_page}, "
        f"n_chars_assigned={p.n_chars_assigned}."
    )
    assert p.n_chars_assigned <= p.n_chars_in_page, (
        f"n_chars_assigned ({p.n_chars_assigned}) > n_chars_in_page "
        f"({p.n_chars_in_page}) — a char is claimed by multiple regions."
    )


@requires_pdf_corpus("bcg_020a258b3fce_p0000.pdf")
def test_envelope_carries_doc_id() -> None:
    """In this single-shard fixture, ``ReducerStage`` emits one document envelope
    keyed by the parent document unit ID, which also matches ``doc_id``."""
    out = _run(BCG.read_bytes(), parent_id=BCG.stem)
    envs = _envelopes(out)
    assert len(envs) == 1, f"Expected exactly one envelope per doc; got {len(envs)}"
    env = envs[0].payload
    assert envs[0].parent_id == env.doc_id


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
def test_page_result_blocks_have_dual_coord_bboxes() -> None:
    """Every (non-FAST) ``ContentBlock`` from AssemblyStage carries
    both ``bbox`` (BBoxPt, public-output coord) and ``bbox_px``
    (canonical assembly coord). Checks that the px↔pt conversion is
    actually populated, not None."""
    one_page = _extract_single_page(FORM_10Q, page_no_0idx=5)
    out = _run(one_page, parent_id=f"{FORM_10Q.stem}-p6-bboxes")
    pages = _pages(out)
    assert pages

    blocks: list[ContentBlock] = list(pages[0].content)
    assert blocks
    for b in blocks:
        assert b.bbox is not None, f"ContentBlock.bbox is None for kind={b.kind}"
        assert b.bbox_px is not None, f"ContentBlock.bbox_px is None for kind={b.kind}"


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
def test_multi_page_doc_emits_complete_envelope() -> None:
    """The three-page fixture yields one ``DocumentEnvelope`` with the expected
    page count, page types, ``incomplete=False`` and consistent character
    assignment accounting. Ordering is covered by reducer unit tests."""
    # Three pages from Form 10-Q. P6/p18 are dense table pages, p61
    # is a rate-sensitivity table — all HYBRID-routed by triage.
    page_indices = [5, 17, 60]
    multi_page_bytes = _extract_pages(FORM_10Q, page_indices)
    out = _run(multi_page_bytes, parent_id=f"{FORM_10Q.stem}-multi")

    envs = _envelopes(out)
    assert len(envs) == 1, f"Expected one envelope per doc; got {len(envs)}"
    env = envs[0].payload

    assert env.page_count == len(page_indices)
    assert len(env.pages) == len(page_indices)
    assert env.incomplete is False

    # Check page count here; reducer unit tests pin sequence ordering.
    assert all(isinstance(p, PageResult) for p in env.pages)

    total_in = sum(p.n_chars_in_page for p in env.pages)
    total_assigned = sum(p.n_chars_assigned for p in env.pages)
    total_unassigned = sum(p.n_chars_unassigned for p in env.pages)
    assert total_in == total_assigned + total_unassigned, (
        f"Doc-wide lossless invariant violated: "
        f"n_chars_in_page={total_in}, "
        f"assigned={total_assigned}, unassigned={total_unassigned}, "
        f"sum={total_assigned + total_unassigned}."
    )
    # Sanity: each Form 10-Q test page is dense; total chars should
    # be in the thousands.
    assert total_in >= 1000


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
def test_text_extract_blocks_have_non_empty_content() -> None:
    """A layout-claimed text-extract block with assigned characters must have
    nonempty text. Assembly passes claimed characters to ``region_texts``
    for character/line-scoped extraction. This guards against empty output
    despite successful character assignment."""
    one_page = _extract_single_page(FORM_10Q, page_no_0idx=5)
    out = _run(one_page, parent_id=f"{FORM_10Q.stem}-p6-tight-bbox")
    pages = _pages(out)
    assert pages

    text_extract_blocks = [
        b for b in pages[0].content if b.source == "text_extract" and b.kind != "table"
    ]
    assert text_extract_blocks, (
        "Expected at least one ContentBlock with source='text_extract' (non-table) on "
        "Form 10-Q p6. If this is empty, layout assigned no text-ish regions, which is "
        "a different (sensor-side) regression."
    )
    empty_blocks = [b for b in text_extract_blocks if not b.text.strip()]
    assert not empty_blocks, (
        f"{len(empty_blocks)} text-extract block(s) had empty text content despite "
        f"AssemblyStage claiming chars for them. Tight-bbox-of-claimed-chars query "
        f"may have failed to return text for: "
        f"{[(b.kind, b.bbox_px) for b in empty_blocks]}. "
        f"Investigate whether pdfium needs the 0.5px pad table-grid uses."
    )


@requires_pdf_corpus("History of Recommendation Systems at Amazon.pdf")
def test_recsys_page_has_no_unassigned_chars() -> None:
    """Recsys p1 exercises assignment and orphan recovery on a multi-column IEEE
    article. The test requires zero unassigned characters and assigned count
    equal to input count. These are bookkeeping guarantees; normalization can
    still omit characters from final block text."""
    one_page = _extract_single_page(RECSYS, page_no_0idx=0)
    out = _run(one_page, parent_id=f"{RECSYS.stem}-p1-orphan")
    pages = _pages(out)
    assert pages

    p = pages[0]
    # Guard against the lossless invariants below holding vacuously at zero chars: RECSYS p1 is a
    # rich multi-column page, so a regression that extracts no chars must FAIL (0==0 would pass).
    assert p.n_chars_in_page > 0
    assert p.n_chars_unassigned == 0, (
        f"Expected 0 unassigned chars after orphan-line recovery; got "
        f"{p.n_chars_unassigned}. Lossless invariant of the new "
        f"pdfium-substrate architecture violated."
    )
    assert p.n_chars_in_page == p.n_chars_assigned


def test_hybrid_pipeline_passes_upstream_errors_through() -> None:
    """A corrupt PDF produces an ErrorEnvelope from DecomposeStage;
    that envelope must reach the sink without crashing the HYBRID
    branch."""
    out = _run(b"NOT A PDF", parent_id="corrupt-doc")
    errors = [item for item in out if isinstance(item, ErrorEnvelope)]
    assert errors, "Expected at least one ErrorEnvelope for a corrupt input"


@requires_pdf_corpus("Guide to BI in the Agentic Era.pdf")
def test_image_table_in_pdfium_page_routes_through_ocr_fallback() -> None:
    """Guide to BI p10 has a 7-row × 3-col table rendered as an image
    embedded in the page (zero pdfium chars in the TABLE region).
    AssemblyStage's image-table OCR fallback should fire — pulling
    OCR spans, projecting them to TextTokens, using TATR rows for
    the merge signal — and emit a table ContentBlock with the right
    shape and ``source='ocr'``."""
    one_page = _extract_single_page(GUIDE_BI, page_no_0idx=9)
    out = _run(one_page, parent_id=f"{GUIDE_BI.stem}-p10-image-table")
    pages = _pages(out)
    assert pages, "no PageResult emitted"
    tables = [b for b in pages[0].content if b.kind == "table"]
    assert tables, "expected ≥1 table block from OCR fallback"
    tb = tables[0]
    assert tb.source == "ocr", f"image-table should produce source='ocr', got {tb.source!r}"
    assert tb.table is not None
    assert tb.table.grid.n_rows == 7 and tb.table.grid.n_cols == 3, (
        f"Guide to BI p10 should produce a 7×3 grid; got "
        f"{tb.table.grid.n_rows}×{tb.table.grid.n_cols}"
    )
    assert tb.table.n_chars_unassigned == 0


@requires_pdf_corpus("KV-Summit-2025_Nail-Your-Raise.v2-1-1-1.pdf")
def test_full_image_page_routes_scan_into_hybrid_ocr_fallback() -> None:
    """KV-Summit p174 is a slide-deck page rendered entirely as an
    image — TriageStage classifies it ``SCAN`` (zero pdfium content
    objects, image-area near 100%). PageRouter routes SCAN into the
    HYBRID branch (not a separate SCAN channel), so LayoutStage
    detects the TABLE region visually and the OCR fallback fires.
    Pre-collapse, this page was silently dropped via the SCAN
    IdentityStage placeholder."""
    one_page = _extract_single_page(KV_SUMMIT, page_no_0idx=173)
    out = _run(one_page, parent_id=f"{KV_SUMMIT.stem}-p174-scan-to-hybrid")
    pages = _pages(out)
    assert pages, "no PageResult emitted (was the page dropped?)"
    tables = [b for b in pages[0].content if b.kind == "table"]
    assert tables, "expected ≥1 table block from SCAN-into-HYBRID OCR fallback"
    tb = tables[0]
    assert tb.source == "ocr"
    assert tb.table is not None
    # Recover the full table when lower-confidence container bounds enclose a
    # higher-confidence cell detection; dropping the container truncates the table.
    assert tb.table.grid.n_rows == 5 and tb.table.grid.n_cols == 4, (
        f"KV-Summit p174 (Capital One/Nubank/Aven comparison) should "
        f"produce a 5×4 grid; got {tb.table.grid.n_rows}×{tb.table.grid.n_cols}"
    )
    assert tb.table.n_chars_unassigned == 0


@pytest.mark.parametrize("fixture", ["triage-outlined-text.pdf", "triage-scan-with-margins.pdf"])
def test_no_text_visible_content_is_recovered_by_production_pipeline(tmp_path, fixture):
    import chowder

    with chowder.Engine(cache_dir=str(tmp_path / "cache")) as engine:
        rows = (
            engine.sql(
                f"SELECT content, blocks, incomplete, metadata "
                f"FROM read_documents('{NO_TEXT_DIR / fixture}')"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert len(rows) == 1
    row = rows[0]
    assert row["incomplete"] is False
    assert row["metadata"]["error"] is None
    assert row["metadata"]["routing"] == "HYBRID"
    assert "HELLO CHOWDER" in row["content"].upper()
    assert "VISIBLE TEXT" in row["content"].upper()
    assert any(block["has_ocr"] and block["content"] for block in row["blocks"])
