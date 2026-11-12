"""Detect and demote running boilerplate (page headers / footers)
that appear on many pages of a multi-page document.

Heron's per-page layout classifier sometimes labels visually-styled
running boilerplate (a chapter title repeated at the top of each
page, a date stamp in the footer, ``Management's Discussion...
(continued)`` in a section header) as TEXT or SECTION_HEADER. From a
single-page view, this is correct — the text IS visually prominent.
From a document-level view the repetition is recognizable as
boilerplate, and rendering it inline produces dozens of duplicate
``##`` headings or repeated paragraphs that confuse downstream
readers.

Threshold names below refer to the authority in ``src/pdf/layout/boilerplate.rs``;
page-band geometry policy lives in ``src/pdf/layout/block_passes.rs``.

This module exposes a pure function,
``demote_repeated_boilerplate``, that runs after pages are
assembled in ``ReducerStage``. The detection:

  1. Normalize digit runs and compute a ``(normalized_text, position_band)`` signature per
     block whose y-centroid falls in the top or bottom band of its
     page.
  2. Count how many pages each signature appears on (one count per
     page, even if duplicated within a page).
  3. Signatures appearing on >= ``REPETITION_THRESHOLD`` fraction
     of pages (with absolute floor ``MIN_REPETITION_COUNT``) are
     boilerplate.
  4. Demote boilerplate blocks to ``page_header`` (top band) or
     ``page_footer`` (bottom band) AND mark them
     ``repeated_boilerplate=True``. This is a PROVENANCE signal, not a
     suppression switch: ``markdown_export`` renders these blocks
     faithfully (the page-grain output keeps the running header on every
     page — useful per-page context for RAG), and consumers that want the
     recurring furniture removed filter on the flag themselves. The flag
     distinguishes cross-page *recurring* furniture from single-occurrence
     title-page metadata (effective dates, document codes) that heron also
     labels page_header from position alone but is real content the bench GT
     keeps — so a downstream dedup can strip the former
     without touching the latter.

Documents with fewer than ``MIN_PAGES`` pages are returned unchanged.
Both parse routes populate ``page_height_px`` (HYBRID from the raster,
FAST from CropBox × scale — one ruler), so the position band is always
computed against the TRUE page height; a defensive ``page_height_px <= 0``
yields no band (never counted, never demoted).

Only running-TEXT kinds are ever demoted (``DEMOTABLE_KINDS``): the
COUNT deliberately includes every kind (heron labels the same running
header inconsistently across pages, and the threshold should trip on the
full evidence), but a ``title`` — e.g. a cover page whose main title is
reused as the running header — keeps its kind, its ``# `` rendering, and
stays unflagged: the first-occurrence-content-vs-furniture distinction
the ``repeated_boilerplate`` flag exists to preserve.

Position band is the structural discriminator that prevents real
content from being demoted when it accidentally repeats: a sentence
quoted in two separate paragraphs in the middle of the page won't
match a top/bottom-band signature. The band rule requires top/bottom recurrence. A second,
exact-text rule recognizes
high-repetition phrases with at least ``HIGH_REPETITION_MIN_WORDS`` words and
positions near their median relative y, even outside those bands.

**Rejected arbitrary varying-text rule.** A previous iteration added a "varying
text in consistent (band, x_bucket)" pass to catch page numbers
("1", "2", "3", ...) that don't share an exact-text signature. The
varying-text rule structurally conflated page numbers with real
section headings (e.g., Form 11-K's ``NOTE 1`` / ``NOTE 2`` /
``NOTES TO FINANCIAL STATEMENTS`` all fit "top band, center,
varying text") and stripped real headings as a regression. The
underlying signal — "varying short text in consistent position"
— is genuinely ambiguous between page-metadata and per-section
content, so no threshold tuning resolves it cleanly. Page numbers
in output are acceptable noise; missing section headings are not."""

from __future__ import annotations

from chowder._native import merge_page_band_rows as _native_merge_band
from chowder._native import split_multi_line_page_band_blocks as _native_split_band
from chowder.pdf.types import ContentBlock, DocumentEnvelope

# Cheap small-document bypass; matches the native minimum without flattening pages.
MIN_PAGES = 3


def _block_y_center(block: ContentBlock) -> float:
    """Centroid y of the block's bbox in render-pixel coords."""
    return (block.bbox_px[1] + block.bbox_px[3]) / 2.0


def split_multi_line_page_band_blocks(
    blocks: list[ContentBlock],
) -> list[ContentBlock]:
    """Split ``page_header`` / ``page_footer`` blocks whose text spans
    multiple visual lines into one block per line.

    Heron occasionally over-merges a column of metadata cells into
    one region (e.g., the ECHA ICT-Governance cover stacks
    ``Document code:`` / ``Security level:`` / ``Effective date:``
    in the left column; heron emits ``Document code:`` on its own
    but fuses the bottom two labels into a single block while the
    matching right-column values stay one-per-row). Running this
    split before ``merge_page_band_rows`` restores per-row label
    cells so each label pairs with its same-row value.

    Line breaks are taken from pdfium's logical-line splits already
    embedded in the block text. The original block's bbox is sliced
    uniformly across the lines — assumes constant line leading,
    which holds for the cell-stack pattern we're targeting.

    Pure function. Returns a new list; the input is not mutated."""
    return _native_split_band(blocks)


def merge_page_band_rows(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Group ``page_header`` / ``page_footer`` blocks at the same
    visual row into a single block per row.

    PDFs commonly use 2-column key:value layouts at the top or
    bottom of a page (``Document code: PRO-0027.06`` /
    ``Security level: Internal`` / ``Effective date: 15/01/2019``).
    Heron detects each cell as its own ``page_header`` block. The
    XY-Cut reading-order algorithm then processes the column-pair
    column-by-column (all labels first, then all values), losing
    the row pairing in the rendered markdown.

    Grouping by y-band (within ``PAGE_BAND_ROW_Y_TOLERANCE_PT``)
    before reading-order keeps each row visually together: each
    row becomes one block whose text is its left-to-right
    concatenation. XY-Cut then sees one block per row and the
    row order is preserved.

    Scoped to ``page_header`` / ``page_footer`` (the kinds heron
    has already identified as belonging to the metadata band).
    Body content is unaffected — XY-Cut's column-first ordering
    is correct for real body columns.

    Pure function. Returns a new list; the input is not mutated.
    """
    return _native_merge_band(blocks)


def _native_demote(env: DocumentEnvelope) -> DocumentEnvelope:
    """Run the repetition detection in native Rust (``demote_boilerplate``) and rebuild the
    envelope. The Rust side owns the counting/threshold heuristic; the per-block re-kind + flag
    surgery stays here."""
    from chowder._native import demote_boilerplate

    flat: list[tuple[int, ContentBlock]] = [
        (pi, block) for pi, page in enumerate(env.pages) for block in page.content
    ]
    kinds = [b.kind for _, b in flat]
    texts = [b.text or "" for _, b in flat]
    y_centers = [_block_y_center(b) for _, b in flat]
    page_indices = [pi for pi, _ in flat]
    page_heights = [float(p.page_height_px) for p in env.pages]
    result = demote_boilerplate(kinds, texts, y_centers, page_indices, page_heights)
    if all(new_kind is None for new_kind in result):
        return env
    new_pages_content: list[list[ContentBlock]] = [[] for _ in env.pages]
    for (pi, block), new_kind in zip(flat, result, strict=True):
        if new_kind is not None:
            block = block.replace(kind=new_kind, repeated_boilerplate=True)
        new_pages_content[pi].append(block)
    new_pages = [
        page.replace(content=blocks)
        for page, blocks in zip(env.pages, new_pages_content, strict=True)
    ]
    return env.replace(pages=new_pages)


def demote_repeated_boilerplate(env: DocumentEnvelope) -> DocumentEnvelope:
    """Demote running boilerplate (text that repeats across many pages)
    to ``page_header`` / ``page_footer``.

    Two complementary rules fire:

    1. **Band-based** — digit-normalized text repeating on ≥ ``REPETITION_THRESHOLD``
       of pages **within the top or bottom band** (centroid y in
       first ``TOP_BAND_FRAC`` or last ``1 - BOTTOM_BAND_FRAC`` of
       the page). The position constraint is the structural
       discriminator that prevents demoting real body content that
       happens to repeat.

    2. **Band-agnostic high-repetition** — text repeating verbatim on
       ≥ ``HIGH_REPETITION_COUNT`` pages with ≥
       ``HIGH_REPETITION_MIN_WORDS`` words, with relative y close to the phrase's median position.
       Catches the SEC continuation-header pattern
       where ``Company Name … (Continued) (Unaudited)`` sits at the
       top of the *body* (just below the page-number / doc-title
       band) and so escapes rule 1's band gate. The combination of
       higher count threshold and word-count floor makes this rule
       more selective: at least seven words and repeated, position-consistent
       evidence are required by the native thresholds.

    Pure function. Returns a new envelope; the input is not mutated.
    Docs with fewer than ``MIN_PAGES`` pages pass through unchanged.
    """
    if len(env.pages) < MIN_PAGES:
        return env

    return _native_demote(env)
