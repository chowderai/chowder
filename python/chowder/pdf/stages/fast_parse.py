"""``FastParseStage`` — cheap per-page text extraction for FAST-routed pages.

Consumes pages that ``PageRouterStage`` tagged for the ``"fast"`` channel
(pages ``TriageStage`` classified as FAST — simple text, no tables /
figures / OCR needed) and produces a ``WorkUnit[PageResult]``.

**What this stage does:**

  1. Extract every char + bbox via pdfium (``extract_page_chars``).
  2. y-then-x geometric split into cells (``split_chars_into_cells``):
     row-bands first, columns within each band. Handles multi-column
     layouts and full-width cross-layout elements (titles, footers).
  3. Per cell: cluster chars into text lines by y-overlap, group lines
     into paragraphs by line-spacing.
  4. Build one ``ContentBlock(kind='text')`` per paragraph cluster
     with text via ``extract_region_text`` over the cluster's union
     bbox — pdfium handles intra-block reading-order.
  5. Reading-order via XY-Cut++ (``order_blocks``) — orders the
     resulting blocks left-column-first, right-column-second, with
     cross-layout elements (titles, footers) reinserted at the right
     y-positions.

No layout model, no OCR, no table inference. Same code path as the
``AssemblyStage`` orphan-recovery branch, just exercised on the full
char set instead of the residual after layout-region partitioning.
The segmentation predicate is implemented in ``src/pdf/layout/segmentation.rs``.

**What this stage does NOT do (deferred):**

  - Layout-model structural classification. Shared native normalization still performs
    font-based heading promotion on geometrically recovered text.
  - List-item detection. Bulleted/numbered lists collapse into the
    enclosing paragraph cluster.
  - Per-paragraph splits within a column when leading is small. The
    paragraph clusterer's threshold (1.5× median line height) keeps
    tightly-set paragraphs together. For section-level structure on
    complex layouts, route to HYBRID.
  - Table structure. Tables are extracted as plain text in row-major
    order from their bbox; cell structure is HYBRID's job.

**Error handling:** a page that fails to parse (malformed bytes, pdfium
internal error) wraps into an ``ErrorEnvelope`` with stage_name set. The
Stage does not silently emit empty PageResults.

Stateless after init.

See ``src/pdf/mod.rs`` for the Stage's role in the
overall pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

from chowder._native import (
    PageTextSession,
    build_orphan_text_block,
    build_rotated_text_blocks,
    cluster_lines_to_paragraphs,
    normalize_blocks,
    partition_rotated_chars,
    run_native_stage,
    split_chars_into_cells,
)
from chowder.pdf.text import detect_text_lines, extract_page_tokens, open_page_text
from chowder.pdf.types import BBoxPx, ContentBlock, Page, PageResult, TextLine
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit

FastParseInput = WorkUnit[Page] | ErrorEnvelope[Any]
FastParseOutput = WorkUnit[PageResult] | ErrorEnvelope[Any]


@dataclass(frozen=True, slots=True)
class FastParseConfig:
    """Runtime knobs for ``FastParseStage``.

    Defaults match the orphan-recovery path in ``AssemblyStage`` so the
    same y-then-x algorithm produces consistent output whether layout
    fired or not."""

    dpi: float = 144.0
    """Render DPI used for char bbox coords and px↔pt conversion. We
    don't actually rasterize the page — pdfium's textpage gives chars
    directly in pt, and we scale to px via this DPI for downstream
    consistency with HYBRID's render-pixel coord system."""

    y_gap_ratio: float = 1.0
    """Minimum y-gap as a *ratio* of larger char-height to split a
    band. With loose bboxes, char_h equals font size, so this is
    ``ratio × font_size`` — 1.0 catches section gaps ≥ one full font
    size of leading. Same ratio works for 11-pt body and 80-pt titles
    (adaptive by construction)."""

    x_gap_ratio: float = 0.5
    """Minimum x-gap as a *ratio* of larger char-height to split a
    band into columns.

    With loose bboxes, char width = advance width (not rendered glyph
    width), so consecutive chars in a word touch (gap ≈ 0); inter-word
    gaps shrink to the space character's advance (~0.25 × em); column
    gutters shrink by ~2 × side-bearing but typically remain ≥ 0.5 × em.
    Char_h under loose = font size = em. So threshold ``0.5 × em`` sits
    above worst-case word gap (~0.25-0.4 × em) and below realistic
    column gutter (≥ 0.5 × em).

    The tight-bbox-era ratios (0.67-1.0) were calibrated against
    rendered-ink width; under loose-bbox advance widths, those ratios
    are too high — they miss column gutters that have shrunk by
    side-bearings. 0.5 is the loose-bbox equivalent."""


class FastParseStage(Stage[FastParseInput, FastParseOutput]):
    """Extract text + reading-order ContentBlocks from FAST-classified pages.

    Accepts either a ``WorkUnit[Page]`` (primary input) or an
    ``ErrorEnvelope`` (from upstream). Envelopes pass through untouched
    so the reducer can assemble a partial DocumentEnvelope.
    """

    __native_stage__: ClassVar[str] = "fast_parse"
    """The stage runs in Rust (``src/pdf/parse/stages.rs``) — see ``EmptyPageStage`` for
    the seam."""

    def __init__(self, config: FastParseConfig | None = None) -> None:
        self._config = config or FastParseConfig()

    def run(self, stream: Iterable[FastParseInput]) -> Iterator[FastParseOutput]:
        """The FAST route's whole parse: page bytes to ``ContentBlock``s in reading order —
        implemented in ``src/pdf/parse/stages.rs`` (``_extract_content_blocks`` below is the
        extraction it calls)."""
        return iter(run_native_stage(self, stream))


class PageExtract(NamedTuple):
    """The FAST route's page blocks, geometry, and character accounting.

    The native stage reads these fields by name across the pyo3 boundary, so reordering fields does
    not silently relabel mutually compatible integer counters.
    """

    blocks: list[ContentBlock]
    page_w_px: int
    page_h_px: int
    n_chars_in_page: int
    n_chars_assigned: int
    n_chars_unassigned: int


def _extract_content_blocks(
    page: Page, config: FastParseConfig, *, session: PageTextSession | None = None
) -> PageExtract:
    """Extract the page's blocks, render-pixel geometry, and character tally.

    ``n_chars_in_page`` is FAST's extracted character population. A character is assigned once it
    clusters into a detected line or is peeled off into the rotated-text path;
    ``n_chars_unassigned`` is the arithmetic remainder. Counting ``TextLine.tokens`` is O(lines)
    and does not add another PDF walk or the bbox-containment scan used by HYBRID assembly.

    Empty block list for pages with no extractable text (blank pages, or
    pure-image pages that slipped past triage) — the geometry is still real."""
    # Use one native session for tokens, dimensions and region queries. Independently
    # truncating point-derived dimensions would give FAST and HYBRID different frames.
    ctx = open_page_text(page.pdf_bytes, config.dpi, session=session)
    try:
        chars, page_w_px, page_h_px = extract_page_tokens(
            page.pdf_bytes, config.dpi, session=ctx.session
        )
        # Count before the rotated peel: this is the complete geometry-bearing glyph population
        # shared with HYBRID. A sanitized undecodable glyph remains as an empty-text token, so its
        # bbox participates in segmentation and the lossless tally even though it cannot leak into
        # rendered output.
        n_chars_in_page = len(chars)
        if not chars:
            return PageExtract([], page_w_px, page_h_px, n_chars_in_page, 0, 0)

        page_bbox = BBoxPx((0.0, 0.0, page_w_px, page_h_px))

        # Peel rotated chars off before y-then-x splitting —
        # the y-cut shatters a vertical text run into one
        # phantom line per char. See ``build_rotated_text_blocks``
        # docstring + the same call site in ``AssemblyStage``
        # for the full rationale.
        chars, rotated_chars = partition_rotated_chars(chars)

        blocks: list[ContentBlock] = []
        blocks.extend(build_rotated_text_blocks(rotated_chars, ctx))
        all_lines: list[TextLine] = []
        for cell in split_chars_into_cells(
            chars,
            y_gap_ratio=config.y_gap_ratio,
            x_gap_ratio=config.x_gap_ratio,
        ):
            cell_lines = detect_text_lines(
                cell,
                table_offset=(0.0, 0.0),
                table_bbox=page_bbox,
            )
            all_lines.extend(cell_lines)
            for cluster in cluster_lines_to_paragraphs(cell_lines):
                block = build_orphan_text_block(cluster, ctx)
                if block is not None:
                    blocks.append(block)

        # Use the shared ordered normalization chain. hybrid=False omits Heron-specific
        # demotions while keeping common passes aligned with HYBRID.
        blocks = normalize_blocks(
            blocks,
            page_lines=all_lines,
            page_width_px=page_w_px,
            page_height_px=page_h_px,
            hybrid=False,
        )
        n_chars_assigned = sum(len(line.tokens) for line in all_lines) + len(rotated_chars)
        n_chars_unassigned = n_chars_in_page - n_chars_assigned
        return PageExtract(
            blocks,
            page_w_px,
            page_h_px,
            n_chars_in_page,
            n_chars_assigned,
            n_chars_unassigned,
        )
    finally:
        ctx.close()
