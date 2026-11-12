"""``AssemblyStage`` — the per-page reducer that joins the four
sensors into a structured ``PageResult``.

Final stage of the HYBRID branch. Sits at the tail of the linear
sensor chain:

```
RenderStage → TextExtractStage → BitmapRectsStage → LayoutStage → AssemblyStage
                                                                       ↓
                                                                  PageResult
```

For each page WorkUnit (carrying ``LayoutResult`` as payload and the
sensor outputs on metadata), AssemblyStage runs the three spatial
joins from ``src/pdf/assembly/mod.rs`` and emits one
``WorkUnit[PageResult]`` per page. A 1→1 transform with retained model/runtime state, so pages flow
through
independently.

## Why inline OCR + Table instead of fan-out

The canonical parallel-OCR shape is a fan-out: a targeting/explode
stage (1→N OCR-target crops) → ``OCRStage`` → an N→1 page reducer.
That is correct for high-OCR workloads where each crop's OCR call
dominates wall time.

But an explode stage consumes the page-level ``WorkUnit`` and emits
only OCR-target children — the page-level sensor data (LayoutResult,
TextExtractResult, BitmapRects, page_image, page_pdf_bytes) is lost
downstream. So an AssemblyStage at the tail has nothing to assemble
against; it would need either a page-WorkUnit passthrough + a stateful
join by ``page_unit_id``, or a diamond DAG joining LayoutStage and the
OCR reducer — both requiring per-page buffering plus an "is OCR
expected for this page?" predicate to know when to flush layouts that
didn't trigger any OCR targets.

That bookkeeping is the wrong tax. AssemblyStage is instead a
1→1 transformer that owns an ``OCRStage`` and a ``TableStage`` and
invokes them inline per page. The DAG stays linear, AssemblyStage is
shardable, and pages still run in parallel under the native ``flume`` runtime. The OCR-targeting
policy is reused as pure functions (``compute_ocr_targets`` +
``all_look_like_scanned_overlay`` / ``overlay_is_ocr_readable``).

## Architecture: pdfium-text substrate, layout as semantic overlay

Pdfium-extracted text is the **substrate**: geometry-bearing chars are partitioned into layout
regions or an orphan pool. Layout regions are the
**semantic overlay** — they tell us which text gets the "title" /
"section_header" / "table" / "picture" role. OCR is the **fallback**
— it fires only when a layout region claims content but pdfium
has nothing in that region.

This inversion (vs. the earlier "layout drives extraction" model)
recovers text when the layout model misses a region. Text
the layout doesn't bound becomes ``ContentBlock(kind='text',
source='text_extract', confidence=None)`` — no layout-confirmed semantic role. Overlay rejection,
degenerate-region suppression
and lexical cleanup can deliberately remove output; partition accounting is a separate invariant.

## What AssemblyStage does, in order

1. Read sensor data from metadata: layout, text_extract (per-char
   ``TextToken``s already extracted upstream), bitmap_rects,
   page_image, page_pdf_bytes, render_dpi.
2. Prepare native text-page access and run OCR targeting/crops through the owned ``OCRStage``.
3. Partition text by char centroid into layout regions and an orphan pool in native assembly.
4. Dispatch regions to text/picture construction or inline TATR/grid/cell assignment. Unknown
   labels release their claimed chars to orphan recovery; OCR supplements uncovered content.
5. Cluster orphan chars into lines and paragraphs, and add uncovered bitmap picture blocks.
6. Normalize/filter blocks and order them through native XY-Cut++.
7. Report char-partition accounting independently of final block suppression, then emit
   ``WorkUnit[PageResult]``. Native ownership lives in ``src/pdf/assembly/blocks.rs`` and
   the shared layout helpers.

## Coord-system discipline

Coordinate-system contract (implemented in ``src/pdf/assembly/mod.rs``):
all joins happen in canonical assembly pixel coords (``BBoxPx``).
``ContentBlock.bbox_px`` carries the pixel-space bbox; ``bbox`` is
converted to ``BBoxPt`` via ``chowder.pdf.coords.px_to_pt`` for the
DPI-independent public output. Both are populated.

OCR spans come back in coords *of the input crop* (top-left origin
of that crop, not the page). AssemblyStage offsets by the target's
``bbox_px[:2]`` to map OCR spans back into page-pixel coords.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

from chowder._cancel import QueryCancelledError
from chowder._native import (
    build_blocks,
    has_minimum_readable_chars,
    table_content_from_ocr,
    table_content_from_text,
)
from chowder.pdf.coords import PageCoords, px_to_pt
from chowder.pdf.model_download import ModelArtifactError
from chowder.pdf.rendering import render_page_to_image
from chowder.pdf.stages.ocr import OCRStage
from chowder.pdf.stages.ocr_spans import (
    filter_ocr_spans_overlapping_chars,
    ocr_region_at_dpi,
    project_ocr_spans_to_page,
)
from chowder.pdf.stages.ocr_targeting import (
    all_look_like_scanned_overlay,
    compute_ocr_targets,
    overlay_is_ocr_readable,
)
from chowder.pdf.stages.table import TableStage
from chowder.pdf.text import (
    PageTextCtx,
    open_page_text,
    project_ocr_spans_to_tokens,
    readable_text_tokens,
)
from chowder.pdf.types import (
    BBoxPx,
    BitmapRects,
    ContentBlock,
    ContentSource,
    ImagePayload,
    LayoutDetection,
    LayoutResult,
    OCRResult,
    OCRTarget,
    PageResult,
    TableContent,
    TableStructureResult,
    TextExtractResult,
    TextToken,
)
from chowder.pipeline import ErrorEnvelope, WorkUnit
from chowder.pipeline.concurrent_map import ConcurrentMapStage, shared_worker_slots

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from chowder._progress import ProgressRouter, ProgressSink
    from chowder.model_runtime import OnnxRuntimeConfig
    from chowder.onnx.planning import OnnxFunctionPlan, OnnxLaunchPlan

AssemblyInput = WorkUnit[LayoutResult] | ErrorEnvelope[Any]
AssemblyOutput = WorkUnit[PageResult] | ErrorEnvelope[Any]


@dataclass(frozen=True, slots=True)
class AssemblyConfig:
    """Runtime knobs for ``AssemblyStage``.

    The OCR-targeting thresholds (``picture_min_area_px`` etc.) are
    passed straight to the pure ``compute_ocr_targets`` policy, so this
    config is the single home for the rule knobs.
    """

    concurrency: int | None = None
    """Pages assembled at once (the ``ConcurrentMapStage`` in-flight bound); ``None`` derives
    ``max(2, min(8, cpus // 2))`` from the logical CPU count. Assembly is the pipeline's one fat
    stage — OCR crops, TATR, region text queries and block building for a page all run inside it —
    and serially it was 157s of a 162s wall on a 552-page corpus while the CPU averaged 13% busy
    and the GPU 13%. Pages are independent (each holds its own page-text session; the model
    sessions serialize per session in Rust), so pages in flight overlap one page's native work with
    another's Python. The dispatcher emits completion order; the downstream reducer restores
    page order. Measured on a 16-thread Xeon E5-2620 v4 + RTX A6000 with the largest documents
    fed first: the corpus 69.6s at 4, 62.1s at 6, 58.9s at 8 (CPU 35% busy, GPU 31%); peak RSS
    ~10 GB at 4, ~12.5 GB at 6, ~13.2 GB at 8 (each page in flight holds its render and OCR
    tensors). Set it explicitly on a memory-constrained host.
    """

    persistent_workers: int | None = None
    """Assembly workers that stay alive between pages, process-wide: every assembly stage and
    concurrent parse in the process shares this one budget
    (``ConcurrentMapStage._persistent_slots``); ``None`` keeps every worker. Each long-lived worker
    retains ONNX Runtime's per-thread CUDA context for every OCR/TATR session it has run, so the
    parse scheduling plan bounds it by device memory across the admitted parses."""

    picture_min_area_px: float = 100 * 100
    """Skip OCR on PICTURE regions smaller than this many pixels."""

    bitmap_rect_min_area_px: float = 100 * 100
    """Skip OCR on uncovered bitmap rects smaller than this."""

    bitmap_rect_layout_overlap_threshold: float = 0.5
    """A bitmap rect is "covered" (not OCR-targeted) when this
    fraction of its area is inside any layout region."""

    degenerate_block_max_dim_px: float = 2.0
    """ContentBlocks with ``bbox_px`` height OR width ≤ this many
    pixels are dropped from output. Heron occasionally emits ~1 px-
    tall detections for horizontal underline rules / decorative
    glyphs — e.g., a ``_`` extracted as a standalone "text region"
    when the source PDF rendered the underline as a single glyph.
    At 144 DPI a 6 pt font nominally renders ~12 px tall; this threshold is
    intended to suppress decorative regions, though tiny or transformed glyphs can fall below it.

    Char-partition counts are preserved: the chars are still claimed
    by their heron region (so the lossless invariant holds), only
    the ContentBlock is suppressed in output. Filter timing matters
    — applied AFTER char-centroid partition has done its claiming
    work, so the underscore chars stay claimed-but-suppressed rather
    than falling to orphan recovery and resurfacing there. See
    the regressions in ``tests/pdf/test_hybrid_path_end_to_end.py``."""

    bitmap_rect_layout_text_redundancy_count: int = 3
    """A bitmap rect is *structurally redundant* (not OCR-targeted)
    when it contains at least this many heron text-region detections.

    Complements ``bitmap_rect_layout_overlap_threshold``: the union-
    coverage rule handles "heron detected one big PICTURE covering
    the bitmap rect" (e.g., chart-thumbnail page). The redundancy-
    count rule handles "image-only slide: bitmap covers the entire
    page canvas, heron emits many small TEXT detections inside it"
    (e.g., KV-Summit slide decks). Without this rule the bitmap-rect
    blob OCR duplicates heron's per-region OCR — same content,
    structured per-region AND unstructured blob. See the regressions in
    ``tests/pdf/test_hybrid_path_end_to_end.py``."""

    orphan_y_gap_ratio: float = 1.0
    """Minimum y-gap as a *ratio* of larger char-height before
    splitting orphan chars into separate row-bands. With loose bboxes,
    char_h equals font size, so this is ``ratio × font_size`` — 1.0
    catches section gaps ≥ one full font size of leading. Adaptive
    by construction. See ``src/pdf/layout/segmentation.rs``."""

    orphan_x_gap_ratio: float = 0.5
    """Minimum x-gap as a *ratio* of the larger char-height in the
    comparison, before splitting an orphan row-band into columns.

    With loose bboxes, char width = advance width, so word gaps shrink
    to the space character's advance (~0.25 × em); column gutters
    shrink by ~2 × side-bearing but typically remain ≥ 0.5 × em.
    Char_h under loose = font size = em. So threshold ``0.5 × em``
    sits above worst-case word gap and below realistic column gutter.

    The tight-bbox-era ratios (0.67-1.0) were calibrated against
    rendered-ink width; under loose-bbox advance widths, those ratios
    miss column gutters that have shrunk by side-bearings."""

    # Recover Heron-missed tables from aligned orphan bands. These gates were tuned on
    # the mortgage_96 53×3 grid and validated across ~3600 pages. Reject article prose
    # with drifting line counts/wrapped cells and single-column lists or equations.
    orphan_table_min_cols: int = 2
    """Gate 1: a table needs >=2 columns. Single-column lists, display
    equations, and ordinary paragraphs x-split into 1 column and fail."""

    orphan_table_min_lines_per_col: int = 3
    """Gate 2: every column must have >= this many text lines. Rejects
    columns with fewer than this threshold of lines and label:value pairs (which can't establish a
    1:1
    cross-column row correspondence)."""

    orphan_table_max_count_range: int = 1
    """Gate 3: ``max(per_col_line_counts) - min(...)`` must be <= this.
    A real grid has near-equal line counts per column (mortgage_96:
    [53,53,53], range 0); 2-column prose has independent, drifting
    per-column paragraph breaks."""

    orphan_table_baseline_tol_px: float = 4.0
    """Gate 4 tolerance: two lines share a row iff their bottom-edge
    (descender) baselines are within this many px. 4.0 is the measured
    decision boundary on mortgage_96 (per-row baseline drifts up to
    ~3.1px on rows of differing content height; far below the ~22px
    prose line-leading, so independent prose baselines can't accidentally
    align across a 3+-line column)."""

    orphan_table_min_align_frac: float = 0.85
    """Gate 4: fraction of the most-populated column's rows that have a
    baseline match in EVERY other column (within tol). Real tables ~1.0
    (mortgage_96: 53/53); independent-leading prose collapses toward 0
    (BoolQ 2-col: 0.00)."""

    orphan_table_max_cell_fill: float = 0.6
    """Gate 5: max over columns of the median (line-width / column-width)
    ratio. Table cells hold short non-wrapping tokens (mortgage_96 max
    0.38); a shared-baseline two-column PROSE body wraps to fill its
    column (~1.0) and is rejected. Closes the one structural hole a
    baseline-only gate leaves open."""

    table_ocr_fallback_min_chars: int = 5
    """Below this many readable pdfium chars in a TABLE region, route to the
    OCR-fallback path (run ``OCRStage`` on the crop, project spans to
    ``TextToken``s, merge text-lines using TATR's row detections).
    The threshold is small but non-zero to absorb stray characters
    (e.g., a single page-number digit that overlaps the TABLE bbox
    edge); image-tables typically yield 0 chars."""

    ocr_render_dpi: float = 288.0
    """DPI for full-page scan and table-fallback OCR rerenders, independent of the page render
    DPI (144) used for layout. RapidOCR's recognizer normalizes each
    detected text line to ~48 px; at 144 DPI an ~8 pt line is only
    ~16 px, so the recognizer's 16->48 px stretch garbles small-font
    lines — and crucially, *bicubic* upscaling of the 144-DPI raster
    does NOT recover this (no new glyph detail: verified byte-identical
    OCR on a 2x-upscaled full page). Only a genuine higher-DPI re-render
    from pdfium gives the recognizer sharp glyphs. 288 DPI (= 2x the
    144 base) empirically clears RapidOCR PP-OCRv5's small-font floor
    (realdoc mortgage_172 full-page scan: garbled at 144/220, clean at
    288/300; supply_chain_13 dense table cell likewise). OCR crops are
    cropped from a page rendered once at this DPI and the resulting
    spans are scaled back to the 144-DPI page coord system. Set equal
    to the page render DPI to disable the re-render (crops are then
    taken from the existing ``page_image``). Only full-page scan and table-fallback paths using this
    policy
    pay the extra render (lazy, cached per page); other targeted crops use base DPI."""


class AssemblyStage(ConcurrentMapStage[AssemblyInput, AssemblyOutput]):
    """Per-page reducer: ``LayoutResult`` + sensor metadata → ``PageResult``.

    See module docstring for the algorithm and the architectural
    rationale ("inline OCR + Table" vs the fan-out alternative).
    """

    _thread_name: ClassVar[str] = "chowder-assembly"
    _ordered: ClassVar[bool] = False
    """Pages re-sequence in the reducer, so yield in completion order: an ordered window
    parks finished pages behind its slowest head (see ``ConcurrentMapStage``)."""

    def __init__(
        self,
        config: AssemblyConfig | None = None,
        *,
        ocr_stage: OCRStage | None = None,
        table_stage: TableStage | None = None,
        onnx_runtime: OnnxRuntimeConfig | None = None,
        onnx_plan: OnnxFunctionPlan | None = None,
        load_progress: ProgressRouter | ProgressSink | None = None,
    ) -> None:
        self._config = config or AssemblyConfig()
        if self._config.concurrency is None:
            import os

            self._concurrency = max(2, min(8, (os.cpu_count() or 4) // 2))
        else:
            self._concurrency = max(1, self._config.concurrency)
        if self._config.persistent_workers is not None:
            self._persistent_slots = shared_worker_slots(
                "pdf-assembly-device", self._config.persistent_workers
            )
        ocr_runtime: OnnxLaunchPlan | OnnxRuntimeConfig | None
        table_runtime: OnnxLaunchPlan | OnnxRuntimeConfig | None
        if onnx_plan is not None:
            from chowder.pdf.onnx_contracts import OnnxWorkload

            ocr_runtime = onnx_plan.workload(OnnxWorkload.DOCUMENT_OCR)
            table_runtime = onnx_plan.workload(OnnxWorkload.DOCUMENT_TABLE_STRUCTURE)
        else:
            ocr_runtime = onnx_runtime
            table_runtime = onnx_runtime
        self._ocr_stage = (
            ocr_stage
            if ocr_stage is not None
            else OCRStage(onnx_runtime=ocr_runtime, load_progress=load_progress)
        )
        self._table_stage = (
            table_stage
            if table_stage is not None
            else TableStage(onnx_runtime=table_runtime, load_progress=load_progress)
        )
        _log.info(
            "AssemblyStage ready (picture_min=%dx%d px)",
            int(self._config.picture_min_area_px**0.5),
            int(self._config.picture_min_area_px**0.5),
        )

    @property
    def has_latched_artifact_failure(self) -> bool:
        return bool(getattr(self._ocr_stage, "has_latched_artifact_failure", False)) or bool(
            getattr(self._table_stage, "has_latched_artifact_failure", False)
        )

    def _process_one(self, item: AssemblyInput) -> AssemblyOutput:
        """Assemble one page from its four sensors; the bounded-in-flight loop is
        ``ConcurrentMapStage``'s (``src/pipeline_rt.rs``). Python owns model orchestration and
        session cleanup; ``build_blocks`` and the table entries own the assembly algorithms.

        The per-item catch is deliberately broad — one pathological page becomes an
        ``ErrorEnvelope`` with the exception recorded rather than killing the parse. A missing or
        corrupt model artifact is systemic and propagates."""
        if isinstance(item, ErrorEnvelope):
            return item
        session = item.metadata.get("page_session")
        try:
            assembled = self._assemble_page(item)
        except (ModelArtifactError, QueryCancelledError):
            raise
        except Exception as exc:
            return ErrorEnvelope(item=item, exception=exc, stage_name=self.stage_name)
        finally:
            # The upstream session exists before metadata validation and OCR. A failure there
            # never reaches _assemble_page's context, and an envelope can retain the carrier.
            # close() is idempotent when the context has already released it on the normal path.
            if session is not None:
                session.close()
        return cast(
            AssemblyOutput,
            item.replace(payload=assembled, metadata={**item.metadata, "page_result": assembled}),
        )

    def _assemble_page(self, item: WorkUnit[LayoutResult]) -> PageResult:
        layout: LayoutResult = item.payload
        text_extract: TextExtractResult = item.metadata["text_extract"]
        bitmap_rects: BitmapRects = item.metadata["bitmap_rects"]
        page_image = item.metadata["page_image"]
        page_pdf_bytes: bytes = item.metadata["page_pdf_bytes"]
        render_dpi: float = float(item.metadata.get("render_dpi", 144.0))

        # Discard all-overlay chars so fresh OCR supplies scan text and is not filtered
        # as overlapping existing content. This also enables full-page OCR targeting.
        readable_chars = readable_text_tokens(text_extract.chars)
        if (
            readable_chars
            and all_look_like_scanned_overlay(readable_chars)
            and overlay_is_ocr_readable(readable_chars)
        ):
            text_extract = text_extract.replace(chars=())

        targets = compute_ocr_targets(
            layout=layout,
            text_extract=text_extract,
            bitmap_rects=bitmap_rects,
            picture_min_area_px=self._config.picture_min_area_px,
            bitmap_rect_min_area_px=self._config.bitmap_rect_min_area_px,
            bitmap_rect_layout_overlap_threshold=self._config.bitmap_rect_layout_overlap_threshold,
        )
        # Render higher DPI lazily once per page for full-page scans and table OCR.
        # Upscaling the base raster cannot recover small glyphs. Keep picture-region OCR
        # at base DPI: higher DPI regressed reading order without improving recognition.
        ocr_scale = self._config.ocr_render_dpi / render_dpi
        ocr_page: Any = None

        def get_ocr_page() -> tuple[Any, float]:
            nonlocal ocr_page
            if ocr_scale <= 1.0:
                return page_image, 1.0
            if ocr_page is None:
                ocr_page = render_page_to_image(page_pdf_bytes, dpi=self._config.ocr_render_dpi)
            return ocr_page, ocr_scale

        try:
            ocr_results: list[tuple[OCRTarget, OCRResult]] = []
            for target in targets:
                if target.reason == "full_page_scan":
                    target_page, scale = get_ocr_page()
                else:
                    target_page, scale = page_image, 1.0
                ocr_result = ocr_region_at_dpi(
                    self._ocr_stage,
                    ocr_page_image=target_page,
                    scale=scale,
                    bbox_px=target.bbox_px,
                )
                # Prefer pdfium chars over overlapping OCR to avoid duplicate/garbled text.
                ocr_result = filter_ocr_spans_overlapping_chars(
                    ocr_result, target=target, page_chars=text_extract.chars
                )
                ocr_results.append((target, ocr_result))

            # Project once per page so per-block ``ocr_text_for_region``
            # calls only do a centroid scan (no re-projection).
            ocr_spans_in_page = project_ocr_spans_to_page(ocr_results)

            # Use a native session for region text; upstream TextExtractStage supplies the
            # canonical per-char data separately.
            page_chars = list(text_extract.chars)
            # Hold the document open, but lock pdfium only inside region_text calls. TATR and
            # OCR do not touch pdfium; locking across _build_blocks would serialize those
            # long model runs across pages. Per-call locking preserves pdfium’s exclusion rule.
            ctx = open_page_text(
                page_pdf_bytes, render_dpi, session=item.metadata.get("page_session")
            )
            try:
                blocks, n_chars_assigned, n_chars_unassigned = self._build_blocks(
                    layout=layout,
                    bitmap_rects=bitmap_rects,
                    page_image=page_image,
                    page_chars=page_chars,
                    text_ctx=ctx,
                    coords=ctx.coords,
                    ocr_spans_in_page=ocr_spans_in_page,
                    get_ocr_page=get_ocr_page,
                    page_width_px=text_extract.page_width_px,
                    page_height_px=text_extract.page_height_px,
                )
            finally:
                ctx.close()

            return PageResult(
                content=blocks,
                route="HYBRID",
                page_width_px=text_extract.page_width_px,
                page_height_px=text_extract.page_height_px,
                render_dpi=render_dpi,
                n_chars_in_page=len(page_chars),
                n_chars_assigned=n_chars_assigned,
                n_chars_unassigned=n_chars_unassigned,
            )
        finally:
            if ocr_page is not None:
                ocr_page.close()

    def _build_blocks(
        self,
        *,
        layout: LayoutResult,
        bitmap_rects: BitmapRects,
        page_image: Any,
        page_chars: list[TextToken],
        text_ctx: PageTextCtx,
        coords: PageCoords,
        ocr_spans_in_page: list[tuple[BBoxPx, str]],
        get_ocr_page: Callable[[], tuple[Any, float]],
        page_width_px: int,
        page_height_px: int,
    ) -> tuple[list[ContentBlock], int, int]:
        """Join the four sensors into ordered ``ContentBlock``s for one page.

        Native (``src/pdf/assembly/blocks.rs``): the char and span partitions, the per-kind
        region builders, uncovered bitmap rects, orphan recovery, orphan OCR spans, the
        degenerate filter, the block-normalization chain, and the lossless tally. Table regions
        are the one builder that still needs a model call here (TATR, and OCR as a fallback), so
        they call ``table_block``. The callback owns crop/model work in Python and calls a native
        table entry for the grid; model and resource lifetimes stay outside the block algorithms.
        """

        def table_block(det: LayoutDetection, chars_in_region: list[TextToken]) -> ContentBlock:
            return self._build_table_block(
                det=det,
                page_image=page_image,
                chars_in_region=chars_in_region,
                text_ctx=text_ctx,
                coords=coords,
                get_ocr_page=get_ocr_page,
            )

        return build_blocks(
            layout,
            bitmap_rects,
            page_chars,
            text_ctx,
            ocr_spans_in_page,
            int(page_width_px),
            int(page_height_px),
            self._config,
            table_block,
        )

    def _build_table_block(
        self,
        *,
        det: LayoutDetection,
        page_image: Any,
        chars_in_region: list[TextToken],
        text_ctx: PageTextCtx,
        coords: PageCoords,
        get_ocr_page: Callable[[], tuple[Any, float]],
    ) -> ContentBlock:
        l, t, r, b = det.bbox
        with closing(page_image.crop((int(l), int(t), int(r), int(b)))) as crop:
            crop_w, crop_h = crop.size

            # Layout can emit degenerate TABLE detections; preserve the empty block.
            if crop_w < 10 or crop_h < 10:
                return self._empty_table_block(det, coords)

            # Consume the stage before releasing its crop, including error paths.
            crop_unit: WorkUnit[ImagePayload] = WorkUnit(
                payload=ImagePayload(data=crop), parent_id="assembly", sequence=0
            )
            outputs = list(self._table_stage.run([crop_unit]))
        if not outputs:
            return self._empty_table_block(det, coords)
        first = outputs[0]
        if isinstance(first, ErrorEnvelope):
            # Report TATR errors before degrading the block to empty; systemic failures
            # must not silently turn every table into an empty result.
            warnings.warn(
                f"TATR failed on a table crop ({first.stage_name}: {first.exception!r}); "
                "emitting an empty block",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._empty_table_block(det, coords)
        raw: TableStructureResult = first.payload

        # Two paths, branched by token source: pdfium chars carry content-stream order, OCR
        # spans don't, so TATR supplies the row signal on the OCR path. Both grids are built
        # natively in one call (``src/pdf/table/pipeline.rs``: line detection, separators, the
        # row merges, the grid, centroid assignment, and footnote-marker absorption); only the
        # OCR crop call stays here.
        crop_bbox = BBoxPx((0.0, 0.0, float(crop_w), float(crop_h)))
        table_offset = (float(int(l)), float(int(t)))

        # OCR fallback: TABLE region has essentially no extractable
        # pdfium text. Common for embedded image-tables (e.g., slide
        # decks where the table is rasterized into the page).
        use_ocr_fallback = not has_minimum_readable_chars(
            chars_in_region,
            self._config.table_ocr_fallback_min_chars,
        )
        source: ContentSource
        if use_ocr_fallback:
            ocr_content = self._table_content_from_ocr(
                raw=raw,
                det=det,
                crop_bbox=crop_bbox,
                table_offset=table_offset,
                get_ocr_page=get_ocr_page,
            )
            if ocr_content is None:
                return self._empty_table_block(det, coords)
            table_content = ocr_content
            source = "ocr"
        else:
            table_content = table_content_from_text(
                raw, det, chars_in_region, text_ctx, crop_bbox, table_offset
            )
            source = "table_grid"

        # Leave table block.text empty. Markdown export selects HTML or pipe-table
        # from block.table.grid and table_format.
        return ContentBlock(
            kind=det.label.as_kind(),
            text="",
            bbox=px_to_pt(det.bbox, coords),
            bbox_px=det.bbox,
            source=source,
            confidence=det.confidence,
            table=table_content,
        )

    def _empty_table_block(self, det: LayoutDetection, coords: PageCoords) -> ContentBlock:
        """An empty ``source="none"`` block at the detection's bbox — emitted
        when a TABLE region can't be structured (degenerate crop, TATR error,
        or OCR found nothing) so the region is still represented in the flow.
        """
        return ContentBlock(
            kind=det.label.as_kind(),
            text="",
            bbox=px_to_pt(det.bbox, coords),
            bbox_px=det.bbox,
            source="none",
            confidence=det.confidence,
        )

    def _table_content_from_ocr(
        self,
        *,
        raw: TableStructureResult,
        det: LayoutDetection,
        crop_bbox: BBoxPx,
        table_offset: tuple[float, float],
        get_ocr_page: Callable[[], tuple[Any, float]],
    ) -> TableContent | None:
        """OCR-fallback table path: structure a rasterized image-table from a
        higher-DPI re-render. Returns ``None`` when OCR finds no tokens (caller
        emits an empty block).
        """
        # Recognize from a higher-DPI re-render of the table region
        # (see ``AssemblyConfig.ocr_render_dpi``); spans come back in
        # base-DPI crop-local coords so the offset below is unchanged.
        ocr_page, scale = get_ocr_page()
        ocr_result = ocr_region_at_dpi(
            self._ocr_stage,
            ocr_page_image=ocr_page,
            scale=scale,
            bbox_px=det.bbox,
        )
        ocr_tokens = project_ocr_spans_to_tokens(
            list(ocr_result.spans), crop_origin_px=table_offset
        )
        return table_content_from_ocr(raw, ocr_tokens, crop_bbox, table_offset)
