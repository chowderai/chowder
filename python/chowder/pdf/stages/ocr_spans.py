"""OCR-span helpers for assembly: coverage filtering, higher-DPI retries, coordinate
projection, reading-order grouping and ContentBlock construction.
"""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING, Any

from chowder._native import filter_spans_overlapping_chars
from chowder.pdf.text import readable_text_tokens
from chowder.pdf.types import (
    BBoxPx,
    ImagePayload,
    OCRResult,
    OCRSpan,
    OCRTarget,
    TextToken,
)

if TYPE_CHECKING:
    from chowder.pdf.stages.ocr import OCRStage


def filter_ocr_spans_overlapping_chars(
    result: OCRResult, *, target: OCRTarget, page_chars: tuple[TextToken, ...]
) -> OCRResult:
    """Drop OCR spans whose page-coord bbox intersects any pdfium char.

    Invariant: readable pdfium text beats OCR on overlap. Pdfium's text layer is
    deterministic and per-glyph-accurate; OCR on a region pdfium
    already covered duplicates the content (often with reading-order
    artifacts) and crowds out the genuinely useful OCR spans (e.g.,
    text painted into a bitmap that pdfium can't see).

    This matches docling's ``BaseOcrModel._filter_ocr_cells`` rule:
    "drop any OCR cell that intersects with an existing programmatic
    cell. This is a weak criterion but it works." Single-pass any-
    intersection test against ``page_chars`` (typically O(thousands))
    × OCR spans (O(tens)) — fast enough that an R-tree isn't worth
    the dependency.

    Geometry-only sanitized placeholders are excluded: they carry no text that could replace an OCR
    span. OCR spans arrive in CROP coords; we offset by the target's top-left into page-pixel coords
    before testing."""
    if not result.spans:
        return result
    readable_chars = readable_text_tokens(page_chars)
    if not readable_chars:
        return result

    ox, oy = target.bbox_px[0], target.bbox_px[1]
    # The intersection scan is native (``src/pdf/layout/ocr_spans.rs``); it returns the INDICES to
    # keep, so the typed ``OCRSpan`` objects never cross the boundary.
    keep = filter_spans_overlapping_chars(
        [span.bbox for span in result.spans],
        [tok.bbox for tok in readable_chars],
        ox,
        oy,
    )
    kept: list[OCRSpan] = [result.spans[i] for i in keep]
    return OCRResult(
        spans=tuple(kept),
        image_width=result.image_width,
        image_height=result.image_height,
    )


def ocr_region_at_dpi(
    ocr_stage: OCRStage,
    *,
    ocr_page_image: Any,
    scale: float,
    bbox_px: BBoxPx,
) -> OCRResult:
    """Crop ``bbox_px`` (in base-DPI page px) from ``ocr_page_image``
    (rendered at ``scale`` x the base DPI), run OCR, and map the spans
    back to base-DPI crop-local coords.

    The crop is anchored at ``round(l * scale)`` (closest grid point to
    the true sub-pixel origin), so the returned spans sit within ~0.5 px
    of their true base-DPI position. The callers offset by ``int(l)`` (the
    table-OCR-fallback ``table_offset`` / the ``int()``-anchored TATR
    grid) or by the raw integer target bbox, leaving a <=1 px frame
    difference on fractional heron bboxes — well within the codebase's
    sub-pixel bbox tolerance, and bench-validated: an ``int(l) * scale``
    anchor that makes the frames exactly coincide scores marginally WORSE
    on table TEDS, so ``round`` stays. The text is recognized from sharp
    higher-DPI glyphs the base raster can't provide (a bicubic upscale
    yields byte-identical OCR — no new glyph detail; see
    ``AssemblyConfig.ocr_render_dpi``). ``scale == 1.0`` is the
    pass-through case (``ocr_page_image`` is the base ``page_image``)."""
    l, t, r, b = bbox_px
    iw, ih = ocr_page_image.size
    # round() origin (closest to true position); clamp the far edge to
    # the image so a non-exact 2x render can't over-run it.
    crop = ocr_page_image.crop(
        (round(l * scale), round(t * scale), min(round(r * scale), iw), min(round(b * scale), ih))
    )
    with closing(crop):
        result = ocr_stage._run_ocr(ImagePayload(data=crop))
    if scale == 1.0:
        return result
    inv = 1.0 / scale
    spans = tuple(
        OCRSpan(
            text=s.text,
            bbox=BBoxPx((s.bbox[0] * inv, s.bbox[1] * inv, s.bbox[2] * inv, s.bbox[3] * inv)),
            confidence=s.confidence,
        )
        for s in result.spans
    )
    return OCRResult(
        spans=spans,
        image_width=round(result.image_width * inv),
        image_height=round(result.image_height * inv),
    )


def project_ocr_spans_to_page(
    ocr_results: list[tuple[OCRTarget, OCRResult]],
) -> list[tuple[BBoxPx, str]]:
    """Flatten all OCR spans across all targets into page-pixel coords.

    Computed once per page; ``ocr_text_for_region`` callers (one
    per block) scan this list with a cheap centroid-in-bbox test
    instead of re-projecting on every call."""
    out: list[tuple[BBoxPx, str]] = []
    for target, result in ocr_results:
        if not result.spans:
            continue
        ox, oy = target.bbox_px[0], target.bbox_px[1]
        for span in result.spans:
            sl, st, sr, sb = span.bbox
            out.append((BBoxPx((sl + ox, st + oy, sr + ox, sb + oy)), span.text))
    return out
