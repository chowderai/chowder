"""OCR-targeting policy — pure functions deciding which page regions need OCR.

Implements the three-rule policy from ``src/pdf/assembly/mod.rs``
§"Join 2: identify OCR targets". A region is an OCR target when **any** of:

  1. **Layout labels it ``PICTURE``** — pictures may carry embedded text and
     never have text-layer coverage. Skipped below a size threshold.
  2. **Layout labels it text-ish** (TEXT / TITLE / SECTION_HEADER / CAPTION /
     LIST_ITEM / PAGE_HEADER / PAGE_FOOTER / FOOTNOTE / DOCUMENT_INDEX / FORM / KEY_VALUE_REGION)
     **but
     text-extract returned zero spans** centroid-inside it — outlined text,
     Type 3 fonts, scanner-produced pages.
  3. **Bitmap rect not covered by any layout region** — an image XObject the
     layout model did not cluster.

Plus Rule 0 (in ``compute_ocr_targets``): a fully-scanned page (no chars, or an
all-invisible OCR overlay with a recognizer-readable script) gets one full-page target.

These are PURE functions (``compute_ocr_targets`` + the scanned-overlay
predicates ``looks_like_scanned_overlay`` / ``overlay_is_ocr_readable``), called
inline by ``AssemblyStage`` — chowder runs OCR inline, not as a fan-out
explode/reduce DAG (see ``AssemblyStage``'s module docstring for that rationale).
"""

from __future__ import annotations

from collections.abc import Sequence

from chowder._native import (
    all_chars_look_like_overlay,
    regions_with_text_coverage,
)
from chowder._native import (
    overlay_is_ocr_readable as overlay_is_ocr_readable_native,
)
from chowder.pdf.bbox import bbox_area, bbox_overlap, is_covered_by_layout_union
from chowder.pdf.text import readable_text_tokens
from chowder.pdf.types import (
    BBoxPx,
    BitmapRects,
    LayoutLabel,
    LayoutResult,
    OCRTarget,
    OCRTargetReason,
    TextExtractResult,
    TextToken,
)

# Heron labels EXCLUDED from rule 2's "OCR-on-empty-region" check.
# Everything else heron detects gets OCR'd when pdfium returns no
# chars for it — silent data loss (e.g., scanned ``form`` pages
# producing empty output) is worse than running OCR on a
# false-positive region (which just returns nothing at low
# confidence). PICTURE is handled by rule 1 with its own size
# threshold; TABLE has its own structure-via-TATR + char-centroid
# path (cell-level OCR is a separate concern).
_OCR_EMPTY_REGION_EXCLUDED_LABELS: frozenset[LayoutLabel] = frozenset(
    {
        LayoutLabel.PICTURE,
        LayoutLabel.TABLE,
    }
)


def compute_ocr_targets(
    *,
    layout: LayoutResult,
    text_extract: TextExtractResult,
    bitmap_rects: BitmapRects,
    picture_min_area_px: float,
    bitmap_rect_min_area_px: float,
    bitmap_rect_layout_overlap_threshold: float,
) -> list[OCRTarget]:
    """Compute OCR targets via the three-rule policy, merged via
    connected components into a mutually-exclusive set.

    The three rules (PICTURE / empty_text_region / uncovered bitmap
    rect — see module docstring) produce candidate rects that often
    overlap (a logo at the top of a brochure is simultaneously a
    PICTURE region, an empty text region heron labels as
    section_header, and a bitmap rect). Emitting one OCRTarget per
    rule would OCR overlapping pixels multiple times, producing
    duplicate spans the existing ``filter_ocr_spans_overlapping_chars``
    can't dedup (it only handles OCR↔programmatic-char overlaps,
    not OCR↔OCR overlaps).

    Algorithm (mirrors docling's ``BaseOcrModel.get_ocr_rects``,
    extended to chowder's broader rule set):

      1. Collect candidate rects from all three rules.
      2. Project them onto a binary mask at page-image-pixel
         resolution.
      3. Run connected components, then coalesce overlapping component
         bounding boxes until the rectangular crops are disjoint.
         Disconnected pixel components alone do not guarantee disjoint crops.
      4. Pick the most-specific ``reason`` per CC (PICTURE wins
         over ``empty_text_region`` wins over
         ``uncovered_bitmap_rect``) for audit/debug purposes.

    (Docling additionally dilates the mask before CC to merge
    fragmented bitmap rects. Chowder's three-rule candidate set
    naturally overlaps for the cases dilation would address, and
    dilation is bench-negative — see commit history.)

    Pure function applying the three-rule policy; called inline by
    ``AssemblyStage`` (chowder runs OCR inline, not as a fan-out DAG)."""
    # Rule 0: page is fully scanned (no chars, or all chars are an
    # invisible OCR overlay — see ``looks_like_scanned_overlay``).
    # Mirror docling's ``force_full_page_ocr``: one full-page target
    # rather than dispatching per-region OCR, which on multi-region
    # scans returns garbage where a single whole-page call returns
    # clean text. Per-region OCR's prior output on medical_healthcare_33
    # was the canonical example (``"Decden PERRY,MATTHEWLaGrORD"``).
    # The all-overlay branch fires only when the overlay is in a script
    # the recognizer can read — otherwise discarding it for a Latin OCR
    # pass is strictly destructive (see ``overlay_is_ocr_readable``); the
    # overlay's chars are kept and flow through as normal page text.
    readable_chars = readable_text_tokens(text_extract.chars)
    if not readable_chars or (
        all_look_like_scanned_overlay(readable_chars) and overlay_is_ocr_readable(readable_chars)
    ):
        return [
            OCRTarget(
                bbox_px=BBoxPx((0.0, 0.0, float(layout.image_width), float(layout.image_height))),
                reason="full_page_scan",
            )
        ]

    candidates: list[tuple[BBoxPx, OCRTargetReason]] = []

    for det in layout.detections:
        if det.label is not LayoutLabel.PICTURE:
            continue
        if bbox_area(det.bbox) < picture_min_area_px:
            continue
        candidates.append((det.bbox, "picture"))

    # Rule 2: any heron region with zero text-extract coverage that
    # isn't already handled by rule 1 (PICTURE) or the TATR table
    # path (TABLE). Centroid-in-region predicate;
    # cf. src/pdf/assembly/mod.rs §"Architectural invariant:
    # lossless, non-duplicating partitioning".
    # One native call answers coverage for every region: the centroid test with the same ±1 px
    # tolerance as ``AssemblyStage._build_blocks``' char partition (a char at ``cx = rr + 0.5`` is
    # claimed by assembly and must read as covered here, or rule 2 fires OCR on a region that has
    # text).
    covered = regions_with_text_coverage([det.bbox for det in layout.detections], readable_chars)
    for det, has_text in zip(layout.detections, covered, strict=True):
        if det.label in _OCR_EMPTY_REGION_EXCLUDED_LABELS:
            continue
        if has_text:
            continue
        candidates.append((det.bbox, "empty_text_region"))

    # Rule 3: bitmap rects not covered by any layout region. The
    # union-CC pass below would merge layout-covered bitmaps with
    # their containing region anyway, but skipping them here saves
    # a few mask draws.
    layout_bboxes = [d.bbox for d in layout.detections]
    for rect in bitmap_rects.rects:
        if bbox_area(rect.bbox_px) < bitmap_rect_min_area_px:
            continue
        if is_covered_by_layout_union(
            rect.bbox_px, layout_bboxes, bitmap_rect_layout_overlap_threshold
        ):
            continue
        candidates.append((rect.bbox_px, "uncovered_bitmap_rect"))

    if not candidates:
        return []

    return _merge_candidates_via_cc(
        candidates,
        page_w=int(layout.image_width),
        page_h=int(layout.image_height),
    )


# Higher numeric priority = more specific. When multiple candidate
# rects overlap the same connected component, the OCRTarget's
# reason field reports the most-specific contributing rule for
# downstream audit (block routing is purely spatial — see
# native assembly's spatial OCR routing).
_REASON_PRIORITY: dict[OCRTargetReason, int] = {
    "picture": 3,
    "empty_text_region": 2,
    "uncovered_bitmap_rect": 1,
    # full_page_scan never reaches the CC priority-pick — it short-
    # circuits ``compute_ocr_targets`` before candidates are built.
    # Listed for exhaustiveness of the Literal.
    "full_page_scan": 0,
}


def _merge_candidates_via_cc(
    candidates: list[tuple[BBoxPx, OCRTargetReason]],
    *,
    page_w: int,
    page_h: int,
) -> list[OCRTarget]:
    """Project candidate rects onto a binary mask, find connected
    components, return one OCRTarget per component.

    Native processing coalesces intersecting component bounding boxes, including
    intersections introduced by expanding a crop. Final crops are disjoint;
    no selected component is dropped or clipped."""
    from chowder._native import ocr_target_components

    # Native mask rasterization uses 4-connectivity, preserving component label order
    # and keeping corner-touching regions separate.
    components = ocr_target_components([tuple(bbox) for bbox, _ in candidates], page_w, page_h)

    targets: list[OCRTarget] = []
    for l_px, t_px, r_px, b_px in components:
        if r_px <= l_px or b_px <= t_px:
            continue
        cc_bbox = BBoxPx((l_px, t_px, r_px, b_px))
        # Find every candidate that overlaps this CC and pick the
        # most-specific contributing reason for the OCRTarget. By
        # construction the CC was built from candidates, so at
        # least one must overlap.
        primary: OCRTargetReason | None = None
        primary_priority = -1
        for cand_bbox, cand_reason in candidates:
            if bbox_overlap(cc_bbox, cand_bbox) <= 0:
                continue
            pri = _REASON_PRIORITY[cand_reason]
            if pri > primary_priority:
                primary = cand_reason
                primary_priority = pri
        assert primary is not None, f"CC {cc_bbox!r} overlaps no candidate — invariant broken"
        targets.append(OCRTarget(bbox_px=cc_bbox, reason=primary))

    return targets


def all_look_like_scanned_overlay(chars: Sequence[TextToken]) -> bool:
    """True when EVERY char looks like part of a scan-page OCR overlay rather than typed PDF
    content — rule 0's precondition. Implemented in ``src/pdf/layout/ocr_targeting.rs``.

    TRM 3 (invisible) is the canonical signal; a glyphless font name is the fallback for chars
    whose TRM pdfium couldn't determine. Whole-page rather than per-char because that is the only
    question asked of it, and an empty page is not an overlay."""
    return all_chars_look_like_overlay([(tok.text_render_mode, tok.font_name) for tok in chars])


def overlay_is_ocr_readable(chars: Sequence[TextToken]) -> bool:
    """True when an all-invisible-overlay page's text is in a script the
    OCR recognizer can read (Latin).

    Rule 0 discards an all-invisible OCR overlay and re-runs OCR because
    a prior engine's overlay is usually worse than a fresh full-page
    PP-OCRv5 pass (e.g. medical_healthcare_33's garbled Latin overlay).
    That trade only holds when the recognizer can actually read the
    script. For an overlay in a script the recognizer does NOT cover
    (Tamil/Devanagari/Arabic/Greek/CJK — Internet-Archive Scribe scans
    are the canonical case), re-running Latin OCR replaces a complete,
    correct searchable layer with transliterated Latin garbage
    (Tamil "சவுந்தரேச" -> "Cr sundCu"). Keep the overlay in that case.

    Letters-only majority vote; an overlay with no letters (digits /
    punctuation only) is treated as readable. Script-based and non-
    lexical, so it generalizes across the whole non-Latin scanned-book
    family rather than targeting one document."""
    return overlay_is_ocr_readable_native([tok.text for tok in chars])
