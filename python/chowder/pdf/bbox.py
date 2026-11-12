"""Geometry primitives over render-pixel ``BBoxPx`` coordinates (top-left origin).

Callers must use one coordinate frame consistently within each operation.
"""

from __future__ import annotations

from chowder._native import HERON_CENTROID_SLACK_PX as HERON_CENTROID_SLACK_PX
from chowder._native import bbox_area as _bbox_area
from chowder._native import bbox_overlap as _bbox_overlap
from chowder._native import contains_centroid_of as _contains_centroid_of
from chowder._native import is_covered_by_layout_union as _is_covered_by_layout_union
from chowder.pdf.types import BBoxPx


def bbox_area(bbox: BBoxPx) -> float:
    """Area of a bbox; clamped to 0 for degenerate / inverted bboxes
    so callers can safely divide by ``bbox_area + epsilon`` or use it
    as a probability denominator. Implemented in ``src/pdf/layout/bbox.rs``."""
    return _bbox_area(bbox)


def bbox_overlap(a: BBoxPx, b: BBoxPx) -> float:
    """Intersection area of two pixel-coord bboxes (``src/pdf/layout/bbox.rs``)."""
    return _bbox_overlap(a, b)


# Re-export the native geometry policy used by character/OCR partitions, assembly and heading
# classification. Python consumers must not maintain a second tolerance literal.


def bbox_contains_centroid_of(outer: BBoxPx, inner: BBoxPx, *, tol: float = 0.0) -> bool:
    """True iff ``inner``'s centroid is inside ``outer``. Implemented in ``src/pdf/layout/bbox.rs``.

    The canonical predicate for "does this region claim this sub-region's content?" — used
    throughout chowder for OCR-span routing, char partitioning, and bitmap-rect redundancy checks.
    Identical semantics across all callers is what keeps the claim/orphan partition consistent: a
    region that claims a char under one rule and disowns it under another either duplicates content
    or drops it.

    ``tol`` pads ``outer`` by that many pixels on every edge (default 0 — exact containment). Pass a
    small slack where the partition runs against heron's pixel-rounded bboxes."""
    return _contains_centroid_of(outer, inner, tol)


def is_covered_by_layout_union(rect: BBoxPx, layout_bboxes: list[BBoxPx], threshold: float) -> bool:
    """Whether summed layout intersections cover ≥ ``threshold`` of ``rect``'s area.
    Implemented in ``src/pdf/layout/bbox.rs``.

    Used by OCR rule 3 to skip "uncovered bitmap rect" OCR firing on rects whose content is already
    represented by layout regions — collectively, not just by a single big region.

    This approximates union coverage, rather than computing a geometric union. Layout deduplication
    permits small overlaps, which can overestimate coverage and suppress OCR for a partly uncovered
    target. The sum is clamped to ``rect_area``; changing this tradeoff is a separate layout-quality
    decision, not a source scheduling policy.

    Degenerate (zero-area) rects count as covered so the caller can skip them cleanly."""
    return _is_covered_by_layout_union(rect, layout_bboxes, threshold)
