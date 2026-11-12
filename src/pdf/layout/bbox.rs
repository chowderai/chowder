//! Shared geometry predicates for consistent content assignment.
//!
//! Centroid containment defines ownership for chars, OCR spans and bitmap rectangles;
//! inconsistent predicates would duplicate or lose content. The tolerance accounts for
//! sub-pixel jitter in Heron's rounded regions.
//!
//! Coverage approximates the union by summing intersections, clamped to the target area.
//! Layout deduplication permits overlaps up to one pixel; these can overestimate coverage
//! and suppress OCR for a partly uncovered target. Zero-area targets count as covered.

use pyo3::prelude::*;

type Bbox = (f64, f64, f64, f64);

/// Shared edge slack for ownership checks against Heron's pixel-rounded layout regions.
pub(crate) const HERON_CENTROID_SLACK_PX: f64 = 1.0;

/// Layout boxes must share more than one pixel on both axes to overlap materially.
/// Keep deduplication and reading-order classification on the same near-touch policy.
/// Both callers use the same render-pixel coordinates, not PDF points; this is
/// raster-edge slack, not a physical-distance threshold invariant under DPI changes.
pub(super) fn has_substantial_overlap(a: Bbox, b: Bbox) -> bool {
    const INTERSECT_TOLERANCE_PX: f64 = 1.0;
    a.0.max(b.0) + INTERSECT_TOLERANCE_PX < a.2.min(b.2)
        && a.1.max(b.1) + INTERSECT_TOLERANCE_PX < a.3.min(b.3)
}

/// Area, clamped to 0 for degenerate or inverted bboxes.
#[pyfunction]
pub(crate) fn bbox_area(bbox: Bbox) -> f64 {
    let (l, t, r, b) = bbox;
    (r - l).max(0.0) * (b - t).max(0.0)
}

/// Intersection area of two pixel-coord bboxes.
#[pyfunction]
pub(crate) fn bbox_overlap(a: Bbox, b: Bbox) -> f64 {
    let (al, at, ar, ab) = a;
    let (bl, bt, br, bb) = b;
    let iw = (ar.min(br) - al.max(bl)).max(0.0);
    let ih = (ab.min(bb) - at.max(bt)).max(0.0);
    iw * ih
}

/// Whether `inner`'s centroid lies inside `outer`, padded by `tol` on every edge.
#[pyfunction]
#[pyo3(signature = (outer, inner, tol=0.0))]
pub(crate) fn contains_centroid_of(outer: Bbox, inner: Bbox, tol: f64) -> bool {
    let (ol, ot, or_, ob) = outer;
    let (il, it, ir, ib) = inner;
    let cx = (il + ir) / 2.0;
    let cy = (it + ib) / 2.0;
    ol - tol <= cx && cx <= or_ + tol && ot - tol <= cy && cy <= ob + tol
}

/// Whether summed intersections reach `threshold` of `rect`'s area.
///
/// This approximates union coverage; overlapping layout boxes can overcount it.
#[pyfunction]
pub(crate) fn is_covered_by_layout_union(
    rect: Bbox,
    layout_bboxes: Vec<Bbox>,
    threshold: f64,
) -> bool {
    let rect_area = bbox_area(rect);
    if rect_area <= 0.0 {
        return true;
    }
    let total: f64 = layout_bboxes
        .into_iter()
        .map(|lb| bbox_overlap(rect, lb))
        .sum();
    (total.min(rect_area) / rect_area) >= threshold
}
