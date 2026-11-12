//! Page character/span partitioning.
//!
//! Assignment to layout regions must be lossless and non-duplicating: each character or OCR span
//! belongs to exactly one region or the orphan pool.
//!
//! Centroid-in-region is the atomic rule, with `HERON_CENTROID_SLACK_PX` of edge slack because
//! heron's bboxes are float-precise but its effective resolution is below the page pixel grid.
//!
//! ## Region ownership and baseline fallback
//!
//! **First match wins.** Regions are treated as mutually exclusive. Without that, a scanned page
//! where heron labels the stripe XObject PICTURE *and* the overlaid text TEXT has both bboxes
//! containing a span's centroid — and the same line emits in two blocks (the finance_55/56/57
//! duplication).
//!
//! **The loose-centroid retry.** A below-baseline glyph — an underscore's tight ink is ~1 px tall
//! and sits 2-3 px BELOW the baseline — can clear a tightly-cropped region's bottom edge by more
//! than the slack, orphaning a char that is typographically on the region's last line. rfc1002 §6
//! `NAME_SERVICE_UDP_PORT` is the fingerprint: the underscores orphan and the region renders
//! `NAMESERVICEUDPPORT`. The retry uses the LOOSE (font-cell) centroid, which is baseline-anchored
//! and identical for every glyph on a line.
//!
//! Only the ORPHANED case retries, which is what makes the retry safe: a char the tight centroid
//! already placed cannot move, so no existing assignment changes.

use pyo3::prelude::*;

use crate::pdf::layout::bbox::HERON_CENTROID_SLACK_PX;
use crate::pdf::parse::parse_types::TextToken;

type Bbox = (f64, f64, f64, f64);

/// Index of the first region whose padded bbox contains `(cx, cy)`, or `None`.
fn region_for_centroid(regions: &[Bbox], cx: f64, cy: f64) -> Option<usize> {
    let s = HERON_CENTROID_SLACK_PX;
    regions
        .iter()
        .position(|&(rl, rt, rr, rb)| rl - s <= cx && cx <= rr + s && rt - s <= cy && cy <= rb + s)
}

fn centroid(b: Bbox) -> (f64, f64) {
    ((b.0 + b.2) / 2.0, (b.1 + b.3) / 2.0)
}

/// Region index per char (`-1` = orphan): the tight centroid first, then the loose (baseline
/// anchored) centroid as the below-baseline fallback.
pub(crate) fn assign_chars_to_regions(
    regions: &[Bbox],
    boxes: &[(Bbox, Option<Bbox>)],
) -> Vec<i64> {
    boxes
        .iter()
        .map(|&(tight, loose)| {
            let (cx, cy) = centroid(tight);
            match region_for_centroid(regions, cx, cy) {
                Some(i) => i as i64,
                None => loose
                    .and_then(|lb| {
                        let (lx, ly) = centroid(lb);
                        region_for_centroid(regions, lx, ly)
                    })
                    .map_or(-1, |i| i as i64),
            }
        })
        .collect()
}

/// Region index per OCR span (`-1` = unclaimed) by span centroid.
pub(crate) fn assign_spans_to_regions(regions: &[Bbox], span_bboxes: &[Bbox]) -> Vec<i64> {
    span_bboxes
        .iter()
        .map(|&b| {
            let (cx, cy) = centroid(b);
            region_for_centroid(regions, cx, cy).map_or(-1, |i| i as i64)
        })
        .collect()
}

/// Per-char region assignment: `region_index` per char, `-1` for an orphan.
///
/// Returns indices rather than the grouped tokens so the typed `TextToken`s never cross the
/// boundary — the caller buckets them.
#[pyfunction]
pub(crate) fn partition_chars_by_region(
    py: Python<'_>,
    regions: Vec<Bbox>,
    chars: Vec<Bound<'_, PyAny>>,
) -> PyResult<Vec<i64>> {
    let boxes: Vec<(Bbox, Option<Bbox>)> = chars
        .iter()
        .map(|c| {
            let t = c.cast::<TextToken>()?.get();
            Ok((t.bbox, t.bbox_loose))
        })
        .collect::<PyResult<_>>()?;
    Ok(py.detach(move || assign_chars_to_regions(&regions, &boxes)))
}

#[pyfunction]
pub(crate) fn partition_spans_by_region(
    py: Python<'_>,
    regions: Vec<Bbox>,
    span_bboxes: Vec<Bbox>,
) -> Vec<i64> {
    py.detach(move || assign_spans_to_regions(&regions, &span_bboxes))
}

#[pyfunction]
pub(crate) fn count_chars_in_bboxes(
    py: Python<'_>,
    chars: Vec<Bound<'_, PyAny>>,
    bboxes: Vec<Bbox>,
) -> PyResult<usize> {
    let char_boxes: Vec<Bbox> = chars
        .iter()
        .map(|c| Ok(c.cast::<TextToken>()?.get().bbox))
        .collect::<PyResult<_>>()?;
    Ok(py.detach(move || {
        char_boxes
            .into_iter()
            .filter(|&cb| {
                let (cx, cy) = centroid(cb);
                bboxes
                    .iter()
                    .any(|&(l, t, r, b)| l <= cx && cx <= r && t <= cy && cy <= b)
            })
            .count()
    }))
}
