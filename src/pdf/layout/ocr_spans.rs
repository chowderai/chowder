//! OCR-span placement, row grouping and text joining.
//!
//! Drop spans intersecting pdfium chars to avoid duplicating the text layer. The nested
//! scan is small at typical page sizes (thousands of chars, tens of OCR spans).
//!
//! Group rows by vertical overlap of at least half the smaller span height; sorting by
//! raw y alone scrambles spans with sub-pixel baseline noise. Visit top-first, order rows
//! by their topmost member and spans by left edge.
//!
//! Join with py_strip so Python's C0 separators (U+001C–U+001F) are removed as well as
//! Unicode whitespace; Rust trim alone would change rendered content.

use pyo3::prelude::*;

use crate::pdf::layout::python_text::py_strip;

/// A bbox as `(left, top, right, bottom)` in page-pixel coords.
type Bbox = (f64, f64, f64, f64);

/// Whether two bboxes overlap with a strictly positive area.
fn intersects(a: Bbox, b: Bbox) -> bool {
    a.0 < b.2 && a.2 > b.0 && a.1 < b.3 && a.3 > b.1
}

/// Indices of the spans to KEEP — those whose page bbox hits no pdfium char.
///
/// Spans arrive in CROP coords and are offset by `(ox, oy)` (the target's top-left) before the
/// test. Returning indices rather than the spans themselves keeps the typed `OCRSpan` objects on
/// the Python side, so nothing about their model has to cross the boundary.
#[pyfunction]
pub(crate) fn filter_spans_overlapping_chars(
    span_bboxes: Vec<Bbox>,
    char_bboxes: Vec<Bbox>,
    ox: f64,
    oy: f64,
) -> Vec<usize> {
    if char_bboxes.is_empty() {
        return (0..span_bboxes.len()).collect();
    }
    span_bboxes
        .into_iter()
        .enumerate()
        .filter_map(|(i, (sl, st, sr, sb))| {
            let page = (sl + ox, st + oy, sr + ox, sb + oy);
            let hit = char_bboxes.iter().any(|&c| intersects(c, page));
            (!hit).then_some(i)
        })
        .collect()
}

/// Cluster spans into visual rows, then order rows top-to-bottom and each row left-to-right.
///
/// Returns the spans' INDICES grouped by row, so the caller keeps its `(bbox, text)` pairs.
#[pyfunction]
pub(crate) fn group_spans_into_rows(span_bboxes: Vec<Bbox>) -> Vec<Vec<usize>> {
    if span_bboxes.is_empty() {
        return Vec::new();
    }
    // Walk top-first so each row's extent is anchored by its highest span. `sort_by` is stable, so
    // equal tops keep input order — matching Python's stable `sorted`.
    let mut order: Vec<usize> = (0..span_bboxes.len()).collect();
    order.sort_by(|&a, &b| {
        span_bboxes[a]
            .1
            .partial_cmp(&span_bboxes[b].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut rows: Vec<Vec<usize>> = Vec::new();
    for i in order {
        let (_sl, st, _sr, sb) = span_bboxes[i];
        let sh = sb - st;
        let mut placed = false;
        for row in rows.iter_mut() {
            let row_top = row
                .iter()
                .map(|&j| span_bboxes[j].1)
                .fold(f64::INFINITY, f64::min);
            let row_bot = row
                .iter()
                .map(|&j| span_bboxes[j].3)
                .fold(f64::NEG_INFINITY, f64::max);
            let overlap = (sb.min(row_bot) - st.max(row_top)).max(0.0);
            let min_h = sh.min(row_bot - row_top);
            if min_h > 0.0 && overlap >= 0.5 * min_h {
                row.push(i);
                placed = true;
                break;
            }
        }
        if !placed {
            rows.push(vec![i]);
        }
    }

    rows.sort_by(|a, b| {
        let top = |row: &Vec<usize>| {
            row.iter()
                .map(|&j| span_bboxes[j].1)
                .fold(f64::INFINITY, f64::min)
        };
        top(a)
            .partial_cmp(&top(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for row in rows.iter_mut() {
        row.sort_by(|&a, &b| {
            span_bboxes[a]
                .0
                .partial_cmp(&span_bboxes[b].0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    rows
}

/// Join span texts into one block of plain text: per-span strip, single-space join, empties
/// dropped. Newlines INSIDE a span survive — pdfium sometimes groups several visual lines into one
/// text object, and collapsing them would lose that structure.
#[pyfunction]
pub(crate) fn join_text_spans(texts: Vec<String>) -> String {
    texts
        .iter()
        .map(|t| py_strip(t))
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Page-pixel bbox to PDF points — the exact inverse of the forward `px_coeffs` transform.
///
/// Both corners are inverted and RE-NORMALIZED, because a 90/270 rotation swaps which corner is
/// left/bottom: taking the transformed `(l, t)` as the new left/top would produce an inverted bbox
/// on a landscape page. Rotation 0 reduces to the plain subtract-and-flip.
///
/// Returns `(left, bottom, right, top)` — PDF points have origin BOTTOM-left, opposite to pixels.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn px_to_pt(
    bbox_px: Bbox,
    scale: f64,
    crop_l: f64,
    crop_b: f64,
    crop_w_pt: f64,
    crop_h_pt: f64,
    rotation: i64,
) -> Bbox {
    let (px_l, px_t, px_r, px_b) = bbox_px;
    let inv_scale = 1.0 / scale;
    let inv = |x_px: f64, y_px: f64| -> (f64, f64) {
        let (big_x, big_y) = (x_px * inv_scale, y_px * inv_scale);
        match rotation {
            90 => (big_y, big_x),
            180 => (crop_w_pt - big_x, big_y),
            270 => (crop_w_pt - big_y, crop_h_pt - big_x),
            _ => (big_x, crop_h_pt - big_y),
        }
    };
    let (u1, v1) = inv(px_l, px_t);
    let (u2, v2) = inv(px_r, px_b);
    (
        u1.min(u2) + crop_l,
        v1.min(v2) + crop_b,
        u1.max(u2) + crop_l,
        v1.max(v2) + crop_b,
    )
}

/// Indices of the spans whose centroid falls inside `region_bbox` (padded by `tol`), grouped into
/// reading-order rows.
///
/// Re-filters with the SAME slack the partition claimed them with. A narrower tolerance here drops
/// a slack-band span, which then re-emits as a fragmenting orphan block (#112) — the filter and the
/// claim have to agree.
#[pyfunction]
pub(crate) fn ocr_rows_for_region(
    region_bbox: Bbox,
    span_bboxes: Vec<Bbox>,
    tol: f64,
) -> Vec<Vec<usize>> {
    let (rl, rt, rr, rb) = region_bbox;
    let kept: Vec<usize> = span_bboxes
        .iter()
        .enumerate()
        .filter(|(_, &(l, t, r, b))| {
            let (cx, cy) = ((l + r) / 2.0, (t + b) / 2.0);
            rl - tol <= cx && cx <= rr + tol && rt - tol <= cy && cy <= rb + tol
        })
        .map(|(i, _)| i)
        .collect();
    let in_region: Vec<Bbox> = kept.iter().map(|&i| span_bboxes[i]).collect();
    group_spans_into_rows(in_region)
        .into_iter()
        .map(|row| row.into_iter().map(|j| kept[j]).collect())
        .collect()
}
