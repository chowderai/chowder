//! Layout postprocessing deduplication.
//!
//! Heron is DETR-style — independent queries, no inference-time NMS — so on noisy or
//! out-of-distribution layouts it emits overlapping detections. The score filter prunes the
//! low-confidence noise; this resolves what is left. Three behaviours are load-bearing and each was
//! arrived at by a specific failure, so they are reproduced exactly rather than re-derived:
//!
//! 1. **Confidence-first.** Standard NMS priority. A prior smallest-first rule dropped a
//!    high-confidence TABLE because tiny low-confidence noise detections got kept first and the
//!    TABLE intersected them.
//! 2. **Container-aware containment.** Confidence-first ALONE fails the opposite mode: heron emits
//!    a TABLE at moderate confidence and cell-level fragments inside it at slightly higher
//!    confidence, so pure conf-first keeps the fragments and drops the table they belong to. A
//!    container that mostly-contains another detection is a parent, not a competitor.
//! 3. **Sub-pixel tolerance.** Two boxes touching within float noise (heron emits adjacent line
//!    detections at y=1070.18 / y=1070.17) must not count as overlapping, or the dedup drops the
//!    second of two genuinely adjacent lines.
//!
//! The label set that counts as a container lives in Python (`_CONTAINER_LABELS`) and is passed in
//! as flags, so the policy stays in one place — this owns the geometry, not label classification.

use super::bbox::has_substantial_overlap;
use pyo3::prelude::*;
/// Minimum fraction of a child's area inside a container to count as contained.
const CONTAINMENT_RATIO: f64 = 0.8;

type BBox = (f64, f64, f64, f64);

fn a_max(x: f64, y: f64) -> f64 {
    if x > y {
        x
    } else {
        y
    }
}

fn a_min(x: f64, y: f64) -> f64 {
    if x < y {
        x
    } else {
        y
    }
}

/// Fraction of `child`'s area inside `parent`. Asymmetric on purpose — "how much of the child is
/// swallowed", not symmetric IoU. Zero for a degenerate child.
fn intersection_over_self(child: BBox, parent: BBox) -> f64 {
    let (cl, ct, cr, cb) = child;
    let (pl, pt, pr, pb) = parent;
    let iw = (a_min(cr, pr) - a_max(cl, pl)).max(0.0);
    let ih = (a_min(cb, pb) - a_max(ct, pt)).max(0.0);
    let child_area = (cr - cl).max(0.0) * (cb - ct).max(0.0);
    if child_area <= 0.0 {
        return 0.0;
    }
    iw * ih / child_area
}

/// Which of `boxes` survive the dedup, as indices into the input.
///
/// `is_container[i]` says whether detection `i` carries a container label — classification stays in
/// Python. Input order is the caller's; this sorts by descending confidence with a STABLE sort, so
/// equal-confidence detections keep their original relative order exactly as Python's `sorted` does
/// (an unstable sort would silently reorder them and change which one is kept).
#[pyfunction]
pub(crate) fn dedupe_layout_indices(
    py: Python<'_>,
    boxes: Vec<BBox>,
    confidences: Vec<f64>,
    is_container: Vec<bool>,
) -> Vec<usize> {
    py.detach(move || {
        let n = boxes.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            confidences[b]
                .partial_cmp(&confidences[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut kept: Vec<usize> = Vec::new();
        for &d in &order {
            let mut conflict = false;
            for &k in &kept {
                if !has_substantial_overlap(boxes[d], boxes[k]) {
                    continue;
                }
                let d_in_k = intersection_over_self(boxes[d], boxes[k]) >= CONTAINMENT_RATIO;
                let k_in_d = intersection_over_self(boxes[k], boxes[d]) >= CONTAINMENT_RATIO;
                // Two container detections where one is mostly inside the other: heron emitting a
                // TABLE plus a lower-confidence sub-TABLE over its bottom half. Both surviving
                // renders the table twice — drop the later (lower-confidence) one.
                if is_container[d] && is_container[k] && (d_in_k || k_in_d) {
                    conflict = true;
                    break;
                }
                // Container + non-container: the container swallows cell content, which TATR
                // rediscovers at cell resolution. Not a conflict — pass 2 cleans it up.
                if (is_container[k] && d_in_k) || (is_container[d] && k_in_d) {
                    continue;
                }
                conflict = true;
                break;
            }
            if !conflict {
                kept.push(d);
            }
        }

        // Pass 2: drop non-container detections mostly-contained by a kept container. They are the
        // container's cells; keeping both double-counts the cell text in the output.
        let containers: Vec<usize> = kept.iter().copied().filter(|&i| is_container[i]).collect();
        if containers.is_empty() {
            return kept;
        }
        kept.into_iter()
            .filter(|&d| {
                is_container[d]
                    || !containers
                        .iter()
                        .any(|&c| intersection_over_self(boxes[d], boxes[c]) >= CONTAINMENT_RATIO)
            })
            .collect()
    })
}
