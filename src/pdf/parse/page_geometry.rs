//! Assembly-stage geometry predicates.
//!
//! Small functions `_build_blocks` leans on. Each is pure over bboxes and angles, so they move
//! together rather than one at a time.
//!
//! ## The rotated-char run split is a union-find, and it has to be
//!
//! `rotated_char_runs` groups chars of one rotation bucket into spatially contiguous runs. It is
//! transitive by construction: A near B and B near C puts all three in one run even when A and C
//! are far apart — which is what a line of rotated text IS. A pairwise "near enough" grouping
//! without the union would split a long vertical label wherever two glyphs happened to sit further
//! apart than the threshold.
//!
//! The threshold is the MEDIAN glyph extent times a factor, not a fixed pixel count, so it scales
//! with the font instead of breaking on small or large text.

use pyo3::prelude::*;

use crate::pdf::assembly::labels::{label_value, TEXT_LABEL_KINDS};
use crate::pdf::parse::parse_types::{LayoutDetection, TextLine, TextToken};

type Bbox = (f64, f64, f64, f64);

/// Union of the chars' tight bboxes, or `None` for an empty input.
#[pyfunction]
pub(crate) fn tight_bbox_of_chars(py: Python<'_>, chars: Vec<Py<TextToken>>) -> Option<Bbox> {
    tokens_bbox(py, &chars)
}

pub(crate) fn tokens_bbox(py: Python<'_>, chars: &[Py<TextToken>]) -> Option<Bbox> {
    chars
        .iter()
        .map(|c| c.bind(py).get().bbox)
        .reduce(|(al, at, ar, ab), (l, t, r, b)| (al.min(l), at.min(t), ar.max(r), ab.max(b)))
}

/// Whether either dimension is at or below `max_dim_px` — a hairline or zero-area rect.
#[pyfunction]
pub(crate) fn is_degenerate_bbox(bbox: Bbox, max_dim_px: f64) -> bool {
    let (l, t, r, b) = bbox;
    (r - l) <= max_dim_px || (b - t) <= max_dim_px
}

/// Smallest absolute deviation of `angle` (radians) from horizontal, normalized into `[0, π]`.
///
/// Python's `%` on floats returns a result with the SIGN OF THE DIVISOR, so a negative angle wraps
/// into `[0, 2π)`. Rust's `%` keeps the sign of the dividend, so this uses `rem_euclid` — the
/// difference is the whole behaviour for any clockwise-rotated glyph.
#[pyfunction]
pub(crate) fn deviation_from_horizontal(angle: f64) -> f64 {
    let mut a = angle.rem_euclid(2.0 * std::f64::consts::PI);
    if a > std::f64::consts::PI {
        a -= 2.0 * std::f64::consts::PI;
    }
    a.abs()
}

/// Spatially contiguous runs of boxes by single-linkage: two boxes join when both their x-gap and
/// y-gap are at most `gap_factor` times the median char extent. Groups come back in first-seen
/// order with members in input order.
pub(crate) fn run_groups(boxes: &[Bbox], gap_factor: f64) -> Vec<Vec<usize>> {
    let n = boxes.len();
    if n <= 1 {
        return if n == 1 { vec![vec![0]] } else { Vec::new() };
    }
    let mut extents: Vec<f64> = boxes
        .iter()
        .map(|&(l, t, r, b)| (r - l).max(b - t))
        .collect();
    extents.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = extents[extents.len() / 2];
    let max_gap = if median == 0.0 { 1.0 } else { median } * gap_factor;
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for i in 0..n {
        let (li, ti, ri, bi) = boxes[i];
        for (j, &(lj, tj, rj, bj)) in boxes.iter().enumerate().skip(i + 1) {
            let gap_x = (li.max(lj) - ri.min(rj)).max(0.0);
            let gap_y = (ti.max(tj) - bi.min(bj)).max(0.0);
            if gap_x <= max_gap && gap_y <= max_gap {
                let (ri_, rj_) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri_] = rj_;
            }
        }
    }
    let mut order: Vec<usize> = Vec::new();
    let mut runs: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for idx in 0..n {
        let root = find(&mut parent, idx);
        runs.entry(root).or_insert_with(|| {
            order.push(root);
            Vec::new()
        });
        runs.get_mut(&root).expect("inserted above").push(idx);
    }
    order
        .into_iter()
        .map(|root| runs.remove(&root).expect("inserted above"))
        .collect()
}

/// `_has_minimum_readable_chars`: at least `minimum` chars that survived pdfium sanitization.
#[pyfunction]
pub(crate) fn has_minimum_readable_chars(
    py: Python<'_>,
    chars: Vec<Py<TextToken>>,
    minimum: i64,
) -> bool {
    if minimum <= 0 {
        return true;
    }
    let mut count: i64 = 0;
    for c in &chars {
        if c.bind(py).get().sanitized {
            continue;
        }
        count += 1;
        if count >= minimum {
            return true;
        }
    }
    false
}

/// `_is_redundant_to_layout_text`: whether at least `min_count` text-kind layout regions have
/// their centroid inside `rect`; such a bitmap rect is decoration behind text, not a picture.
#[pyfunction]
pub(crate) fn is_redundant_to_layout_text(
    py: Python<'_>,
    rect: Bbox,
    detections: Vec<Py<LayoutDetection>>,
    min_count: usize,
) -> PyResult<bool> {
    let mut text_region_bboxes: Vec<Bbox> = Vec::with_capacity(detections.len());
    for det in &detections {
        let d = det.bind(py).get();
        if TEXT_LABEL_KINDS.contains(&label_value(py, &d.label)?.as_str()) {
            text_region_bboxes.push(d.bbox);
        }
    }
    Ok(redundant_to_text_regions(
        rect,
        &text_region_bboxes,
        min_count,
    ))
}

pub(crate) fn redundant_to_text_regions(
    rect: Bbox,
    text_region_bboxes: &[Bbox],
    min_count: usize,
) -> bool {
    let (rl, rt, rr, rb) = rect;
    let mut count = 0usize;
    for &(dl, dt, dr, db) in text_region_bboxes {
        let cx = (dl + dr) / 2.0;
        let cy = (dt + db) / 2.0;
        if rl <= cx && cx <= rr && rt <= cy && cy <= rb {
            count += 1;
            if count >= min_count {
                return true;
            }
        }
    }
    false
}

type WeightSignal = (Option<i64>, Option<String>);

struct LineStyleInputs {
    heights: Vec<Option<f64>>,
    weights: Vec<WeightSignal>,
    /// Ranked weight at the line's left and right edges, where a paragraph continues or breaks
    /// ([`crate::pdf::layout::font_weight::edge_weights`]). `None` for non-horizontal lines,
    /// whose x extremes are not reading-order edges.
    head: Option<i64>,
    tail: Option<i64>,
}

fn line_style_inputs(py: Python<'_>, l: &TextLine) -> LineStyleInputs {
    let mut heights = Vec::with_capacity(l.tokens.len());
    let mut weights = Vec::with_capacity(l.tokens.len());
    let mut edge_chars: Vec<crate::pdf::layout::font_weight::EdgeChar> = Vec::new();
    let mut horizontal = true;
    for tok in l.tokens.iter() {
        let t = tok.bind(py).get();
        heights.push(t.bbox_loose.map(|(_, lt, _, lb)| lb - lt));
        weights.push((t.font_weight, t.font_name.clone()));
        if t.angle.abs() > 1e-3 {
            horizontal = false;
        }
        if t.text.chars().any(char::is_alphanumeric) {
            let (left, top, right, bottom) = t.bbox;
            let height = t.bbox_loose.map_or(bottom - top, |(_, lt, _, lb)| lb - lt);
            edge_chars.push((
                left,
                right,
                height,
                crate::pdf::layout::font_weight::ranked_weight(
                    t.font_weight,
                    t.font_name.as_deref(),
                ),
            ));
        }
    }
    let (head, tail) = if horizontal {
        crate::pdf::layout::font_weight::edge_weights(&edge_chars)
    } else {
        (None, None)
    };
    LineStyleInputs {
        heights,
        weights,
        head,
        tail,
    }
}

/// `_line_style_changed`: a font-size ratio at or above `min_size_ratio`, or a weight step at or
/// above `min_weight_step`, between two lines. The weight step is judged by
/// [`crate::pdf::layout::font_weight::weight_step_breaks`]: it must hold between the lines'
/// dominant weights and at the join, with italic suppression when the heavier line is italic and both weights are
/// below Semibold. An upright Medium heading above italic Book body can still break.
pub(crate) fn line_style_changed_between(
    py: Python<'_>,
    prev: &TextLine,
    curr: &TextLine,
    min_size_ratio: f64,
    min_weight_step: i64,
) -> bool {
    let a = line_style_inputs(py, prev);
    let b = line_style_inputs(py, curr);
    let a_size = crate::pdf::layout::heading_score::line_size_from_loose(&a.heights);
    let b_size = crate::pdf::layout::heading_score::line_size_from_loose(&b.heights);
    if let (Some(a), Some(b)) = (a_size, b_size) {
        if a > 0.0 && b > 0.0 && a.max(b) / a.min(b) >= min_size_ratio {
            return true;
        }
    }
    let italic = |ws: &[WeightSignal]| {
        crate::pdf::layout::font_weight::mostly_italic(ws.iter().map(|(_, n)| n.as_deref()))
    };
    // A line with no weight signal draws no weight step.
    let (Some(a_dominant), Some(b_dominant)) = (
        crate::pdf::layout::heading_score::line_weight_from_tokens(&a.weights),
        crate::pdf::layout::heading_score::line_weight_from_tokens(&b.weights),
    ) else {
        return false;
    };
    crate::pdf::layout::font_weight::weight_step_breaks(
        crate::pdf::layout::font_weight::LineWeight {
            dominant: a_dominant,
            edge: a.tail,
            italic: italic(&a.weights),
        },
        crate::pdf::layout::font_weight::LineWeight {
            dominant: b_dominant,
            edge: b.head,
            italic: italic(&b.weights),
        },
        min_weight_step,
    )
}

#[pyfunction]
#[pyo3(signature = (prev, curr, min_size_ratio = 1.2, min_weight_step = 100))]
pub(crate) fn line_style_changed(
    py: Python<'_>,
    prev: &Bound<'_, TextLine>,
    curr: &Bound<'_, TextLine>,
    min_size_ratio: f64,
    min_weight_step: i64,
) -> bool {
    line_style_changed_between(py, prev.get(), curr.get(), min_size_ratio, min_weight_step)
}

/// `_cluster_lines_to_paragraphs`: lines sorted by (top, left) and split where the vertical gap
/// exceeds `gap_factor` times the median line height or the style changes. Returns the clusters
/// as line handles.
pub(crate) fn cluster_lines_to_paragraphs(
    py: Python<'_>,
    lines: &[Py<TextLine>],
) -> PyResult<Vec<Vec<Py<TextLine>>>> {
    cluster_lines_with(py, lines, 1.5, 1.2, 100)
}

pub(crate) fn cluster_lines_with(
    py: Python<'_>,
    lines: &[Py<TextLine>],
    gap_factor: f64,
    min_size_ratio: f64,
    min_weight_step: i64,
) -> PyResult<Vec<Vec<Py<TextLine>>>> {
    let groups = cluster_indices(py, lines, gap_factor, min_size_ratio, min_weight_step);
    Ok(groups
        .into_iter()
        .map(|g| g.into_iter().map(|i| lines[i].clone_ref(py)).collect())
        .collect())
}

fn cluster_indices(
    py: Python<'_>,
    lines: &[Py<TextLine>],
    gap_factor: f64,
    min_size_ratio: f64,
    min_weight_step: i64,
) -> Vec<Vec<usize>> {
    if lines.is_empty() {
        return Vec::new();
    }
    let bboxes: Vec<Bbox> = lines.iter().map(|l| l.bind(py).get().bbox).collect();
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| {
        (bboxes[a].1, bboxes[a].0)
            .partial_cmp(&(bboxes[b].1, bboxes[b].0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut heights: Vec<f64> = order
        .iter()
        .map(|&i| bboxes[i])
        .filter(|b| b.3 > b.1)
        .map(|b| b.3 - b.1)
        .collect();
    if heights.is_empty() {
        return vec![order];
    }
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let threshold = gap_factor * heights[heights.len() / 2];
    let mut clusters: Vec<Vec<usize>> = vec![vec![order[0]]];
    for &i in &order[1..] {
        let prev = *clusters
            .last()
            .expect("seeded above")
            .last()
            .expect("non-empty");
        let gap = bboxes[i].1 - bboxes[prev].3;
        let styled = line_style_changed_between(
            py,
            lines[prev].bind(py).get(),
            lines[i].bind(py).get(),
            min_size_ratio,
            min_weight_step,
        );
        if gap > threshold || styled {
            clusters.push(vec![i]);
        } else {
            clusters.last_mut().expect("seeded above").push(i);
        }
    }
    clusters
}

#[pyfunction]
#[pyo3(name = "cluster_lines_to_paragraphs", signature = (lines, gap_factor = 1.5, min_size_ratio = 1.2, min_weight_step = 100))]
pub(crate) fn cluster_lines_to_paragraphs_py(
    py: Python<'_>,
    lines: Vec<Py<TextLine>>,
    gap_factor: f64,
    min_size_ratio: f64,
    min_weight_step: i64,
) -> PyResult<Vec<Vec<Py<TextLine>>>> {
    cluster_lines_with(py, &lines, gap_factor, min_size_ratio, min_weight_step)
}
