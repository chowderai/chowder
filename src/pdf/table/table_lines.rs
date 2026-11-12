//! Table-line font signals, separators and TATR-band alignment for `pipeline.rs`.

use pyo3::prelude::*;

use crate::pdf::parse::parse_types::{Seq, TextLine};

type Bbox = (f64, f64, f64, f64);

/// Typography distinguishes two lines only when both carry a known, differing
/// weight or font name. Shared by stream-order and detected-row-band merging.
pub(super) fn typography_distinct(
    weights: &[Option<i64>],
    names: &[Option<String>],
    a: usize,
    b: usize,
) -> bool {
    matches!((weights[a], weights[b]), (Some(x), Some(y)) if x != y)
        || matches!((&names[a], &names[b]), (Some(x), Some(y)) if x != y)
}

/// `(modal font_weight, modal font_name)` over a line's tokens, ignoring tokens whose field is
/// `None` (or an empty font name). Ties resolve to the first-seen value, as `Counter.most_common`
/// did.
pub(crate) fn dominant_font(py: Python<'_>, line: &TextLine) -> (Option<i64>, Option<String>) {
    let mut weights: Vec<i64> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for tok in line.tokens.iter() {
        let t = tok.bind(py).get();
        if let Some(w) = t.font_weight {
            weights.push(w);
        }
        if let Some(n) = &t.font_name {
            if !n.is_empty() {
                names.push(n.clone());
            }
        }
    }
    (most_common(&weights), most_common(&names))
}

fn most_common<T: Clone + std::hash::Hash + Eq>(items: &[T]) -> Option<T> {
    let mut counts: std::collections::HashMap<&T, usize> = std::collections::HashMap::new();
    let mut order: Vec<&T> = Vec::new();
    for item in items {
        if !counts.contains_key(item) {
            order.push(item);
        }
        *counts.entry(item).or_insert(0) += 1;
    }
    let mut best: Option<&T> = None;
    let mut best_count = 0usize;
    for item in order {
        let c = counts[item];
        if c > best_count {
            best_count = c;
            best = Some(item);
        }
    }
    best.cloned()
}

/// Row separators from text-line bboxes (in their given order): the midpoint between consecutive
/// lines' y-extents, always including the table top and bottom, sorted and deduplicated.
pub(crate) fn row_separators(bboxes: &[Bbox], table_top: f64, table_bottom: f64) -> Vec<f64> {
    if bboxes.is_empty() {
        return vec![table_top, table_bottom];
    }
    let mut seps: Vec<f64> = vec![table_top];
    for pair in bboxes.windows(2) {
        let mid = (pair[0].3 + pair[1].1) / 2.0;
        if table_top < mid && mid < table_bottom {
            seps.push(mid);
        }
    }
    seps.push(table_bottom);
    seps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    seps.dedup_by(|a, b| a.to_bits() == b.to_bits());
    seps
}

/// Align merged lines to confident TATR row bands when the line count matches the band count and
/// consecutive lines overlap vertically. Otherwise the lines pass through unchanged (same handles).
pub(crate) fn snap_to_bands(
    py: Python<'_>,
    merged_lines: &[Py<TextLine>],
    row_bboxes: &[Bbox],
) -> PyResult<Vec<Py<TextLine>>> {
    let unchanged = || {
        merged_lines
            .iter()
            .map(|l| l.clone_ref(py))
            .collect::<Vec<_>>()
    };
    if merged_lines.len() != row_bboxes.len() || row_bboxes.len() < 2 {
        return Ok(unchanged());
    }
    let bboxes: Vec<Bbox> = merged_lines.iter().map(|l| l.bind(py).get().bbox).collect();
    let mut order: Vec<usize> = (0..merged_lines.len()).collect();
    order.sort_by(|&a, &b| {
        bboxes[a]
            .1
            .partial_cmp(&bboxes[b].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let overlaps = order.windows(2).any(|w| bboxes[w[0]].3 > bboxes[w[1]].1);
    if !overlaps {
        return Ok(unchanged());
    }
    let mut bands = row_bboxes.to_vec();
    bands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::with_capacity(order.len());
    for (slot, &i) in order.iter().enumerate() {
        let line = merged_lines[i].bind(py).get();
        let band = bands[slot];
        out.push(Py::new(
            py,
            TextLine {
                bbox: (line.bbox.0, band.1, line.bbox.2, band.3),
                chars: Seq::new(line.chars.to_vec()),
                tokens: Seq::new(line.tokens.iter().map(|t| t.clone_ref(py)).collect()),
            },
        )?);
    }
    Ok(out)
}
