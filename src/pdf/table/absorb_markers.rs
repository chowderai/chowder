//! Marker-only-row absorption for table grids: the heuristic that folds a thin orphan row whose
//! only content is a short col-0 marker (`(1)`, `(2)`) into the row above. Pure geometry + string
//! length over the per-row heights, the col-0 texts, and a per-row "other columns non-empty" flag;
//! the result is the list of `(row, new_col0_text)` changes to apply (only col-0 entries move). The
//! stripped-merge accumulation into the target row is tracked here so a chain of markers folds into
//! the same anchor.

use std::collections::HashSet;

const MARKER_ROW_HEIGHT_FRAC: f64 = 0.5;
const MAX_MARKER_TEXT_LEN: usize = 8;

pub(crate) fn absorb(
    row_heights: &[f64],
    col0_texts: &[String],
    other_nonempty: &[bool],
) -> Vec<(usize, String)> {
    let n_rows = row_heights.len();
    if n_rows < 2 {
        return Vec::new();
    }
    let mut sorted_h = row_heights.to_vec();
    sorted_h.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_h = sorted_h[sorted_h.len() / 2];
    if median_h <= 0.0 {
        return Vec::new();
    }
    let height_threshold = MARKER_ROW_HEIGHT_FRAC * median_h;

    // `stripped0[i]` = the CURRENT stripped col-0 text of row i (updated when it becomes a target).
    let mut stripped0: Vec<String> = col0_texts.iter().map(|t| t.trim().to_string()).collect();
    let mut absorbed: HashSet<usize> = HashSet::new();
    let mut changes: Vec<(usize, String)> = Vec::new();

    for i in 1..n_rows {
        if row_heights[i] >= height_threshold {
            continue;
        }
        let marker = stripped0[i].clone();
        if marker.is_empty() || marker.chars().count() > MAX_MARKER_TEXT_LEN {
            continue;
        }
        if other_nonempty[i] {
            continue;
        }
        let mut prev = i - 1;
        while absorbed.contains(&prev) && prev > 0 {
            prev -= 1;
        }
        if absorbed.contains(&prev) {
            continue;
        }
        let prev_text = &stripped0[prev];
        let merged = if prev_text.is_empty() {
            marker.clone()
        } else {
            format!("{prev_text} {marker}")
        };
        stripped0[prev] = merged.clone();
        changes.push((prev, merged));
        stripped0[i] = String::new();
        changes.push((i, String::new()));
        absorbed.insert(i);
    }
    changes
}
