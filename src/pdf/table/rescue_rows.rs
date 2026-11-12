//! Row-boundary computation for under-segmented merged text lines: the heuristic that decides
//! where a line should be split at TATR row boundaries. Pure geometry over the text-line and
//! TATR-row y-extents (+ confidences); the validated split boundaries come back, empty meaning "no
//! rescue". The per-line split + char partition is in `pipeline.rs`.

pub(crate) struct Boundary {
    pub position: f64,
    pub previous_center: f64,
    pub next_center: f64,
}

/// Validated TATR row boundaries that lie in a real gap between text-lines. Mirrors the boundary
/// loop of `rescue_undersegmented_merged_lines`. Empty → no rescue (Python leaves the lines as-is).
pub(crate) fn boundaries(
    text_line_tb: &[(f64, f64)],
    row_tb: &[(f64, f64)],
    row_confs: &[f64],
    row_confidence_threshold: f64,
    max_overlap_frac: f64,
) -> Vec<Boundary> {
    let mut rows: Vec<usize> = (0..row_tb.len())
        .filter(|&i| row_confs[i] >= row_confidence_threshold)
        .collect();
    rows.sort_by(|&a, &b| {
        row_tb[a]
            .0
            .partial_cmp(&row_tb[b].0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if rows.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..rows.len() - 1 {
        let (prev_t, prev_b) = row_tb[rows[i]];
        let (nxt_t, nxt_b) = row_tb[rows[i + 1]];
        let prev_h = prev_b - prev_t;
        if prev_h <= 0.0 {
            continue;
        }
        let overlap = (prev_b - nxt_t).max(0.0);
        if overlap / prev_h > max_overlap_frac {
            continue;
        }
        let b = (prev_b + nxt_t) / 2.0;
        if text_line_tb.iter().any(|&(t, bot)| t <= b && b <= bot) {
            continue;
        }
        out.push(Boundary {
            position: b,
            previous_center: (prev_t + prev_b) / 2.0,
            next_center: (nxt_t + nxt_b) / 2.0,
        });
    }
    out
}
