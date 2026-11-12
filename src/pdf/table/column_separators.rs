//! Table column-separator derivation. Pure geometry over TATR column bboxes and per-line char
//! positions: the TATR column left/right edges, the per-line `(char_left, char_right,
//! is_leader_dot)` triples, and config go in; the validated separator x-positions come out. The
//! leader-dot decision (which needs the token text) is made in `pipeline.rs`.

/// `_stretch_outermost_columns` on the reduced (left, right) edges: snap the leftmost column's left to
/// `table_left` and the rightmost column's right to `table_right`. First-index tie-break (the first extremal
/// element wins, as `min`/`max` did).
pub(crate) fn stretch_outermost(
    lefts: &mut [f64],
    rights: &mut [f64],
    table_left: f64,
    table_right: f64,
) {
    if lefts.is_empty() {
        return;
    }
    let mut min_left_idx = 0;
    for i in 1..lefts.len() {
        if lefts[i] < lefts[min_left_idx] {
            min_left_idx = i;
        }
    }
    let mut max_right_idx = 0;
    for i in 1..rights.len() {
        if rights[i] > rights[max_right_idx] {
            max_right_idx = i;
        }
    }
    lefts[min_left_idx] = table_left;
    rights[max_right_idx] = table_right;
}

/// `_cluster_values`: greedy 1-D clustering; each cluster → mean of its members.
fn cluster_values(values: &[f64], tolerance: f64) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut clusters: Vec<Vec<f64>> = vec![vec![sorted[0]]];
    for &v in &sorted[1..] {
        let last = *clusters.last().unwrap().last().unwrap();
        if v - last <= tolerance {
            clusters.last_mut().unwrap().push(v);
        } else {
            clusters.push(vec![v]);
        }
    }
    clusters
        .iter()
        .map(|c| c.iter().sum::<f64>() / c.len() as f64)
        .collect()
}

/// `_build_column_separators`: TATR column bboxes → a gap-free separator sequence tiling
/// `[table_left, table_right]`.
pub(crate) fn build_column_separators(
    lefts: &[f64],
    rights: &[f64],
    table_left: f64,
    table_right: f64,
    tolerance: f64,
) -> Vec<f64> {
    if lefts.is_empty() {
        return vec![table_left, table_right];
    }
    let mut edges: Vec<f64> = Vec::with_capacity(lefts.len() * 2 + 2);
    edges.extend_from_slice(lefts);
    edges.extend_from_slice(rights);
    let mut edges: Vec<f64> = edges
        .into_iter()
        .filter(|&e| table_left - tolerance <= e && e <= table_right + tolerance)
        .collect();
    edges.push(table_left);
    edges.push(table_right);

    let mut seps = cluster_values(&edges, tolerance);
    if seps.len() < 2 {
        return vec![table_left, table_right];
    }
    let n = seps.len();
    seps[0] = table_left;
    seps[n - 1] = table_right;
    seps
}

/// One char's separator-relevant geometry: `(left, right, is_leader_dot)`.
pub(crate) type CharPos = (f64, f64, bool);

/// True iff any char's x-center falls in `[left, right)` (uses ALL chars, dots included).
fn column_has_content(lines: &[Vec<CharPos>], left: f64, right: f64) -> bool {
    for line in lines {
        for &(cl, cr, _) in line {
            let cx = (cl + cr) / 2.0;
            if left <= cx && cx < right {
                return true;
            }
        }
    }
    false
}

/// `_validate_column_separators`: drop separators unjustified by text continuity (crossing vote +
/// intra-word veto + empty-column check). Always keeps the first + last (table edges).
pub(crate) fn validate_column_separators(
    col_seps: &[f64],
    lines: &[Vec<CharPos>],
    min_lines_with_gap_frac: f64,
    gap_threshold_px: f64,
    skip_leader_dots: bool,
    reject_intra_word_separators: bool,
) -> Vec<f64> {
    if col_seps.len() <= 2 || lines.is_empty() {
        return col_seps.to_vec();
    }
    // content_chars: dot-leader filler dropped from the crossing vote when skip_leader_dots.
    let content: Vec<Vec<(f64, f64)>> = lines
        .iter()
        .map(|line| {
            line.iter()
                .filter(|&&(_, _, is_dot)| !(skip_leader_dots && is_dot))
                .map(|&(l, r, _)| (l, r))
                .collect()
        })
        .collect();

    let mut valid: Vec<f64> = vec![col_seps[0]];
    let n = col_seps.len();
    for i in 1..n - 1 {
        let sep = col_seps[i];
        let mut n_gap = 0usize;
        let mut n_crossing = 0usize;
        let mut n_intra_word_cross = 0usize;
        for chars in &content {
            let mut crossing = false;
            let mut left_max_right: Option<f64> = None;
            let mut right_min_left: Option<f64> = None;
            for &(cl, cr) in chars {
                if cl < sep && sep < cr {
                    crossing = true;
                    break;
                }
                if cr <= sep && left_max_right.is_none_or(|lmr| cr > lmr) {
                    left_max_right = Some(cr);
                }
                if cl >= sep && right_min_left.is_none_or(|rml| cl < rml) {
                    right_min_left = Some(cl);
                }
            }
            if crossing {
                n_crossing += 1;
            } else if let (Some(lmr), Some(rml)) = (left_max_right, right_min_left) {
                if rml - lmr >= gap_threshold_px {
                    n_gap += 1;
                } else {
                    n_crossing += 1;
                    n_intra_word_cross += 1;
                }
            }
        }

        let total = n_gap + n_crossing;
        if total > 0 && (n_gap as f64 / total as f64) < min_lines_with_gap_frac {
            continue;
        }
        if reject_intra_word_separators && n_intra_word_cross > 0 && n_gap <= n_crossing {
            continue;
        }
        if !column_has_content(lines, *valid.last().unwrap(), sep) {
            continue;
        }
        if !column_has_content(lines, sep, col_seps[i + 1]) {
            continue;
        }
        valid.push(sep);
    }
    valid.push(col_seps[n - 1]);
    valid
}

/// Phase A end to end: stretch the outermost TATR columns to the table edges, cluster the column
/// edges into separators, and (optionally) validate them against the text. `line_chars` is one
/// `(left, right, is_leader_dot)` per char per line.
#[allow(clippy::too_many_arguments)]
pub(crate) fn derive(
    col_lefts: &[f64],
    col_rights: &[f64],
    table_left: f64,
    table_right: f64,
    tolerance: f64,
    validate: bool,
    line_chars: &[Vec<CharPos>],
    min_lines_with_gap_frac: f64,
    gap_threshold_px: f64,
    skip_leader_dots: bool,
    reject_intra_word_separators: bool,
) -> Vec<f64> {
    if col_lefts.is_empty() {
        return vec![table_left, table_right];
    }
    let mut lefts = col_lefts.to_vec();
    let mut rights = col_rights.to_vec();
    stretch_outermost(&mut lefts, &mut rights, table_left, table_right);
    let col_seps = build_column_separators(&lefts, &rights, table_left, table_right, tolerance);
    if validate {
        validate_column_separators(
            &col_seps,
            line_chars,
            min_lines_with_gap_frac,
            gap_threshold_px,
            skip_leader_dots,
            reject_intra_word_separators,
        )
    } else {
        col_seps
    }
}
