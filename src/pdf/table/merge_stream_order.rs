//! Content-stream-order row merging for table-row detection. Union-Find merge of consecutive
//! y-sorted text-lines gated by a per-column stream-contiguity check, plus the single-column
//! un-merge post-pass. Pure geometry + integer stream indices.
//!
//! Inputs are the y-SORTED lines (bbox + precomputed dominant font `(weight, name)`), the
//! per-stream-char `(crop-x-center, owning-line-index)`, and the column separators; the output is
//! the row GROUPS as sorted-line-index lists (pre-final-sort order). `pipeline.rs` builds the union
//! `TextLine`s and does the final top-sort; the dominant-font signal comes from `table_lines.rs`.

use std::collections::{HashMap, HashSet};

use super::table_lines::typography_distinct;

/// A consecutive-pair y-gap-to-height ratio above this splits a single-column merged group.
const GAP_WRAP_RATIO: f64 = 0.5;

/// `col_for_char`: which column a crop-x-center falls in, with sub-pixel edge clamping. `-1` = none.
fn col_for_char(cx: f64, col_seps: &[f64], tol: f64) -> i64 {
    for i in 0..col_seps.len() - 1 {
        if col_seps[i] <= cx && cx < col_seps[i + 1] {
            return i as i64;
        }
    }
    if col_seps[0] - tol <= cx && cx < col_seps[0] {
        return 0;
    }
    let last = col_seps.len() - 1;
    if col_seps[last] <= cx && cx <= col_seps[last] + tol {
        return (col_seps.len() - 2) as i64;
    }
    -1
}

struct UnionFind {
    parent: Vec<usize>,
}
impl UnionFind {
    fn new(n: usize) -> Self {
        UnionFind {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
fn merge(
    line_bboxes: &[(f64, f64, f64, f64)],
    dom_weight: &[Option<i64>],
    dom_name: &[Option<String>],
    line_col_indices: &[HashMap<i64, Vec<usize>>],
    n: usize,
) -> Vec<Vec<usize>> {
    let mut uf = UnionFind::new(n);

    let passes = |uf: &mut UnionFind, la: usize, lb: usize| -> bool {
        let ra = uf.find(la);
        let rb = uf.find(lb);
        let mut cols_indices: HashMap<i64, Vec<usize>> = HashMap::new();
        let mut cols_lines: HashMap<i64, HashSet<usize>> = HashMap::new();
        let mut cols_comp_a: HashSet<i64> = HashSet::new();
        let mut cols_comp_b: HashSet<i64> = HashSet::new();
        for li in 0..n {
            let comp = uf.find(li);
            if comp != ra && comp != rb {
                continue;
            }
            for (&ci, indices) in &line_col_indices[li] {
                cols_indices.entry(ci).or_default().extend(indices);
                cols_lines.entry(ci).or_default().insert(li);
                if comp == ra {
                    cols_comp_a.insert(ci);
                } else {
                    cols_comp_b.insert(ci);
                }
            }
        }

        let (_al, at, _ar, ab) = line_bboxes[la];
        let (_bl, bt, _br, bb) = line_bboxes[lb];

        // Structural prerequisite: shared col OR endpoint y-overlap.
        let shares_col = cols_comp_a.intersection(&cols_comp_b).next().is_some();
        if !shares_col && ab.min(bb) <= at.max(bt) {
            return false;
        }

        // Section-header rejection: A's cols a strict subset of B's + distinct typography.
        let a_cols: HashSet<i64> = line_col_indices[la].keys().copied().collect();
        let b_cols: HashSet<i64> = line_col_indices[lb].keys().copied().collect();
        if !a_cols.is_empty()
            && a_cols.is_subset(&b_cols)
            && a_cols.len() < b_cols.len()
            && typography_distinct(dom_weight, dom_name, la, lb)
        {
            return false;
        }

        // Per-column stream-contiguity over columns with 2+ lines.
        for (ci, indices) in &cols_indices {
            if cols_lines[ci].len() >= 2 {
                let mn = *indices.iter().min().unwrap();
                let mx = *indices.iter().max().unwrap();
                if mx - mn + 1 != indices.len() {
                    return false;
                }
            }
        }

        // Column-major-author guard: 2+ shared endpoint cols + a loose (> avg height) gap → reject.
        let endpoint_shared = a_cols.intersection(&b_cols).count();
        if endpoint_shared >= 2 {
            let h_a = ab - at;
            let h_b = bb - bt;
            if h_a > 0.0 && h_b > 0.0 {
                let avg_h = (h_a + h_b) / 2.0;
                let gap = bt - ab;
                if gap > avg_h {
                    return false;
                }
            }
        }
        true
    };

    for i in 0..n.saturating_sub(1) {
        if uf.find(i) != uf.find(i + 1) && passes(&mut uf, i, i + 1) {
            let ri = uf.find(i);
            let rj = uf.find(i + 1);
            uf.parent[ri] = rj;
        }
    }

    // Assemble groups in first-seen-root order (Python dict insertion order).
    let mut group_order: Vec<usize> = Vec::new();
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for li in 0..n {
        let root = uf.find(li);
        if !groups.contains_key(&root) {
            group_order.push(root);
        }
        groups.entry(root).or_default().push(li);
    }

    let mut out: Vec<Vec<usize>> = Vec::new();
    for root in group_order {
        let line_indices = &groups[&root];
        if line_indices.len() >= 2 {
            let mut cols_with_content: HashSet<i64> = HashSet::new();
            for &li in line_indices {
                cols_with_content.extend(line_col_indices[li].keys().copied());
            }
            if cols_with_content.len() <= 1 {
                let mut ordered = line_indices.clone();
                ordered.sort_by(|&a, &b| {
                    line_bboxes[a]
                        .1
                        .partial_cmp(&line_bboxes[b].1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut sub_groups: Vec<Vec<usize>> = vec![vec![ordered[0]]];
                for &m in &ordered[1..] {
                    let prev = *sub_groups.last().unwrap().last().unwrap();
                    let gap = line_bboxes[m].1 - line_bboxes[prev].3;
                    let h_prev = line_bboxes[prev].3 - line_bboxes[prev].1;
                    let h_curr = line_bboxes[m].3 - line_bboxes[m].1;
                    let avg_h = if h_prev > 0.0 && h_curr > 0.0 {
                        (h_prev + h_curr) / 2.0
                    } else {
                        h_prev.max(h_curr)
                    };
                    if avg_h > 0.0 && gap > GAP_WRAP_RATIO * avg_h {
                        sub_groups.push(vec![m]);
                    } else {
                        sub_groups.last_mut().unwrap().push(m);
                    }
                }
                out.extend(sub_groups);
                continue;
            }
        }
        out.push(line_indices.clone());
    }
    out
}

/// One stream char as the merge sees it: crop-x centre, owning sorted-line index (`-1` = none).
pub(crate) type StreamChar = (f64, i64);

/// Stream-order row merge over pre-sorted lines: bucket every stream char into its (line, column),
/// then run the per-column contiguity merge. Returns row GROUPS as sorted-line-index lists.
pub(crate) fn merge_lines(
    line_bboxes: &[(f64, f64, f64, f64)],
    dom_weight: &[Option<i64>],
    dom_name: &[Option<String>],
    stream_chars: &[StreamChar],
    col_separators: &[f64],
    grid_containment_tolerance: f64,
) -> Vec<Vec<usize>> {
    let n = line_bboxes.len();
    debug_assert!(dom_weight.len() == n && dom_name.len() == n);
    let mut line_col_indices: Vec<HashMap<i64, Vec<usize>>> = vec![HashMap::new(); n];
    for (stream_idx, &(cx, li)) in stream_chars.iter().enumerate() {
        if li == -1 {
            continue;
        }
        let ci = col_for_char(cx, col_separators, grid_containment_tolerance);
        if ci != -1 {
            line_col_indices[li as usize]
                .entry(ci)
                .or_default()
                .push(stream_idx);
        }
    }
    merge(line_bboxes, dom_weight, dom_name, &line_col_indices, n)
}
