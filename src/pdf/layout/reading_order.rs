//! XY-Cut++ reading order (arXiv:2504.10258): pre-mask cross-layout blocks,
//! recursively partition by density, then reinsert cross-modal blocks.
//!
//! Returns a permutation of input indices from pixel bboxes, title flags and page size.

use std::collections::BTreeMap;

use super::bbox::has_substantial_overlap;
use pyo3::prelude::*;

// Paper label priorities (ℒ_order); lower means higher priority.
const LABEL_CROSS_LAYOUT: i64 = 0;
const LABEL_TITLE: i64 = 1;
const LABEL_OTHER: i64 = 2;

#[derive(Clone, Copy)]
struct Cfg {
    width_mult: f64,
    min_overlaps: usize,
    density_threshold: f64,
    w_edge: f64,
    tau_overlap: f64,
}

/// Coordinate arrays indexed by ORIGINAL block index.
struct Ctx<'a> {
    l: &'a [f64],
    t: &'a [f64],
    r: &'a [f64],
    b: &'a [f64],
    is_title: &'a [bool],
}

impl Ctx<'_> {
    fn w(&self, i: usize) -> f64 {
        (self.r[i] - self.l[i]).max(0.0)
    }
    fn h(&self, i: usize) -> f64 {
        (self.b[i] - self.t[i]).max(0.0)
    }
    fn area(&self, i: usize) -> f64 {
        self.w(i) * self.h(i)
    }
    fn intersects(&self, i: usize, region: (f64, f64, f64, f64)) -> bool {
        // Region membership is inclusive of thin overlaps; unlike block/block
        // classification, rejecting them could omit a block from a partition.
        self.l[i] < region.2 && region.0 < self.r[i] && self.t[i] < region.3 && region.1 < self.b[i]
    }
    /// Titles share one semantic weight, independent of orientation. Keep the established
    /// reading-order policy; orientation still participates in the geometric matching cost.
    fn semantic_weights(label: i64) -> (f64, f64, f64, f64) {
        match label {
            LABEL_CROSS_LAYOUT => (1.0, 1.0, 0.1, 1.0),
            LABEL_TITLE => (0.2, 0.1, 1.0, 1.0),
            _ => (1.0, 1.0, 1.0, 0.1),
        }
    }
    fn classify_label(&self, i: usize) -> i64 {
        if self.is_title[i] {
            LABEL_TITLE
        } else {
            LABEL_CROSS_LAYOUT
        }
    }
}

/// Stable sort of an index slice by `(top, left)` — mirrors Python's stable `sorted(key=(y1,x1))`.
fn sort_top_left(ctx: &Ctx, idxs: &[usize]) -> Vec<usize> {
    let mut out = idxs.to_vec();
    out.sort_by(|&a, &b| {
        (ctx.t[a], ctx.l[a])
            .partial_cmp(&(ctx.t[b], ctx.l[b]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Pre-Mask predicate (Eq. 1+2): `max(w,h) > β·median ∧ overlaps ≥ cfg.min_overlaps (default 2)`.
fn is_cross_layout(
    ctx: &Ctx,
    i: usize,
    blocks: &[usize],
    length_threshold: f64,
    min_overlaps: usize,
) -> bool {
    if ctx.w(i).max(ctx.h(i)) <= length_threshold {
        return false;
    }
    let mut overlaps = 0usize;
    for &o in blocks {
        if o == i {
            continue;
        }
        if has_substantial_overlap(
            (ctx.l[i], ctx.t[i], ctx.r[i], ctx.b[i]),
            (ctx.l[o], ctx.t[o], ctx.r[o], ctx.b[o]),
        ) {
            overlaps += 1;
            if overlaps >= min_overlaps {
                return true;
            }
        }
    }
    false
}

/// Partition `blocks` into (cross_layout, column_bounded).
fn split_cross_layout(ctx: &Ctx, blocks: &[usize], cfg: Cfg) -> (Vec<usize>, Vec<usize>) {
    if blocks.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut lengths: Vec<f64> = blocks.iter().map(|&i| ctx.w(i).max(ctx.h(i))).collect();
    lengths.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_l = lengths[lengths.len() / 2];
    let threshold = cfg.width_mult * median_l;
    let mut cross = Vec::new();
    let mut other = Vec::new();
    for &i in blocks {
        if is_cross_layout(ctx, i, blocks, threshold, cfg.min_overlaps) {
            cross.push(i);
        } else {
            other.push(i);
        }
    }
    (cross, other)
}

/// `τ_d` = Σ(cross-layout area)/Σ(single-layout area).
fn paper_density(ctx: &Ctx, cross: &[usize], single: &[usize]) -> f64 {
    let cross_area: f64 = cross.iter().map(|&i| ctx.area(i)).sum();
    let single_area: f64 = single.iter().map(|&i| ctx.area(i)).sum();
    if single_area > 0.0 {
        cross_area / single_area
    } else {
        0.0
    }
}

/// Largest projected-interval gap on an axis → `(midpoint, gap)`.
fn find_largest_gap(ctx: &Ctx, blocks: &[usize], axis_x: bool) -> Option<(f64, f64)> {
    let mut intervals: Vec<(f64, f64)> = blocks
        .iter()
        .map(|&i| {
            if axis_x {
                (ctx.l[i], ctx.r[i])
            } else {
                (ctx.t[i], ctx.b[i])
            }
        })
        .collect();
    intervals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut best_gap = 0.0;
    let mut best_cut: Option<f64> = None;
    let mut running_end = intervals[0].1;
    for &(start, end) in &intervals[1..] {
        if start > running_end {
            let gap = start - running_end;
            if gap > best_gap {
                best_gap = gap;
                best_cut = Some((running_end + start) / 2.0);
            }
        }
        if end > running_end {
            running_end = end;
        }
    }
    best_cut.map(|c| (c, best_gap))
}

/// Partition by which side of `cut` each block's center falls on.
fn split_on_cut(ctx: &Ctx, blocks: &[usize], axis_x: bool, cut: f64) -> (Vec<usize>, Vec<usize>) {
    let mut a = Vec::new();
    let mut b = Vec::new();
    for &i in blocks {
        let mid = if axis_x {
            (ctx.l[i] + ctx.r[i]) / 2.0
        } else {
            (ctx.t[i] + ctx.b[i]) / 2.0
        };
        if mid < cut {
            a.push(i);
        } else {
            b.push(i);
        }
    }
    (a, b)
}

fn region_bbox(ctx: &Ctx, blocks: &[usize]) -> (f64, f64, f64, f64) {
    let l = blocks
        .iter()
        .map(|&i| ctx.l[i])
        .fold(f64::INFINITY, f64::min);
    let t = blocks
        .iter()
        .map(|&i| ctx.t[i])
        .fold(f64::INFINITY, f64::min);
    let r = blocks
        .iter()
        .map(|&i| ctx.r[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let b = blocks
        .iter()
        .map(|&i| ctx.b[i])
        .fold(f64::NEG_INFINITY, f64::max);
    (l, t, r, b)
}

/// Density-driven recursive XY-cut (DFS leaves).
fn xy_cut_recursive(ctx: &Ctx, blocks: &[usize], cfg: Cfg, cross_layout: &[usize]) -> Vec<usize> {
    if blocks.len() <= 1 {
        return blocks.to_vec();
    }
    let x_cut = find_largest_gap(ctx, blocks, true);
    let y_cut = find_largest_gap(ctx, blocks, false);
    if x_cut.is_none() && y_cut.is_none() {
        return sort_top_left(ctx, blocks);
    }
    let region = region_bbox(ctx, blocks);
    let region_cross: Vec<usize> = cross_layout
        .iter()
        .copied()
        .filter(|&i| ctx.intersects(i, region))
        .collect();
    let tau_d = paper_density(ctx, &region_cross, blocks);

    let prefer_y = tau_d > cfg.density_threshold;
    let (pref_cut, other_cut) = if prefer_y {
        (y_cut, x_cut)
    } else {
        (x_cut, y_cut)
    };
    // preferred axis if its cut exists, else the opposite axis with the other cut.
    let (chosen_axis_x, chosen_cut) = if let Some(cut) = pref_cut {
        (!prefer_y, cut)
    } else {
        (prefer_y, other_cut.expect("at least one cut exists"))
    };
    let (a, b) = split_on_cut(ctx, blocks, chosen_axis_x, chosen_cut.0);
    if a.is_empty() || b.is_empty() {
        return sort_top_left(ctx, blocks);
    }
    let mut out = xy_cut_recursive(ctx, &a, cfg, cross_layout);
    out.extend(xy_cut_recursive(ctx, &b, cfg, cross_layout));
    out
}

/// Cross-modal-matching cost `D(B_p, B_o', l)`.
fn cost(ctx: &Ctx, p: usize, c: usize, label: i64, cfg: Cfg, page_max_dim: f64) -> f64 {
    let (pl, pt, pr, pb) = (ctx.l[p], ctx.t[p], ctx.r[p], ctx.b[p]);
    let (cl, ct, cr, cb) = (ctx.l[c], ctx.t[c], ctx.r[c], ctx.b[c]);
    let (pw, ph) = (pr - pl, pb - pt);
    let (cw, ch) = (cr - cl, cb - ct);

    // φ₁ intersection
    let p_is_vertical = ph > pw;
    let c_is_vertical = ch > cw;
    let inter_w = (pr.min(cr) - pl.max(cl)).max(0.0);
    let inter_h = (pb.min(cb) - pt.max(ct)).max(0.0);
    let inter_area = inter_w * inter_h;
    let min_area = (pw * ph).min(cw * ch);
    let iou_partial = if min_area > 0.0 {
        inter_area / min_area
    } else {
        0.0
    };
    let phi_1 = if p_is_vertical != c_is_vertical || iou_partial < cfg.tau_overlap {
        1.0
    } else {
        0.0
    };

    // φ₂ boundary proximity
    let x_share = pl.max(cl) < pr.min(cr);
    let y_share = pt.max(ct) < pb.min(cb);
    let dx = (pl.max(cl) - pr.min(cr)).max(0.0);
    let dy = (pt.max(ct) - pb.min(cb)).max(0.0);
    let phi_2 = if x_share || y_share {
        cfg.w_edge * dx.max(dy)
    } else {
        cfg.w_edge * (dx + dy)
    };

    // φ₃ vertical continuity
    let phi_3 = if label == LABEL_CROSS_LAYOUT && pt > cb {
        -cb
    } else {
        ct
    };

    // φ₄ horizontal order
    let phi_4 = cl;

    let m = page_max_dim;
    let dyn_w = if m > 0.0 {
        (m * m, m, 1.0, 1.0 / m)
    } else {
        (1.0, 1.0, 1.0, 1.0)
    };
    let sem = Ctx::semantic_weights(label);
    dyn_w.0 * sem.0 * phi_1
        + dyn_w.1 * sem.1 * phi_2
        + dyn_w.2 * sem.2 * phi_3
        + dyn_w.3 * sem.3 * phi_4
}

/// Cross-modal reinsertion (Algorithm 1).
fn reinsert(
    ctx: &Ctx,
    ordered: &[usize],
    cross_layout: &[usize],
    cfg: Cfg,
    page_max_dim: f64,
) -> Vec<usize> {
    if cross_layout.is_empty() {
        return ordered.to_vec();
    }
    if ordered.is_empty() {
        return sort_top_left(ctx, cross_layout);
    }
    // Group cross-layout blocks by label, preserving insertion order; BTreeMap iterates labels ascending.
    let mut by_label: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for &p in cross_layout {
        by_label.entry(ctx.classify_label(p)).or_default().push(p);
    }
    // (block, Index, LabelPriority). Ordered blocks: Index = position, LabelPriority = OTHER.
    let mut aligned: Vec<(usize, i64, i64)> = ordered
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, i as i64, LABEL_OTHER))
        .collect();
    for (&label, pendings) in &by_label {
        let candidates = aligned.clone(); // snapshot (Algorithm 1 line 7)
        for &p in pendings {
            let mut best_index = 0i64;
            let mut best_cost = f64::INFINITY;
            for &(c, c_idx, _) in &candidates {
                let cst = cost(ctx, p, c, label, cfg, page_max_dim);
                if cst < best_cost {
                    best_cost = cst;
                    best_index = c_idx;
                }
            }
            aligned.push((p, best_index, label));
        }
        // Stable order by (Index, LabelPriority, Y1, X1).
        aligned.sort_by(|a, b| {
            (a.1, a.2, ctx.t[a.0], ctx.l[a.0])
                .partial_cmp(&(b.1, b.2, ctx.t[b.0], ctx.l[b.0]))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    aligned.into_iter().map(|(b, _, _)| b).collect()
}

/// Python entry: per-block bbox + title flags + page dims + config
/// → the reading-order PERMUTATION of block indices. GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn order_blocks_native(
    py: Python<'_>,
    l: Vec<f64>,
    t: Vec<f64>,
    r: Vec<f64>,
    b: Vec<f64>,
    is_title: Vec<bool>,
    page_width_px: f64,
    page_height_px: f64,
    width_mult: f64,
    min_overlaps: usize,
    density_threshold: f64,
    w_edge: f64,
    tau_overlap: f64,
) -> PyResult<Vec<usize>> {
    let n = l.len();
    if [t.len(), r.len(), b.len(), is_title.len()]
        .iter()
        .any(|&m| m != n)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "order_blocks_native: per-block arrays must be the same length",
        ));
    }
    let cfg = Cfg {
        width_mult,
        min_overlaps,
        density_threshold,
        w_edge,
        tau_overlap,
    };
    Ok(py.detach(move || {
        let ctx = Ctx {
            l: &l,
            t: &t,
            r: &r,
            b: &b,
            is_title: &is_title,
        };
        let all: Vec<usize> = (0..n).collect();
        if n <= 1 {
            return all;
        }
        let (cross_layout, remaining) = split_cross_layout(&ctx, &all, cfg);
        let page_max_dim = page_width_px.max(page_height_px);
        let ordered = xy_cut_recursive(&ctx, &remaining, cfg, &cross_layout);
        reinsert(&ctx, &ordered, &cross_layout, cfg, page_max_dim)
    }))
}
