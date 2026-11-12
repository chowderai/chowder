//! Loose-bbox line clustering compatible with the pdfminer.six-style relative-y-overlap grouping
//! used across `AssemblyStage`, the table grid, and `FastParseStage`.
//!
//! Pure geometry over per-char tight + loose bboxes: `detect` returns, per output line, the ORDERED
//! original char indices (lines sorted top-to-bottom by tight-union center-y), and `gather` builds
//! the crop-coord `TextLine`s carrying the tokens by reference. The crop offset is omitted from the
//! clustering on purpose — it cancels in every comparison (centroid filter, overlap, center-y
//! sort), so the grouping is identical whether done in page or crop coords.

use pyo3::prelude::*;

use crate::pdf::parse::parse_types::{Seq, TextLine, TextToken};

/// One char's geometry in page coords: tight `(l,t,r,b)` + effective-loose `(l,t,r,b)`.
#[derive(Clone, Copy)]
struct Char {
    idx: usize,
    tight: [f64; 4],
    loose: [f64; 4],
}

/// Cluster in-table chars into visible text lines by relative loose-bbox y-overlap. Returns, per line,
/// the ordered original char indices; lines sorted top-to-bottom. `text.py::detect_text_lines`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn detect(
    tight: &[[f64; 4]],
    loose: &[[f64; 4]],
    table_l: f64,
    table_t: f64,
    table_bbox: [f64; 4],
    line_overlap: f64,
) -> Vec<Vec<usize>> {
    let table_w = table_bbox[2] - table_bbox[0];
    let table_h = table_bbox[3] - table_bbox[1];
    let table_r = table_l + table_w;
    let table_b = table_t + table_h;

    // Centroid filter (TIGHT bbox): which chars sit inside the table region.
    let mut in_table: Vec<Char> = Vec::new();
    for i in 0..tight.len() {
        let [l, t, r, b] = tight[i];
        let cx = (l + r) / 2.0;
        let cy = (t + b) / 2.0;
        if !(table_l <= cx && cx <= table_r && table_t <= cy && cy <= table_b) {
            continue;
        }
        in_table.push(Char {
            idx: i,
            tight: tight[i],
            loose: loose[i],
        });
    }
    if in_table.is_empty() {
        return Vec::new();
    }

    // Sort by loose top (baseline-anchored), stable — mirrors Python's stable `sorted`.
    in_table.sort_by(|a, b| {
        a.loose[1]
            .partial_cmp(&b.loose[1])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut clusters: Vec<Vec<Char>> = vec![vec![in_table[0]]];
    let mut span_top = in_table[0].loose[1];
    let mut span_bot = in_table[0].loose[3];
    for &c in &in_table[1..] {
        let char_h = c.loose[3] - c.loose[1];
        let cluster_h = span_bot - span_top;
        let voverlap = (c.loose[3].min(span_bot) - c.loose[1].max(span_top)).max(0.0);
        let joins = if char_h > 0.0 && cluster_h > 0.0 {
            voverlap >= line_overlap * char_h.min(cluster_h)
        } else {
            voverlap > 0.0
        };
        if joins {
            clusters.last_mut().unwrap().push(c);
            span_top = span_top.min(c.loose[1]);
            span_bot = span_bot.max(c.loose[3]);
        } else {
            clusters.push(vec![c]);
            span_top = c.loose[1];
            span_bot = c.loose[3];
        }
    }

    // Per cluster: tight-union center-y (order-invariant), then sort lines top-to-bottom (stable).
    let mut lines: Vec<(f64, Vec<usize>)> = clusters
        .into_iter()
        .map(|cluster| {
            let t = cluster
                .iter()
                .map(|c| c.tight[1])
                .fold(f64::INFINITY, f64::min);
            let b = cluster
                .iter()
                .map(|c| c.tight[3])
                .fold(f64::NEG_INFINITY, f64::max);
            let center_y = (t + b) / 2.0;
            (center_y, cluster.iter().map(|c| c.idx).collect())
        })
        .collect();
    lines.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    lines.into_iter().map(|(_, idxs)| idxs).collect()
}

pub(crate) type CharBoxes = (Vec<[f64; 4]>, Vec<[f64; 4]>);

/// Tight and loose (`bbox_loose`, falling back to `bbox`) boxes of each token, page coords.
pub(crate) fn char_bboxes(py: Python<'_>, chars: &[Py<TextToken>]) -> CharBoxes {
    let mut tight = Vec::with_capacity(chars.len());
    let mut loose = Vec::with_capacity(chars.len());
    for c in chars {
        let t = c.bind(py).get();
        let (l, tt, r, b) = t.bbox;
        tight.push([l, tt, r, b]);
        let (ll, lt, lr, lb) = t.bbox_loose.unwrap_or(t.bbox);
        loose.push([ll, lt, lr, lb]);
    }
    (tight, loose)
}

/// The escalating re-detection behind `rescue_overmerged_text_lines`: try each stricter overlap
/// threshold in turn and stop at the first that reaches `target_rows`; otherwise the strictest.
pub(crate) fn rescue_groups(
    tight: &[[f64; 4]],
    loose: &[[f64; 4]],
    table_l: f64,
    table_t: f64,
    table_bbox: [f64; 4],
    thresholds: &[f64],
    target_rows: usize,
) -> Vec<Vec<usize>> {
    let mut last: Vec<Vec<usize>> = Vec::new();
    for &overlap in thresholds {
        last = detect(tight, loose, table_l, table_t, table_bbox, overlap);
        if last.len() >= target_rows {
            return last;
        }
    }
    last
}

/// Materialize index groups as `TextLine`s in CROP coords (tight boxes shifted by the offset), each
/// carrying the originating tokens by reference.
pub(crate) fn gather(
    py: Python<'_>,
    groups: &[Vec<usize>],
    chars: &[Py<TextToken>],
    table_l: f64,
    table_t: f64,
) -> PyResult<Vec<Py<TextLine>>> {
    let mut lines = Vec::with_capacity(groups.len());
    for idxs in groups {
        let mut tokens: Vec<Py<TextToken>> = Vec::with_capacity(idxs.len());
        let mut tights: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(idxs.len());
        for &i in idxs {
            let handle = chars.get(i).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err(format!(
                    "gather_line_groups: char index {i} out of range"
                ))
            })?;
            let (l, t, r, b) = handle.bind(py).get().bbox;
            tights.push((l - table_l, t - table_t, r - table_l, b - table_t));
            tokens.push(handle.clone_ref(py));
        }
        let Some(&first) = tights.first() else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "gather_line_groups: empty line group",
            ));
        };
        let bbox = tights
            .iter()
            .fold(first, |(al, at, ar, ab), &(l, t, r, b)| {
                (al.min(l), at.min(t), ar.max(r), ab.max(b))
            });
        lines.push(Py::new(
            py,
            TextLine {
                bbox,
                chars: Seq::new(tights),
                tokens: Seq::new(tokens),
            },
        )?);
    }
    Ok(lines)
}

/// `chowder.pdf.text.detect_text_lines`: cluster the chars inside the table into visual lines by
/// loose-box vertical overlap, in CROP coords. Empty input yields no lines.
pub(crate) fn detect_text_lines(
    py: Python<'_>,
    chars: &[Py<TextToken>],
    table_offset: (f64, f64),
    table_bbox: (f64, f64, f64, f64),
    line_overlap: f64,
) -> PyResult<Vec<Py<TextLine>>> {
    if chars.is_empty() {
        return Ok(Vec::new());
    }
    let (tight, loose) = char_bboxes(py, chars);
    let tbb = [table_bbox.0, table_bbox.1, table_bbox.2, table_bbox.3];
    let (table_l, table_t) = table_offset;
    let groups = py.detach(|| detect(&tight, &loose, table_l, table_t, tbb, line_overlap));
    gather(py, &groups, chars, table_l, table_t)
}

/// Python entry for `detect_text_lines`; the typed twin of the internal above.
#[pyfunction]
#[pyo3(name = "detect_text_lines", signature = (chars, table_offset, table_bbox, *, line_overlap = 0.5))]
pub(crate) fn detect_text_lines_py(
    py: Python<'_>,
    chars: Vec<Py<TextToken>>,
    table_offset: (f64, f64),
    table_bbox: (f64, f64, f64, f64),
    line_overlap: f64,
) -> PyResult<Vec<Py<TextLine>>> {
    detect_text_lines(py, &chars, table_offset, table_bbox, line_overlap)
}
