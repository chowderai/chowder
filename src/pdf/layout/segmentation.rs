//! Font-relative y/x whitespace partitioning for orphan recovery and FAST parsing.
//!
//! Returns ordered groups of input char indices from caller-selected bboxes. Stable
//! sorting, running-max thresholds and the single-baseline guard define the partition.

use pyo3::prelude::*;

use crate::pdf::parse::parse_types::TextToken;

/// Stable-sort a copy of `idxs` by `key(idx)` ascending — matches Python's stable `sorted(...)`
/// (equal keys keep the input order). `key` reads a coordinate array indexed by the ORIGINAL index.
fn stable_sorted_by<F: Fn(usize) -> f64>(idxs: &[usize], key: F) -> Vec<usize> {
    let mut out = idxs.to_vec();
    out.sort_by(|&a, &b| {
        key(a)
            .partial_cmp(&key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// `partition_by_y_gaps`: group `idxs` into row-bands by sweeping y. Threshold at each step is
/// `ratio × min(bottommost_h, next_h)`. Returns bands of original indices, top-to-bottom.
pub(crate) fn partition_y(
    idxs: &[usize],
    tops: &[f64],
    bots: &[f64],
    ratio: f64,
) -> Vec<Vec<usize>> {
    if idxs.is_empty() {
        return Vec::new();
    }
    let sorted = stable_sorted_by(idxs, |i| tops[i]);
    let first = sorted[0];
    let mut bands: Vec<Vec<usize>> = vec![vec![first]];
    let mut max_bottom = bots[first];
    let mut bottommost_h = bots[first] - tops[first];
    for &c in &sorted[1..] {
        let char_h = bots[c] - tops[c];
        let threshold = ratio * bottommost_h.min(char_h);
        if tops[c] - max_bottom >= threshold {
            bands.push(vec![c]);
            max_bottom = bots[c];
            bottommost_h = char_h;
        } else {
            bands.last_mut().unwrap().push(c);
            if bots[c] > max_bottom {
                max_bottom = bots[c];
                bottommost_h = char_h;
            }
        }
    }
    bands
}

/// `_is_single_baseline`: all chars share one baseline within half a (upper-)median char-height.
fn is_single_baseline(idxs: &[usize], tops: &[f64], bots: &[f64]) -> bool {
    if idxs.len() <= 1 {
        return true;
    }
    let mut heights: Vec<f64> = idxs.iter().map(|&i| bots[i] - tops[i]).collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_h = heights[heights.len() / 2];
    let max_bottom = idxs
        .iter()
        .map(|&i| bots[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let min_bottom = idxs.iter().map(|&i| bots[i]).fold(f64::INFINITY, f64::min);
    (max_bottom - min_bottom) < 0.5 * median_h
}

/// `partition_by_x_gaps`: group `idxs` into column-bands by sweeping x. Threshold is
/// `ratio × max(rightmost_h, next_h)`. Single-baseline input → one column in INPUT order.
pub(crate) fn partition_x(
    idxs: &[usize],
    lefts: &[f64],
    tops: &[f64],
    rights: &[f64],
    bots: &[f64],
    ratio: f64,
) -> Vec<Vec<usize>> {
    if idxs.is_empty() {
        return Vec::new();
    }
    if is_single_baseline(idxs, tops, bots) {
        return vec![idxs.to_vec()]; // [list(chars)] — input order, NOT sorted
    }
    let sorted = stable_sorted_by(idxs, |i| lefts[i]);
    let first = sorted[0];
    let mut cols: Vec<Vec<usize>> = vec![vec![first]];
    let mut max_right = rights[first];
    let mut rightmost_h = bots[first] - tops[first];
    for &c in &sorted[1..] {
        let char_h = bots[c] - tops[c];
        let threshold = ratio * rightmost_h.max(char_h);
        if lefts[c] - max_right >= threshold {
            cols.push(vec![c]);
            max_right = rights[c];
            rightmost_h = char_h;
        } else {
            cols.last_mut().unwrap().push(c);
            if rights[c] > max_right {
                max_right = rights[c];
                rightmost_h = char_h;
            }
        }
    }
    cols
}

/// `split_chars_into_cells`: y-cut into bands, then x-cut within each band. Reading order.
pub(crate) fn split_cells(
    lefts: &[f64],
    tops: &[f64],
    rights: &[f64],
    bots: &[f64],
    y_ratio: f64,
    x_ratio: f64,
) -> Vec<Vec<usize>> {
    let all: Vec<usize> = (0..lefts.len()).collect();
    let mut cells: Vec<Vec<usize>> = Vec::new();
    for band in partition_y(&all, tops, bots, y_ratio) {
        cells.extend(partition_x(&band, lefts, tops, rights, bots, x_ratio));
    }
    cells
}

/// The per-char coordinate arrays the partitions run on: `bbox_loose` when present, else `bbox`
/// (the native coords helper).
fn coords(py: Python<'_>, chars: &[Py<TextToken>]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut lefts = Vec::with_capacity(chars.len());
    let mut tops = Vec::with_capacity(chars.len());
    let mut rights = Vec::with_capacity(chars.len());
    let mut bots = Vec::with_capacity(chars.len());
    for c in chars {
        let t = c.bind(py).get();
        let (l, tp, r, b) = t.bbox_loose.unwrap_or(t.bbox);
        lefts.push(l);
        tops.push(tp);
        rights.push(r);
        bots.push(b);
    }
    (lefts, tops, rights, bots)
}

fn gather_groups(
    py: Python<'_>,
    groups: Vec<Vec<usize>>,
    chars: &[Py<TextToken>],
) -> Vec<Vec<Py<TextToken>>> {
    groups
        .into_iter()
        .map(|g| g.into_iter().map(|i| chars[i].clone_ref(py)).collect())
        .collect()
}

/// `partition_by_y_gaps`: bands of chars separated by a vertical gap of at least `min_gap_ratio`
/// times the smaller of the band's bottommost char height and the next char's height.
pub(crate) fn partition_by_y_gaps(
    py: Python<'_>,
    chars: &[Py<TextToken>],
    min_gap_ratio: f64,
) -> Vec<Vec<Py<TextToken>>> {
    if chars.is_empty() {
        return Vec::new();
    }
    let (_, tops, _, bots) = coords(py, chars);
    let idxs: Vec<usize> = (0..chars.len()).collect();
    let bands = py.detach(|| partition_y(&idxs, &tops, &bots, min_gap_ratio));
    gather_groups(py, bands, chars)
}

/// `partition_by_x_gaps`: columns of chars separated by a horizontal gap; a single-baseline band
/// is one column in input order.
pub(crate) fn partition_by_x_gaps(
    py: Python<'_>,
    chars: &[Py<TextToken>],
    min_gap_ratio: f64,
) -> Vec<Vec<Py<TextToken>>> {
    if chars.is_empty() {
        return Vec::new();
    }
    let (lefts, tops, rights, bots) = coords(py, chars);
    let idxs: Vec<usize> = (0..chars.len()).collect();
    let cols = py.detach(|| partition_x(&idxs, &lefts, &tops, &rights, &bots, min_gap_ratio));
    gather_groups(py, cols, chars)
}

/// `split_chars_into_cells`: y-gap bands, each split into x-gap cells.
pub(crate) fn split_chars_into_cells(
    py: Python<'_>,
    chars: &[Py<TextToken>],
    y_gap_ratio: f64,
    x_gap_ratio: f64,
) -> Vec<Vec<Py<TextToken>>> {
    let (lefts, tops, rights, bots) = coords(py, chars);
    let cells = py.detach(|| split_cells(&lefts, &tops, &rights, &bots, y_gap_ratio, x_gap_ratio));
    gather_groups(py, cells, chars)
}

#[pyfunction]
#[pyo3(name = "partition_by_y_gaps", signature = (chars, *, min_gap_ratio))]
pub(crate) fn partition_by_y_gaps_py(
    py: Python<'_>,
    chars: Vec<Py<TextToken>>,
    min_gap_ratio: f64,
) -> Vec<Vec<Py<TextToken>>> {
    partition_by_y_gaps(py, &chars, min_gap_ratio)
}

#[pyfunction]
#[pyo3(name = "partition_by_x_gaps", signature = (chars, *, min_gap_ratio))]
pub(crate) fn partition_by_x_gaps_py(
    py: Python<'_>,
    chars: Vec<Py<TextToken>>,
    min_gap_ratio: f64,
) -> Vec<Vec<Py<TextToken>>> {
    partition_by_x_gaps(py, &chars, min_gap_ratio)
}

#[pyfunction]
#[pyo3(name = "split_chars_into_cells", signature = (chars, *, y_gap_ratio, x_gap_ratio))]
pub(crate) fn split_chars_into_cells_py(
    py: Python<'_>,
    chars: Vec<Py<TextToken>>,
    y_gap_ratio: f64,
    x_gap_ratio: f64,
) -> Vec<Vec<Py<TextToken>>> {
    split_chars_into_cells(py, &chars, y_gap_ratio, x_gap_ratio)
}
