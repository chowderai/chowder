//! Deterministic table-cell construction: base-cell Cartesian tiling plus spanning-cell absorption.
//! Pure geometry over the row/col separators and the TATR role/span bboxes; the cells come back as
//! flat tuples that `pipeline.rs` wraps into `TableCell`s.

fn interval_overlap(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    (a1.min(b1) - a0.max(b0)).max(0.0)
}

fn vertical_overlap_frac(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    let overlap = interval_overlap(a.1, a.3, b.1, b.3);
    let smaller = (a.3 - a.1).min(b.3 - b.1);
    if smaller > 0.0 {
        overlap / smaller
    } else {
        0.0
    }
}

fn horizontal_overlap_frac(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    let overlap = interval_overlap(a.0, a.2, b.0, b.2);
    let smaller = (a.2 - a.0).min(b.2 - b.0);
    if smaller > 0.0 {
        overlap / smaller
    } else {
        0.0
    }
}

/// One cell: `(row_start, row_end, col_start, col_end, l, t, r, b, is_column_header, is_section_header, is_spanning)`.
pub(crate) type CellTuple = (i64, i64, i64, i64, f64, f64, f64, f64, bool, bool, bool);

struct BaseCell {
    row: usize,
    col: usize,
    bbox: (f64, f64, f64, f64),
}

pub(crate) fn build_cells(
    row_seps: &[f64],
    col_seps: &[f64],
    col_headers: &[(f64, f64, f64, f64)],
    prhs: &[(f64, f64, f64, f64)],
    spans: &[(f64, f64, f64, f64)],
    span_min_overlap: f64,
) -> Vec<CellTuple> {
    let n_rows = row_seps.len() - 1;
    let n_cols = col_seps.len() - 1;

    // Per-row role flags: fraction of the row's y-interval a header/PRH detection covers.
    let row_overlap_frac = |i: usize, rect: (f64, f64, f64, f64)| -> f64 {
        let (ry0, ry1) = (row_seps[i], row_seps[i + 1]);
        let ov = interval_overlap(ry0, ry1, rect.1, rect.3);
        let h = ry1 - ry0;
        if h > 0.0 {
            ov / h
        } else {
            0.0
        }
    };
    let is_col_header_row: Vec<bool> = (0..n_rows)
        .map(|i| col_headers.iter().any(|&h| row_overlap_frac(i, h) >= 0.5))
        .collect();
    let is_section_row: Vec<bool> = (0..n_rows)
        .map(|i| prhs.iter().any(|&p| row_overlap_frac(i, p) >= 0.5))
        .collect();

    let mut base_cells: Vec<BaseCell> = Vec::with_capacity(n_rows * n_cols);
    for i in 0..n_rows {
        let (ry0, ry1) = (row_seps[i], row_seps[i + 1]);
        for j in 0..n_cols {
            let (cx0, cx1) = (col_seps[j], col_seps[j + 1]);
            base_cells.push(BaseCell {
                row: i,
                col: j,
                bbox: (cx0, ry0, cx1, ry1),
            });
        }
    }

    // Spanning cells absorb the base cells they cover (colspans only).
    let mut suppressed: std::collections::HashSet<(usize, usize)> =
        std::collections::HashSet::new();
    let mut span_cells: Vec<CellTuple> = Vec::new();
    for &span in spans {
        let covered: Vec<&BaseCell> = base_cells
            .iter()
            .filter(|c| {
                vertical_overlap_frac(c.bbox, span) >= span_min_overlap
                    && horizontal_overlap_frac(c.bbox, span) >= span_min_overlap
            })
            .collect();
        if covered.len() < 2 {
            continue;
        }
        let rs = covered.iter().map(|c| c.row).min().unwrap();
        let re = covered.iter().map(|c| c.row + 1).max().unwrap();
        let cs = covered.iter().map(|c| c.col).min().unwrap();
        let ce = covered.iter().map(|c| c.col + 1).max().unwrap();
        if ce - cs <= 1 {
            continue; // colspans only (drop rowspans)
        }
        let bbox = (col_seps[cs], row_seps[rs], col_seps[ce], row_seps[re]);
        let is_col_header = (rs..re).any(|i| is_col_header_row[i]);
        let is_section = (rs..re).any(|i| is_section_row[i]);
        span_cells.push((
            rs as i64,
            re as i64,
            cs as i64,
            ce as i64,
            bbox.0,
            bbox.1,
            bbox.2,
            bbox.3,
            is_col_header,
            is_section,
            true,
        ));
        for c in &covered {
            suppressed.insert((c.row, c.col));
        }
    }

    // Final cells: surviving base cells (construction order) then span cells.
    let mut out: Vec<CellTuple> = Vec::new();
    for c in &base_cells {
        if suppressed.contains(&(c.row, c.col)) {
            continue;
        }
        out.push((
            c.row as i64,
            (c.row + 1) as i64,
            c.col as i64,
            (c.col + 1) as i64,
            c.bbox.0,
            c.bbox.1,
            c.bbox.2,
            c.bbox.3,
            is_col_header_row[c.row],
            is_section_row[c.row],
            false,
        ));
    }
    out.extend(span_cells);
    out
}
