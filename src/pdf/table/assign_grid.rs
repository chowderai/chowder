//! Character-to-cell centroid bucketing for table grids: the geometry pass that assigns each
//! in-table char to the first grid cell whose bbox contains its centroid (with sub-pixel
//! tolerance). Pure geometry over char centroids (page coords), cell bboxes (crop coords), and the
//! table bounds; per char it yields the cell index it landed in (`-1` = in-table-but-no-cell,
//! `-2` = outside the table). `pipeline.rs` builds the buckets and runs the region queries.

/// Per char: the index of the first cell containing its centroid, or `-1` (in table, no cell) / `-2`
/// (outside the table). Mirrors `assign_text_to_grid`'s centroid scan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assign(
    char_cx: &[f64],
    char_cy: &[f64],
    cell_bboxes: &[(f64, f64, f64, f64)],
    table_l: f64,
    table_t: f64,
    table_r: f64,
    table_b: f64,
    tol: f64,
) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::with_capacity(char_cx.len());
    for (&cx_p, &cy_p) in char_cx.iter().zip(char_cy.iter()) {
        if !(table_l - tol <= cx_p
            && cx_p <= table_r + tol
            && table_t - tol <= cy_p
            && cy_p <= table_b + tol)
        {
            out.push(-2);
            continue;
        }
        let cxc = cx_p - table_l;
        let cyc = cy_p - table_t;
        let mut hit: i64 = -1;
        for (idx, &(cl, ct, cr, cb)) in cell_bboxes.iter().enumerate() {
            if cl - tol <= cxc && cxc <= cr + tol && ct - tol <= cyc && cyc <= cb + tol {
                hit = idx as i64;
                break;
            }
        }
        out.push(hit);
    }
    out
}
