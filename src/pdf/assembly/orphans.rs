//! Orphan recovery: chars that no layout region claimed become blocks. Text block assembly is
//! shared with the text-only page route.
//!
//! Each y-gap band of orphans is either an unlabeled table (the orphan-table gate: aligned columns
//! with equal line counts, matched baselines, and non-wrapping cells, built as a grid from the
//! band's own column gutters) or free text: x-gap cells, line detection, paragraph clustering, and
//! one block per paragraph whose text is read line by line so a ragged cluster never re-reads a
//! neighbouring region's chars through its union bbox.

use pyo3::prelude::*;

use crate::pdf::layout::segmentation::{partition_by_x_gaps, partition_by_y_gaps};
use crate::pdf::layout::text_lines::detect_text_lines;
use crate::pdf::parse::page_geometry::{cluster_lines_to_paragraphs, tokens_bbox};
use crate::pdf::parse::parse_types::{ContentBlock, TextLine, TextToken};
use crate::pdf::table::pipeline::column_separator_table_content;
use crate::pdf::table::region_text::PageText;

type Bbox = (f64, f64, f64, f64);
/// The orphan-table gate's answer: the band's columns and its full-band lines.
pub(crate) type TableBand = (Vec<Vec<Py<TextToken>>>, Vec<Py<TextLine>>);
/// Recovered orphans: new blocks in emission order, every orphan line, chars credited to tables.
pub(crate) type RecoveredOrphans = (Vec<Py<ContentBlock>>, Vec<Py<TextLine>>, i64);

const DEFAULT_LINE_OVERLAP: f64 = 0.5;

/// The orphan-recovery thresholds of `AssemblyConfig`, read once per page.
pub(crate) struct OrphanConfig {
    pub(crate) y_gap_ratio: f64,
    pub(crate) x_gap_ratio: f64,
    pub(crate) table_min_cols: usize,
    pub(crate) table_min_lines_per_col: usize,
    pub(crate) table_max_count_range: i64,
    pub(crate) table_baseline_tol_px: f64,
    pub(crate) table_min_align_frac: f64,
    pub(crate) table_max_cell_fill: f64,
}

impl OrphanConfig {
    pub(crate) fn from_py(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(OrphanConfig {
            y_gap_ratio: config.getattr("orphan_y_gap_ratio")?.extract()?,
            x_gap_ratio: config.getattr("orphan_x_gap_ratio")?.extract()?,
            table_min_cols: config.getattr("orphan_table_min_cols")?.extract()?,
            table_min_lines_per_col: config
                .getattr("orphan_table_min_lines_per_col")?
                .extract()?,
            table_max_count_range: config.getattr("orphan_table_max_count_range")?.extract()?,
            table_baseline_tol_px: config.getattr("orphan_table_baseline_tol_px")?.extract()?,
            table_min_align_frac: config.getattr("orphan_table_min_align_frac")?.extract()?,
            table_max_cell_fill: config.getattr("orphan_table_max_cell_fill")?.extract()?,
        })
    }
}

/// `statistics.median`: the middle value, or the mean of the two middle values for an even count.
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// `_orphan_band_is_table`: the gate. `Some((columns, band_lines))` when the band reads as a
/// table: enough x-gap columns, each with enough lines, line counts within range, the reference
/// column's baselines matched in every other column, and no column's cells wrapping.
pub(crate) fn orphan_band_is_table(
    py: Python<'_>,
    band: &[Py<TextToken>],
    page_bbox: Bbox,
    cfg: &OrphanConfig,
) -> PyResult<Option<TableBand>> {
    let cols = partition_by_x_gaps(py, band, cfg.x_gap_ratio);
    if cols.len() < cfg.table_min_cols {
        return Ok(None);
    }
    let mut col_lines: Vec<Vec<Py<TextLine>>> = Vec::with_capacity(cols.len());
    for col in &cols {
        col_lines.push(detect_text_lines(
            py,
            col,
            (0.0, 0.0),
            page_bbox,
            DEFAULT_LINE_OVERLAP,
        )?);
    }
    let counts: Vec<usize> = col_lines.iter().map(Vec::len).collect();
    let min_count = *counts.iter().min().expect("at least min_cols columns");
    let max_count = *counts.iter().max().expect("at least min_cols columns");
    if min_count < cfg.table_min_lines_per_col {
        return Ok(None);
    }
    if (max_count as i64 - min_count as i64) > cfg.table_max_count_range {
        return Ok(None);
    }
    let ref_idx = counts
        .iter()
        .position(|&c| c == max_count)
        .expect("max is present");
    let baselines = |lines: &[Py<TextLine>]| -> Vec<f64> {
        lines.iter().map(|ln| ln.bind(py).get().bbox.3).collect()
    };
    let ref_baselines = baselines(&col_lines[ref_idx]);
    let other_baselines: Vec<Vec<f64>> = col_lines
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != ref_idx)
        .map(|(_, lines)| baselines(lines))
        .collect();
    let tol = cfg.table_baseline_tol_px;
    let aligned = ref_baselines
        .iter()
        .filter(|&&rb| {
            other_baselines
                .iter()
                .all(|obl| obl.iter().any(|&ob| (rb - ob).abs() <= tol))
        })
        .count();
    if ref_baselines.is_empty() {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "orphan_band_is_table: reference column has no lines",
        ));
    }
    if (aligned as f64) / (ref_baselines.len() as f64) < cfg.table_min_align_frac {
        return Ok(None);
    }
    for (col, lines) in cols.iter().zip(col_lines.iter()) {
        let (cl, _, cr, _) = tokens_bbox(py, col).expect("columns are non-empty");
        let col_w = cr - cl;
        if col_w <= 0.0 {
            return Ok(None);
        }
        let mut fills: Vec<f64> = lines
            .iter()
            .map(|ln| {
                let b = ln.bind(py).get().bbox;
                (b.2 - b.0) / col_w
            })
            .collect();
        if median(&mut fills) > cfg.table_max_cell_fill {
            return Ok(None);
        }
    }
    let full_band_lines = detect_text_lines(py, band, (0.0, 0.0), page_bbox, DEFAULT_LINE_OVERLAP)?;
    Ok(Some((cols, full_band_lines)))
}

/// `_try_orphan_grid_as_table`: the gate, then a grid from the band's column gutters. Returns the
/// `table` block and the number of band chars it credited to cells.
pub(crate) fn orphan_band_table_block(
    py: Python<'_>,
    band: &[Py<TextToken>],
    page_bbox: Bbox,
    page_width_px: i64,
    page_height_px: i64,
    page_text: &PageText<'_>,
    cfg: &OrphanConfig,
) -> PyResult<Option<(Py<ContentBlock>, i64)>> {
    let Some((cols, full_band_lines)) = orphan_band_is_table(py, band, page_bbox, cfg)? else {
        return Ok(None);
    };
    let table_bbox = tokens_bbox(py, band).expect("a table band is non-empty");
    let (x0, x1) = (table_bbox.0, table_bbox.2);
    let mut col_separators = Vec::with_capacity(cols.len() + 1);
    col_separators.push(x0);
    for pair in cols.windows(2) {
        let left_max_r = tokens_bbox(py, &pair[0]).expect("non-empty column").2;
        let right_min_l = tokens_bbox(py, &pair[1]).expect("non-empty column").0;
        col_separators.push((left_max_r + right_min_l) / 2.0);
    }
    col_separators.push(x1);
    let table_content = column_separator_table_content(
        py,
        band,
        &full_band_lines,
        &col_separators,
        table_bbox,
        page_width_px,
        page_height_px,
        page_text,
    )?;
    let n_in_cells = table_content.bind(py).get().n_chars_in_cells;
    let block = Py::new(
        py,
        ContentBlock {
            kind: "table".to_string(),
            text: String::new(),
            bbox: page_text.coords().convert(table_bbox),
            bbox_px: table_bbox,
            source: "table_grid".to_string(),
            confidence: None,
            table: Some(table_content),
            repeated_boilerplate: false,
        },
    )?;
    Ok(Some((block, n_in_cells)))
}

/// The regions an orphan paragraph's text is read from: one per line, each tight to that line's
/// own bbox, in top-to-bottom order. Never the cluster's union bbox, which for a ragged cluster
/// reaches under a neighbouring region and would re-read its chars.
pub(crate) fn orphan_query_order(line_bboxes: &[Bbox]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..line_bboxes.len()).collect();
    order.sort_by(|&a, &b| {
        line_bboxes[a]
            .1
            .partial_cmp(&line_bboxes[b].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order
}

/// `_build_orphan_text_block`: one `text` block over a paragraph cluster, its text the non-empty
/// per-line texts joined by newlines; `None` for an empty or degenerate cluster.
pub(crate) fn build_orphan_text_block(
    py: Python<'_>,
    cluster: &[Py<TextLine>],
    page_text: &PageText<'_>,
) -> PyResult<Option<Py<ContentBlock>>> {
    if cluster.is_empty() {
        return Ok(None);
    }
    let bboxes: Vec<Bbox> = cluster.iter().map(|ln| ln.bind(py).get().bbox).collect();
    let bbox_px = bboxes
        .iter()
        .copied()
        .reduce(|(al, at, ar, ab), (l, t, r, b)| (al.min(l), at.min(t), ar.max(r), ab.max(b)))
        .expect("non-empty");
    if bbox_px.2 <= bbox_px.0 || bbox_px.3 <= bbox_px.1 {
        return Ok(None);
    }
    let order = orphan_query_order(&bboxes);
    let token_lists: Vec<&[Py<TextToken>]> = order
        .iter()
        .map(|&i| &cluster[i].bind(py).get().tokens[..])
        .collect();
    let regions: Vec<(Bbox, Option<&[Py<TextToken>]>)> = order
        .iter()
        .zip(token_lists.iter())
        .map(|(&i, toks)| (bboxes[i], Some(*toks)))
        .collect();
    let line_texts: Vec<String> = page_text
        .region_texts(py, &regions)?
        .into_iter()
        .map(|t| crate::pdf::layout::python_text::py_strip(&t).to_string())
        .filter(|t| !t.is_empty())
        .collect();
    let text = line_texts.join("\n");
    let source = if text.is_empty() {
        "none"
    } else {
        "text_extract"
    };
    Ok(Some(Py::new(
        py,
        ContentBlock {
            kind: "text".to_string(),
            text,
            bbox: page_text.coords().convert(bbox_px),
            bbox_px,
            source: source.to_string(),
            confidence: None,
            table: None,
            repeated_boilerplate: false,
        },
    )?))
}

/// `_recover_orphans`: per y-gap band, a table block if the band is a table, else text blocks per
/// paragraph of each x-gap cell. Returns the new blocks in emission order, every orphan line
/// (for the heading classifier), and the count of orphan chars credited to table cells.
pub(crate) fn recover_orphans(
    py: Python<'_>,
    orphan_chars: &[Py<TextToken>],
    page_bbox: Bbox,
    page_width_px: i64,
    page_height_px: i64,
    page_text: &PageText<'_>,
    cfg: &OrphanConfig,
) -> PyResult<RecoveredOrphans> {
    let mut blocks: Vec<Py<ContentBlock>> = Vec::new();
    let mut orphan_lines: Vec<Py<TextLine>> = Vec::new();
    let mut n_table_orphan_chars: i64 = 0;
    for band in partition_by_y_gaps(py, orphan_chars, cfg.y_gap_ratio) {
        if let Some((table_block, n_in_cells)) = orphan_band_table_block(
            py,
            &band,
            page_bbox,
            page_width_px,
            page_height_px,
            page_text,
            cfg,
        )? {
            blocks.push(table_block);
            n_table_orphan_chars += n_in_cells;
            continue;
        }
        for cell in partition_by_x_gaps(py, &band, cfg.x_gap_ratio) {
            let cell_lines =
                detect_text_lines(py, &cell, (0.0, 0.0), page_bbox, DEFAULT_LINE_OVERLAP)?;
            orphan_lines.extend(cell_lines.iter().map(|l| l.clone_ref(py)));
            for cluster in cluster_lines_to_paragraphs(py, &cell_lines)? {
                if let Some(block) = build_orphan_text_block(py, &cluster, page_text)? {
                    blocks.push(block);
                }
            }
        }
    }
    Ok((blocks, orphan_lines, n_table_orphan_chars))
}

#[pyfunction]
#[pyo3(name = "orphan_band_is_table")]
pub(crate) fn orphan_band_is_table_py(
    py: Python<'_>,
    band: Vec<Py<TextToken>>,
    page_bbox: Bbox,
    config: &Bound<'_, PyAny>,
) -> PyResult<Option<TableBand>> {
    orphan_band_is_table(py, &band, page_bbox, &OrphanConfig::from_py(config)?)
}

#[pyfunction]
#[pyo3(name = "orphan_band_table_block")]
pub(crate) fn orphan_band_table_block_py(
    py: Python<'_>,
    band: Vec<Py<TextToken>>,
    page_bbox: Bbox,
    page_width_px: i64,
    page_height_px: i64,
    text_ctx: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Option<(Py<ContentBlock>, i64)>> {
    let page_text = PageText::from_ctx(text_ctx)?;
    orphan_band_table_block(
        py,
        &band,
        page_bbox,
        page_width_px,
        page_height_px,
        &page_text,
        &OrphanConfig::from_py(config)?,
    )
}

#[pyfunction]
#[pyo3(name = "build_orphan_text_block")]
pub(crate) fn build_orphan_text_block_py(
    py: Python<'_>,
    cluster: Vec<Py<TextLine>>,
    text_ctx: &Bound<'_, PyAny>,
) -> PyResult<Option<Py<ContentBlock>>> {
    let page_text = PageText::from_ctx(text_ctx)?;
    build_orphan_text_block(py, &cluster, &page_text)
}

#[pyfunction]
#[pyo3(name = "recover_orphans")]
pub(crate) fn recover_orphans_py(
    py: Python<'_>,
    orphan_chars: Vec<Py<TextToken>>,
    page_bbox: Bbox,
    page_width_px: i64,
    page_height_px: i64,
    text_ctx: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<RecoveredOrphans> {
    let page_text = PageText::from_ctx(text_ctx)?;
    recover_orphans(
        py,
        &orphan_chars,
        page_bbox,
        page_width_px,
        page_height_px,
        &page_text,
        &OrphanConfig::from_py(config)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_matches_statistics_median() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&mut [7.0]), 7.0);
    }

    #[test]
    fn ragged_cluster_is_read_per_line_never_through_the_union() {
        // Guide-to-BI p2: a right-indented tail above a left-aligned continuation. The union
        // bbox (145, 100, 1070, 138) reaches left under line 1; reading through it would re-emit
        // the neighbouring region's chars. The query regions are the lines' own bboxes, in order.
        let tail = (812.0, 100.0, 1070.0, 118.0);
        let rest = (145.0, 120.0, 1070.0, 138.0);
        let order = orphan_query_order(&[rest, tail]);
        let queried: Vec<Bbox> = order.iter().map(|&i| [rest, tail][i]).collect();
        assert_eq!(queried, vec![tail, rest]);
        assert!(!queried.contains(&(145.0, 100.0, 1070.0, 138.0)));
    }
}
