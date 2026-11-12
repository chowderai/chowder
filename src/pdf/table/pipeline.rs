//! Compose table detections and text/OCR tokens into native TableContent.
//!
//! Text, OCR and orphan-column-separator entry points cross the Python boundary once
//! per table. Geometry helpers remain exported for independent rule tests.

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyMappingProxy;

use super::region_text::PageText;
use super::{
    absorb_markers, assign_grid, build_grid as grid_cells, column_separators, merge_stream_order,
    merge_tatr_rows, rescue_rows, table_lines,
};
use crate::pdf::assembly::labels::label_value;
use crate::pdf::layout::python_text::py_strip;
use crate::pdf::layout::text_lines::{char_bboxes, detect_text_lines, gather, rescue_groups};
use crate::pdf::parse::page_geometry::tokens_bbox;
use crate::pdf::parse::parse_types::{
    LayoutDetection, Map, PyField, Seq, TableCell, TableContent, TableDetection, TableGrid,
    TableStructureResult, TextLine, TextToken, TokenAssignment,
};

type Bbox = (f64, f64, f64, f64);
type CellKey = (i64, i64);

/// Glyphs that form a dot/leader fill between a left label and a right-aligned value; excluded
/// from the column-crossing vote (`_LEADER_DOT_CHARS`).
const LEADER_DOT_CHARS: [&str; 6] = [
    ".", "\u{b7}", "\u{2027}", "\u{22ef}", "\u{ff0e}", "\u{2026}",
];
/// `_GRID_CONTAINMENT_TOLERANCE_PX`: slack on cell/table containment checks.
const GRID_CONTAINMENT_TOLERANCE_PX: f64 = 1.5;
/// `_RESCUE_LINE_OVERLAPS`: successively stricter y-overlap thresholds for over-merge rescue.
const RESCUE_LINE_OVERLAPS: [f64; 3] = [0.7, 0.85, 0.95];
/// TATR rows at or above this confidence anchor the text-path guards.
const HIGH_CONF_ROW: f64 = 0.5;
const DEFAULT_LINE_OVERLAP: f64 = 0.5;
const DEFAULT_COLUMN_TOLERANCE_PX: f64 = 15.0;
const DEFAULT_MIN_GAP_FRAC: f64 = 0.5;
const DEFAULT_GAP_THRESHOLD_PX: f64 = 3.0;
const DEFAULT_SPAN_MIN_OVERLAP: f64 = 0.5;
const DEFAULT_ROW_CONFIDENCE: f64 = 0.5;
const DEFAULT_NMS_IOU: f64 = 0.5;
const DEFAULT_MAX_OVERLAP_FRAC: f64 = 0.05;

fn detections_with_label<'a>(
    py: Python<'_>,
    raw: &'a TableStructureResult,
    value: &str,
) -> PyResult<Vec<&'a Py<TableDetection>>> {
    let mut out = Vec::new();
    for det in raw.detections.iter() {
        if label_value(py, &det.bind(py).get().label)? == value {
            out.push(det);
        }
    }
    Ok(out)
}

fn bboxes_of(py: Python<'_>, dets: &[&Py<TableDetection>]) -> Vec<Bbox> {
    dets.iter().map(|d| d.bind(py).get().bbox).collect()
}

fn line_bboxes(py: Python<'_>, lines: &[Py<TextLine>]) -> Vec<Bbox> {
    lines.iter().map(|l| l.bind(py).get().bbox).collect()
}

fn clone_lines(py: Python<'_>, lines: &[Py<TextLine>]) -> Vec<Py<TextLine>> {
    lines.iter().map(|l| l.clone_ref(py)).collect()
}

/// `sorted(lines, key=lambda ln: ln.bbox[1])` — a stable sort by top.
fn sort_by_top(py: Python<'_>, mut lines: Vec<Py<TextLine>>) -> Vec<Py<TextLine>> {
    lines.sort_by(|a, b| {
        let (ta, tb) = (a.bind(py).get().bbox.1, b.bind(py).get().bbox.1);
        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
    });
    lines
}

fn dominant_fonts(
    py: Python<'_>,
    lines: &[Py<TextLine>],
) -> (Vec<Option<i64>>, Vec<Option<String>>) {
    let mut weights = Vec::with_capacity(lines.len());
    let mut names = Vec::with_capacity(lines.len());
    for ln in lines {
        let (w, n) = table_lines::dominant_font(py, ln.bind(py).get());
        weights.push(w);
        names.push(n);
    }
    (weights, names)
}

/// The `_union` closure: one member passes through by handle; several merge into a fresh line
/// covering the union bbox with chars and tokens concatenated in group order.
fn union_line(py: Python<'_>, members: &[&Py<TextLine>]) -> PyResult<Py<TextLine>> {
    if members.len() == 1 {
        return Ok(members[0].clone_ref(py));
    }
    let first = members[0].bind(py).get().bbox;
    let mut bbox = first;
    let mut chars: Vec<Bbox> = Vec::new();
    let mut tokens: Vec<Py<TextToken>> = Vec::new();
    for m in members {
        let ln = m.bind(py).get();
        bbox = (
            bbox.0.min(ln.bbox.0),
            bbox.1.min(ln.bbox.1),
            bbox.2.max(ln.bbox.2),
            bbox.3.max(ln.bbox.3),
        );
        chars.extend(ln.chars.iter().copied());
        tokens.extend(ln.tokens.iter().map(|t| t.clone_ref(py)));
    }
    Py::new(
        py,
        TextLine {
            bbox,
            chars: Seq::new(chars),
            tokens: Seq::new(tokens),
        },
    )
}

fn union_groups(
    py: Python<'_>,
    lines: &[Py<TextLine>],
    groups: &[Vec<usize>],
) -> PyResult<Vec<Py<TextLine>>> {
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let members: Vec<&Py<TextLine>> = g.iter().map(|&i| &lines[i]).collect();
        out.push(union_line(py, &members)?);
    }
    Ok(sort_by_top(py, out))
}

/// Per line, per char: `(left, right, is_leader_dot)` for the column-crossing vote. A char is a
/// leader dot when its token exists and its stripped text is one of `LEADER_DOT_CHARS`.
fn line_chars_for_validation(
    py: Python<'_>,
    lines: &[Py<TextLine>],
) -> Vec<Vec<column_separators::CharPos>> {
    lines
        .iter()
        .map(|ln| {
            let ln = ln.bind(py).get();
            ln.chars
                .iter()
                .enumerate()
                .map(|(idx, cb)| {
                    let is_dot = idx < ln.tokens.len() && {
                        let text = &ln.tokens[idx].bind(py).get().text;
                        LEADER_DOT_CHARS.contains(&py_strip(text))
                    };
                    (cb.0, cb.2, is_dot)
                })
                .collect()
        })
        .collect()
}

/// A `dict` stand-in: insertion-ordered, assignment to an existing key updates in place.
struct OrderedMap<V> {
    entries: Vec<(CellKey, V)>,
    index: HashMap<CellKey, usize>,
}

impl<V> OrderedMap<V> {
    fn new() -> Self {
        OrderedMap {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }

    fn set(&mut self, key: CellKey, value: V) {
        match self.index.get(&key) {
            Some(&i) => self.entries[i].1 = value,
            None => {
                self.index.insert(key, self.entries.len());
                self.entries.push((key, value));
            }
        }
    }

    fn get(&self, key: &CellKey) -> Option<&V> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    fn get_mut(&mut self, key: &CellKey) -> Option<&mut V> {
        match self.index.get(key) {
            Some(&i) => Some(&mut self.entries[i].1),
            None => None,
        }
    }

    fn from_entries(entries: &[(CellKey, V)]) -> Self
    where
        V: Clone,
    {
        let mut out = Self::new();
        for (k, v) in entries {
            out.set(*k, v.clone());
        }
        out
    }
}

/// Re-detect lines at stricter overlaps when the geometric pass found fewer lines than TATR's
/// confident rows; unchanged when the count already reaches the target (or there are no lines).
pub(crate) fn rescue_overmerged_text_lines(
    py: Python<'_>,
    text_lines: Vec<Py<TextLine>>,
    chars_in_region: &[Py<TextToken>],
    target_rows: usize,
    table_offset: (f64, f64),
    crop_bbox: Bbox,
) -> PyResult<Vec<Py<TextLine>>> {
    if !(!text_lines.is_empty() && text_lines.len() < target_rows) {
        return Ok(text_lines);
    }
    let (tight, loose) = char_bboxes(py, chars_in_region);
    let tbb = [crop_bbox.0, crop_bbox.1, crop_bbox.2, crop_bbox.3];
    let (table_l, table_t) = table_offset;
    let groups = py.detach(|| {
        rescue_groups(
            &tight,
            &loose,
            table_l,
            table_t,
            tbb,
            &RESCUE_LINE_OVERLAPS,
            target_rows,
        )
    });
    gather(py, &groups, chars_in_region, table_l, table_t)
}

/// Phase A: validated column-separator x-coords from TATR columns and the text lines.
#[allow(clippy::too_many_arguments)]
pub(crate) fn derive_column_separators(
    py: Python<'_>,
    raw: &TableStructureResult,
    text_lines: &[Py<TextLine>],
    layout_table_bbox: Option<Bbox>,
    column_separator_tolerance_px: f64,
    column_validation_min_gap_frac: f64,
    column_validation_gap_threshold_px: f64,
    validate_columns: bool,
    skip_leader_dots: bool,
    reject_intra_word_separators: bool,
) -> PyResult<Vec<f64>> {
    let table_bbox =
        layout_table_bbox.unwrap_or((0.0, 0.0, raw.image_width as f64, raw.image_height as f64));
    let cols = bboxes_of(py, &detections_with_label(py, raw, "table column")?);
    let col_lefts: Vec<f64> = cols.iter().map(|b| b.0).collect();
    let col_rights: Vec<f64> = cols.iter().map(|b| b.2).collect();
    let line_chars = line_chars_for_validation(py, text_lines);
    Ok(py.detach(|| {
        column_separators::derive(
            &col_lefts,
            &col_rights,
            table_bbox.0,
            table_bbox.2,
            column_separator_tolerance_px,
            validate_columns,
            &line_chars,
            column_validation_min_gap_frac,
            column_validation_gap_threshold_px,
            skip_leader_dots,
            reject_intra_word_separators,
        )
    }))
}

/// The pdfium-path row merge: consecutive y-sorted lines join when every shared column is
/// stream-contiguous. Chars carry content-stream order by list position.
pub(crate) fn merge_text_lines_by_stream_order(
    py: Python<'_>,
    text_lines: &[Py<TextLine>],
    chars_in_table: &[Py<TextToken>],
    col_separators: &[f64],
    table_offset: (f64, f64),
) -> PyResult<Vec<Py<TextLine>>> {
    if text_lines.is_empty() || chars_in_table.is_empty() || col_separators.len() < 2 {
        return Ok(clone_lines(py, text_lines));
    }
    let sorted = sort_by_top(py, clone_lines(py, text_lines));
    let tx = table_offset.0;
    let mut char_id_to_line: HashMap<*mut pyo3::ffi::PyObject, i64> = HashMap::new();
    for (li, ln) in sorted.iter().enumerate() {
        for tok in ln.bind(py).get().tokens.iter() {
            char_id_to_line.insert(tok.as_ptr(), li as i64);
        }
    }
    let bboxes = line_bboxes(py, &sorted);
    let (dom_weight, dom_name) = dominant_fonts(py, &sorted);
    let stream_chars: Vec<merge_stream_order::StreamChar> = chars_in_table
        .iter()
        .map(|c| {
            let b = c.bind(py).get().bbox;
            (
                (b.0 + b.2) / 2.0 - tx,
                *char_id_to_line.get(&c.as_ptr()).unwrap_or(&-1),
            )
        })
        .collect();
    let groups = py.detach(|| {
        merge_stream_order::merge_lines(
            &bboxes,
            &dom_weight,
            &dom_name,
            &stream_chars,
            col_separators,
            GRID_CONTAINMENT_TOLERANCE_PX,
        )
    });
    union_groups(py, &sorted, &groups)
}

/// The OCR-path row merge: lines whose y-centroid falls in the same confident TATR row band join.
pub(crate) fn merge_text_lines_by_tatr_rows(
    py: Python<'_>,
    text_lines: &[Py<TextLine>],
    tatr_row_detections: &[&Py<TableDetection>],
    row_confidence_threshold: f64,
    nms_iou_threshold: f64,
) -> PyResult<Vec<Py<TextLine>>> {
    if text_lines.is_empty() {
        return Ok(Vec::new());
    }
    let bboxes = line_bboxes(py, text_lines);
    let (dom_weight, dom_name) = dominant_fonts(py, text_lines);
    let row_bboxes = bboxes_of(py, tatr_row_detections);
    let row_confs: Vec<f64> = tatr_row_detections
        .iter()
        .map(|d| d.bind(py).get().confidence)
        .collect();
    let groups = py.detach(|| {
        merge_tatr_rows::merge(
            &bboxes,
            &dom_weight,
            &dom_name,
            &row_bboxes,
            &row_confs,
            row_confidence_threshold,
            nms_iou_threshold,
        )
    });
    if groups.is_empty() {
        return Ok(clone_lines(py, text_lines));
    }
    union_groups(py, text_lines, &groups)
}

/// Split a merged line at TATR row boundaries that lie strictly inside its middle 60%.
pub(crate) fn rescue_undersegmented_merged_lines(
    py: Python<'_>,
    merged_lines: &[Py<TextLine>],
    text_lines: &[Py<TextLine>],
    tatr_row_detections: &[&Py<TableDetection>],
    row_confidence_threshold: f64,
    max_overlap_frac: f64,
) -> PyResult<Vec<Py<TextLine>>> {
    if merged_lines.is_empty() {
        return Ok(clone_lines(py, merged_lines));
    }
    let text_line_tb: Vec<(f64, f64)> = line_bboxes(py, text_lines)
        .into_iter()
        .map(|b| (b.1, b.3))
        .collect();
    let row_tb: Vec<(f64, f64)> = bboxes_of(py, tatr_row_detections)
        .into_iter()
        .map(|b| (b.1, b.3))
        .collect();
    let row_confs: Vec<f64> = tatr_row_detections
        .iter()
        .map(|d| d.bind(py).get().confidence)
        .collect();
    let boundaries = rescue_rows::boundaries(
        &text_line_tb,
        &row_tb,
        &row_confs,
        row_confidence_threshold,
        max_overlap_frac,
    );
    if boundaries.is_empty() {
        return Ok(clone_lines(py, merged_lines));
    }
    let mut out: Vec<Py<TextLine>> = Vec::new();
    for ml_handle in merged_lines {
        let ml = ml_handle.bind(py).get();
        let ml_h = ml.bbox.3 - ml.bbox.1;
        if ml_h <= 0.0 {
            out.push(ml_handle.clone_ref(py));
            continue;
        }
        let lower = ml.bbox.1 + 0.2 * ml_h;
        let upper = ml.bbox.3 - 0.2 * ml_h;
        let mut inside: Vec<f64> = boundaries
            .iter()
            // A shifted divider from neighboring rows is not evidence that this
            // text row contains two rows. Both predicted row centers must belong
            // to the merged row before their boundary may split wrapped text.
            .filter(|b| {
                ml.bbox.1 <= b.previous_center
                    && b.previous_center <= ml.bbox.3
                    && ml.bbox.1 <= b.next_center
                    && b.next_center <= ml.bbox.3
                    && lower < b.position
                    && b.position < upper
            })
            .map(|b| b.position)
            .collect();
        inside.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if inside.is_empty() {
            out.push(ml_handle.clone_ref(py));
            continue;
        }
        let mut y_starts = vec![ml.bbox.1];
        y_starts.extend(inside.iter().copied());
        let mut y_ends = inside.clone();
        y_ends.push(ml.bbox.3);
        for (&y0, &y1) in y_starts.iter().zip(y_ends.iter()) {
            let mut kept_chars: Vec<Bbox> = Vec::new();
            let mut kept_tokens: Vec<Py<TextToken>> = Vec::new();
            for (ch, tok) in ml.chars.iter().zip(ml.tokens.iter()) {
                let cy = (ch.1 + ch.3) / 2.0;
                if y0 <= cy && cy <= y1 {
                    kept_chars.push(*ch);
                    kept_tokens.push(tok.clone_ref(py));
                }
            }
            out.push(Py::new(
                py,
                TextLine {
                    bbox: (ml.bbox.0, y0, ml.bbox.2, y1),
                    chars: Seq::new(kept_chars),
                    tokens: Seq::new(kept_tokens),
                },
            )?);
        }
    }
    Ok(sort_by_top(py, out))
}

/// Phase B: the non-overlapping cell grid from pre-merged lines and pre-derived separators.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_grid(
    py: Python<'_>,
    raw: &TableStructureResult,
    text_lines: &[Py<TextLine>],
    col_separators: Option<&[f64]>,
    layout_table_bbox: Option<Bbox>,
    column_separator_tolerance_px: f64,
    column_validation_min_gap_frac: f64,
    column_validation_gap_threshold_px: f64,
    span_min_overlap: f64,
    validate_columns: bool,
) -> PyResult<Py<TableGrid>> {
    let cols = bboxes_of(py, &detections_with_label(py, raw, "table column")?);
    let col_headers = bboxes_of(py, &detections_with_label(py, raw, "table column header")?);
    let prhs = bboxes_of(
        py,
        &detections_with_label(py, raw, "table projected row header")?,
    );
    let spans = bboxes_of(py, &detections_with_label(py, raw, "table spanning cell")?);
    let table_bbox =
        layout_table_bbox.unwrap_or((0.0, 0.0, raw.image_width as f64, raw.image_height as f64));
    let grid = |n_rows: i64, n_cols: i64, row_seps: Vec<f64>, col_seps: Vec<f64>, cells| {
        Py::new(
            py,
            TableGrid {
                n_rows,
                n_cols,
                row_separators: Seq::new(row_seps),
                col_separators: Seq::new(col_seps),
                cells: Seq::new(cells),
                table_bbox,
                image_width: raw.image_width,
                image_height: raw.image_height,
            },
        )
    };
    if cols.is_empty() && text_lines.is_empty() {
        return grid(0, 0, Vec::new(), Vec::new(), Vec::new());
    }
    let col_seps: Vec<f64> = match col_separators {
        Some(seps) => seps.to_vec(),
        None => derive_column_separators(
            py,
            raw,
            text_lines,
            layout_table_bbox,
            column_separator_tolerance_px,
            column_validation_min_gap_frac,
            column_validation_gap_threshold_px,
            validate_columns,
            true,
            false,
        )?,
    };
    let row_seps =
        table_lines::row_separators(&line_bboxes(py, text_lines), table_bbox.1, table_bbox.3);
    let n_cols = col_seps.len() as i64 - 1;
    let n_rows = row_seps.len() as i64 - 1;
    if n_cols <= 0 || n_rows <= 0 {
        return grid(n_rows.max(0), n_cols.max(0), row_seps, col_seps, Vec::new());
    }
    let flat = py.detach(|| {
        grid_cells::build_cells(
            &row_seps,
            &col_seps,
            &col_headers,
            &prhs,
            &spans,
            span_min_overlap,
        )
    });
    let mut cells = Vec::with_capacity(flat.len());
    for (rs, re, cs, ce, l, t, r, b, is_ch, is_sh, is_sp) in flat {
        cells.push(Py::new(
            py,
            TableCell {
                row_start: rs,
                row_end: re,
                col_start: cs,
                col_end: ce,
                bbox: (l, t, r, b),
                is_column_header: is_ch,
                is_section_header: is_sh,
                is_spanning: is_sp,
            },
        )?);
    }
    grid(n_rows, n_cols, row_seps, col_seps, cells)
}

/// Per token: `-2` outside the table, `-1` inside but in no cell, else the cell index.
fn grid_indices(
    py: Python<'_>,
    tokens: &[Py<TextToken>],
    table_offset: (f64, f64),
    grid: &TableGrid,
) -> Vec<i64> {
    let (table_l, table_t) = table_offset;
    let table_r = table_l + grid.image_width as f64;
    let table_b = table_t + grid.image_height as f64;
    let mut cx = Vec::with_capacity(tokens.len());
    let mut cy = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let b = tok.bind(py).get().bbox;
        cx.push((b.0 + b.2) / 2.0);
        cy.push((b.1 + b.3) / 2.0);
    }
    let cell_bboxes: Vec<Bbox> = grid.cells.iter().map(|c| c.bind(py).get().bbox).collect();
    py.detach(|| {
        assign_grid::assign(
            &cx,
            &cy,
            &cell_bboxes,
            table_l,
            table_t,
            table_r,
            table_b,
            GRID_CONTAINMENT_TOLERANCE_PX,
        )
    })
}

fn empty_buckets<V>(py: Python<'_>, grid: &TableGrid) -> OrderedMap<Vec<V>> {
    let mut buckets = OrderedMap::new();
    for cell in grid.cells.iter() {
        let c = cell.bind(py).get();
        buckets.set((c.row_start, c.col_start), Vec::new());
    }
    buckets
}

/// Centroid-assign pdfium chars to cells; cell text comes from the page text session over each
/// cell's tight char bbox.
pub(crate) fn assign_text_to_grid(
    py: Python<'_>,
    page_text: &PageText<'_>,
    page_chars: &[Py<TextToken>],
    table_offset: (f64, f64),
    grid: &TableGrid,
) -> PyResult<TokenAssignment> {
    let mut buckets: OrderedMap<Vec<Py<TextToken>>> = empty_buckets(py, grid);
    let mut unassigned: Vec<Py<TextToken>> = Vec::new();
    let mut n_in_table: i64 = 0;
    let mut n_in_cells: i64 = 0;
    for (ch, idx) in page_chars
        .iter()
        .zip(grid_indices(py, page_chars, table_offset, grid))
    {
        if idx == -2 {
            continue;
        }
        n_in_table += 1;
        if idx == -1 {
            unassigned.push(ch.clone_ref(py));
            continue;
        }
        n_in_cells += 1;
        let cell = grid.cells[idx as usize].bind(py).get();
        buckets
            .get_mut(&(cell.row_start, cell.col_start))
            .expect("bucket exists for every cell")
            .push(ch.clone_ref(py));
    }
    let mut cell_text: OrderedMap<String> = OrderedMap::new();
    let mut keys: Vec<CellKey> = Vec::new();
    let mut regions: Vec<(Bbox, Option<&[Py<TextToken>]>)> = Vec::new();
    for (key, chs) in buckets.entries.iter() {
        if chs.is_empty() {
            cell_text.set(*key, String::new());
            continue;
        }
        let bbox = tokens_bbox(py, chs).expect("non-empty cell tokens");
        keys.push(*key);
        regions.push((bbox, Some(chs.as_slice())));
    }
    for (key, text) in keys.into_iter().zip(page_text.region_texts(py, &regions)?) {
        cell_text.set(key, text);
    }
    Ok(TokenAssignment {
        cell_text: Map::new(cell_text.entries),
        unassigned: Seq::new(unassigned),
        n_chars_in_table: n_in_table,
        n_chars_in_cells: n_in_cells,
    })
}

/// Centroid-assign OCR tokens to cells; cell text is the tokens in `(y, x)` order joined by spaces.
pub(crate) fn assign_ocr_tokens_to_grid(
    py: Python<'_>,
    ocr_tokens: &[Py<TextToken>],
    table_offset: (f64, f64),
    grid: &TableGrid,
) -> PyResult<TokenAssignment> {
    let (table_l, table_t) = table_offset;
    let mut buckets: OrderedMap<Vec<(f64, f64, String)>> = empty_buckets(py, grid);
    let mut unassigned: Vec<Py<TextToken>> = Vec::new();
    let mut n_in_table: i64 = 0;
    let mut n_in_cells: i64 = 0;
    for (tok, idx) in ocr_tokens
        .iter()
        .zip(grid_indices(py, ocr_tokens, table_offset, grid))
    {
        if idx == -2 {
            continue;
        }
        n_in_table += 1;
        if idx == -1 {
            unassigned.push(tok.clone_ref(py));
            continue;
        }
        n_in_cells += 1;
        let cell = grid.cells[idx as usize].bind(py).get();
        let t = tok.bind(py).get();
        let (l, tp, r, b) = t.bbox;
        let cxc = (l + r) / 2.0 - table_l;
        let cyc = (tp + b) / 2.0 - table_t;
        buckets
            .get_mut(&(cell.row_start, cell.col_start))
            .expect("bucket exists for every cell")
            .push((cyc, cxc, t.text.clone()));
    }
    let mut cell_text: Vec<(CellKey, String)> = Vec::with_capacity(buckets.entries.len());
    for (key, items) in buckets.entries.iter_mut() {
        if items.is_empty() {
            cell_text.push((*key, String::new()));
            continue;
        }
        items.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.2.cmp(&b.2))
        });
        let joined: Vec<&str> = items.iter().map(|x| x.2.as_str()).collect();
        cell_text.push((*key, joined.join(" ")));
    }
    Ok(TokenAssignment {
        cell_text: Map::new(cell_text),
        unassigned: Seq::new(unassigned),
        n_chars_in_table: n_in_table,
        n_chars_in_cells: n_in_cells,
    })
}

/// Fold a short marker-only row (a footnote symbol on its own thin row) into the previous row's
/// first cell.
pub(crate) fn absorb_marker_only_rows(
    py: Python<'_>,
    grid: &TableGrid,
    cell_text: &[(CellKey, String)],
) -> Vec<(CellKey, String)> {
    if grid.n_rows < 2 {
        return cell_text.to_vec();
    }
    let n_rows = grid.n_rows as usize;
    let seps: &[f64] = &grid.row_separators;
    let row_heights: Vec<f64> = (0..n_rows).map(|i| seps[i + 1] - seps[i]).collect();
    if row_heights.is_empty() {
        return cell_text.to_vec();
    }
    let map = OrderedMap::from_entries(cell_text);
    let text_at = |r: i64, c: i64| map.get(&(r, c)).map(String::as_str).unwrap_or("");
    let col0_texts: Vec<String> = (0..n_rows)
        .map(|i| text_at(i as i64, 0).to_string())
        .collect();
    let other_nonempty: Vec<bool> = (0..n_rows)
        .map(|i| (1..grid.n_cols).any(|c| !py_strip(text_at(i as i64, c)).is_empty()))
        .collect();
    let changes = py.detach(|| absorb_markers::absorb(&row_heights, &col0_texts, &other_nonempty));
    let mut out = map;
    for (row, new_text) in changes {
        out.set((row as i64, 0), new_text);
    }
    out.entries
}

fn table_content(
    py: Python<'_>,
    grid: Py<TableGrid>,
    assignment: TokenAssignment,
) -> PyResult<Py<TableContent>> {
    let cell_text = absorb_marker_only_rows(py, grid.bind(py).get(), &assignment.cell_text);
    Py::new(
        py,
        TableContent {
            grid,
            cell_text: Map::new(cell_text),
            n_chars_in_cells: assignment.n_chars_in_cells,
            n_chars_unassigned: assignment.unassigned.len() as i64,
        },
    )
}

/// Native text-table construction and its TableContent:
/// structure from extracted chars carrying content-stream order, through the fixed guard order
/// (over-merge rescue, column refinement, stream-order merge, mild-over-segment re-bucket,
/// TATR-boundary rescue, snap-to-band), then centroid assignment and marker absorption.
#[pyfunction]
pub(crate) fn table_content_from_text(
    py: Python<'_>,
    raw: &Bound<'_, TableStructureResult>,
    det: &Bound<'_, LayoutDetection>,
    chars_in_region: Vec<Py<TextToken>>,
    text_ctx: &Bound<'_, PyAny>,
    crop_bbox: Bbox,
    table_offset: (f64, f64),
) -> PyResult<Py<TableContent>> {
    let raw = raw.get();
    let page_text = PageText::from_ctx(text_ctx)?;
    let is_table = label_value(py, &det.get().label)? == "table";
    let text_lines = detect_text_lines(
        py,
        &chars_in_region,
        table_offset,
        crop_bbox,
        DEFAULT_LINE_OVERLAP,
    )?;
    let tatr_rows = detections_with_label(py, raw, "table row")?;
    let high_conf_rows: Vec<&Py<TableDetection>> = tatr_rows
        .into_iter()
        .filter(|r| r.bind(py).get().confidence >= HIGH_CONF_ROW)
        .collect();
    let text_lines = rescue_overmerged_text_lines(
        py,
        text_lines,
        &chars_in_region,
        high_conf_rows.len(),
        table_offset,
        crop_bbox,
    )?;
    let col_seps = derive_column_separators(
        py,
        raw,
        &text_lines,
        Some(crop_bbox),
        DEFAULT_COLUMN_TOLERANCE_PX,
        DEFAULT_MIN_GAP_FRAC,
        DEFAULT_GAP_THRESHOLD_PX,
        true,
        is_table,
        is_table,
    )?;
    let mut merged_lines = merge_text_lines_by_stream_order(
        py,
        &text_lines,
        &chars_in_region,
        &col_seps,
        table_offset,
    )?;
    let n_high = high_conf_rows.len();
    if n_high >= 2 && n_high < merged_lines.len() && merged_lines.len() <= n_high + 2 {
        merged_lines = merge_text_lines_by_tatr_rows(
            py,
            &merged_lines,
            &high_conf_rows,
            DEFAULT_ROW_CONFIDENCE,
            DEFAULT_NMS_IOU,
        )?;
    }
    let merged_lines = rescue_undersegmented_merged_lines(
        py,
        &merged_lines,
        &text_lines,
        &high_conf_rows,
        DEFAULT_ROW_CONFIDENCE,
        DEFAULT_MAX_OVERLAP_FRAC,
    )?;
    let merged_lines =
        table_lines::snap_to_bands(py, &merged_lines, &bboxes_of(py, &high_conf_rows))?;
    let grid = build_grid(
        py,
        raw,
        &merged_lines,
        Some(&col_seps),
        Some(crop_bbox),
        DEFAULT_COLUMN_TOLERANCE_PX,
        DEFAULT_MIN_GAP_FRAC,
        DEFAULT_GAP_THRESHOLD_PX,
        DEFAULT_SPAN_MIN_OVERLAP,
        true,
    )?;
    let assignment = assign_text_to_grid(
        py,
        &page_text,
        &chars_in_region,
        table_offset,
        grid.bind(py).get(),
    )?;
    table_content(py, grid, assignment)
}

/// Native OCR-table construction after the OCR call: OCR tokens (page coords) through
/// line detection, unvalidated separators, the TATR-row merge, and OCR-token assignment. `None`
/// when there are no tokens, as the Python path returned.
#[pyfunction]
pub(crate) fn table_content_from_ocr(
    py: Python<'_>,
    raw: &Bound<'_, TableStructureResult>,
    ocr_tokens: Vec<Py<TextToken>>,
    crop_bbox: Bbox,
    table_offset: (f64, f64),
) -> PyResult<Option<Py<TableContent>>> {
    if ocr_tokens.is_empty() {
        return Ok(None);
    }
    let raw = raw.get();
    let text_lines = detect_text_lines(
        py,
        &ocr_tokens,
        table_offset,
        crop_bbox,
        DEFAULT_LINE_OVERLAP,
    )?;
    let col_seps = derive_column_separators(
        py,
        raw,
        &text_lines,
        Some(crop_bbox),
        DEFAULT_COLUMN_TOLERANCE_PX,
        DEFAULT_MIN_GAP_FRAC,
        DEFAULT_GAP_THRESHOLD_PX,
        false,
        true,
        false,
    )?;
    let tatr_rows = detections_with_label(py, raw, "table row")?;
    let merged_lines = merge_text_lines_by_tatr_rows(
        py,
        &text_lines,
        &tatr_rows,
        DEFAULT_ROW_CONFIDENCE,
        DEFAULT_NMS_IOU,
    )?;
    let grid = build_grid(
        py,
        raw,
        &merged_lines,
        Some(&col_seps),
        Some(crop_bbox),
        DEFAULT_COLUMN_TOLERANCE_PX,
        DEFAULT_MIN_GAP_FRAC,
        DEFAULT_GAP_THRESHOLD_PX,
        DEFAULT_SPAN_MIN_OVERLAP,
        true,
    )?;
    let assignment = assign_ocr_tokens_to_grid(py, &ocr_tokens, table_offset, grid.bind(py).get())?;
    Ok(Some(table_content(py, grid, assignment)?))
}

/// The orphan-band grid: a grid from explicit column separators over the band's lines, with no
/// TATR structure, assigned in page coords.
#[allow(clippy::too_many_arguments)]
pub(crate) fn column_separator_table_content(
    py: Python<'_>,
    band: &[Py<TextToken>],
    band_lines: &[Py<TextLine>],
    col_separators: &[f64],
    table_bbox: Bbox,
    page_width_px: i64,
    page_height_px: i64,
    page_text: &PageText<'_>,
) -> PyResult<Py<TableContent>> {
    let synth = TableStructureResult {
        detections: Seq::empty(),
        image_width: page_width_px,
        image_height: page_height_px,
    };
    let grid = build_grid(
        py,
        &synth,
        band_lines,
        Some(col_separators),
        Some(table_bbox),
        DEFAULT_COLUMN_TOLERANCE_PX,
        DEFAULT_MIN_GAP_FRAC,
        DEFAULT_GAP_THRESHOLD_PX,
        DEFAULT_SPAN_MIN_OVERLAP,
        false,
    )?;
    let assignment = assign_text_to_grid(py, page_text, band, (0.0, 0.0), grid.bind(py).get())?;
    table_content(py, grid, assignment)
}

/// Python entry for native orphan-band grid construction after its admission gate.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn table_content_from_column_separators(
    py: Python<'_>,
    band: Vec<Py<TextToken>>,
    band_lines: Vec<Py<TextLine>>,
    col_separators: Vec<f64>,
    table_bbox: Bbox,
    page_width_px: i64,
    page_height_px: i64,
    text_ctx: &Bound<'_, PyAny>,
) -> PyResult<Py<TableContent>> {
    let page_text = PageText::from_ctx(text_ctx)?;
    column_separator_table_content(
        py,
        &band,
        &band_lines,
        &col_separators,
        table_bbox,
        page_width_px,
        page_height_px,
        &page_text,
    )
}

fn rows_of(dets: &[Py<TableDetection>]) -> Vec<&Py<TableDetection>> {
    dets.iter().collect()
}

#[pyfunction]
#[pyo3(name = "rescue_overmerged_text_lines", signature = (text_lines, chars_in_region, target_rows, *, table_offset, crop_bbox))]
pub(crate) fn rescue_overmerged_text_lines_py(
    py: Python<'_>,
    text_lines: Vec<Py<TextLine>>,
    chars_in_region: Vec<Py<TextToken>>,
    target_rows: usize,
    table_offset: (f64, f64),
    crop_bbox: Bbox,
) -> PyResult<Vec<Py<TextLine>>> {
    rescue_overmerged_text_lines(
        py,
        text_lines,
        &chars_in_region,
        target_rows,
        table_offset,
        crop_bbox,
    )
}

#[pyfunction]
#[pyo3(name = "derive_column_separators", signature = (
    result, text_lines, *, layout_table_bbox = None, column_separator_tolerance_px = 15.0,
    column_validation_min_gap_frac = 0.5, column_validation_gap_threshold_px = 3.0,
    validate_columns = true, skip_leader_dots = true, reject_intra_word_separators = false,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn derive_column_separators_py(
    py: Python<'_>,
    result: &Bound<'_, TableStructureResult>,
    text_lines: Vec<Py<TextLine>>,
    layout_table_bbox: Option<Bbox>,
    column_separator_tolerance_px: f64,
    column_validation_min_gap_frac: f64,
    column_validation_gap_threshold_px: f64,
    validate_columns: bool,
    skip_leader_dots: bool,
    reject_intra_word_separators: bool,
) -> PyResult<Vec<f64>> {
    derive_column_separators(
        py,
        result.get(),
        &text_lines,
        layout_table_bbox,
        column_separator_tolerance_px,
        column_validation_min_gap_frac,
        column_validation_gap_threshold_px,
        validate_columns,
        skip_leader_dots,
        reject_intra_word_separators,
    )
}

/// The validator alone, for pinning the crossing vote, the dot-leader skip, and the intra-word
/// veto against separator sets a full derive would not let a test choose.
#[pyfunction]
#[pyo3(name = "validate_column_separators", signature = (
    col_seps, text_lines, *, min_lines_with_gap_frac = 0.5, gap_threshold_px = 3.0,
    skip_leader_dots = true, reject_intra_word_separators = false,
))]
pub(crate) fn validate_column_separators_py(
    py: Python<'_>,
    col_seps: Vec<f64>,
    text_lines: Vec<Py<TextLine>>,
    min_lines_with_gap_frac: f64,
    gap_threshold_px: f64,
    skip_leader_dots: bool,
    reject_intra_word_separators: bool,
) -> Vec<f64> {
    let line_chars = line_chars_for_validation(py, &text_lines);
    py.detach(|| {
        column_separators::validate_column_separators(
            &col_seps,
            &line_chars,
            min_lines_with_gap_frac,
            gap_threshold_px,
            skip_leader_dots,
            reject_intra_word_separators,
        )
    })
}

#[pyfunction]
#[pyo3(name = "merge_text_lines_by_stream_order", signature = (text_lines, chars_in_table, *, col_separators, table_offset))]
pub(crate) fn merge_text_lines_by_stream_order_py(
    py: Python<'_>,
    text_lines: Vec<Py<TextLine>>,
    chars_in_table: Vec<Py<TextToken>>,
    col_separators: Vec<f64>,
    table_offset: (f64, f64),
) -> PyResult<Vec<Py<TextLine>>> {
    merge_text_lines_by_stream_order(
        py,
        &text_lines,
        &chars_in_table,
        &col_separators,
        table_offset,
    )
}

#[pyfunction]
#[pyo3(name = "merge_text_lines_by_tatr_rows", signature = (text_lines, tatr_row_detections, *, row_confidence_threshold = 0.5, nms_iou_threshold = 0.5))]
pub(crate) fn merge_text_lines_by_tatr_rows_py(
    py: Python<'_>,
    text_lines: Vec<Py<TextLine>>,
    tatr_row_detections: Vec<Py<TableDetection>>,
    row_confidence_threshold: f64,
    nms_iou_threshold: f64,
) -> PyResult<Vec<Py<TextLine>>> {
    merge_text_lines_by_tatr_rows(
        py,
        &text_lines,
        &rows_of(&tatr_row_detections),
        row_confidence_threshold,
        nms_iou_threshold,
    )
}

#[pyfunction]
#[pyo3(name = "rescue_undersegmented_merged_lines", signature = (merged_lines, text_lines, tatr_row_detections, *, row_confidence_threshold = 0.5, max_overlap_frac = 0.05))]
pub(crate) fn rescue_undersegmented_merged_lines_py(
    py: Python<'_>,
    merged_lines: Vec<Py<TextLine>>,
    text_lines: Vec<Py<TextLine>>,
    tatr_row_detections: Vec<Py<TableDetection>>,
    row_confidence_threshold: f64,
    max_overlap_frac: f64,
) -> PyResult<Vec<Py<TextLine>>> {
    rescue_undersegmented_merged_lines(
        py,
        &merged_lines,
        &text_lines,
        &rows_of(&tatr_row_detections),
        row_confidence_threshold,
        max_overlap_frac,
    )
}

#[pyfunction]
#[pyo3(name = "snap_lines_to_tatr_bands")]
pub(crate) fn snap_lines_to_tatr_bands_py(
    py: Python<'_>,
    merged_lines: Vec<Py<TextLine>>,
    high_conf_rows: Vec<Py<TableDetection>>,
) -> PyResult<Vec<Py<TextLine>>> {
    table_lines::snap_to_bands(py, &merged_lines, &bboxes_of(py, &rows_of(&high_conf_rows)))
}

#[pyfunction]
#[pyo3(name = "build_grid", signature = (
    result, text_lines, *, col_separators = None, layout_table_bbox = None,
    column_separator_tolerance_px = 15.0, column_validation_min_gap_frac = 0.5,
    column_validation_gap_threshold_px = 3.0, span_min_overlap = 0.5, validate_columns = true,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_grid_py(
    py: Python<'_>,
    result: &Bound<'_, TableStructureResult>,
    text_lines: Vec<Py<TextLine>>,
    col_separators: Option<Vec<f64>>,
    layout_table_bbox: Option<Bbox>,
    column_separator_tolerance_px: f64,
    column_validation_min_gap_frac: f64,
    column_validation_gap_threshold_px: f64,
    span_min_overlap: f64,
    validate_columns: bool,
) -> PyResult<Py<TableGrid>> {
    build_grid(
        py,
        result.get(),
        &text_lines,
        col_separators.as_deref(),
        layout_table_bbox,
        column_separator_tolerance_px,
        column_validation_min_gap_frac,
        column_validation_gap_threshold_px,
        span_min_overlap,
        validate_columns,
    )
}

#[pyfunction]
#[pyo3(name = "assign_text_to_grid")]
pub(crate) fn assign_text_to_grid_py(
    py: Python<'_>,
    ctx: &Bound<'_, PyAny>,
    page_chars: Vec<Py<TextToken>>,
    table_offset: (f64, f64),
    grid: &Bound<'_, TableGrid>,
) -> PyResult<TokenAssignment> {
    let page_text = PageText::from_ctx(ctx)?;
    assign_text_to_grid(py, &page_text, &page_chars, table_offset, grid.get())
}

#[pyfunction]
#[pyo3(name = "assign_ocr_tokens_to_grid")]
pub(crate) fn assign_ocr_tokens_to_grid_py(
    py: Python<'_>,
    ocr_tokens: Vec<Py<TextToken>>,
    table_offset: (f64, f64),
    grid: &Bound<'_, TableGrid>,
) -> PyResult<TokenAssignment> {
    assign_ocr_tokens_to_grid(py, &ocr_tokens, table_offset, grid.get())
}

/// The raw centroid assignment (`-2` outside, `-1` no cell, else cell index), for the test that
/// pins the containment tolerance.
#[pyfunction]
pub(crate) fn assign_grid_indices(
    py: Python<'_>,
    tokens: Vec<Py<TextToken>>,
    table_offset: (f64, f64),
    grid: &Bound<'_, TableGrid>,
) -> Vec<i64> {
    grid_indices(py, &tokens, table_offset, grid.get())
}

#[pyfunction]
#[pyo3(name = "absorb_marker_only_rows")]
pub(crate) fn absorb_marker_only_rows_py<'py>(
    py: Python<'py>,
    grid: &Bound<'py, TableGrid>,
    cell_text: Map<CellKey, String>,
) -> PyResult<Bound<'py, PyMappingProxy>> {
    let out = Map::new(absorb_marker_only_rows(py, grid.get(), &cell_text));
    Ok(PyField::to_py(&out, py)?.cast_into::<PyMappingProxy>()?)
}
