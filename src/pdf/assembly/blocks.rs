//! Four-sensor page assembly: partition chars and OCR spans, build region blocks,
//! recover orphans, normalize blocks and tally lossless character assignment.
//!
//! The table callback retains Python model orchestration and resource lifetimes;
//! table-grid algorithms run in `pdf::table`.

use pyo3::prelude::*;
use pyo3::types::PyList;

use super::labels::{label_value, TEXT_LABEL_KINDS};
use super::orphans::{recover_orphans, OrphanConfig};
use super::rotated::{build_rotated_text_blocks, partition_rotated_chars, ROTATION_TOLERANCE_RAD};
use crate::pdf::layout::bbox::{
    bbox_area, contains_centroid_of, is_covered_by_layout_union, HERON_CENTROID_SLACK_PX,
};
use crate::pdf::layout::ocr_spans::{join_text_spans, ocr_rows_for_region};
use crate::pdf::layout::python_text::py_strip;
use crate::pdf::layout::text_lines::detect_text_lines;
use crate::pdf::parse::page_geometry::{
    cluster_lines_to_paragraphs, is_degenerate_bbox, redundant_to_text_regions, tokens_bbox,
};
use crate::pdf::parse::page_partition::{assign_chars_to_regions, assign_spans_to_regions};
use crate::pdf::parse::parse_types::{
    BitmapRects, ContentBlock, LayoutDetection, LayoutResult, TextLine, TextToken,
};
use crate::pdf::table::region_text::{PageText, PxToPt};

type Bbox = (f64, f64, f64, f64);
/// One OCR span projected to page coords: `(bbox_px, text)`.
pub(crate) type Span = (Bbox, String);
/// `(blocks, n_chars_assigned, n_chars_unassigned)`.
pub(crate) type PageBlocks = (Vec<Py<ContentBlock>>, i64, i64);

/// `_TABLE_LIKE_LABELS`: regions routed through TATR.
const TABLE_LIKE_LABELS: [&str; 2] = ["table", "document_index"];
/// `_BODY_TEXT_LABELS`: regions whose lines feed the heading classifier's page font statistics.
const BODY_TEXT_LABELS: [&str; 1] = ["text"];
/// `_OCR_ROWS_MERGE_KINDS`: kinds whose OCR rows collapse into one block.
const OCR_ROWS_MERGE_KINDS: [&str; 5] = [
    "list_item",
    "caption",
    "footnote",
    "title",
    "section_header",
];
/// `_PICTURE_AS_FORM_PAGE_FRAC`: a picture covering this much of a fully scanned page is a form.
const PICTURE_AS_FORM_PAGE_FRAC: f64 = 0.5;
/// `_PICTURE_PER_ROW_THRESHOLD`: such a form needs this many OCR rows to be emitted row by row.
const PICTURE_PER_ROW_THRESHOLD: usize = 8;
const DEFAULT_LINE_OVERLAP: f64 = 0.5;

/// `ReadingOrderConfig` defaults.
const READING_ORDER_WIDTH_MULT: f64 = 1.3;
const READING_ORDER_MIN_OVERLAPS: usize = 2;
const READING_ORDER_DENSITY_THRESHOLD: f64 = 0.9;
const READING_ORDER_W_EDGE: f64 = 1.0;
const READING_ORDER_TAU_OVERLAP: f64 = 0.1;
const TITLE_KINDS: [&str; 3] = ["title", "page_header", "page_footer"];

/// The block-level thresholds of `AssemblyConfig`, read once per page.
pub(crate) struct BlockConfig {
    pub(crate) bitmap_rect_min_area_px: f64,
    pub(crate) bitmap_rect_layout_overlap_threshold: f64,
    pub(crate) bitmap_rect_layout_text_redundancy_count: usize,
    pub(crate) degenerate_block_max_dim_px: f64,
    pub(crate) orphans: OrphanConfig,
}

impl BlockConfig {
    pub(crate) fn from_py(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(BlockConfig {
            bitmap_rect_min_area_px: config.getattr("bitmap_rect_min_area_px")?.extract()?,
            bitmap_rect_layout_overlap_threshold: config
                .getattr("bitmap_rect_layout_overlap_threshold")?
                .extract()?,
            bitmap_rect_layout_text_redundancy_count: config
                .getattr("bitmap_rect_layout_text_redundancy_count")?
                .extract()?,
            degenerate_block_max_dim_px: config
                .getattr("degenerate_block_max_dim_px")?
                .extract()?,
            orphans: OrphanConfig::from_py(config)?,
        })
    }
}

fn block(
    py: Python<'_>,
    coords: &PxToPt,
    kind: &str,
    text: String,
    bbox_px: Bbox,
    source: &str,
    confidence: Option<f64>,
) -> PyResult<Py<ContentBlock>> {
    Py::new(
        py,
        ContentBlock {
            kind: kind.to_string(),
            text,
            bbox: coords.convert(bbox_px),
            bbox_px,
            source: source.to_string(),
            confidence,
            table: None,
            repeated_boilerplate: false,
        },
    )
}

fn source_for(text: &str, when_text: &str) -> &'static str {
    if text.is_empty() {
        "none"
    } else if when_text == "ocr" {
        "ocr"
    } else {
        "text_extract"
    }
}

/// `_region_text_block`: a block at the detection's bbox (or `bbox_px`) carrying its kind and
/// confidence.
fn region_text_block(
    py: Python<'_>,
    coords: &PxToPt,
    det: &LayoutDetection,
    kind: &str,
    text: String,
    source: &str,
    bbox_px: Option<Bbox>,
) -> PyResult<Py<ContentBlock>> {
    let bbox = bbox_px.unwrap_or(det.bbox);
    block(py, coords, kind, text, bbox, source, Some(det.confidence))
}

/// `extract_region_text(ctx, bbox, chars=...)` followed by `.strip()`.
fn region_text(
    py: Python<'_>,
    page_text: &PageText<'_>,
    bbox: Bbox,
    chars: &[Py<TextToken>],
) -> PyResult<String> {
    let text = page_text
        .region_texts(py, &[(bbox, Some(chars))])?
        .remove(0);
    Ok(py_strip(&text).to_string())
}

/// `" ".join(t.strip() for _, t in row if t and t.strip())`.
fn row_text(row: &[&Span]) -> String {
    row.iter()
        .map(|(_, t)| py_strip(t))
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// `ocr_rows_for_region` over `(bbox, text)` spans: rows of the spans whose centroid lies in the
/// region (with `tol` slack), grouped by y-overlap and ordered top-to-bottom, left-to-right.
pub(crate) fn ocr_rows(region: Bbox, spans: &[Span], tol: f64) -> Vec<Vec<&Span>> {
    let bboxes: Vec<Bbox> = spans.iter().map(|(b, _)| *b).collect();
    ocr_rows_for_region(region, bboxes, tol)
        .into_iter()
        .map(|row| row.into_iter().map(|i| &spans[i]).collect())
        .collect()
}

/// `ocr_row_to_block`: one block over a row's union bbox with its texts joined.
fn ocr_row_to_block(
    py: Python<'_>,
    coords: &PxToPt,
    row: &[&Span],
    kind: &str,
    confidence: Option<f64>,
) -> PyResult<Py<ContentBlock>> {
    let text = row_text(row);
    let bbox_px = row
        .iter()
        .map(|(b, _)| *b)
        .reduce(|(al, at, ar, ab), (l, t, r, b)| (al.min(l), at.min(t), ar.max(r), ab.max(b)))
        .expect("a row has at least one span");
    let source = source_for(&text, "ocr");
    block(py, coords, kind, text, bbox_px, source, confidence)
}

/// `ocr_text_for_region`: the region's OCR rows' texts joined by single spaces.
fn ocr_text_for_region(region: Bbox, spans: &[Span], tol: f64) -> String {
    let rows = ocr_rows(region, spans, tol);
    if rows.is_empty() {
        return String::new();
    }
    join_text_spans(
        rows.iter()
            .flat_map(|row| row.iter().map(|(_, t)| t.clone()))
            .collect(),
    )
}

/// `orphan_ocr_span_blocks`: OCR spans whose centroid lies in no emitted block become `text`
/// blocks of their own.
pub(crate) fn orphan_ocr_span_blocks(
    py: Python<'_>,
    coords: &PxToPt,
    blocks: &[Py<ContentBlock>],
    ocr_spans_in_page: &[Span],
) -> PyResult<Vec<Py<ContentBlock>>> {
    let claim_bboxes: Vec<Bbox> = blocks.iter().map(|b| b.bind(py).get().bbox_px).collect();
    let mut out = Vec::new();
    for (span_bbox, span_text) in ocr_spans_in_page {
        let text = py_strip(span_text);
        if text.is_empty() {
            continue;
        }
        if claim_bboxes
            .iter()
            .any(|&claim| contains_centroid_of(claim, *span_bbox, 0.0))
        {
            continue;
        }
        out.push(block(
            py,
            coords,
            "text",
            text.to_string(),
            *span_bbox,
            "ocr",
            None,
        )?);
    }
    Ok(out)
}

struct Region<'a> {
    det: &'a LayoutDetection,
    kind: String,
}

/// `_text_blocks_from_chars`: a merge-kind region is one block over its chars' tight bbox; any
/// other text region splits into one block per paragraph cluster when there are several, else
/// one block over all its chars.
fn text_blocks_from_chars(
    py: Python<'_>,
    page_text: &PageText<'_>,
    region: &Region<'_>,
    chars_in_region: &[Py<TextToken>],
    region_lines: &[Py<TextLine>],
) -> PyResult<Vec<Py<ContentBlock>>> {
    let coords = page_text.coords();
    let single = |py: Python<'_>| -> PyResult<Vec<Py<ContentBlock>>> {
        let text = match tokens_bbox(py, chars_in_region) {
            Some(tight) => region_text(py, page_text, tight, chars_in_region)?,
            None => String::new(),
        };
        let source = source_for(&text, "text_extract");
        Ok(vec![region_text_block(
            py,
            &coords,
            region.det,
            &region.kind,
            text,
            source,
            None,
        )?])
    };
    if OCR_ROWS_MERGE_KINDS.contains(&region.kind.as_str()) {
        return single(py);
    }
    let clusters = cluster_lines_to_paragraphs(py, region_lines)?;
    if clusters.len() > 1 {
        let mut out: Vec<Py<ContentBlock>> = Vec::new();
        for cluster in &clusters {
            let cluster_tokens: Vec<Py<TextToken>> = cluster
                .iter()
                .flat_map(|ln| ln.bind(py).get().tokens.iter().map(|t| t.clone_ref(py)))
                .collect();
            if cluster_tokens.is_empty() {
                continue;
            }
            let Some(tight) = tokens_bbox(py, &cluster_tokens) else {
                continue;
            };
            let text = region_text(py, page_text, tight, &cluster_tokens)?;
            let source = source_for(&text, "text_extract");
            out.push(region_text_block(
                py,
                &coords,
                region.det,
                &region.kind,
                text,
                source,
                Some(tight),
            )?);
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    single(py)
}

/// `_text_blocks_from_ocr`: a charless text region reads its OCR rows; merge kinds collapse the
/// rows into one block, other kinds emit one block per row.
fn text_blocks_from_ocr(
    py: Python<'_>,
    coords: &PxToPt,
    region: &Region<'_>,
    spans_in_region: &[Span],
) -> PyResult<Vec<Py<ContentBlock>>> {
    let rows = ocr_rows(region.det.bbox, spans_in_region, HERON_CENTROID_SLACK_PX);
    if rows.is_empty() {
        return Ok(vec![region_text_block(
            py,
            coords,
            region.det,
            &region.kind,
            String::new(),
            "none",
            None,
        )?]);
    }
    if OCR_ROWS_MERGE_KINDS.contains(&region.kind.as_str()) {
        let all: Vec<&Span> = rows.iter().flatten().copied().collect();
        let text = row_text(&all);
        let source = source_for(&text, "ocr");
        return Ok(vec![region_text_block(
            py,
            coords,
            region.det,
            &region.kind,
            text,
            source,
            None,
        )?]);
    }
    rows.iter()
        .map(|row| ocr_row_to_block(py, coords, row, &region.kind, Some(region.det.confidence)))
        .collect()
}

/// `_build_text_block`: chars when the region has any, else its OCR rows.
fn build_text_block(
    py: Python<'_>,
    page_text: &PageText<'_>,
    region: &Region<'_>,
    chars_in_region: &[Py<TextToken>],
    region_lines: &[Py<TextLine>],
    spans_in_region: &[Span],
) -> PyResult<Vec<Py<ContentBlock>>> {
    if !chars_in_region.is_empty() {
        return text_blocks_from_chars(py, page_text, region, chars_in_region, region_lines);
    }
    text_blocks_from_ocr(py, &page_text.coords(), region, spans_in_region)
}

/// `_build_picture_block`: a picture with chars is read as text; a charless picture spanning a
/// fully scanned page with enough OCR rows is a form emitted row by row; otherwise its OCR text.
fn build_picture_block(
    py: Python<'_>,
    page_text: &PageText<'_>,
    region: &Region<'_>,
    chars_in_region: &[Py<TextToken>],
    spans_in_region: &[Span],
    page_area_px: f64,
    page_is_fully_scanned: bool,
) -> PyResult<Vec<Py<ContentBlock>>> {
    let coords = page_text.coords();
    if !chars_in_region.is_empty() {
        let text = match tokens_bbox(py, chars_in_region) {
            Some(tight) => region_text(py, page_text, tight, chars_in_region)?,
            None => String::new(),
        };
        let source = source_for(&text, "text_extract");
        return Ok(vec![region_text_block(
            py,
            &coords,
            region.det,
            &region.kind,
            text,
            source,
            None,
        )?]);
    }
    let rows = ocr_rows(region.det.bbox, spans_in_region, HERON_CENTROID_SLACK_PX);
    let page_spanning = page_area_px > 0.0
        && bbox_area(region.det.bbox) / page_area_px >= PICTURE_AS_FORM_PAGE_FRAC;
    if page_is_fully_scanned && page_spanning && rows.len() >= PICTURE_PER_ROW_THRESHOLD {
        return rows
            .iter()
            .map(|row| ocr_row_to_block(py, &coords, row, "text", Some(region.det.confidence)))
            .collect();
    }
    let ocr_text = rows
        .iter()
        .map(|row| row_text(row))
        .collect::<Vec<_>>()
        .join(" ");
    let source = source_for(&ocr_text, "ocr");
    Ok(vec![region_text_block(
        py,
        &coords,
        region.det,
        &region.kind,
        ocr_text,
        source,
        None,
    )?])
}

/// `_append_uncovered_bitmap_blocks`: bitmap rects large enough, not covered by the layout, and
/// not decoration behind text become `picture` blocks carrying the OCR text of spans no region
/// claimed.
fn uncovered_bitmap_blocks(
    py: Python<'_>,
    coords: &PxToPt,
    bitmap_rects: &BitmapRects,
    layout: &LayoutResult,
    dets: &[Region<'_>],
    spans_unclaimed: &[Span],
    cfg: &BlockConfig,
) -> PyResult<Vec<Py<ContentBlock>>> {
    let layout_bboxes: Vec<Bbox> = layout
        .detections
        .iter()
        .map(|d| d.bind(py).get().bbox)
        .collect();
    let text_region_bboxes: Vec<Bbox> = dets
        .iter()
        .filter(|r| TEXT_LABEL_KINDS.contains(&r.kind.as_str()))
        .map(|r| r.det.bbox)
        .collect();
    let mut out = Vec::new();
    for rect in bitmap_rects.rects.iter() {
        let rect_bbox = rect.bind(py).get().bbox_px;
        if bbox_area(rect_bbox) < cfg.bitmap_rect_min_area_px {
            continue;
        }
        if is_covered_by_layout_union(
            rect_bbox,
            layout_bboxes.clone(),
            cfg.bitmap_rect_layout_overlap_threshold,
        ) {
            continue;
        }
        if redundant_to_text_regions(
            rect_bbox,
            &text_region_bboxes,
            cfg.bitmap_rect_layout_text_redundancy_count,
        ) {
            continue;
        }
        let ocr_text = ocr_text_for_region(rect_bbox, spans_unclaimed, 0.0);
        let source = source_for(&ocr_text, "ocr");
        out.push(block(
            py, coords, "picture", ocr_text, rect_bbox, source, None,
        )?);
    }
    Ok(out)
}

type BlockPass = fn(Python<'_>, Vec<Bound<'_, PyAny>>) -> PyResult<Vec<Py<PyAny>>>;

fn bound_blocks<'py>(py: Python<'py>, blocks: &[Py<ContentBlock>]) -> Vec<Bound<'py, PyAny>> {
    blocks
        .iter()
        .map(|b| b.bind(py).clone().into_any())
        .collect()
}

fn typed_blocks(py: Python<'_>, out: Vec<Py<PyAny>>) -> PyResult<Vec<Py<ContentBlock>>> {
    out.into_iter()
        .map(|b| Ok(b.into_bound(py).cast_into::<ContentBlock>()?.unbind()))
        .collect()
}

fn run_pass(
    py: Python<'_>,
    blocks: Vec<Py<ContentBlock>>,
    pass: BlockPass,
) -> PyResult<Vec<Py<ContentBlock>>> {
    typed_blocks(py, pass(py, bound_blocks(py, &blocks))?)
}

/// `order_blocks` with the default `ReadingOrderConfig`: a permutation of the blocks.
fn order_blocks(
    py: Python<'_>,
    blocks: Vec<Py<ContentBlock>>,
    page_width_px: i64,
    page_height_px: i64,
) -> PyResult<Vec<Py<ContentBlock>>> {
    if blocks.len() <= 1 {
        return Ok(blocks);
    }
    let mut l = Vec::with_capacity(blocks.len());
    let mut t = Vec::with_capacity(blocks.len());
    let mut r = Vec::with_capacity(blocks.len());
    let mut b = Vec::with_capacity(blocks.len());
    let mut is_title = Vec::with_capacity(blocks.len());
    for blk in &blocks {
        let bb = blk.bind(py).get();
        l.push(bb.bbox_px.0);
        t.push(bb.bbox_px.1);
        r.push(bb.bbox_px.2);
        b.push(bb.bbox_px.3);
        is_title.push(TITLE_KINDS.contains(&bb.kind.as_str()));
    }
    let perm = crate::pdf::layout::reading_order::order_blocks_native(
        py,
        l,
        t,
        r,
        b,
        is_title,
        page_width_px as f64,
        page_height_px as f64,
        READING_ORDER_WIDTH_MULT,
        READING_ORDER_MIN_OVERLAPS,
        READING_ORDER_DENSITY_THRESHOLD,
        READING_ORDER_W_EDGE,
        READING_ORDER_TAU_OVERLAP,
    )?;
    Ok(perm.into_iter().map(|i| blocks[i].clone_ref(py)).collect())
}

/// One pass of the block-normalization chain. The chain is data (`NORMALIZE_CHAIN`), so the
/// HYBRID and FAST routes cannot silently diverge: FAST runs the same ordered sequence minus the
/// passes marked `hybrid_only` (the heron false-positive demotes it never needs), and the ordered
/// names are exposed for the test that pins them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    PromoteBlocksToHeadings,
    DemoteSentenceLikeHeadings,
    DemoteListMarkerLeadInHeadings,
    DemoteBareDateHeadings,
    SplitMultiHeadingBlocks,
    SplitMultiLinePageBandBlocks,
    MergePageBandRows,
    OrderBlocks,
    DemoteAlphalessHeadings,
    DemoteTableLeadInHeadings,
    DemoteColonTerminatedCapsHeadings,
    DemoteCodeBlocksWithProseContent,
    DropOrphanListMarkerBlocks,
}

impl Pass {
    fn name(self) -> &'static str {
        match self {
            Pass::PromoteBlocksToHeadings => "promote_blocks_to_headings",
            Pass::DemoteSentenceLikeHeadings => "demote_sentence_like_headings",
            Pass::DemoteListMarkerLeadInHeadings => "demote_list_marker_lead_in_headings",
            Pass::DemoteBareDateHeadings => "demote_bare_date_headings",
            Pass::SplitMultiHeadingBlocks => "split_multi_heading_blocks",
            Pass::SplitMultiLinePageBandBlocks => "split_multi_line_page_band_blocks",
            Pass::MergePageBandRows => "merge_page_band_rows",
            Pass::OrderBlocks => "order_blocks",
            Pass::DemoteAlphalessHeadings => "demote_alphaless_headings",
            Pass::DemoteTableLeadInHeadings => "demote_table_lead_in_headings",
            Pass::DemoteColonTerminatedCapsHeadings => "demote_colon_terminated_caps_headings",
            Pass::DemoteCodeBlocksWithProseContent => "demote_code_blocks_with_prose_content",
            Pass::DropOrphanListMarkerBlocks => "drop_orphan_list_marker_blocks",
        }
    }

    fn hybrid_only(self) -> bool {
        matches!(
            self,
            Pass::DemoteListMarkerLeadInHeadings
                | Pass::DemoteBareDateHeadings
                | Pass::DemoteTableLeadInHeadings
                | Pass::DemoteColonTerminatedCapsHeadings
                | Pass::DemoteCodeBlocksWithProseContent
        )
    }
}

/// The full ordered HYBRID sequence; `order_blocks` splits it into pre- and post-reading-order
/// passes.
const NORMALIZE_CHAIN: [Pass; 13] = [
    Pass::PromoteBlocksToHeadings,
    Pass::DemoteSentenceLikeHeadings,
    Pass::DemoteListMarkerLeadInHeadings,
    Pass::DemoteBareDateHeadings,
    Pass::SplitMultiHeadingBlocks,
    Pass::SplitMultiLinePageBandBlocks,
    Pass::MergePageBandRows,
    Pass::OrderBlocks,
    Pass::DemoteAlphalessHeadings,
    Pass::DemoteTableLeadInHeadings,
    Pass::DemoteColonTerminatedCapsHeadings,
    Pass::DemoteCodeBlocksWithProseContent,
    Pass::DropOrphanListMarkerBlocks,
];

fn chain_for(hybrid: bool) -> impl Iterator<Item = Pass> {
    NORMALIZE_CHAIN
        .into_iter()
        .filter(move |p| hybrid || !p.hybrid_only())
}

fn run_named_pass(
    py: Python<'_>,
    pass: Pass,
    blocks: Vec<Py<ContentBlock>>,
    page_lines: &[Py<TextLine>],
    page_width_px: i64,
    page_height_px: i64,
) -> PyResult<Vec<Py<ContentBlock>>> {
    use crate::pdf::layout::block_passes as passes;
    match pass {
        Pass::PromoteBlocksToHeadings => {
            let lines: Vec<Bound<'_, PyAny>> = page_lines
                .iter()
                .map(|l| l.bind(py).clone().into_any())
                .collect();
            typed_blocks(
                py,
                crate::pdf::layout::heading_score::promote_blocks_to_headings_native(
                    py,
                    bound_blocks(py, &blocks),
                    lines,
                )?,
            )
        }
        Pass::DemoteSentenceLikeHeadings => {
            run_pass(py, blocks, passes::demote_sentence_like_headings)
        }
        Pass::DemoteListMarkerLeadInHeadings => {
            run_pass(py, blocks, passes::demote_list_marker_lead_in_headings)
        }
        Pass::DemoteBareDateHeadings => run_pass(py, blocks, passes::demote_bare_date_headings),
        Pass::SplitMultiHeadingBlocks => run_pass(py, blocks, passes::split_multi_heading_blocks),
        Pass::SplitMultiLinePageBandBlocks => {
            run_pass(py, blocks, passes::split_multi_line_page_band_blocks)
        }
        Pass::MergePageBandRows => run_pass(py, blocks, passes::merge_page_band_rows),
        Pass::OrderBlocks => order_blocks(py, blocks, page_width_px, page_height_px),
        Pass::DemoteAlphalessHeadings => run_pass(py, blocks, passes::demote_alphaless_headings),
        Pass::DemoteTableLeadInHeadings => {
            run_pass(py, blocks, passes::demote_table_lead_in_headings)
        }
        Pass::DemoteColonTerminatedCapsHeadings => {
            run_pass(py, blocks, passes::demote_colon_terminated_caps_headings)
        }
        Pass::DemoteCodeBlocksWithProseContent => {
            run_pass(py, blocks, passes::demote_code_blocks_with_prose_content)
        }
        Pass::DropOrphanListMarkerBlocks => typed_blocks(
            py,
            passes::drop_orphan_list_marker_blocks(bound_blocks(py, &blocks))?,
        ),
    }
}

/// `normalize_blocks`: the ordered pass chain shared by the HYBRID and FAST routes. `hybrid`
/// enables the heron-only false-positive demotes.
pub(crate) fn normalize_blocks(
    py: Python<'_>,
    mut blocks: Vec<Py<ContentBlock>>,
    page_lines: &[Py<TextLine>],
    page_width_px: i64,
    page_height_px: i64,
    hybrid: bool,
) -> PyResult<Vec<Py<ContentBlock>>> {
    for pass in chain_for(hybrid) {
        blocks = run_named_pass(py, pass, blocks, page_lines, page_width_px, page_height_px)?;
    }
    Ok(blocks)
}

/// The ordered pass names `normalize_blocks` runs for a route, for the test that pins the chain.
#[pyfunction]
pub(crate) fn normalize_block_passes(hybrid: bool) -> Vec<&'static str> {
    chain_for(hybrid).map(Pass::name).collect()
}

/// `_build_blocks`: join the four sensors into ordered `ContentBlock`s for one page. Returns the
/// blocks and the assignment tally `(n_chars_assigned, n_chars_unassigned)`. This accounts for
/// partitioning; later normalization/suppression can remove text from final emitted blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_blocks(
    py: Python<'_>,
    layout: &LayoutResult,
    bitmap_rects: &BitmapRects,
    page_chars: &[Py<TextToken>],
    page_text: &PageText<'_>,
    ocr_spans_in_page: &[Span],
    page_width_px: i64,
    page_height_px: i64,
    cfg: &BlockConfig,
    table_block: &Bound<'_, PyAny>,
) -> PyResult<PageBlocks> {
    let coords = page_text.coords();
    let page_bbox: Bbox = (0.0, 0.0, page_width_px as f64, page_height_px as f64);
    let mut blocks: Vec<Py<ContentBlock>> = Vec::new();
    let (page_chars, rotated_chars) =
        partition_rotated_chars(py, page_chars, ROTATION_TOLERANCE_RAD);
    blocks.extend(build_rotated_text_blocks(py, &rotated_chars, page_text)?);

    let det_handles: Vec<&Py<LayoutDetection>> = layout.detections.iter().collect();
    let mut dets: Vec<Region<'_>> = Vec::with_capacity(det_handles.len());
    for d in &det_handles {
        let det = d.bind(py).get();
        dets.push(Region {
            det,
            kind: label_value(py, &det.label)?,
        });
    }
    let region_bboxes: Vec<Bbox> = dets.iter().map(|r| r.det.bbox).collect();

    let char_boxes: Vec<(Bbox, Option<Bbox>)> = page_chars
        .iter()
        .map(|c| {
            let t = c.bind(py).get();
            (t.bbox, t.bbox_loose)
        })
        .collect();
    let assignments = py.detach(|| assign_chars_to_regions(&region_bboxes, &char_boxes));
    let mut chars_by_region: Vec<Vec<Py<TextToken>>> =
        (0..region_bboxes.len()).map(|_| Vec::new()).collect();
    let mut orphan_chars: Vec<Py<TextToken>> = Vec::new();
    for (tok, det_idx) in page_chars.iter().zip(assignments) {
        if det_idx < 0 {
            orphan_chars.push(tok.clone_ref(py));
        } else {
            chars_by_region[det_idx as usize].push(tok.clone_ref(py));
        }
    }
    let span_bboxes: Vec<Bbox> = ocr_spans_in_page.iter().map(|(b, _)| *b).collect();
    let span_assignments = py.detach(|| assign_spans_to_regions(&region_bboxes, &span_bboxes));
    let mut spans_by_region: Vec<Vec<Span>> = vec![Vec::new(); region_bboxes.len()];
    let mut spans_unclaimed_by_heron: Vec<Span> = Vec::new();
    for (span, det_idx) in ocr_spans_in_page.iter().zip(span_assignments) {
        if det_idx < 0 {
            spans_unclaimed_by_heron.push(span.clone());
        } else {
            spans_by_region[det_idx as usize].push(span.clone());
        }
    }

    let page_area_px = page_width_px as f64 * page_height_px as f64;
    let page_is_fully_scanned = page_chars.is_empty();
    let mut region_lines_cache: Vec<Option<Vec<Py<TextLine>>>> =
        (0..dets.len()).map(|_| None).collect();
    for (det_idx, region) in dets.iter().enumerate() {
        let chars_in_region = &chars_by_region[det_idx];
        if TABLE_LIKE_LABELS.contains(&region.kind.as_str()) {
            let chars = PyList::new(py, chars_in_region.iter().map(|c| c.bind(py).clone()))?;
            let out = table_block.call1((det_handles[det_idx].bind(py).clone(), chars))?;
            blocks.push(out.cast_into::<ContentBlock>()?.unbind());
        } else if region.kind == "picture" {
            blocks.extend(build_picture_block(
                py,
                page_text,
                region,
                chars_in_region,
                &spans_by_region[det_idx],
                page_area_px,
                page_is_fully_scanned,
            )?);
        } else if TEXT_LABEL_KINDS.contains(&region.kind.as_str()) {
            let region_lines = if chars_in_region.is_empty() {
                Vec::new()
            } else {
                detect_text_lines(
                    py,
                    chars_in_region,
                    (0.0, 0.0),
                    page_bbox,
                    DEFAULT_LINE_OVERLAP,
                )?
            };
            blocks.extend(build_text_block(
                py,
                page_text,
                region,
                chars_in_region,
                &region_lines,
                &spans_by_region[det_idx],
            )?);
            region_lines_cache[det_idx] = Some(region_lines);
        } else {
            blocks.push(block(
                py,
                &coords,
                &region.kind,
                String::new(),
                region.det.bbox,
                "none",
                Some(region.det.confidence),
            )?);
            orphan_chars.extend(chars_in_region.iter().map(|c| c.clone_ref(py)));
            chars_by_region[det_idx] = Vec::new();
        }
    }

    blocks.extend(uncovered_bitmap_blocks(
        py,
        &coords,
        bitmap_rects,
        layout,
        &dets,
        &spans_unclaimed_by_heron,
        cfg,
    )?);

    let (orphan_blocks, orphan_lines, n_table_orphan_chars) = recover_orphans(
        py,
        &orphan_chars,
        page_bbox,
        page_width_px,
        page_height_px,
        page_text,
        &cfg.orphans,
    )?;
    blocks.extend(orphan_blocks);
    blocks.extend(orphan_ocr_span_blocks(
        py,
        &coords,
        &blocks,
        ocr_spans_in_page,
    )?);

    let max_dim = cfg.degenerate_block_max_dim_px;
    blocks.retain(|b| !is_degenerate_bbox(b.bind(py).get().bbox_px, max_dim));

    let mut all_page_lines: Vec<Py<TextLine>> =
        orphan_lines.iter().map(|l| l.clone_ref(py)).collect();
    for (det_idx, region) in dets.iter().enumerate() {
        if !BODY_TEXT_LABELS.contains(&region.kind.as_str()) {
            continue;
        }
        if let Some(cached) = &region_lines_cache[det_idx] {
            if !cached.is_empty() {
                all_page_lines.extend(cached.iter().map(|l| l.clone_ref(py)));
            }
        }
    }
    let blocks = normalize_blocks(
        py,
        blocks,
        &all_page_lines,
        page_width_px,
        page_height_px,
        true,
    )?;

    let n_claimed: i64 = chars_by_region.iter().map(|c| c.len() as i64).sum();
    let orphan_line_bboxes: Vec<Bbox> =
        orphan_lines.iter().map(|l| l.bind(py).get().bbox).collect();
    let n_orphan_in_lines = orphan_chars
        .iter()
        .filter(|c| {
            let (l, t, r, b) = c.bind(py).get().bbox;
            let (cx, cy) = ((l + r) / 2.0, (t + b) / 2.0);
            orphan_line_bboxes
                .iter()
                .any(|&(bl, bt, br, bb)| bl <= cx && cx <= br && bt <= cy && cy <= bb)
        })
        .count() as i64;
    let n_rotated = rotated_chars.len() as i64;
    let n_chars_assigned = n_claimed + n_orphan_in_lines + n_rotated + n_table_orphan_chars;
    let n_chars_unassigned = (page_chars.len() as i64 + n_rotated) - n_chars_assigned;
    Ok((blocks, n_chars_assigned, n_chars_unassigned))
}

#[pyfunction]
#[pyo3(name = "build_blocks")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_blocks_py(
    py: Python<'_>,
    layout: &Bound<'_, LayoutResult>,
    bitmap_rects: &Bound<'_, BitmapRects>,
    page_chars: Vec<Py<TextToken>>,
    text_ctx: &Bound<'_, PyAny>,
    ocr_spans_in_page: Vec<Span>,
    page_width_px: i64,
    page_height_px: i64,
    config: &Bound<'_, PyAny>,
    table_block: &Bound<'_, PyAny>,
) -> PyResult<PageBlocks> {
    let page_text = PageText::from_ctx(text_ctx)?;
    build_blocks(
        py,
        layout.get(),
        bitmap_rects.get(),
        &page_chars,
        &page_text,
        &ocr_spans_in_page,
        page_width_px,
        page_height_px,
        &BlockConfig::from_py(config)?,
        table_block,
    )
}

#[pyfunction]
#[pyo3(name = "normalize_blocks", signature = (blocks, *, page_lines, page_width_px, page_height_px, hybrid))]
pub(crate) fn normalize_blocks_py(
    py: Python<'_>,
    blocks: Vec<Py<ContentBlock>>,
    page_lines: Vec<Py<TextLine>>,
    page_width_px: i64,
    page_height_px: i64,
    hybrid: bool,
) -> PyResult<Vec<Py<ContentBlock>>> {
    normalize_blocks(
        py,
        blocks,
        &page_lines,
        page_width_px,
        page_height_px,
        hybrid,
    )
}

#[pyfunction]
#[pyo3(name = "ocr_rows_for_region", signature = (region_bbox, ocr_spans_in_page, *, tol = 0.0))]
pub(crate) fn ocr_rows_for_region_py(
    region_bbox: Bbox,
    ocr_spans_in_page: Vec<Span>,
    tol: f64,
) -> Vec<Vec<Span>> {
    ocr_rows(region_bbox, &ocr_spans_in_page, tol)
        .into_iter()
        .map(|row| row.into_iter().cloned().collect())
        .collect()
}

#[pyfunction]
#[pyo3(name = "group_ocr_spans_into_rows")]
pub(crate) fn group_ocr_spans_into_rows_py(spans: Vec<Span>) -> Vec<Vec<Span>> {
    let bboxes: Vec<Bbox> = spans.iter().map(|(b, _)| *b).collect();
    crate::pdf::layout::ocr_spans::group_spans_into_rows(bboxes)
        .into_iter()
        .map(|row| row.into_iter().map(|i| spans[i].clone()).collect())
        .collect()
}

#[pyfunction]
#[pyo3(name = "orphan_ocr_span_blocks")]
pub(crate) fn orphan_ocr_span_blocks_py(
    py: Python<'_>,
    blocks: Vec<Py<ContentBlock>>,
    ocr_spans_in_page: Vec<Span>,
    coords: &Bound<'_, PyAny>,
) -> PyResult<Vec<Py<ContentBlock>>> {
    let coords = PxToPt::from_coords(coords)?;
    orphan_ocr_span_blocks(py, &coords, &blocks, &ocr_spans_in_page)
}
