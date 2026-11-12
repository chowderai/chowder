//! Build PAGE_SCHEMA Arrow batches directly from native document envelopes.
//!
//! The schema mirrors `chowder.arrow.schema.PAGE_SCHEMA`; parity tests must keep both
//! field-for-field equal. Native markdown rendering supplies each page's content.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, FixedSizeListBuilder, Float64Builder, Int32Builder, Int64Builder,
    RecordBatch, StringBuilder, StructArray,
};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use pyo3::prelude::*;
use pyo3_arrow::PyRecordBatch;

use crate::pdf::layout::markdown_export::render_page_blocks_rs;
use crate::pdf::parse::parse_types::{DocumentEnvelope, PageResult};

/// The publication contract for one page: a known route, and `error` set iff the route is
/// `FAILED`. `WHERE metadata['error'] IS NOT NULL` is documented as "the exact failed pages", so a
/// `FAILED` page without a reason, or a produced page carrying one, must not reach a batch.
fn validate_page(page: &PageResult) -> PyResult<()> {
    let route = page.route.as_str();
    if !matches!(route, "FAST" | "HYBRID" | "EMPTY" | "FAILED") {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "PageResult.route must be FAST, HYBRID, EMPTY, or FAILED; got {route:?}"
        )));
    }
    match (route == "FAILED", page.error.is_some()) {
        (true, false) => Err(pyo3::exceptions::PyValueError::new_err(
            "a FAILED PageResult must carry `error` (the reason it was not produced)",
        )),
        (false, true) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "PageResult.error is set on a {route} page; only FAILED placeholders carry an error"
        ))),
        _ => Ok(()),
    }
}

/// The publication contract for one envelope: `incomplete` is emission-unit grain, so an envelope
/// holding any `FAILED` page must already be flagged — every row of the unit, including the ones
/// before the failed page, publishes `incomplete = true`.
fn validate_envelope(env: &DocumentEnvelope) -> PyResult<()> {
    if !env.incomplete && env.pages.iter().any(|p| p.get().route == "FAILED") {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "a DocumentEnvelope with a FAILED page must be marked incomplete",
        ));
    }
    Ok(())
}

/// One content block, mirroring `chowder.arrow.schema.BLOCK_TYPE`.
fn block_fields() -> Fields {
    Fields::from(vec![
        Field::new("kind", DataType::Utf8, true),
        Field::new("content", DataType::Utf8, true),
        Field::new(
            "bbox",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 4),
            true,
        ),
        Field::new("has_ocr", DataType::Boolean, true),
        Field::new("repeated_boilerplate", DataType::Boolean, true),
    ])
}

/// Run diagnostics, mirroring `chowder.arrow.schema.METADATA_TYPE`.
fn metadata_fields() -> Fields {
    Fields::from(vec![
        Field::new("routing", DataType::Utf8, true),
        Field::new("error", DataType::Utf8, true),
        Field::new("n_chars", DataType::Int32, true),
        Field::new("elapsed_s", DataType::Float64, true),
        Field::new("cached", DataType::Boolean, true),
    ])
}

/// `chowder.arrow.schema.PAGE_SCHEMA` — verified equal to the Python one by test.
pub(crate) fn page_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("source", DataType::Utf8, true),
        Field::new("page_number", DataType::Int64, true),
        Field::new("page_count", DataType::Int64, true),
        Field::new("content", DataType::Utf8, true),
        Field::new(
            "blocks",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(block_fields()),
                true,
            ))),
            true,
        ),
        Field::new("has_table", DataType::Boolean, true),
        Field::new("has_image", DataType::Boolean, true),
        Field::new("has_ocr", DataType::Boolean, true),
        Field::new("incomplete", DataType::Boolean, true),
        Field::new("metadata", DataType::Struct(metadata_fields()), true),
    ]))
}

/// The `blocks` list column plus the three flags derived in the same pass.
struct BlocksBuilder {
    kind: StringBuilder,
    content: StringBuilder,
    bbox: FixedSizeListBuilder<Float64Builder>,
    has_ocr: BooleanBuilder,
    repeated_boilerplate: BooleanBuilder,
    offsets: Vec<i32>,
    len: i32,
}

impl BlocksBuilder {
    fn new() -> Self {
        BlocksBuilder {
            kind: StringBuilder::new(),
            content: StringBuilder::new(),
            bbox: FixedSizeListBuilder::new(Float64Builder::new(), 4)
                .with_field(Arc::new(Field::new("item", DataType::Float64, true))),
            has_ocr: BooleanBuilder::new(),
            repeated_boilerplate: BooleanBuilder::new(),
            offsets: vec![0],
            len: 0,
        }
    }

    fn push_block(
        &mut self,
        kind: &str,
        content: &str,
        bbox: (f64, f64, f64, f64),
        has_ocr: bool,
        flag: bool,
    ) {
        self.kind.append_value(kind);
        self.content.append_value(content);
        let vals = self.bbox.values();
        vals.append_value(bbox.0);
        vals.append_value(bbox.1);
        vals.append_value(bbox.2);
        vals.append_value(bbox.3);
        self.bbox.append(true);
        self.has_ocr.append_value(has_ocr);
        self.repeated_boilerplate.append_value(flag);
        self.len += 1;
    }

    /// Close the current row's block list.
    fn end_row(&mut self) {
        self.offsets.push(self.len);
    }

    fn finish(mut self) -> ArrayRef {
        let fields = block_fields();
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(self.kind.finish()),
            Arc::new(self.content.finish()),
            Arc::new(self.bbox.finish()),
            Arc::new(self.has_ocr.finish()),
            Arc::new(self.repeated_boilerplate.finish()),
        ];
        let structs = StructArray::new(fields.clone(), arrays, None);
        let offsets = arrow::buffer::OffsetBuffer::new(self.offsets.into());
        Arc::new(arrow::array::ListArray::new(
            Arc::new(Field::new("item", DataType::Struct(fields), true)),
            offsets,
            Arc::new(structs),
            None,
        ))
    }
}

/// Accumulates page rows and flushes `PAGE_SCHEMA` batches at `max_batch_rows`.
struct PageBatchBuilder {
    source: StringBuilder,
    page_number: Int64Builder,
    page_count: Int64Builder,
    content: StringBuilder,
    blocks: BlocksBuilder,
    has_table: BooleanBuilder,
    has_image: BooleanBuilder,
    has_ocr: BooleanBuilder,
    incomplete: BooleanBuilder,
    routing: StringBuilder,
    error: StringBuilder,
    n_chars: Int32Builder,
    elapsed_s: Float64Builder,
    cached: BooleanBuilder,
    rows: usize,
}

impl PageBatchBuilder {
    fn new() -> Self {
        PageBatchBuilder {
            source: StringBuilder::new(),
            page_number: Int64Builder::new(),
            page_count: Int64Builder::new(),
            content: StringBuilder::new(),
            blocks: BlocksBuilder::new(),
            has_table: BooleanBuilder::new(),
            has_image: BooleanBuilder::new(),
            has_ocr: BooleanBuilder::new(),
            incomplete: BooleanBuilder::new(),
            routing: StringBuilder::new(),
            error: StringBuilder::new(),
            n_chars: Int32Builder::new(),
            elapsed_s: Float64Builder::new(),
            cached: BooleanBuilder::new(),
            rows: 0,
        }
    }

    fn finish(self) -> Result<RecordBatch, arrow::error::ArrowError> {
        let mut me = self;
        let metadata = StructArray::new(
            metadata_fields(),
            vec![
                Arc::new(me.routing.finish()) as ArrayRef,
                Arc::new(me.error.finish()),
                Arc::new(me.n_chars.finish()),
                Arc::new(me.elapsed_s.finish()),
                Arc::new(me.cached.finish()),
            ],
            None,
        );
        let columns: Vec<ArrayRef> = vec![
            Arc::new(me.source.finish()),
            Arc::new(me.page_number.finish()),
            Arc::new(me.page_count.finish()),
            Arc::new(me.content.finish()),
            me.blocks.finish(),
            Arc::new(me.has_table.finish()),
            Arc::new(me.has_image.finish()),
            Arc::new(me.has_ocr.finish()),
            Arc::new(me.incomplete.finish()),
            Arc::new(metadata),
        ];
        RecordBatch::try_new(page_schema(), columns)
    }
}

/// Append one page's row. `fragments` are the per-block markdown fragments, aligned 1:1 with
/// `page.content` — the `blocks.content` schema contract.
#[allow(clippy::too_many_arguments)]
fn push_page(
    b: &mut PageBatchBuilder,
    page: &PageResult,
    source: &str,
    page_number: i64,
    page_count: i64,
    incomplete: bool,
    fragments: &[String],
    page_markdown: &str,
) -> PyResult<()> {
    let n_chars = i32::try_from(page.n_chars_in_page).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(
            "PageResult.n_chars_in_page exceeds Arrow int32 range",
        )
    })?;
    let mut has_table = false;
    let mut has_image = false;
    let mut has_ocr = false;
    for (block_py, fragment) in page.content.iter().zip(fragments) {
        let block = block_py.get();
        let block_has_ocr = block.has_ocr();
        b.blocks.push_block(
            &block.kind,
            fragment,
            block.bbox,
            block_has_ocr,
            block.repeated_boilerplate,
        );
        has_table |= block.kind == "table";
        has_image |= block.kind == "picture";
        has_ocr |= block_has_ocr;
    }
    b.blocks.end_row();

    b.source.append_value(source);
    b.page_number.append_value(page_number);
    b.page_count.append_value(page_count);
    b.content.append_value(page_markdown);
    b.has_table.append_value(has_table);
    b.has_image.append_value(has_image);
    b.has_ocr.append_value(has_ocr);
    b.incomplete.append_value(incomplete);
    b.routing.append_value(&page.route);
    b.error.append_option(page.error.as_deref());
    b.n_chars.append_value(n_chars);
    b.elapsed_s.append_value(page.elapsed_s);
    b.cached.append_value(false);
    b.rows += 1;
    Ok(())
}

/// A LAZY iterator over one document's (or document shard's) `PAGE_SCHEMA` batches, chunked to
/// `max_batch_rows` pages each. Page numbers are GLOBAL — `envelope.page_offset` anchors a shard in
/// its document.
///
/// Direct consumers may stop after one rendered chunk. DrivePipeline intentionally collects one
/// emission unit before publication so validation failures cannot publish a partial cache entry;
/// large documents reach that driver as bounded shards, not one corpus-sized envelope.
#[pyclass(module = "chowder._native")]
pub(crate) struct PageBatchIter {
    envelope: Py<DocumentEnvelope>,
    source: String,
    max_batch_rows: usize,
    /// Index of the next page to render.
    cursor: usize,
}

#[pymethods]
impl PageBatchIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyRecordBatch>> {
        let envelope = self.envelope.bind(py);
        let env = envelope.get();
        if self.cursor >= env.pages.len() {
            return Ok(None);
        }
        let page_count = env.pages_total.unwrap_or(env.page_count);
        let mut builder = PageBatchBuilder::new();

        while self.cursor < env.pages.len() && builder.rows < self.max_batch_rows {
            let page = env.pages[self.cursor].get();
            validate_page(page)?;
            let page_number = env.page_offset + self.cursor as i64 + 1;
            self.cursor += 1;

            // Native rendering is infallible; validation/Arrow errors propagate to the driver's
            // single emission-unit failure policy rather than a second page-local fallback.
            let (fragments, page_markdown) = render_page_blocks_rs(py, page, "markdown");
            push_page(
                &mut builder,
                page,
                &self.source,
                page_number,
                page_count,
                env.incomplete,
                &fragments,
                &page_markdown,
            )?;
        }

        Ok(Some(PyRecordBatch::new(builder.finish().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string())
        })?)))
    }
}

/// See [`PageBatchIter`] — this only builds the iterator; nothing is rendered until it is pulled.
/// The envelope-grain contract is checked here, before the first batch, because `incomplete` is
/// stamped on every row of the unit: a violation must not surface after rows have gone out.
#[pyfunction]
#[pyo3(signature = (envelope, source, max_batch_rows))]
pub(crate) fn envelope_to_batches(
    py: Python<'_>,
    envelope: Py<DocumentEnvelope>,
    source: String,
    max_batch_rows: usize,
) -> PyResult<PageBatchIter> {
    validate_envelope(envelope.bind(py).get())?;
    Ok(PageBatchIter {
        envelope,
        source,
        max_batch_rows: max_batch_rows.max(1),
        cursor: 0,
    })
}

/// The native `PAGE_SCHEMA`, for the test that pins it against the Python one.
#[pyfunction]
pub(crate) fn native_page_schema() -> pyo3_arrow::PySchema {
    pyo3_arrow::PySchema::new(page_schema())
}
