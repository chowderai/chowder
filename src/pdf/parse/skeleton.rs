//! Lazily emit page metadata without parsing, rendering, hashing or cache access.
//!
//! Derive source, document page ordinal and page count from the path and page-tree probe,
//! applying the size cap and LIMIT between files. Each pull produces at most one batch;
//! files beyond the quota must never be probed.
//!
//! Yield (source, batch_or_None): None records an empty document for progress. Python's
//! wrapper owns finally-based progress accounting on early close, since Rust Drop may
//! run off-GIL during GC.
//! See `src/python_bridge/finalization.rs` for the canonical teardown rule.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, RecordBatchOptions, StringArray};
use arrow::datatypes::{Schema, SchemaRef};
use pyo3::prelude::*;
use pyo3_arrow::PyRecordBatch;

use crate::pdf::parse::page_batch::page_schema;

/// The document currently being emitted.
struct CurrentDoc {
    source: String,
    pages_total: Option<i64>,
    /// Pages to emit — `pages_total`, or what is left of the LIMIT.
    take: i64,
    /// Pages emitted so far for this document.
    offset: i64,
    /// Whether any batch has been handed out for it (drives the zero-row marker).
    produced: bool,
}

/// Lazy page-skeleton batches over a glob's paths. See the module docs.
#[pyclass(module = "chowder._native")]
pub(crate) struct SkeletonBatches {
    paths: Vec<String>,
    next_path: usize,
    /// Projected columns, already validated by the caller and in canonical schema order.
    proj: Vec<String>,
    limit: Option<i64>,
    max_batch_rows: i64,
    max_bytes: i64,
    emitted: i64,
    current: Option<CurrentDoc>,
}

impl SkeletonBatches {
    /// One skeleton batch: `n` rows for pages `start+1 ..= start+n` of `source`.
    fn batch(
        &self,
        source: &str,
        start: i64,
        n: i64,
        pages_total: Option<i64>,
    ) -> PyResult<RecordBatch> {
        let rows = n as usize;
        if self.proj.is_empty() {
            // A count-shaped scan the probe rule couldn't take (e.g. under a LIMIT) still needs the
            // ROW COUNT: n rows, zero columns. `with_row_count` is the native form of the pyarrow
            // `select([])` trick — a zero-column batch otherwise reports 0 rows.
            return RecordBatch::try_new_with_options(
                Arc::new(Schema::empty()),
                vec![],
                &RecordBatchOptions::new().with_row_count(Some(rows)),
            )
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()));
        }
        let full = page_schema();
        let mut fields = Vec::with_capacity(self.proj.len());
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(self.proj.len());
        for name in &self.proj {
            let field = full.field_with_name(name).map_err(|_| {
                pyo3::exceptions::PyAssertionError::new_err(format!(
                    "non-metadata column {name:?} in a page-skeleton batch"
                ))
            })?;
            let column: ArrayRef = match name.as_str() {
                "source" => Arc::new(StringArray::from(vec![source; rows])),
                // GLOBAL 1-based page numbers, same as the parse path.
                "page_number" => Arc::new(Int64Array::from_iter(
                    (start + 1..start + 1 + n).map(|number| pages_total.map(|_| number)),
                )),
                "page_count" => Arc::new(Int64Array::from_iter(std::iter::repeat_n(
                    pages_total,
                    rows,
                ))),
                other => {
                    return Err(pyo3::exceptions::PyAssertionError::new_err(format!(
                        "non-metadata column {other:?} in a page-skeleton batch"
                    )))
                }
            };
            fields.push(field.clone());
            columns.push(column);
        }
        let schema: SchemaRef = Arc::new(Schema::new(fields));
        RecordBatch::try_new(schema, columns)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Advance to the next document worth emitting, or `false` when there are none left.
    ///
    /// Skips mirror the parse path's exactly, because `read_documents` must return the same rows
    /// either way: oversize, stat failures and source-open failures are skipped. A readable PDF
    /// that cannot be parsed yields one failure row with unknown page identity.
    fn advance_document(&mut self, py: Python<'_>) -> PyResult<bool> {
        loop {
            if let Some(limit) = self.limit {
                if self.emitted >= limit {
                    return Ok(false);
                }
            }
            let Some(path) = self.paths.get(self.next_path).cloned() else {
                return Ok(false);
            };
            self.next_path += 1;

            match crate::source_stop::detach_stoppable(py, |_| std::fs::metadata(&path))? {
                Ok(meta) if self.max_bytes < 0 || meta.len() > self.max_bytes as u64 => continue,
                Err(_) => continue,
                Ok(_) => {}
            }

            // Through Python so the `pdfium_lock` discipline stays on ONE code path. `None` means
            // a readable PDF could not be parsed: retain one failure row like the parse path.
            // Source-open errors raise OSError and follow the parse feed's skip policy.
            let probed = match py
                .import(crate::python_bridge::pdfium::MODULE)?
                .call_method1(crate::python_bridge::pdfium::PAGE_COUNT_PATH, (&path,))
            {
                Ok(probed) => probed,
                Err(error) if error.is_instance_of::<pyo3::exceptions::PyOSError>(py) => continue,
                Err(error) => return Err(error),
            };
            let pages_total = probed.extract::<Option<i64>>()?;
            let rows = pages_total.unwrap_or(1);

            let take = match self.limit {
                None => rows,
                Some(limit) => rows.min(limit - self.emitted),
            };
            self.current = Some(CurrentDoc {
                source: path,
                pages_total,
                take,
                offset: 0,
                produced: false,
            });
            return Ok(true);
        }
    }
}

#[pymethods]
impl SkeletonBatches {
    /// Reuse the same bounded row builder after a blob's shared page-tree probe.
    #[staticmethod]
    fn from_count(
        source: String,
        pages_total: i64,
        proj: Vec<String>,
        limit: Option<i64>,
        max_batch_rows: i64,
    ) -> PyResult<Self> {
        if pages_total < 0 || limit.is_some_and(|value| value < 0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "negative page count or limit",
            ));
        }
        let mut batches = Self::new(Vec::new(), proj, limit, max_batch_rows, 0);
        batches.current = Some(CurrentDoc {
            source,
            pages_total: Some(pages_total),
            take: limit.map_or(pages_total, |value| value.min(pages_total)),
            offset: 0,
            produced: false,
        });
        Ok(batches)
    }

    #[new]
    fn new(
        paths: Vec<String>,
        proj: Vec<String>,
        limit: Option<i64>,
        max_batch_rows: i64,
        max_bytes: i64,
    ) -> Self {
        SkeletonBatches {
            paths,
            next_path: 0,
            proj,
            limit,
            max_batch_rows: max_batch_rows.max(1),
            max_bytes,
            emitted: 0,
            current: None,
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// `(source, batch)` — or `(source, None)` for a document that produced no rows but still
    /// counts as a completed document for progress.
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(String, Option<PyRecordBatch>)>> {
        loop {
            let Some(doc) = &mut self.current else {
                if !self.advance_document(py)? {
                    return Ok(None);
                }
                continue;
            };
            if doc.offset < doc.take {
                let n = self.max_batch_rows.min(doc.take - doc.offset);
                let (source, start, pages_total) =
                    (doc.source.clone(), doc.offset, doc.pages_total);
                doc.offset += n;
                doc.produced = true;
                self.emitted += n;
                let batch = self.batch(&source, start, n, pages_total)?;
                return Ok(Some((source, Some(PyRecordBatch::new(batch)))));
            }
            // Document exhausted. A document that produced nothing is still announced, so the
            // caller's per-document accounting sees it (a 0-page PDF ticks progress).
            let (source, produced) = (doc.source.clone(), doc.produced);
            self.current = None;
            if !produced {
                return Ok(Some((source, None)));
            }
        }
    }
}
