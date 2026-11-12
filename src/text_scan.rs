//! `read_text` line accumulation.
//!
//! Python-producer accumulator used by the Arrow Flight server's remote text-blob path.
//! Local `read_text` is the DataFusion-native source in `text_source.rs`; this helper receives a
//! iterator backed by the shared native line decoder for uploaded blobs, preserving
//! projection, per-file ceiling, cross-file batches and quota semantics.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, RecordBatchOptions, StringArray};
use arrow::datatypes::SchemaRef;
use pyo3::prelude::*;
use pyo3_arrow::{PyRecordBatch, PySchema};

use crate::quota_flush::QuotaFlusher;

/// Accumulates `TEXT_SCHEMA` batches across files. See the module docs.
#[pyclass(module = "chowder._native")]
pub(crate) struct TextLineScan {
    schema: SchemaRef,
    want_content: bool,
    flusher: Py<QuotaFlusher>,
    source: Vec<String>,
    line_number: Vec<i64>,
    content: Vec<String>,
    lines: Option<Py<crate::text_lines::TextLines>>,
    name: String,
    next_index: i64,
    ceiling: Option<i64>,
    /// True once the LIMIT quota is served — the caller stops opening files.
    done: bool,
}

impl TextLineScan {
    /// Build a `TEXT_SCHEMA` batch from the buffers and clear them. Called by the flusher.
    fn render<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let schema = Arc::clone(&self.schema);
        let source = std::mem::take(&mut self.source);
        let line_number = std::mem::take(&mut self.line_number);
        let content = std::mem::take(&mut self.content);
        let batch = py
            .detach(|| {
                let rows = source.len();
                let mut source = Some(source);
                let mut line_number = Some(line_number);
                let mut content = Some(content);
                let columns: Vec<ArrayRef> = schema
                    .fields()
                    .iter()
                    .map(|field| match field.name().as_str() {
                        "source" => Arc::new(StringArray::from(source.take().unwrap())) as ArrayRef,
                        "line_number" => Arc::new(Int64Array::from(line_number.take().unwrap())),
                        "content" => Arc::new(StringArray::from(content.take().unwrap())),
                        _ => unreachable!("validated text projection"),
                    })
                    .collect();
                RecordBatch::try_new_with_options(
                    schema,
                    columns,
                    &RecordBatchOptions::new().with_row_count(Some(rows)),
                )
            })
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        PyRecordBatch::new(batch).into_pyarrow(py)
    }
}

#[pymethods]
impl TextLineScan {
    #[new]
    fn new(schema: PySchema, flusher: Py<QuotaFlusher>) -> PyResult<Self> {
        let schema = schema.into_inner();
        let mut names = std::collections::HashSet::new();
        for field in schema.fields() {
            if !matches!(field.name().as_str(), "source" | "line_number" | "content")
                || !names.insert(field.name().as_str())
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "text schema requires unique source, line_number or content fields",
                ));
            }
        }
        let want_content = names.contains("content");
        Ok(TextLineScan {
            schema,
            want_content,
            flusher,
            source: Vec::new(),
            line_number: Vec::new(),
            content: Vec::new(),
            lines: None,
            name: String::new(),
            next_index: 0,
            ceiling: None,
            done: false,
        })
    }

    /// Begin a file. `lines` is an iterator of decoded lines; the CALLER keeps its handle open for
    /// as long as this file is being read, and closes it.
    #[pyo3(signature = (name, lines, ceiling=None))]
    fn start_file(
        &mut self,
        name: String,
        lines: Py<crate::text_lines::TextLines>,
        ceiling: Option<i64>,
    ) {
        self.name = name;
        self.lines = Some(lines);
        self.next_index = 0;
        self.ceiling = ceiling;
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// The next batch from the CURRENT file, or `None` when that file is finished. A fresh `for`
    /// loop after `start_file` resumes with the new file — the accumulated buffers carry over, so a
    /// batch can span a file boundary without forcing a small batch per file.
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if self.done {
            return Ok(None);
        }
        // A one-based upper ceiling below the first line excludes the whole file. Check before
        // pulling from the iterator so `line_number < 1` performs no read and buffers no false row.
        if self.ceiling.is_some_and(|cap| cap <= 0) {
            self.lines = None;
            return Ok(None);
        }
        let Some(lines) = self.lines.as_ref().map(|l| l.clone_ref(py)) else {
            return Ok(None);
        };
        loop {
            let line = match lines.bind(py).borrow_mut().__next__(py)? {
                Some(line) => line,
                None => {
                    self.lines = None;
                    return Ok(None);
                }
            };

            let index = self.next_index;
            self.next_index += 1;
            self.source.push(self.name.clone());
            self.line_number.push(index + 1);
            if self.want_content {
                self.content.push(line);
            }

            // Retire the file before a full output batch can return. Otherwise the next
            // __next__ call resumes beyond the pushed per-file ceiling.
            let at_ceiling = self.ceiling.is_some_and(|cap| index + 1 >= cap);
            if at_ceiling {
                self.lines = None;
            }

            // DECIDE, render, then COMMIT. The three are separate because rendering needs
            // `&mut self` and a flusher that rendered through a callback would re-enter this scan
            // while it is already mutably borrowed.
            let pending = self.source.len() as i64;
            let (flush_now, reached) = self.flusher.bind(py).borrow().decide(pending);
            if flush_now {
                let rendered = self.render(py)?;
                let rows: i64 = rendered.getattr("num_rows")?.extract()?;
                self.done = self
                    .flusher
                    .bind(py)
                    .borrow_mut()
                    .commit(py, rows, reached)?;
                return Ok(Some(rendered.unbind()));
            }
            // Per-file line cap: pull no further of THIS file.
            if at_ceiling {
                return Ok(None);
            }
        }
    }

    /// The trailing partial batch at end of stream, or `None`.
    fn flush(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if self.source.is_empty() {
            return Ok(None);
        }
        let rendered = self.render(py)?;
        let rows: i64 = rendered.getattr("num_rows")?.extract()?;
        self.flusher.bind(py).borrow_mut().commit(py, rows, false)?;
        Ok(Some(rendered.unbind()))
    }

    /// True once the LIMIT quota is served — the caller must open no further files.
    #[getter]
    fn done(&self) -> bool {
        self.done
    }
}
