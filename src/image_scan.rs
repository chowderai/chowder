//! `read_images` local file scan.
//!
//! Selection stays lazy and ordered, while independent content reads complete out of order.
//! A bounded source window uses the existing process-wide read pool; completing a source frees
//! its slot without a group barrier. Each pull emits the currently ready rows, up to the output
//! batch limit. Header probing and Arrow construction stay native: encoded payloads never make
//! the old Vec -> Python bytes -> Arrow round trip. Python
//! supplies the canonical projected schema and projection policy, and remains responsible for
//! warnings and progress observation.
//!
//! ## Three skip/read rules that look similar and are not
//!
//! - **The size cap** drops the file entirely, and is checked on the STAT so an oversize file is
//!   never read into memory.
//! - **The pushed `size_bytes` predicate** also drops the file on its stat size, but it is an
//!   optimization: DataFusion keeps a `FilterExec` above (the pushdown is `Inexact`), so being
//!   conservative here is always safe.
//! - **A failed READ of a file whose stat succeeded** does NOT drop it. It emits a row with an
//!   empty payload, because the row COUNT must never depend on the projection — `count(*)`,
//!   `SELECT source` and `SELECT image` have to agree by construction. The probe stamps the error
//!   onto the row, so the failure is visible in the output rather than only in the log.
//!
//! ## Projection gating (mechanism #2)
//!
//! When no projected column needs the bytes (`source`, `size_bytes`), the file is never read:
//! `source` comes from the path and `size_bytes` from the stat, which is also why `size_bytes`
//! stays projection-invariant.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::Duration;

use arrow::array::{
    ArrayRef, Int32Array, Int64Array, LargeBinaryArray, RecordBatch, RecordBatchOptions,
    StringArray, StructArray,
};
use arrow::buffer::{Buffer, OffsetBuffer};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::error::ArrowError;
use pyo3::prelude::*;
use pyo3_arrow::{PyRecordBatch, PySchema};

use crate::image_probe::probe_encoded_image;

/// Count actual file-body reads so metadata-only tests can prove that none occur.
/// A Python Path.read_bytes mock cannot observe this native scan.
static FILES_READ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static READ_TASKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Match the existing read counter with a retirement observation for lifecycle
/// tests. It covers queued/running read+probe work, not completed result buffers.
struct ReadTask;

impl ReadTask {
    fn new() -> Self {
        READ_TASKS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for ReadTask {
    fn drop(&mut self) {
        READ_TASKS.fetch_sub(1, Ordering::SeqCst);
    }
}

#[pyfunction]
pub(crate) fn _test_image_tasks_in_flight() -> usize {
    READ_TASKS.load(Ordering::SeqCst)
}

/// File reads are blocking I/O, so they must not occupy Rayon's process-global CPU workers and
/// starve unrelated tokenize, similarity, or image-probe work. Two workers are the minimum needed
/// to overlap independent blocking reads; eight is enough to saturate the measured local SSD
/// without turning every selected file into another OS thread.
static IMAGE_READ_POOL: OnceLock<Result<rayon::ThreadPool, String>> = OnceLock::new();

// Output batching is separate from source admission. An immediate-empty flush
// creates hundreds of tiny Python/Arrow handoffs on a fast local scan. A short
// idle wait groups nearby completions, without a barrier on the slowest source.
// This never delays the first read or waits once there is no pending source.
const READY_BATCH_IDLE: Duration = Duration::from_micros(100);

fn image_read_pool() -> Result<&'static rayon::ThreadPool, String> {
    IMAGE_READ_POOL
        .get_or_init(|| {
            let workers = std::thread::available_parallelism()
                .map_or(2, |count| count.get())
                .clamp(2, 8);
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .thread_name(|index| format!("chowder-image-read-{index}"))
                .build()
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| error.clone())
}

/// Private, unstable test-only introspection for [`FILES_READ`].
#[pyfunction]
pub(crate) fn _test_image_files_read(reset: bool) -> usize {
    if reset {
        FILES_READ.swap(0, std::sync::atomic::Ordering::SeqCst)
    } else {
        FILES_READ.load(std::sync::atomic::Ordering::SeqCst)
    }
}

struct ImageRow {
    name: String,
    data: Vec<u8>,
    size: i64,
    read_error: Option<String>,
    header: Option<ImageHeader>,
}

type ImageHeader = (Option<String>, Option<i32>, Option<i32>, Option<String>);

impl ImageRow {
    fn read((name, size): (String, i64), max_bytes: i64, cancelled: impl Fn() -> bool) -> Self {
        FILES_READ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Stat is an early rejection, not a read bound: the file may grow after it.
        // Match ParseUnitFeed's cap+1 read. Keep only the observed oversize marker,
        // never a truncated image payload that could look like a successful row.
        let read = crate::source_io::read_file_capped(
            &name,
            size.max(0) as u64,
            max_bytes.max(0) as u64,
            cancelled,
        );
        let (data, size, read_error) = match read {
            Ok(data) => {
                let size = data.len() as i64;
                (if size > max_bytes { Vec::new() } else { data }, size, None)
            }
            // A failed read still contributes a row. Probing its empty payload produces the same
            // diagnostic as the remote/Python assembler; size_bytes retains the known stat size.
            Err(error) => (Vec::new(), size, Some(error.to_string())),
        };
        Self {
            name,
            data,
            size,
            read_error,
            header: None,
        }
    }
}

/// Result credit is held from submission through read/probe completion and until
/// the consumer accepts the ready row. The bounded channel is a result window,
/// not another worker pool. Closing it stops queued reads; running reads retain
/// their owned buffers/handles until they return, never borrowing Python memory.
struct ImageReadWindow {
    tx: mpsc::SyncSender<Result<ImageRow, String>>,
    rx: Mutex<mpsc::Receiver<Result<ImageRow, String>>>,
    pending: usize,
    capacity: usize,
    stopped: Arc<AtomicBool>,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
}

impl ImageReadWindow {
    fn new(requested: usize) -> Result<Self, String> {
        let capacity = requested
            .min(image_read_pool()?.current_num_threads())
            .max(1);
        let (tx, rx) = mpsc::sync_channel(capacity);
        Ok(Self {
            tx,
            rx: Mutex::new(rx),
            pending: 0,
            capacity,
            stopped: Arc::new(AtomicBool::new(false)),
            cancellation: crate::query_cancel::current(),
        })
    }

    fn submit(
        &mut self,
        file: (String, i64),
        needs_probe: bool,
        max_bytes: i64,
    ) -> Result<(), String> {
        debug_assert!(self.pending < self.capacity);
        let pool = image_read_pool()?;
        let tx = self.tx.clone();
        let stopped = self.stopped.clone();
        let cancellation = self.cancellation.clone();
        let task = ReadTask::new();
        pool.spawn(move || {
            if stopped.load(Ordering::Acquire)
                || cancellation
                    .as_ref()
                    .is_some_and(|token| token.is_cancelled())
            {
                drop(task);
                let _ = tx.send(Err("local image read cancelled".into()));
                return;
            }
            // An unscoped Rayon task must contain panics rather than invoke the
            // process-wide panic handler and leave the consumer without a result.
            // The closure only reads the cancellation flags it captures, so unwinding through it
            // can leave no shared state half-updated.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut row = ImageRow::read(file, max_bytes, || {
                    stopped.load(Ordering::Acquire)
                        || cancellation
                            .as_ref()
                            .is_some_and(|token| token.is_cancelled())
                });
                if needs_probe && row.size <= max_bytes {
                    row.header = Some(probe_encoded_image(&row.data));
                }
                row
            }))
            .map_err(|_| "local image worker panicked".to_string());
            // The file handle and native probe retire before result publication
            // lets the consumer reuse the source slot.
            drop(task);
            let _ = tx.send(result);
        });
        self.pending += 1;
        Ok(())
    }

    fn take(&mut self, wait: bool) -> PyResult<Option<ImageRow>> {
        if let Some(owner) = &self.cancellation {
            if owner.is_cancelled() {
                return Err(owner.take_pyerr());
            }
        }
        if self.pending == 0 {
            return Ok(None);
        }
        let rx = self
            .rx
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = if wait {
            match crate::query_cancel::recv_interruptible(rx, self.cancellation.as_ref())? {
                crate::query_cancel::InterruptibleRecv::Ready(result) => result,
                crate::query_cancel::InterruptibleRecv::Cancelled => {
                    return Err(self
                        .cancellation
                        .as_ref()
                        .expect("cancelled owner")
                        .take_pyerr());
                }
                crate::query_cancel::InterruptibleRecv::Disconnected => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "image read window disconnected",
                    ));
                }
            }
        } else {
            match rx.recv_timeout(READY_BATCH_IDLE) {
                Ok(result) => result,
                Err(mpsc::RecvTimeoutError::Timeout) => return Ok(None),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "image read window disconnected",
                    ));
                }
            }
        };
        self.pending -= 1;
        result
            .map(Some)
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }
}

impl Drop for ImageReadWindow {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
    }
}

fn image_batch(
    schema: SchemaRef,
    mut rows: Vec<ImageRow>,
    needs_probe: bool,
) -> Result<RecordBatch, ArrowError> {
    let headers: Vec<_> = if needs_probe {
        rows.iter()
            .map(|row| {
                row.header
                    .clone()
                    .unwrap_or_else(|| probe_encoded_image(&row.data))
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let column: ArrayRef = match field.name().as_str() {
            "source" => Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.name.as_str()),
            )),
            "image" => {
                let offsets = OffsetBuffer::from_lengths(rows.iter().map(|r| r.data.len()));
                // LargeBinary requires one contiguous value buffer. Coalesce once, avoiding the
                // intermediate Python copy. A one-image batch transfers ownership with no copy,
                // like the existing Flight blob_batch path.
                let values = if rows.len() == 1 {
                    std::mem::take(&mut rows[0].data)
                } else {
                    let mut values = Vec::with_capacity(*offsets.last().unwrap() as usize);
                    for row in &mut rows {
                        values.extend(std::mem::take(&mut row.data));
                    }
                    values
                };
                Arc::new(LargeBinaryArray::try_new(
                    offsets,
                    Buffer::from_vec(values),
                    None,
                )?)
            }
            "format" => Arc::new(StringArray::from_iter(
                headers.iter().map(|h| h.0.as_deref()),
            )),
            "width" => Arc::new(Int32Array::from_iter(headers.iter().map(|h| h.1))),
            "height" => Arc::new(Int32Array::from_iter(headers.iter().map(|h| h.2))),
            "size_bytes" => Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.size))),
            "metadata" => {
                let DataType::Struct(fields) = field.data_type() else {
                    return Err(ArrowError::SchemaError(
                        "image metadata must be a struct".into(),
                    ));
                };
                Arc::new(StructArray::try_new(
                    fields.clone(),
                    vec![Arc::new(StringArray::from_iter(
                        headers.iter().map(|h| h.3.as_deref()),
                    ))],
                    None,
                )?)
            }
            name => {
                return Err(ArrowError::SchemaError(format!(
                    "unknown image column {name:?}"
                )))
            }
        };
        columns.push(column);
    }
    // Count-shaped scans still have rows when the projection has no columns.
    RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(rows.len())),
    )
}

/// Lazy `IMAGE_SCHEMA` batches over a glob's paths. See the module docs.
#[pyclass(module = "chowder._native")]
pub(crate) struct ImageFileScan {
    paths: Vec<String>,
    next_path: usize,
    schema: SchemaRef,
    limit: Option<i64>,
    max_batch_rows: usize,
    max_bytes: i64,
    /// Whether any projected column needs the file's bytes.
    content: bool,
    /// Whether the canonical Python projection policy requires encoded-image header probing.
    needs_probe: bool,
    /// Pushed `size_bytes` bound as `(low, high)`; `high` of `None` is unbounded.
    size_low: i64,
    size_high: Option<i64>,
    /// Optional source-grain progress callback: `processed`, `filtered`, or `skipped` once per
    /// inspected path. `None` keeps progress-disabled scans free of per-file Rust→Python calls.
    settle: Option<Py<PyAny>>,
    emitted: i64,
    source_concurrency: usize,
    reads: Option<ImageReadWindow>,
    finished: bool,
}

impl ImageFileScan {
    fn settle_progress(&self, py: Python<'_>, outcome: &str) -> PyResult<()> {
        if let Some(settle) = &self.settle {
            settle.bind(py).call1((outcome,))?;
        }
        Ok(())
    }

    /// Assemble only ready rows, preserving the native payload path.
    fn flush<'py>(
        &mut self,
        py: Python<'py>,
        rows: Vec<ImageRow>,
        log: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        for row in &rows {
            if let Some(error) = &row.read_error {
                let _ = log.call_method1(
                    "warning",
                    (
                        "chowder.arrow: unreadable %s (read failed): %r — emitting an error row",
                        &row.name,
                        error,
                    ),
                );
            }
        }
        let schema = self.schema.clone();
        let needs_probe = self.needs_probe;
        let batch = py
            .detach(|| image_batch(schema, rows, needs_probe))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let count = batch.num_rows();
        self.emitted += count as i64;
        // Settle source progress only after its Arrow row is built, including probing,
        // so terminal redraw cannot precede the final batch.
        for _ in 0..count {
            self.settle_progress(py, "processed")?;
        }
        PyRecordBatch::new(batch).into_pyarrow(py)
    }
}

#[pymethods]
impl ImageFileScan {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (paths, schema, content, needs_probe, limit, max_batch_rows, max_bytes, size_low, size_high, settle, source_concurrency=4))]
    fn new(
        paths: Vec<String>,
        schema: PySchema,
        content: bool,
        needs_probe: bool,
        limit: Option<i64>,
        max_batch_rows: usize,
        max_bytes: i64,
        size_low: i64,
        size_high: Option<i64>,
        settle: Option<Py<PyAny>>,
        source_concurrency: usize,
    ) -> PyResult<Self> {
        if source_concurrency == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "source_concurrency must be positive",
            ));
        }
        Ok(ImageFileScan {
            paths,
            next_path: 0,
            schema: schema.into_inner(),
            limit,
            max_batch_rows: max_batch_rows.max(1),
            max_bytes,
            content,
            needs_probe,
            size_low,
            size_high,
            settle,
            emitted: 0,
            source_concurrency,
            reads: None,
            finished: false,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if self.finished {
            return Ok(None);
        }
        let result = self.next_batch(py);
        if result.is_err() || matches!(result, Ok(None)) {
            self.close();
        }
        result
    }

    fn close(&mut self) {
        self.finished = true;
        self.reads.take();
    }
}

impl ImageFileScan {
    fn next_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        use crate::python_bridge::{producer_image, producer_shared};

        let image = py.import(producer_image::MODULE)?;
        let shared = py.import(producer_shared::MODULE)?;
        let log = image.getattr(producer_image::LOG)?;
        let cancellation = crate::query_cancel::current();
        let mut rows = Vec::new();
        if self.content && self.reads.is_none() && self.limit != Some(0) {
            self.reads = Some(
                ImageReadWindow::new(self.source_concurrency)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }

        loop {
            if let Some(owner) = &cancellation {
                if owner.is_cancelled() {
                    return Err(owner.take_pyerr());
                }
            } else {
                py.check_signals()?;
            }
            let pending = self.reads.as_ref().map_or(0, |reads| reads.pending);
            let capacity = self
                .reads
                .as_ref()
                .map_or(self.max_batch_rows, |reads| reads.capacity);
            // The quota counts rows already emitted PLUS the ones pending in this batch, so a
            // satisfied LIMIT stops the walk before another file is stat'd or read.
            let quota_met = self
                .limit
                .is_some_and(|limit| self.emitted + rows.len() as i64 + pending as i64 >= limit);
            if rows.len() >= self.max_batch_rows {
                break;
            }
            if quota_met || pending >= capacity || self.next_path >= self.paths.len() {
                if let Some(reads) = &mut self.reads {
                    // The first row waits for source work. Subsequent rows have
                    // only a short idle coalescing wait, never a group barrier.
                    match py.detach(|| reads.take(rows.is_empty()))? {
                        Some(row) => {
                            if row.size > self.max_bytes {
                                // Reuse the same source skip/progress policy as the stat check.
                                // The completed job has retired; a skipped row must not consume
                                // LIMIT or withhold replacement capacity from the next source.
                                shared.call_method1(
                                    producer_shared::SKIP_OVERSIZE,
                                    (&row.name, row.size, self.max_bytes),
                                )?;
                                self.settle_progress(py, "skipped")?;
                                continue;
                            }
                            rows.push(row);
                            continue;
                        }
                        None => break,
                    }
                }
                break;
            }
            let path = self.paths[self.next_path].clone();
            self.next_path += 1;

            // Stat FIRST so an oversize file is skipped without being read into memory.
            let size = match std::fs::metadata(&path) {
                Ok(meta) => meta.len() as i64,
                Err(exc) => {
                    let _ = log.call_method1(
                        "warning",
                        (
                            "chowder.arrow: skipping %s (stat failed): %r",
                            &path,
                            exc.to_string(),
                        ),
                    );
                    self.settle_progress(py, "skipped")?;
                    continue;
                }
            };
            let skip: bool = shared
                .call_method1(
                    producer_shared::SKIP_OVERSIZE,
                    (&path, size, self.max_bytes),
                )?
                .extract()?;
            if skip {
                self.settle_progress(py, "skipped")?;
                continue;
            }
            // Pushed `size_bytes` predicate — an optimization only; the FilterExec above re-checks.
            if size < self.size_low || self.size_high.is_some_and(|high| size > high) {
                self.settle_progress(py, "filtered")?;
                continue;
            }

            if let Some(reads) = &mut self.reads {
                reads
                    .submit((path, size), self.needs_probe, self.max_bytes)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            } else {
                rows.push(ImageRow {
                    name: path,
                    size,
                    data: Vec::new(),
                    read_error: None,
                    header: None,
                });
            }
        }

        if rows.is_empty() {
            return Ok(None);
        }
        self.flush(py, rows, &log).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{Field, Schema};

    fn payload_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new(
            "image",
            DataType::LargeBinary,
            true,
        )]))
    }

    fn row(data: Vec<u8>) -> ImageRow {
        ImageRow {
            name: "image.png".into(),
            size: data.len() as i64,
            data,
            read_error: None,
            header: None,
        }
    }

    #[test]
    fn source_window_respects_existing_process_pool_capacity() {
        let workers = image_read_pool().unwrap().current_num_threads();
        assert!((2..=8).contains(&workers));
        for requested in [1, 2, 4, 8, 100] {
            let window = ImageReadWindow::new(requested).unwrap();
            assert_eq!(window.capacity, requested.min(workers));
        }
    }

    #[test]
    fn single_image_transfers_the_original_allocation() {
        let data = vec![7; 1024];
        let original = data.as_ptr();
        let batch = image_batch(payload_schema(), vec![row(data)], false).unwrap();
        let values = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        assert_eq!(values.value(0).as_ptr(), original);
        assert_eq!(values.value(0), &[7; 1024]);
    }

    #[test]
    fn multiple_images_preserve_offsets_and_empty_payloads() {
        let batch = image_batch(
            payload_schema(),
            vec![row(vec![1, 2]), row(vec![]), row(vec![3])],
            false,
        )
        .unwrap();
        let values = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        assert_eq!(values.value_offsets(), &[0, 2, 2, 3]);
        assert_eq!(values.value(0), &[1, 2]);
        assert!(values.value(1).is_empty());
        assert_eq!(values.value(2), &[3]);
    }
}
