//! Whole-document admission over the existing Flume pipeline, not a second executor.
//!
//! A processing token follows the source's existing WorkUnit metadata. Once the last carrier
//! retires, it notifies the reducer that no more pages for that source can arrive. The admission
//! credit lives separately: buffered reducer state and output envelopes retain it until their
//! resources retire. Drops only move native handles; they never execute Python or wait for work.
//!
//! The slot itself returns explicitly, when the source's work is consumed: the last of its output
//! carriers is taken by the consumer ([`SourceOutputs`]), or the producer finds nothing to parse
//! (a cache hit, a skipped or zero-page source, an unopened document). Dropping the credit's last
//! owner remains the backstop, so a slot never depends on a release running, and a carrier kept
//! alive by a reference cycle no longer keeps its source's slot.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use flume::{Receiver, Sender};
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;

use super::parse_types::WorkUnit;
pub(super) use crate::pipeline_admission::AdmissionCredit as SourceCredit;
use crate::pipeline_admission::AdmissionWindow;
use crate::python_bridge::DeferredPy;

pub(super) const SOURCE_WORK_KEY: &str = "_chowder_source_work";
pub(super) const SOURCE_RESULT_KEY: &str = "_chowder_source_result";

pub(super) struct SourceEnd {
    pub source_id: String,
    // Keep the credit alive until the reducer has drained this notification, so a source that
    // retires with nothing buffered still has an owner when it is finished. The slot itself
    // returns through `SourceOutputs`, or when the last owner drops.
    _credit: Arc<SourceCredit>,
}

pub(super) struct SourceScope {
    window: AdmissionWindow,
    ends_tx: Sender<SourceEnd>,
    pub ends: Receiver<SourceEnd>,
    closed: AtomicBool,
}

impl SourceScope {
    pub(super) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        // At cancellation no incomplete source may publish. Release queued notification owners;
        // executing carriers and pending result owners still retain their credits independently.
        while self.ends.try_recv().is_ok() {}
    }
}

#[pyclass(frozen, module = "chowder._native")]
pub(super) struct SourceWork {
    pub source_id: String,
    pub credit: Arc<SourceCredit>,
    pub scope: Arc<SourceScope>,
    pub observed: AtomicBool,
}

impl Drop for SourceWork {
    fn drop(&mut self) {
        if self.observed.load(Ordering::Acquire) && !self.scope.closed.load(Ordering::Acquire) {
            // One notification per admitted source: logically bounded by W. An unbounded Flume
            // control channel avoids a blocking destructor without admitting unbounded work.
            let _ = self.scope.ends_tx.send(SourceEnd {
                source_id: self.source_id.clone(),
                _credit: self.credit.clone(),
            });
            // Close may race with the send. No new admission is possible after close, and no
            // cancellation notification may remain as the last owner of a source credit.
            if self.scope.closed.load(Ordering::Acquire) {
                while self.scope.ends.try_recv().is_ok() {}
            }
        }
    }
}

/// Return an admitted source's slot now: the producer found nothing for the pipeline to do (a
/// cache hit, a skipped source, a remote handoff). Only a source that will produce no pipeline
/// output may call this; one with output releases when that output is consumed.
#[pyfunction]
pub(crate) fn release_document_source(unit: &Bound<'_, WorkUnit>) -> PyResult<()> {
    release_source(unit.get().metadata.bind(unit.py()))
}

/// Return the slot of the source `metadata` carries, if any: the source produces no output.
pub(super) fn release_source(metadata: &Bound<'_, pyo3::types::PyDict>) -> PyResult<()> {
    if let Some(work) = metadata.get_item(SOURCE_WORK_KEY)? {
        if let Ok(work) = work.cast::<SourceWork>() {
            work.get().credit.release();
        }
    }
    Ok(())
}

/// A source's output carriers, so its slot returns when the consumer has taken the last of them.
///
/// The reducer emits one output carrier per shard. `outstanding` counts those not yet consumed;
/// `finished` is set once no further output can follow: the last expected shard emitted, or the
/// source retired (`SourceEnd`, end of stream) with whatever it had. The slot is released when
/// both hold, which bounds buffered results exactly as retained output carriers did.
pub(super) struct SourceOutputs {
    credit: Arc<SourceCredit>,
    state: std::sync::Mutex<OutputsState>,
}

struct OutputsState {
    outstanding: usize,
    emitted_shards: i64,
    finished: bool,
}

impl SourceOutputs {
    pub(super) fn new(credit: Arc<SourceCredit>) -> Arc<Self> {
        Arc::new(Self {
            credit,
            state: std::sync::Mutex::new(OutputsState {
                outstanding: 0,
                emitted_shards: 0,
                finished: false,
            }),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, OutputsState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// One more output carrier, and whether it is the source's last: `shards` is the number the
    /// source decomposed into.
    pub(super) fn emitted(self: &Arc<Self>, shards: i64) -> SourceResult {
        let mut state = self.lock();
        state.outstanding += 1;
        state.emitted_shards += 1;
        // Each shard emits once (the reducer drops late duplicates), so the count never passes
        // the stamped total. If it did, only the exact total may mark the source finished.
        debug_assert!(
            state.emitted_shards <= shards,
            "a source emitted more shards than it decomposed into"
        );
        if state.emitted_shards == shards {
            state.finished = true;
        }
        SourceResult {
            _credit: self.credit.clone(),
            outputs: self.clone(),
            consumed: AtomicBool::new(false),
        }
    }

    pub(super) fn is_finished(&self) -> bool {
        self.lock().finished
    }

    /// No further output can follow. Releases now if nothing is outstanding.
    pub(super) fn finish(&self) {
        let mut state = self.lock();
        state.finished = true;
        if state.outstanding == 0 {
            self.credit.release();
        }
    }

    fn consumed(&self) {
        let mut state = self.lock();
        state.outstanding = state.outstanding.saturating_sub(1);
        if state.finished && state.outstanding == 0 {
            self.credit.release();
        }
    }
}

#[pyclass(frozen, module = "chowder._native")]
pub(super) struct SourceResult {
    pub _credit: Arc<SourceCredit>,
    outputs: Arc<SourceOutputs>,
    consumed: AtomicBool,
}

impl SourceResult {
    /// The consumer has taken this output carrier. Idempotent; dropping it consumes it too.
    pub(super) fn consume(&self) {
        if !self.consumed.swap(true, Ordering::AcqRel) {
            self.outputs.consumed();
        }
    }
}

impl Drop for SourceResult {
    fn drop(&mut self) {
        self.consume();
    }
}

/// Lazy root feed. Takes the next source descriptor, then acquires its credit before the source is
/// read, hashed or parsed.
/// Source values are copied into fresh carriers so caller-retained input metadata cannot acquire
/// an accidental ownership link to the running pipeline.
#[pyclass(module = "chowder._native")]
pub(crate) struct DocumentSourceFeed {
    input: DeferredPy,
    scope: Arc<SourceScope>,
    width: usize,
    exhausted: bool,
}

#[pymethods]
impl DocumentSourceFeed {
    #[new]
    fn new(input: &Bound<'_, PyAny>, source_concurrency: usize) -> PyResult<Self> {
        if source_concurrency == 0 {
            return Err(PyValueError::new_err("source_concurrency must be positive"));
        }
        let window = AdmissionWindow::new(source_concurrency)?;
        let (ends_tx, ends) = flume::unbounded();
        Ok(Self {
            input: DeferredPy::close_if_present(input.try_iter()?.into_any().unbind()),
            scope: Arc::new(SourceScope {
                window,
                ends_tx,
                ends,
                closed: AtomicBool::new(false),
            }),
            width: source_concurrency,
            exhausted: false,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<WorkUnit>>> {
        if self.exhausted || self.scope.closed.load(Ordering::Acquire) {
            return Ok(None);
        }
        let result = self.next_source(py);
        if result.is_err() {
            self.scope.close();
        }
        result
    }

    /// Current source ownership, including completed output not yet retired. Diagnostic only.
    #[getter]
    fn active_sources(&self) -> usize {
        self.width - self.scope.window.available()
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        self.scope.close();
        self.input.finalize(py)
    }
}

impl DocumentSourceFeed {
    fn next_source(&mut self, py: Python<'_>) -> PyResult<Option<Py<WorkUnit>>> {
        // Inputs yield descriptors only (a path, a blob or a demanded source): reading, hashing
        // and parsing happen after admission. Taking the descriptor first means end of input
        // never waits for a slot, so the stream can end, and finalize its incomplete sources,
        // even while every slot is held.
        let item = match self.input.bind(py).call_method0("__next__") {
            Ok(item) => item,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                self.exhausted = true;
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let credit = self
            .scope
            .window
            .acquire(py, true, || self.scope.closed.load(Ordering::Acquire))?
            .expect("blocking admission yields a credit or error");
        let unit = item.cast::<WorkUnit>()?.get();
        let metadata = unit.metadata.bind(py).copy()?;
        if metadata.contains(SOURCE_WORK_KEY)? {
            return Err(PyValueError::new_err(
                "a document source cannot be admitted twice",
            ));
        }
        metadata.set_item(
            SOURCE_WORK_KEY,
            Py::new(
                py,
                SourceWork {
                    source_id: unit.unit_id.clone(),
                    credit,
                    scope: self.scope.clone(),
                    observed: AtomicBool::new(false),
                },
            )?,
        )?;
        Ok(Some(Py::new(
            py,
            WorkUnit {
                payload: unit.payload.clone_ref(py),
                parent_id: unit.parent_id.clone(),
                sequence: unit.sequence,
                total_in_parent: unit.total_in_parent,
                metadata: metadata.unbind(),
                unit_id: unit.unit_id.clone(),
            },
        )?))
    }
}

impl Drop for DocumentSourceFeed {
    fn drop(&mut self) {
        self.scope.close();
    }
}
