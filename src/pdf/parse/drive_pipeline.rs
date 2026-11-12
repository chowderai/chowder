//! Render completed envelopes, publish eligible cache results and stream projections.
//!
//! Complete single-shard documents may be cached. Sharded documents spool to disk;
//! an incomplete or failed shard poisons that digest so a partial document cannot cache.
//! An absent spool means no result-cache owner (server compute): neither publication
//! nor shard spooling runs. Rendering/projection and completion remain the same.
//! A single-shard render failure emits an incomplete error placeholder for every page,
//! never one row for the whole document. Render errors remain isolated per document.
//! An unopened document has no page tree: it emits one uncached document-failure row with
//! unknown page identity, matching the count probe and metadata-only skeletons.
//!
//! A served stream (`source_done`) also yields `SourceDone(source)` once a document has retired:
//! its slot was released (the reducer finished it and every output was consumed here) or every
//! owner of its credit is gone, so no further page of it can follow. That covers every ending (all
//! shards, pages cut by a filter or LIMIT, failed shards and documents) without counting pages
//! here, and it follows every batch of the document already queued here. Senders cache a retired document only when its pages are
//! complete and exact; otherwise retirement just releases it.
//!
//! Call on_doc before handing out batches so LIMIT closing within the boundary document
//! does not omit completed parse work. Python owns the spool's finally-based cleanup,
//! including early close; off-GIL Rust Drop must not perform Python finalization.
//! See `src/python_bridge/finalization.rs` for the canonical teardown rule.

use pyo3::exceptions::{PyException, PyOSError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use std::sync::{Arc, Weak};

use crate::pdf::parse::parse_types::{failure_message, DocumentEnvelope, ErrorEnvelope, WorkUnit};
use crate::pdf::parse::source_window::{
    SourceCredit, SourceResult, SourceWork, SOURCE_RESULT_KEY, SOURCE_WORK_KEY,
};

/// Streams one parse run's projected page batches. See the module docs.
#[pyclass(module = "chowder._native")]
pub(crate) struct DrivePipeline {
    items: Py<PyAny>,
    index: Py<PyDict>,
    spool: Py<PyAny>,
    proj: Py<PyAny>,
    cache_dir: Py<PyAny>,
    max_batch_rows: i64,
    on_doc: Option<Py<PyAny>>,
    /// Projected batches produced by the current document and not yet handed out.
    pending: std::collections::VecDeque<Py<PyAny>>,
    exhausted: bool,
    /// Yield `SourceDone` markers (a served stream) — see the module docs.
    source_done: bool,
    /// Sources seen while `source_done`, until their admission credit retires. One seen without
    /// a credit retires when the run ends.
    retiring: Vec<(String, Option<Weak<SourceCredit>>)>,
}

/// This item's output is taken: its batches are queued here. Consume its output carrier: a
/// document's envelope, or the reducer's re-carried failure of an unopened document.
fn consume(py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<()> {
    let carrier = match item.cast::<ErrorEnvelope>() {
        Ok(env) => env.get().item.bind(py).clone(),
        Err(_) => item.clone(),
    };
    if let Ok(unit) = carrier.cast::<WorkUnit>() {
        let metadata = unit.get().metadata.bind(py);
        if let Some(result) = metadata.get_item(SOURCE_RESULT_KEY)? {
            if let Ok(result) = result.cast::<SourceResult>() {
                result.get().consume();
            }
        }
    }
    Ok(())
}

impl DrivePipeline {
    /// Handle one item off the pipeline, queueing whatever it produces.
    fn accept(&mut self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<()> {
        let producer = py.import(crate::python_bridge::producer_document::MODULE)?;
        let log = producer.getattr(crate::python_bridge::producer_document::LOG)?;

        if item.is_instance_of::<ErrorEnvelope>() {
            let env = item.cast::<ErrorEnvelope>()?;
            let e = env.get();
            let err = PyErr::from_value(e.exception.bind(py).clone());
            if crate::query_cancel::PythonCancellation::from_pyerr(py, &err).is_some()
                || !err.is_instance_of::<PyException>(py)
            {
                return Err(err);
            }
            let _ = log.call_method1(
                "warning",
                (
                    "chowder.arrow: stage error from %s: %r",
                    e.stage_name.clone(),
                    e.exception.clone_ref(py),
                ),
            );
            // The reducer has already backfilled page errors. This is an unopened document:
            // retain its source as one failure row, without inventing a page identity.
            if let Ok(failed) = e.item.bind(py).cast::<WorkUnit>() {
                let unit = failed.get();
                // LocalUnits preserves the parse feed's unit id but copies the original
                // admission metadata. SourceWork's id is therefore not the index key.
                let metadata = unit.metadata.bind(py);
                let credit = match metadata.get_item(SOURCE_RESULT_KEY)? {
                    Some(result) => Some(Arc::downgrade(
                        &result.cast::<SourceResult>()?.get()._credit,
                    )),
                    None => match metadata.get_item(SOURCE_WORK_KEY)? {
                        Some(work) => {
                            Some(Arc::downgrade(&work.cast::<SourceWork>()?.get().credit))
                        }
                        None => None,
                    },
                };
                if let Some(mapped) = self.index.bind(py).get_item(&unit.unit_id)? {
                    let (source, _): (String, String) = mapped.extract()?;
                    self.track(&source, credit);
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("source", &source)?;
                    kwargs.set_item("error", e.failure_message(py))?;
                    let batches = producer.call_method(
                        crate::python_bridge::producer_document::DOCUMENT_FAILURE_BATCHES,
                        (),
                        Some(&kwargs),
                    )?;
                    if let Some(on_doc) = &self.on_doc {
                        on_doc.bind(py).call1((&source, 0))?;
                    }
                    for batch in batches.try_iter()? {
                        self.pending.push_back(
                            batch?
                                .call_method1("select", (self.proj.bind(py),))?
                                .unbind(),
                        );
                    }
                }
            }
            return Ok(());
        }
        let Ok(unit) = item.cast::<WorkUnit>() else {
            return Ok(());
        };
        let payload = unit.get().payload.bind(py).clone();
        if !payload.is_instance_of::<DocumentEnvelope>() {
            return Ok(());
        }
        let envelope = payload.cast::<DocumentEnvelope>()?;
        let (doc_id, page_count, incomplete, pages_total, source_unit_id, shard_index) = {
            let e = envelope.get();
            (
                e.doc_id.clone(),
                e.page_count,
                e.incomplete,
                e.pages_total,
                e.source_unit_id.clone(),
                e.shard_index,
            )
        };
        let sharded = shard_index.is_some();

        // Typed shard identity: a multi-shard document's envelopes carry the ORIGINAL unit id, so
        // the shard-suffixed `doc_id` (the reducer's internal fence key) is never parsed here.
        let key = match source_unit_id.filter(|s| !s.is_empty()) {
            Some(id) => id,
            None => doc_id.clone(),
        };
        let Some(mapped) = self.index.bind(py).get_item(&key)? else {
            let _ = log.call_method1(
                "warning",
                ("chowder.arrow: envelope for unknown doc_id %r", doc_id),
            );
            return Ok(());
        };
        let (source, digest): (String, String) = mapped.extract()?;
        let credit = match unit.get().metadata.bind(py).get_item(SOURCE_RESULT_KEY)? {
            Some(result) => Some(Arc::downgrade(
                &result.cast::<SourceResult>()?.get()._credit,
            )),
            None => None,
        };
        self.track(&source, credit);

        let kwargs = PyDict::new(py);
        kwargs.set_item("source", &source)?;
        kwargs.set_item("max_batch_rows", self.max_batch_rows)?;
        let rendered = producer
            .call_method(
                crate::python_bridge::producer_document::FULL_BATCHES,
                (&payload,),
                Some(&kwargs),
            )
            .and_then(|it| it.try_iter()?.collect::<PyResult<Vec<_>>>());

        let full: Vec<Bound<'_, PyAny>> = match rendered {
            Ok(batches) => batches,
            Err(err) => {
                // Propagate cancellation and control-flow BaseExceptions unchanged; they must
                // retire the query, not become successful placeholder output. Keep the explicit
                // QueryCancelledError check because it subclasses Exception.
                if crate::query_cancel::PythonCancellation::from_pyerr(py, &err).is_some()
                    || !err.is_instance_of::<PyException>(py)
                {
                    return Err(err);
                }
                let _ = log.call_method1(
                    "warning",
                    (
                        "chowder.arrow: render failed for %s: %r",
                        &source,
                        err.value(py).clone(),
                    ),
                );
                if sharded {
                    // A lost shard → the document can't cache complete.
                    if !self.spool.is_none(py) {
                        self.spool.bind(py).call_method1("poison", (&digest,))?;
                    }
                    return Ok(());
                }
                // Emit one flagged, uncached row per failed page so content and metadata-only
                // projections have identical counts. The render failed before yielding, so no row duplicates.
                let kwargs = PyDict::new(py);
                kwargs.set_item("source", &source)?;
                kwargs.set_item("pages", page_count)?;
                kwargs.set_item("pages_total", pages_total.unwrap_or(page_count))?;
                kwargs.set_item("max_batch_rows", self.max_batch_rows)?;
                kwargs.set_item("error", failure_message("render", &err))?;
                let placeholders = producer
                    .call_method(
                        crate::python_bridge::producer_document::PLACEHOLDER_BATCHES,
                        (),
                        Some(&kwargs),
                    )?
                    .try_iter()?
                    .collect::<PyResult<Vec<_>>>()?;
                if let Some(on_doc) = &self.on_doc {
                    on_doc.bind(py).call1((&source, page_count))?;
                }
                for batch in placeholders {
                    let projected = batch.call_method1("select", (self.proj.bind(py),))?;
                    self.pending.push_back(projected.unbind());
                }
                return Ok(());
            }
        };

        if sharded && !self.spool.is_none(py) {
            if incomplete {
                // Truncated (LIMIT budget) or failed shard: never cacheable on this stream.
                self.spool.bind(py).call_method1("poison", (&digest,))?;
            } else {
                self.spool
                    .bind(py)
                    .call_method1("add", (&digest, &source, &payload, full.clone()))?;
            }
        } else if !self.spool.is_none(py) && !full.is_empty() && !incomplete {
            let kwargs = PyDict::new(py);
            kwargs.set_item("cache_dir", self.cache_dir.bind(py))?;
            let cache = producer.getattr(crate::python_bridge::producer_document::CACHE)?;
            if let Err(err) = cache.call_method("write", (&digest, full.clone()), Some(&kwargs)) {
                if crate::query_cancel::PythonCancellation::from_pyerr(py, &err).is_some() {
                    return Err(err);
                }
                if err.is_instance_of::<PyOSError>(py) {
                    let _ = log.call_method1(
                        "warning",
                        (
                            "chowder.arrow: cache write failed for %s: %r",
                            &source,
                            err.value(py).clone(),
                        ),
                    );
                } else {
                    return Err(err);
                }
            }
        }

        // Tick BEFORE the batches are handed out — see the module docs.
        if let Some(on_doc) = &self.on_doc {
            let mut rows: i64 = 0;
            for batch in &full {
                rows += batch.getattr("num_rows")?.extract::<i64>()?;
            }
            on_doc.bind(py).call1((&source, rows))?;
        }
        for batch in full {
            let projected = batch.call_method1("select", (self.proj.bind(py),))?;
            self.pending.push_back(projected.unbind());
        }
        Ok(())
    }

    /// Watch `source`'s admission credit (once per source) while serving `SourceDone`.
    fn track(&mut self, source: &str, credit: Option<Weak<SourceCredit>>) {
        if self.source_done && !self.retiring.iter().any(|(name, _)| name == source) {
            self.retiring.push((source.to_string(), credit));
        }
    }

    /// Queue `SourceDone` for every watched source that has retired; at the end of the run,
    /// every source has.
    fn retire(&mut self, py: Python<'_>, ended: bool) -> PyResult<()> {
        if self.retiring.is_empty() {
            return Ok(());
        }
        let producer = py.import(crate::python_bridge::producer_document::MODULE)?;
        let marker = producer.getattr(crate::python_bridge::producer_document::SOURCE_DONE)?;
        let mut still = Vec::with_capacity(self.retiring.len());
        for (source, credit) in std::mem::take(&mut self.retiring) {
            // Released (its last output consumed, or it had none), or every owner gone.
            let retired = credit
                .as_ref()
                .is_some_and(|credit| credit.upgrade().is_none_or(|credit| credit.is_released()));
            if ended || retired {
                self.pending.push_back(marker.call1((&source,))?.unbind());
            } else {
                still.push((source, credit));
            }
        }
        self.retiring = still;
        Ok(())
    }
}

#[pymethods]
impl DrivePipeline {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        items: Py<PyAny>,
        index: Py<PyDict>,
        spool: Py<PyAny>,
        proj: Py<PyAny>,
        cache_dir: Py<PyAny>,
        max_batch_rows: i64,
        on_doc: Option<Py<PyAny>>,
        source_done: bool,
    ) -> Self {
        DrivePipeline {
            items,
            index,
            spool,
            proj,
            cache_dir,
            max_batch_rows,
            on_doc,
            pending: std::collections::VecDeque::new(),
            exhausted: false,
            source_done,
            retiring: Vec::new(),
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        loop {
            if let Some(batch) = self.pending.pop_front() {
                return Ok(Some(batch));
            }
            if self.exhausted {
                return Ok(None);
            }
            match self.items.bind(py).call_method0("__next__") {
                Ok(item) => {
                    // A source can retire while the next item is awaited: queue its completion
                    // before this item's batches, and drop the item before checking again.
                    self.retire(py, false)?;
                    self.accept(py, &item)?;
                    consume(py, &item)?;
                    drop(item);
                    self.retire(py, false)?;
                }
                Err(err) if err.is_instance_of::<pyo3::exceptions::PyStopIteration>(py) => {
                    self.exhausted = true;
                    self.retire(py, true)?;
                }
                Err(err) => return Err(err),
            }
        }
    }
}
