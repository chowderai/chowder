//! Probe and replay one document after the reader admits its source.
//!
//! The reader owns source scheduling and the shared row budget. This helper owns neither a
//! source list nor a second LIMIT. Apply the size cap before hashing/probing so cached and
//! uncached oversized files behave identically. A miss only requests parsing: the parser
//! hashes the bytes it actually consumes, rather than reusing this probe's digest.
//!
//! Python owns leaf callbacks and progress finalization. Yield (source, None) for an empty
//! replay so it still counts as a document. The wrapper's finally accounts for early close
//! without requiring Python work from a Rust drop during GC.
//! See `src/python_bridge/finalization.rs` for the canonical teardown rule.

use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;

/// The cached document currently being replayed.
struct CurrentDoc {
    source: String,
    /// Its already-buffered, stamped and projected page batches (pyarrow objects).
    batches: std::collections::VecDeque<Py<PyAny>>,
    produced: bool,
}

/// Lazy cache replay for one admitted source. See the module docs.
#[pyclass(module = "chowder._native")]
pub(crate) struct CacheReplayPass {
    pending_path: Option<String>,
    proj: Py<PyAny>,
    cache_dir: Py<PyAny>,
    max_bytes: i64,
    /// True only after a readable, within-policy source misses the cache.
    missed: bool,
    current: Option<CurrentDoc>,
}

impl CacheReplayPass {
    fn producer<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import(crate::python_bridge::producer_document::MODULE)
            .map(|m| m.into_any())
    }

    /// Probe this source once, returning whether a validated replay is available.
    fn advance_document(&mut self, py: Python<'_>) -> PyResult<bool> {
        let producer = self.producer(py)?;
        let cache = producer.getattr(crate::python_bridge::producer_document::CACHE)?;
        let log = producer.getattr(crate::python_bridge::producer_document::LOG)?;
        let shared = py.import(crate::python_bridge::producer_shared::MODULE)?;
        if let Some(path) = self.pending_path.take() {
            // The size cap goes BEFORE the cache probe (see the module docs), and before the hash
            // so we never read a file we are about to drop.
            let size = match crate::source_stop::detach_stoppable(py, |_| std::fs::metadata(&path))?
            {
                Ok(meta) => meta.len(),
                Err(exc) => {
                    let _ = log.call_method1(
                        "warning",
                        (
                            "chowder.arrow: skipping %s (stat failed): %r",
                            &path,
                            exc.to_string(),
                        ),
                    );
                    return Ok(false);
                }
            };
            // Through Python so the cap's warning message keeps ONE home.
            let skip: bool = shared
                .call_method1(
                    crate::python_bridge::producer_shared::SKIP_OVERSIZE,
                    (&path, size, self.max_bytes),
                )?
                .extract()?;
            if skip {
                return Ok(false);
            }

            let path_obj = py.import("pathlib")?.getattr("Path")?.call1((&path,))?;
            let digest: String = match cache.call_method1("sha256_of_file", (&path_obj,)) {
                Ok(v) => v.extract()?,
                Err(err)
                    if crate::query_cancel::PythonCancellation::from_pyerr(py, &err).is_some() =>
                {
                    // QueryCancelledError is also an OSError. It ends the query;
                    // it must not become a skipped file or a cache miss.
                    return Err(err);
                }
                Err(err) if err.is_instance_of::<PyOSError>(py) => {
                    let _ = log.call_method1(
                        "warning",
                        (
                            "chowder.arrow: skipping %s (hash failed): %r",
                            &path,
                            err.value(py).clone(),
                        ),
                    );
                    return Ok(false);
                }
                Err(err) => return Err(err),
            };

            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("source", &path)?;
            kwargs.set_item("proj", self.proj.bind(py))?;
            kwargs.set_item("cache_dir", self.cache_dir.bind(py))?;
            let cached = producer.call_method(
                crate::python_bridge::producer_document::REPLAY_CACHED_DOC,
                (&digest,),
                Some(&kwargs),
            )?;
            if cached.is_none() {
                self.missed = true;
                return Ok(false);
            }
            let batches: Vec<Py<PyAny>> = cached.extract()?;
            self.current = Some(CurrentDoc {
                source: path,
                batches: batches.into(),
                produced: false,
            });
            return Ok(true);
        }
        Ok(false)
    }
}

#[pymethods]
impl CacheReplayPass {
    #[new]
    fn new(path: String, proj: Py<PyAny>, cache_dir: Py<PyAny>, max_bytes: i64) -> Self {
        CacheReplayPass {
            pending_path: Some(path),
            proj,
            cache_dir,
            max_bytes,
            missed: false,
            current: None,
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// `(source, batch)` — or `(source, None)` for a cached document that replayed no batches.
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(String, Option<Py<PyAny>>)>> {
        loop {
            let Some(doc) = &mut self.current else {
                if !self.advance_document(py)? {
                    return Ok(None);
                }
                continue;
            };
            if let Some(batch) = doc.batches.pop_front() {
                doc.produced = true;
                return Ok(Some((doc.source.clone(), Some(batch))));
            }
            let (source, produced) = (doc.source.clone(), doc.produced);
            self.current = None;
            if !produced {
                return Ok(Some((source, None)));
            }
        }
    }

    /// Whether this source needs parsing. Only authoritative once the pass is drained.
    #[getter]
    fn missed(&self) -> bool {
        self.missed
    }
}
