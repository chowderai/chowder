//! Feed cache misses into the document pipeline within the remaining row budget.
//!
//! A spent static quota must stop the next file read, not just emission. Hash the bytes
//! actually sent to the parser: reusing an enumeration digest would cache changed content
//! under a stale key (TOCTOU).
//!
//! Python supplies metadata, hashing and warnings. The owning pipeline retains
//! its native admission credit until the feeder and processing workers retire;
//! no Python finalization belongs in this feed's Rust Drop.
//! See `src/python_bridge/finalization.rs` for the canonical teardown rule.

use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::pdf::parse::parse_types::{new_unit_id, WorkUnit};

/// Lazily turns cache-miss paths into `WorkUnit[bytes]`. See the module docs.
#[pyclass(module = "chowder._native")]
pub(crate) struct ParseUnitFeed {
    paths: Vec<String>,
    next_path: usize,
    /// The shared `RowBudget`, when a LIMIT or the AI-filter grantor supplied one.
    budget: Option<Py<PyAny>>,
    page_ceiling: Option<i64>,
    max_bytes: i64,
    /// `unit_id -> (source, digest)`, populated as units are fed; the driver maps envelopes back.
    index: Py<PyDict>,
}

#[pymethods]
impl ParseUnitFeed {
    #[new]
    fn new(
        paths: Vec<String>,
        index: Py<PyDict>,
        budget: Option<Py<PyAny>>,
        page_ceiling: Option<i64>,
        max_bytes: i64,
    ) -> Self {
        ParseUnitFeed {
            paths,
            next_path: 0,
            budget,
            page_ceiling,
            max_bytes,
            index,
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let producer = py.import(crate::python_bridge::producer_document::MODULE)?;
        let cache = producer.getattr(crate::python_bridge::producer_document::CACHE)?;
        let log = producer.getattr(crate::python_bridge::producer_document::LOG)?;
        let shared = py.import(crate::python_bridge::producer_shared::MODULE)?;
        let pathlib = py.import("pathlib")?.getattr("Path")?;

        loop {
            // Static quota spent forever — stop reading file bytes entirely.
            if let Some(budget) = &self.budget {
                if budget.bind(py).getattr("spent")?.extract::<bool>()? {
                    return Ok(None);
                }
            }
            let Some(path) = self.paths.get(self.next_path).cloned() else {
                return Ok(None);
            };
            self.next_path += 1;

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
                    continue;
                }
            };
            let skip: bool = shared
                .call_method1(
                    crate::python_bridge::producer_shared::SKIP_OVERSIZE,
                    (&path, size, self.max_bytes),
                )?
                .extract()?;
            if skip {
                continue;
            }

            // A single unreadable file must not truncate the feed — the pipeline's feeder would
            // otherwise die and silently end the glob early. Narrow to OSError so a programming
            // error still surfaces.
            // Release the GIL while loading a source so other pipeline stages
            // can run. A file may grow after the stat/check above: read at most
            // cap+1 bytes, then reuse the same size policy before hashing or
            // copying into Python. The final byte proves an oversize source.
            let read_limit = self.max_bytes.max(0) as u64 + 1;
            let read = crate::source_stop::detach_stoppable(py, |stop| {
                crate::source_io::read_file_capped(
                    &path,
                    size,
                    self.max_bytes.max(0) as u64,
                    || stop.is_cancelled(),
                )
            })?;
            let payload = match read {
                Ok(bytes) => bytes,
                Err(exc) => {
                    let _ = log.call_method1(
                        "warning",
                        (
                            "chowder.arrow: skipping %s (read failed): %r",
                            &path,
                            exc.to_string(),
                        ),
                    );
                    continue;
                }
            };
            if payload.len() as u64 == read_limit {
                let skip: bool = shared
                    .call_method1(
                        crate::python_bridge::producer_shared::SKIP_OVERSIZE,
                        (&path, payload.len(), self.max_bytes),
                    )?
                    .extract()?;
                if skip {
                    continue;
                }
            }
            let payload = PyBytes::new(py, &payload);

            // Hash what we actually parse — see the module docs on the TOCTOU window.
            let digest: String = match cache.call_method1("sha256_of_bytes", (&payload,)) {
                Ok(v) => v.extract()?,
                Err(err) if err.is_instance_of::<PyOSError>(py) => {
                    let _ = log.call_method1(
                        "warning",
                        (
                            "chowder.arrow: skipping %s (hash failed): %r",
                            &path,
                            err.value(py).clone(),
                        ),
                    );
                    continue;
                }
                Err(err) => return Err(err),
            };

            // `Path.stem` through Python so the multi-suffix rule can't drift from the reducer's
            // expectation of the parent id.
            let stem: String = pathlib.call1((&path,))?.getattr("stem")?.extract()?;
            let metadata = producer.call_method1(
                "_explode_meta",
                (
                    self.budget.as_ref().map(|b| b.clone_ref(py)),
                    self.page_ceiling,
                ),
            )?;
            let unit_id = new_unit_id(py)?;
            let unit = Py::new(
                py,
                WorkUnit {
                    payload: payload.into_any().unbind(),
                    parent_id: stem,
                    sequence: 0,
                    total_in_parent: 1,
                    metadata: metadata.cast_into::<PyDict>()?.unbind(),
                    unit_id: unit_id.clone(),
                },
            )?;
            self.index.bind(py).set_item(&unit_id, (&path, &digest))?;
            let _ = log.call_method1(
                "info",
                (
                    "chowder.arrow: parsing %s (sha256=%s)",
                    &path,
                    &digest[..12.min(digest.len())],
                ),
            );
            return Ok(Some(unit.into_any()));
        }
    }
}
