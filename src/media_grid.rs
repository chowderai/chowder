//! Shared sampling-grid arithmetic for audio/video rows and count probes.
//!
//! Both emission and metadata-only counts use [`window_count`] so their row counts agree.
//! Subtracting a small epsilon before `ceil(duration / window_s)` avoids a spurious final
//! window when floating-point noise puts an exact multiple just above its integer.

use pyo3::prelude::*;
use pyo3::pyclass::{PyTraverseError, PyVisit};
use pyo3::types::{PyList, PyString, PyTuple};

/// Rows a `duration_s`-second file yields at `window_s` — `ceil(duration_s / window_s)`, guarded.
#[pyfunction]
pub(crate) fn window_count(duration_s: f64, window_s: f64) -> i64 {
    crate::media_grid_core::window_count(duration_s, window_s)
}

/// The grid indices in `[0, n)` that survive a pushed `(k_lo, k_hi)` range, as `(start, stop)`.
///
/// Empty when the pushed range excludes the whole file — `stop <= start`, which the caller's
/// `range` handles naturally.
#[pyfunction]
pub(crate) fn grid_index_span(n: i64, grid_range: (i64, Option<i64>)) -> (i64, i64) {
    crate::media_grid_core::grid_index_span(n, grid_range)
}

/// Lazy audio windows: retain grid coordinates, not a Python tuple for the entire recording.
/// A consumer's LIMIT/close stops allocation at the exact row it consumes.
#[pyclass(module = "chowder._native")]
pub(crate) struct AudioWindows {
    source: Py<PyString>,
    buckets: Option<Py<PyAny>>,
    next: i64,
    stop: i64,
    count: i64,
    window_s: f64,
    duration_s: f64,
}

#[pymethods]
impl AudioWindows {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.source)?;
        visit.call(&self.buckets)
    }

    fn __clear__(&mut self) {
        self.buckets = None;
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        if self.next >= self.stop {
            return Ok(None);
        }
        let k = self.next;
        let transcript = match &self.buckets {
            Some(map) => map.bind(py).call_method1("get", (k, PyList::empty(py)))?,
            None => py.None().into_bound(py),
        };
        let row = PyTuple::new(
            py,
            [
                self.source.clone_ref(py).into_any(),
                k.into_pyobject(py)?.into_any().unbind(),
                self.count.into_pyobject(py)?.into_any().unbind(),
                (k as f64 * self.window_s)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                (((k + 1) as f64 * self.window_s).min(self.duration_s))
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                self.duration_s.into_pyobject(py)?.into_any().unbind(),
                transcript.unbind(),
            ],
        )?;
        self.next += 1;
        Ok(Some(row))
    }
}

/// One file's audio windows as `(source, index, count, start_s, end_s, duration_s, transcript)`.
///
/// The grid is decode-free arithmetic, so a pushed range trims rows here. The shared
/// incremental pipeline separately owns transcription lookahead and continuation;
/// this iterator neither starts transcription nor materializes an entire recording.
///
/// The final window's `end_s` is clamped to the duration, so the last row reports the real span of
/// media it covers rather than running past the end of the file.
#[pyfunction]
pub(crate) fn audio_windows<'py>(
    py: Python<'py>,
    duration_s: f64,
    window_s: f64,
    source: &str,
    buckets: Option<Bound<'py, PyAny>>,
    grid_range: (i64, Option<i64>),
) -> AudioWindows {
    let n = window_count(duration_s, window_s);
    let (start, stop) = grid_index_span(n, grid_range);
    AudioWindows {
        source: PyString::new(py, source).unbind(),
        buckets: buckets.map(Bound::unbind),
        next: start,
        stop,
        count: n,
        window_s,
        duration_s,
    }
}
