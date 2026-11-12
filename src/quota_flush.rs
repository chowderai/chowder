//! Shared batch-flush and LIMIT accounting for source accumulators.
//!
//! [`QuotaFlusher::decide`] chooses a flush; [`QuotaFlusher::commit`] records it after
//! rendering. Splitting the steps avoids re-entering a mutably borrowed Rust buffer owner.
//! Python's note callback composes both steps.
//!
//! remaining() includes buffered rows as well as emitted rows. Ignoring pending rows would
//! over-read the next file at each source boundary.

use pyo3::prelude::*;

/// The flush/quota decision shared by the frame, window and line accumulators.
#[pyclass(module = "chowder._native")]
pub(crate) struct QuotaFlusher {
    render: Py<PyAny>,
    advance: Py<PyAny>,
    max_batch_rows: i64,
    limit: Option<i64>,
    emitted: i64,
}

impl QuotaFlusher {
    /// Given `pending` rows buffered: whether to flush now, and whether that flush is the one that
    /// meets the quota. `reached` is computed BEFORE the flush and feeds back into [`Self::commit`].
    pub(crate) fn decide(&self, pending: i64) -> (bool, bool) {
        let reached = self
            .limit
            .is_some_and(|limit| self.emitted + pending >= limit);
        (reached || pending >= self.max_batch_rows, reached)
    }

    /// Account for a flush of `rows`: tick progress, count it, and report whether the quota is met.
    pub(crate) fn commit(&mut self, py: Python<'_>, rows: i64, reached: bool) -> PyResult<bool> {
        self.advance.bind(py).call1((rows,))?;
        self.emitted += rows;
        Ok(reached || self.limit.is_some_and(|limit| self.emitted >= limit))
    }
}

#[pymethods]
impl QuotaFlusher {
    #[new]
    #[pyo3(signature = (render, advance, *, max_batch_rows, limit=None))]
    fn new(render: Py<PyAny>, advance: Py<PyAny>, max_batch_rows: i64, limit: Option<i64>) -> Self {
        QuotaFlusher {
            render,
            advance,
            max_batch_rows: max_batch_rows.max(1),
            limit,
            emitted: 0,
        }
    }

    /// Call AFTER appending one row, with the number of rows now buffered. Returns the batch to
    /// emit at a flush boundary (`None` otherwise) and whether the `limit` quota is now met.
    ///
    /// `pending` is passed in rather than read back through a callback, so an owner keeping its
    /// buffers in Rust can drive the same spine without a Python call per row.
    #[pyo3(signature = (pending))]
    fn note(&mut self, py: Python<'_>, pending: i64) -> PyResult<(Option<Py<PyAny>>, bool)> {
        let (flush_now, reached) = self.decide(pending);
        if !flush_now {
            return Ok((None, false));
        }
        let batch = self.render.bind(py).call0()?;
        let rows: i64 = batch.getattr("num_rows")?.extract()?;
        let done = self.commit(py, rows, reached)?;
        Ok((Some(batch.unbind()), done))
    }

    /// The trailing partial batch, or `None` when nothing is buffered.
    #[pyo3(signature = (pending))]
    fn flush(&mut self, py: Python<'_>, pending: i64) -> PyResult<Option<Py<PyAny>>> {
        if pending == 0 {
            return Ok(None);
        }
        let batch = self.render.bind(py).call0()?;
        let rows: i64 = batch.getattr("num_rows")?.extract()?;
        self.commit(py, rows, false)?;
        Ok(Some(batch.unbind()))
    }

    /// Rows still owed the `limit` quota, counting buffered-not-yet-flushed rows. `None` when
    /// unbounded.
    #[pyo3(signature = (pending))]
    fn remaining(&self, pending: i64) -> Option<i64> {
        self.limit
            .map(|limit| (limit - self.emitted - pending).max(0))
    }
}
