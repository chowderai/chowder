//! Native per-stream row budget shared by static and dynamically paced producers.
//!
//! A Mutex and Condvar coordinate claims and grants. `wait_until_available` releases
//! the GIL while blocked so Python grantors can acquire it and wake the waiter.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

struct Inner {
    remaining: Mutex<i64>,
    cond: Condvar,
    growable: bool,
}

/// A thread-safe quota of rows still worth producing, re-exported by `chowder.pipeline.budget`.
#[pyclass(name = "RowBudget", frozen, module = "chowder._native")]
pub(crate) struct RowBudget {
    inner: Arc<Inner>,
}

impl RowBudget {
    fn add(&self, n: i64) -> PyResult<()> {
        if n < 0 {
            return Err(PyValueError::new_err(format!(
                "RowBudget grant/refund expects n >= 0, got {n}"
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let mut remaining = self.inner.remaining.lock().unwrap();
        *remaining = remaining.checked_add(n).ok_or_else(|| {
            PyValueError::new_err(format!(
                "RowBudget grant/refund overflows its i64 row counter: {} + {n}",
                *remaining
            ))
        })?;
        self.inner.cond.notify_all();
        Ok(())
    }
}

#[pymethods]
impl RowBudget {
    #[new]
    #[pyo3(signature = (total, *, growable=false))]
    fn new(total: i64, growable: bool) -> PyResult<Self> {
        if total < 0 {
            return Err(PyValueError::new_err(format!(
                "RowBudget total must be >= 0, got {total}"
            )));
        }
        Ok(RowBudget {
            inner: Arc::new(Inner {
                remaining: Mutex::new(total),
                cond: Condvar::new(),
                growable,
            }),
        })
    }

    /// `True` for a dynamic (pacing) budget that may receive `grant`s after creation.
    #[getter]
    fn growable(&self) -> bool {
        self.inner.growable
    }

    /// Atomically claim up to `n` rows; returns the number granted (`0` when exhausted).
    fn take(&self, n: i64) -> PyResult<i64> {
        if n < 0 {
            return Err(PyValueError::new_err(format!(
                "RowBudget.take expects n >= 0, got {n}"
            )));
        }
        let mut remaining = self.inner.remaining.lock().unwrap();
        let granted = n.min(*remaining);
        *remaining -= granted;
        Ok(granted)
    }

    /// Top the budget up by `n` rows and wake any paced waiter (the dynamic grantor's call).
    fn grant(&self, n: i64) -> PyResult<()> {
        self.add(n)
    }

    /// Return a claim whose work failed wholesale, so the quota funds the next parent.
    fn refund(&self, n: i64) -> PyResult<()> {
        self.add(n)
    }

    /// Block until at least one row is available or `timeout` elapses; returns whether rows are
    /// available. Releases the GIL around the wait so a grantor thread can wake the waiter.
    fn wait_until_available(&self, py: Python<'_>, timeout: f64) -> PyResult<bool> {
        let dur = Duration::try_from_secs_f64(timeout.max(0.0)).map_err(|_| {
            PyValueError::new_err(format!(
                "RowBudget timeout must be finite and representable as a duration, got {timeout}"
            ))
        })?;
        let inner = self.inner.clone();
        Ok(py.detach(move || {
            let remaining = inner.remaining.lock().unwrap();
            if *remaining > 0 {
                return true;
            }
            let (remaining, _timed_out) = inner.cond.wait_timeout(remaining, dur).unwrap();
            *remaining > 0
        }))
    }

    #[getter]
    fn remaining(&self) -> i64 {
        *self.inner.remaining.lock().unwrap()
    }

    #[getter]
    fn exhausted(&self) -> bool {
        self.remaining() <= 0
    }

    /// `True` when a STATIC quota is fully consumed — terminal (a growable budget is never spent).
    #[getter]
    fn spent(&self) -> bool {
        !self.inner.growable && self.exhausted()
    }

    fn __repr__(&self) -> String {
        format!(
            "RowBudget(remaining={}, growable={})",
            self.remaining(),
            self.inner.growable
        )
    }
}
