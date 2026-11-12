//! Native ownership for bounded admission. Reuses Flume's bounded channel and cancel polling;
//! neither acquisition nor retirement creates a worker or invokes Python from a destructor.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use flume::{Receiver, Sender};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// One admitted slot. Its owner returns it with [`AdmissionCredit::release`] once the work it
/// admitted is finished; dropping the last owner returns it too, so a release that never runs
/// still cannot leak the slot. Returning is idempotent: the slot goes back exactly once.
pub(crate) struct AdmissionCredit {
    returned: Sender<()>,
    released: AtomicBool,
}

impl AdmissionCredit {
    pub(crate) fn release(&self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            let _ = self.returned.try_send(());
        }
    }

    pub(crate) fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }
}

impl Drop for AdmissionCredit {
    fn drop(&mut self) {
        self.release();
    }
}

pub(crate) struct AdmissionWindow {
    available: Receiver<()>,
    returned: Sender<()>,
}

impl AdmissionWindow {
    pub(crate) fn new(capacity: usize) -> PyResult<Self> {
        if capacity == 0 {
            return Err(PyValueError::new_err("admission capacity must be positive"));
        }
        let (returned, available) = flume::bounded(capacity);
        for _ in 0..capacity {
            returned.try_send(()).expect("empty admission channel");
        }
        Ok(Self {
            available,
            returned,
        })
    }

    pub(crate) fn available(&self) -> usize {
        self.available.len()
    }

    pub(crate) fn acquire(
        &self,
        py: Python<'_>,
        blocking: bool,
        stopped: impl Fn() -> bool,
    ) -> PyResult<Option<Arc<AdmissionCredit>>> {
        let check = py
            .import(crate::python_bridge::cancel::MODULE)?
            .call_method0(crate::python_bridge::cancel::CAPTURE_CANCEL_CHECK)?;
        loop {
            py.check_signals()?;
            if stopped() || check.call0()?.extract::<bool>()? {
                return Err(crate::query_cancel::PythonCancellation::Programmatic.into_pyerr());
            }
            let received = if blocking {
                py.detach(|| {
                    self.available
                        .recv_timeout(crate::query_cancel::POLL_INTERVAL)
                })
            } else {
                self.available.try_recv().map_err(|error| match error {
                    flume::TryRecvError::Empty => flume::RecvTimeoutError::Timeout,
                    flume::TryRecvError::Disconnected => flume::RecvTimeoutError::Disconnected,
                })
            };
            match received {
                Ok(()) => {
                    let credit = Arc::new(AdmissionCredit {
                        returned: self.returned.clone(),
                        released: AtomicBool::new(false),
                    });
                    // A stop racing the grant returns the credit before any more work is admitted.
                    if stopped() || check.call0()?.extract::<bool>()? {
                        return Err(
                            crate::query_cancel::PythonCancellation::Programmatic.into_pyerr()
                        );
                    }
                    return Ok(Some(credit));
                }
                Err(flume::RecvTimeoutError::Timeout) if !blocking => return Ok(None),
                Err(flume::RecvTimeoutError::Timeout) => continue,
                Err(flume::RecvTimeoutError::Disconnected) => {
                    return Err(PyRuntimeError::new_err("admission channel disconnected"));
                }
            }
        }
    }
}

#[pyclass(frozen, module = "chowder._native")]
pub(crate) struct PipelineAdmission {
    window: AdmissionWindow,
}

#[pymethods]
impl PipelineAdmission {
    #[new]
    fn new(capacity: usize) -> PyResult<Self> {
        Ok(Self {
            window: AdmissionWindow::new(capacity)?,
        })
    }

    #[pyo3(signature = (blocking=true))]
    fn acquire(&self, py: Python<'_>, blocking: bool) -> PyResult<Option<PipelinePermit>> {
        Ok(self
            .window
            .acquire(py, blocking, || false)?
            .map(|credit| PipelinePermit {
                credit: Some(credit),
            }))
    }

    #[getter]
    fn available(&self) -> usize {
        self.window.available()
    }
}

#[pyclass(module = "chowder._native")]
pub(crate) struct PipelinePermit {
    credit: Option<Arc<AdmissionCredit>>,
}

impl PipelinePermit {
    pub(crate) fn retain(&self) -> PyResult<Arc<AdmissionCredit>> {
        self.credit
            .clone()
            .ok_or_else(|| PyValueError::new_err("pipeline permit is closed"))
    }
}

#[pymethods]
impl PipelinePermit {
    fn close(&mut self) {
        // Closing the Python owner cannot release credits held by running native workers.
        self.credit.take();
    }
}

/// The slots behind [`WorkerSlots`]. Clones share one pool. Taking, returning and shrinking all
/// happen under one lock, so no slot is ever granted above the current capacity. The capacity
/// can only shrink; slots held when it shrinks stay with their holders until they return them.
#[derive(Clone)]
pub(crate) struct SlotPool {
    state: Arc<Mutex<SlotState>>,
}

struct SlotState {
    capacity: usize,
    held: usize,
    /// Set if a grant ever left more slots held than the capacity at that moment.
    #[cfg(test)]
    peak_over_capacity: bool,
}

/// One held slot; dropping it returns the slot. It neither waits nor touches Python.
pub(crate) struct SlotGuard {
    state: Arc<Mutex<SlotState>>,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        lock(&self.state).held -= 1;
    }
}

fn lock(state: &Mutex<SlotState>) -> std::sync::MutexGuard<'_, SlotState> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl SlotPool {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            state: Arc::new(Mutex::new(SlotState {
                capacity,
                held: 0,
                #[cfg(test)]
                peak_over_capacity: false,
            })),
        }
    }

    /// Take a free slot, without waiting or touching Python.
    pub(crate) fn try_take(&self) -> Option<SlotGuard> {
        let mut state = lock(&self.state);
        if state.held >= state.capacity {
            return None;
        }
        state.held += 1;
        #[cfg(test)]
        {
            state.peak_over_capacity |= state.held > state.capacity;
        }
        Some(SlotGuard {
            state: self.state.clone(),
        })
    }

    pub(crate) fn available(&self) -> usize {
        let state = lock(&self.state);
        state.capacity.saturating_sub(state.held)
    }

    pub(crate) fn capacity(&self) -> usize {
        lock(&self.state).capacity
    }

    /// Lower the capacity to `capacity`; a larger value leaves it unchanged.
    pub(crate) fn shrink_to(&self, capacity: usize) {
        let mut state = lock(&self.state);
        state.capacity = state.capacity.min(capacity);
    }
}

/// A process-wide count of long-lived stage workers, shared by every run that holds it. A worker
/// keeps its slot until its thread has run its last call, so concurrent runs together never
/// retain more costly per-thread native state (ONNX Runtime's per-thread CUDA context, for one)
/// than the owner of that budget sized. A run that finds no free slot runs the call on a one-shot
/// thread instead.
#[pyclass(frozen, module = "chowder._native")]
pub(crate) struct WorkerSlots {
    pool: SlotPool,
}

impl WorkerSlots {
    pub(crate) fn pool(&self) -> SlotPool {
        self.pool.clone()
    }
}

#[pymethods]
impl WorkerSlots {
    /// A zero budget is valid: no worker may stay alive between calls.
    #[new]
    fn new(capacity: usize) -> Self {
        Self {
            pool: SlotPool::new(capacity),
        }
    }

    #[getter]
    fn available(&self) -> usize {
        self.pool.available()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.pool.capacity()
    }

    /// Lower the capacity to `capacity` (never raise it). Slots held now stay with their workers
    /// until those workers leave; the pool grants no more until it is within the new capacity.
    fn shrink_to(&self, capacity: usize) {
        self.pool.shrink_to(capacity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinking_bounds_every_later_grant() {
        let pool = SlotPool::new(4);
        let held: Vec<_> = (0..3).map(|_| pool.try_take().unwrap()).collect();
        assert_eq!(pool.available(), 1);
        pool.shrink_to(2);
        assert_eq!((pool.capacity(), pool.available()), (2, 0));
        assert!(pool.try_take().is_none());
        drop(held);
        assert_eq!(pool.available(), 2);
        let again: Vec<_> = std::iter::from_fn(|| pool.try_take()).collect();
        assert_eq!(
            again.len(),
            2,
            "the shrunk pool grants exactly its new capacity"
        );
        drop(again);
        pool.shrink_to(3);
        assert_eq!(
            (pool.capacity(), pool.available()),
            (2, 2),
            "a pool never grows"
        );
        assert_eq!(SlotPool::new(0).try_take().map(|_| ()), None);
    }

    #[test]
    fn a_slot_returned_after_a_shrink_to_zero_is_not_granted_again() {
        let pool = SlotPool::new(1);
        let held = pool.try_take().unwrap();
        pool.shrink_to(0);
        drop(held);
        assert!(pool.try_take().is_none());
        assert_eq!(pool.available(), 0);
    }

    #[test]
    fn concurrent_take_return_and_shrink_never_exceed_the_capacity() {
        let pool = SlotPool::new(64);
        let threads: Vec<_> = (0..16)
            .map(|thread| {
                let pool = pool.clone();
                std::thread::spawn(move || {
                    let mut held = Vec::new();
                    for step in 0..20_000usize {
                        match (step + thread) % 5 {
                            0 | 1 => held.extend(pool.try_take()),
                            2 | 3 => drop(held.pop()),
                            _ if step % 997 == 0 => pool.shrink_to(64 - (step / 997) * 3),
                            _ => {}
                        }
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        let state = lock(&pool.state);
        assert!(!state.peak_over_capacity, "a grant exceeded the capacity");
        assert_eq!(state.held, 0);
    }
}
