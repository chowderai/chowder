//! Native activity accounting and one-shot Python lease transfer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use super::lock;

#[derive(Debug)]
struct ActivityState {
    active: usize,
    last_idle: Instant,
}

/// Shared activity state for one resident model.
///
/// All mutations are native. In particular, [`ModelLease::drop`] is safe on Tokio workers and
/// PyArrow teardown threads: it runs no Python and requires no GIL.
#[derive(Debug)]
pub(super) struct ModelActivity {
    state: Mutex<ActivityState>,
    idle: Condvar,
}

impl Default for ModelActivity {
    fn default() -> Self {
        Self {
            state: Mutex::new(ActivityState {
                active: 0,
                last_idle: Instant::now(),
            }),
            idle: Condvar::new(),
        }
    }
}

impl ModelActivity {
    pub(super) fn acquire(self: &Arc<Self>) -> ModelLease {
        lock(&self.state).active += 1;
        ModelLease {
            activity: self.clone(),
        }
    }

    pub(super) fn active(&self) -> usize {
        lock(&self.state).active
    }

    pub(super) fn idle_for(&self) -> Option<Duration> {
        let state = lock(&self.state);
        (state.active == 0).then(|| state.last_idle.elapsed())
    }

    pub(super) fn wait_idle(&self, timeout: Duration) -> bool {
        let state = lock(&self.state);
        if state.active == 0 {
            return true;
        }
        let (state, _timeout) = self
            .idle
            .wait_timeout_while(state, timeout, |state| state.active > 0)
            .unwrap_or_else(|poison| poison.into_inner());
        state.active == 0
    }

    pub(super) fn wait_idle_or_cancelled(&self, timeout: Duration, cancelled: &AtomicBool) -> bool {
        let state = lock(&self.state);
        if state.active == 0 || cancelled.load(Ordering::Acquire) {
            return state.active == 0;
        }
        let (state, _timeout) = self
            .idle
            .wait_timeout_while(state, timeout, |state| {
                state.active > 0 && !cancelled.load(Ordering::Acquire)
            })
            .unwrap_or_else(|poison| poison.into_inner());
        state.active == 0
    }

    pub(super) fn wake_waiters(&self) {
        // Serialize with the predicate check and Condvar's atomic unlock-and-wait.
        // The cancellation flag is external, so notifying without this lock can
        // lose a shutdown wakeup just before an upgrade waiter parks.
        let _state = lock(&self.state);
        self.idle.notify_all();
    }

    fn release(&self) {
        let mut state = lock(&self.state);
        debug_assert!(state.active > 0, "model lease count underflow");
        if state.active == 0 {
            return;
        }
        state.active -= 1;
        if state.active == 0 {
            state.last_idle = Instant::now();
            self.idle.notify_all();
        }
    }
}

/// One native claim on a resident model.
///
/// This is deliberately not `Clone`: one acquisition increments once and one drop decrements once.
/// AI tasks share the enclosing `Arc<RustRuntime>`, so the lease drops when the final runtime owner
/// disappears rather than once per task clone.
#[derive(Debug)]
pub(crate) struct ModelLease {
    activity: Arc<ModelActivity>,
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        self.activity.release();
    }
}

/// A one-shot Python boundary token returned by the native model manager.
///
/// `build_runtime` takes the native [`ModelLease`] out immediately. The Python shell then owns no
/// resource, so retaining its frame or collecting it off-GIL cannot delay or trigger model release.
#[pyclass(module = "chowder._native", name = "ModelLease")]
pub(crate) struct PyModelLease {
    pub(super) lease: Option<ModelLease>,
}

impl PyModelLease {
    pub(crate) fn take_native(&mut self) -> PyResult<ModelLease> {
        self.lease
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("model lease has already been transferred"))
    }
}

#[pymethods]
impl PyModelLease {
    fn release(&mut self) {
        self.lease.take();
    }

    #[getter]
    fn released(&self) -> bool {
        self.lease.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_notification_serializes_with_waiter_predicate() {
        let activity = Arc::new(ModelActivity::default());
        // Model the interval between checking the cancellation predicate and
        // Condvar's atomic unlock-and-wait. Notification must not pass this lock.
        let state = lock(&activity.state);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let other = activity.clone();
        let notifier = std::thread::spawn(move || {
            entered_tx.send(()).unwrap();
            other.wake_waiters();
            done_tx.send(()).unwrap();
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let premature = done_rx.recv_timeout(Duration::from_millis(100)).is_ok();
        drop(state);
        notifier.join().unwrap();
        assert!(!premature, "notification escaped the predicate mutex");
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    }
}
