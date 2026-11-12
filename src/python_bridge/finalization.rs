//! Deferred Python finalization for native owners that may drop outside safe GIL contexts.

use std::ops::Deref;
use std::sync::{LazyLock, Mutex};

use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;

// Defer stream-owned Python references to the graveyard on every Drop path.
// Running gen_close during cyclic GC or off-GIL Arrow cleanup is unsafe. Moving
// Py handles under a native mutex keeps them rooted without invoking Python.
// At a safe flush, explicitly close iterators before decref: tracebacks/debuggers
// may retain another reference, so decref alone cannot ensure early cancellation.
// Natural exhaustion still runs producer finally promptly.
// See src/python_bridge/finalization.rs.
/// One deferred reference: the object, and what the flush should do with it.
type Deferred = (Py<PyAny>, Finalization);

static PYTHON_GRAVEYARD: LazyLock<Mutex<Vec<Deferred>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// What the graveyard does with a deferred Python reference when it flushes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Finalization {
    /// No semantic teardown belongs to the native owner's lifetime; its only job was to keep the
    /// Python object alive. Factories, probes, registries and budgets take this action.
    DecrefOnly,
    /// Call `close()` when the object exposes it, THEN decref — for the source iterator whose native
    /// stream scope has ended. `PyGenProvider` accepts arbitrary iterators, so absence of `close` is
    /// valid; a real Python generator always exposes the idempotent method. Explicit close makes
    /// LIMIT/early-break cancellation deterministic even when a traceback, debugger or profiler
    /// retains another reference to the returned generator.
    CloseIfPresent,
}

impl Finalization {
    fn run(self, py: Python<'_>, object: &Py<PyAny>) -> PyResult<()> {
        match self {
            Self::DecrefOnly => Ok(()),
            Self::CloseIfPresent => match object.bind(py).getattr("close") {
                Ok(close) => close.call0().map(|_| ()),
                Err(err) if err.is_instance_of::<PyAttributeError>(py) => Ok(()),
                Err(err) => Err(err),
            },
        }
    }
}

fn defer_python(object: Py<PyAny>, finalization: Finalization) {
    PYTHON_GRAVEYARD
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .push((object, finalization));
}

/// A Python reference that is safe to own from a native execution plan or stream.
///
/// PyArrow may release the GIL while closing the Arrow C stream, outside PyO3's attachment
/// tracking. The final Rust owner therefore transfers this reference to a process graveyard rather
/// than decrefing it directly. The graveyard is drained only from an explicit Python entry point,
/// where the GIL is known to be held.
#[derive(Debug)]
pub(crate) struct DeferredPy {
    object: Option<Py<PyAny>>,
    finalization: Finalization,
}

impl DeferredPy {
    /// A reference whose only job is to keep a Python object alive until a safe decref point.
    pub(crate) fn decref_only(object: Py<PyAny>) -> Self {
        Self {
            object: Some(object),
            finalization: Finalization::DecrefOnly,
        }
    }

    /// A stream-scoped object whose idempotent, nonblocking ``close`` performs cancellation.
    pub(crate) fn close_if_present(object: Py<PyAny>) -> Self {
        Self {
            object: Some(object),
            finalization: Finalization::CloseIfPresent,
        }
    }

    /// Retire from an explicit, attached close entry point, not from Drop/GC. Take the reference
    /// before invoking user code so a failing close cannot be retried by deferred finalization.
    /// The owner must stop polling this handle before calling this method.
    pub(crate) fn finalize(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(object) = self.object.take() {
            self.finalization.run(py, &object)?;
        }
        Ok(())
    }
}

impl Deref for DeferredPy {
    type Target = Py<PyAny>;

    fn deref(&self) -> &Self::Target {
        self.object
            .as_ref()
            .expect("deferred Python object present until drop")
    }
}

impl Drop for DeferredPy {
    fn drop(&mut self) {
        if let Some(object) = self.object.take() {
            defer_python(object, self.finalization);
        }
    }
}

/// Finalize and decref every deferred Python object at a known-safe Python entry point. Cheap when
/// empty (the common case). Deferred objects are GC-rooted, so those abandoned by earlier queries
/// survive intact and finalize cleanly here.
pub(crate) fn flush_python_graveyard(py: Python) {
    // Take under the lock, then close/drop OUTSIDE it: generator close runs arbitrary Python, which
    // must not re-enter the graveyard mutex while we hold the guard. An empty take + empty drop is
    // free, so the common (nothing-deferred) case needs no fast-path guard.
    let drained = std::mem::take(
        &mut *PYTHON_GRAVEYARD
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()),
    );
    // Perform every semantic teardown BEFORE any decref, so the whole drained object graph stays
    // rooted while arbitrary Python cleanup runs. A failure must never propagate out of this
    // finalization point — report it the way CPython reports a failing `__del__`, then continue.
    for (object, finalization) in &drained {
        if let Err(err) = finalization.run(py, object) {
            err.write_unraisable(py, Some(object.bind(py)));
        }
    }
    drop(drained);
}
