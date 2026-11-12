//! Query-cancellation propagation across native and Python source callbacks.

use std::sync::Arc;

use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use super::cancel;
use crate::query_cancel;

/// Per-scan Python view of the DataFusion TaskContext token. The token and imported bridge module
/// are allocated once, while the ContextVar bind/reset remains per poll because DataFusion may
/// move successive polls across worker threads.
pub(crate) struct PythonQueryCancel {
    cancellation: Arc<query_cancel::QueryCancellation>,
    token: Py<query_cancel::QueryCancelToken>,
    module: Py<PyModule>,
}

impl PythonQueryCancel {
    pub(crate) fn new(
        py: Python<'_>,
        cancellation: Arc<query_cancel::QueryCancellation>,
    ) -> PyResult<Self> {
        Ok(Self {
            token: Py::new(
                py,
                query_cancel::QueryCancelToken::new(cancellation.clone()),
            )?,
            module: py.import(cancel::MODULE)?.unbind(),
            cancellation,
        })
    }
}

/// Bind one scan's native token into the `chowder._cancel` ContextVar for exactly one producer
/// poll. Source helpers and context-propagating worker pools call `is_cancelled()` and observe the
/// same authority without a parallel Python flag.
pub(crate) fn with_python_query_cancel<T>(
    py: Python<'_>,
    scope: Option<&PythonQueryCancel>,
    f: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    let Some(scope) = scope else {
        return f();
    };
    query_cancel::with_current(&scope.cancellation, || {
        let cancel = scope.module.bind(py);
        with_python_cancel_token(cancel, scope.token.bind(py).as_any(), || {
            let result = f();
            if let Err(error) = &result {
                if let Some(cause) = query_cancel::PythonCancellation::from_pyerr(py, error) {
                    scope.cancellation.cancel_with(cause);
                }
            }
            result
        })
    })
}

/// The shared attached bind/reset boundary. Native Flight source tokens use the
/// same ContextVar discipline as query producers, without a watcher or new flag.
pub(crate) fn with_python_cancel_token<T>(
    module: &Bound<'_, PyModule>,
    token: &Bound<'_, PyAny>,
    work: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    let reset = module.call_method1(cancel::BIND_CANCEL_TOKEN, (token,))?;
    let result = work();
    let restored = module.call_method1(cancel::RESET_CANCEL_TOKEN, (reset,));
    match (result, restored) {
        (Err(error), _) => Err(error),
        (Ok(value), Ok(_)) => Ok(value),
        (Ok(_), Err(error)) => Err(error),
    }
}

/// Invoke one source's optional metadata-only row-count probe under the current query token. Local
/// and remote source providers share this bridge so ContextVar propagation, cancellation handling,
/// and fail-safe fallback semantics cannot drift.
pub(crate) fn invoke_count_probe(probe: &Py<PyAny>, diagnostic: &str) -> Option<usize> {
    invoke_probe(probe, diagnostic, "falling back to a full scan", |value| {
        value.extract::<Option<usize>>().ok().flatten()
    })
}

/// Invoke one source scan's cache probe for its GPU stage (`crate::flight::stages::StageProbe`)
/// under the current query token: whether the scan needs the stage. A probe that fails, or is
/// cancelled, answers yes.
pub(crate) fn invoke_stage_probe(probe: &Py<PyAny>) -> bool {
    invoke_probe(
        probe,
        "document cache probe",
        "reserving the scan's GPU stage",
        |value| value.extract::<bool>().ok(),
    )
    .unwrap_or(true)
}

/// Call `probe` with no arguments under the current query token and read its answer with
/// `extract`; `None` when the probe raised, was cancelled or answered nothing (`fallback` names
/// what the caller then does, for the diagnostic).
fn invoke_probe<T>(
    probe: &Py<PyAny>,
    diagnostic: &str,
    fallback: &str,
    extract: impl FnOnce(&Bound<'_, PyAny>) -> Option<T>,
) -> Option<T> {
    let cancellation = query_cancel::current();
    // The optimizer may visit the same source more than once before control returns to the outer
    // interruptible planning loop. Once an earlier probe has cancelled this query, never enter
    // Python probe work again; the outer boundary will restore the recorded exception.
    if cancellation
        .as_ref()
        .is_some_and(|token| token.is_cancelled())
    {
        return None;
    }
    Python::attach(|py| -> Option<T> {
        // Python's ordinary exception boundary catches `Exception`, not control-flow
        // `BaseException`s such as SystemExit. A custom signal handler can raise one while this
        // Python probe owns the main thread; publish it to the query token so the outer native
        // boundary restores the exact exception instead of treating it as a probe miss.
        let publish_control_flow = |error: &PyErr| {
            if error.is_instance_of::<PyException>(py) {
                return false;
            }
            if let Some(cancellation) = cancellation.as_ref() {
                cancellation.cancel_with_pyerr(py, error);
                true
            } else {
                false
            }
        };
        let scope = match cancellation
            .as_ref()
            .map(|cancellation| PythonQueryCancel::new(py, cancellation.clone()))
            .transpose()
        {
            Ok(scope) => scope,
            Err(error) => {
                if publish_control_flow(&error) {
                    return None;
                }
                // LOG it first: a token that always fails to build would otherwise silently
                // reintroduce the full-corpus read this probe exists to prevent.
                eprintln!(
                    "chowder: {diagnostic} could not bind its cancellation token; \
                     {fallback}: {error}"
                );
                return None;
            }
        };
        let value = match with_python_query_cancel(py, scope.as_ref(), || probe.bind(py).call0()) {
            Ok(value) => value,
            Err(error) => {
                if publish_control_flow(&error) {
                    return None;
                }
                // A user cancellation raised by the probe's own checkpoints is the normal
                // interrupt path, not a probe failure: stay quiet — the planner's next poll
                // cancels the plan before the fallback scan can start.
                if query_cancel::PythonCancellation::from_pyerr(py, &error).is_none()
                    && !cancellation
                        .as_ref()
                        .map(|token| token.is_cancelled())
                        .unwrap_or(false)
                {
                    eprintln!("chowder: {diagnostic} failed; {fallback}: {error}");
                }
                return None;
            }
        };
        extract(&value)
    })
}
