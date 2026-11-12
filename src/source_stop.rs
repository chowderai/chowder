//! Source-local stop scopes over the existing Tokio/query cancellation signals.
//! A child may stop without cancelling its parent. No registry or watcher is created.

use pyo3::prelude::*;
use tokio_util::sync::CancellationToken;

/// Resolve built-in tokens once at the control-plane boundary. Unknown/custom
/// Python Event-shaped tokens retain their explicit Python safe-point behavior.
pub(crate) fn native_signal(parent: &Bound<'_, PyAny>) -> Option<CancellationToken> {
    if let Ok(token) = parent.cast::<crate::query_cancel::QueryCancelToken>() {
        return Some(token.borrow().cancellation().stop_signal());
    }
    if let Ok(token) = parent.cast::<SourceStopToken>() {
        return Some(token.borrow().signal.clone());
    }
    if let Ok(token) = parent.cast::<crate::pipeline_rt::FlumeCancelToken>() {
        return Some(token.borrow().stop_signal());
    }
    None
}

/// A native local stop may coexist with a custom Python ancestor. Retain both:
/// local close wakes native work directly; custom callbacks keep their safe points.
pub(crate) fn foreign_check(parent: &Bound<'_, PyAny>) -> PyResult<Option<Py<PyAny>>> {
    if let Ok(token) = parent.cast::<SourceStopToken>() {
        return Ok(token
            .borrow()
            .foreign
            .as_ref()
            .map(|check| check.clone_ref(parent.py())));
    }
    if parent.is_none() || native_signal(parent).is_some() {
        Ok(None)
    } else {
        Ok(Some(parent.getattr("is_set")?.unbind()))
    }
}

pub(crate) fn current_signal(py: Python<'_>) -> PyResult<Option<CancellationToken>> {
    let parent = py
        .import(crate::python_bridge::cancel::MODULE)?
        .call_method0(crate::python_bridge::cancel::CURRENT_CANCEL_TOKEN)?;
    Ok(native_signal(&parent)
        .or_else(|| crate::query_cancel::current().map(|query| query.stop_signal())))
}

/// The query execution the current Python work belongs to, when it has one: the same
/// token [`current_signal`] resolves, so planning probes and scans of one query agree.
pub(crate) fn current_execution(
    py: Python<'_>,
) -> PyResult<Option<std::sync::Arc<crate::query_cancel::QueryCancellation>>> {
    let parent = py
        .import(crate::python_bridge::cancel::MODULE)?
        .call_method0(crate::python_bridge::cancel::CURRENT_CANCEL_TOKEN)?;
    Ok(execution_of(&parent).or_else(crate::query_cancel::current))
}

/// The execution a token belongs to: a query token's own, or the one a source stop scope was
/// derived from (a source's worker binds its scope, not the query token).
fn execution_of(
    parent: &Bound<'_, PyAny>,
) -> Option<std::sync::Arc<crate::query_cancel::QueryCancellation>> {
    if let Ok(token) = parent.cast::<crate::query_cancel::QueryCancelToken>() {
        return Some(token.borrow().cancellation());
    }
    parent
        .cast::<SourceStopToken>()
        .ok()?
        .borrow()
        .execution
        .as_ref()
        .and_then(std::sync::Weak::upgrade)
}

/// One attached boundary for native source work. Cancellation must not become
/// an unreadable-source marker or be hidden by an incidental I/O error.
pub(crate) fn detach_stoppable<T: Send>(
    py: Python<'_>,
    work: impl FnOnce(&CancellationToken) -> T + Send,
) -> PyResult<T> {
    let stop = current_signal(py)?.unwrap_or_default();
    if stop.is_cancelled() {
        return Err(crate::query_cancel::PythonCancellation::Programmatic.into_pyerr());
    }
    let result = py.detach(|| work(&stop));
    if stop.is_cancelled() {
        return Err(crate::query_cancel::PythonCancellation::Programmatic.into_pyerr());
    }
    Ok(result)
}

#[pyclass(name = "_SourceStopToken", frozen, module = "chowder._native")]
pub(crate) struct SourceStopToken {
    signal: CancellationToken,
    foreign: Option<Py<PyAny>>,
    /// The execution this scope was derived from, if any. Weak: a scope a worker retains must
    /// not keep its execution (and its lease group) alive.
    execution: Option<std::sync::Weak<crate::query_cancel::QueryCancellation>>,
}

impl SourceStopToken {
    pub(crate) fn from_signal(signal: CancellationToken) -> Self {
        Self {
            signal,
            foreign: None,
            execution: None,
        }
    }
}

#[pymethods]
impl SourceStopToken {
    #[new]
    #[pyo3(signature = (parent=None))]
    fn new(parent: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(Self {
            signal: parent
                .and_then(native_signal)
                .map_or_else(CancellationToken::new, |signal| signal.child_token()),
            foreign: parent.map(foreign_check).transpose()?.flatten(),
            execution: parent
                .and_then(execution_of)
                .as_ref()
                .map(std::sync::Arc::downgrade),
        })
    }

    fn set(&self) {
        self.signal.cancel();
    }

    fn is_set(&self, py: Python<'_>) -> PyResult<bool> {
        if self.signal.is_cancelled() {
            return Ok(true);
        }
        if let Some(check) = &self.foreign {
            if check.bind(py).call0()?.extract::<bool>()? {
                self.signal.cancel();
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    #[tokio::test]
    async fn query_and_child_stops_propagate_without_affecting_parent_or_siblings() {
        let query = Arc::new(crate::query_cancel::QueryCancellation::new(false));
        let consumer = query.stop_signal().child_token();
        let failed_sources = consumer.child_token();
        let reader = failed_sources.child_token();
        let independent = query.stop_signal().child_token();
        failed_sources.cancel();
        reader.cancelled().await;
        assert!(!consumer.is_cancelled());
        assert!(!query.is_cancelled());
        assert!(!independent.is_cancelled());
        query.fail("original transport failure".into());
        independent.cancelled().await;
        consumer.cancelled().await;
        assert!(query
            .execution_error()
            .to_string()
            .contains("original transport failure"));
        assert!(consumer.child_token().is_cancelled());
    }
}
