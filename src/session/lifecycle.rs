//! Session runtime ownership and active-query lifecycle.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use datafusion::logical_expr::LogicalPlan;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::query_cancel::QueryCancellation;

// ── adapt a datafusion async stream into a sync Arrow RecordBatchReader ─────
// Each next blocks on tokio for one batch. Reader Drop requests native cancellation;
// suspended Python generator close is deferred through DeferredPy to an attached safe point.

/// A tokio runtime whose `Drop` never panics. The default `Runtime::drop` BLOCKS to join its
/// worker threads, which panics ("cannot drop a runtime in a context where blocking is not
/// allowed") if it runs inside a runtime context. chowder's per-Engine runtime is owned by the
/// `ChowderSession` pyclass, which Python may finalize via GC *while another query is mid-`block_on`*
/// (a runtime context) — a GC triggered by an allocation in a `PyGenExec` scan attach, or by a
/// conveyor inference thread holding the GIL. `shutdown_background()` reaps the threads WITHOUT
/// blocking, so the drop is safe from any context. (Reproduced reliably by the conveyor; latent on
/// the sync path too.) One instance of the native-held-Python-finalization hazard — the
/// non-blocking-drop tool. See src/python_bridge/finalization.rs.
pub(super) struct SafeRuntime(pub(super) Option<tokio::runtime::Runtime>);

impl SafeRuntime {
    pub(super) fn shared() -> PyResult<Arc<Self>> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|error| PyRuntimeError::new_err(format!("tokio runtime: {error}")))?;
        Ok(Arc::new(Self(Some(runtime))))
    }
}

impl std::ops::Deref for SafeRuntime {
    type Target = tokio::runtime::Runtime;
    fn deref(&self) -> &Self::Target {
        self.0
            .as_ref()
            .expect("runtime present until SafeRuntime is dropped")
    }
}

impl Drop for SafeRuntime {
    fn drop(&mut self) {
        if let Some(rt) = self.0.take() {
            rt.shutdown_background();
        }
    }
}

#[derive(Default)]
struct ActiveQueryState {
    closed: bool,
    entries: HashMap<u64, Weak<QueryCancellation>>,
}

#[derive(Default)]
pub(super) struct ActiveQueries {
    next_id: AtomicU64,
    state: Mutex<ActiveQueryState>,
}

const ENGINE_CLOSED_MESSAGE: &str = "this chowder Engine has been closed; create a new one";

impl ActiveQueries {
    pub(super) fn register(
        self: &Arc<Self>,
        cancellation: &Arc<QueryCancellation>,
    ) -> PyResult<ActiveQuery> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.closed {
            return Err(PyRuntimeError::new_err(ENGINE_CLOSED_MESSAGE));
        }
        state.entries.insert(id, Arc::downgrade(cancellation));
        Ok(ActiveQuery {
            id,
            owner: self.clone(),
        })
    }

    pub(super) fn cancel_all(&self) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Self::cancel_entries(&mut state.entries)
    }

    pub(super) fn close_all(&self) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.closed = true;
        Self::cancel_entries(&mut state.entries)
    }

    fn cancel_entries(entries: &mut HashMap<u64, Weak<QueryCancellation>>) -> usize {
        let mut cancelled = 0;
        entries.retain(|_, weak| {
            if let Some(query) = weak.upgrade() {
                query.cancel();
                cancelled += 1;
                true
            } else {
                false
            }
        });
        cancelled
    }
}

pub(super) struct ActiveQuery {
    id: u64,
    owner: Arc<ActiveQueries>,
}

/// One public query execution from Python preflight through native planning. The active guard is
/// created before Python resolves sources/credentials and transferred exactly once into `sql()`;
/// this keeps `Engine.interrupt()` authoritative across both phases without a parallel Python flag.
#[pyclass(name = "_QueryExecution", module = "chowder._native")]
pub(crate) struct QueryExecution {
    cancellation: Arc<QueryCancellation>,
    active: Mutex<Option<(ActiveQuery, Arc<crate::tabular_source::ExecutionSources>)>>,
}

/// A read-only query's plan-time relation. `Relation` keeps this handle and executes the same
/// logical plan on every consumption; composition registers the plan directly as a DataFusion
/// view. This is deliberately a plan, not SQL text: Python names may be rebound after planning,
/// but an already-created relation must not silently change or recursively bind to itself.
#[pyclass(name = "_QueryPlan", module = "chowder._native")]
pub(crate) struct QueryPlan {
    pub(super) logical_plan: LogicalPlan,
    pub(super) composable: bool,
    pub(super) display_schema: Vec<(String, String)>,
}

#[pymethods]
impl QueryPlan {
    /// Immutable SQL-facing schema metadata captured from the same bound plan that executes.
    #[getter]
    fn display_schema(&self) -> Vec<(String, String)> {
        self.display_schema.clone()
    }
}

impl QueryExecution {
    pub(super) fn new(
        active_queries: &Arc<ActiveQueries>,
        progress_enabled: bool,
        sources: Arc<crate::tabular_source::ExecutionSources>,
    ) -> PyResult<Self> {
        let cancellation = Arc::new(QueryCancellation::new(progress_enabled));
        let active = active_queries.register(&cancellation)?;
        Ok(Self {
            cancellation,
            active: Mutex::new(Some((active, sources))),
        })
    }

    pub(super) fn take(
        &self,
    ) -> PyResult<(
        Arc<QueryCancellation>,
        ActiveQuery,
        Arc<crate::tabular_source::ExecutionSources>,
    )> {
        let (active, sources) = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("query execution token was already consumed"))?;
        Ok((self.cancellation.clone(), active, sources))
    }

    /// Borrow preflight authority without consuming the guard later transferred to SQL.
    pub(super) fn cancellation(&self) -> Arc<QueryCancellation> {
        self.cancellation.clone()
    }

    pub(super) fn sources(&self) -> PyResult<Arc<crate::tabular_source::ExecutionSources>> {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|(_, sources)| sources.clone())
            .ok_or_else(|| PyRuntimeError::new_err("query execution token was already consumed"))
    }
}

#[pymethods]
impl QueryExecution {
    fn is_set(&self) -> bool {
        self.cancellation.is_cancelled()
    }

    #[getter]
    fn progress_id(&self) -> u64 {
        self.cancellation.execution_id()
    }

    fn udf_progress_snapshot(&self) -> crate::udf_progress::ProgressSnapshot {
        self.cancellation.progress().snapshot()
    }
}

impl Drop for QueryExecution {
    fn drop(&mut self) {
        if self
            .active
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
        {
            // Preflight ended without handing ownership to `sql()` (error, cancellation, or
            // abandoned Python object). Wake cooperative work before unregistering the execution.
            self.cancellation.cancel();
        }
    }
}

#[cfg(test)]
mod source_ownership_tests {
    use super::*;

    #[test]
    fn consumed_progress_token_does_not_retain_source_scope() {
        let queries = Arc::new(ActiveQueries::default());
        let sources = Arc::new(crate::tabular_source::ExecutionSources::new(Arc::new(
            datafusion::execution::runtime_env::RuntimeEnv::default(),
        )));
        let weak = Arc::downgrade(&sources);
        let token = QueryExecution::new(&queries, false, sources).unwrap();
        let (_, guard, transferred) = token.take().unwrap();
        assert!(weak.upgrade().is_some());
        drop(transferred);
        assert!(weak.upgrade().is_none());
        assert!(
            !token.is_set(),
            "the token remains usable for cancellation/progress"
        );
        drop(guard);
    }
}

impl Drop for ActiveQuery {
    fn drop(&mut self) {
        self.owner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entries
            .remove(&self.id);
    }
}
