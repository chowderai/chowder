//! Interruptible query planning and physical-execution construction.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::Result as DFResult;
use datafusion::execution::context::SessionContext;
use datafusion::execution::session_state::SessionState;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, LogicalPlan, ScalarUDF};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::DataFrame;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::query_cancel::QueryCancellation;

use super::ai_udf::is_ai_udf;
use super::error::{map_query_error, SqlErrorPhase};
use super::lifecycle::{ActiveQueries, ActiveQuery, QueryExecution, SafeRuntime};
use super::stream::{BlockingStreamReader, PhysicalStreamState, QueryStream, QueryStreamState};

type PlannedPhysicalQuery = (
    Arc<dyn ExecutionPlan>,
    Arc<TaskContext>,
    bool,
    bool,
    crate::source_progress::QuerySourceProgress,
);

/// The task context keeps the query token during streaming. Drop discovery metadata
/// as soon as planning ends, including early returns on errors and cancellation.
pub(super) struct PlanningGuard<'py> {
    py: Python<'py>,
    _active: ActiveQuery,
    query: Arc<QueryCancellation>,
}

impl<'py> PlanningGuard<'py> {
    pub(super) fn new(
        py: Python<'py>,
        active: ActiveQuery,
        query: &Arc<QueryCancellation>,
    ) -> Self {
        Self {
            py,
            _active: active,
            query: query.clone(),
        }
    }
}

impl Drop for PlanningGuard<'_> {
    fn drop(&mut self) {
        if let Some(snapshot) = self.query.discovery.take() {
            self.py.detach(move || drop(snapshot));
        }
    }
}

enum Interruptible<T> {
    Ready(T),
    Cancelled,
    CheckSignals,
}

pub(super) fn require_sync_runtime_boundary(operation: &str) -> PyResult<()> {
    if tokio::runtime::Handle::try_current().is_ok() {
        return Err(PyRuntimeError::new_err(format!(
            "cannot {operation} from inside a Tokio runtime worker; call Chowder outside a Python \
             callback invoked by an active query"
        )));
    }
    Ok(())
}

struct UnparkThread(std::thread::Thread);

impl Wake for UnparkThread {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Polls `future` on this thread until it completes or `timeout` passes. A Tokio timer would
/// not do: its driver runs on the runtime's workers, and native query work can keep all of them
/// busy for the whole query.
fn poll_for<F: Future + Unpin>(
    rt: &SafeRuntime,
    future: &mut F,
    timeout: Duration,
) -> Option<F::Output> {
    let _runtime = rt.enter();
    let waker = Waker::from(Arc::new(UnparkThread(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let deadline = Instant::now() + timeout;
    loop {
        if let Poll::Ready(output) = Pin::new(&mut *future).poll(&mut cx) {
            return Some(output);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return None;
        }
        std::thread::park_timeout(left);
    }
}

pub(super) fn block_on_interruptible<F, T>(
    py: Python<'_>,
    rt: &SafeRuntime,
    cancellation: &Arc<QueryCancellation>,
    future: F,
) -> PyResult<Option<T>>
where
    F: Future<Output = T> + Send,
    T: Send,
{
    let mut future = Box::pin(future);
    loop {
        let outcome = py.detach(|| {
            crate::query_cancel::with_current(cancellation, || {
                let mut step = Box::pin(async {
                    tokio::select! {
                        result = &mut future => Interruptible::Ready(result),
                        _ = cancellation.cancelled() => Interruptible::Cancelled,
                    }
                });
                poll_for(rt, &mut step, crate::query_cancel::POLL_INTERVAL)
                    .unwrap_or(Interruptible::CheckSignals)
            })
        });
        match outcome {
            Interruptible::Ready(result) => {
                // A cooperative source may observe the inherited token and finish its current
                // poll at the same instant as the select's cancellation arm becomes ready. The
                // user's cancellation wins that race; otherwise an interrupted empty/final batch
                // could be reported as ordinary successful EOF.
                return Ok((!cancellation.is_cancelled()).then_some(result));
            }
            Interruptible::Cancelled => return Ok(None),
            Interruptible::CheckSignals => {
                if let Err(error) = py.check_signals() {
                    cancellation.cancel_with_pyerr(py, &error);
                    // A driver failure may have won while Python checked its
                    // signal. Preserve the authority's first cause in that race.
                    return Err(py.detach(|| rt.block_on(cancellation.published_pyerr())));
                }
            }
        }
    }
}

/// Stamp one execution's cancellation token and start time into an independent query state.
/// Physical execution and plan inspection both use this helper so the plan they build cannot drift
/// in cancellation visibility or time-dependent expression semantics.
pub(crate) fn prepare_query_state(
    mut query_state: SessionState,
    cancellation: &Arc<QueryCancellation>,
) -> SessionState {
    let mut query_config = query_state.config().clone();
    crate::query_cancel::install_in_config(query_config.options_mut(), cancellation.clone());
    let query_config = query_config.with_extension(cancellation.clone());
    *query_state.config_mut() = query_config;
    query_state.mark_start_execution();
    query_state
}

/// Keep the logical plan's nullable fields when physical optimization proves this
/// execution returns a non-null value. A later execution may no longer have that proof.
fn relation_output_schema(physical: SchemaRef, logical: &Schema) -> SchemaRef {
    if physical.fields().len() != logical.fields().len() {
        return physical;
    }

    let mut widened = None;
    for (index, (output, declared)) in physical.fields().iter().zip(logical.fields()).enumerate() {
        if declared.is_nullable()
            && !output.is_nullable()
            && declared.name() == output.name()
            && declared.data_type() == output.data_type()
        {
            let fields = widened.get_or_insert_with(|| physical.fields().to_vec());
            fields[index] = Arc::new(output.as_ref().clone().with_nullable(true));
        }
    }
    match widened {
        Some(fields) => Arc::new(Schema::new_with_metadata(
            fields,
            physical.metadata().clone(),
        )),
        None => physical,
    }
}

/// Build and format the physical plan shared by SQL diagnostics and `Relation.explain()`.
pub(super) async fn build_physical_plan_string(
    query_state: SessionState,
    logical_plan: LogicalPlan,
    cancellation: &Arc<QueryCancellation>,
) -> DFResult<String> {
    let query_state = prepare_query_state(query_state, cancellation);
    let dataframe = DataFrame::new(query_state, logical_plan);
    let plan = dataframe.create_physical_plan().await?;
    Ok(format!(
        "{}",
        datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
    ))
}
/// Split `batches` into up to `n` balanced row-partitions (zero-copy `slice`s) for a `MemTable`, so
/// its scan runs N-way regardless of how the source happened to be batched (one big batch → N slices).
///
/// `min_rows` is the SMALLEST a partition may be: the actual count is capped so each holds ≥ `min_rows`
/// rows (`min_rows == 0` disables the cap). This avoids over-splitting small/medium frames, where the
/// exchange + repartition overhead and sub-`batch_size` fragmentation would cost more than the
/// parallelism is worth — a frame below `min_rows` stays a SINGLE partition (no repartition shuffle,
/// no fragmentation, and the `partition_count() > 1` guards skip `OrderedCoalesceExec`), exactly the
/// behavior an in-memory frame had before it became a MemTable. `n <= 1` or no rows → one partition.
///
/// INVARIANT: the partitions are CONTIGUOUS, non-overlapping row-ranges IN INPUT ORDER (partition 0
/// = the first partition's row quota, etc.). `MemTableOrderRule` / `OrderedCoalesceExec` rely on this to
/// reassemble input row order by draining partitions in order — so do NOT change this to interleave
/// or round-robin rows without revisiting that rule (it would silently scramble a plain scan's order).
pub(super) fn split_balanced(
    batches: Vec<RecordBatch>,
    n: usize,
    min_rows: usize,
) -> Vec<Vec<RecordBatch>> {
    let total: usize = batches.iter().map(|b| b.num_rows()).sum();
    if n <= 1 || total == 0 {
        return vec![batches];
    }
    // Cap the partition count so each holds ≥ `min_rows` (≥ 1 partition); `min_rows == 0` = no cap
    // (`checked_div` returns `None`, so only the requested count and available rows cap it).
    let n = match total.checked_div(min_rows) {
        Some(capacity) => capacity.clamp(1, n),
        None => n.min(total),
    };
    if n == 1 {
        return vec![batches];
    }
    let per = total / n;
    let extra = total % n;
    let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); n];
    let mut part = 0;
    let mut remaining = per + usize::from(part < extra);
    for batch in &batches {
        let mut off = 0usize;
        while off < batch.num_rows() {
            let take = remaining.min(batch.num_rows() - off);
            parts[part].push(batch.slice(off, take));
            off += take;
            remaining -= take;
            if remaining == 0 {
                part += 1;
                remaining = per + usize::from(part < extra);
            }
        }
    }
    parts
}

#[cfg(test)]
mod partition_tests {
    use super::*;
    use datafusion::arrow::array::Int64Array;

    #[test]
    fn partitions_are_balanced_contiguous_and_respect_the_minimum() {
        for total in 1..32 {
            let input = RecordBatch::try_from_iter([(
                "row",
                Arc::new(Int64Array::from_iter_values(0..total as i64)) as _,
            )])
            .unwrap();
            // Deliberately cross input batch boundaries, including an empty batch.
            let batches = vec![
                input.slice(0, total / 2),
                input.slice(0, 0),
                input.slice(total / 2, total - total / 2),
            ];
            for requested in 0..40 {
                for minimum in [0, 1, 2, 3, 8, 64] {
                    let parts = split_balanced(batches.clone(), requested, minimum);
                    let sizes: Vec<usize> = parts
                        .iter()
                        .map(|part| part.iter().map(RecordBatch::num_rows).sum())
                        .collect();
                    assert!(parts.len() <= requested.max(1));
                    assert!(sizes.iter().all(|size| *size > 0));
                    assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
                    assert!(parts.len() == 1 || sizes.iter().all(|size| *size >= minimum));
                    let actual: Vec<i64> = parts
                        .iter()
                        .flatten()
                        .flat_map(|batch| {
                            batch
                                .column(0)
                                .as_any()
                                .downcast_ref::<Int64Array>()
                                .unwrap()
                                .values()
                                .iter()
                                .copied()
                        })
                        .collect();
                    assert_eq!(actual, (0..total as i64).collect::<Vec<_>>());
                }
            }
        }
    }

    #[test]
    fn empty_input_and_zero_requested_partitions_stay_single_partition() {
        for requested in [0, 1, 4] {
            for minimum in [0, 2] {
                let parts = split_balanced(vec![], requested, minimum);
                assert_eq!(parts.len(), 1);
                assert!(parts[0].is_empty());
            }
        }
    }
}
/// True if `func` is a COUNTED GIL-free UDF — one that bumps a [`UdfProgress`] call-site counter, so
/// the Python progress monitor should poll: the AI functions (`infer`/`embed`, via [`is_ai_udf`]) OR
/// the tokenizer functions (`tokenize`/`tokens`). Both are detected by TYPE (a concrete-impl downcast,
/// like [`is_ai_udf`]), not by function name — the counted-ness is an intrinsic property (each carries
/// an `Arc<UdfProgress>`), so a rename can't silently drop the bar and there are no name literals to
/// keep in sync across modules.
fn is_counted_udf(func: &ScalarUDF) -> bool {
    let inner = func.inner();
    is_ai_udf(func)
        || inner
            .downcast_ref::<crate::tokenize::TokenizeUdf>()
            .is_some()
        || inner.downcast_ref::<crate::tokenize::TokensUdf>().is_some()
}

/// True if `plan` calls any counted GIL-free UDF (`infer`/`embed`/`tokenize`/`tokens`) ANYWHERE.
/// Every position (WHERE/SELECT/ORDER BY/GROUP BY/HAVING/subquery) surfaces as a logical-plan
/// expression. DataFusion inlines registered logical views while building SQL scans, and
/// `apply_with_subqueries` enters expression-owned subquery plans, so one ordinary tree walk covers
/// both composed views and scalar/EXISTS/IN subqueries. This is a cheap short-circuiting walk of the
/// ALREADY-BUILT plan (no re-planning), used to gate the Python progress monitor: don't spawn its
/// poll thread when nothing counted runs.
fn logical_uses_counted_udf(plan: &LogicalPlan) -> bool {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};

    fn expr_has_counted(expr: &Expr) -> bool {
        expr.exists(|e| Ok(matches!(e, Expr::ScalarFunction(sf) if is_counted_udf(&sf.func))))
            .unwrap_or(false)
    }
    let mut used = false;
    plan.apply_with_subqueries(|node| {
        if node.expressions().iter().any(expr_has_counted) {
            used = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .expect("the counted-UDF visitor is infallible");
    used
}

#[pyclass(name = "ChowderSession", module = "chowder._native")]
pub(crate) struct ChowderSession {
    pub(super) ctx: SessionContext,
    pub(super) rt: Arc<SafeRuntime>,
    /// Every execution currently being planned or drained by this session. `interrupt()` flips
    /// the shared per-execution token; the blocking bridge observes it at a bounded interval and
    /// drops the same DataFusion stream that `QueryStream.close()` drops. Unconsumed result streams
    /// are deliberately registered only on their first poll, so interrupting one running query
    /// does not invalidate other lazy `Relation`s.
    pub(super) active_queries: Arc<ActiveQueries>,
    /// Fixed at Engine construction. Disabled sessions bypass progress-only plan walks,
    /// registries, counters, monitors, and Python source instrumentation.
    pub(super) progress_enabled: bool,
    /// Dedicated inference runtime for the bare-UDF sync→async bridge (see [`PyScalarUdf::invoke_rust`]).
    /// Owned here so it outlives the registered UDFs that hold its `Handle` (a `Handle` doesn't keep a
    /// runtime alive). Separate from `rt` so a UDF's blocking `recv` never starves the query runtime.
    pub(super) _infer_rt: Arc<SafeRuntime>,
    /// Local-AI executions whose native streams were dropped before EOF. Their task handles and
    /// runtime owners live here until a known-safe reclaim can await cancellation with the GIL
    /// detached; dropping the final native owner releases its Rust lease directly.
    pub(super) ai_retirements: Arc<crate::operators::AiTaskRetirements>,
    /// Session-scoped kNN index cache, shared with the graph and join extension planners:
    /// a re-run of the same neighbors()/clusterize() query over an immutable in-memory column reuses
    /// the built usearch index. Held here so its build counter is observable (`knn_index_builds`).
    pub(super) knn_cache: Arc<crate::knn::KnnIndexCache>,
    /// The resolved `target_partitions` (CHOWDER_TARGET_PARTITIONS or the core count) this session was
    /// built with — stored so `Engine.status()` reports the LIVE value instead of a hardcoded 1.
    pub(super) target_partitions: usize,
    /// The one remote contract authority, retained for non-blocking capability introspection.
    /// `None` is a local session; clones share the negotiated OnceLock with every operator/source.
    pub(super) remote_config: Option<crate::flight::RemoteConfig>,
}

impl ChowderSession {
    /// Complete the native half of abandoned-AI teardown before running Python finalizers.
    /// `JoinHandle::abort()` only requests cancellation; awaiting the retained handles proves Tokio
    /// has dropped every task future and its runtime clone. Waiting with the GIL detached prevents
    /// teardown from starving Python work elsewhere, then the graveyard flush runs attached.
    pub(super) fn reclaim_deferred_python(&self, py: Python<'_>) {
        // A Python-backed source can invoke arbitrary Python while DataFusion is polling it on this
        // runtime. If that callback attempts a nested Chowder drain, its `finally` still reaches
        // reclamation after the public re-entrancy guard rejects the nested query. Never call
        // `Runtime::block_on` from that worker: leave the deferred work for the outer drain's safe
        // exit or the next query head.
        if tokio::runtime::Handle::try_current().is_ok() {
            return;
        }
        py.detach(|| self.rt.block_on(self.ai_retirements.quiesce()));
        crate::flush_python_graveyard(py);
    }

    pub(super) fn take_execution<'py>(
        &self,
        py: Python<'py>,
        execution: Option<PyRef<'_, QueryExecution>>,
    ) -> PyResult<(Arc<QueryCancellation>, PlanningGuard<'py>)> {
        let (query, active) = match execution {
            Some(execution) => execution.take()?,
            None => {
                let cancellation = Arc::new(QueryCancellation::new(self.progress_enabled));
                let active = self.active_queries.register(&cancellation)?;
                (cancellation, active)
            }
        };
        let guard = PlanningGuard::new(py, active, &query);
        Ok((query, guard))
    }

    /// Build one dormant physical execution from an already-bound logical plan. Planning SQL and
    /// executing a reusable `QueryPlan` share this single path, so cancellation, optimizer rules,
    /// progress gates, source accounting, and LIMIT pushdown cannot drift between first use,
    /// reruns and explicit consumers. The returned reader starts DataFusion only on its first poll.
    pub(super) fn execute_logical_plan(
        &self,
        py: Python<'_>,
        query_state: SessionState,
        logical_plan: LogicalPlan,
        read_only: bool,
        cancellation: &Arc<QueryCancellation>,
    ) -> PyResult<(
        QueryStream,
        bool,
        bool,
        Py<crate::source_progress::QuerySourceProgress>,
    )> {
        let logical_schema = read_only.then(|| Arc::clone(logical_plan.schema()));
        let built = block_on_interruptible(py, &self.rt, cancellation, async {
            let query_state = prepare_query_state(query_state, cancellation);
            let df = DataFrame::new(query_state, logical_plan);
            let used_counted =
                cancellation.progress_enabled() && logical_uses_counted_udf(df.logical_plan());
            let task_ctx = df.task_ctx();
            let plan = df.create_physical_plan().await?;
            // Scans of saved plans may first bind their stores during physical planning.
            let task_ctx = Arc::new(cancellation.stores.bind_task(task_ctx));
            // Plain tokenizer UDFs see one RecordBatch at a time. The completed physical plan is
            // the authoritative boundary for an exact whole-query denominator; publish it before
            // any stream can activate the counters. Unknown/inexact inputs remain count-ups.
            if cancellation.progress_enabled() {
                crate::operators::token_progress::declare_exact_totals(
                    &plan,
                    &cancellation.progress(),
                );
            }
            let mut source_progress_registries = Vec::new();
            if cancellation.progress_enabled() {
                source_progress_registries = crate::mcap::source_progress_registries(&plan);
                source_progress_registries.extend(crate::pygen_source_progress_registries(&plan));
            }
            let source_progress =
                crate::source_progress::QuerySourceProgress::new(source_progress_registries);
            let used_native_source = !source_progress.is_empty();
            Ok((
                plan,
                task_ctx,
                used_counted,
                used_native_source,
                source_progress,
            ))
        })?;
        let built: DFResult<PlannedPhysicalQuery> =
            built.ok_or_else(|| cancellation.take_pyerr())?;
        let (plan, task_ctx, used_counted, used_native_source, source_progress) = built
            .map_err(|error| map_query_error(&error, cancellation, SqlErrorPhase::Planning))?;
        let schema = match logical_schema {
            Some(logical) => relation_output_schema(plan.schema(), logical.as_arrow()),
            None => plan.schema(),
        };
        let reader = BlockingStreamReader {
            state: PhysicalStreamState::NotStarted { plan, task_ctx },
            schema: schema.clone(),
            rt: self.rt.clone(),
            cancellation: cancellation.clone(),
            active_queries: self.active_queries.clone(),
            active: None,
            remote: self.remote_config.clone().map(Box::new),
        };
        Ok((
            QueryStream {
                state: Mutex::new(QueryStreamState::Ready(reader)),
                schema,
                cancellation: cancellation.clone(),
            },
            used_counted,
            used_native_source,
            Py::new(py, source_progress)?,
        ))
    }
}
