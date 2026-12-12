//! Physical execution, scan hints, termination, and source-progress integration.

use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{exec_datafusion_err, Result};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::PyRecordBatch;
use tokio_util::sync::CancellationToken;

use super::cancellation::{with_python_query_cancel, PythonQueryCancel};
use super::finalization::DeferredPy;
use super::pushdown::{pushdown_filters_to_py, PushdownFilter};
use crate::query_cancel::ExecutionResource;
use crate::{query_cancel, source_progress};

/// A suspended iterator belongs to the query, even while DataFusion still
/// owns its stream. A poll temporarily takes it out, never holding the lock
/// across Python. Retirement closes admission without waiting for blocked I/O.
#[derive(Default)]
struct SourceIterator {
    idle: Mutex<Option<DeferredPy>>,
    retired: CancellationToken,
}

impl SourceIterator {
    fn park(&self, py: Python<'_>, mut iterator: DeferredPy) {
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        if !self.retired.is_cancelled() {
            *idle = Some(iterator);
            return;
        }
        // The consumer may already have flushed deferred references. This
        // poll just returned, so it is safe to close on the attached worker.
        drop(idle);
        if let Err(err) = iterator.finalize(py) {
            err.write_unraisable(py, None);
        }
    }
}

impl ExecutionResource for SourceIterator {
    fn stop(&self) {
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        // Dropping DeferredPy only enqueues it for the attached drain exit.
        drop(idle.take());
        self.retired.cancel();
    }

    fn retired(&self) -> CancellationToken {
        self.retired.clone()
    }
}

impl Drop for SourceIterator {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The per-scan hints handed to a producer factory as ONE object — so a NEW hint is a new field
/// here, never a change to the factory's arity. A producer that ignores a hint is untouched when the
/// next one lands (the old widening positional `(columns, limit, budget, filters)` tuple made every
/// hand-built factory ripple; this is the fix). Built in [`PyGenExec::execute`]; the factory reads
/// `hints.columns` / `.limit` / `.budget` / `.filters` / `.progress`. Frozen (immutable, built once
/// per scan).
#[pyclass(name = "ScanHints", module = "chowder._native", frozen)]
pub(crate) struct ScanHints {
    #[pyo3(get)]
    partition: usize,
    #[pyo3(get)]
    partition_count: usize,
    /// The projected column names (mechanism #2), or `None` for all columns.
    #[pyo3(get)]
    columns: Option<Vec<String>>,
    /// The pushed-down LIMIT, or `None`.
    #[pyo3(get)]
    limit: Option<usize>,
    /// The dynamic parse budget the AI-filter rule wires under a WHERE-blocked LIMIT, or `None`.
    #[pyo3(get)]
    budget: Option<Py<PyAny>>,
    /// The pushed structural predicates as `list[(col, op_str, literal)]`, or `None`.
    #[pyo3(get)]
    filters: Option<Py<PyAny>>,
    /// One-time binding for a phase-publishing source, or `None`. A producer binds the exact phase
    /// ID returned by `start_phase`; it never reports row or batch progress through this object.
    #[pyo3(get)]
    progress: Option<Py<PyScanProgress>>,
}

#[pymethods]
impl ScanHints {
    /// Python-constructible (all fields default `None`) so a test can hand a producer factory a
    /// hints object directly, without the engine. The engine builds it in [`PyGenExec::execute`].
    #[new]
    #[pyo3(signature = (columns=None, limit=None, budget=None, filters=None))]
    fn new(
        columns: Option<Vec<String>>,
        limit: Option<usize>,
        budget: Option<Py<PyAny>>,
        filters: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            partition: 0,
            partition_count: 1,
            columns,
            limit,
            budget,
            filters,
            progress: None,
        }
    }
}

/// Execution-local termination state for one Python-backed physical scan.
///
/// The producer receives the pushed limit so it can bound expensive work, but only this executor
/// owns the DataFusion fetch boundary. Keeping the latch here avoids rebuilding SQL termination
/// semantics independently in every producer and adds no Python callback to the batch hot path.
#[derive(Debug)]
pub(crate) struct PyGenProgressRun {
    expected_phase_id: Arc<str>,
    phase_id: OnceLock<String>,
    limit: usize,
    activated: AtomicBool,
    limit_reached: AtomicBool,
}

impl PyGenProgressRun {
    pub(crate) fn new(phase_id: Arc<str>, limit: usize) -> Arc<Self> {
        Arc::new(Self {
            expected_phase_id: phase_id,
            phase_id: OnceLock::new(),
            limit,
            activated: AtomicBool::new(false),
            limit_reached: AtomicBool::new(false),
        })
    }

    pub(crate) fn reset(&self) -> Arc<Self> {
        Self::new(self.expected_phase_id.clone(), self.limit)
    }

    pub(crate) fn activate(&self) {
        self.activated.store(true, AtomicOrdering::Relaxed);
    }

    pub(crate) fn observe_emitted(&self, emitted: usize) {
        if emitted >= self.limit {
            self.limit_reached.store(true, AtomicOrdering::Relaxed);
        }
    }

    pub(crate) fn bind_phase(&self, phase_id: &str) -> PyResult<()> {
        let is_expected = phase_id == self.expected_phase_id.as_ref()
            || phase_id
                .strip_prefix(self.expected_phase_id.as_ref())
                .is_some_and(|suffix| {
                    suffix
                        .strip_prefix('.')
                        .is_some_and(|number| number.parse::<usize>().is_ok_and(|n| n > 1))
                });
        if !is_expected {
            return Err(PyValueError::new_err(format!(
                "scan progress phase {phase_id:?} does not match expected base {:?}",
                self.expected_phase_id
            )));
        }
        match self.phase_id.set(phase_id.to_string()) {
            Ok(()) => {}
            Err(_)
                if self
                    .phase_id
                    .get()
                    .is_some_and(|existing| existing == phase_id) => {}
            Err(_) => {
                let existing = self.phase_id.get().map_or("<unknown>", String::as_str);
                return Err(PyValueError::new_err(format!(
                    "scan progress is already bound to phase {existing:?}, not {phase_id:?}"
                )));
            }
        }
        Ok(())
    }
}

impl source_progress::SourceProgressRun for PyGenProgressRun {
    fn key(&self) -> Option<String> {
        self.phase_id.get().map(|phase_id| {
            format!(
                "{}{phase_id}",
                source_progress::PHASE_TERMINATION_KEY_PREFIX
            )
        })
    }

    fn counts(&self) -> (u64, u64, u64, u64, u64) {
        (
            u64::from(self.activated.load(AtomicOrdering::Relaxed)),
            0,
            0,
            0,
            u64::from(self.limit_reached.load(AtomicOrdering::Relaxed)),
        )
    }
}

/// One-time Python binding from a producer's uniquified reporter phase to its exact physical run.
/// This is carried in [`ScanHints`] and called once when the source phase starts; row/batch progress
/// remains entirely off this bridge.
#[pyclass(name = "ScanProgress", module = "chowder._native")]
pub(crate) struct PyScanProgress {
    run: Arc<PyGenProgressRun>,
}

#[pymethods]
impl PyScanProgress {
    fn bind_phase(&self, phase_id: &str) -> PyResult<()> {
        self.run.bind_phase(phase_id)
    }
}

#[derive(Clone)]
pub(crate) struct PyGenExec {
    schema: SchemaRef,
    factory: Arc<DeferredPy>,
    max_partitions: usize,
    col_names: Option<Vec<String>>,
    limit: Option<usize>,
    /// Pushed structural predicates on cheap metadata columns (`col <cmp> literal`), forwarded to the
    /// producer through ScanHints so it can skip rows it can prove fail them. Best-effort — the
    /// `FilterExec` DataFusion keeps above (these are `Inexact`) re-checks. Empty ⟹ nothing pushed.
    filters: Arc<Vec<PushdownFilter>>,
    /// Dynamic (growable) parse budget installed by `AiFilterRule` when a `WHERE`
    /// blocks the LIMIT pushdown; forwarded to the Python factory, which paces the
    /// parse on it (page-grain flow control). `None` for every other plan shape.
    budget: Option<Arc<DeferredPy>>,
    /// Present only for a phase-publishing source under a pushed fetch. The state is shared by
    /// optimizer clones of this physical node and replaced by [`Self::reset_state`].
    progress: Option<source_progress::RegisteredSourceProgress<PyGenProgressRun>>,
    /// The remote GPU stage this scan runs on, if any (see `crate::flight::stages`).
    gpu_stage: Option<crate::flight::stages::SourceStage>,
    /// Whether this scan has work for its stage, from cache lookup hints (`None`: always).
    stage_probe: Option<crate::flight::stages::StageProbe>,
    props: Arc<PlanProperties>,
}

impl PyGenExec {
    pub(super) fn new(
        schema: SchemaRef,
        factory: Arc<DeferredPy>,
        max_partitions: usize,
        col_names: Option<Vec<String>>,
        limit: Option<usize>,
        filters: Arc<Vec<PushdownFilter>>,
        progress: Option<source_progress::RegisteredSourceProgress<PyGenProgressRun>>,
    ) -> Self {
        let props = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            schema,
            factory,
            max_partitions,
            col_names,
            limit,
            filters,
            budget: None,
            progress,
            gpu_stage: None,
            stage_probe: None,
            props,
        }
    }

    pub(crate) fn partitioned(&self, target: usize) -> Option<Self> {
        let count = target.min(self.max_partitions);
        if count <= 1 || self.limit.is_some() {
            return None;
        }
        let props = self
            .props
            .as_ref()
            .clone()
            .with_partitioning(Partitioning::UnknownPartitioning(count));
        Some(Self {
            props: Arc::new(props),
            ..self.clone()
        })
    }

    /// This scan, running on the remote GPU stage `stage` (or none), with its cache probe.
    pub(crate) fn with_gpu_stage(
        mut self,
        stage: Option<crate::flight::stages::SourceStage>,
        probe: Option<crate::flight::stages::StageProbe>,
    ) -> Self {
        self.gpu_stage = stage;
        self.stage_probe = probe.filter(|_| stage.is_some());
        self
    }

    /// Whether this scan has work for its GPU stage, from cache lookup hints; `None`: always.
    pub(crate) fn stage_probe(&self) -> Option<&crate::flight::stages::StageProbe> {
        self.stage_probe.as_ref()
    }

    /// The remote GPU stage this scan runs on, if any.
    pub(crate) fn gpu_stage(&self) -> Option<crate::flight::stages::SourceStage> {
        self.gpu_stage
    }

    /// A clone of this scan with the dynamic budget installed (the rule rebuilds the
    /// plan subtree with this node).
    pub(crate) fn with_budget(&self, budget: Arc<DeferredPy>) -> Self {
        Self {
            budget: Some(budget),
            ..self.clone()
        }
    }

    /// Whether a dynamic parse budget is already installed. `AiFilterRule` checks this
    /// so a nested AI filter doesn't overwrite the budget an inner one already wired to
    /// the same scan (which would orphan the inner grantor).
    pub(crate) fn has_budget(&self) -> bool {
        self.budget.is_some()
    }
}

impl fmt::Debug for PyGenExec {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "PyGenExec")
    }
}

impl DisplayAs for PyGenExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        // Surface the pushed structural predicates so `EXPLAIN` proves pushdown happened (a stable,
        // chowder-owned marker for tests — a bare `PyGenExec` means nothing was pushed).
        let partitions = self.props.partitioning.partition_count();
        write!(f, "PyGenExec")?;
        if partitions > 1 {
            write!(f, ": partitions={partitions}")?;
        }
        if !self.filters.is_empty() {
            let preds: Vec<String> = self
                .filters
                .iter()
                .map(|(name, op, sv)| format!("{name}{op}{sv}"))
                .collect();
            write!(f, ": pushdown=[{}]", preds.join(", "))?;
        }
        Ok(())
    }
}

impl ExecutionPlan for PyGenExec {
    fn name(&self) -> &str {
        "PyGenExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        let mut reset = Arc::unwrap_or_clone(self);
        reset.progress = reset
            .progress
            .as_ref()
            .map(|progress| progress.with_run(progress.reset()));
        Ok(Arc::new(reset))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema.clone();
        let factory = self.factory.clone();
        let col_names = self.col_names.clone();
        let limit = self.limit;
        let budget = self.budget.clone();
        let filters = self.filters.clone();
        let progress = self.progress.clone();
        if let Some(progress) = &progress {
            progress.activate();
        }
        // The query token travels through DataFusion's TaskContext, not thread-local inheritance:
        // RepartitionExec is allowed to create and poll this scan on a spawned tokio worker. The
        // explicit context extension therefore remains correct across every scheduler boundary.
        let cancellation = ctx
            .session_config()
            .get_extension::<query_cancel::QueryCancellation>();

        // Pass one ScanHints object carrying projection, LIMIT, dynamic budget, structural
        // filters and optional progress binding. Producers may bound their work; the
        // executor still enforces LIMIT and FilterExec rechecks inexact predicates.
        let source = Arc::new(SourceIterator::default());
        if let Some(query) = &cancellation {
            query.register_resource(source.clone());
        }
        let python_cancel: Option<PythonQueryCancel> = Python::attach(|py| -> PyResult<_> {
            if source.retired.is_cancelled() {
                return Ok(None);
            }
            let python_cancel = cancellation
                .as_ref()
                .map(|cancellation| PythonQueryCancel::new(py, cancellation.clone()))
                .transpose()?;
            let hints = Py::new(
                py,
                ScanHints {
                    partition,
                    partition_count: self.props.partitioning.partition_count(),
                    columns: col_names,
                    limit,
                    budget: budget.as_ref().map(|h| h.clone_ref(py)),
                    filters: if filters.is_empty() {
                        None
                    } else {
                        Some(pushdown_filters_to_py(py, &filters)?)
                    },
                    progress: progress
                        .as_ref()
                        .map(|run| {
                            Py::new(
                                py,
                                PyScanProgress {
                                    run: run.run().clone(),
                                },
                            )
                        })
                        .transpose()?,
                },
            )?;
            let gen = with_python_query_cancel(py, python_cancel.as_ref(), || {
                factory.bind(py).call1((hints,))
            })?;
            source.park(py, DeferredPy::close_if_present(gen.unbind()));
            Ok(python_cancel)
        })
        .map_err(|e| {
            Python::attach(|py| {
                if let Some(cause) = query_cancel::PythonCancellation::from_pyerr(py, &e) {
                    exec_datafusion_err!("{}", cause.marker())
                } else {
                    exec_datafusion_err!("chowder native factory failed: {e}")
                }
            })
        })?;

        let stream = futures::stream::unfold(
            (source, 0usize, python_cancel),
            move |(source, emitted, python_cancel)| {
                let progress = progress.clone();
                async move {
                    if let Some(l) = limit {
                        if emitted >= l {
                            return None;
                        }
                    }
                    let result: Option<Result<RecordBatch>> = Python::attach(|py| {
                        let gen = source
                            .idle
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()?;
                        let g = gen.bind(py);
                        let result =
                            match with_python_query_cancel(py, python_cancel.as_ref(), || {
                                g.call_method0("__next__")
                            }) {
                                // `extract` does an Arrow C-Data import that can PANIC (not
                                // Err) on an under-aligned buffer; this poll runs inside the
                                // C-stream FFI callback (not unwind-guarded), so an escaping
                                // panic would abort the interpreter — contain it as an error.
                                Ok(obj) => {
                                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                        || obj.extract::<PyRecordBatch>(),
                                    )) {
                                        Ok(Ok(rb)) => Some(Ok(rb.into_inner())),
                                        Ok(Err(e)) => {
                                            Some(Err(exec_datafusion_err!("batch convert: {e}")))
                                        }
                                        Err(_) => Some(Err(exec_datafusion_err!(
                                            "batch convert panicked (misaligned Arrow buffer?)"
                                        ))),
                                    }
                                }
                                Err(e) => {
                                    if e.is_instance_of::<PyStopIteration>(py) {
                                        None
                                    } else if let Some(cause) =
                                        query_cancel::PythonCancellation::from_pyerr(py, &e)
                                    {
                                        Some(Err(exec_datafusion_err!("{}", cause.marker())))
                                    } else if let Some(remote) =
                                        crate::session::remote_status_of(py, &e)
                                    {
                                        // A remote refusal raised through a Python source stays one
                                        // structured error rather than the generator's text.
                                        Some(Err(datafusion::error::DataFusionError::External(
                                            Box::new(remote),
                                        )))
                                    } else {
                                        Some(Err(exec_datafusion_err!("generator: {e}")))
                                    }
                                }
                            };
                        source.park(py, gen);
                        result
                    });
                    match result {
                        Some(Ok(batch)) => {
                            let n = batch.num_rows();
                            let next_emitted = emitted.saturating_add(n);
                            if let Some(progress) = &progress {
                                // Commit the execution fact before the boundary batch becomes visible.
                                // DrainProgress's final monitor tick can therefore never race a fast
                                // downstream LIMIT into an ambiguous query close.
                                progress.observe_emitted(next_emitted);
                            }
                            Some((Ok(batch), (source, next_emitted, python_cancel)))
                        }
                        Some(Err(e)) => {
                            source.stop();
                            Some((Err(e), (source, emitted, python_cancel)))
                        }
                        None => None,
                    }
                }
            },
        );

        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

/// Collect Python-backed source registries retained by the final optimized physical plan.
/// Optimizer rewrites may retain the same registry through multiple node clones, so
/// pointer-deduplicate it just as the MCAP collector does.
pub(crate) fn pygen_source_progress_registries(
    plan: &Arc<dyn ExecutionPlan>,
) -> Vec<Arc<source_progress::SourceProgressRegistry>> {
    fn visit(
        plan: &Arc<dyn ExecutionPlan>,
        seen: &mut HashSet<usize>,
        registries: &mut Vec<Arc<source_progress::SourceProgressRegistry>>,
    ) {
        if let Some(progress) = plan
            .downcast_ref::<PyGenExec>()
            .and_then(|exec| exec.progress.as_ref())
        {
            let registry = progress.registry();
            let identity = Arc::as_ptr(&registry) as usize;
            if seen.insert(identity) {
                registries.push(registry);
            }
        }
        for child in plan.children() {
            visit(child, seen, registries);
        }
    }

    let mut seen = HashSet::new();
    let mut registries = Vec::new();
    visit(plan, &mut seen, &mut registries);
    registries
}
