//! Continuous, bounded AI filtering with LIMIT-aware inference and parse pacing.
//!
//! Evaluate cheap conjuncts vectorially before dispatching survivors through the planned
//! AiCalls. Row tasks await every planned AI call before testing AI conjuncts,
//! running GIL-free on the engine's async runtime. Cascaded short-circuiting remains
//! proposed in `src/operators/ai_rules.rs`. Remote tasks use the negotiated
//! duplex row stream; local tasks use the selected model runtime.
//!
//! Admission is bounded by the window and remaining quota, including resolved
//! matches awaiting ordered emission. Dynamic RowBudget grants pace eligible upstream
//! parsing from observed selectivity; stream cancellation stops further source work.
//! See `src/row_budget.rs` and the stream-specific scheduling methods.
//!
//! Runtime teardown must remain non-blocking: SafeRuntime uses shutdown_background
//! because Python GC can release an engine on one of its runtime threads.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{ready, Context, Poll};

use datafusion::arrow::array::{ArrayRef, RecordBatch};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::stats::Precision;
use datafusion::common::{exec_datafusion_err, ColumnStatistics, Result as DFResult, Statistics};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream,
};
use futures::{Stream, StreamExt};
use tokio::runtime::Handle;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::ai::call::{AiCall, AiColumn};
use crate::ai::runtime::{build_runtimes, RustRuntime};

type Conjunct = Arc<dyn PhysicalExpr>;

/// One resolved AI verdict streamed from an async per-row evaluation back to the operator: the
/// row's `token` and its surviving row (including retained AI values for aliases).
/// `None` is a SQL non-match; evaluation/transport errors remain errors.
type Verdict = (u64, DFResult<Option<RecordBatch>>);

/// Initial dynamic parse grant, in pages. It must cover `EXPLODE_CHUNK_PAGES`
/// (`chowder/pdf/stages/decompose.py`, also 128) so the first paced claim is fully
/// funded without the anti-starvation timeout. `tests/test_rust_python_bridge.py`
/// checks this inequality.
pub(crate) const DYN_WARMUP_ROWS_DEFAULT: usize = 128;

/// Default the feed window to the runtime's local resident or negotiated remote
/// concurrency. An explicit tuning override is resolved once during stream setup.
pub(crate) fn effective_window(concurrency: usize) -> usize {
    crate::config::env_usize("CHOWDER_AI_CONVEYOR_WINDOW", concurrency)
}

fn default_filter_buffer_cap(window: usize) -> usize {
    window.max(1).saturating_mul(8)
}

fn configured_filter_buffer_cap(window: usize) -> usize {
    crate::config::env_usize(
        "CHOWDER_AI_FILTER_BUFFER",
        default_filter_buffer_cap(window),
    )
}

/// The plan for evaluating an AI predicate GIL-free in Rust, resolved by `AiFilterRule`: the
/// distinct AI calls to compute per row (`specs`, each carrying its own model pin), the predicate
/// rewritten so each call is a column-ref onto its envelope (`rewritten_ai`), and the per-row
/// scratch schema (input + envelopes). Handles EVERY predicate shape — the rewritten conjuncts carry
/// the comparisons / negation / `AND` that `PhysicalExpr` evaluates over the augmented row.
#[derive(Clone)]
pub(crate) struct RustFilterPlan {
    pub(crate) specs: Vec<AiColumn>,
    pub(crate) rewritten_ai: Vec<Conjunct>,
    pub(crate) augmented_schema: SchemaRef,
    /// Aliased predicates return their computed envelopes with each surviving row.
    pub(crate) retain_envelopes: bool,
    /// Durable result caching; alias identity is carried by the row, not this memo.
    pub(crate) memo: Arc<crate::ai::memo::InferMemo>,
    /// Fallback inference counters for direct execution outside a query context.
    pub(crate) progress: Arc<crate::udf_progress::UdfProgress>,
}

/// The filter's live Rust-transport state: one [`RustRuntime`] per spec (built from its pin) + the
/// plan. Built once per `execute()` from a [`RustFilterPlan`].
struct FilterRust {
    // `Arc<[…]>` (not `Vec`) so each `submit_row` takes
    // a refcount bump, not a deep clone of every `AiCall` (each `infer` carries a `Fields` + schema) or
    // of the rewritten conjuncts.
    runtimes: Arc<[Arc<RustRuntime>]>,
    calls: Arc<[AiCall]>,
    rewritten_ai: Arc<[Conjunct]>,
    augmented_schema: SchemaRef,
}

/// Materialize the live per-spec runtimes + the predicate recipe. For a `Local` target this pins
/// each model + holds its lease; for a `Remote` target it pins NOTHING (the server owns residency),
/// so it does no Python. Called lazily on the first poll so an unconsumed stream sets up nothing.
fn build_filter_rust(plan: &RustFilterPlan) -> DFResult<FilterRust> {
    Ok(FilterRust {
        runtimes: build_runtimes(&plan.specs, &plan.memo, &plan.progress, None)?.into(),
        calls: plan.specs.iter().map(|s| s.call.clone()).collect(),
        rewritten_ai: plan.rewritten_ai.clone().into(),
        augmented_schema: plan.augmented_schema.clone(),
    })
}

/// Future returned by first-poll filter initialization.
type FilterInit = futures::future::BoxFuture<'static, DFResult<(FilterRust, usize)>>;

/// First-poll initialization for both local and remote execution:
/// build the per-spec runtimes/leases (`rust`) and, if this operator is the parse-budget grantor, stamp
/// the warmup grant ONCE. Idempotent — a no-op once `rust` is set. Deferred off `execute` so an
/// unconsumed stream sets up nothing. The Local↔Remote pin difference lives inside `build_filter_rust`
/// (Local pins each model; Remote pins nothing — the server owns residency).
fn init_filter_stream(
    rust: &mut Option<FilterRust>,
    initializing: &mut Option<FilterInit>,
    plan: &RustFilterPlan,
    budget: &Option<Arc<crate::DeferredPy>>,
    fetch: usize,
    granted: &mut usize,
    cx: &mut Context<'_>,
) -> Poll<DFResult<()>> {
    if rust.is_some() {
        return Poll::Ready(Ok(()));
    }
    let pending = initializing.get_or_insert_with(|| {
        let nonblocking = budget.is_none()
            && plan
                .specs
                .iter()
                .all(|spec| spec.target.nonblocking_runtime_init());
        let plan = plan.clone();
        let budget = budget.clone();
        let build = move || {
            // Fund the first paced producer claim before polling its input.
            let warmup = if let Some(budget) = budget {
                let warmup = fetch.max(crate::config::env_usize(
                    "CHOWDER_DYN_WARMUP_ROWS",
                    DYN_WARMUP_ROWS_DEFAULT,
                ));
                super::grant(&budget, warmup)?;
                warmup
            } else {
                0
            };
            Ok((build_filter_rust(&plan)?, warmup))
        };
        Box::pin(async move {
            if nonblocking {
                build()
            } else {
                crate::execution_boundary::run(build).await
            }
        })
    });
    let result = ready!(pending.as_mut().poll(cx));
    initializing.take();
    let (built, warmup) = result?;
    *rust = Some(built);
    *granted = warmup;
    Poll::Ready(Ok(()))
}

#[derive(Clone)]
pub(crate) struct AiFilterExec {
    input: Arc<dyn ExecutionPlan>,
    /// Cheap (non-AI) conjuncts, evaluated vectorized to prune rows before the model.
    cheap: Vec<Conjunct>,
    /// AI conjuncts (each contains a `infer` call) — evaluated per row in the feed, ANDed.
    ai: Vec<Conjunct>,
    fetch: usize,
    window: usize,
    projection: Option<Arc<[usize]>>,
    out_schema: SchemaRef,
    /// The shared growable parse budget when this operator is the GRANTOR (a finite LIMIT over
    /// exactly one un-budgeted chowder scan); `None` otherwise. The scan paces its parse on the same
    /// handle, and the stream tops it up from observed selectivity — page-grain flow control under
    /// the WHERE-blocked LIMIT (`FilterInput`; src/row_budget.rs).
    budget: Option<Arc<crate::DeferredPy>>,
    /// Rust-native inference plan — the per-row hot path runs GIL-free in Rust (reqwest on tokio).
    /// Always present: `AiFilterRule` requires registered compute wiring for every
    /// infer/embed call. Unsupported expression shapes retain DataFusion's scalar
    /// UDF execution, which shares the same AI runtime contract.
    rust_plan: RustFilterPlan,
    /// Session-owned quiescence path for local-AI streams abandoned before EOF.
    retirements: Arc<super::AiTaskRetirements>,
    props: Arc<PlanProperties>,
}

impl AiFilterExec {
    /// The AI calls this filter evaluates, one column each.
    pub(crate) fn ai_columns(&self) -> &[crate::ai::call::AiColumn] {
        &self.rust_plan.specs
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        input: Arc<dyn ExecutionPlan>,
        cheap: Vec<Conjunct>,
        ai: Vec<Conjunct>,
        fetch: usize,
        window: usize,
        projection: Option<Arc<[usize]>>,
        out_schema: SchemaRef,
        budget: Option<Arc<crate::DeferredPy>>,
        rust_plan: RustFilterPlan,
        retirements: Arc<super::AiTaskRetirements>,
    ) -> Self {
        let input_props = input.properties();
        // Ordering equivalence: a filter drops rows but keeps their order, so the input's orderings
        // hold over the output. With NO fused projection the output schema == the input's, so carry
        // the input's orderings verbatim (as stock `FilterExec` clones its input's). With a fused
        // projection the columns are reordered/subset — conservatively advertise none rather than a
        // stale ordering (latent: masked today by rule order). The predicate's own constants are a
        // further refinement stock adds; orderings are the consumer-visible win.
        let mut eq_properties = EquivalenceProperties::new(out_schema.clone());
        if projection.is_none() {
            let input_orderings: Vec<Vec<PhysicalSortExpr>> = input_props
                .eq_properties
                .oeq_class()
                .iter()
                .map(|ordering| ordering.iter().cloned().collect())
                .collect();
            eq_properties.add_orderings(input_orderings);
        }
        let props = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            // The input's pipeline behavior, not a hardcoded `Incremental` — a pipeline-breaker below
            // makes the composite behavior `Final`.
            input_props.emission_type,
            input_props.boundedness,
        ));
        Self {
            input,
            cheap,
            ai,
            fetch,
            window,
            projection,
            out_schema,
            budget,
            rust_plan,
            retirements,
            props,
        }
    }

    /// Input exposed to the completed-plan progress audit. Predicate expression accessors below
    /// describe sequential cheap conjuncts and the subsequent AI-conjunct phase.
    pub(crate) fn progress_input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub(crate) fn progress_cheap_exprs(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.cheap
    }

    pub(crate) fn progress_ai_exprs(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.ai
    }

    pub(crate) fn progress_fetch(&self) -> usize {
        self.fetch
    }

    pub(crate) fn with_budget(
        &self,
        input: Arc<dyn ExecutionPlan>,
        budget: Arc<crate::DeferredPy>,
    ) -> Arc<dyn ExecutionPlan> {
        Arc::new(Self::new(
            input,
            self.cheap.clone(),
            self.ai.clone(),
            self.fetch,
            self.window,
            self.projection.clone(),
            self.out_schema.clone(),
            Some(budget),
            self.rust_plan.clone(),
            self.retirements.clone(),
        ))
    }
}

impl fmt::Debug for AiFilterExec {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "AiFilterExec(fetch={})", self.fetch)
    }
}

impl DisplayAs for AiFilterExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        let fetch = if self.fetch == usize::MAX {
            "unbounded".to_string()
        } else {
            self.fetch.to_string()
        };
        // Expose grantor ownership in explain() so nested filters can verify exactly one
        // operator installs the shared scan’s dynamic parse budget.
        let grantor = if self.budget.is_some() {
            ", grantor"
        } else {
            ""
        };
        write!(
            f,
            "AiFilterExec: fetch={fetch}, window={} (cheap={}, ai={}){grantor}",
            self.window,
            self.cheap.len(),
            self.ai.len()
        )
    }
}

impl AiFilterExec {
    pub(crate) fn nonblocking_poll(&self) -> bool {
        // Source polls, setup, cheap predicates and budget callbacks each have
        // their own boundary. Never isolate the scheduler that observes errors.
        true
    }
}

impl ExecutionPlan for AiFilterExec {
    fn name(&self) -> &str {
        "AiFilterExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        // The fused LIMIT + per-stream counters are only globally correct on one input partition.
        vec![Distribution::SinglePartition]
    }
    /// A filter emits its surviving rows in INPUT order — like stock `FilterExec`. This is a
    /// load-bearing declared property, not a hope: EnforceSorting runs BEFORE `AiFilterRule` swaps
    /// this operator in, so it elides a sort the pre-rewrite `FilterExec` maintained — if the
    /// stream then emitted in completion order, an `ORDER BY` above could be silently violated
    /// otherwise. The stream's reorder buffer (`resolved`/`next_emit`) makes the claim
    /// true by construction for both local and remote execution.
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    /// A filter can only drop rows, never add them.
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::LowerEqual
    }
    fn fetch(&self) -> Option<usize> {
        (self.fetch != usize::MAX).then_some(self.fetch)
    }
    fn with_fetch(&self, fetch: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        Some(Arc::new(Self::new(
            self.input.clone(),
            self.cheap.clone(),
            self.ai.clone(),
            fetch.unwrap_or(usize::MAX),
            self.window,
            self.projection.clone(),
            self.out_schema.clone(),
            self.budget.clone(),
            self.rust_plan.clone(),
            self.retirements.clone(),
        )))
    }
    /// Statistics: an AI predicate's selectivity is unknown, so make the input's stats INEXACT (an
    /// upper bound — a filter only drops rows) rather than claim exact counts, and project to the
    /// output columns if a projection is fused. Honest, unlike the default `Unknown`.
    fn partition_statistics(&self, partition: Option<usize>) -> DFResult<Arc<Statistics>> {
        let mut stats =
            Arc::unwrap_or_clone(self.input.partition_statistics(partition)?).to_inexact();
        if self.rust_plan.retain_envelopes {
            stats.column_statistics.extend(
                self.rust_plan
                    .specs
                    .iter()
                    .map(|_| ColumnStatistics::new_unknown()),
            );
            stats.total_byte_size = Precision::Absent;
        }
        let stats = match &self.projection {
            Some(proj) => stats.project(Some(&proj.as_ref())),
            None => stats,
        };
        Ok(Arc::new(stats))
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(AiFilterExec::new(
            children[0].clone(),
            self.cheap.clone(),
            self.ai.clone(),
            self.fetch,
            self.window,
            self.projection.clone(),
            self.out_schema.clone(),
            self.budget.clone(),
            self.rust_plan.clone(),
            self.retirements.clone(),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if self
            .rust_plan
            .specs
            .iter()
            .any(|column| column.target.needs_remote_negotiation())
        {
            let mut plan = self.clone();
            let cancellation = ctx
                .session_config()
                .get_extension::<crate::query_cancel::QueryCancellation>();
            let execution = cancellation.clone();
            return Ok(crate::execution_boundary::start(
                self.schema(),
                move || {
                    crate::ai::call::ComputeTarget::resolve_execution_metadata(
                        plan.rust_plan
                            .specs
                            .iter_mut()
                            .map(|column| &mut column.target),
                        execution.as_deref(),
                    );
                    plan.execute(partition, ctx)
                },
                cancellation,
            ));
        }
        let n_in = self
            .input
            .properties()
            .output_partitioning()
            .partition_count();
        if n_in != 1 {
            return Err(exec_datafusion_err!(
                "AiFilterExec requires a single input partition (got {n_in})"
            ));
        }
        let progress =
            crate::query_cancel::progress_from_task_context(&ctx, &self.rust_plan.progress);
        let mut query_plan = self.rust_plan.clone();
        query_plan.progress = progress;
        let cancellation = ctx
            .session_config()
            .get_extension::<crate::query_cancel::QueryCancellation>();
        // Before the input starts: its first lease (a document lane) opens these with it.
        if let Some(execution) = &cancellation {
            crate::ai::call::register_ai_leases(&self.rust_plan.specs, execution);
        }
        let input = self.input.execute(partition, ctx)?;

        // Pure constant (`floor`) — fine to compute now; all Python/pin work stays deferred to the
        // first poll (`ensure_inited`), so an unconsumed stream does none (see the note below).
        let floor = crate::config::env_usize("CHOWDER_DYN_FLOOR_ROWS", 64);
        let input = FilterInput::new(input, self.cheap.clone().into(), self.budget.clone(), floor);

        // The verdict channel: each per-row evaluation task sends its (token, verdict) here, poll_next
        // polls the receiver. The sender is `Send` and wakes the receiver's waker from any thread, so
        // a verdict from an async task unparks the `block_on` driving this stream.
        let (results_tx, results_rx) = unbounded_channel();
        // The runtime driving this plan (execute runs inside `sql()`'s block_on); each per-row
        // evaluation is `spawn`-ed as an ASYNC task on this handle (GIL-free inference — no blocking pool).
        let handle = Handle::current();

        // Defer model pins and warmup grants until first poll. An unconsumed stream must
        // perform no Python work: partial initialization makes GC teardown unsafe.
        // See src/python_bridge/finalization.rs and the unconsumed-stream lifecycle tests.
        Ok(crate::execution_boundary::scope_stream(
            Box::pin(AiFilterStream {
                input,
                fetch: self.fetch,
                window: self.window,
                projection: self.projection.clone(),
                out_schema: self.out_schema.clone(),
                handle,
                retirements: self.retirements.clone(),
                results_tx,
                results_rx,
                emitted: 0,
                in_flight: 0,
                next_token: 0,
                pending: HashMap::new(),
                resolved: BTreeMap::new(),
                next_emit: 0,
                matched_known: 0,
                buffer_cap: configured_filter_buffer_cap(self.window),
                survivor: None,
                out_rows: Vec::new(),
                rust_plan: query_plan,
                rust: None,
                initializing: None,
                finishing: None,
            }),
            cancellation,
        ))
    }
}

struct AiFilterStream {
    finishing: Option<crate::ai::runtime::RuntimeFinish>,
    input: FilterInput,
    fetch: usize,
    window: usize,
    projection: Option<Arc<[usize]>>,
    out_schema: SchemaRef,
    /// The runtime handle each per-row evaluation is async-`spawn`-ed onto (GIL-free; no blocking pool).
    handle: Handle,
    /// Receives this execution's task handles + runtime owner if the native stream is abandoned.
    retirements: Arc<super::AiTaskRetirements>,
    /// Cloned into each per-row evaluation task; kept here so a new task can be spawned per row.
    results_tx: UnboundedSender<Verdict>,
    results_rx: UnboundedReceiver<Verdict>,
    emitted: usize,
    in_flight: usize,
    next_token: u64,
    // token -> inference task join handle. The task owns the row until it sends its verdict. The handle
    // lets Drop cancel and transfer tasks/runtime owners to retirement tracking when a query is ABANDONED
    // mid-flight (a Relation started but never consumed, then dropped / the engine closed). Without
    // it detached tasks could outlive query teardown and keep native model leases resident
    // nondeterministically. Reclaim/explicit quiescence establishes the termination barrier.
    // See the `Drop` impl below.
    pending: HashMap<u64, tokio::task::JoinHandle<()>>,
    survivor: Option<SurvivorBatch>,
    // Park completion-order verdicts until next_emit to preserve input order. Bound
    // by buffer_cap, not W: resolved rows behind a slow head can otherwise accumulate
    // and pin entire batches. Never submit at or beyond next_emit + buffer_cap.
    resolved: BTreeMap<u64, Option<RecordBatch>>,
    next_emit: u64,
    /// Max run-ahead of the feed past the emit point (`CHOWDER_AI_FILTER_BUFFER`, default 8×W —
    /// bounded-by-constant is the point; 8× leaves ~2× headroom over the ~3×W run-ahead a 5-35ms
    /// latency spread produces at steady state, so ordinary variance never throttles the window;
    /// 4× sat at the boundary and flaked the saturation guard under full-suite load).
    /// Ceiling-blocked ⇒ a prefix gap exists ⇒ that token is in flight ⇒ its verdict wakes us —
    /// so the cap can stall the feed on a straggler (the accepted tradeoff) but never deadlock.
    buffer_cap: usize,
    /// Resolved matches awaiting input-order emission. Count these against LIMIT so a
    /// slow earlier row cannot cause extra inference after the quota is already satisfied.
    matched_known: usize,
    out_rows: Vec<RecordBatch>,
    /// The predicate plan (recipe). The live `FilterRust` — the per-spec runtimes holding the model
    /// lease(s) + reqwest clients — is built LAZILY on the first poll (`ensure_inited`), so creating
    /// an unconsumed stream does NO Python work (no pin) and drops cleanly. The recipe is always present; the following live `rust` state
    /// is None until first-poll initialization.
    rust_plan: RustFilterPlan,
    rust: Option<FilterRust>,
    initializing: Option<FilterInit>,
}

impl Drop for AiFilterStream {
    fn drop(&mut self) {
        // PyArrow may reach this through SmartPtrNoGIL. Do not wait or invoke Python: transfer the
        // JoinHandles and authoritative runtime owner to the session retirement tracker. Its next
        // reclaim awaits task destruction before it drops the authoritative native owner.
        let tasks = self.pending.drain().map(|(_token, task)| task).collect();
        self.retirements.retire(tasks, self.rust.take());
    }
}

/// A cheap-conjunct-survivor batch + the next row index to submit.
struct SurvivorBatch {
    batch: RecordBatch,
    idx: usize,
}

/// The selectivity-implied number of rows still to CONSUME to reach the remaining LIMIT quota — the
/// rule of succession, ŝ = (emitted+1)/(consumed+2), so the answer is `(fetch−emitted)/ŝ`. Starts
/// optimistic (2× the quota, before any evidence) and widens as a selective predicate proves itself.
///
/// The shared Local/remote conveyor's parse-budget grantor turns this into a cumulative
/// page target ([`dynamic_budget_target`]); transport does not introduce a second estimator.
///
/// An unbounded `fetch` means "no LIMIT to size against" → consume everything. The multiply is
/// `checked` so a caller near the `usize` boundary saturates instead of wrapping.
fn selectivity_implied_rows(consumed: usize, emitted: usize, fetch: usize) -> usize {
    if fetch == usize::MAX {
        return usize::MAX;
    }
    let needed = fetch.saturating_sub(emitted) as u128;
    let est = needed
        .checked_mul(consumed as u128 + 2)
        .map_or(u128::MAX, |p| p / (emitted as u128 + 1));
    est.min(usize::MAX as u128) as usize
}

/// Compute the dynamic parse budget's selectivity-implied target
/// (`src/row_budget.rs`): target = received + [`selectivity_implied_rows`] + floor.
/// While the quota is unmet the target adds headroom beyond received rows and never reduces the
/// existing grant, keeping a paced `DecomposeStage` from waiting forever. Once the quota is met
/// it's a no-op. Returns the new `granted` high-water mark. The same row-granular
/// pacing math applies to both local and remote execution.
fn dynamic_budget_target(
    received: usize,
    emitted: usize,
    fetch: usize,
    floor: usize,
    granted: usize,
) -> usize {
    if emitted >= fetch {
        return granted;
    }
    let est = selectivity_implied_rows(received, emitted, fetch) as u128;
    let target = (received as u128 + est + floor as u128).min(usize::MAX as u128) as usize;
    target.max(granted)
}

type PreparedInput = futures::future::BoxFuture<'static, DFResult<(RecordBatch, usize)>>;

/// Both filter transports share one demand-driven input/pruning state machine.
/// A pending callback owns only its batch and callback inputs, never the AI
/// runtimes or scheduler. The scheduler can keep observing failures, draining
/// verdicts and satisfying LIMIT while this work is pending.
struct FilterInput {
    stream: SendableRecordBatchStream,
    cheap: Arc<[Conjunct]>,
    native_cheap: bool,
    budget: Option<Arc<crate::DeferredPy>>,
    received: usize,
    granted: usize,
    floor: usize,
    preparing: Option<PreparedInput>,
    done: bool,
}

impl FilterInput {
    fn new(
        stream: SendableRecordBatchStream,
        cheap: Arc<[Conjunct]>,
        budget: Option<Arc<crate::DeferredPy>>,
        floor: usize,
    ) -> Self {
        let native_cheap = cheap
            .iter()
            .all(crate::execution_boundary::nonblocking_expr);
        Self {
            stream,
            cheap,
            native_cheap,
            budget,
            received: 0,
            granted: 0,
            floor,
            preparing: None,
            done: false,
        }
    }

    fn poll_refill(
        &mut self,
        cx: &mut Context<'_>,
        emitted: usize,
        fetch: usize,
    ) -> Poll<DFResult<Option<RecordBatch>>> {
        loop {
            if let Some(preparing) = &mut self.preparing {
                let result = ready!(preparing.as_mut().poll(cx));
                self.preparing.take();
                let (batch, granted) = result?;
                self.granted = granted;
                if batch.num_rows() > 0 {
                    return Poll::Ready(Ok(Some(batch)));
                }
                continue;
            }
            if self.done {
                return Poll::Ready(Ok(None));
            }
            let batch = match ready!(self.stream.poll_next_unpin(cx)) {
                Some(batch) => batch?,
                None => {
                    self.done = true;
                    return Poll::Ready(Ok(None));
                }
            };
            if batch.num_rows() == 0 {
                continue;
            }
            // Parse pacing counts raw input, before cheap pruning. Do not pull
            // another batch until this grant and evaluation have completed.
            self.received += batch.num_rows();
            let target = if self.budget.is_some() {
                dynamic_budget_target(self.received, emitted, fetch, self.floor, self.granted)
            } else {
                self.granted
            };
            let grant = self.budget.clone().filter(|_| target > self.granted);
            if self.native_cheap && grant.is_none() {
                // Keep the verified native path allocation/handoff-free.
                let batch = super::filter_by_conjuncts(batch, &self.cheap)?;
                if batch.num_rows() > 0 {
                    return Poll::Ready(Ok(Some(batch)));
                }
                continue;
            }
            let cheap = self.cheap.clone();
            let delta = target - self.granted;
            self.preparing = Some(Box::pin(async move {
                let batch = if let Some(budget) = grant {
                    // Combine two blocking callbacks into one boundary when a
                    // Python grant is needed; no callback captures the operator.
                    crate::execution_boundary::run(move || {
                        super::grant(&budget, delta)?;
                        super::filter_by_conjuncts(batch, &cheap)
                    })
                    .await?
                } else {
                    super::filter_by_conjuncts_async(batch, cheap).await?
                };
                Ok((batch, target))
            }));
        }
    }
}

impl AiFilterStream {
    /// Cancel work made unnecessary by a satisfied LIMIT and wait until every task has crossed the
    /// `SlotGuard` ownership barrier. Returning EOF before these acknowledgements would recreate the
    /// lease-handoff race: EOF could become observable before an aborted task dropped its runtime.
    fn poll_quiesce(&mut self, cx: &mut Context<'_>) -> Poll<DFResult<()>> {
        for task in self.pending.values() {
            task.abort();
        }
        loop {
            match self.results_rx.poll_recv(cx) {
                Poll::Ready(Some((token, _result))) => {
                    if self.pending.remove(&token).is_some() {
                        self.in_flight -= 1;
                    }
                }
                Poll::Ready(None) if self.in_flight > 0 => {
                    // The stream retains `results_tx`, so closure with outstanding work is
                    // unreachable. Fail loudly if that ownership invariant ever changes: returning
                    // wakerless Pending here would park the query forever.
                    return Poll::Ready(Err(exec_datafusion_err!(
                        "internal: AI filter completion channel closed with {} task(s) still in flight",
                        self.in_flight
                    )));
                }
                Poll::Ready(None) | Poll::Pending => break,
            }
        }
        if self.in_flight == 0 {
            // Each acknowledgement was sent only after its task-owned runtime clone dropped.
            // Relinquishing the stream owner now releases the last native lease before EOF.
            self.rust.take();
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }

    /// The in-flight cap right now: never exceed the window, nor the remaining LIMIT quota —
    /// the zero-waste short-circuit. The quota counts EMITTED matches plus matches already
    /// RESOLVED and awaiting their input-order turn (`matched_known`): once the k-th match is
    /// known, no new row is ever submitted, even while prefix stragglers resolve. Shrinks to 0 as
    /// the quota fills (saturating, so it's 0 rather than underflowing).
    fn feed_cap(&self) -> usize {
        self.window
            .min(self.fetch.saturating_sub(self.emitted + self.matched_known))
    }

    /// Lazily pin the models + do the budget warmup grant on the FIRST poll — never at `execute()`, so
    /// constructing an unconsumed stream does no Python work (see the deferral note in `execute`).
    fn ensure_inited(&mut self, cx: &mut Context<'_>) -> Poll<DFResult<()>> {
        if self.rust.is_some() {
            self.refresh_window();
            return Poll::Ready(Ok(()));
        }
        ready!(init_filter_stream(
            &mut self.rust,
            &mut self.initializing,
            &self.rust_plan,
            &self.input.budget,
            self.fetch,
            &mut self.input.granted,
            cx,
        ))?;
        // The runtime supplies local resident or negotiated remote capacity. Replace the
        // planning-time window before the first row is submitted.
        self.refresh_window();
        Poll::Ready(Ok(()))
    }

    /// Follow the runtimes' current window: the resident or negotiated capacity, or a GPU
    /// reservation stage's, which rises as its units are granted. The default buffer cap is
    /// derived from W, so both coupled limits move together; an explicit env cap remains
    /// authoritative through the same resolver.
    fn refresh_window(&mut self) {
        let Some(rust) = &self.rust else { return };
        let concurrency = rust
            .runtimes
            .iter()
            .map(|runtime| runtime.current_concurrency())
            .min()
            .unwrap_or(1);
        let window = effective_window(concurrency);
        if window != self.window {
            self.window = window;
            self.buffer_cap = configured_filter_buffer_cap(window);
        }
    }

    /// Compute one survivor's envelopes and evaluate its rewritten predicate.
    /// Admission bounds these tasks by W; SQL and transport errors remain errors.
    fn submit_row(&mut self, sv: &SurvivorBatch, idx: usize) {
        let rm = self
            .rust
            .as_ref()
            .expect("conveyor pinned by ensure_inited before submit_row");
        let calls = rm.calls.clone();
        let runtimes = rm.runtimes.clone();
        let rewritten = rm.rewritten_ai.clone();
        let augmented_schema = rm.augmented_schema.clone();
        let task_row = sv.batch.slice(idx, 1);
        let retain_envelopes = self.rust_plan.retain_envelopes;

        let token = self.next_token;
        self.next_token += 1;
        let tx = self.results_tx.clone();
        // Slot resolution is UNCONDITIONAL: a panic under compute (or a dropped task) resolves
        // the slot as a loud stream error via the guard's Drop instead of leaking `in_flight`
        // into a wakerless permanent Pending (see `SlotGuard`).
        let guard = super::SlotGuard::with_owner(tx, runtimes, move || {
            (
                token,
                Err(exec_datafusion_err!(
                    "AI filter task for row token {token} did not resolve its slot (panicked or \
                     was dropped mid-compute) — failing the query rather than hanging it"
                )),
            )
        });
        let handle = self
            .handle
            .spawn(crate::execution_boundary::scope_current(async move {
                // Systemic transport/auth and SQL argument-expression errors fail the stream.
                // Only model failures travel as row envelopes. Treating errors as non-matches
                // would silently drop rows or turn an endpoint outage into an empty result.
                let mut columns: Vec<ArrayRef> = task_row.columns().to_vec();
                for (call, rt) in calls.iter().zip(guard.owner().iter()) {
                    match call.compute(rt, &task_row, 1).await {
                        Ok(env) => columns.push(env),
                        Err(e) => {
                            guard.resolve((token, Err(e)));
                            return;
                        }
                    }
                }
                // SQL errors are not false predicates. The slot guard also turns a panic
                // into a query error, so neither case can silently discard this row.
                let filtered = crate::ai::runtime::execution_work(async {
                    let batch = RecordBatch::try_new(augmented_schema, columns)?;
                    super::filter_by_conjuncts_async(batch, rewritten).await
                })
                .await;
                let verdict = filtered.map(|filtered| {
                    (filtered.num_rows() > 0).then_some(if retain_envelopes {
                        filtered
                    } else {
                        task_row
                    })
                });
                guard.resolve((token, verdict));
            }));
        self.pending.insert(token, handle);
    }

    /// Assemble the buffered matched rows into one output batch (concat + projection).
    fn drain_output(&mut self) -> DFResult<RecordBatch> {
        let schema = if self.rust_plan.retain_envelopes {
            self.rust_plan.augmented_schema.clone()
        } else {
            self.input.stream.schema()
        };
        let batch = concat_batches(&schema, self.out_rows.iter())?;
        self.out_rows.clear();
        match &self.projection {
            Some(proj) => Ok(batch.project(proj.as_ref())?),
            None => Ok(batch),
        }
    }
}

impl Stream for AiFilterStream {
    type Item = DFResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(finishing) = self.finishing.as_mut() {
            let result = ready!(finishing.as_mut().poll(cx));
            self.finishing.take();
            return Poll::Ready(result.err().map(Err));
        }
        if self.input.done && self.in_flight == 0 && self.rust.is_none() {
            return Poll::Ready(None);
        }
        // `LIMIT 0`: emit nothing and — crucially — pin NOTHING. The same quiescence helper also
        // handles a satisfied non-zero LIMIT, waiting for cancelled tasks to relinquish their
        // runtime clones before EOF becomes visible.
        if self.fetch == 0 {
            return Poll::Ready(None);
        }
        // Pin the models + warmup the budget on the first poll (no-op thereafter). Doing it here
        // rather than at `execute()` means an unconsumed stream never pins — see `ensure_inited`.
        if let Err(e) = ready!(self.ensure_inited(cx)) {
            return Poll::Ready(Some(Err(e)));
        }
        loop {
            if let Some(runtime) = &self.rust {
                if let Err(error) = crate::ai::runtime::check_execution(&runtime.runtimes, cx) {
                    return Poll::Ready(Some(Err(error)));
                }
            }
            if self.emitted >= self.fetch {
                return match self.poll_quiesce(cx) {
                    Poll::Ready(Ok(())) => Poll::Ready(None),
                    Poll::Ready(Err(e)) => Poll::Ready(Some(Err(e))),
                    Poll::Pending => Poll::Pending,
                };
            }

            // Feed: keep ~min(window, remaining quota) in flight, pulling input as needed —
            // but never submit a token past the reorder ceiling (`next_emit + buffer_cap`): that
            // bounds the parked-verdict buffer behind a head-of-line straggler.
            let cap = self.feed_cap();
            let ceiling = self.next_emit.saturating_add(self.buffer_cap as u64);
            // Input Pending must still drain verdicts and register the results waker.
            // Returning early can consume a task wake without polling the channel, stalling
            // resolved rows until the source happens to yield again.
            let mut input_pending = false;
            while self.in_flight < cap && self.next_token < ceiling {
                if self.survivor.is_none() {
                    match self.poll_refill(cx) {
                        Poll::Ready(Ok(true)) => {}
                        Poll::Ready(Ok(false)) => break,
                        Poll::Ready(Err(e)) => return Poll::Ready(Some(Err(e))),
                        Poll::Pending => {
                            input_pending = true;
                            break;
                        }
                    }
                }
                let sv = self.survivor.take().unwrap();
                let idx = sv.idx;
                self.submit_row(&sv, idx);
                self.in_flight += 1;
                let next = idx + 1;
                if next < sv.batch.num_rows() {
                    self.survivor = Some(SurvivorBatch { idx: next, ..sv });
                }
            }

            // Drain verdicts into the reorder buffer, never directly into completion-order output.
            while let Poll::Ready(Some((token, result))) = self.results_rx.poll_recv(cx) {
                self.in_flight -= 1;
                self.pending.remove(&token);
                // A SYSTEMIC compute error (transport/auth/malformed expr) fails the whole stream loud —
                // dropping the stream then aborts the other in-flight tasks. Only a per-row NON-match is
                // isolated (it rode back as `Ok(None)`).
                let verdict = match result {
                    Ok(v) => v,
                    Err(e) => return Poll::Ready(Some(Err(e))),
                };
                if verdict.is_some() {
                    self.matched_known += 1;
                }
                self.resolved.insert(token, verdict);
            }
            // Emit only the contiguous resolved prefix in input order. Apply LIMIT at emission;
            // later verdicts wait behind gaps within buffer_cap.
            while self.emitted < self.fetch {
                let next = self.next_emit;
                match self.resolved.remove(&next) {
                    Some(Some(row)) => {
                        self.out_rows.push(row);
                        self.emitted += 1;
                        self.matched_known -= 1;
                        self.next_emit += 1;
                    }
                    Some(None) => self.next_emit += 1,
                    None => break,
                }
            }

            if !self.out_rows.is_empty() {
                match self.drain_output() {
                    Ok(batch) => return Poll::Ready(Some(Ok(batch))),
                    Err(e) => return Poll::Ready(Some(Err(e))),
                }
            }
            if self.input.done && self.in_flight == 0 {
                let runtimes = self
                    .rust
                    .take()
                    .map(|runtime| runtime.runtimes.to_vec())
                    .unwrap_or_default();
                self.finishing = Some(crate::ai::runtime::finish_execution(runtimes));
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            // A miss frees capacity without output. Refill before parking when work remains,
            // or window=1 can stall with no task left to wake the stream.
            let can_feed = !input_pending // a Pending input can't feed — looping would spin
                && self.in_flight < self.feed_cap()
                && self.next_token < self.next_emit.saturating_add(self.buffer_cap as u64)
                && (self.survivor.is_some() || !self.input.done);
            if can_feed {
                continue;
            }
            // Window full (or nothing feedable) with work outstanding → wait. The pending verdict
            // (tokio mpsc) or the input refill (poll_refill registered its waker) wakes us.
            return Poll::Pending;
        }
    }
}

impl AiFilterStream {
    /// Pull the next input batch, cheap-filter it, and buffer the survivors.
    /// `Ready(Ok(true))` = a survivor batch is buffered; `Ready(Ok(false))` = input is exhausted
    /// (`input.done` set); `Pending` = waiting on input or a callback.
    fn poll_refill(&mut self, cx: &mut Context<'_>) -> Poll<DFResult<bool>> {
        // Resolved-but-unemitted matches damp parse demand just like emitted ones.
        match ready!(self
            .input
            .poll_refill(cx, self.emitted + self.matched_known, self.fetch))?
        {
            Some(batch) => {
                self.survivor = Some(SurvivorBatch { batch, idx: 0 });
                Poll::Ready(Ok(true))
            }
            None => Poll::Ready(Ok(false)),
        }
    }
}

impl RecordBatchStream for AiFilterStream {
    fn schema(&self) -> SchemaRef {
        self.out_schema.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::{default_filter_buffer_cap, selectivity_implied_rows};

    // Pin estimator properties directly: output-only assertions cannot detect
    // accidental whole-batch remote over-compute.

    #[test]
    fn unbounded_fetch_consumes_everything() {
        assert_eq!(
            selectivity_implied_rows(0, 0, usize::MAX),
            usize::MAX,
            "an unbounded fetch must not bound consumption"
        );
    }

    #[test]
    fn cold_estimate_is_twice_the_quota() {
        assert_eq!(selectivity_implied_rows(0, 0, 1), 2);
        assert_eq!(selectivity_implied_rows(0, 0, 5), 10);
    }

    #[test]
    fn a_matching_predicate_keeps_chunks_near_the_quota() {
        assert_eq!(selectivity_implied_rows(10, 10, 11), 1);
        assert_eq!(selectivity_implied_rows(100, 100, 105), 5);
    }

    #[test]
    fn a_selective_predicate_widens_the_chunk() {
        let narrow = selectivity_implied_rows(10, 1, 2);
        let wide = selectivity_implied_rows(1000, 1, 2);
        assert!(narrow < wide, "more rows-per-match must widen the chunk");
        assert_eq!(selectivity_implied_rows(100, 1, 2), 51);
    }

    #[test]
    fn quota_already_met_implies_no_further_rows() {
        assert_eq!(selectivity_implied_rows(50, 5, 5), 0);
        assert_eq!(selectivity_implied_rows(50, 9, 5), 0);
    }

    #[test]
    fn near_boundary_inputs_saturate_rather_than_wrap() {
        // Huge counts must saturate rather than wrap and under-size the next chunk.
        let n = selectivity_implied_rows(usize::MAX, 0, usize::MAX - 1);
        assert_eq!(n, usize::MAX, "saturating, not wrapping");
    }

    #[test]
    fn default_filter_buffer_tracks_the_effective_window_without_overflow() {
        assert_eq!(default_filter_buffer_cap(0), 8);
        assert_eq!(default_filter_buffer_cap(4), 32);
        assert_eq!(default_filter_buffer_cap(64), 512);
        assert_eq!(default_filter_buffer_cap(usize::MAX), usize::MAX);
    }
}
