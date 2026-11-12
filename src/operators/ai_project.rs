//! Continuous multi-model AI projection preserving input row order.
//!
//! Append one envelope column per distinct planned AI call; the stock projection above
//! handles aliases, fields and column order. Each model has its own launch-plan window,
//! fed across input-batch boundaries. A row emits only when all its model results are
//! ready, with a bounded reorder buffer restoring input order.
//!
//! Runtimes and model pins are lazy. On drop, abort in-flight tasks and retain their join
//! handles until cancellation finishes before releasing authoritative runtime owners;
//! task destruction on another thread must not outlive the native lease boundary.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{ready, Context, Poll};

use datafusion::arrow::array::{new_null_array, ArrayRef, RecordBatch, RecordBatchOptions};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::common::stats::Precision;
use datafusion::common::{exec_datafusion_err, ColumnStatistics, Result as DFResult, Statistics};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{Distribution, EquivalenceProperties, PhysicalSortExpr};
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream,
};
use futures::{Stream, StreamExt};
use tokio::runtime::Handle;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::ai::call::AiColumn;
use crate::ai::runtime::RustRuntime;

fn default_buffer_cap(windows: &[usize]) -> usize {
    windows
        .iter()
        .copied()
        .fold(0, usize::saturating_add)
        .max(1)
        .saturating_mul(2)
}

fn configured_buffer_cap(windows: &[usize]) -> usize {
    crate::config::env_usize("CHOWDER_AI_PROJECT_BUFFER", default_buffer_cap(windows))
}

#[derive(Clone)]
pub(crate) struct AiProjectExec {
    input: Arc<dyn ExecutionPlan>,
    appends: Arc<[AiColumn]>,
    /// Durable result-cache authority with execution-local pending publication. Evaluated SQL aliases travel in row columns;
    /// their identity never depends on a memo hit across operator stages.
    memo: Arc<crate::ai::memo::InferMemo>,
    /// Fallback inference counters for direct execution outside a query context.
    progress: Arc<crate::udf_progress::UdfProgress>,
    /// Session-owned quiescence path for local-AI streams abandoned before EOF.
    retirements: Arc<super::AiTaskRetirements>,
    out_schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl AiProjectExec {
    /// The AI calls this projection appends, one column each.
    pub(crate) fn ai_columns(&self) -> &[AiColumn] {
        &self.appends
    }

    pub(crate) fn new(
        input: Arc<dyn ExecutionPlan>,
        appends: Vec<AiColumn>,
        memo: Arc<crate::ai::memo::InferMemo>,
        progress: Arc<crate::udf_progress::UdfProgress>,
        retirements: Arc<super::AiTaskRetirements>,
    ) -> Self {
        let mut fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        for a in &appends {
            fields.push(
                Field::new(&a.field_name, a.call.envelope_type(), true)
                    .with_metadata(a.field_metadata.clone()),
            );
        }
        // Preserve input schema metadata, matching ProjectionExec and DataFusion’s
        // post-rewrite schema-invariant check.
        let out_schema =
            Arc::new(Schema::new(fields).with_metadata(input.schema().metadata().clone()));
        let input_props = input.properties();
        // Appending columns preserves existing indexes; input-order emission preserves
        // their orderings, allowing redundant sorts to be elided.
        let mut eq_properties = EquivalenceProperties::new(out_schema.clone());
        let input_orderings: Vec<Vec<PhysicalSortExpr>> = input_props
            .eq_properties
            .oeq_class()
            .iter()
            .map(|ordering| ordering.iter().cloned().collect())
            .collect();
        eq_properties.add_orderings(input_orderings);
        let props = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            // Match the input's pipeline behavior rather than hardcoding `Incremental`: if a
            // pipeline-breaker (aggregate/sort) sits below, this operator can't emit until it hands
            // over rows, so the composite behavior is the input's.
            input_props.emission_type,
            input_props.boundedness,
        ));
        Self {
            input,
            appends: appends.into(),
            memo,
            progress,
            retirements,
            out_schema,
            props,
        }
    }
}

impl fmt::Debug for AiProjectExec {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "AiProjectExec(appends={})", self.appends.len())
    }
}

impl DisplayAs for AiProjectExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        let cols: Vec<String> = self
            .appends
            .iter()
            .map(|a| format!("{}(W={})", a.field_name, a.window))
            .collect();
        write!(f, "AiProjectExec: appends=[{}]", cols.join(", "))
    }
}

impl AiProjectExec {
    /// Model acquisition and argument callbacks have their own blocking seams;
    /// steady-state source polling and row scheduling remain asynchronous.
    pub(crate) fn nonblocking_poll(&self) -> bool {
        true
    }
}

impl ExecutionPlan for AiProjectExec {
    fn name(&self) -> &str {
        "AiProjectExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    /// This operator is single-partition: it runs the AI conveyor's continuous window over one input
    /// stream, and it forwards only partition 0 in `execute`. Require a single input partition so the
    /// distribution enforcer coalesces (rather than repartitioning) below us — WITHOUT this default
    /// (`UnspecifiedDistribution`), `benefits_from_input_partitioning` reports `true` and a repartition
    /// could be inserted, whose extra partitions `execute(0)` would silently drop.
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
    }
    /// Output is in INPUT ORDER — the reorder buffer reassembles source order (`next_emit`) — so this
    /// operator maintains its child's ordering, like stock `ProjectionExec`.
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    /// Row-preserving (one output row per input row), so a `LIMIT` may be pushed BELOW it — the input
    /// is pre-truncated and no extra inference runs. Matches stock `ProjectionExec`.
    fn supports_limit_pushdown(&self) -> bool {
        true
    }
    /// Appends columns without adding or dropping rows.
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }
    /// Row-preserving statistics: the input's exact row count carries through; each appended envelope
    /// column has unknown stats, and they change the per-row byte size, so report the total as absent
    /// rather than understate it. (Stock `ProjectionExec` projects its input's statistics likewise.)
    fn partition_statistics(&self, partition: Option<usize>) -> DFResult<Arc<Statistics>> {
        let input_stats = Arc::unwrap_or_clone(self.input.partition_statistics(partition)?);
        let mut column_statistics = input_stats.column_statistics;
        column_statistics.extend((0..self.appends.len()).map(|_| ColumnStatistics::new_unknown()));
        Ok(Arc::new(Statistics {
            num_rows: input_stats.num_rows,
            total_byte_size: Precision::Absent,
            column_statistics,
        }))
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(AiProjectExec::new(
            children[0].clone(),
            self.appends.to_vec(),
            self.memo.clone(),
            self.progress.clone(),
            self.retirements.clone(),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if self
            .appends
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
                        Arc::make_mut(&mut plan.appends)
                            .iter_mut()
                            .map(|column| &mut column.target),
                        execution.as_deref(),
                    );
                    plan.execute(partition, ctx)
                },
                cancellation,
            ));
        }
        // Single-partition (see `required_input_distribution`): the scheduler runs one continuous
        // window over one input stream and forwards only partition 0. Error loudly if fed more than
        // one — otherwise the extra partitions would be silently dropped (data loss). Mirrors the
        // conveyor's guard.
        let n_in = self
            .input
            .properties()
            .output_partitioning()
            .partition_count();
        if n_in != 1 {
            return Err(exec_datafusion_err!(
                "AiProjectExec requires a single input partition (got {n_in})"
            ));
        }
        // Reuse exact cardinality metadata when the input plan already has it. Asking the physical
        // plan for statistics is metadata-only; sources that cannot answer cheaply report an
        // inexact/absent value, and progress remains indeterminate without probing or scanning.
        let expected_rows = self
            .input
            .partition_statistics(Some(partition))
            .ok()
            .and_then(|statistics| match &statistics.num_rows {
                Precision::Exact(rows) => Some(*rows),
                Precision::Inexact(_) | Precision::Absent => None,
            });
        let progress = crate::query_cancel::progress_from_task_context(&ctx, &self.progress);
        let cancellation = ctx
            .session_config()
            .get_extension::<crate::query_cancel::QueryCancellation>();
        // Before the input starts: its first lease (a document lane) opens these with it.
        if let Some(execution) = &cancellation {
            crate::ai::call::register_ai_leases(self.appends.iter(), execution);
        }
        let input = self.input.execute(partition, ctx)?;

        // Build runtimes on the first real batch so unconsumed projections perform
        // no Python work and spawn no model server.
        let windows = self
            .appends
            .iter()
            .map(|append| append.window)
            .collect::<Vec<_>>();
        // Backpressure: pull at most this far ahead of the emit point. Holds the in-flight set
        // (≤ Σ Wᵢ) PLUS room for a fast model to run ahead of a slow one while input-order emission
        // waits on the head-of-line row. A small constant multiple keeps memory tiny (Σ Wᵢ ~ 8).
        // The first-batch pin may replace these provisional plan windows with the resident server's
        // effective concurrency; `ensure_runtimes` refreshes this cap from the same authority.
        let buffer_cap = configured_buffer_cap(&windows);
        let (results_tx, results_rx) = unbounded_channel();
        let n_const = self.appends.iter().filter(|a| a.is_const).count();
        Ok(crate::execution_boundary::scope_stream(
            Box::pin(AiProjectStream {
                input,
                appends: self.appends.clone(),
                memo: self.memo.clone(),
                progress,
                expected_rows,
                out_schema: self.out_schema.clone(),
                handle: Handle::current(),
                retirements: self.retirements.clone(),
                runtimes: None,
                initializing: None,
                results_tx,
                results_rx,
                rows: HashMap::new(),
                pending: HashMap::new(),
                in_flight: vec![0; self.appends.len()],
                windows,
                submit_cursor: vec![0; self.appends.len()],
                next_idx: 0,
                cur_input: None,
                input_done: false,
                ready: BTreeMap::new(),
                next_emit: 0,
                buffer_cap,
                n_dynamic: self.appends.len() - n_const,
                const_result: vec![None; self.appends.len()],
                const_pending: n_const,
                started: false,
                finishing: None,
            }),
            cancellation,
        ))
    }
}

/// One result streamed from a per-`(row, column)` task: the input row index, which appended column,
/// and that column's 1-row envelope array (or a hard argument-evaluation, systemic transport/auth error; row-local model failures
/// are isolated INSIDE the envelope by `AiCall::compute`, never surfaced here).
type Cell = (u64, usize, DFResult<ArrayRef>);

/// The sentinel row index for a CONSTANT column's single once-computed task — it belongs to no input
/// row (its result fans to ALL rows), so it can't collide with a real `next_idx` (rows count up from 0).
const CONST_IDX: u64 = u64::MAX;

/// A row mid-flight: its 1-row input slice + the per-column envelope cells filling in as the models
/// resolve. `remaining` counts columns not yet in; at 0 the row is assembled and moves to `ready`.
struct RowAccum {
    input: RecordBatch,
    cells: Vec<Option<ArrayRef>>,
    remaining: usize,
}

impl RowAccum {
    /// Assemble a fully-resolved row into its 1-row output batch: input columns + the N envelope
    /// cells. Only called once `remaining == 0`, so every cell is present.
    fn assemble(self, out_schema: &SchemaRef) -> DFResult<RecordBatch> {
        let mut columns: Vec<ArrayRef> = self.input.columns().to_vec();
        for cell in self.cells {
            columns.push(cell.expect("row completed → every cell present"));
        }
        RecordBatch::try_new(out_schema.clone(), columns)
            .map_err(|e| exec_datafusion_err!("AiProjectExec row assemble failed: {e}"))
    }
}

struct AiProjectStream {
    input: SendableRecordBatchStream,
    appends: Arc<[AiColumn]>,
    memo: Arc<crate::ai::memo::InferMemo>,
    progress: Arc<crate::udf_progress::UdfProgress>,
    expected_rows: Option<usize>,
    out_schema: SchemaRef,
    /// The runtime driving this plan (execute runs inside `sql()`'s block_on); each per-`(row, col)`
    /// task is `spawn`ed here so the W concurrent reqwest calls fly on the reactor.
    handle: Handle,
    /// Receives this execution's task handles + runtime owners if native stream teardown happens
    /// before EOF. The next session reclaim awaits cancellation before releasing native leases.
    retirements: Arc<super::AiTaskRetirements>,
    /// Per-appended-column runtimes: local variants pin model leases; remote variants use
    /// negotiated/reservation capacity with server-owned model residency. `None` until the first
    /// real batch builds them via `ensure_runtimes` — keeping the pin off the construction path is
    /// what makes an unconsumed projection hold no lease. Distinct columns may pin distinct models.
    /// The tasks hold cheap runtime clones and the authoritative refs live here.
    runtimes: Option<Vec<Arc<RustRuntime>>>,
    initializing: Option<crate::ai::runtime::RuntimeInit>,
    /// Each `(row, col)` task sends its envelope cell here; `poll_next` polls the receiver. The sender
    /// is `Send` and wakes the receiver's waker from any thread (the sync→async bridge).
    results_tx: UnboundedSender<Cell>,
    results_rx: UnboundedReceiver<Cell>,
    /// Rows pulled but not yet fully resolved (all columns in), keyed by input index.
    rows: HashMap<u64, RowAccum>,
    /// `(row_idx, col) -> abort handle` for every in-flight task. `Drop` aborts them so an abandoned
    /// query (started, never drained, then dropped) cancels its detached tasks promptly. Join handles and runtime owners transfer to session retirement; final model
    /// lease release follows its termination barrier.
    pending: HashMap<(u64, usize), tokio::task::JoinHandle<()>>,
    /// In-flight task count per appended column (bounded by that column's window).
    in_flight: Vec<usize>,
    /// Effective per-column windows reported by initialized local residents or negotiated remote capacity. Initialized
    /// from the plan only for diagnostics, then replaced before the first task is submitted.
    windows: Vec<usize>,
    /// Next input index each column will submit (it has submitted `[.., submit_cursor[c])`).
    submit_cursor: Vec<u64>,
    /// Index to assign the next input row pulled (rows `[.., next_idx)` have entered `rows`).
    next_idx: u64,
    /// The current input batch + the next row offset to slice from it (`None` between batches).
    cur_input: Option<(RecordBatch, usize)>,
    input_done: bool,
    /// Completed output rows (1-row batches) keyed by input index, drained contiguously in order.
    ready: BTreeMap<u64, RecordBatch>,
    /// Next input index to emit (the reorder head — output is strictly input order).
    next_emit: u64,
    /// Backpressure: never pull a row whose index ≥ `next_emit + buffer_cap` (bounds the reorder
    /// buffer + the fast-model run-ahead). The SQL `LIMIT` is NOT enforced here — DataFusion's
    /// logical limit-pushdown commutes it BELOW this row-preserving projection, so the input stream
    /// is already pre-truncated to the LIMIT (verified zero inference waste); nothing to fuse.
    buffer_cap: usize,
    /// Count of DYNAMIC (non-constant) appended columns. A row's `remaining` counts only these — a
    /// constant column's cell is filled at row ENTRY from `const_result` (computed once, phase 0), so
    /// it never rides the per-row scheduler. `0` = every column is constant (rows complete at entry).
    n_dynamic: usize,
    /// Each CONSTANT column's once-computed 1-row envelope (`None` for a dynamic column, and for a
    /// constant column until phase 0 fills it). Every output row reuses its constant column's value —
    /// so `embed('q')` reused across a projection is inferred ONCE and broadcast, not once per row.
    const_result: Vec<Option<ArrayRef>>,
    /// Constant columns not yet computed. The per-row feed is gated until this reaches 0 (every row
    /// references the constant cells), then only dynamic columns schedule per row.
    const_pending: usize,
    /// Whether first-poll setup (confirm non-empty input, pin models, submit constant columns) has
    /// run — a one-time guard so the pin + constant inference are deferred until the input is known
    /// non-empty (empty scan / `LIMIT 0` → no work) and never repeated.
    started: bool,
    finishing: Option<crate::ai::runtime::RuntimeFinish>,
}

impl Drop for AiProjectStream {
    fn drop(&mut self) {
        // PyArrow may call this from `SmartPtrNoGIL`, so do not wait or invoke Python here. Transfer
        // the complete cancellation proof (JoinHandles) and authoritative runtime owners to the
        // session. Its next reclaim awaits task destruction with the GIL detached, then drops the
        // native owners. No Python finalizer participates in model release.
        let tasks = self.pending.drain().map(|(_key, task)| task).collect();
        self.retirements.retire(tasks, self.runtimes.take());
    }
}

impl AiProjectStream {
    /// Relinquish the stream's authoritative runtime owners before EOF becomes observable. Every
    /// task completion is sent through `SlotGuard`, which drops its task-owned runtime clone first;
    /// therefore the terminal `in_flight == 0` check proves these are the last owners and this move
    /// releases their native leases before EOF becomes observable.
    fn finish_runtimes(&mut self, cx: &mut Context<'_>) -> Poll<DFResult<()>> {
        if self.finishing.is_none() {
            self.finishing = Some(crate::ai::runtime::finish_execution(
                self.runtimes.take().unwrap_or_default(),
            ));
        }
        let result = self
            .finishing
            .as_mut()
            .expect("finish initialized")
            .as_mut()
            .poll(cx);
        if result.is_ready() {
            self.finishing.take();
        }
        result
    }

    /// Pin each appended column's model on FIRST use (not at `execute()`), building the per-column
    /// runtimes. Idempotent. Keeping this off the construction path is what makes an unconsumed
    /// projection hold no model lease at all. A consumed stream releases its native lease through
    /// the explicit task/stream ownership barriers described on `RustRuntime::_lease`.
    fn ensure_runtimes(&mut self, cx: &mut Context<'_>) -> Poll<DFResult<()>> {
        if self.runtimes.is_none() {
            let initializing = self.initializing.get_or_insert_with(|| {
                crate::ai::runtime::initialize_runtimes(
                    self.appends.clone(),
                    self.memo.clone(),
                    self.progress.clone(),
                    self.expected_rows,
                )
            });
            let result = ready!(initializing.as_mut().poll(cx));
            self.initializing.take();
            let runtimes = result?;
            self.runtimes = Some(runtimes);
        }
        self.refresh_windows();
        Poll::Ready(Ok(()))
    }

    /// Follow each column's current window. A registered default may pin with a larger
    /// model-specific `parallel` than the provisional route window, and a GPU reservation's
    /// stage window rises as its units are granted. The pull ceiling must grow with the
    /// effective windows or it silently becomes a smaller concurrency limit and leaves slots
    /// idle.
    fn refresh_windows(&mut self) {
        let Some(runtimes) = &self.runtimes else {
            return;
        };
        let windows: Vec<usize> = runtimes
            .iter()
            .map(|runtime| {
                crate::operators::ai_conveyor::effective_window(runtime.current_concurrency())
            })
            .collect();
        if windows != self.windows {
            self.buffer_cap = configured_buffer_cap(&windows);
            self.windows = windows;
        }
    }

    /// A 1-row all-null batch of the INPUT schema — the placeholder input for a CONSTANT column. Its
    /// arguments are literals, so they evaluate identically over any 1-row batch; the dummy avoids
    /// depending on (or waiting for) a real input row. The row count is pinned to 1 EXPLICITLY: when
    /// the input columns are all projected away (`SELECT embed('q')` prunes the source columns), the
    /// schema has zero fields and arrow can't infer a row count — without this the batch would be
    /// 0 rows, the constant would infer over 0 rows, and its result wouldn't fill the row cells.
    fn dummy_input_row(&self) -> DFResult<RecordBatch> {
        let schema = self.input.schema();
        let columns = schema
            .fields()
            .iter()
            .map(|f| new_null_array(f.data_type(), 1))
            .collect();
        let options = RecordBatchOptions::new().with_row_count(Some(1));
        RecordBatch::try_new_with_options(schema, columns, &options)
            .map_err(|e| exec_datafusion_err!("AiProjectExec constant-column batch: {e}"))
    }

    /// Phase 0: submit ONE inference per CONSTANT column (over the dummy 1-row input). Each result is
    /// stored in `const_result` and fanned to every output row, so a constant call — e.g. `embed('q')`
    /// reused across the projection (already CSE-deduped to one column by the rule) — is inferred ONCE,
    /// not once per row. The caller's `started` guard submits these exactly once.
    fn submit_const_columns(&mut self) -> DFResult<()> {
        if self.const_pending == 0 {
            return Ok(());
        }
        let dummy = self.dummy_input_row()?;
        for col in 0..self.appends.len() {
            if !self.appends[col].is_const {
                continue;
            }
            let rt = self.runtimes.as_ref().expect("pinned before submit")[col].clone();
            let call = self.appends[col].call.clone();
            let batch = dummy.clone();
            let tx = self.results_tx.clone();
            // Unconditional slot resolution — a panic under compute resolves as a loud stream
            // error instead of a wakerless hang (see `SlotGuard` in operators/mod.rs).
            let guard = super::SlotGuard::with_owner(tx, rt, move || {
                (
                    CONST_IDX,
                    col,
                    Err(exec_datafusion_err!(
                        "AI projection task (const column {col}) did not resolve its slot \
                         (panicked or was dropped mid-compute) — failing the query rather than \
                         hanging it"
                    )),
                )
            });
            let task = self
                .handle
                .spawn(crate::execution_boundary::scope_current(async move {
                    let cell = call.compute(guard.owner(), &batch, 1).await;
                    guard.resolve((CONST_IDX, col, cell));
                }));
            self.pending.insert((CONST_IDX, col), task);
            self.in_flight[col] += 1;
        }
        Ok(())
    }

    /// Ensure `cur_input` holds a NON-EMPTY batch (or input is exhausted), WITHOUT consuming a row —
    /// so the one-time constant-column work can be gated on the input being non-empty. An empty scan
    /// or `LIMIT 0` (the limit is pushed below this operator, pre-truncating the input to zero rows)
    /// must run no inference at this projection when no input row exists. A query
    /// ultimately returning no rows can still infer in filters or other branches.
    /// `Ready(Ok(true))` = a real row is buffered; `Ready(Ok(false))` = input exhausted, no rows;
    /// `Pending` = awaiting input. Also used by steady-state row admission so source
    /// errors, EOF and empty batches have one handling path.
    fn poll_input_nonempty(&mut self, cx: &mut Context<'_>) -> Poll<DFResult<bool>> {
        loop {
            if let Some((batch, off)) = self.cur_input.as_ref() {
                if *off < batch.num_rows() {
                    return Poll::Ready(Ok(true));
                }
                self.cur_input = None;
            }
            if self.input_done {
                return Poll::Ready(Ok(false));
            }
            match ready!(self.input.poll_next_unpin(cx)) {
                Some(Ok(b)) if b.num_rows() == 0 => continue,
                Some(Ok(b)) => {
                    self.cur_input = Some((b, 0));
                    return Poll::Ready(Ok(true));
                }
                Some(Err(e)) => return Poll::Ready(Err(e)),
                None => {
                    self.input_done = true;
                    return Poll::Ready(Ok(false));
                }
            }
        }
    }

    /// The highest input index the scheduler may pull to right now — the backpressure window
    /// (`next_emit + buffer_cap`), which bounds the reorder buffer + a fast model's run-ahead. (The
    /// SQL `LIMIT` needs no handling here; it's pushed below the projection, pre-truncating the input.)
    fn pull_ceiling(&self) -> u64 {
        self.next_emit.saturating_add(self.buffer_cap as u64)
    }

    /// True if the feed should pull a fresh input row. When every column is constant there is no model
    /// to keep fed, so we pull purely to PRODUCE output rows (each completes at entry). Otherwise pull
    /// when some DYNAMIC column has window room but has already submitted every entered row.
    fn wants_input_row(&self) -> bool {
        if self.n_dynamic == 0 {
            return self.next_idx < self.pull_ceiling() && !self.input_done;
        }
        (0..self.appends.len()).any(|c| {
            !self.appends[c].is_const
                && self.submit_cursor[c] >= self.next_idx
                && self.in_flight[c] < self.windows[c]
        })
    }

    /// Pull the next input row into `rows` (assigning it `next_idx`), or report input state.
    /// `Ready(Ok(true))` = a row entered; `Ready(Ok(false))` = input exhausted (`input_done`) OR the
    /// pull window is full; `Pending` = waiting on the input stream.
    fn poll_pull_row(&mut self, cx: &mut Context<'_>) -> Poll<DFResult<bool>> {
        if self.next_idx >= self.pull_ceiling() {
            return Poll::Ready(Ok(false));
        }
        if !ready!(self.poll_input_nonempty(cx))? {
            return Poll::Ready(Ok(false));
        }
        let (batch, off) = self.cur_input.as_mut().expect("nonempty input buffered");
        let slice = batch.slice(*off, 1);
        *off += 1;
        let idx = self.next_idx;
        self.next_idx += 1;
        // Constants are already resolved; only dynamic columns ride the row scheduler.
        let mut cells = vec![None; self.appends.len()];
        for (c, cell) in cells.iter_mut().enumerate() {
            if self.appends[c].is_const {
                *cell = Some(
                    self.const_result[c]
                        .clone()
                        .expect("constant columns are computed (phase 0) before any row is fed"),
                );
            }
        }
        let accum = RowAccum {
            input: slice,
            cells,
            remaining: self.n_dynamic,
        };
        if self.n_dynamic == 0 {
            self.ready.insert(idx, accum.assemble(&self.out_schema)?);
        } else {
            self.rows.insert(idx, accum);
        }
        Poll::Ready(Ok(true))
    }

    /// Spawn the task computing column `col`'s 1-row envelope for input row `idx` (GIL-free Rust
    /// transport), streaming the cell back over the results channel. `W` of these per model fly at
    /// once. Records the abort handle so `Drop` can cancel it if the query is abandoned mid-flight.
    fn submit(&mut self, idx: u64, col: usize) {
        let rt = self.runtimes.as_ref().expect("pinned before submit")[col].clone();
        let call = self.appends[col].call.clone();
        let row = self.rows[&idx].input.clone();
        let tx = self.results_tx.clone();
        // Unconditional slot resolution — see `SlotGuard` (operators/mod.rs) and the const twin.
        let guard = super::SlotGuard::with_owner(tx, rt, move || {
            (
                idx,
                col,
                Err(exec_datafusion_err!(
                    "AI projection task (row {idx}, column {col}) did not resolve its slot \
                     (panicked or was dropped mid-compute) — failing the query rather than \
                     hanging it"
                )),
            )
        });
        let task = self
            .handle
            .spawn(crate::execution_boundary::scope_current(async move {
                // window 1: this task IS one row; the W-wide concurrency is W tasks in flight per model.
                let cell = call.compute(guard.owner(), &row, 1).await;
                guard.resolve((idx, col, cell));
            }));
        self.pending.insert((idx, col), task);
        self.in_flight[col] += 1;
    }

    /// Move every contiguous completed row at the reorder head into one output batch (input order).
    /// `None` if the head row (`next_emit`) isn't ready yet (head-of-line — it stays buffered).
    fn drain_ready(&mut self) -> Option<DFResult<RecordBatch>> {
        if !self.ready.contains_key(&self.next_emit) {
            return None;
        }
        let mut batches: Vec<RecordBatch> = Vec::new();
        while let Some(b) = self.ready.remove(&self.next_emit) {
            batches.push(b);
            self.next_emit += 1;
        }
        Some(
            concat_batches(&self.out_schema, &batches)
                .map_err(|e| exec_datafusion_err!("AiProjectExec assemble failed: {e}")),
        )
    }
}

impl Stream for AiProjectStream {
    type Item = DFResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Wait for non-empty input before model pins or constant inference. Empty scans
        // and LIMIT 0 must remain inert. Compute constant columns once before feeding
        // dynamic work, then copy their cells into each row.
        if !self.started {
            match self.poll_input_nonempty(cx) {
                Poll::Ready(Ok(true)) => {}
                Poll::Ready(Ok(false)) => return Poll::Ready(None),
                Poll::Ready(Err(e)) => return Poll::Ready(Some(Err(e))),
                Poll::Pending => return Poll::Pending,
            }
            if let Err(e) = ready!(self.ensure_runtimes(cx)) {
                return Poll::Ready(Some(Err(e)));
            }
            if let Err(e) = self.submit_const_columns() {
                return Poll::Ready(Some(Err(e)));
            }
            self.started = true;
        }
        if let Some(runtimes) = &self.runtimes {
            if let Err(error) = crate::ai::runtime::check_execution(runtimes, cx) {
                return Poll::Ready(Some(Err(error)));
            }
        }
        self.refresh_windows();
        while self.const_pending > 0 {
            match self.results_rx.poll_recv(cx) {
                Poll::Ready(Some((_, col, cell))) => {
                    self.in_flight[col] -= 1;
                    self.pending.remove(&(CONST_IDX, col));
                    match cell {
                        Ok(a) => self.const_result[col] = Some(a),
                        Err(e) => return Poll::Ready(Some(Err(e))),
                    }
                    self.const_pending -= 1;
                }
                Poll::Ready(None) => return Poll::Ready(None), // senders dropped (unreachable: we hold one)
                Poll::Pending => return Poll::Pending,
            }
        }
        loop {
            // Feed: keep each model's window full, pulling input rows as needed (bounded by the
            //     backpressure window). A row enters once and fans to ALL columns.
            let mut pulled_pending = false;
            loop {
                if self.wants_input_row() {
                    match self.poll_pull_row(cx) {
                        Poll::Ready(Ok(true)) => {}
                        Poll::Ready(Ok(false)) => {}
                        Poll::Ready(Err(e)) => return Poll::Ready(Some(Err(e))),
                        Poll::Pending => {
                            pulled_pending = true;
                        }
                    }
                }
                // Submit to each DYNAMIC column up to its window over the rows that have entered.
                // Constant columns were already computed once (phase 0) and are filled at row entry.
                let mut submitted = false;
                for c in 0..self.appends.len() {
                    if self.appends[c].is_const {
                        continue;
                    }
                    while self.submit_cursor[c] < self.next_idx
                        && self.in_flight[c] < self.windows[c]
                    {
                        let idx = self.submit_cursor[c];
                        self.submit(idx, c);
                        self.submit_cursor[c] += 1;
                        submitted = true;
                    }
                }
                let more_pullable = self.next_idx < self.pull_ceiling()
                    && !self.input_done
                    && !pulled_pending
                    && self.wants_input_row();
                if !submitted && !more_pullable {
                    break;
                }
            }

            while let Poll::Ready(Some((idx, col, cell))) = self.results_rx.poll_recv(cx) {
                self.in_flight[col] -= 1;
                self.pending.remove(&(idx, col));
                let array = match cell {
                    Ok(a) => a,
                    Err(e) => return Poll::Ready(Some(Err(e))),
                };
                // Every returned cell must belong to an entered, incomplete row. Fail loudly
                // on violation: dropping the result would strand remaining with no future wake.
                let Some(accum) = self.rows.get_mut(&idx) else {
                    return Poll::Ready(Some(Err(exec_datafusion_err!(
                        "internal: AI projection cell for unknown row {idx} (column {col}) — \
                         failing the query rather than hanging it"
                    ))));
                };
                accum.cells[col] = Some(array);
                accum.remaining -= 1;
                if accum.remaining == 0 {
                    let accum = self.rows.remove(&idx).expect("just had it");
                    match accum.assemble(&self.out_schema) {
                        Ok(b) => {
                            self.ready.insert(idx, b);
                        }
                        Err(e) => return Poll::Ready(Some(Err(e))),
                    }
                }
            }

            if let Some(batch) = self.drain_ready() {
                return Poll::Ready(Some(batch));
            }
            let all_idle = self.in_flight.iter().all(|&n| n == 0);
            if self.input_done && all_idle && self.rows.is_empty() && self.ready.is_empty() {
                if let Err(error) = ready!(self.finish_runtimes(cx)) {
                    return Poll::Ready(Some(Err(error)));
                }
                return Poll::Ready(None);
            }
            // If feeding could submit more (a freed slot + pending/pullable rows), loop; else park.
            // We re-park only when nothing is immediately feedable — a result (results_rx waker) or
            // input (poll_pull_row waker) will wake us. Without this, a freed slot on a miss could
            // strand us with no in-flight task to re-wake the loop.
            let can_feed = if self.n_dynamic == 0 {
                self.next_idx < self.pull_ceiling() && !self.input_done
            } else {
                (0..self.appends.len()).any(|c| {
                    !self.appends[c].is_const
                        && self.in_flight[c] < self.windows[c]
                        && (self.submit_cursor[c] < self.next_idx
                            || (self.next_idx < self.pull_ceiling() && !self.input_done))
                })
            };
            if can_feed && !pulled_pending {
                continue;
            }
            return Poll::Pending;
        }
    }
}

impl RecordBatchStream for AiProjectStream {
    fn schema(&self) -> SchemaRef {
        self.out_schema.clone()
    }
}
