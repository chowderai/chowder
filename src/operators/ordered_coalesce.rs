//! `OrderedCoalesceExec` — coalesce N input partitions into ONE, emitting them in PARTITION ORDER
//! (partition 0 fully, then 1, …). For a source split into CONTIGUOUS row-ranges (our in-scope
//! `MemTable`, `session::split_balanced`) this reassembles INPUT ROW ORDER — the order-preserving
//! merge DuckDB does at its sink, but the cheap special case: non-overlapping ranges → a *sequential*
//! drain, so NO buffering and NO sort key.
//!
//! Sequential by design, and that's fine where it's used:
//! - before an AI operator (the conveyor / projection), whose parallelism is its in-flight inference
//!   window, NOT its input partitions — feeding it one ordered partition at a time costs nothing; and
//! - as the final output of a NON-aggregating in-memory scan, which is memory-bound (no per-row
//!   compute to spread across cores).
//!
//! The final-output [`MemTableOrderRule`] skips aggregation/join shapes. The shared AI-input
//! helper can coalesce any multipartition subtree, including analytical inputs. See that rule
//! (registered in `session/optimizer.rs`) for the non-AI scan path and `ai_rules.rs` for the
//! AI-operator coalesce.

use std::fmt;
use std::sync::Arc;

use datafusion::common::{Result as DFResult, Statistics};
use datafusion::config::ConfigOptions;
use datafusion::datasource::memory::{DataSourceExec, MemorySourceConfig};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::execution_plan::{CardinalityEffect, EmissionType};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use futures::StreamExt;

pub(crate) struct OrderedCoalesceExec {
    input: Arc<dyn ExecutionPlan>,
    props: Arc<PlanProperties>,
}

impl OrderedCoalesceExec {
    pub(crate) fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        let boundedness = input.properties().boundedness;
        let props = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(input.schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            boundedness,
        ));
        Self { input, props }
    }
}

/// Strip recognized streaming repartition, then wrap multipartition `input` in
/// [`OrderedCoalesceExec`]; single-partition input needs no wrapper. The shared form of the "force a single, ordered input" step both AI rules
/// need before their operators (which require one input partition) — see `ai_rules.rs`.
pub(crate) fn coalesce_if_multipartition(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let input = super::streaming_repartition::streaming_repartition_input(&input).unwrap_or(input);
    if input.properties().output_partitioning().partition_count() > 1 {
        Arc::new(OrderedCoalesceExec::new(input))
    } else {
        input
    }
}

impl fmt::Debug for OrderedCoalesceExec {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "OrderedCoalesceExec")
    }
}

impl DisplayAs for OrderedCoalesceExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "OrderedCoalesceExec")
    }
}

impl ExecutionPlan for OrderedCoalesceExec {
    fn name(&self) -> &str {
        "OrderedCoalesceExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(OrderedCoalesceExec::new(children[0].clone())))
    }

    /// Output partition zero drains every input partition without adding or dropping rows. Mirror
    /// DataFusion's `CoalescePartitionsExec`: partition-specific output statistics therefore equal
    /// the input's whole-plan statistics, not any one input partition's statistics.
    fn partition_statistics(&self, _partition: Option<usize>) -> DFResult<Arc<Statistics>> {
        self.input.partition_statistics(None)
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn execute(
        &self,
        _partition: usize,
        ctx: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input = self.input.clone();
        let schema = self.input.schema();
        let n = input.properties().output_partitioning().partition_count();

        // Drain input partition `i` to exhaustion, then advance to `i+1` — emitting in partition
        // order. The next partition is `execute`d lazily only when reached (sequential; no buffering).
        type S = (
            usize,
            Option<SendableRecordBatchStream>,
            Arc<dyn ExecutionPlan>,
            Arc<TaskContext>,
        );
        let stream = futures::stream::unfold(
            (0usize, None, input, ctx) as S,
            move |(mut i, mut cur, input, ctx): S| async move {
                loop {
                    if cur.is_none() {
                        if i >= n {
                            return None;
                        }
                        match input.execute(i, ctx.clone()) {
                            Ok(s) => cur = Some(s),
                            // Yield this error once, then terminate: n is the exhausted
                            // state. Retrying i repeats the error; i + 1 would continue with
                            // a partial partition sequence after the failed execute.
                            Err(e) => return Some((Err(e), (n, None, input, ctx))),
                        }
                    }
                    match cur.as_mut().unwrap().next().await {
                        Some(item) => return Some((item, (i, cur, input, ctx))),
                        None => {
                            cur = None;
                            i += 1;
                        }
                    }
                }
            },
        );
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

// As the final physical rule, wrap order-preserving MemTable roots with ordered
// coalescing. Their contiguous row-range partitions reproduce input order when
// drained sequentially, preventing execute_stream from adding an unordered merge.
// Leave file scans, hash partitions and other roots alone.

/// True iff `plan` is an order- and partition-preserving single-input chain rooted in an in-scope
/// `MemTable` scan — so draining its partitions IN ORDER reassembles input row order. A file source
/// (parquet/csv) is EXCLUDED: serializing its partition reads would forfeit scan parallelism, and
/// there's no insertion order to honor. Any aggregate/join/sort/repartition (or a multi-child node)
/// falls outside the allowlist → `false`.
pub(crate) fn ordered_memtable_chain(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(dse) = plan.downcast_ref::<DataSourceExec>() {
        return dse.data_source().is::<MemorySourceConfig>();
    }
    // The order- and partition-preserving operators that appear above a multi-partition MemTable
    // scan in practice (DataFusion inlines batch-coalescing; LIMIT/SORT collapse the root to one
    // partition, so the rule no-ops before reaching them). Anything else → don't wrap.
    let preserves_order = plan.is::<ProjectionExec>() || plan.is::<FilterExec>();
    let children = plan.children();
    preserves_order && children.len() == 1 && ordered_memtable_chain(children[0])
}

/// Drain streaming union branches on demand. For in-memory scans preserve
/// input row order. Leave ordinary file and analytical roots alone.
#[derive(Debug)]
pub(crate) struct MemTableOrderRule;

impl MemTableOrderRule {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl PhysicalOptimizerRule for MemTableOrderRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if plan.properties().output_partitioning().partition_count() > 1
            && (ordered_memtable_chain(&plan)
                || super::streaming_repartition::streaming_union(&plan))
        {
            Ok(Arc::new(OrderedCoalesceExec::new(plan)))
        } else {
            Ok(plan)
        }
    }

    fn name(&self) -> &str {
        "MemTableOrderRule"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
