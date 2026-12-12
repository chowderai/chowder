//! Strip round-robin repartition over streaming source pipelines.
//!
//! Run after EnforceDistribution. Its pull-ahead reader would otherwise parse beyond
//! LIMIT/cancellation and disrupt bounded source pacing. Removing that one repartition
//! preserves source pacing, including UNION ALL's separate source partitions. MemTable,
//! file-scan, and blocking/analytical subtrees retain their repartitioning.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::Result as DFResult;
use datafusion::config::ConfigOptions;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::unnest::UnnestExec;
use datafusion::physical_plan::{ExecutionPlan, Partitioning};

#[derive(Debug)]
pub(crate) struct StripStreamingRepartitionRule;

impl StripStreamingRepartitionRule {
    pub(crate) fn new() -> Self {
        Self
    }
}

/// True if `plan` is a chowder streaming scan node — a `PyGenExec` (it lazily produces source rows and
/// short-circuits under a LIMIT, which a round-robin pull-ahead would defeat by over-reading). Deliberately NOT true for an in-memory `MemTable` (`DataSourceExec`),
/// which keeps round-robin (its data is resident, so pull-ahead is free).
fn is_chowder_stream_scan(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<crate::PyGenExec>().is_some()
}

/// Only traverse known incremental wrappers and all-streaming unions/partition merges.
/// A generic one-child test would also cross sorts/aggregates and suppress useful parallelism.
/// In particular, Projection -> Union -> scan must be recognized: round-robin queues followed
/// by the AI operator's ordered partition drain can otherwise hold output until source EOF.
fn is_streaming_scan(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if is_chowder_stream_scan(plan)
        || plan.is::<crate::operators::ai_conveyor::AiFilterExec>()
        || plan.is::<crate::operators::ai_project::AiProjectExec>()
    {
        return true;
    }
    let children = plan.children();
    if plan.is::<UnionExec>() {
        return !children.is_empty() && children.iter().all(|child| is_streaming_scan(child));
    }
    let passthrough = plan.is::<CooperativeExec>()
        || plan.is::<ProjectionExec>()
        || plan.is::<FilterExec>()
        || plan.is::<UnnestExec>()
        // LIMIT/OFFSET over UNION may merge partitions (and fuse fetch here).
        // Recognize this incremental merge without removing it or changing its fetch.
        || plan.is::<CoalescePartitionsExec>()
        // LIMIT/OFFSET consume incrementally too. Keep their existing distribution intact;
        // only strip a round-robin exchange ABOVE them when their input is streaming.
        || plan.is::<GlobalLimitExec>()
        || plan.is::<LocalLimitExec>();
    passthrough && children.len() == 1 && is_streaming_scan(children[0])
}

/// DataFusion's default root merge starts one task per branch. Those
/// tasks can retain a suspended source past the consumer's close.
pub(super) fn streaming_union(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<UnionExec>() && plan.children().into_iter().any(is_streaming_scan)
}

/// Also used by late AI rewrites: their producer may only become an AI conveyor
/// after this optimizer rule has run. Do not insert an ordered partition drain
/// over a new round-robin fan-out of that already bounded streaming producer.
pub(crate) fn streaming_repartition_input(
    plan: &Arc<dyn ExecutionPlan>,
) -> Option<Arc<dyn ExecutionPlan>> {
    let rp = plan.downcast_ref::<RepartitionExec>()?;
    (matches!(rp.partitioning(), Partitioning::RoundRobinBatch(_)) && is_streaming_scan(rp.input()))
        .then(|| Arc::clone(rp.input()))
}

impl PhysicalOptimizerRule for StripStreamingRepartitionRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let transformed = plan.transform_up(|node| {
            if let Some(input) = streaming_repartition_input(&node) {
                return Ok(Transformed::yes(input));
            }
            Ok(Transformed::no(node))
        })?;
        Ok(transformed.data)
    }

    fn name(&self) -> &str {
        "chowder_strip_streaming_repartition"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Split independent sources before distribution is enforced. A filter may
/// prevent a LIMIT reaching the provider, so also check the consuming plan.
#[derive(Debug)]
pub(crate) struct PartitionStreamingScans;

impl PhysicalOptimizerRule for PartitionStreamingScans {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        // Require positive evidence of exhaustive demand on a single unary
        // path. Never speculate below a window, union, limit or unknown node.
        let target = config.execution.target_partitions;
        let mut exhaustive = false;
        Ok(plan
            .transform_down(|node| {
                if node.fetch().is_none() {
                    if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
                        if aggregate.group_expr().is_empty() && aggregate.limit_options().is_none()
                        {
                            exhaustive = true;
                            return Ok(Transformed::no(node));
                        }
                    } else if node.is::<ProjectionExec>()
                        || node.is::<FilterExec>()
                        || node.is::<CooperativeExec>()
                        || node.is::<CoalescePartitionsExec>()
                    {
                        return Ok(Transformed::no(node));
                    } else if exhaustive {
                        if let Some(scan) = node
                            .downcast_ref::<crate::PyGenExec>()
                            .and_then(|scan| scan.partitioned(target))
                        {
                            return Ok(Transformed::yes(Arc::new(scan) as Arc<dyn ExecutionPlan>));
                        }
                    }
                }
                Ok(Transformed::new(node, false, TreeNodeRecursion::Jump))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "chowder_partition_streaming_scans"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
