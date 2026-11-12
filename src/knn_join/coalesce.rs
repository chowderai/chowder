//! Restore deterministic MemTable order before self- and cross-table kNN index construction.
//!
//! Run after EnforceDistribution and replace its arrival-ordered coalesce only for an
//! ordered MemTable chain. Join and self-kNN then fingerprint the same buffers in the
//! same order and share cached indexes. File/remote inputs retain parallel coalescing;
//! single-partition inputs need no change.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::Result as DFResult;
use datafusion::config::ConfigOptions;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::ExecutionPlan;

use super::exec::KnnJoinExec;
use crate::operators::ordered_coalesce::{coalesce_if_multipartition, ordered_memtable_chain};

#[derive(Debug)]
pub(crate) struct KnnJoinOrderedCoalesceRule;

impl KnnJoinOrderedCoalesceRule {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl PhysicalOptimizerRule for KnnJoinOrderedCoalesceRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let out = plan.transform_up(|node| {
            if node.downcast_ref::<KnnJoinExec>().is_none()
                && node
                    .downcast_ref::<crate::operators::knn::KnnGraphExec>()
                    .is_none()
            {
                return Ok(Transformed::no(node));
            }
            let mut changed = false;
            let new_children: Vec<Arc<dyn ExecutionPlan>> = node
                .children()
                .into_iter()
                .map(|child| {
                    let child = Arc::clone(child);
                    if let Some(cp) = child.downcast_ref::<CoalescePartitionsExec>() {
                        if ordered_memtable_chain(cp.input()) {
                            changed = true;
                            return coalesce_if_multipartition(Arc::clone(cp.input()));
                        }
                    }
                    child
                })
                .collect();
            if changed {
                Ok(Transformed::yes(node.with_new_children(new_children)?))
            } else {
                Ok(Transformed::no(node))
            }
        })?;
        Ok(out.data)
    }

    fn name(&self) -> &str {
        "chowder_knn_join_ordered_coalesce"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
