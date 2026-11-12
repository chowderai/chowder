//! DataFusion 54's leaf extraction inlines volatile AI aliases into get_field,
//! and leaf pushdown can then separate that copy across a UNION. Until upstream
//! preserves those bindings, skip these two optional rules for AI-bearing plans.
//! Other logical/physical pushdowns remain enabled; ordinary SQL uses both rules.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::Result;
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

#[derive(Debug)]
pub(super) struct AiSafeLeafRule(pub(super) Arc<dyn OptimizerRule + Send + Sync>);

impl OptimizerRule for AiSafeLeafRule {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        // One pre-scan per rule, including expression-owned subqueries. Avoid
        // scanning every subtree independently through an apply_order callback.
        let mut has_ai = false;
        plan.apply_with_subqueries(|node| {
            for expr in node.expressions() {
                has_ai |= expr.exists(|e| {
                    Ok(matches!(e, Expr::ScalarFunction(f) if super::is_ai_udf(&f.func)))
                })?;
                if has_ai {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        if has_ai {
            return Ok(Transformed::no(plan));
        }
        match self.0.apply_order() {
            None => self.0.rewrite(plan, config),
            Some(ApplyOrder::TopDown) => {
                plan.transform_down_with_subqueries(|node| self.0.rewrite(node, config))
            }
            Some(ApplyOrder::BottomUp) => {
                plan.transform_up_with_subqueries(|node| self.0.rewrite(node, config))
            }
        }
    }
}
