//! Demand-driven elimination of self-kNN graphs whose result is dead.
//!
//! A graph preserves its input rows and order. When no consumer needs its appended
//! result, replacing it with its input also makes its operand producers removable
//! by DataFusion's normal projection pruning. Relation-changing consumers (such as
//! DISTINCT and UNNEST) conservatively require all inputs unless their own projection
//! pruning has already exposed a smaller dependency set.

use std::collections::BTreeSet;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result};
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::optimizer::optimize_projections::OptimizeProjections;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use super::plan::KnnGraphNode;

type Required = BTreeSet<usize>;

#[derive(Debug)]
pub(crate) struct PruneUnusedKnnGraphRule;

impl OptimizerRule for PruneUnusedKnnGraphRule {
    fn name(&self) -> &str {
        "prune_unused_knn_graph"
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        mut plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let mut has_graph = false;
        plan.apply_with_subqueries(|node| {
            if matches!(node, LogicalPlan::Extension(extension) if extension.node.as_any().is::<KnnGraphNode>()) {
                has_graph = true;
                Ok(TreeNodeRecursion::Stop)
            } else {
                Ok(TreeNodeRecursion::Continue)
            }
        })?;
        if !has_graph {
            return Ok(Transformed::no(plan));
        }
        let mut changed = false;
        loop {
            let required = all_columns(&plan);
            let pruned = prune(plan, &required)?;
            if !pruned.transformed {
                return Ok(Transformed::new(pruned.data, changed, pruned.tnr));
            }
            changed = true;
            // Prune dead AI/payload producers in the same optimizer pass, even
            // with max_passes=1. This can make another graph dead, so iterate to
            // a fixed point. Each iteration removes at least one graph.
            plan = OptimizeProjections::new()
                .rewrite(pruned.data, config)?
                .data;
        }
    }
}

fn all_columns(plan: &LogicalPlan) -> Required {
    (0..plan.schema().fields().len()).collect()
}

fn prune(plan: LogicalPlan, required: &Required) -> Result<Transformed<LogicalPlan>> {
    let subqueries = plan.map_subqueries(|p| {
        let required = all_columns(&p);
        prune(p, &required)
    })?;
    let plan = subqueries.data;
    if let LogicalPlan::Extension(extension) = &plan {
        if let Some(graph) = extension.node.as_any().downcast_ref::<KnnGraphNode>() {
            // Graph schema = input fields followed by its one appended result.
            if !required.contains(&graph.input.schema().fields().len()) {
                return prune(graph.input.clone(), required).map(|p| Transformed::yes(p.data));
            }
        }
    }

    let mut dependencies = child_dependencies(&plan, required)?.into_iter();
    let mapped = plan.map_children(|child| {
        prune(
            child,
            &dependencies.next().expect("one dependency set per input"),
        )
    })?;
    let changed = mapped.transformed || subqueries.transformed;
    let plan = if changed {
        mapped.data.recompute_schema()?
    } else {
        mapped.data
    };
    Ok(Transformed::new(plan, changed, mapped.tnr))
}

fn child_dependencies(plan: &LogicalPlan, required: &Required) -> Result<Vec<Required>> {
    let inputs = plan.inputs();
    let mut dependencies: Vec<Required> = match plan {
        // These operators produce their output from expressions, rather than
        // forwarding their input columns. All current expressions are needed
        // until normal projection pruning removes any unused output expressions.
        LogicalPlan::Projection(_) | LogicalPlan::Aggregate(_) => {
            inputs.iter().map(|_| Required::new()).collect()
        }
        // Output positions map directly to input positions (Window appends its
        // computed outputs; SubqueryAlias changes qualifiers but not positions).
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Repartition(_)
        | LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Window(_)
        | LogicalPlan::Union(_) => inputs
            .iter()
            .map(|input| {
                required
                    .iter()
                    .copied()
                    .filter(|i| *i < input.schema().fields().len())
                    .collect()
            })
            .collect(),
        LogicalPlan::Extension(extension) => {
            match extension
                .node
                .necessary_children_exprs(&required.iter().copied().collect::<Vec<_>>())
            {
                Some(indices) => indices
                    .into_iter()
                    .map(|indices| indices.into_iter().collect())
                    .collect(),
                None => inputs.iter().map(|input| all_columns(input)).collect(),
            }
        }
        // Join predicates, duplicate elimination, unnesting, statement effects,
        // and unknown extension contracts must never lose a dependency. The
        // standard projection optimizer may insert explicit projections inside
        // these inputs; those provide exact dependencies on the next recursion.
        _ => inputs.iter().map(|input| all_columns(input)).collect(),
    };
    for (input, columns) in inputs.iter().zip(&mut dependencies) {
        for expr in plan.expressions() {
            add_expression_dependencies(&expr, input.schema(), columns)?;
        }
    }
    Ok(dependencies)
}

fn add_expression_dependencies(
    expr: &Expr,
    schema: &DFSchema,
    required: &mut Required,
) -> Result<()> {
    expr.apply(|e| {
        match e {
            Expr::Column(column) | Expr::OuterReferenceColumn(_, column) => {
                if let Some(index) = schema.maybe_index_of_column(column) {
                    required.insert(index);
                }
            }
            // Expr traversal does not enter subquery plans. Their correlated
            // dependencies on this input are declared in outer_ref_columns.
            Expr::ScalarSubquery(subquery) => {
                for outer in &subquery.outer_ref_columns {
                    add_expression_dependencies(outer, schema, required)?;
                }
            }
            Expr::Exists(exists) => {
                for outer in &exists.subquery.outer_ref_columns {
                    add_expression_dependencies(outer, schema, required)?;
                }
            }
            Expr::InSubquery(subquery) => {
                for outer in &subquery.subquery.outer_ref_columns {
                    add_expression_dependencies(outer, schema, required)?;
                }
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::logical_expr::{col, lit, LogicalPlanBuilder, Subquery};
    use std::sync::Arc;

    #[test]
    fn correlated_subquery_metadata_retains_outer_columns() {
        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64), lit(2_i64)]])
            .unwrap()
            .build()
            .unwrap();
        let query = LogicalPlanBuilder::empty(false).build().unwrap();
        let expression = Expr::ScalarSubquery(Subquery {
            subquery: Arc::new(query),
            outer_ref_columns: vec![col("column2")],
            spans: Default::default(),
        });
        let mut required = Required::new();
        add_expression_dependencies(&expression, input.schema(), &mut required).unwrap();
        assert_eq!(required, Required::from([1]));
    }
}
