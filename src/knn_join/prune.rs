//! Prune unused carried outputs without changing kNN join input schemas.
//!
//! Generic input pruning is blocked to keep the node's child-column indices valid.
//! After optimize_projections, match Projection over KnnJoinNode and remove carried
//! outputs absent from both the projection's references and the residual filter.
//! The unchanged projection expressions preserve the ancestor schema.
//!
//! Only this immediate-parent shape proves all uses are known. Other shapes, including
//! Limit/Unnest without an intervening projection, remain unchanged.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::FieldRef;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, DFSchema, Result as DFResult, TableReference};
use datafusion::logical_expr::{Expr, Extension, LogicalPlan, Projection};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use super::node::KnnJoinNode;

#[derive(Debug, Default)]
pub(crate) struct PruneKnnJoinCarriedRule;

impl PruneKnnJoinCarriedRule {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl OptimizerRule for PruneKnnJoinCarriedRule {
    fn name(&self) -> &str {
        "prune_knn_join_carried"
    }

    // No `ApplyOrder`: we match a `Projection → Extension` PAIR, so we drive the traversal ourselves
    // rather than being handed one node at a time.
    fn apply_order(&self) -> Option<ApplyOrder> {
        None
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DFResult<Transformed<LogicalPlan>> {
        plan.transform_down(|node| {
            let LogicalPlan::Projection(proj) = &node else {
                return Ok(Transformed::no(node));
            };
            let LogicalPlan::Extension(ext) = proj.input.as_ref() else {
                return Ok(Transformed::no(node));
            };
            let Some(knn) = ext.node.as_any().downcast_ref::<KnnJoinNode>() else {
                return Ok(Transformed::no(node));
            };
            // Projection and the residual filter are the complete use-sites. Decline pruning
            // if either contains a subquery: column_refs treats it as a leaf and would miss
            // correlated nn.* references, silently dropping required columns.
            let uses = || proj.expr.iter().chain(knn.filter.as_ref());
            if uses().any(has_subquery) {
                return Ok(Transformed::no(node));
            }
            let mut used: HashSet<Column> = HashSet::new();
            for e in uses() {
                used.extend(e.column_refs().into_iter().cloned());
            }
            match prune_carried(knn, &used) {
                Some(pruned) => {
                    let input = LogicalPlan::Extension(Extension {
                        node: Arc::new(pruned),
                    });
                    // Projection exprs unchanged (they resolve by name against the shrunk node), so its own
                    // schema is unchanged — reuse it (`try_new` would needlessly re-derive the field types)
                    // and no ancestor schema shifts.
                    let new_proj = Projection::try_new_with_schema(
                        proj.expr.clone(),
                        Arc::new(input),
                        proj.schema.clone(),
                    )?;
                    Ok(Transformed::yes(LogicalPlan::Projection(new_proj)))
                }
                None => Ok(Transformed::no(node)),
            }
        })
    }
}

/// Rebuild `knn` keeping only the carried columns still referenced (`used`). Returns `None` when every
/// carried column survives (nothing to prune). Every `query.*` column and the trailing score column are
/// always kept; only the corpus-side gather (and the output schema) shrink — the corpus/query column refs
/// over the child schemas are untouched, so the "block input pruning" invariant holds.
fn prune_carried(knn: &KnnJoinNode, used: &HashSet<Column>) -> Option<KnnJoinNode> {
    let query_len = knn.query.schema().fields().len();
    // This function reads the schema layout POSITIONALLY (query.* prefix ++ carried ++ score), which is
    // established solely by `rule::build_output_schema`. Pin that coupling: if the layout ever drifts (extra
    // trailing field, reordered score), the positional zip below would silently mis-map — fail loud instead.
    debug_assert_eq!(
        knn.schema.fields().len(),
        query_len + knn.carried.len() + 1,
        "KnnJoin output schema layout drifted from build_output_schema (query.* ++ carried ++ score)"
    );
    // Walk each carried column alongside its output field — the nn.* fields live at `schema[query_len..]`
    // as `carried` (in order) then the score, so zipping against `carried` stops before the score. Keep
    // only the referenced ones, collecting the surviving exprs and their fields in one pass.
    let mut new_carried: Vec<Expr> = Vec::with_capacity(knn.carried.len());
    let mut kept_nn: Vec<(Option<TableReference>, FieldRef)> =
        Vec::with_capacity(knn.carried.len());
    for (expr, (qual, field)) in knn.carried.iter().zip(knn.schema.iter().skip(query_len)) {
        if used.contains(&Column::new(qual.cloned(), field.name().to_string())) {
            new_carried.push(expr.clone());
            kept_nn.push((qual.cloned(), Arc::clone(field)));
        }
    }
    if new_carried.len() == knn.carried.len() {
        return None;
    }
    // Rebuild the output schema: query.* ++ the kept carried nn.* ++ the (always-kept) trailing score.
    let mut fields: Vec<(Option<TableReference>, FieldRef)> = knn
        .schema
        .iter()
        .take(query_len)
        .map(|(q, f)| (q.cloned(), Arc::clone(f)))
        .collect();
    fields.append(&mut kept_nn);
    let (sq, sf) = knn
        .schema
        .iter()
        .last()
        .expect("KnnJoin schema has a trailing score column");
    fields.push((sq.cloned(), Arc::clone(sf)));
    let schema = Arc::new(DFSchema::new_with_metadata(fields, HashMap::new()).ok()?);
    Some(KnnJoinNode {
        query: knn.query.clone(),
        corpus: knn.corpus.clone(),
        query_vec: knn.query_vec.clone(),
        corpus_vec: knn.corpus_vec.clone(),
        carried: new_carried,
        k: knn.k,
        preserve_unmatched: knn.preserve_unmatched,
        filter: knn.filter.clone(),
        schema,
    })
}

/// Does `e` contain a subquery expression? Such an expr can reference an nn.* column as an outer ref
/// that a plain column-ref scan won't see (`column_refs()` treats a subquery expr as a leaf), so we
/// conservatively decline to prune when one is present. Covers ALL of DataFusion's subquery-bearing
/// `Expr` variants — scalar, `IN`, `EXISTS`, and the quantified `= ANY` / `> ALL` (`SetComparison`) —
/// so a variant the desugaring passes leave intact can't slip an outer ref past the guard.
fn has_subquery(e: &Expr) -> bool {
    e.exists(|x| {
        Ok(matches!(
            x,
            Expr::ScalarSubquery(_)
                | Expr::InSubquery(_)
                | Expr::Exists(_)
                | Expr::SetComparison(_)
        ))
    })
    .unwrap_or(false)
}
