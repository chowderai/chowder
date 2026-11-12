//! `KnnLateralJoinRule` — the logical decorrelation rule for a cross-table kNN LATERAL join.
//!
//! The domain-specific sibling of DataFusion's own `decorrelate_lateral_join`: it matches the exact
//! correlated top-k shape that generic decorrelation declines (`PullUpCorrelatedExpr` sets
//! `can_pull_up = false` on a result-affecting `Limit`/`Sort` holding an outer ref), and rewrites it
//! into a [`KnnJoinNode`] — eliminating the `outer_ref` so the plan becomes physically plannable.
//!
//! Spliced immediately AFTER `decorrelate_lateral_join` (see `session/optimizer.rs`) so it fires on
//! the pristine `Cross Join → SubqueryAlias → Subquery → Limit → Sort →
//! Projection(sim(outer_ref, ·)) → scan` shape BEFORE limit/projection pushdown perturbs it —
//! robust by construction, not dependent on pushdown fusion. `apply_order = TopDown` mirrors
//! DataFusion's decorrelators (the optimizer drives per-node recursion, incl. into subquery plans).

use std::collections::HashMap;
use std::sync::Arc;

use arrow::datatypes::{Field, FieldRef};
use datafusion::common::tree_node::{Transformed, TreeNodeRecursion};
use datafusion::common::{plan_err, DFSchema, Result as DFResult, ScalarValue, TableReference};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::expr_rewriter::strip_outer_reference;
use datafusion::logical_expr::utils::conjunction;
use datafusion::logical_expr::{Expr, Extension, Join, JoinType, LogicalPlan, Subquery};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use super::node::KnnJoinNode;

#[derive(Debug, Default)]
pub(crate) struct KnnLateralJoinRule;

impl KnnLateralJoinRule {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl OptimizerRule for KnnLateralJoinRule {
    fn name(&self) -> &str {
        "knn_lateral_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DFResult<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(join) = &plan else {
            return Ok(Transformed::no(plan));
        };
        match try_rewrite_join(join)? {
            // Jump: don't re-descend into the rewritten subtree (its inputs are the a/b scans — no
            // more joins to match). Mirrors `decorrelate_lateral_join`'s `TreeNodeRecursion::Jump`.
            Some(node) => Ok(Transformed::new(
                LogicalPlan::Extension(Extension {
                    node: Arc::new(node),
                }),
                true,
                TreeNodeRecursion::Jump,
            )),
            None => Ok(Transformed::no(plan)),
        }
    }
}

/// Extract the correlated top-k kNN LATERAL pattern, or return `None` for other joins.
/// Once the correlated spine and trailing `sim()` identify a kNN join, reject
/// unsupported details with a targeted plan-time error naming the required shape.
fn try_rewrite_join(join: &Join) -> DFResult<Option<KnnJoinNode>> {
    // CROSS (= Inner + empty `on`) or LEFT lateral only — mirrors `decorrelate_lateral_join`.
    if !matches!(join.join_type, JoinType::Inner | JoinType::Left) {
        return Ok(None);
    }
    let Some((subquery, alias)) = extract_lateral_subquery(&join.right) else {
        return Ok(None);
    };
    // Must actually be correlated — else it's a plain cross join, not ours.
    if subquery.outer_ref_columns.is_empty() {
        return Ok(None);
    }
    // Recognize the correlated sim-top-k spine before issuing shape errors.
    // Unrelated lateral queries must decline silently.
    let LogicalPlan::Limit(limit) = subquery.subquery.as_ref() else {
        return Ok(None);
    };
    let LogicalPlan::Sort(sort) = limit.input.as_ref() else {
        return Ok(None);
    };
    let LogicalPlan::Projection(proj) = sort.input.as_ref() else {
        return Ok(None);
    };
    let Some(sim) = trailing_sim(&proj.expr) else {
        return Ok(None);
    };
    if !skip_is_zero(&limit.skip) {
        return plan_err!(
            "the kNN lateral join does not support OFFSET in the correlated subquery — \
             use `ORDER BY sim(...) DESC LIMIT k` with no OFFSET"
        );
    }
    let Some(k) = const_usize(&limit.fetch) else {
        return plan_err!(
            "the kNN lateral join requires a CONSTANT integer `LIMIT k` in the correlated \
             subquery (a parameter or expression can't size the top-k probe)"
        );
    };
    if sort.expr.len() != 1 {
        return plan_err!(
            "the kNN lateral join requires exactly ONE sort key — `ORDER BY sim(...) DESC` \
             (got {} keys)",
            sort.expr.len()
        );
    }
    if sort.expr[0].asc {
        return plan_err!(
            "the kNN lateral join requires `ORDER BY sim(...) DESC` (nearest-first); ASC \
             (farthest-first) has no index form"
        );
    }
    // The single DESC sort key must BE that similarity score — otherwise this is a top-k by SOME OTHER
    // column that merely also projects `sim(...)`, and rewriting it to a cosine kNN join would silently
    // reorder the result. (Without this guard `ORDER BY b.id DESC` + a projected `sim` would misfire.)
    if !sort_key_is_sim(&sort.expr[0].expr, &proj.schema, &sim) {
        return plan_err!(
            "the kNN lateral join requires the ORDER BY key to be the projected `sim(...)` \
             score itself (a top-k by another column is not a kNN)"
        );
    }
    // The sim arg carrying the outer_ref is the query side; the other is the corpus side.
    let Some((query_vec, corpus_vec)) = split_sim_args(&sim) else {
        return Ok(None);
    };
    let carried: Vec<Expr> = proj.expr[..proj.expr.len() - 1].to_vec();
    // The ONLY correlation we handle is the sim's query vector (now stripped). If ANY other outer ref
    // survives — a correlated carried column, or a correlated `WHERE b.x = a.x` below the projection —
    // decline cleanly, rather than emit a node whose corpus input can't be physically planned.
    if carried.iter().any(|e| e.contains_outer()) {
        return plan_err!(
            "the kNN lateral join supports outer-row references only INSIDE `sim(...)` — a \
             correlated carried column can't be planned; select the outer column outside the \
             subquery instead"
        );
    }
    let corpus = proj.input.as_ref().clone();
    // Decline if the CORPUS side is still correlated (e.g. a residual `WHERE b.x = a.x` below the
    // projection) — we only lift the sim's query vector; `all_out_ref_exprs` is recursive over the subtree.
    if !corpus.all_out_ref_exprs().is_empty() {
        return plan_err!(
            "the kNN lateral join supports outer-row references only inside the `sim(...)` \
             score — a correlated predicate below the projection (e.g. `WHERE b.x = a.x`) \
             can't be planned; move it to the join's ON clause"
        );
    }
    // The ON residual predicate — equi `on` pairs + the non-equi `filter` — applied AFTER the top-k
    // subquery, over the joined (query ++ nn) output (SQL `JOIN … ON` semantics: it filters the chosen
    // neighbors, it does NOT change which top-k are chosen). `ON true` / no ON → None. The predicate
    // references the query and `nn` columns directly (they're both in scope at the join), so it must NOT
    // carry an `outer_ref`; if one somehow survives, decline rather than emit an unplannable node.
    let filter = join_predicate(join);
    if filter.as_ref().is_some_and(|f| f.contains_outer()) {
        return Ok(None);
    }
    // LEFT JOIN LATERAL preserves unmatched query rows (with NULL nn.*); CROSS/INNER does not.
    let preserve_unmatched = matches!(join.join_type, JoinType::Left);
    let query = join.left.as_ref().clone();
    let schema = build_output_schema(&query, alias, &proj.schema, preserve_unmatched)?;
    Ok(Some(KnnJoinNode {
        query,
        corpus,
        query_vec,
        corpus_vec,
        carried,
        k,
        preserve_unmatched,
        filter,
        schema,
    }))
}

/// The lateral right-side matcher (mirrors DataFusion's own `extract_lateral_subquery`): a `Subquery`,
/// optionally under a `SubqueryAlias`. Returns the subquery + the alias (the `nn` qualifier).
fn extract_lateral_subquery(plan: &LogicalPlan) -> Option<(&Subquery, Option<&TableReference>)> {
    match plan {
        LogicalPlan::Subquery(sq) => Some((sq, None)),
        LogicalPlan::SubqueryAlias(sa) => match sa.input.as_ref() {
            LogicalPlan::Subquery(sq) => Some((sq, Some(&sa.alias))),
            _ => None,
        },
        _ => None,
    }
}

/// `skip` must be absent or a literal `0` (a non-zero OFFSET isn't a plain top-k).
fn skip_is_zero(skip: &Option<Box<Expr>>) -> bool {
    match skip {
        None => true,
        Some(e) => matches!(
            e.as_ref(),
            Expr::Literal(
                ScalarValue::Int64(Some(0))
                    | ScalarValue::UInt64(Some(0))
                    | ScalarValue::Int32(Some(0)),
                ..
            )
        ),
    }
}

/// Extract a constant, non-negative `k` from `Limit.fetch` (an `Option<Box<Expr>>`). A missing or
/// non-literal fetch → `None` (decline).
fn const_usize(fetch: &Option<Box<Expr>>) -> Option<usize> {
    let e = fetch.as_ref()?;
    match e.as_ref() {
        Expr::Literal(ScalarValue::Int64(Some(n)), ..) if *n >= 0 => Some(*n as usize),
        Expr::Literal(ScalarValue::UInt64(Some(n)), ..) => Some(*n as usize),
        Expr::Literal(ScalarValue::Int32(Some(n)), ..) if *n >= 0 => Some(*n as usize),
        _ => None,
    }
}

/// If the LAST projection expr is `sim(x, y)` / `similarity(x, y)` (after peeling nested aliases like
/// `similarity(..) AS "sim(..)" AS sim_score`), return that `ScalarFunction`.
fn trailing_sim(exprs: &[Expr]) -> Option<ScalarFunction> {
    let last = exprs.last()?;
    let bare = last.clone().unalias_nested().data;
    if let Expr::ScalarFunction(sf) = bare {
        if sf.func.inner().is::<crate::similarity::SimilarityUdf>() && sf.args.len() == 2 {
            return Some(sf);
        }
    }
    None
}

/// Split the sim call's two args into (query-side, corpus-side): the arg carrying the `outer_ref` is
/// the query side — strip the outer_ref so it becomes a plain column over the query schema.
fn split_sim_args(sim: &ScalarFunction) -> Option<(Expr, Expr)> {
    let (a, b) = (&sim.args[0], &sim.args[1]);
    match (a.contains_outer(), b.contains_outer()) {
        (true, false) => Some((strip_outer_reference(a.clone()), b.clone())),
        (false, true) => Some((strip_outer_reference(b.clone()), a.clone())),
        _ => None,
    }
}

/// Is the ORDER BY key the similarity score? Accept either the trailing projection column — matched by
/// IDENTITY into the projection schema (`maybe_index_of_column` is qualifier-aware and collision-proof,
/// the common `… sim(a,b) AS s … ORDER BY s DESC`) — or the raw call (`ORDER BY sim(a,b) DESC`,
/// un-aliased). Anything else is a top-k by a DIFFERENT column, so the recognized lateral shape is rejected with a targeted planning error.
fn sort_key_is_sim(sort_key: &Expr, proj_schema: &DFSchema, sim: &ScalarFunction) -> bool {
    let last = proj_schema.fields().len() - 1;
    match sort_key {
        Expr::Column(c) => proj_schema.maybe_index_of_column(c) == Some(last),
        other => {
            matches!(other.clone().unalias_nested().data, Expr::ScalarFunction(ref sf) if sf == sim)
        }
    }
}

/// Combine a join's ON into a single residual predicate over the (query ++ nn) output: each equi `on`
/// pair as an equality + the non-equi `filter`, AND-ed via DataFusion's own `conjunction` (as its
/// `decorrelate_lateral_join` sibling does). A trivial `ON true` (or no ON) → `None`. (For the correlated
/// laterals this rule matches, DF folds the whole ON into `filter` and leaves `on` empty; the `on`
/// mapping is kept defensively — an empty iterator costs nothing.)
fn join_predicate(join: &Join) -> Option<Expr> {
    let eqs = join.on.iter().map(|(l, r)| l.clone().eq(r.clone()));
    let combined = conjunction(eqs.chain(join.filter.clone()))?;
    (!is_true_literal(&combined)).then_some(combined)
}

/// A literal `TRUE` (how `… ON true` surfaces) — treated as "no residual predicate".
fn is_true_literal(e: &Expr) -> bool {
    matches!(e, Expr::Literal(ScalarValue::Boolean(Some(true)), ..))
}

/// Output schema = `query.*` (keeping their qualifiers) ++ the subquery projection's fields re-qualified
/// to the lateral `alias` (exactly what `SubqueryAlias` would have done), so a parent's `a.*` / `nn.*`
/// by-name refs resolve against this node.
fn build_output_schema(
    query: &LogicalPlan,
    alias: Option<&TableReference>,
    nn_schema: &DFSchema,
    preserve_unmatched: bool,
) -> DFResult<Arc<DFSchema>> {
    let mut fields: Vec<(Option<TableReference>, FieldRef)> = Vec::new();
    for (q, f) in query.schema().iter() {
        fields.push((q.cloned(), Arc::clone(f)));
    }
    let nn_qual = alias.cloned();
    for (_q, f) in nn_schema.iter() {
        // Re-qualify to `nn`. Under LEFT the nn.* columns can be NULL (an unmatched query row), so
        // force them nullable; under CROSS/INNER keep the projection's own nullability.
        let field: FieldRef = if preserve_unmatched {
            Arc::new(Field::clone(f).with_nullable(true))
        } else {
            Arc::new(Field::clone(f))
        };
        fields.push((nn_qual.clone(), field));
    }
    Ok(Arc::new(DFSchema::new_with_metadata(
        fields,
        HashMap::new(),
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::datatypes::DataType;
    use datafusion::logical_expr::{create_udf, ScalarUDF, Volatility};

    fn literal(value: i64) -> Expr {
        Expr::Literal(ScalarValue::Int64(Some(value)), None)
    }

    #[test]
    fn similarity_recognition_requires_chowders_udf_implementation() {
        let genuine = ScalarFunction::new_udf(
            Arc::new(ScalarUDF::new_from_impl(
                crate::similarity::SimilarityUdf::new(),
            )),
            vec![literal(1), literal(2)],
        );
        assert!(trailing_sim(&[Expr::ScalarFunction(genuine)]).is_some());

        let fake = create_udf(
            "similarity",
            vec![DataType::Int64, DataType::Int64],
            DataType::Int64,
            Volatility::Immutable,
            Arc::new(|args| Ok(args[0].clone())),
        );
        let same_named = ScalarFunction::new_udf(Arc::new(fake), vec![literal(1), literal(2)]);
        assert!(trailing_sim(&[Expr::ScalarFunction(same_named)]).is_none());
    }
}
