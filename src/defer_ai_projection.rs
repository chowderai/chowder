//! Move AI projections above an AI-independent TopK to infer only surviving rows.
//!
//! Require `fetch`: a full sort saves no inference. Cross only row/order-preserving
//! projections and aliases whose sort keys are AI-free and non-volatile. Crossed
//! expressions, including AI arguments, must be non-volatile and subquery-free except
//! for the AI nodes' synthetic volatility; see `movable_past_topk`.
//!
//! Nested queries retain `Sort → Projection(bare) → SubqueryAlias → Projection(AI)`
//! through logical optimization, so matching only an adjacent AI projection misses them.
//! Resolve keys through the entire wrapper chain. A sort depending on AI output stays
//! in place because every row must be inferred. Logical expression substitution keeps
//! schemas consistent and covers both custom operators and the bare-UDF path.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result};
use datafusion::logical_expr::{Expr, LogicalPlan, ScalarUDF, Sort, SortExpr, Volatility};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

/// The longest wrapper chain the rule will walk. Every hop is a user-written nesting level; a
/// deeper plan is a shape this rule was never designed for, and it declines rather than walk it.
const MAX_CHAIN_DEPTH: usize = 8;

/// Whether any node of `expr` is an AI scalar call, per the injected intrinsic predicate.
fn contains_ai_call(expr: &Expr, is_ai: fn(&ScalarUDF) -> bool) -> bool {
    expr.exists(|e| Ok(matches!(e, Expr::ScalarFunction(f) if is_ai(&f.func))))
        // A traversal error cannot occur for a pure predicate; stay conservative if it ever does.
        .unwrap_or(true)
}

/// Whether a projection expression may legally move from above a TopK to below-its-survivors.
///
/// The rewrite changes how many rows every crossed projection expression evaluates for (N inputs
/// → k survivors). For the AI calls that is the entire point — they are registered
/// `Volatility::Volatile` deliberately (one pinned model per call site), so the AI function
/// NODE's own volatility is exempt. Its ARGUMENTS are not: the engine evaluates argument
/// expressions to arrays before the UDF consumes them, so a volatile function or a subquery
/// inside an AI argument keeps its own evaluation-count contract — nesting it in `infer(...)`
/// does not erase it. Everything except the AI node itself must therefore be non-volatile (a
/// `random()` evaluated k times instead of N is an observable semantics change) and
/// subquery-free (subquery execution count is observable, and the decorrelation machinery owns
/// subquery placement, not this rule).
fn movable_past_topk(expr: &Expr, is_ai: fn(&ScalarUDF) -> bool) -> bool {
    let mut movable = true;
    let walked = expr.apply(|e| {
        match e {
            Expr::ScalarSubquery(_) | Expr::Exists(_) | Expr::InSubquery(_) => movable = false,
            // Exempt the AI function's own synthetic volatility, but CONTINUE into its
            // arguments — they are ordinary SQL expressions with their own semantics.
            Expr::ScalarFunction(f) if is_ai(&f.func) => {}
            Expr::ScalarFunction(f)
                if matches!(f.func.signature().volatility, Volatility::Volatile) =>
            {
                movable = false;
            }
            _ => {}
        }
        Ok(if movable {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    });
    // A traversal error cannot occur for a pure predicate; stay conservative if it ever does.
    walked.is_ok() && movable
}

/// The rule. AI-ness is INTRINSIC — decided by [`crate::session::is_ai_udf`], the same
/// registration-time fact the physical rules recognize by downcast — never by function name, so a
/// future AI function is covered here with zero changes and a user's plain UDF that happens to be
/// named `infer` is correctly ignored, matching the physical layer. The predicate is a field so
/// unit tests can mark plain stub UDFs as AI without an embedded interpreter.
#[derive(Debug)]
pub(crate) struct DeferAiProjectionRule {
    is_ai: fn(&ScalarUDF) -> bool,
}

impl DeferAiProjectionRule {
    pub(crate) fn new() -> Self {
        Self {
            is_ai: crate::session::is_ai_udf,
        }
    }
}

/// Read-only pre-scan: does the wrapper chain below a sort contain an AI projection at all?
///
/// This is the gate every plain `ORDER BY` in every query pays, so it is pure pointer-chasing
/// with zero allocation; only chains that pass it enter the key-substitution walk.
fn chain_contains_ai(mut node: &LogicalPlan, is_ai: fn(&ScalarUDF) -> bool) -> bool {
    for _ in 0..MAX_CHAIN_DEPTH {
        match node {
            LogicalPlan::Projection(proj) => {
                if proj.expr.iter().any(|e| contains_ai_call(e, is_ai)) {
                    return true;
                }
                node = proj.input.as_ref();
            }
            LogicalPlan::SubqueryAlias(alias) => node = alias.input.as_ref(),
            _ => return false,
        }
    }
    false
}

/// Map sort keys through one wrapper via `resolve` (output column → producing expression).
///
/// `Ok(None)` means a key references something the wrapper cannot prove it produces, which the
/// caller treats as "do not rewrite" — never as an error, since the un-rewritten plan is always
/// correct.
fn map_sort_keys(
    keys: &[SortExpr],
    mut resolve: impl FnMut(&Column) -> Option<Expr>,
) -> Result<Option<Vec<SortExpr>>> {
    let mut mapped = Vec::with_capacity(keys.len());
    for key in keys {
        let mut resolvable = true;
        let expr = key
            .expr
            .clone()
            .transform_up(|e| {
                if let Expr::Column(column) = &e {
                    match resolve(column) {
                        Some(replacement) => return Ok(Transformed::yes(replacement)),
                        None => resolvable = false,
                    }
                }
                Ok(Transformed::no(e))
            })?
            .data;
        if !resolvable {
            return Ok(None);
        }
        mapped.push(key.with_expr(expr));
    }
    Ok(Some(mapped))
}

impl OptimizerRule for DeferAiProjectionRule {
    fn name(&self) -> &str {
        "chowder_defer_ai_projection"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Sort(sort) = &plan else {
            return Ok(Transformed::no(plan));
        };
        // Rewrite only TopK: an unbounded sort saves no inference and may buffer wider
        // source columns. push_down_limit must run first to fuse LIMIT into fetch.
        if sort.fetch.is_none() {
            return Ok(Transformed::no(plan));
        }
        // Reject ordinary ORDER BY cheaply before cloning or rebuilding expressions.
        if !chain_contains_ai(sort.input.as_ref(), self.is_ai) {
            return Ok(Transformed::no(plan));
        }

        // Walk the sort keys down through the chain of row- and order-preserving wrappers (see
        // the module doc for why the nested-subquery chain form matters), substituting the keys
        // through each: projection outputs resolve to their (unaliased) producing expressions,
        // alias outputs re-qualify to the input schema's field at the same index.
        let mut keys: Vec<SortExpr> = sort.expr.clone();
        let mut wrappers: Vec<&LogicalPlan> = Vec::new();
        let mut node: &LogicalPlan = sort.input.as_ref();
        let mut saw_ai = false;
        loop {
            let mapped = match node {
                LogicalPlan::Projection(proj) => {
                    // Every expression this rewrite would move below the TopK must be safe to
                    // evaluate for k rows instead of N — see `movable_past_topk`.
                    if !proj.expr.iter().all(|e| movable_past_topk(e, self.is_ai)) {
                        return Ok(Transformed::no(plan));
                    }
                    saw_ai |= proj.expr.iter().any(|e| contains_ai_call(e, self.is_ai));
                    map_sort_keys(&keys, |column| {
                        // Field order in the projection schema matches `proj.expr` one-to-one.
                        proj.schema
                            .maybe_index_of_column(column)
                            .map(|index| proj.expr[index].clone().unalias())
                    })?
                }
                LogicalPlan::SubqueryAlias(alias) => {
                    let input_schema = alias.input.schema();
                    map_sort_keys(&keys, |column| {
                        alias.schema.maybe_index_of_column(column).map(|index| {
                            let (qualifier, field) = input_schema.qualified_field(index);
                            Expr::Column(Column::new(qualifier.cloned(), field.name()))
                        })
                    })?
                }
                _ => break,
            };
            let Some(mapped) = mapped else {
                return Ok(Transformed::no(plan));
            };
            keys = mapped;
            wrappers.push(node);
            node = match node {
                LogicalPlan::Projection(proj) => proj.input.as_ref(),
                LogicalPlan::SubqueryAlias(alias) => alias.input.as_ref(),
                _ => unreachable!("only wrapper nodes are walked"),
            };
            if wrappers.len() >= MAX_CHAIN_DEPTH {
                return Ok(Transformed::no(plan));
            }
        }
        if !saw_ai {
            return Ok(Transformed::no(plan));
        }
        // Every fully-resolved key must be AI-free (ordering by an AI output requires inferring
        // every row) and non-volatile (re-evaluating e.g. `random()` below the sort would
        // disagree with the projected copy).
        if keys
            .iter()
            .any(|key| contains_ai_call(&key.expr, self.is_ai) || key.expr.is_volatile())
        {
            return Ok(Transformed::no(plan));
        }

        // Rebuild: the sort (with its fetch) sinks below the whole wrapper chain, and the
        // wrappers re-stack unchanged above it. Each wrapper is row- and order-preserving, so
        // the output rows and their order are identical; only how many rows reach the AI
        // projection changes.
        let mut rebuilt = LogicalPlan::Sort(Sort {
            expr: keys,
            input: Arc::new(node.clone()),
            fetch: sort.fetch,
        });
        for wrapper in wrappers.iter().rev() {
            rebuilt = wrapper.with_new_exprs(wrapper.expressions(), vec![rebuilt])?;
        }
        Ok(Transformed::yes(rebuilt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::logical_expr::expr::ScalarFunction;
    use datafusion::logical_expr::logical_plan::builder::LogicalTableSource;
    use datafusion::logical_expr::{
        col, create_udf, lit, ColumnarValue, LogicalPlanBuilder, ScalarUDF, Volatility,
    };
    use datafusion::optimizer::OptimizerContext;

    fn stub_udf(name: &str, volatility: Volatility) -> Arc<ScalarUDF> {
        Arc::new(create_udf(
            name,
            vec![DataType::Utf8],
            DataType::Boolean,
            volatility,
            Arc::new(|_: &[ColumnarValue]| {
                Err(datafusion::common::DataFusionError::NotImplemented(
                    "plan-shape stub is never executed".to_string(),
                ))
            }),
        ))
    }

    fn scan() -> LogicalPlanBuilder {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("content", DataType::Utf8, false),
        ]);
        let source = Arc::new(LogicalTableSource::new(Arc::new(schema)));
        LogicalPlanBuilder::scan("t", source, None).expect("test scan")
    }

    fn infer_call() -> Expr {
        Expr::ScalarFunction(ScalarFunction::new_udf(
            stub_udf("infer", Volatility::Immutable),
            vec![col("content")],
        ))
    }

    /// Production decides AI-ness intrinsically via `is_ai_udf` (registration metadata); these
    /// plan-shape tests use plain `create_udf` stubs, so they inject a name matcher instead. The
    /// real predicate is exercised end to end by `tests/engine/test_ai_sort_defer.py`, whose
    /// engine registers the genuine AI UDFs.
    fn stub_is_ai(func: &ScalarUDF) -> bool {
        func.name() == "infer"
    }

    fn rewrite(plan: LogicalPlan) -> Transformed<LogicalPlan> {
        DeferAiProjectionRule { is_ai: stub_is_ai }
            .rewrite(plan, &OptimizerContext::new())
            .expect("rewrite")
    }

    #[test]
    fn hoists_ai_projection_above_an_id_sort_and_keeps_the_fetch() {
        let plan = scan()
            .project(vec![infer_call().alias("pred"), col("id")])
            .expect("project")
            .sort_with_limit(vec![col("id").sort(true, false)], Some(120))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(rewritten.transformed);
        let LogicalPlan::Projection(proj) = &rewritten.data else {
            panic!(
                "projection must be on top after the swap: {}",
                rewritten.data
            );
        };
        let LogicalPlan::Sort(sort) = proj.input.as_ref() else {
            panic!("sort must sit below the AI projection: {}", rewritten.data);
        };
        assert_eq!(
            sort.fetch,
            Some(120),
            "the TopK fetch must survive the swap"
        );
        assert_eq!(sort.expr.len(), 1);
        assert_eq!(
            sort.expr[0].expr,
            col("t.id"),
            "sort key resolves to the base column"
        );
        assert!(
            matches!(sort.input.as_ref(), LogicalPlan::TableScan(_)),
            "sort must consume the projection's former input"
        );
    }

    #[test]
    fn leaves_a_sort_on_the_ai_output_alone() {
        let plan = scan()
            .project(vec![infer_call().alias("pred"), col("id")])
            .expect("project")
            .sort_with_limit(vec![col("pred").sort(true, false)], Some(10))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "ordering BY the AI output needs every row inferred"
        );
    }

    #[test]
    fn leaves_a_volatile_sort_key_alone() {
        let random = Expr::ScalarFunction(ScalarFunction::new_udf(
            stub_udf("random_bool", Volatility::Volatile),
            vec![col("content")],
        ));
        let plan = scan()
            .project(vec![infer_call().alias("pred"), random.alias("r")])
            .expect("project")
            .sort_with_limit(vec![col("r").sort(true, false)], Some(10))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "re-evaluating a volatile key below the sort would disagree with the projected copy"
        );
    }

    #[test]
    fn ignores_sorts_over_ai_free_projections() {
        let plan = scan()
            .project(vec![col("content"), col("id")])
            .expect("project")
            .sort_with_limit(vec![col("id").sort(true, false)], Some(10))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "plain projections keep DataFusion's stock shape"
        );
    }

    #[test]
    fn hoists_when_the_sort_key_is_a_projected_expression_over_base_columns() {
        // ORDER BY a computed-but-cheap key: substitution rebuilds it below the sort.
        let plan = scan()
            .project(vec![
                infer_call().alias("pred"),
                (col("id") + lit(1_i64)).alias("shifted"),
            ])
            .expect("project")
            .sort_with_limit(vec![col("shifted").sort(false, true)], Some(7))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(rewritten.transformed);
        let LogicalPlan::Projection(proj) = &rewritten.data else {
            panic!("projection on top: {}", rewritten.data);
        };
        let LogicalPlan::Sort(sort) = proj.input.as_ref() else {
            panic!("sort below: {}", rewritten.data);
        };
        assert_eq!(sort.expr[0].expr, col("t.id") + lit(1_i64));
        assert!(
            !sort.expr[0].asc && sort.expr[0].nulls_first,
            "direction survives"
        );
    }

    #[test]
    fn hoists_through_a_subquery_alias_chain() {
        // The nested-subquery shape: Sort → Projection(bare) → SubqueryAlias → Projection(AI).
        // The alias survives the whole logical optimizer, so the rule must walk the chain.
        let plan = scan()
            .project(vec![col("id"), infer_call().alias("pred")])
            .expect("inner project")
            .alias("sub")
            .expect("alias")
            .project(vec![col("sub.pred"), col("sub.id")])
            .expect("outer project")
            .sort_with_limit(vec![col("sub.id").sort(true, false)], Some(2))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(rewritten.transformed, "the chain shape must hoist");
        let LogicalPlan::Projection(outer) = &rewritten.data else {
            panic!("outer projection on top: {}", rewritten.data);
        };
        let LogicalPlan::SubqueryAlias(alias) = outer.input.as_ref() else {
            panic!("alias below the outer projection: {}", rewritten.data);
        };
        let LogicalPlan::Projection(inner) = alias.input.as_ref() else {
            panic!("AI projection below the alias: {}", rewritten.data);
        };
        assert!(inner.expr.iter().any(|e| contains_ai_call(e, stub_is_ai)));
        let LogicalPlan::Sort(sort) = inner.input.as_ref() else {
            panic!("sort must sink below the AI projection: {}", rewritten.data);
        };
        assert_eq!(sort.fetch, Some(2));
        assert_eq!(
            sort.expr[0].expr,
            col("t.id"),
            "the key re-qualifies from sub.id to the base column"
        );
        assert!(
            matches!(sort.input.as_ref(), LogicalPlan::TableScan(_)),
            "sort consumes the original scan"
        );
    }

    #[test]
    fn declines_when_the_alias_chain_ends_at_an_ai_sort_key() {
        let plan = scan()
            .project(vec![col("id"), infer_call().alias("pred")])
            .expect("inner project")
            .alias("sub")
            .expect("alias")
            .project(vec![col("sub.pred"), col("sub.id")])
            .expect("outer project")
            .sort_with_limit(vec![col("sub.pred").sort(true, false)], Some(2))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "ordering by the AI output through an alias still needs every row inferred"
        );
    }

    #[test]
    fn declines_a_full_sort_without_a_fetch() {
        let plan = scan()
            .project(vec![infer_call().alias("pred"), col("id")])
            .expect("project")
            .sort(vec![col("id").sort(true, false)])
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(!rewritten.transformed, "only a TopK earns the rewrite");
    }

    #[test]
    fn declines_when_a_crossed_projection_carries_a_volatile_expression() {
        // The sort key (`id`) is fine — the hazard is the OTHER projected expression: moving a
        // volatile call below TopK evaluates it for k rows instead of N, an observable change.
        let volatile = Expr::ScalarFunction(ScalarFunction::new_udf(
            stub_udf("random_flag", Volatility::Volatile),
            vec![col("content")],
        ));
        let plan = scan()
            .project(vec![
                infer_call().alias("pred"),
                volatile.alias("r"),
                col("id"),
            ])
            .expect("project")
            .sort_with_limit(vec![col("id").sort(true, false)], Some(2))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "a volatile non-AI projection expression must pin the stock shape"
        );
    }

    #[test]
    fn declines_when_a_crossed_projection_contains_a_subquery() {
        use datafusion::logical_expr::Subquery;

        let inner = scan()
            .project(vec![col("id")])
            .expect("inner")
            .build()
            .expect("build");
        let subquery = Expr::ScalarSubquery(Subquery {
            subquery: Arc::new(inner),
            outer_ref_columns: vec![],
            spans: Default::default(),
        });
        let plan = scan()
            .project(vec![
                infer_call().alias("pred"),
                subquery.alias("s"),
                col("id"),
            ])
            .expect("project")
            .sort_with_limit(vec![col("id").sort(true, false)], Some(2))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "subquery execution count is observable; placement belongs to decorrelation"
        );
    }

    #[test]
    fn a_volatile_ai_function_with_safe_arguments_still_rewrites() {
        // Production registers infer/embed Volatility::Volatile deliberately; the AI NODE's own
        // volatility must not block the rewrite. This is the guard against the naive
        // `expr.is_volatile()` implementation, which would disable the rule entirely.
        let volatile_infer = Expr::ScalarFunction(ScalarFunction::new_udf(
            stub_udf("infer", Volatility::Volatile),
            vec![col("content")],
        ));
        let plan = scan()
            .project(vec![volatile_infer.alias("pred"), col("id")])
            .expect("project")
            .sort_with_limit(vec![col("id").sort(true, false)], Some(2))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            rewritten.transformed,
            "the AI function's own synthetic volatility must not pin the stock shape"
        );
    }

    #[test]
    fn declines_when_an_ai_argument_is_volatile() {
        // Arguments are evaluated by the engine BEFORE the UDF consumes them; nesting a volatile
        // call inside infer(...) does not erase its evaluation-count contract.
        let volatile_arg = Expr::ScalarFunction(ScalarFunction::new_udf(
            stub_udf("log_and_return", Volatility::Volatile),
            vec![col("content")],
        ));
        let infer_over_volatile = Expr::ScalarFunction(ScalarFunction::new_udf(
            stub_udf("infer", Volatility::Volatile),
            vec![volatile_arg],
        ));
        let plan = scan()
            .project(vec![infer_over_volatile.alias("pred"), col("id")])
            .expect("project")
            .sort_with_limit(vec![col("id").sort(true, false)], Some(2))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "a volatile expression inside an AI argument keeps its own volatility contract"
        );
    }

    #[test]
    fn declines_when_an_ai_argument_contains_a_subquery() {
        use datafusion::logical_expr::Subquery;

        let inner = scan()
            .project(vec![col("content")])
            .expect("inner")
            .build()
            .expect("build");
        let subquery_arg = Expr::ScalarSubquery(Subquery {
            subquery: Arc::new(inner),
            outer_ref_columns: vec![],
            spans: Default::default(),
        });
        let infer_over_subquery = Expr::ScalarFunction(ScalarFunction::new_udf(
            stub_udf("infer", Volatility::Volatile),
            vec![subquery_arg],
        ));
        let plan = scan()
            .project(vec![infer_over_subquery.alias("pred"), col("id")])
            .expect("project")
            .sort_with_limit(vec![col("id").sort(true, false)], Some(2))
            .expect("sort")
            .build()
            .expect("build");

        let rewritten = rewrite(plan);
        assert!(
            !rewritten.transformed,
            "a subquery does not become exempt by hiding inside an AI argument"
        );
    }
}
