//! Additive SQL conveniences over DataFusion, shared by execution and EXPLAIN.
//!
//! [`plan_query`] parses once and must never silently change stock-valid SQL results.
//! A convenience may make a failing query valid; queries that engage none plan as stock.
//!
//! Name resolution lives in DataFusion's binder, never in a rewrite here. Chowder's vendored
//! `datafusion-sql` (vendor/datafusion-sql, blocks marked `CHOWDER PATCH`) resolves:
//! - lateral SELECT aliases in WHERE and in later SELECT items, only where no column, outer
//!   column or relation of that name exists (the alias expression is planned in place);
//! - nested fields on correlated/LATERAL outer columns (`a.emb.output`), at any depth;
//! - dot field access on expression results (`embed(c).output`), keys normalized like
//!   identifiers.
//!
//! The passes here are syntax transports for `infer`'s type argument:
//! - Pass 0: transport bare compound/fixed-array infer types through the SQL parser.
//! - Pass 4: lower bare scalar infer type arguments on the AST.
//!
//! [`build_query_plan`] runs Pass 0, parses, runs Pass 4, canonicalizes infer schema
//! arguments, then plans once.

use std::borrow::Cow;
use std::ops::ControlFlow;
use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::logical_plan::{DdlStatement, DescribeTable};
use datafusion::logical_expr::utils::{expand_qualified_wildcard, expand_wildcard};
use datafusion::logical_expr::{Expr as LogicalExpr, LogicalPlan};
use datafusion::prelude::{DataFrame, SessionContext};
use datafusion::sql::parser::{CopyToSource, Statement as DFStatement};
use datafusion::sql::sqlparser::ast::{
    visit_expressions_mut, DescribeAlias, Expr, FunctionArg, FunctionArgExpr, FunctionArguments,
    ObjectName, Statement as SqlStatement, Value,
};
use datafusion::sql::sqlparser::dialect::{dialect_from_str, Dialect, GenericDialect};
use datafusion::sql::sqlparser::parser::Parser;
use datafusion::sql::sqlparser::tokenizer::{Location, Token, TokenWithSpan, Tokenizer};

use crate::ai::schema::{
    canonicalize_infer_schema_spec, validate_infer_type_tokens, INFER_SCALAR_TYPE_KEYWORDS,
};

/// The statement the dialect passes target, seeing THROUGH a textual `EXPLAIN` wrapper: DataFusion parses
/// `EXPLAIN <query>` as its OWN `DFStatement::Explain` variant (NOT `Statement(SqlStatement::Explain)`), so
/// without this every convenience would silently skip `EXPLAIN …` — and EXPLAIN would not reflect what
/// actually runs. Recurses through a (degenerate) nested `EXPLAIN EXPLAIN …`.
fn planning_target_mut(stmt: &mut DFStatement) -> &mut DFStatement {
    match stmt {
        DFStatement::Explain(e) => planning_target_mut(e.statement.as_mut()),
        other => other,
    }
}

/// Visit every expression the statement plans, wherever DataFusion's parser put the query:
/// a SQL statement (SELECT, CTAS, INSERT … SELECT, CREATE VIEW, …) or the query of
/// `COPY (query) TO …`, which DataFusion parses as its own `DFStatement::CopyTo`. Without the
/// COPY arm, `COPY (q) TO …` would plan `q` without the passes the bare `q` gets.
fn visit_planned_expressions_mut<F>(stmt: &mut DFStatement, visit: F)
where
    F: FnMut(&mut Expr) -> ControlFlow<()>,
{
    match planning_target_mut(stmt) {
        DFStatement::Statement(statement) => {
            let _ = visit_expressions_mut(statement.as_mut(), visit);
        }
        DFStatement::CopyTo(copy) => {
            if let CopyToSource::Query(query) = &mut copy.source {
                let _ = visit_expressions_mut(query.as_mut(), visit);
            }
        }
        _ => {}
    }
}

/// Whether a function name names Chowder's `infer` — exactly DataFusion's function-name rule:
/// `sql_function_to_expr` resolves a one-part name with `utils::normalize_ident`, which
/// lower-cases an unquoted name UNCONDITIONALLY (`enable_ident_normalization` governs column and
/// relation names, not function names) and keeps a quoted name verbatim, then looks it up exactly.
/// So `infer`, `INFER`, `Infer` and `"infer"` all name the UDF in every session; `"INFER"` never
/// does. Every infer pass uses this one rule, so the sugar follows the name, not its spelling.
fn names_infer(value: &str, quoted: bool) -> bool {
    if quoted {
        value == "infer"
    } else {
        value.eq_ignore_ascii_case("infer")
    }
}

fn function_names_infer(name: &ObjectName) -> bool {
    name.0.len() == 1
        && name.0[0]
            .as_ident()
            .is_some_and(|ident| names_infer(&ident.value, ident.quote_style.is_some()))
}

/// A planned query plus metadata that must be captured before DataFusion executes statement
/// plans. `execute_logical_plan` eagerly applies DDL and session commands and returns an empty
/// relational DataFrame, so inspecting only that returned DataFrame loses whether replay is safe.
pub(crate) struct PlannedQuery {
    pub(crate) dataframe: DataFrame,
    pub(crate) read_only: bool,
    pub(crate) composable: bool,
}

/// Whether a plan is a read-only, reusable `Relation` rather than a single-use `StatementResult`.
/// Classify the built DataFusion plan rather than SQL text so comments, CTEs, dialect rewrites, and
/// future statement syntax cannot bypass the public invariant. `EXPLAIN ANALYZE` is also a
/// statement result: unlike plain `EXPLAIN`, it executes its input.
fn logical_is_read_only(plan: &LogicalPlan) -> bool {
    !plan
        .exists(|node| {
            Ok(matches!(
                node,
                LogicalPlan::Statement(_)
                    | LogicalPlan::Analyze(_)
                    | LogicalPlan::Dml(_)
                    | LogicalPlan::Ddl(_)
                    | LogicalPlan::Copy(_)
            ))
        })
        .unwrap_or(false)
}

/// Whether a read-only plan is a table-shaped relation that can be nested below another query.
/// `EXPLAIN` is safe to inspect and rerun, but DataFusion requires it at the root of a plan, so it
/// must not be exposed through a view. Keep this independent from `logical_is_read_only`: execution
/// safety and relational composability are different contracts.
fn logical_is_composable(plan: &LogicalPlan, read_only: bool) -> bool {
    read_only
        && !plan
            .exists(|node| Ok(matches!(node, LogicalPlan::Explain(_))))
            .unwrap_or(false)
}

async fn execute_plan(ctx: &SessionContext, plan: LogicalPlan) -> DFResult<PlannedQuery> {
    let read_only = logical_is_read_only(&plan);
    // Reuse the safety classification above instead of walking a potentially deep composed plan
    // twice before checking its independent root-shape constraint.
    let composable = logical_is_composable(&plan, read_only);
    // Classified as the statement it was: a `RESET chowder.*` stays a statement result.
    let plan = reset_chowder_option(ctx, plan)?;
    let dataframe = ctx.execute_logical_plan(plan).await?;
    Ok(PlannedQuery {
        dataframe,
        read_only,
        composable,
    })
}

/// `SHOW chowder.<key>`: DataFusion answers `SHOW` only from `information_schema`, which Chowder
/// sessions do not enable, so a Chowder option is answered here with the `(name, value)` row a
/// `SHOW` returns. `None` for every other statement, which plans unchanged.
fn show_chowder_option(
    state: &datafusion::execution::session_state::SessionState,
    stmt: &DFStatement,
) -> DFResult<Option<LogicalPlan>> {
    use datafusion::logical_expr::{lit, LogicalPlanBuilder};
    use datafusion::sql::sqlparser::ast::Statement;
    let DFStatement::Statement(statement) = stmt else {
        return Ok(None);
    };
    let Statement::ShowVariable { variable } = statement.as_ref() else {
        return Ok(None);
    };
    let name = variable
        .iter()
        .map(|ident| ident.value.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(".");
    if !name.starts_with("chowder.") {
        return Ok(None);
    }
    let entry = state
        .config_options()
        .extensions
        .get::<datafusion::sql::chowder::ChowderSqlOptions>()
        .and_then(|options| {
            use datafusion::common::config::ExtensionOptions;
            options
                .entries()
                .into_iter()
                .find(|entry| entry.key == name)
        })
        .ok_or_else(|| {
            datafusion::common::DataFusionError::Configuration(format!("unknown option {name}"))
        })?;
    let value = lit(datafusion::common::ScalarValue::Utf8(entry.value));
    LogicalPlanBuilder::values(vec![vec![lit(name), value]])?
        .project(vec![
            datafusion::logical_expr::col("column1").alias("name"),
            datafusion::logical_expr::col("column2").alias("value"),
        ])?
        .build()
        .map(Some)
}

/// `RESET chowder.<key>`: DataFusion resets only its own `datafusion.` namespace, so a Chowder
/// option is reset here, on the session, and the statement becomes the empty result a `RESET`
/// returns. Every other plan is returned unchanged.
fn reset_chowder_option(ctx: &SessionContext, plan: LogicalPlan) -> DFResult<LogicalPlan> {
    use datafusion::logical_expr::{LogicalPlanBuilder, Statement};
    let LogicalPlan::Statement(Statement::ResetVariable(reset)) = &plan else {
        return Ok(plan);
    };
    let variable = reset.variable.to_ascii_lowercase();
    let Some(key) = variable.strip_prefix("chowder.") else {
        return Ok(plan);
    };
    {
        let state = ctx.state_ref();
        let mut state = state.write();
        let options = state.config_mut().options_mut();
        match options
            .extensions
            .get_mut::<datafusion::sql::chowder::ChowderSqlOptions>()
        {
            Some(chowder) => chowder.reset(key)?,
            None => {
                return Err(datafusion::common::DataFusionError::Configuration(format!(
                    "unknown option {variable}"
                )))
            }
        }
    }
    LogicalPlanBuilder::empty(false).build()
}

/// Lower the parse tree to a logical plan without execution, for `build_query_plan`.
/// Keep this boundary separate from `execute_logical_plan`, which can execute DDL/DML side
/// effects: planning a CTAS must not create its table or repeat the statement's side effects.
async fn build_plan(ctx: &SessionContext, stmt: DFStatement) -> DFResult<LogicalPlan> {
    // DataFusion's DESCRIBE query snapshots the schema during SQL planning and
    // discards the input plan. Keep the query until Chowder's rewrites have run.
    let (stmt, describe_query) = match stmt {
        DFStatement::Statement(statement) => match *statement {
            SqlStatement::Explain {
                describe_alias: DescribeAlias::Describe | DescribeAlias::Desc,
                statement,
                ..
            } if matches!(statement.as_ref(), SqlStatement::Query(_)) => {
                (DFStatement::Statement(statement), true)
            }
            statement => (DFStatement::Statement(Box::new(statement)), false),
        },
        stmt => (stmt, false),
    };
    let state = ctx.state();
    let plan = state.statement_to_plan(stmt).await?;
    // Logical pass (UNoptimized plan, before projection pushdown): lower `neighbors()`'s mandatory
    // projection arg (`*` or `(columns)`) to the flat relation columns it names. This (a) resolves
    // the `*` wildcard, which the physical planner can't handle, and (b) makes those columns
    // referenced so pushdown keeps them on the scan for `KnnGraphExec` to nest. A no-op for every
    // non-`neighbors` query. Then establish self-kNN relation boundaries before
    // the analyzer/optimizer can treat the placeholders as row-local functions.
    let plan = crate::knn::lower_self_knn(expand_neighbors_projection(plan)?)?;
    if describe_query {
        return Ok(LogicalPlan::DescribeTable(DescribeTable {
            schema: Arc::new(plan.schema().as_arrow().clone()),
            output_schema: Arc::new(LogicalPlan::describe_schema().try_into()?),
        }));
    }
    Ok(plan)
}

fn is_neighbors_function(function: &ScalarFunction) -> bool {
    function.func.inner().is::<crate::knn::NeighborsUdf>()
}

fn is_struct_function(function: &ScalarFunction) -> bool {
    function
        .func
        .inner()
        .is::<datafusion::functions::core::r#struct::StructFunc>()
}

/// Resolve the `neighbors()` projection arg to the relation columns to nest, against `input` (the
/// node's single input): `*` / `t.*` → the columns DataFusion's own wildcard expansion gives
/// (`expand_wildcard` / `expand_qualified_wildcard`): `t.*` carries exactly `t`'s columns, and `*`
/// carries every column of the node's input with DataFusion's USING-join dedup — including its
/// plan-wide `using_columns()` quirk, so a USING join inside a subquery drops an outer key exactly as
/// stock `SELECT *` does. Unlike `SELECT *`, the input is the node `neighbors()` sits in, so beside
/// a window or aggregate in the same SELECT, `*` also nests those computed columns (e.g.
/// `row_number() OVER ()`); see tests/engine/test_dialect_small_passes.py;
/// `(a, b)` (a `struct` tuple) / a bare column → those columns. Errors on a computed projection
/// (v1 carries columns only).
#[allow(deprecated)] // LogicalExpr::Wildcard: DataFusion migration deferred (issue #7765)
fn neighbors_nest_columns(proj: &LogicalExpr, input: &LogicalPlan) -> DFResult<Vec<LogicalExpr>> {
    match proj {
        LogicalExpr::Wildcard { qualifier, options } => {
            if options.replace.is_some() || options.rename.is_some() || options.ilike.is_some() {
                return Err(exec_datafusion_err!(
                    "neighbors()'s `*` projection carries columns as they are; REPLACE, RENAME and \
                     ILIKE options are not supported there — name the columns instead, \
                     `(col, ...)`"
                ));
            }
            match qualifier {
                None => expand_wildcard(input.schema(), input, Some(options.as_ref())),
                Some(qualifier) => {
                    expand_qualified_wildcard(qualifier, input.schema(), Some(options.as_ref()))
                }
            }
        }
        LogicalExpr::Column(_) => Ok(vec![proj.clone()]),
        // `(a, b)` parses to a `struct` call; carry its column args.
        LogicalExpr::ScalarFunction(sf) if is_struct_function(sf) => sf
            .args
            .iter()
            .map(|a| match a {
                LogicalExpr::Column(_) => Ok(a.clone()),
                other => Err(exec_datafusion_err!(
                    "neighbors() projection must be columns, e.g. `(id, title)`; got `{other}`"
                )),
            })
            .collect(),
        other => Err(exec_datafusion_err!(
            "neighbors()'s projection arg must be `*` (the whole row) or `(col, ...)`; got `{other}`"
        )),
    }
}

/// See [`build_plan`]. Lowers each `neighbors(embedding, k, <projection>)` to
/// `neighbors(embedding, k, col1, col2, …)` — the relation columns the projection names — so the
/// `*`/`(cols)` is gone before physical planning and pushdown keeps those columns. A missing
/// projection arg is a clear error (it's mandatory).
///
/// It runs over EVERY single-input node's expressions (`map_expressions`), not just a `Projection`:
/// `neighbors()` composes inside an aggregate arg (`array_agg(neighbors(…))`), a sort key, etc.,
/// which live in non-`Projection` logical nodes. Lowering changes the rewritten expr's schema NAME
/// (its args differ), which the parent node references — so we hold it stable with
/// `Expr::alias_if_changed` (DataFusion's own idiom for name-preserving expr rewrites), then
/// `recompute_schema()` so `neighbors`' concrete type (from `return_field_from_args` on the now-flat
/// args) propagates up. A bare column arg (`neighbors(emb, k, id)`) needs no lowering.
/// [`reject_unexpanded_neighbors`] is the clean-error net for a position `map_expressions` can't
/// reach — a JOIN condition with ambiguous relation ownership. Scalar subqueries recurse
/// through `map_subqueries`.
fn expand_neighbors_projection(plan: LogicalPlan) -> DFResult<LogicalPlan> {
    expand_neighbors_in_plan(plan).map(|result| result.data)
}

fn expand_neighbors_in_plan(plan: LogicalPlan) -> DFResult<Transformed<LogicalPlan>> {
    // Track input changes explicitly so parents such as UNNEST can refresh their
    // schemas even when they contain no neighbors() call themselves.
    let children = plan.map_children(expand_neighbors_in_plan)?;
    let subqueries = children.data.map_subqueries(expand_neighbors_in_plan)?;
    let input_changed = children.transformed || subqueries.transformed;
    let node = subqueries.data;

    // A join's two input schemas make `*` ambiguous.
    let mapped = if node.inputs().len() != 1 {
        for e in node.expressions() {
            reject_unexpanded_neighbors(&e)?;
        }
        Transformed::no(node)
    } else {
        let input = node.inputs()[0].clone();
        node.map_expressions(|e| {
            let original_name = e.name_for_alias()?;
            let t = expand_neighbors_in_expr(e, &input)?;
            if t.transformed {
                // Keep the expr's schema name stable so the parent's by-name ref stays valid.
                Ok(Transformed::yes(t.data.alias_if_changed(original_name)?))
            } else {
                Ok(t)
            }
        })?
    };
    if mapped.transformed || input_changed {
        Ok(Transformed::yes(mapped.data.recompute_schema()?))
    } else {
        Ok(Transformed::no(mapped.data))
    }
}

/// Lower every `neighbors(embedding, k, <projection>)` call inside `expr` to
/// `neighbors(embedding, k, col1, …)`, resolving `*`/`(cols)` against `input`. Non-neighbors
/// exprs (and already-flat ≥4-arg calls) pass through; a 2-arg call (no projection) is a clear error.
fn expand_neighbors_in_expr(
    expr: LogicalExpr,
    input: &LogicalPlan,
) -> DFResult<Transformed<LogicalExpr>> {
    expr.transform_down(|inner| {
        let LogicalExpr::ScalarFunction(sf) = &inner else {
            return Ok(Transformed::no(inner));
        };
        if !is_neighbors_function(sf) {
            return Ok(Transformed::no(inner));
        }
        match sf.args.len() {
            3 => {}
            2 => {
                return Err(exec_datafusion_err!(
                    "neighbors(embedding, k, <projection>) needs a projection argument naming the \
                     columns to carry — `*` for the whole row, or `(col, ...)` for a subset"
                ));
            }
            _ => return Ok(Transformed::no(inner)),
        }
        let nest = neighbors_nest_columns(&sf.args[2], input)?;
        let mut args = sf.args[..2].to_vec();
        args.extend(nest);
        Ok(Transformed::yes(LogicalExpr::ScalarFunction(
            ScalarFunction::new_udf(sf.func.clone(), args),
        )))
    })
}

/// Safety net for [`expand_neighbors_projection`]: a `neighbors()` still carrying an un-expanded
/// `*`/`(cols)` arg (arg 3 isn't a bare column) sits where `map_expressions` couldn't reach it — a
/// JOIN condition with ambiguous relation ownership. Scalar subqueries recurse
/// through `map_subqueries`. Reject with a clear message rather than
/// let a `Wildcard`/`struct(...)` reach physical planning as an opaque error.
fn reject_unexpanded_neighbors(expr: &LogicalExpr) -> DFResult<()> {
    expr.apply(|inner| {
        if let LogicalExpr::ScalarFunction(sf) = inner {
            if is_neighbors_function(sf)
                && sf.args.len() == 3
                && !matches!(sf.args[2], LogicalExpr::Column(_))
            {
                return Err(exec_datafusion_err!(
                    "neighbors()'s `*`/`(cols)` projection arg can't be resolved in this position (a \
                     join condition or a scalar subquery); carry a single bare column \
                     `neighbors(emb, k, id)`, or move the call into a SELECT projection / subquery"
                ));
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .map(|_| ())
}

// Lower infer’s bare type word on the AST: Expr::Function is distinct from a
// relation’s column alias list, although both look like infer(a,b,BOOL) in text.
// Compound/postfix types require Pass 0 because they are not expression syntax.

/// The bare SCALAR type words `infer`'s 3rd argument may be spelled with — the leaf keywords of the
/// supported inference subset, which parse as a plain identifier in argument position and so can
/// be lowered on the AST. Compound and postfix types use the raw-text type transport pass.
///
/// Lower `infer`'s bare scalar type argument (`BOOL`, `TEXT`, `INT`, …) to the Utf8 literal the UDF
/// reads.
///
/// Applies at every depth (`visit_expressions_mut` walks subqueries and CTE bodies), and only to the
/// 3rd argument of a 3- or 4-argument call named `infer` — arity the UDF signature requires anyway,
/// so a wrong-arity call keeps the error it already had. Being AST-scoped to `Expr::Function` is
/// what makes lowering a bare IDENTIFIER safe: a CTE column alias (`WITH infer(a, b, BOOL) AS …`)
/// and a table alias are different node types, so neither is touched.
fn lower_infer_scalar_type_arg(stmt: &mut DFStatement) {
    visit_planned_expressions_mut(stmt, |e| {
        if let Expr::Function(f) = e {
            if function_names_infer(&f.name) {
                if let FunctionArguments::List(list) = &mut f.args {
                    if matches!(list.args.len(), 3 | 4) {
                        if let FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Identifier(id))) =
                            &mut list.args[2]
                        {
                            // Unquoted only: a quoted `"BOOL"` is the caller naming an identifier,
                            // exactly as elsewhere in this module.
                            if id.quote_style.is_none()
                                && INFER_SCALAR_TYPE_KEYWORDS
                                    .iter()
                                    .any(|w| id.value.eq_ignore_ascii_case(w))
                            {
                                let spelling = id.value.clone();
                                list.args[2] = FunctionArg::Unnamed(FunctionArgExpr::Expr(
                                    Expr::Value(Value::SingleQuotedString(spelling).into()),
                                ));
                            }
                        }
                    }
                }
            }
        }
        ControlFlow::<()>::Continue(())
    });
}

/// Resolve the schema literal under the session's identifier policy before DataFusion asks the
/// generic UDF for its return field. `ReturnFieldArgs` does not carry `ConfigOptions`, so deferring
/// this decision into the UDF would make initial field resolution disagree with the same session's
/// `CAST` and struct access. Canonicalizing every literal also deduplicates spelling aliases in the
/// bounded schema cache without changing the public SQL grammar.
fn canonicalize_infer_schema_args(
    stmt: &mut DFStatement,
    normalize_identifiers: bool,
) -> DFResult<()> {
    let mut failure = None;
    visit_planned_expressions_mut(stmt, |expr| {
        if failure.is_some() {
            return ControlFlow::<()>::Break(());
        }
        let Expr::Function(function) = expr else {
            return ControlFlow::Continue(());
        };
        if !function_names_infer(&function.name) {
            return ControlFlow::Continue(());
        }
        let FunctionArguments::List(arguments) = &mut function.args else {
            return ControlFlow::Continue(());
        };
        if !matches!(arguments.args.len(), 3 | 4) {
            return ControlFlow::Continue(());
        }
        let FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Value(value))) =
            &mut arguments.args[2]
        else {
            return ControlFlow::Continue(());
        };
        let Value::SingleQuotedString(spec) = &mut value.value else {
            return ControlFlow::Continue(());
        };
        match canonicalize_infer_schema_spec(spec, normalize_identifiers) {
            Ok(canonical) => *spec = canonical,
            Err(error) => failure = Some(exec_datafusion_err!("infer schema: {error}")),
        }
        ControlFlow::Continue(())
    });
    failure.map_or(Ok(()), Err)
}

/// Plan `query`: the session's single planning entry — `ChowderSession::{sql,
/// physical_plan_string}` all come through here so execution and EXPLAIN agree.
pub(crate) async fn plan_query(
    ctx: &SessionContext,
    query: &str,
    execution: &Arc<crate::query_cancel::QueryCancellation>,
    on_eager_execution: impl FnOnce() -> DFResult<()> + Send,
) -> DFResult<PlannedQuery> {
    let plan = crate::sql_types::normalize_describe(build_query_plan(ctx, query).await?)?;
    if matches!(&plan, LogicalPlan::Ddl(DdlStatement::CreateMemoryTable(_))) {
        on_eager_execution()?;
        // DataFusion collects CTAS inside execute_logical_plan, before Chowder
        // receives a DataFrame. Bind its runtime here and retain the shared catalog.
        let state = crate::session::prepare_query_state(ctx.state(), execution);
        let runtime = execution.stores.bind_runtime(state.runtime_env());
        let planner = Arc::new(crate::session::CtasPlanner::new(&state));
        let session_id = state.session_id().to_owned();
        let state =
            datafusion::execution::session_state::SessionStateBuilder::new_from_existing(state)
                .with_session_id(session_id)
                .with_query_planner(planner)
                .with_runtime_env(runtime)
                .build();
        // There is no query stream yet to convert native operator panics into execution errors.
        let ctx = SessionContext::new_with_state(state);
        return futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(execute_plan(
            &ctx, plan,
        )))
        .await
        .unwrap_or_else(|payload| Err(crate::execution_boundary::panic_error(payload.as_ref())));
    }
    execute_plan(ctx, plan).await
}

/// The pure query planner: every Chowder dialect pass runs here, then the statement is planned once.
async fn build_query_plan(ctx: &SessionContext, query: &str) -> DFResult<LogicalPlan> {
    let state = ctx.state();
    let parser_options = &state.config_options().sql_parser;
    let normalize_identifiers = parser_options.enable_ident_normalization;
    // Pass 0 (raw text): transport infer's bare compound/fixed-array SQL type as a string constant
    // before the expression parser sees it, tokenizing exactly as the session's parser will.
    // A borrowed no-op otherwise.
    let query = desugar_infer_schema(query, session_dialect(&parser_options.dialect)?.as_ref())?;
    let mut stmt = state.sql_to_statement(query.as_ref(), &parser_options.dialect)?;
    if let Some(plan) = show_chowder_option(&state, &stmt)? {
        return Ok(plan);
    }
    // Pass 4: lower bare infer type words on the AST, where alias lists are distinct.
    lower_infer_scalar_type_arg(&mut stmt);
    canonicalize_infer_schema_args(&mut stmt, normalize_identifiers)?;
    build_plan(ctx, stmt).await
}

/// The sqlparser dialect the session parses with (`datafusion.sql_parser.dialect`), with
/// DataFusion's own error for an unknown name.
pub(crate) fn session_dialect(
    dialect: &datafusion::common::config::Dialect,
) -> DFResult<Box<dyn Dialect>> {
    dialect_from_str(dialect).ok_or_else(|| {
        datafusion::common::plan_datafusion_err!("Unsupported SQL dialect: {dialect}")
    })
}

// ── Pass 0: transport infer's bare SQL type argument as a string constant ─────
//
// Function arguments are expression positions, not type positions. Canonical compound types such
// as `STRUCT<a VARCHAR, b INT>` therefore cannot reach the UDF unchanged. This pass identifies the
// third argument, asks sqlparser itself to consume exactly one DataType, and quotes that source span
// verbatim. Using the type parser is load-bearing: commas inside a struct are not function-argument
// separators, and nested `>>` / `>>>` may be tokenized as shift operators.

fn contains_ci(haystack: &str, needle: &[u8]) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn location_byte_offset(sql: &str, loc: &Location) -> usize {
    let (mut line, mut col) = (1u64, 1u64);
    for (off, ch) in sql.char_indices() {
        if line == loc.line && col == loc.column {
            return off;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    sql.len()
}

fn next_significant(toks: &[TokenWithSpan], from: usize) -> usize {
    let mut i = from;
    while i < toks.len() && matches!(toks[i].token, Token::Whitespace(_)) {
        i += 1;
    }
    i
}

fn previous_significant(toks: &[TokenWithSpan], before: usize) -> Option<usize> {
    (0..before)
        .rev()
        .find(|index| !matches!(toks[*index].token, Token::Whitespace(_)))
}

fn is_bare_word(tok: &Token, word: &str) -> bool {
    matches!(tok, Token::Word(w) if w.quote_style.is_none() && w.value.eq_ignore_ascii_case(word))
}

/// Find the token starting the third top-level argument. Only the first two separators are needed,
/// so commas inside the type cannot confuse this scan.
fn infer_third_arg_start(toks: &[TokenWithSpan], lp: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut commas = 0usize;
    for i in lp + 1..toks.len() {
        match toks[i].token {
            Token::LParen | Token::LBracket => depth += 1,
            Token::RParen if depth == 0 => return None,
            Token::RParen | Token::RBracket => depth = depth.saturating_sub(1),
            Token::Comma if depth == 0 => {
                commas += 1;
                if commas == 2 {
                    return Some(next_significant(toks, i + 1));
                }
            }
            _ => {}
        }
    }
    None
}

fn matching_call_close(toks: &[TokenWithSpan], lp: usize) -> Option<usize> {
    let mut nested = 0usize;
    for (index, token) in toks.iter().enumerate().skip(lp + 1) {
        match token.token {
            Token::LParen => nested += 1,
            Token::RParen if nested == 0 => return Some(index),
            Token::RParen => nested -= 1,
            _ => {}
        }
    }
    None
}

fn opens_bare_type(toks: &[TokenWithSpan], first: usize) -> bool {
    let Some(word) = toks.get(first).map(|t| &t.token) else {
        return false;
    };
    let after = next_significant(toks, first + 1);
    let Some(opener) = toks.get(after).map(|t| &t.token) else {
        return false;
    };
    ((is_bare_word(word, "struct") || is_bare_word(word, "array")) && matches!(opener, Token::Lt))
        || (is_bare_word(word, "enum") && matches!(opener, Token::LParen))
        || (INFER_SCALAR_TYPE_KEYWORDS
            .iter()
            .any(|candidate| is_bare_word(word, candidate))
            && matches!(opener, Token::LBracket))
}

/// Parse one DataType from the token stream and return its source span only when the next token
/// is the containing infer call's comma or right parenthesis. `toks` must come from the GENERIC
/// tokenizer over `sql` (see [`transported_type_span`]).
fn parsed_type_span(
    sql: &str,
    toks: &[TokenWithSpan],
    first: usize,
    call_close: usize,
) -> Result<Option<(usize, usize)>, String> {
    let Some(type_and_tail) = toks.get(first..=call_close) else {
        return Ok(None);
    };
    validate_infer_type_tokens(type_and_tail)?;
    let mut parser =
        Parser::new(&GenericDialect {}).with_tokens_with_locations(type_and_tail.to_vec());
    if parser.parse_data_type().is_err() {
        return Ok(None);
    }
    let delimiter = parser.peek_token_ref();
    if !matches!(delimiter.token, Token::Comma | Token::RParen) {
        return Ok(None);
    }
    let start = location_byte_offset(sql, &toks[first].span.start);
    let mut end = location_byte_offset(sql, &delimiter.span.start);
    while end > start && sql.as_bytes()[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    Ok((end > start).then_some((start, end)))
}

/// The source span of `infer`'s third argument when it is a bare schema type, as byte offsets in
/// `sql`. `toks` is the SESSION dialect's token stream, used only for what the session decides —
/// where the call and its arguments are, so strings, comments and quoted names stay intact. The
/// argument's own text, `sql[third argument .. closing parenthesis]`, is then tokenized and parsed
/// with the GENERIC grammar, so the type's TOKENS are read the same in every session dialect
/// (session tokenizers differ: MsSQL and SQLite take `[3]` as a bracket-quoted name, MySQL and
/// BigQuery take `"Foo"` as a string; MySQL's type parser has no `STRUCT<…>`).
///
/// Known limitations (tests/engine/test_dialect_small_passes.py, all as on main): the generic re-read covers the text
/// AFTER the type too, so a session-only lexeme there (a MySQL `'x\'y'` 4th argument, a MySQL `#`
/// or Snowflake `//` comment) fails to transport; a MySQL `ENUM('it\'s', …)` likewise; and the
/// session parser later unescapes backslashes inside a quoted field name (MySQL/BigQuery/Hive read
/// `"a\tb"` as `a<TAB>b`, generic as `a\tb`).
fn transported_type_span(
    sql: &str,
    toks: &[TokenWithSpan],
    first: usize,
    call_close: usize,
) -> Result<Option<(usize, usize)>, String> {
    let (Some(first_tok), Some(close_tok)) = (toks.get(first), toks.get(call_close)) else {
        return Ok(None);
    };
    let arg_start = location_byte_offset(sql, &first_tok.span.start);
    let close_start = location_byte_offset(sql, &close_tok.span.start);
    // `)` is one byte; the slice ends just after it.
    let Some(argument) = sql.get(arg_start..close_start + 1) else {
        return Ok(None);
    };
    let Ok(generic) = Tokenizer::new(&GenericDialect {}, argument).tokenize_with_location() else {
        return Ok(None);
    };
    let Some(close) = generic
        .iter()
        .rposition(|token| matches!(token.token, Token::RParen))
    else {
        return Ok(None);
    };
    if !opens_bare_type(&generic, 0) {
        return Ok(None);
    }
    Ok(parsed_type_span(argument, &generic, 0, close)?
        .map(|(start, end)| (arg_start + start, arg_start + end)))
}

/// Lower bare canonical compound/fixed-array type syntax to the Utf8 constant `infer` consumes.
/// Bare scalar types remain an AST pass so stock-valid relation alias lists named `infer` cannot be
/// mistaken for function calls.
///
/// `dialect` must be the session's parser dialect: calls are located on the text tokenized exactly
/// as the parser will tokenize it, so a span that dialect reads as a string, comment or quoted
/// identifier (a MySQL string with backslash escapes, say) is never edited. The type itself is
/// tokenized with the generic grammar ([`transported_type_span`], which lists the known
/// dialect-specific limits). A call is `infer` when its name names the UDF under DataFusion's function-name
/// rule ([`names_infer`]), quoted or not.
///
/// Parser diagnostics refer to rewritten source. Outer quotes, escaped apostrophes and
/// multiline type spans can shift positions relative to the original input.
pub(crate) fn desugar_infer_schema<'a>(
    sql: &'a str,
    dialect: &dyn Dialect,
) -> DFResult<Cow<'a, str>> {
    if !contains_ci(sql, b"infer")
        || !(contains_ci(sql, b"struct")
            || contains_ci(sql, b"enum")
            || contains_ci(sql, b"array")
            || sql.as_bytes().contains(&b'['))
    {
        return Ok(Cow::Borrowed(sql));
    }
    let Ok(toks) = Tokenizer::new(dialect, sql).tokenize_with_location() else {
        return Ok(Cow::Borrowed(sql));
    };

    let mut spans = Vec::new();
    for idx in 0..toks.len() {
        let Token::Word(word) = &toks[idx].token else {
            continue;
        };
        if !names_infer(&word.value, word.quote_style.is_some()) {
            continue;
        }
        // The public convenience belongs only to Chowder's unqualified `infer`. Rewriting
        // `namespace.infer(...)` would mutate an unrelated qualified function before the AST can
        // distinguish it from Chowder's UDF.
        if previous_significant(&toks, idx)
            .is_some_and(|previous| matches!(toks[previous].token, Token::Period))
        {
            continue;
        }
        let lp = next_significant(&toks, idx + 1);
        if lp >= toks.len() || !matches!(toks[lp].token, Token::LParen) {
            continue;
        }
        let Some(first) = infer_third_arg_start(&toks, lp) else {
            continue;
        };
        let Some(call_close) = matching_call_close(&toks, lp) else {
            continue;
        };
        if let Some(span) = transported_type_span(sql, &toks, first, call_close)
            .map_err(|error| exec_datafusion_err!("infer schema: {error}"))?
        {
            spans.push(span);
        }
    }
    if spans.is_empty() {
        return Ok(Cow::Borrowed(sql));
    }

    spans.sort_unstable();
    let mut out = String::with_capacity(sql.len() + spans.len() * 2);
    let mut copy_from = 0usize;
    for (start, end) in spans {
        if start < copy_from {
            continue;
        }
        out.push_str(&sql[copy_from..start]);
        out.push('\'');
        out.push_str(&sql[start..end].replace('\'', "''"));
        out.push('\'');
        copy_from = end;
    }
    out.push_str(&sql[copy_from..]);
    Ok(Cow::Owned(out))
}

#[cfg(test)]
mod desugar_tests {
    use super::{
        canonicalize_infer_schema_args, desugar_infer_schema, lower_infer_scalar_type_arg, Dialect,
        GenericDialect,
    };
    use datafusion::sql::parser::DFParser;
    use datafusion::sql::sqlparser::dialect::MySqlDialect;

    fn d(sql: &str) -> String {
        desugar_infer_schema(sql, &GenericDialect {})
            .unwrap()
            .into_owned()
    }

    #[test]
    fn canonical_struct_is_quoted_as_one_type() {
        assert_eq!(
            d("SELECT infer(c, 'q', STRUCT<a VARCHAR, b INT>) FROM t"),
            "SELECT infer(c, 'q', 'STRUCT<a VARCHAR, b INT>') FROM t"
        );
    }

    #[test]
    fn nested_shift_tokens_and_struct_commas_are_consumed_by_type_parser() {
        assert_eq!(
            d("SELECT infer(c, 'q', STRUCT<entities ARRAY<STRUCT<name VARCHAR, kind VARCHAR>>>) FROM t"),
            "SELECT infer(c, 'q', 'STRUCT<entities ARRAY<STRUCT<name VARCHAR, kind VARCHAR>>>') FROM t"
        );
    }

    #[test]
    fn enum_arrays_and_fixed_arrays_are_quoted() {
        assert_eq!(
            d("SELECT infer(c, 'q', ENUM('pos', 'neg')) FROM t"),
            "SELECT infer(c, 'q', 'ENUM(''pos'', ''neg'')') FROM t"
        );
        assert_eq!(
            d("SELECT infer(c, 'q', ARRAY<DOUBLE[2]>) FROM t"),
            "SELECT infer(c, 'q', 'ARRAY<DOUBLE[2]>') FROM t"
        );
        assert_eq!(
            d("SELECT infer(c, 'q', ARRAY<DOUBLE>[3], 'legal') FROM t"),
            "SELECT infer(c, 'q', 'ARRAY<DOUBLE>[3]', 'legal') FROM t"
        );
        assert_eq!(
            d("SELECT infer(c, 'q', VARCHAR[][]) FROM t"),
            "SELECT infer(c, 'q', 'VARCHAR[][]') FROM t"
        );
    }

    #[test]
    fn bare_scalar_is_left_for_the_ast_pass() {
        for sql in [
            "SELECT infer(c, 'q', VARCHAR) FROM t",
            "SELECT infer(c, 'q', BOOLEAN) FROM t",
            "SELECT infer(c, 'q', BIGINT) FROM t",
        ] {
            assert_eq!(d(sql), sql);
        }
    }

    #[test]
    fn relation_alias_lists_and_unrelated_functions_are_unchanged() {
        for sql in [
            "WITH infer(a, b, bool) AS (SELECT 1, 2, 3) SELECT * FROM infer",
            "WITH infer(a, b, bool) AS (SELECT [1,2], 2, 3) SELECT * FROM infer",
            "SELECT * FROM (SELECT 1, 2, 3) AS infer(x, y, bool)",
            "SELECT * FROM t infer(x, y, bool)",
            "SELECT my_inference, xinfer(a, b, STRUCT<z INT>) FROM t",
            "SELECT namespace.infer(c, 'q', ENUM('a', 'b')) FROM t",
            "SELECT STRUCT(a, b) FROM t",
            "SELECT 'infer(x, y, STRUCT<a VARCHAR>)' AS lit FROM t",
            "SELECT infer(c, 'q', 'STRUCT<a VARCHAR>') FROM t",
            "SELECT infer(c, STRUCT<a VARCHAR>) FROM t",
        ] {
            assert_eq!(d(sql), sql, "{sql}");
        }
    }

    #[test]
    fn comments_quoted_identifiers_and_multiple_calls_are_safe() {
        assert_eq!(
            d("SELECT infer(a, 'q', STRUCT<x VARCHAR>), infer(b, 'q', STRUCT<y INT>) FROM t"),
            "SELECT infer(a, 'q', 'STRUCT<x VARCHAR>'), infer(b, 'q', 'STRUCT<y INT>') FROM t"
        );
        assert_eq!(
            d("SELECT infer(c, 'q', STRUCT<\"CamelCase\" /* keep */ ARRAY<INT>>, 'legal') FROM t"),
            "SELECT infer(c, 'q', 'STRUCT<\"CamelCase\" /* keep */ ARRAY<INT>>', 'legal') FROM t"
        );
        let commented = "SELECT 1 /* infer(c, 'q', STRUCT<x VARCHAR>) */";
        assert_eq!(d(commented), commented);
        // A quoted name is exact: `"infer"` names the UDF (so it gets the sugar), `"INFER"` does not.
        assert_eq!(
            d("SELECT \"infer\"(c, 'q', STRUCT<x VARCHAR>)"),
            "SELECT \"infer\"(c, 'q', 'STRUCT<x VARCHAR>')"
        );
        let other = "SELECT \"INFER\"(c, 'q', STRUCT<x VARCHAR>)";
        assert_eq!(d(other), other);
    }

    #[test]
    fn the_session_dialect_decides_what_is_a_string() {
        // MySQL strings take backslash escapes: this is ONE literal there, so nothing is edited.
        let one_literal = "SELECT 'x\\' infer(a, b, STRUCT<c INT>) \\'' AS s";
        assert_eq!(
            desugar_infer_schema(one_literal, &MySqlDialect {}).unwrap(),
            one_literal
        );
        // The same call outside a literal is still transported under MySQL.
        assert_eq!(
            desugar_infer_schema(
                "SELECT infer(c, 'q', STRUCT<x VARCHAR>) FROM t",
                &MySqlDialect {}
            )
            .unwrap(),
            "SELECT infer(c, 'q', 'STRUCT<x VARCHAR>') FROM t"
        );
    }

    /// The schema is Chowder's type grammar: the same text transports the same way whatever
    /// the session tokenizer makes of it (MsSQL/SQLite read `[3]` as a bracket-quoted name;
    /// MySQL/BigQuery read `"Foo"` as a string).
    #[test]
    fn the_type_means_the_same_in_every_session_dialect() {
        use datafusion::sql::sqlparser::dialect::{BigQueryDialect, MsSqlDialect, SQLiteDialect};
        let cases = [
            "SELECT infer('hello', 'q', INT[3])",
            "SELECT infer('hello', 'q', VARCHAR[])",
            "SELECT infer('hello', 'q', ARRAY<DOUBLE>[3], 'legal')",
            "SELECT infer('hello', 'q', STRUCT<\"Foo\" VARCHAR>)",
            "SELECT infer('hello', 'q', STRUCT<Foo INT>)",
            "SELECT infer('hello', 'q', ENUM('a', 'b'))",
        ];
        let dialects: [&dyn Dialect; 4] = [
            &MsSqlDialect {},
            &SQLiteDialect {},
            &MySqlDialect {},
            &BigQueryDialect {},
        ];
        for sql in cases {
            let want = d(sql);
            assert_ne!(want, sql, "generic transports {sql}");
            for dialect in dialects {
                assert_eq!(
                    desugar_infer_schema(sql, dialect).unwrap(),
                    want,
                    "{dialect:?}: {sql}"
                );
            }
        }
    }

    #[test]
    fn an_unquoted_name_is_infer_in_any_case() {
        // DataFusion lower-cases unquoted FUNCTION names whatever enable_ident_normalization says.
        for name in ["INFER", "Infer", "infer"] {
            assert_eq!(
                d(&format!("SELECT {name}(c, 'q', STRUCT<x VARCHAR>) FROM t")),
                format!("SELECT {name}(c, 'q', 'STRUCT<x VARCHAR>') FROM t")
            );
        }
    }

    #[test]
    fn nested_infer_calls_are_both_rewritten() {
        assert_eq!(
            d("SELECT infer(infer(c, 'q1', STRUCT<a VARCHAR>), 'q2', STRUCT<b INT>) FROM t"),
            "SELECT infer(infer(c, 'q1', 'STRUCT<a VARCHAR>'), 'q2', 'STRUCT<b INT>') FROM t"
        );
    }

    #[test]
    fn deeply_nested_bare_type_is_rejected_before_sqlparser_recurses() {
        let schema = format!("{}VARCHAR{}", "ARRAY<".repeat(80), ">".repeat(80));
        let sql = format!("SELECT infer(c, 'q', {schema}) FROM t");
        let error = desugar_infer_schema(&sql, &GenericDialect {})
            .unwrap_err()
            .to_string();
        assert!(error.contains("nests deeper"), "{error}");
    }

    #[test]
    fn ambiguous_nested_fixed_array_binding_is_rejected() {
        let sql = "SELECT infer(c, 'q', STRUCT<a ARRAY<VARCHAR>>[5]) FROM t";
        let error = desugar_infer_schema(sql, &GenericDialect {})
            .unwrap_err()
            .to_string();
        assert!(error.contains("ambiguous"), "{error}");
        assert_eq!(
            d("SELECT infer(c, 'q', STRUCT<a ARRAY<VARCHAR> >[5]) FROM t"),
            "SELECT infer(c, 'q', 'STRUCT<a ARRAY<VARCHAR> >[5]') FROM t"
        );
    }

    #[test]
    fn schema_literal_uses_the_session_identifier_policy_before_planning() {
        let lowered = d("SELECT infer(c, 'q', STRUCT<firstName TEXT>) FROM t");
        let mut normalized = DFParser::parse_sql(&lowered).unwrap().pop_front().unwrap();
        lower_infer_scalar_type_arg(&mut normalized);
        canonicalize_infer_schema_args(&mut normalized, true).unwrap();
        assert!(normalized
            .to_string()
            .contains("'STRUCT<firstname VARCHAR>'"));

        let mut preserved = DFParser::parse_sql(&lowered).unwrap().pop_front().unwrap();
        lower_infer_scalar_type_arg(&mut preserved);
        canonicalize_infer_schema_args(&mut preserved, false).unwrap();
        assert!(preserved
            .to_string()
            .contains("'STRUCT<\"firstName\" VARCHAR>'"));
    }
}

#[cfg(test)]
mod bool_type_arg_tests {
    use super::*;
    use datafusion::sql::parser::DFParser;

    /// Parse, run the pass, and render back — the round-trip shows what the planner will see.
    fn lower(sql: &str) -> String {
        let mut stmt = DFParser::parse_sql(sql)
            .expect("parses")
            .pop_front()
            .unwrap();
        lower_infer_scalar_type_arg(&mut stmt);
        stmt.to_string()
    }

    /// The sugar follows the NAME: every spelling that names the UDF gets it, and nothing else.
    #[test]
    fn every_spelling_that_names_infer_is_lowered() {
        assert_eq!(
            lower(r#"SELECT "infer"(c, 'q', BOOL) FROM t"#),
            r#"SELECT "infer"(c, 'q', 'BOOL') FROM t"#
        );
        assert_eq!(
            lower("SELECT INFER(c, 'q', BOOL) FROM t"),
            "SELECT INFER(c, 'q', 'BOOL') FROM t"
        );
        let other = r#"SELECT "INFER"(c, 'q', BOOL) FROM t"#;
        assert_eq!(lower(other), other);
    }

    /// `COPY (query) TO …` is DataFusion's own statement variant; its query gets the same pass.
    #[test]
    fn a_copy_query_is_lowered_like_the_bare_query() {
        assert_eq!(
            lower("COPY (SELECT infer(c, 'q', BOOL) FROM t) TO 'o.parquet'"),
            "COPY (SELECT infer(c, 'q', 'BOOL') FROM t) TO o.parquet"
        );
        assert_eq!(
            lower("EXPLAIN COPY (SELECT infer(c, 'q', BOOL) FROM t) TO 'o.parquet'"),
            "EXPLAIN COPY (SELECT infer(c, 'q', 'BOOL') FROM t) TO o.parquet"
        );
    }

    /// The pass's job: a bare type word in arg 3 becomes the Utf8 constant the UDF reads, at every
    /// depth and in either spelling.
    #[test]
    fn a_bare_bool_type_argument_becomes_a_string_literal() {
        for (sql, want) in [
            (
                "SELECT infer(c, 'q', BOOL) FROM t",
                "SELECT infer(c, 'q', 'BOOL') FROM t",
            ),
            (
                "SELECT infer(c, 'q', BOOLEAN) FROM t",
                "SELECT infer(c, 'q', 'BOOLEAN') FROM t",
            ),
            (
                "SELECT infer(c, 'q', BOOL, 'legal') FROM t",
                "SELECT infer(c, 'q', 'BOOL', 'legal') FROM t",
            ),
            (
                "WITH x AS (SELECT infer(c, 'q', BOOL) AS e FROM t) SELECT * FROM x",
                "WITH x AS (SELECT infer(c, 'q', 'BOOL') AS e FROM t) SELECT * FROM x",
            ),
            (
                "SELECT (SELECT infer(c, 'q', bool) FROM t LIMIT 1)",
                "SELECT (SELECT infer(c, 'q', 'bool') FROM t LIMIT 1)",
            ),
        ] {
            assert_eq!(lower(sql), want, "lowering {sql}");
        }
    }

    #[test]
    fn every_scalar_type_keyword_is_a_real_scalar_type() {
        for keyword in INFER_SCALAR_TYPE_KEYWORDS {
            crate::ai::schema::parse_infer_schema(keyword).unwrap_or_else(|error| {
                panic!("transport keyword {keyword:?} is invalid: {error}")
            });
            let sql = format!("SELECT infer(c, 'q', {keyword}) FROM t");
            let want = format!("SELECT infer(c, 'q', '{keyword}') FROM t");
            assert_eq!(lower(&sql), want, "lowering {keyword}");
        }
    }

    /// What the pass must NOT touch. The first case is the whole reason it lives on the AST: the
    /// text `infer(x, y, bool)` after a relation is a column ALIAS LIST, and here it simply is not
    /// an `Expr::Function` — there is no case to exclude, no position to check, and so no next
    /// blind spot to find.
    #[test]
    fn a_table_alias_list_is_not_an_expression_and_cannot_be_touched() {
        for sql in [
            "SELECT * FROM t infer(x, y, bool)",
            "SELECT * FROM 'data.parquet' infer(x, y, BOOL)",
            "SELECT * FROM (SELECT 1, 2, 3) AS infer(x, y, BOOLEAN)",
            "WITH infer(a, b, BOOL) AS (SELECT 1, 2, 3) SELECT * FROM infer",
            // a quoted type word is the caller naming an identifier, as everywhere in this module
            r#"SELECT infer(c, 'q', "BOOL") FROM t"#,
            "SELECT infer(c, 'q', 'BOOL') FROM t",
            "SELECT infer(c, 'q', content) FROM t",
            "SELECT infer(c, BOOL) FROM t",
            "SELECT other(c, 'q', BOOL) FROM t",
        ] {
            let stmt = DFParser::parse_sql(sql)
                .expect("parses")
                .pop_front()
                .unwrap();
            let before = stmt.to_string();
            assert_eq!(lower(sql), before, "must not rewrite {sql}");
        }
    }
}

#[cfg(test)]
mod udf_identity_tests {
    use super::*;
    use std::sync::Arc;

    use arrow::datatypes::DataType;
    use datafusion::logical_expr::{create_udf, ScalarUDF, Volatility};

    fn fake_function(name: &str) -> ScalarFunction {
        let udf = create_udf(
            name,
            vec![],
            DataType::Int64,
            Volatility::Immutable,
            Arc::new(|_| {
                Ok(datafusion::logical_expr::ColumnarValue::Array(
                    arrow::array::new_null_array(&DataType::Int64, 0),
                ))
            }),
        );
        ScalarFunction::new_udf(Arc::new(udf), vec![])
    }

    #[test]
    fn dialect_function_recognition_uses_udf_implementations() {
        let neighbors = ScalarFunction::new_udf(
            Arc::new(ScalarUDF::new_from_impl(crate::knn::NeighborsUdf::new())),
            vec![],
        );
        let structure = ScalarFunction::new_udf(datafusion::functions::core::r#struct(), vec![]);
        assert!(is_neighbors_function(&neighbors));
        assert!(is_struct_function(&structure));
        assert!(!is_neighbors_function(&fake_function("neighbors")));
        assert!(!is_struct_function(&fake_function("struct")));
    }
}

#[cfg(test)]
mod lateral_alias_resolution_tests {
    use super::*;
    use std::sync::Arc;

    use arrow::array::{Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::util::pretty::pretty_format_batches;
    use datafusion::datasource::MemTable;

    fn session() -> SessionContext {
        let ctx = SessionContext::new();
        let logs = Schema::new(vec![
            Field::new("app", DataType::Utf8, false),
            Field::new("message", DataType::Utf8, false),
        ]);
        let logs = RecordBatch::try_new(
            Arc::new(logs),
            vec![
                Arc::new(StringArray::from(vec!["gateway", "media", "documents"])),
                Arc::new(StringArray::from(vec![
                    "start unit",
                    "stop unit",
                    "start lane",
                ])),
            ],
        )
        .unwrap();
        let shadow = Schema::new(vec![
            Field::new("g", DataType::Int64, false),
            Field::new("g2", DataType::Int64, false),
        ]);
        let shadow = RecordBatch::try_new(
            Arc::new(shadow),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![7, 8])),
            ],
        )
        .unwrap();
        let clean = Schema::new(vec![Field::new("val", DataType::Int64, false)]);
        let clean = RecordBatch::try_new(
            Arc::new(clean),
            vec![Arc::new(Int64Array::from(vec![100, 200]))],
        )
        .unwrap();
        let hit = Schema::new(vec![Field::new("nested", DataType::Int64, false)]);
        let hit =
            RecordBatch::try_new(Arc::new(hit), vec![Arc::new(Int64Array::from(vec![5]))]).unwrap();
        for (name, batch) in [
            ("t", logs),
            ("shadow", shadow),
            ("clean", clean),
            ("hit", hit),
        ] {
            let table = MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap();
            ctx.register_table(name, Arc::new(table)).unwrap();
        }
        ctx
    }

    async fn chowder_rows(ctx: &SessionContext, sql: &str) -> String {
        let plan = build_query_plan(ctx, sql).await.unwrap();
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        pretty_format_batches(&batches).unwrap().to_string()
    }

    async fn stock_rows(ctx: &SessionContext, sql: &str) -> String {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        pretty_format_batches(&batches).unwrap().to_string()
    }

    /// Stock-valid SQL where a SELECT alias shares an input column's name. Each plans exactly as
    /// stock DataFusion plans it: the column wins in WHERE and sibling SELECT items (as in standard
    /// SQL, DuckDB and Postgres), and ORDER BY / GROUP BY keep DataFusion's own resolution.
    const STOCK_VALID: &[&str] = &[
        "SELECT upper(message) AS message FROM t WHERE message LIKE '%start%' ORDER BY app",
        "SELECT app AS message FROM t WHERE message LIKE '%start%' ORDER BY app",
        "SELECT g2 AS g, g + 1 AS c FROM shadow ORDER BY c",
        "SELECT upper(message) AS message FROM t ORDER BY message",
        "SELECT upper(message) AS message, count(*) AS n FROM t GROUP BY message ORDER BY n, message",
        "SELECT upper(x.message) AS message FROM t x WHERE x.message LIKE 'stop%'",
        "SELECT message AS message FROM t WHERE message LIKE 'stop%'",
        "SELECT g2 AS g, g + 1 AS c, g2 * 2 AS d FROM shadow WHERE g > 1",
        "SELECT sum(g2) AS g, h2 AS h FROM (SELECT 1 AS g, 2 AS h, 7 AS g2, -1 AS h2) t \
         WHERE g > 0 AND h > 0 GROUP BY h2",
        "SELECT g2 FROM shadow WHERE EXISTS (SELECT val AS g FROM clean WHERE g > 1) ORDER BY g2",
    ];

    #[tokio::test]
    async fn a_column_wins_over_a_same_named_alias_exactly_as_stock_datafusion() {
        let ctx = session();
        for sql in STOCK_VALID {
            assert_eq!(
                chowder_rows(&ctx, sql).await,
                stock_rows(&ctx, sql).await,
                "{sql}"
            );
        }
    }

    #[tokio::test]
    async fn where_uses_the_input_column_when_an_alias_shares_its_name() {
        let ctx = session();
        let rows = chowder_rows(
            &ctx,
            "SELECT upper(message) AS message FROM t WHERE message LIKE '%start%' ORDER BY app",
        )
        .await;
        // The lowercase column matched, so both `start` rows came back, upper-cased by the SELECT.
        assert!(
            rows.contains("START LANE") && rows.contains("START UNIT"),
            "{rows}"
        );
        assert!(!rows.contains("STOP UNIT"), "{rows}");
    }

    #[tokio::test]
    async fn a_sibling_item_uses_the_input_column_when_an_alias_shares_its_name() {
        let ctx = session();
        // `g` is shadow.g (1, 2), not the alias g2 (7, 8).
        assert_eq!(
            chowder_rows(&ctx, "SELECT g2 AS g, g + 1 AS c FROM shadow ORDER BY c").await,
            stock_rows(
                &ctx,
                "SELECT g2 AS g, shadow.g + 1 AS c FROM shadow ORDER BY c"
            )
            .await,
        );
    }

    #[tokio::test]
    async fn an_alias_no_column_has_is_still_resolved_in_where_and_siblings() {
        let ctx = session();
        let in_where =
            "SELECT upper(message) AS loud FROM t WHERE loud LIKE 'START%' ORDER BY loud";
        // Chowder's DataFusion binder resolves the alias (vendor/datafusion-sql); the
        // result equals the expression written in place.
        assert_eq!(
            chowder_rows(&ctx, in_where).await,
            stock_rows(
                &ctx,
                "SELECT upper(message) AS loud FROM t WHERE upper(message) LIKE 'START%' \
                 ORDER BY loud"
            )
            .await,
        );
        assert_eq!(
            chowder_rows(
                &ctx,
                "SELECT g2 * 10 AS big, big + 1 AS c FROM shadow ORDER BY c"
            )
            .await,
            stock_rows(
                &ctx,
                "SELECT g2 * 10 AS big, g2 * 10 + 1 AS c FROM shadow ORDER BY c"
            )
            .await,
        );
    }

    #[tokio::test]
    async fn a_colliding_and_an_alias_only_reference_compose_in_one_scope() {
        let ctx = session();
        // `g` binds to the column; `big` exists only as an alias and is substituted.
        assert_eq!(
            chowder_rows(
                &ctx,
                "SELECT g2 AS g, g2 * 10 AS big, g + big AS c FROM shadow ORDER BY c"
            )
            .await,
            stock_rows(
                &ctx,
                "SELECT g2 AS g, g2 * 10 AS big, shadow.g + g2 * 10 AS c FROM shadow ORDER BY c"
            )
            .await,
        );
    }

    async fn plan_error(ctx: &SessionContext, sql: &str) -> String {
        build_query_plan(ctx, sql).await.unwrap_err().to_string()
    }

    /// The review reproduction: `g` and `h` are real columns, `k` exists only as an alias, and `g`'s
    /// alias is an aggregate (unsubstitutable in WHERE). A failed probe must never be read as
    /// "no column": `h` stays the column, so the row passes (`h` = 2 > 0, not `h2` = -1).
    #[tokio::test]
    async fn an_unrelated_probe_failure_never_turns_a_column_into_an_alias() {
        let ctx = session();
        let sql = "SELECT sum(g2) AS g, h2 AS h, 1 AS k \
                   FROM (SELECT 1 AS g, 2 AS h, 7 AS g2, -1 AS h2) t \
                   WHERE g > 0 AND h > 0 AND k > 0 GROUP BY h2";
        assert_eq!(
            chowder_rows(&ctx, sql).await,
            stock_rows(
                &ctx,
                "SELECT sum(g2) AS g, h2 AS h, 1 AS k \
                 FROM (SELECT 1 AS g, 2 AS h, 7 AS g2, -1 AS h2) t \
                 WHERE g > 0 AND h > 0 AND 1 > 0 GROUP BY h2"
            )
            .await,
        );
        assert!(chowder_rows(&ctx, sql).await.contains("| 7 | -1 | 1 |"));
    }

    #[tokio::test]
    async fn several_colliding_names_stay_columns_beside_an_alias_only_name() {
        let ctx = session();
        // Columns g = 1, h = 2 pass; the aliases would read g2 = 7 and h2 = -1 (h fails).
        let sql = "SELECT g2 AS g, h2 AS h, g2 + h2 AS k \
                   FROM (SELECT 1 AS g, 2 AS h, 7 AS g2, -1 AS h2) t \
                   WHERE g > 0 AND h > 0 AND k > 5";
        assert_eq!(
            chowder_rows(&ctx, sql).await,
            stock_rows(
                &ctx,
                "SELECT g2 AS g, h2 AS h, g2 + h2 AS k \
                 FROM (SELECT 1 AS g, 2 AS h, 7 AS g2, -1 AS h2) t \
                 WHERE g > 0 AND h > 0 AND g2 + h2 > 5"
            )
            .await,
        );
    }

    #[tokio::test]
    async fn an_aggregate_alias_in_where_is_an_error_not_a_guess() {
        let ctx = session();
        let error = plan_error(
            &ctx,
            "SELECT sum(g2) AS s, h2 FROM (SELECT 7 AS g2, -1 AS h2) t WHERE s > 0 GROUP BY h2",
        )
        .await;
        // DataFusion's own reason: the alias plans as its aggregate, which WHERE rejects.
        assert!(
            error.contains("Aggregate functions are not allowed in the WHERE clause"),
            "{error}"
        );
        // Nothing substitutable at all: the statement's own error, unchanged.
        let error = plan_error(&ctx, "SELECT g2 AS a FROM shadow WHERE nope > 0").await;
        assert!(error.contains("nope") && !error.contains("hint"), "{error}");
    }

    #[tokio::test]
    async fn nested_scopes_resolve_independently_in_either_order() {
        let ctx = session();
        // Inner scope: `g` is shadow's column (1, 2); `k` is alias-only.
        assert_eq!(
            chowder_rows(
                &ctx,
                "SELECT o.c, o.k FROM (SELECT g2 AS g, g + 1 AS c, 10 AS k FROM shadow \
                 WHERE k > 5 AND g > 1) AS o ORDER BY o.c"
            )
            .await,
            stock_rows(
                &ctx,
                "SELECT o.c, o.k FROM (SELECT g2 AS g, shadow.g + 1 AS c, 10 AS k FROM shadow \
                 WHERE 10 > 5 AND shadow.g > 1) AS o ORDER BY o.c"
            )
            .await,
        );
        // The same alias name in two scopes — a column in one, alias-only in the other — with
        // the column scope planned first and then second.
        let expected = stock_rows(
            &ctx,
            "SELECT s2.r2, s1.r1 FROM (SELECT g2 AS g, shadow.g + 1 AS r2 FROM shadow) s2, \
             (SELECT val AS g, val + 1 AS r1 FROM clean) s1 ORDER BY s2.r2, s1.r1",
        )
        .await;
        for sql in [
            "SELECT s2.r2, s1.r1 FROM (SELECT g2 AS g, g + 1 AS r2 FROM shadow) s2, \
             (SELECT val AS g, g + 1 AS r1 FROM clean) s1 ORDER BY s2.r2, s1.r1",
            "SELECT s2.r2, s1.r1 FROM (SELECT val AS g, g + 1 AS r1 FROM clean) s1, \
             (SELECT g2 AS g, g + 1 AS r2 FROM shadow) s2 ORDER BY s2.r2, s1.r1",
        ] {
            assert_eq!(chowder_rows(&ctx, sql).await, expected, "{sql}");
        }
    }

    #[tokio::test]
    async fn a_struct_field_on_an_alias_only_name_is_substituted() {
        let ctx = session();
        // The binder reads `hit.output` as column `output` of relation `hit`; `hit` exists only as
        // an alias, so the field access applies to the aliased struct.
        assert_eq!(
            chowder_rows(
                &ctx,
                "SELECT named_struct('output', g2) AS hit FROM shadow WHERE hit.output > 7"
            )
            .await,
            stock_rows(
                &ctx,
                "SELECT named_struct('output', g2) AS hit FROM shadow \
                 WHERE named_struct('output', g2)['output'] > 7"
            )
            .await,
        );
        // A real relation qualifier is never touched: `shadow.nope` stays the statement's error.
        let error = plan_error(
            &ctx,
            "SELECT g2 AS shadow FROM shadow WHERE shadow.nope > 0",
        )
        .await;
        assert!(error.contains("nope"), "{error}");
    }

    /// `hit.a`, `hit.a.b`, `hit.a.b.c` on an alias-only `hit`: DataFusion reads the leading parts as
    /// table / schema.table / catalog.schema.table, reports the field missing, and the alias head
    /// takes the struct-field path — in SELECT and in WHERE, at every depth.
    #[tokio::test]
    async fn a_nested_field_path_on_an_alias_resolves_at_every_depth() {
        let ctx = session();
        let names = ["a", "b", "c", "d", "e", "f"];
        for depth in 1..=names.len() {
            let keys = &names[..depth];
            let s = keys.iter().rev().fold("7".to_owned(), |inner, k| {
                format!("named_struct('{k}', {inner})")
            });
            let dotted = format!("hit.{}", keys.join("."));
            let path: String = keys.iter().map(|k| format!("['{k}']")).collect();
            for (sql, stock) in [
                (
                    format!("SELECT {s} AS hit, {dotted} AS x FROM t ORDER BY app"),
                    format!("SELECT {s} AS hit, ({s}){path} AS x FROM t ORDER BY app"),
                ),
                (
                    format!("SELECT {s} AS hit FROM t WHERE {dotted} = 7 ORDER BY app"),
                    format!("SELECT {s} AS hit FROM t WHERE ({s}){path} = 7 ORDER BY app"),
                ),
            ] {
                assert_eq!(
                    chowder_rows(&ctx, &sql).await,
                    stock_rows(&ctx, &stock).await,
                    "depth {depth}: {sql}"
                );
            }
        }
        // Bracket access on the alias is unchanged.
        let s = "named_struct('a', named_struct('b', named_struct('c', 7)))";
        assert_eq!(
            chowder_rows(
                &ctx,
                &format!("SELECT {s} AS hit, hit['a']['b']['c'] AS x FROM t")
            )
            .await,
            stock_rows(
                &ctx,
                &format!("SELECT {s} AS hit, ({s})['a']['b']['c'] AS x FROM t")
            )
            .await,
        );
    }

    /// A six-part path whose first part is a REAL table or column keeps that real meaning — stock
    /// DataFusion binds it itself, so it is planned as written — never the same-named alias; a path
    /// that doesn't exist on the real name keeps the statement's own error.
    #[tokio::test]
    async fn a_long_path_on_a_real_name_is_never_read_as_the_alias() {
        let ctx = session();
        let five = "named_struct('b', named_struct('c', named_struct('d', named_struct('e', 9))))";
        for ddl in [
            format!("CREATE TABLE deep AS SELECT {five} AS a"),
            format!("CREATE TABLE holder AS SELECT named_struct('a', {five}) AS deep"),
        ] {
            ctx.sql(&ddl).await.unwrap().collect().await.unwrap();
        }
        for (sql, stock) in [
            // A real table `deep` with struct column `a`.
            (
                "SELECT named_struct('a', 1) AS deep, deep.a.b.c.d.e AS x FROM deep",
                "SELECT named_struct('a', 1) AS deep, deep.a['b']['c']['d']['e'] AS x FROM deep",
            ),
            // A real column `deep` (in table `holder`) shares the alias name.
            (
                "SELECT named_struct('a', 1) AS deep, deep.a.b.c.d.e AS x FROM holder",
                "SELECT named_struct('a', 1) AS deep, \
                 holder.deep['a']['b']['c']['d']['e'] AS x FROM holder",
            ),
        ] {
            // Stock binds a long path on a real column itself: the same plan, unrewritten.
            assert_eq!(
                chowder_rows(&ctx, sql).await,
                stock_rows(&ctx, sql).await,
                "{sql}"
            );
            assert_eq!(
                chowder_rows(&ctx, sql).await,
                stock_rows(&ctx, stock).await,
                "{sql}"
            );
        }
        // A path that doesn't exist on the real name fails exactly as stock fails (its field check
        // runs after logical planning, so compare through execution).
        for sql in [
            "SELECT named_struct('a', 1) AS deep, deep.a.b.c.d.zz AS x FROM deep",
            "SELECT named_struct('a', 1) AS deep FROM holder WHERE deep.a.b.c.d.zz = 1",
        ] {
            let mine = match build_query_plan(&ctx, sql).await {
                Ok(plan) => match ctx.execute_logical_plan(plan).await {
                    Ok(frame) => frame.collect().await.map(|_| ()),
                    Err(e) => Err(e),
                },
                Err(e) => Err(e),
            };
            let stock = match ctx.sql(sql).await {
                Ok(frame) => frame.collect().await.map(|_| ()),
                Err(e) => Err(e),
            };
            let (Err(mine), Err(stock)) = (mine, stock) else {
                panic!("both must fail: {sql}");
            };
            assert_eq!(mine.to_string(), stock.to_string(), "{sql}");
        }
    }

    /// Real relations always keep their standard meaning, even when a SELECT alias shares the
    /// leading name: a real table `hit` with column `nested`, and a real `schema.table.column`.
    #[tokio::test]
    async fn a_real_qualified_column_is_never_read_as_an_alias_path() {
        let ctx = session();
        for sql in [
            "SELECT named_struct('nested', 99) AS hit, hit.nested AS x FROM hit",
            "SELECT named_struct('nested', 99) AS hit FROM hit WHERE hit.nested > 0",
            "SELECT upper(message) AS public FROM t WHERE public.t.message LIKE 'start%' \
             ORDER BY public",
            "SELECT upper(message) AS datafusion FROM t \
             WHERE datafusion.public.t.message LIKE 'start%' ORDER BY datafusion",
        ] {
            assert_eq!(
                chowder_rows(&ctx, sql).await,
                stock_rows(&ctx, sql).await,
                "{sql}"
            );
        }
        // A missing column of a real relation, schema or catalog stays the statement's error.
        for sql in [
            "SELECT named_struct('nope', 1) AS hit FROM hit WHERE hit.nope > 0",
            "SELECT named_struct('t', 1) AS public FROM t WHERE public.t.nope > 0",
            "SELECT named_struct('public', 1) AS datafusion FROM t \
             WHERE datafusion.public.t.nope > 0",
        ] {
            let error = plan_error(&ctx, sql).await;
            assert!(
                error.contains("nope") && !error.contains("hint"),
                "{sql}: {error}"
            );
        }
    }

    /// An alias named like a real column that is AMBIGUOUS across a join is not "missing": the
    /// column exists (twice), so DataFusion's verdict — an error — stands, in dot and bracket form
    /// alike. A dotted path must never fall back to the same-named alias.
    #[tokio::test]
    async fn an_ambiguous_real_column_is_never_read_as_an_alias_path() {
        let ctx = session();
        for ddl in [
            "CREATE TABLE ja AS SELECT 1 AS k, named_struct('y', 1) AS st",
            "CREATE TABLE jb AS SELECT 1 AS k, named_struct('y', 2) AS st",
        ] {
            ctx.sql(ddl).await.unwrap().collect().await.unwrap();
        }
        for sql in [
            "SELECT named_struct('y', 5) AS st FROM ja JOIN jb ON ja.k = jb.k WHERE st.y > 0",
            "SELECT named_struct('y', 5) AS st FROM ja JOIN jb ON ja.k = jb.k WHERE st['y'] > 0",
            "SELECT named_struct('y', 5) AS st, st.y AS v FROM ja JOIN jb ON ja.k = jb.k",
        ] {
            assert!(build_query_plan(&ctx, sql).await.is_err(), "{sql}");
            assert!(ctx.sql(sql).await.is_err(), "stock rejects {sql}");
        }
    }

    /// `depth` nested `named_struct` levels over `leaf`, keyed by `keys`, and a dotted path naming them
    /// with `spell` applied to each key.
    fn nested(
        depth: usize,
        keys: &[&str],
        leaf: &str,
        spell: impl Fn(&str) -> String,
    ) -> (String, String) {
        let keys = &keys[..depth];
        let value = keys.iter().rev().fold(leaf.to_owned(), |inner, k| {
            format!("named_struct('{k}', {inner})")
        });
        let path = keys.iter().map(|k| spell(k)).collect::<Vec<_>>().join(".");
        (value, path)
    }

    /// The review reproduction: an unrelated lateral alias (`z` uses `k`) makes the statement fail
    /// as written; the real column path `st.a.b.c.D` must still plan exactly as stock plans it
    /// (unquoted `D` is the key `d`).
    #[tokio::test]
    async fn an_unrelated_alias_never_rewrites_a_real_long_path() {
        let ctx = session();
        let st = "named_struct('a', named_struct('b', named_struct('c', named_struct('d', 7))))";
        assert_eq!(
            chowder_rows(
                &ctx,
                &format!("SELECT 1 AS k, k + 1 AS z, st.a.b.c.D AS v FROM (SELECT {st} AS st) t")
            )
            .await,
            stock_rows(
                &ctx,
                &format!("SELECT 1 AS k, 1 + 1 AS z, st.a.b.c.D AS v FROM (SELECT {st} AS st) t")
            )
            .await,
        );
    }

    /// A real column path of depth 1–6, beside a lateral alias, in unquoted mixed case (keys folded
    /// as the binder folds them) and in quoted mixed case (keys verbatim): equal to stock DataFusion
    /// running the same query with the alias reference inlined.
    #[tokio::test]
    async fn a_real_path_in_any_case_beside_a_lateral_alias_plans_as_stock() {
        let ctx = session();
        let lower = ["a", "b", "c", "d", "e", "f"];
        let upper = ["A", "B", "C", "D", "E", "F"];
        for depth in 1..=6 {
            for (keys, spell) in [
                (&lower, (|k: &str| k.to_uppercase()) as fn(&str) -> String),
                (&upper, (|k: &str| format!("\"{k}\"")) as fn(&str) -> String),
            ] {
                let (value, path) = nested(depth, keys, "7", spell);
                let from = format!("FROM (SELECT {value} AS st) t");
                assert_eq!(
                    chowder_rows(
                        &ctx,
                        &format!("SELECT 1 AS k, k + 1 AS z, st.{path} AS v {from}")
                    )
                    .await,
                    stock_rows(
                        &ctx,
                        &format!("SELECT 1 AS k, 1 + 1 AS z, st.{path} AS v {from}")
                    )
                    .await,
                    "depth {depth}: st.{path}"
                );
            }
        }
    }

    /// An alias path of depth 1–6 folds its keys exactly as the same path on a real column does:
    /// unquoted mixed case reaches the lower-case key, quoted mixed case the verbatim key; unquoted
    /// mixed case on a mixed-case key is an error, as it is on a real column.
    #[tokio::test]
    async fn an_alias_path_folds_its_keys_like_a_real_column() {
        let ctx = session();
        let lower = ["a", "b", "c", "d", "e", "f"];
        let upper = ["A", "B", "C", "D", "E", "F"];
        for depth in 1..=6 {
            let (value, path) = nested(depth, &lower, "7", |k| k.to_uppercase());
            let brackets: String = lower[..depth].iter().map(|k| format!("['{k}']")).collect();
            assert_eq!(
                chowder_rows(&ctx, &format!("SELECT {value} AS hit, hit.{path} AS x")).await,
                stock_rows(
                    &ctx,
                    &format!("SELECT {value} AS hit, ({value}){brackets} AS x")
                )
                .await,
                "depth {depth}: hit.{path}"
            );
            let (value, path) = nested(depth, &upper, "7", |k| format!("\"{k}\""));
            let brackets: String = upper[..depth].iter().map(|k| format!("['{k}']")).collect();
            assert_eq!(
                chowder_rows(
                    &ctx,
                    &format!("SELECT {value} AS hit FROM t WHERE hit.{path} = 7 ORDER BY app")
                )
                .await,
                stock_rows(
                    &ctx,
                    &format!(
                        "SELECT {value} AS hit FROM t WHERE ({value}){brackets} = 7 ORDER BY app"
                    )
                )
                .await,
                "depth {depth}: hit.{path}"
            );
            // Unquoted mixed case on mixed-case keys: the folded key doesn't exist, on a real column
            // and on the alias alike.
            let (value, path) = nested(depth, &upper, "7", |k| k.to_owned());
            let real = format!("SELECT st.{path} AS v FROM (SELECT {value} AS st) t");
            assert!(stock_rows_result(&ctx, &real).await.is_err(), "{real}");
            let alias = format!("SELECT {value} AS hit, hit.{path} AS x");
            assert!(chowder_result(&ctx, &alias).await.is_err(), "{alias}");
        }
    }

    async fn stock_rows_result(ctx: &SessionContext, sql: &str) -> DFResult<()> {
        ctx.sql(sql).await?.collect().await.map(|_| ())
    }

    async fn chowder_result(ctx: &SessionContext, sql: &str) -> DFResult<()> {
        let plan = build_query_plan(ctx, sql).await?;
        ctx.execute_logical_plan(plan)
            .await?
            .collect()
            .await
            .map(|_| ())
    }
}
