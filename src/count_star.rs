//! `count(*)` from a source's cheap count probe — the targeted rewrite that makes
//! `SELECT count(*) FROM read_documents('*.pdf')` (or `read_images`) answer from a metadata-only
//! count (pdfium page tree / glob listing) WITHOUT the scan/parse/decode.
//!
//! Why a targeted rule and not exact `TableProvider` statistics: `partition_statistics` is read by
//! MANY optimizer rules (LIMIT planning, projection pushdown, …), so advertising an exact count runs
//! the probe at plan time for `SELECT * … LIMIT 5` too — which, for a source whose count is
//! EXPENSIVE (opening every PDF), breaks chowder's LIMIT short-circuit. This rule instead matches ONLY
//! a bare `count(*)` sitting directly over the source (no GROUP BY, no filter, no LIMIT) and rewrites
//! it to a one-row literal, so the probe fires solely for `count(*)`. See
//! src/count_star.rs.

use datafusion::common::tree_node::Transformed;
use datafusion::common::{Result, ScalarValue};
use datafusion::datasource::source_as_provider;
use datafusion::functions_aggregate::count::Count as BuiltinCount;
use datafusion::logical_expr::{Expr, LogicalPlan, Values};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::PyGenProvider;

/// Logical rule: rewrite `Aggregate(count(*))` over a chowder source-with-count-probe to a literal.
#[derive(Debug, Default)]
pub(crate) struct CountStarProbeRule;

impl CountStarProbeRule {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl OptimizerRule for CountStarProbeRule {
    fn name(&self) -> &str {
        "count_star_from_probe"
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
        let LogicalPlan::Aggregate(agg) = &plan else {
            return Ok(Transformed::no(plan));
        };
        // Exactly `count(*)`: no GROUP BY, a single aggregate, and it's a count-of-rows.
        if !agg.group_expr.is_empty()
            || agg.aggr_expr.len() != 1
            || !is_count_star(&agg.aggr_expr[0])
        {
            return Ok(Transformed::no(plan));
        }
        // The input must reduce (through row-count-PRESERVING nodes) to an unfiltered scan of a
        // chowder source whose count probe answers cheaply; anything else → leave the aggregate alone.
        let Some(count) = count_from_source(agg.input.as_ref()) else {
            return Ok(Transformed::no(plan));
        };
        // Replace the aggregate with a single literal row carrying the aggregate's OWN output schema,
        // so the parent (`count(*) AS n`) still resolves the column by name.
        let row = vec![Expr::Literal(ScalarValue::Int64(Some(count as i64)), None)];
        Ok(Transformed::yes(LogicalPlan::Values(Values {
            schema: agg.schema.clone(),
            values: vec![row],
        })))
    }
}

/// True iff `expr` is `count(<non-null literal>)` — i.e. `count(*)` / `count(1)`, non-distinct, no
/// filter. `count(col)` (counts non-null `col`) and distinct/filtered counts are NOT plain row
/// counts, so they don't qualify.
fn is_count_star(expr: &Expr) -> bool {
    let expr = match expr {
        Expr::Alias(alias) => alias.expr.as_ref(),
        other => other,
    };
    let Expr::AggregateFunction(af) = expr else {
        return false;
    };
    af.func.inner().is::<BuiltinCount>()
        && !af.params.distinct
        && af.params.filter.is_none()
        && matches!(af.params.args.as_slice(), [Expr::Literal(sv, _)] if !sv.is_null())
}

/// Peel row-count-PRESERVING nodes (`SubqueryAlias` / `Projection`) down to a `TableScan`; return
/// its source's exact probe count when the source is a [`PyGenProvider`] with a probe (the planner invokes the probe client-side,
/// while remote readers may delegate counting/source access to their server) — and the scan
/// carries no pushed filter or `fetch` (either would change the row count). `None` otherwise — so a `WHERE` (a `Filter` node)
/// or a `LIMIT` cleanly disqualifies the rewrite.
fn count_from_source(plan: &LogicalPlan) -> Option<usize> {
    match plan {
        LogicalPlan::SubqueryAlias(alias) => count_from_source(alias.input.as_ref()),
        LogicalPlan::Projection(proj) => count_from_source(proj.input.as_ref()),
        LogicalPlan::TableScan(scan) if scan.filters.is_empty() && scan.fetch.is_none() => {
            let provider = source_as_provider(&scan.source).ok()?;
            provider
                .as_ref()
                .downcast_ref::<PyGenProvider>()?
                .probe_row_count()
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field};
    use datafusion::functions_aggregate::count::count_all;
    use datafusion::logical_expr::expr::AggregateFunction;
    use datafusion::logical_expr::{
        AccumulatorFactoryFunction, AggregateUDF, SimpleAggregateUDF, Volatility,
    };

    #[test]
    fn count_star_recognition_requires_datafusions_builtin_count() {
        assert!(is_count_star(&count_all()));

        let accumulator: AccumulatorFactoryFunction = Arc::new(|_| {
            Err(datafusion::common::DataFusionError::NotImplemented(
                "same-named test aggregate is never executed".to_string(),
            ))
        });
        let custom = Arc::new(AggregateUDF::from(SimpleAggregateUDF::new(
            "count",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Immutable,
            accumulator,
            vec![Arc::new(Field::new("count_state", DataType::Int64, false))],
        )));
        let same_named = Expr::AggregateFunction(AggregateFunction::new_udf(
            custom,
            vec![Expr::Literal(ScalarValue::Int64(Some(1)), None)],
            false,
            None,
            vec![],
            None,
        ));

        assert!(!is_count_star(&same_named));
    }
}
