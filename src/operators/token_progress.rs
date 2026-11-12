//! Exact progress denominators for the plain `tokenize` / `tokens` scalar UDFs.
//!
//! A `ScalarUDFImpl` is invoked one `RecordBatch` at a time, so `ScalarFunctionArgs::number_rows`
//! is a batch size, not a query denominator. The completed DataFusion physical plan is the first
//! boundary that knows both (a) where the expression will actually be evaluated after optimizer
//! rewrites/CSE and (b) whether the rows entering that operator have exact statistics. We inspect
//! that final plan before execution and publish a total only when every physical occurrence
//! sharing a progress key is exact. Unknown or inexact statistics stay a count-up by design.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::common::stats::Precision;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{BinaryExpr, CaseExpr, Literal};
use datafusion::physical_expr::{Partitioning, PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateInputMode};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    HashJoinExec, NestedLoopJoinExec, PiecewiseMergeJoinExec, SortMergeJoinExec,
    SymmetricHashJoinExec,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::recursive_query::RecursiveQueryExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::partial_sort::PartialSortExec;
use datafusion::physical_plan::sorts::partitioned_topk::PartitionedTopKExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::ExecutionPlan;

use crate::knn_join::KnnJoinExec;
use crate::operators::ai_conveyor::AiFilterExec;
use crate::operators::knn::KnnGraphExec;
use crate::tokenize::{TokenizeUdf, TokensUdf, DEFAULT_TOKENIZER};
use crate::udf_progress::UdfProgress;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Total {
    Exact(u64),
    Unknown,
}

#[derive(Default)]
struct Totals(HashMap<String, Total>);

impl Totals {
    fn observe(&mut self, label: String, rows: Option<u64>) {
        use std::collections::hash_map::Entry;

        match self.0.entry(label) {
            Entry::Vacant(entry) => {
                entry.insert(rows.map_or(Total::Unknown, Total::Exact));
            }
            Entry::Occupied(mut entry) => {
                let combined = match (*entry.get(), rows) {
                    (Total::Exact(left), Some(right)) => {
                        left.checked_add(right).map_or(Total::Unknown, Total::Exact)
                    }
                    _ => Total::Unknown,
                };
                entry.insert(combined);
            }
        }
    }
}

fn exact_rows(plan: &Arc<dyn ExecutionPlan>) -> Option<u64> {
    let statistics = plan.partition_statistics(None).ok()?;
    match &statistics.num_rows {
        Precision::Exact(rows) => u64::try_from(*rows).ok(),
        Precision::Inexact(_) | Precision::Absent => None,
    }
}

/// The runtime counter key must stay byte-for-byte identical to the labels in the two UDF
/// implementations. Detection is by concrete UDF type, not the registered function name.
fn tokenizer_label(expr: &ScalarFunctionExpr) -> Option<String> {
    let inner = expr.fun().inner();
    let kind = if inner.downcast_ref::<TokenizeUdf>().is_some() {
        "tokenize"
    } else if inner.downcast_ref::<TokensUdf>().is_some() {
        "tokens"
    } else {
        return None;
    };
    let path = match expr.args() {
        [_content] => DEFAULT_TOKENIZER.to_string(),
        [_content, path] => {
            let literal = path.downcast_ref::<Literal>()?;
            crate::session::scalar_value_utf8(literal.value())?
        }
        _ => return None,
    };
    Some(format!("{kind}({path})"))
}

fn observe_expr(totals: &mut Totals, expr: &Arc<dyn PhysicalExpr>, rows: Option<u64>) {
    if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        if let Some(label) = tokenizer_label(function) {
            totals.observe(label, rows);
        }
    }

    // DataFusion evaluates CASE branches on filtered remainder batches. Even the WHEN expressions
    // after the first can see fewer rows, and rewrites such as COALESCE/NULLIF/IF use CaseExpr too.
    // Treat the whole subtree as conditional rather than claiming the enclosing operator's count.
    if expr.downcast_ref::<CaseExpr>().is_some() {
        for child in expr.children() {
            observe_expr(totals, child, None);
        }
        return;
    }

    // AND/OR always evaluate the left operand first, but DataFusion may skip or pre-select the
    // right operand from the left result. Its row count is therefore data-dependent even when the
    // enclosing operator's input cardinality is exact.
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        if matches!(binary.op(), Operator::And | Operator::Or) {
            observe_expr(totals, binary.left(), rows);
            observe_expr(totals, binary.right(), None);
            return;
        }
    }

    // Visit nested scalar calls too (`tokens(lower(text))`, aggregate arguments, window keys, ...).
    for child in expr.children() {
        observe_expr(totals, child, rows);
    }
}

fn observe_exprs<'a>(
    totals: &mut Totals,
    exprs: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>,
    rows: Option<u64>,
) {
    for expr in exprs {
        observe_expr(totals, expr, rows);
    }
}

fn observe_sort_exprs<'a>(
    totals: &mut Totals,
    exprs: impl IntoIterator<Item = &'a datafusion::physical_expr::PhysicalSortExpr>,
    rows: Option<u64>,
) {
    for expr in exprs {
        observe_expr(totals, &expr.expr, rows);
    }
}

fn fetch_may_short_circuit_children(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(ai_filter) = plan.downcast_ref::<AiFilterExec>() {
        return exact_rows(ai_filter.progress_input())
            .is_none_or(|rows| (ai_filter.progress_fetch() as u64) < rows);
    }
    let Some(fetch) = plan.fetch() else {
        return false;
    };
    let children = plan.children();
    // A unary fetch cannot bind only when its sole child proves it has no more than `fetch` rows.
    // For multi-input operators (join/union/coalesce over a union), output cardinality and which
    // children will be pulled are not derivable from each child independently, so fail closed.
    match children.as_slice() {
        [child] => exact_rows(child).is_none_or(|rows| (fetch as u64) < rows),
        _ => true,
    }
}

fn collect(plan: &Arc<dyn ExecutionPlan>, totals: &mut Totals, indeterminate: bool) {
    // The recursive term is reset and executed an input-dependent number of times. Its per-pass
    // statistics are not a whole-query denominator, even when exact, so every occurrence inside it
    // must remain unknown. The static term still executes exactly once.
    if let Some(recursive) = plan.downcast_ref::<RecursiveQueryExec>() {
        collect(recursive.static_term(), totals, indeterminate);
        collect(recursive.recursive_term(), totals, true);
        return;
    }

    let input_rows = || {
        if indeterminate {
            None
        } else {
            let rows = plan
                .children()
                .first()
                .and_then(|input| exact_rows(input))?;
            // DataFusion can fuse a LIMIT into expression-owning nodes such as FilterExec. A
            // binding fetch may stop after a data- and batch-dependent prefix, so the child's
            // exact cardinality is only authoritative when the fetch cannot bind.
            match plan.fetch() {
                Some(fetch) if (fetch as u64) < rows => None,
                _ => Some(rows),
            }
        }
    };

    if let Some(ai_filter) = plan.downcast_ref::<AiFilterExec>() {
        let exact_input = if indeterminate {
            None
        } else {
            exact_rows(ai_filter.progress_input())
        };
        // A fused LIMIT may stop between source batches after enough AI matches; its actual raw
        // input count is data- and batch-dependent. Only a provably non-binding fetch preserves the
        // child's exact count. Cheap conjuncts run sequentially and filter between expressions, so
        // only the first sees raw input; later cheap conjuncts and every AI conjunct are
        // survivor-grain and therefore unknown for tokenizer calls nested inside them.
        let cheap_rows = exact_input.filter(|rows| ai_filter.progress_fetch() as u64 >= *rows);
        if let Some((first, rest)) = ai_filter.progress_cheap_exprs().split_first() {
            observe_expr(totals, first, cheap_rows);
            observe_exprs(totals, rest.iter(), None);
        }
        observe_exprs(totals, ai_filter.progress_ai_exprs().iter(), None);
    } else if let Some(knn) = plan.downcast_ref::<KnnGraphExec>() {
        observe_exprs(totals, knn.progress_expressions(), input_rows());
    } else if let Some(knn) = plan.downcast_ref::<KnnJoinExec>() {
        let children = plan.children();
        let query_rows = if indeterminate {
            None
        } else {
            children.first().and_then(|child| exact_rows(child))
        };
        let corpus_rows = if indeterminate {
            None
        } else {
            children.get(1).and_then(|child| exact_rows(child))
        };
        observe_expr(totals, knn.progress_query_expr(), query_rows);
        observe_exprs(totals, knn.progress_corpus_exprs(), corpus_rows);
        if let Some(filter) = knn.progress_filter_expr() {
            // Residual filters run over the generated top-k pairs, not either raw input grain.
            observe_expr(totals, filter, None);
        }
    } else if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let rows = input_rows();
        for expr in projection.expr() {
            observe_expr(totals, &expr.expr, rows);
        }
    } else if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        observe_expr(totals, filter.predicate(), input_rows());
    } else if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        let rows = input_rows();
        observe_exprs(
            totals,
            aggregate.group_expr().expr().iter().map(|(expr, _)| expr),
            rows,
        );
        observe_exprs(
            totals,
            aggregate
                .group_expr()
                .null_expr()
                .iter()
                .map(|(expr, _)| expr),
            rows,
        );
        // Final/PartialReduce stages consume accumulator state. They retain the original aggregate
        // expressions as metadata for state decoding but do not evaluate their arguments, filters,
        // or ordering expressions. Count only stages that consume raw input.
        if aggregate.mode().input_mode() == AggregateInputMode::Raw {
            for expression in aggregate.aggr_expr() {
                observe_exprs(totals, expression.expressions().iter(), rows);
                observe_sort_exprs(totals, expression.order_bys(), rows);
            }
            observe_exprs(totals, aggregate.filter_expr().iter().flatten(), rows);
        }
    } else if let Some(sort) = plan.downcast_ref::<SortExec>() {
        observe_sort_exprs(totals, sort.expr().iter(), input_rows());
    } else if let Some(sort) = plan.downcast_ref::<PartialSortExec>() {
        observe_sort_exprs(totals, sort.expr().iter(), input_rows());
    } else if let Some(sort) = plan.downcast_ref::<PartitionedTopKExec>() {
        observe_sort_exprs(totals, sort.expr().iter(), input_rows());
    } else if let Some(sort) = plan.downcast_ref::<SortPreservingMergeExec>() {
        observe_sort_exprs(totals, sort.expr().iter(), input_rows());
    } else if let Some(window) = plan.downcast_ref::<BoundedWindowAggExec>() {
        let rows = input_rows();
        for expression in window.window_expr() {
            observe_exprs(totals, expression.expressions().iter(), rows);
            observe_exprs(totals, expression.partition_by().iter(), rows);
            observe_sort_exprs(totals, expression.order_by(), rows);
        }
    } else if let Some(window) = plan.downcast_ref::<WindowAggExec>() {
        let rows = input_rows();
        for expression in window.window_expr() {
            observe_exprs(totals, expression.expressions().iter(), rows);
            observe_exprs(totals, expression.partition_by().iter(), rows);
            observe_sort_exprs(totals, expression.order_by(), rows);
        }
    } else if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        if let Partitioning::Hash(exprs, _) = repartition.partitioning() {
            observe_exprs(totals, exprs.iter(), input_rows());
        }
    } else if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        let left = if indeterminate {
            None
        } else {
            exact_rows(join.left())
        };
        let right = if indeterminate {
            None
        } else {
            exact_rows(join.right())
        };
        for (left_expr, right_expr) in join.on() {
            observe_expr(totals, left_expr, left);
            observe_expr(totals, right_expr, right);
        }
        if let Some(filter) = join.filter() {
            // A join filter runs over candidate pairs; child cardinalities cannot determine that
            // comparison count exactly.
            observe_expr(totals, filter.expression(), None);
        }
    } else if let Some(join) = plan.downcast_ref::<SymmetricHashJoinExec>() {
        let left = if indeterminate {
            None
        } else {
            exact_rows(join.left())
        };
        let right = if indeterminate {
            None
        } else {
            exact_rows(join.right())
        };
        for (left_expr, right_expr) in join.on() {
            observe_expr(totals, left_expr, left);
            observe_expr(totals, right_expr, right);
        }
        if let Some(filter) = join.filter() {
            observe_expr(totals, filter.expression(), None);
        }
    } else if let Some(join) = plan.downcast_ref::<SortMergeJoinExec>() {
        let left = if indeterminate {
            None
        } else {
            exact_rows(join.left())
        };
        let right = if indeterminate {
            None
        } else {
            exact_rows(join.right())
        };
        for (left_expr, right_expr) in join.on() {
            observe_expr(totals, left_expr, left);
            observe_expr(totals, right_expr, right);
        }
        if let Some(filter) = join.filter() {
            observe_expr(totals, filter.expression(), None);
        }
    } else if let Some(join) = plan.downcast_ref::<NestedLoopJoinExec>() {
        if let Some(filter) = join.filter() {
            observe_expr(totals, filter.expression(), None);
        }
    } else if let Some(join) = plan.downcast_ref::<PiecewiseMergeJoinExec>() {
        let buffered = if indeterminate {
            None
        } else {
            exact_rows(join.buffered())
        };
        let streamed = if indeterminate {
            None
        } else {
            exact_rows(join.streamed())
        };
        observe_expr(totals, &join.on.0, buffered);
        observe_expr(totals, &join.on.1, streamed);
    }

    let child_indeterminate = indeterminate || fetch_may_short_circuit_children(plan);
    for child in plan.children() {
        collect(child, totals, child_indeterminate);
    }
}

/// Publish exact tokenizer denominators from the final physical plan into this execution's progress
/// authority. No batches are read and no estimates are accepted.
pub(crate) fn declare_exact_totals(plan: &Arc<dyn ExecutionPlan>, progress: &Arc<UdfProgress>) {
    // The common query has no tokenizer expression. Reuse the same exhaustive operator walk in an
    // indeterminate mode to discover calls without requesting partition statistics; only plans
    // containing tokenize()/tokens() pay for cardinality inspection.
    let mut presence = Totals::default();
    collect(plan, &mut presence, true);
    if presence.0.is_empty() {
        return;
    }

    let mut totals = Totals::default();
    collect(plan, &mut totals, false);
    for (label, total) in totals.0 {
        if let Total::Exact(rows) = total {
            progress.declare_expected_rows(&label, rows);
        }
    }
}
