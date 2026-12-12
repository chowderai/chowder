//! Late physical placement of blocking boundaries. Unknown extension operators
//! and expressions are conservative; names and incremental emission are not
//! evidence of nonblocking execution.
//!
//! DataFusion operators recognized by `native_operator`, whose expressions are
//! all DataFusion built-ins, run without a boundary, as stock DataFusion plans
//! them. Python sources, Chowder UDFs and operators, synchronous file scans and
//! anything unrecognized get one.

use std::any::{Any, TypeId};
use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, OnceLock};

use datafusion::common::{Result, Statistics};
use datafusion::config::ConfigOptions;
use datafusion::datasource::memory::{DataSourceExec, MemorySourceConfig};
use datafusion::datasource::physical_plan::{FileScanConfig, ParquetSource};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr,
    IsNullExpr, LikeExpr, Literal, NegativeExpr, NoOp, NotExpr, TryCastExpr, UnKnownColumn,
};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    utils::JoinFilter, CrossJoinExec, HashJoinExec, NestedLoopJoinExec, SortMergeJoinExec,
};
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::placeholder_row::PlaceholderRowExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties, RecordBatchStream, SendableRecordBatchStream,
};

/// Native structural expressions perform finite in-memory Arrow work. All
/// children must have the same contract. Scalar callbacks default to blocking;
/// get_field is explicitly recognized by implementation type, not its SQL name.
pub(crate) fn nonblocking_expr(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let native = expr.is::<Column>()
        || expr.is::<Literal>()
        || expr.is::<BinaryExpr>()
        || expr.is::<CastExpr>()
        || expr.is::<TryCastExpr>()
        || expr.is::<CaseExpr>()
        || expr.is::<IsNullExpr>()
        || expr.is::<IsNotNullExpr>()
        || expr.is::<NotExpr>()
        || expr.is::<NegativeExpr>()
        || expr.is::<InListExpr>()
        || expr
            .downcast_ref::<ScalarFunctionExpr>()
            .is_some_and(|call| {
                call.fun()
                    .inner()
                    .as_ref()
                    .is::<datafusion::functions::core::getfield::GetFieldFunc>()
            });
    native && expr.children().iter().all(|child| nonblocking_expr(child))
}

/// DataFusion's default scalar, nested and aggregate functions, by implementation type. A UDF
/// registered under a built-in's name has a different type, so it is never mistaken for one.
fn builtin_function_types() -> &'static HashSet<TypeId> {
    static TYPES: OnceLock<HashSet<TypeId>> = OnceLock::new();
    TYPES.get_or_init(|| {
        let scalar = datafusion::functions::all_default_functions()
            .into_iter()
            .chain(datafusion::functions_nested::all_default_nested_functions())
            .map(|f| (f.inner().as_ref() as &dyn Any).type_id());
        let aggregate = datafusion::functions_aggregate::all_default_aggregate_functions()
            .into_iter()
            .map(|f| (f.inner().as_ref() as &dyn Any).type_id());
        scalar.chain(aggregate).collect()
    })
}

/// A DataFusion expression whose evaluation is finite in-memory Arrow work: a native expression
/// node or a built-in function, with every child the same. Chowder UDFs (AI, tokenizer,
/// similarity), Python callbacks and unrecognized expression types are not native.
///
/// A dynamic filter is judged by its children: its producers (TopK, join, aggregate) build every
/// update from them with comparisons, literals and hash lookups.
fn native_expr(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let known = match expr.downcast_ref::<ScalarFunctionExpr>() {
        Some(call) => {
            builtin_function_types().contains(&(call.fun().inner().as_ref() as &dyn Any).type_id())
        }
        None => {
            expr.is::<Column>()
                || expr.is::<Literal>()
                || expr.is::<BinaryExpr>()
                || expr.is::<CastExpr>()
                || expr.is::<TryCastExpr>()
                || expr.is::<CaseExpr>()
                || expr.is::<IsNullExpr>()
                || expr.is::<IsNotNullExpr>()
                || expr.is::<NotExpr>()
                || expr.is::<NegativeExpr>()
                || expr.is::<InListExpr>()
                || expr.is::<LikeExpr>()
                || expr.is::<NoOp>()
                || expr.is::<UnKnownColumn>()
                || expr.is::<DynamicFilterPhysicalExpr>()
        }
    };
    known && expr.children().iter().all(|child| native_expr(child))
}

fn native_join_filter(filter: Option<&JoinFilter>) -> bool {
    filter.is_none_or(|filter| native_expr(filter.expression()))
}

/// A DataFusion built-in operator whose every expression is native. Its polls make no Python
/// calls or synchronous file reads, though one poll may still be long CPU work, such as a
/// nested-loop join. A child that may block gets its own boundary. Operators not listed here (window
/// functions, unnest, Chowder's sources and operators) keep the conservative boundary.
///
/// Of the file scans, only Parquet qualifies: it reads through async object-store I/O. DataFusion's
/// CSV, JSON and Arrow scans poll a synchronous reader over local files. A Parquet scan also
/// evaluates the projection and predicate pushed into it, so those must be native too.
fn native_operator(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
        let source = scan.data_source();
        return source.is::<MemorySourceConfig>()
            || source
                .downcast_ref::<FileScanConfig>()
                .is_some_and(|config| {
                    let file = config.file_source();
                    file.is::<ParquetSource>()
                        && file.filter().is_none_or(|filter| native_expr(&filter))
                        && file.projection().is_none_or(|projection| {
                            projection.iter().all(|column| native_expr(&column.expr))
                        })
                });
    }
    if let Some(project) = plan.downcast_ref::<ProjectionExec>() {
        return project.expr().iter().all(|expr| native_expr(&expr.expr));
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        return native_expr(filter.predicate());
    }
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        let group = aggregate.group_expr();
        return group.expr().iter().all(|(expr, _)| native_expr(expr))
            && group.null_expr().iter().all(|(expr, _)| native_expr(expr))
            && aggregate.aggr_expr().iter().all(|call| {
                builtin_function_types()
                    .contains(&(call.fun().inner().as_ref() as &dyn Any).type_id())
                    && call.expressions().iter().all(native_expr)
                    && call.order_bys().iter().all(|sort| native_expr(&sort.expr))
            })
            && aggregate.filter_expr().iter().flatten().all(native_expr);
    }
    if let Some(sort) = plan.downcast_ref::<SortExec>() {
        return sort.expr().iter().all(|sort| native_expr(&sort.expr));
    }
    if let Some(merge) = plan.downcast_ref::<SortPreservingMergeExec>() {
        return merge.expr().iter().all(|sort| native_expr(&sort.expr));
    }
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        return match repartition.partitioning() {
            Partitioning::Hash(exprs, _) => exprs.iter().all(native_expr),
            Partitioning::RoundRobinBatch(_) | Partitioning::UnknownPartitioning(_) => true,
        };
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return join
            .on()
            .iter()
            .all(|(left, right)| native_expr(left) && native_expr(right))
            && native_join_filter(join.filter());
    }
    if let Some(join) = plan.downcast_ref::<SortMergeJoinExec>() {
        return join
            .on()
            .iter()
            .all(|(left, right)| native_expr(left) && native_expr(right))
            && native_join_filter(join.filter().as_ref());
    }
    if let Some(join) = plan.downcast_ref::<NestedLoopJoinExec>() {
        return native_join_filter(join.filter());
    }
    plan.is::<CrossJoinExec>()
}

/// Whether the query's root should be polled off the thread that waits for it. That thread only
/// moves batches: a single-partition root is polled on a worker unless every operator it runs
/// inline just forwards, slices or merges batches and evaluates no expression. Expression cost
/// depends on the data (one row of a string function can take seconds), not on the operator.
/// Work polled elsewhere (a boundary, or a repartition or merge running its inputs on their own
/// tasks) does not count.
pub(crate) fn root_needs_worker(plan: &Arc<dyn ExecutionPlan>) -> bool {
    fn evaluates_inline(plan: &Arc<dyn ExecutionPlan>) -> bool {
        let polled_elsewhere = plan.is::<BlockingExec>()
            || plan.is::<RepartitionExec>()
            || plan
                .downcast_ref::<CoalescePartitionsExec>()
                .is_some_and(|merge| merge.input().output_partitioning().partition_count() > 1);
        if polled_elsewhere {
            return false;
        }
        let moves_data = if let Some(project) = plan.downcast_ref::<ProjectionExec>() {
            project.expr().iter().all(|expr| expr.expr.is::<Column>())
        } else if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
            let source = scan.data_source();
            source.is::<MemorySourceConfig>()
                || source
                    .downcast_ref::<FileScanConfig>()
                    .is_some_and(|config| {
                        let file = config.file_source();
                        file.is::<ParquetSource>()
                            && file.filter().is_none()
                            && file.projection().is_none_or(|projection| {
                                projection.iter().all(|column| column.expr.is::<Column>())
                            })
                    })
        } else {
            plan.is::<GlobalLimitExec>()
                || plan.is::<LocalLimitExec>()
                || plan.is::<CoalescePartitionsExec>()
                || plan.is::<UnionExec>()
                || plan.is::<crate::operators::ordered_coalesce::OrderedCoalesceExec>()
                || plan.is::<CooperativeExec>()
                || plan.is::<CancelCheckExec>()
                || plan.is::<EmptyExec>()
                || plan.is::<PlaceholderRowExec>()
        };
        !moves_data || plan.children().into_iter().any(evaluates_inline)
    }
    plan.output_partitioning().partition_count() == 1 && evaluates_inline(plan)
}

/// The inputs of native joins get a cancellation check. A join can read its whole input inside one
/// poll without returning `Pending` (for example when no rows match), which cancellation cannot
/// stop. Plan walkers that look for a scan stop at a join, so the check below it hides nothing.
fn is_native_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    native_operator(plan)
        && (plan.is::<HashJoinExec>()
            || plan.is::<SortMergeJoinExec>()
            || plan.is::<NestedLoopJoinExec>()
            || plan.is::<CrossJoinExec>())
}

fn nonblocking_node(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if native_operator(plan) {
        return true;
    }
    if let Some(project) = plan.downcast_ref::<crate::operators::ai_project::AiProjectExec>() {
        return project.nonblocking_poll();
    }
    if let Some(filter) = plan.downcast_ref::<crate::operators::ai_conveyor::AiFilterExec>() {
        return filter.nonblocking_poll();
    }
    plan.is::<BlockingExec>()
        || plan.is::<crate::operators::ordered_coalesce::OrderedCoalesceExec>()
        || plan.is::<CooperativeExec>()
        || plan.is::<CoalescePartitionsExec>()
        || plan.is::<UnionExec>()
        || plan.is::<GlobalLimitExec>()
        || plan.is::<LocalLimitExec>()
        || plan.is::<EmptyExec>()
        || plan.is::<PlaceholderRowExec>()
}

#[derive(Debug)]
pub(crate) struct NonblockingExecutionRule;

impl PhysicalOptimizerRule for NonblockingExecutionRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        fn place(node: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
            // Both wrappers certify their already-rewritten children. Re-running
            // the rule must not wrap their input a second time.
            if node.is::<BlockingExec>() || node.is::<CancelCheckExec>() {
                return Ok(node);
            }
            let children = node
                .children()
                .into_iter()
                .map(|child| place(child.clone()))
                .collect::<Result<Vec<_>>>()?;
            let node = if children.is_empty() {
                node
            } else {
                node.with_new_children(children)?
            };
            let node = if is_native_join(&node) {
                let children = node
                    .children()
                    .into_iter()
                    .map(|child| -> Arc<dyn ExecutionPlan> {
                        if child.is::<CancelCheckExec>() {
                            child.clone()
                        } else {
                            Arc::new(CancelCheckExec {
                                input: child.clone(),
                            })
                        }
                    })
                    .collect();
                node.with_new_children(children)?
            } else {
                node
            };
            if nonblocking_node(&node) {
                Ok(node)
            } else {
                // These two native operators execute and poll their child inline.
                // Merge adjacent boundaries without adding another worker hop.
                // Never do this for an unknown operator or a task-spawning
                // exchange: its child could be polled on a different task.
                let node = if node.is::<ProjectionExec>() || node.is::<FilterExec>() {
                    let children = node
                        .children()
                        .into_iter()
                        .map(|child| {
                            child
                                .downcast_ref::<BlockingExec>()
                                .map_or_else(|| child.clone(), |boundary| boundary.input.clone())
                        })
                        .collect();
                    node.with_new_children(children)?
                } else {
                    node
                };
                Ok(Arc::new(BlockingExec { input: node }))
            }
        }
        place(plan)
    }

    fn name(&self) -> &str {
        "chowder_nonblocking_execution"
    }
    fn schema_check(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::StreamExt;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Unknown {
        input: Arc<dyn ExecutionPlan>,
        calls: Arc<AtomicUsize>,
    }
    impl DisplayAs for Unknown {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "Unknown")
        }
    }
    impl ExecutionPlan for Unknown {
        // A familiar name must not bypass conservative placement.
        fn name(&self) -> &str {
            "DataSourceExec"
        }
        fn properties(&self) -> &Arc<PlanProperties> {
            self.input.properties()
        }
        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }
        fn with_new_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }
        fn execute(&self, _: usize, _: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.schema(),
                futures::stream::empty(),
            )))
        }
    }

    fn memory() -> Arc<dyn ExecutionPlan> {
        let batch =
            RecordBatch::try_from_iter([("n", Arc::new(Int32Array::from(vec![1, 2])) as _)])
                .unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], batch.schema(), None).unwrap()
    }

    #[test]
    fn native_join_inputs_get_a_cancellation_check() {
        let join: Arc<dyn ExecutionPlan> = Arc::new(CrossJoinExec::new(memory(), memory()));
        let rewritten = optimize(join);
        assert!(rewritten.is::<CrossJoinExec>());
        for child in rewritten.children() {
            assert!(child.is::<CancelCheckExec>());
            assert!(child.children()[0].is::<DataSourceExec>());
        }
        // Re-running the rule adds no second check.
        let again = optimize(rewritten.clone());
        assert!(again.children()[0].children()[0].is::<DataSourceExec>());
    }

    #[tokio::test]
    async fn cancellation_check_ends_its_stream_without_pulling_more_input() {
        let batch =
            RecordBatch::try_from_iter([("n", Arc::new(Int32Array::from(vec![1, 2])) as _)])
                .unwrap();
        let input = MemorySourceConfig::try_new_exec(
            &[vec![batch.clone(), batch.clone(), batch.clone()]],
            batch.schema(),
            None,
        )
        .unwrap();
        let token = Arc::new(crate::query_cancel::QueryCancellation::new(false));
        let ctx = Arc::new(TaskContext::default().with_session_config(
            datafusion::prelude::SessionConfig::new().with_extension(Arc::clone(&token)),
        ));
        let mut stream = CancelCheckExec { input }.execute(0, ctx).unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), batch);
        token.cancel();
        let error = stream.next().await.unwrap().unwrap_err().to_string();
        assert!(
            error.contains(crate::query_cancel::CANCELLED_MARKER),
            "{error}"
        );
        assert!(stream.next().await.is_none());
    }

    #[test]
    fn native_memory_and_structural_projection_stay_inline() {
        let input = memory();
        let project: Arc<dyn ExecutionPlan> = Arc::new(
            ProjectionExec::try_new(
                vec![(
                    Arc::new(Column::new("n", 0)) as Arc<dyn PhysicalExpr>,
                    "n".to_owned(),
                )],
                input,
            )
            .unwrap(),
        );
        let rewritten = NonblockingExecutionRule
            .optimize(project, &ConfigOptions::default())
            .unwrap();
        assert!(rewritten.is::<ProjectionExec>());
        assert!(rewritten.children()[0].is::<DataSourceExec>());
    }

    #[test]
    fn callback_names_do_not_bypass_isolation_and_inline_regions_coalesce() {
        use datafusion::arrow::datatypes::DataType;
        use datafusion::logical_expr::{create_udf, Volatility};
        let input: Arc<dyn ExecutionPlan> = Arc::new(Unknown {
            input: memory(),
            calls: Arc::new(AtomicUsize::new(0)),
        });
        let udf = create_udf(
            "get_field",
            vec![DataType::Int32],
            DataType::Int32,
            Volatility::Immutable,
            Arc::new(|args| Ok(args[0].clone())),
        );
        let expr: Arc<dyn PhysicalExpr> = Arc::new(
            ScalarFunctionExpr::try_new(
                Arc::new(udf),
                vec![Arc::new(Column::new("n", 0))],
                input.schema().as_ref(),
                Arc::new(ConfigOptions::default()),
            )
            .unwrap(),
        );
        assert!(!nonblocking_expr(&expr));
        let project: Arc<dyn ExecutionPlan> =
            Arc::new(ProjectionExec::try_new(vec![(expr, "n".to_owned())], input).unwrap());
        let rewritten = NonblockingExecutionRule
            .optimize(project, &ConfigOptions::default())
            .unwrap();
        let boundary = rewritten.downcast_ref::<BlockingExec>().unwrap();
        assert!(boundary.input.is::<ProjectionExec>());
        assert!(boundary.input.children()[0].is::<Unknown>());
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        NonblockingExecutionRule
            .optimize(plan, &ConfigOptions::default())
            .unwrap()
    }

    fn aggregate_count(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        use datafusion::physical_expr::aggregate::AggregateExprBuilder;
        use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};
        let schema = input.schema();
        let count = AggregateExprBuilder::new(
            datafusion::functions_aggregate::count::count_udaf(),
            vec![Arc::new(Column::new("n", 0)) as Arc<dyn PhysicalExpr>],
        )
        .schema(schema.clone())
        .alias("c")
        .build()
        .unwrap();
        Arc::new(
            AggregateExec::try_new(
                AggregateMode::Single,
                PhysicalGroupBy::new_single(vec![(
                    Arc::new(Column::new("n", 0)) as Arc<dyn PhysicalExpr>,
                    "n".to_owned(),
                )]),
                vec![Arc::new(count)],
                vec![None],
                input,
                schema,
            )
            .unwrap(),
        )
    }

    #[test]
    fn builtin_functions_and_operators_stay_inline() {
        use datafusion::arrow::datatypes::DataType;
        let input = memory();
        let abs: Arc<dyn PhysicalExpr> = Arc::new(
            ScalarFunctionExpr::try_new(
                datafusion::functions::math::abs(),
                vec![Arc::new(Column::new("n", 0))],
                input.schema().as_ref(),
                Arc::new(ConfigOptions::default()),
            )
            .unwrap(),
        );
        assert!(native_expr(&abs));
        let project: Arc<dyn ExecutionPlan> =
            Arc::new(ProjectionExec::try_new(vec![(abs, "n".to_owned())], input).unwrap());
        let rewritten = optimize(aggregate_count(project));
        assert!(rewritten.is::<AggregateExec>());
        assert!(rewritten.children()[0].is::<ProjectionExec>());
        assert!(rewritten.children()[0].children()[0].is::<DataSourceExec>());
    }

    #[test]
    fn udf_with_a_builtin_name_is_not_native() {
        use datafusion::arrow::datatypes::DataType;
        use datafusion::logical_expr::{create_udf, Volatility};
        let input = memory();
        let udf = create_udf(
            "abs",
            vec![DataType::Int32],
            DataType::Int32,
            Volatility::Immutable,
            Arc::new(|args| Ok(args[0].clone())),
        );
        let expr: Arc<dyn PhysicalExpr> = Arc::new(
            ScalarFunctionExpr::try_new(
                Arc::new(udf),
                vec![Arc::new(Column::new("n", 0))],
                input.schema().as_ref(),
                Arc::new(ConfigOptions::default()),
            )
            .unwrap(),
        );
        assert!(!native_expr(&expr));
        let project: Arc<dyn ExecutionPlan> =
            Arc::new(ProjectionExec::try_new(vec![(expr, "n".to_owned())], input).unwrap());
        assert!(optimize(project).is::<BlockingExec>());
    }

    #[test]
    fn native_operator_over_unknown_source_isolates_only_the_source() {
        let input: Arc<dyn ExecutionPlan> = Arc::new(Unknown {
            input: memory(),
            calls: Arc::new(AtomicUsize::new(0)),
        });
        let rewritten = optimize(aggregate_count(input));
        assert!(rewritten.is::<AggregateExec>());
        let boundary = rewritten.children()[0]
            .downcast_ref::<BlockingExec>()
            .unwrap();
        assert!(boundary.input.is::<Unknown>());
    }

    #[tokio::test]
    async fn unknown_factory_is_lazy_isolated_and_placement_is_idempotent() {
        let calls = Arc::new(AtomicUsize::new(0));
        let input: Arc<dyn ExecutionPlan> = Arc::new(Unknown {
            input: memory(),
            calls: calls.clone(),
        });
        let rewritten = NonblockingExecutionRule
            .optimize(input, &ConfigOptions::default())
            .unwrap();
        assert!(rewritten.is::<BlockingExec>());
        let again = NonblockingExecutionRule
            .optimize(rewritten.clone(), &ConfigOptions::default())
            .unwrap();
        assert!(Arc::ptr_eq(&rewritten, &again));
        let mut reader = again.execute(0, Arc::new(TaskContext::default())).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(reader.next().await.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

/// Identity execution boundary: same partitions, rows, schema, ordering and
/// statistics. Constructing its stream does not execute the wrapped plan.
#[derive(Debug)]
struct BlockingExec {
    input: Arc<dyn ExecutionPlan>,
}

impl DisplayAs for BlockingExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "BlockingExec")
    }
}

impl ExecutionPlan for BlockingExec {
    fn name(&self) -> &str {
        "BlockingExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children.remove(0),
        }))
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }
    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        self.input.partition_statistics(partition)
    }
    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.clone();
        let cancellation = ctx
            .session_config()
            .get_extension::<crate::query_cancel::QueryCancellation>();
        Ok(super::isolate(
            input.schema(),
            move || input.execute(partition, ctx),
            cancellation,
        ))
    }
}

/// Identity wrapper that ends its stream with the query's cancellation error once the query is
/// cancelled, checked before each pull. It adds no thread hop.
#[derive(Debug)]
struct CancelCheckExec {
    input: Arc<dyn ExecutionPlan>,
}

impl DisplayAs for CancelCheckExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "CancelCheckExec")
    }
}

impl ExecutionPlan for CancelCheckExec {
    fn name(&self) -> &str {
        "CancelCheckExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children.remove(0),
        }))
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }
    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        self.input.partition_statistics(partition)
    }
    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let token = ctx
            .session_config()
            .get_extension::<crate::query_cancel::QueryCancellation>();
        let input = self.input.execute(partition, ctx)?;
        Ok(match token {
            Some(token) => Box::pin(CancelCheck {
                input,
                token,
                done: false,
            }),
            None => input,
        })
    }
}

struct CancelCheck {
    input: SendableRecordBatchStream,
    token: Arc<crate::query_cancel::QueryCancellation>,
    done: bool,
}

impl futures::Stream for CancelCheck {
    type Item = Result<datafusion::arrow::record_batch::RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.done {
            return std::task::Poll::Ready(None);
        }
        if self.token.is_cancelled() {
            self.done = true;
            let marker = crate::query_cancel::marker_for_cancelled(Some(&self.token));
            return std::task::Poll::Ready(Some(Err(datafusion::common::exec_datafusion_err!(
                "{marker}"
            ))));
        }
        self.input.as_mut().poll_next(cx)
    }
}

impl RecordBatchStream for CancelCheck {
    fn schema(&self) -> datafusion::arrow::datatypes::SchemaRef {
        self.input.schema()
    }
}
