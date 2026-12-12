//! Chowder logical/physical optimizer assembly and built-in UDF registration.

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::config::ConfigOptions;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{internal_datafusion_err, Result};
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::ScalarUDF;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use pyo3::prelude::*;

use crate::ai::memo::InferMemo;
use crate::udf_progress::UdfProgress;

/// A physical-optimizer rule, as DataFusion's rule vector holds them.
type PhysRule = Arc<dyn datafusion::physical_optimizer::PhysicalOptimizerRule + Send + Sync>;

/// Required anchors belong to the pinned DataFusion integration, not optional
/// compatibility hooks. Never silently construct a differently ordered optimizer.
fn required_position<T>(rules: &[T], name: impl Fn(&T) -> &str, anchor: &str) -> Result<usize> {
    rules
        .iter()
        .position(|rule| name(rule) == anchor)
        .ok_or_else(|| {
            internal_datafusion_err!("required DataFusion optimizer rule {anchor:?} is missing")
        })
}

/// Apply Chowder's physical-rule ordering contract to DataFusion's live default list.
///
/// Generic over the rule representation so the ordering itself can be tested with owned rule
/// names. Constructing the production `AiFilterRule` requires a Python callable, but deciding where
/// that rule belongs does not; keeping those concerns separate prevents a pure ordering test from
/// bootstrapping an embedded interpreter.
fn splice_physical_rules<T, F>(
    mut rules: Vec<T>,
    name: F,
    before_filter_pushdown: T,
    after_distribution: [T; 2],
    before_projection_pushdown: [T; 1],
    before_sanity: [T; 5],
) -> Result<Vec<T>>
where
    F: Fn(&T) -> &str,
{
    let before_filter = required_position(&rules, &name, "FilterPushdown")?;
    rules.insert(before_filter, before_filter_pushdown);
    let after_enforce = required_position(&rules, &name, "EnforceDistribution")? + 1;
    for (offset, rule) in after_distribution.into_iter().enumerate() {
        rules.insert(after_enforce + offset, rule);
    }

    let before_projection = required_position(&rules, &name, "ProjectionPushdown")?;
    for (offset, rule) in before_projection_pushdown.into_iter().enumerate() {
        rules.insert(before_projection + offset, rule);
    }

    // Chowder's late rewrites must still pass DataFusion's final distribution/order validation.
    // Keeping the native SanityCheckPlan last turns any future ExecutionPlan contract regression
    // into a planning error instead of a runtime failure or partial result.
    let before_sanity_at = required_position(&rules, &name, "SanityCheckPlan")?;
    for (offset, rule) in before_sanity.into_iter().enumerate() {
        rules.insert(before_sanity_at + offset, rule);
    }
    Ok(rules)
}

/// Parquet footer bounds can omit NaNs that DataFusion's row aggregates include
/// in their floating-point ordering. Keep the bounds as estimates so they cannot
/// be substituted for an exact MIN or MAX.
#[derive(Debug)]
struct ParquetFloatBounds;

impl PhysicalOptimizerRule for ParquetFloatBounds {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            let Some((scan, _)) = plan
                .downcast_ref::<DataSourceExec>()
                .and_then(|exec| exec.downcast_to_file_source::<ParquetSource>())
            else {
                return Ok(Transformed::no(plan));
            };

            let mut statistics = scan.statistics();
            let mut changed = false;
            for (field, column) in scan
                .file_schema()
                .fields()
                .iter()
                .zip(&mut statistics.column_statistics)
            {
                let data_type = field.data_type();
                if !data_type.is_floating()
                    && !matches!(data_type, DataType::Dictionary(_, value) if value.is_floating())
                {
                    continue;
                }
                for bound in [&mut column.min_value, &mut column.max_value] {
                    if matches!(bound, Precision::Exact(_)) {
                        *bound = std::mem::take(bound).to_inexact();
                        changed = true;
                    }
                }
            }

            if !changed {
                return Ok(Transformed::no(plan));
            }
            let config = FileScanConfigBuilder::from(scan.clone())
                .with_statistics(statistics)
                .build();
            Ok(Transformed::yes(DataSourceExec::from_data_source(config)))
        })
        .data()
    }

    fn name(&self) -> &str {
        "parquet_float_bounds"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// DataFusion's physical rules with Chowder rules spliced at name-keyed positions.
///
/// Missing anchors fail session setup. File-scan AI/kNN rewrites must precede
/// ProjectionPushdown and late rewrites must precede SanityCheckPlan; dependency
/// upgrades must explicitly preserve these contracts.
pub(super) fn build_physical_rules(
    ai_models: &crate::operators::ai_rules::AiModelSet,
    memo: &Arc<InferMemo>,
    udf_progress: &Arc<UdfProgress>,
    ai_retirements: &Arc<crate::operators::AiTaskRetirements>,
    budget_factory: Py<PyAny>,
) -> Result<Vec<PhysRule>> {
    let ai_project_filescan: PhysRule = Arc::new(
        crate::operators::ai_rules::AiProjectRule::new(
            ai_models.clone(),
            memo.clone(),
            udf_progress.clone(),
            ai_retirements.clone(),
        )
        .for_file_scans(),
    );
    let mut physical_rules =
        datafusion::physical_optimizer::optimizer::PhysicalOptimizer::new().rules;
    let aggregate_statistics =
        required_position(&physical_rules, |rule| rule.name(), "aggregate_statistics")?;
    physical_rules.insert(aggregate_statistics, Arc::new(ParquetFloatBounds));
    let output_requirements =
        required_position(&physical_rules, |rule| rule.name(), "OutputRequirements")?;
    physical_rules.insert(
        output_requirements,
        Arc::new(crate::operators::streaming_repartition::PartitionStreamingScans),
    );
    // Strip streaming scan repartitioning after EnforceDistribution inserts it.
    // Preserve LIMIT short-circuit without disabling in-memory parallelism.
    let strip_streaming_repartition: PhysRule =
        Arc::new(crate::operators::streaming_repartition::StripStreamingRepartitionRule::new());
    // After EnforceDistribution, order kNN join corpus coalescing deterministically
    // so its fingerprint matches self-kNN and both reuse the same index.
    let knn_join_ordered_coalesce: PhysRule =
        Arc::new(crate::knn_join::KnnJoinOrderedCoalesceRule::new());
    // Late AI rules see fused LIMIT/projection state: filters first, then remaining projections.
    let budget_factory = Arc::new(crate::DeferredPy::decref_only(budget_factory));
    let ai_alias_filter: PhysRule = Arc::new(
        crate::operators::ai_rules::AiFilterRule::new(
            budget_factory.clone(),
            ai_models.clone(),
            memo.clone(),
            udf_progress.clone(),
            ai_retirements.clone(),
        )
        .for_aliases(),
    );
    let ai_filter: PhysRule = Arc::new(crate::operators::ai_rules::AiFilterRule::new(
        budget_factory,
        ai_models.clone(),
        memo.clone(),
        udf_progress.clone(),
        ai_retirements.clone(),
    ));
    let ai_project: PhysRule = Arc::new(crate::operators::ai_rules::AiProjectRule::new(
        ai_models.clone(),
        memo.clone(),
        udf_progress.clone(),
        ai_retirements.clone(),
    ));
    // Once all generic file repartitioning is settled, replace summary-answerable grouping above
    // an indexed MCAP scan with exact per-channel metadata (`DISTINCT` or `COUNT(*)` over supported
    // channel-level scalar dimensions). The rule deduplicates chunk groups by source, so placing it
    // late lets it optimize the final plan shape without multiplying file-level counts.
    let mcap_summary_aggregate: PhysRule = Arc::new(crate::mcap::McapSummaryAggregateRule::new());
    // Merge order-preserving MemTable roots in partition order as the last Chowder
    // rewrite, then let DataFusion’s SanityCheckPlan validate the final contracts.
    let memtable_order: PhysRule =
        Arc::new(crate::operators::ordered_coalesce::MemTableOrderRule::new());

    splice_physical_rules(
        physical_rules,
        |rule| rule.name(),
        ai_alias_filter,
        [strip_streaming_repartition, knn_join_ordered_coalesce],
        [ai_project_filescan],
        [
            ai_filter,
            ai_project,
            mcap_summary_aggregate,
            memtable_order,
            Arc::new(crate::execution_boundary::NonblockingExecutionRule),
        ],
    )
}

/// chowder's LOGICAL optimizer rule list: DataFusion's defaults, AI leaf guards/DeferAiProjectionRule, the `count(*)` probe rule (first,
/// so it sees the bare shape) and the two kNN-join rules, each spliced at a name-keyed position
/// relative to a built-in it depends on. Extracted alongside [`build_physical_rules`]; see there for
/// why the ordering lives in one function.
pub(super) fn build_logical_rules(
) -> Result<Vec<Arc<dyn datafusion::optimizer::OptimizerRule + Send + Sync>>> {
    // Splice kNN lateral handling after DataFusion decorrelation, before pushdowns
    // reshape the correlated top-k residue. Derive from the live default rule list.
    let mut logical_rules = datafusion::optimizer::Optimizer::new().rules;
    for rule in &mut logical_rules {
        if matches!(
            rule.name(),
            "extract_leaf_expressions" | "push_down_leaf_projections"
        ) {
            *rule = Arc::new(super::ai_leaf_guard::AiSafeLeafRule(rule.clone()));
        }
    }
    // Run count probes first, before rewrites obscure the exact count(*)-over-scan
    // shape. LIMIT/SELECT* must never trigger these probes.
    logical_rules.insert(0, Arc::new(crate::count_star::CountStarProbeRule::new()));
    let knn_lateral_at =
        required_position(&logical_rules, |r| r.name(), "decorrelate_lateral_join")? + 1;
    logical_rules.insert(
        knn_lateral_at,
        Arc::new(crate::knn_join::KnnLateralJoinRule::new()),
    );
    // After ordinary projection pruning exposes unused results, eliminate dead
    // self-kNN graphs and their operand producers to a fixed point.
    // Prune the kNN join's `carried` OUTPUT columns that nothing above uses — the projection pushdown
    // the node itself blocks (it opts out of generic pruning to protect its two-child column-index
    // refs). Placed AFTER `optimize_projections` tightens the plan, so an unused corpus column (e.g. a
    // projected raw embedding) surfaces as unreferenced and is dropped before the per-neighbor gather.
    let prune_carried_at =
        required_position(&logical_rules, |r| r.name(), "optimize_projections")? + 1;
    logical_rules.insert(
        prune_carried_at,
        Arc::new(crate::knn::PruneUnusedKnnGraphRule),
    );
    logical_rules.insert(
        prune_carried_at + 1,
        Arc::new(crate::knn_join::PruneKnnJoinCarriedRule::new()),
    );
    // Defer `Sort { Projection(infer/embed) }` to `Projection { Sort }` when the sort keys don't
    // depend on the AI outputs, so TopK truncates BEFORE inference instead of after (the sort peer
    // of the LIMIT-below-`AiProjectExec` pushdown). AFTER `optimize_projections` (+ the kNN prune),
    // so it fires on the tightened shape; the optimizer's later passes re-run `push_down_limit`
    // over the swapped plan, keeping a separate `Limit` fused into the pushed sort's fetch.
    // See src/defer_ai_projection.rs.
    logical_rules.insert(
        prune_carried_at + 2,
        Arc::new(crate::defer_ai_projection::DeferAiProjectionRule::new()),
    );
    Ok(logical_rules)
}

/// Register the non-AI scalar UDFs.
///
/// All of these are plain `ScalarUDFImpl`s, which is load-bearing: `AiFilterRule` decides AI-ness by
/// DOWNCASTING to `PyScalarUdf`, so a plain UDF is automatically treated as a CHEAP conjunct and
/// evaluated ahead of `infer`.
/// They may use rayon inside each UDF invocation; input plans can retain multiple partitions.
/// (`neighbors`/`clusterize` are lowered into relational nodes before optimization.)
pub(super) fn register_builtin_udfs(ctx: &SessionContext, udf_progress: &Arc<UdfProgress>) {
    ctx.register_udf(ScalarUDF::new_from_impl(crate::tokenize::TokenizeUdf::new(
        udf_progress.clone(),
    )));
    ctx.register_udf(ScalarUDF::new_from_impl(crate::tokenize::TokensUdf::new(
        udf_progress.clone(),
    )));

    ctx.register_udf(ScalarUDF::new_from_impl(crate::knn::NeighborsUdf::new()));
    ctx.register_udf(ScalarUDF::new_from_impl(crate::knn::ClusterizeUdf::new()));

    ctx.register_udf(ScalarUDF::new_from_impl(
        crate::similarity::SimilarityUdf::new(),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::physical_optimizer::PhysicalOptimizerRule;

    fn position(names: &[&str], name: &str) -> usize {
        names
            .iter()
            .position(|candidate| *candidate == name)
            .unwrap_or_else(|| panic!("optimizer rule {name:?} is missing from {names:?}"))
    }

    #[test]
    fn missing_physical_anchors_are_errors_not_alternate_orderings() {
        let anchors = [
            "FilterPushdown",
            "EnforceDistribution",
            "ProjectionPushdown",
            "SanityCheckPlan",
        ];
        for missing in anchors {
            let rules = anchors
                .into_iter()
                .filter(|name| *name != missing)
                .collect();
            let error = splice_physical_rules(
                rules,
                |name| *name,
                "alias",
                ["streaming", "knn_order"],
                ["ai_file"],
                ["filter", "project", "mcap", "memtable", "boundary"],
            )
            .unwrap_err();
            assert!(error.to_string().contains(missing), "{error}");
        }
    }

    #[test]
    fn missing_logical_anchors_are_explicit_errors() {
        let defaults = datafusion::optimizer::Optimizer::new().rules;
        for anchor in ["decorrelate_lateral_join", "optimize_projections"] {
            let remaining = defaults
                .iter()
                .filter(|rule| rule.name() != anchor)
                .collect::<Vec<_>>();
            let error = required_position(&remaining, |rule| rule.name(), anchor).unwrap_err();
            assert!(error.to_string().contains(anchor), "{error}");
        }
    }

    #[test]
    fn logical_rule_order_preserves_chowder_splice_contracts() {
        let rules = build_logical_rules().unwrap();
        let names = rules.iter().map(|rule| rule.name()).collect::<Vec<_>>();

        assert_eq!(names.first(), Some(&"count_star_from_probe"));

        let decorrelate = position(&names, "decorrelate_lateral_join");
        assert_eq!(names.get(decorrelate + 1), Some(&"knn_lateral_join"));

        let projection_pruning = position(&names, "optimize_projections");
        assert_eq!(
            names.get(projection_pruning + 1..projection_pruning + 4),
            Some(
                [
                    "prune_unused_knn_graph",
                    "prune_knn_join_carried",
                    "chowder_defer_ai_projection"
                ]
                .as_slice()
            )
        );
    }

    #[test]
    fn physical_rule_order_preserves_chowder_splice_contracts() {
        let defaults = datafusion::physical_optimizer::optimizer::PhysicalOptimizer::new()
            .rules
            .iter()
            .map(|rule| rule.name().to_owned())
            .collect::<Vec<_>>();
        let names = splice_physical_rules(
            defaults,
            String::as_str,
            "chowder_ai_alias_filter_rule".to_owned(),
            [
                "chowder_strip_streaming_repartition".to_owned(),
                "chowder_knn_join_ordered_coalesce".to_owned(),
            ],
            ["chowder_ai_project_rule".to_owned()],
            [
                "chowder_ai_rules_rule".to_owned(),
                "chowder_ai_project_rule".to_owned(),
                "mcap_aggregate_from_summary".to_owned(),
                "MemTableOrderRule".to_owned(),
                "chowder_nonblocking_execution".to_owned(),
            ],
        )
        .unwrap();
        let names = names.iter().map(String::as_str).collect::<Vec<_>>();

        let filter_pushdown = position(&names, "FilterPushdown");
        assert_eq!(
            names.get(filter_pushdown - 1),
            Some(&"chowder_ai_alias_filter_rule")
        );
        let distribution = position(&names, "EnforceDistribution");
        assert_eq!(
            names.get(distribution + 1..distribution + 3),
            Some(
                [
                    "chowder_strip_streaming_repartition",
                    "chowder_knn_join_ordered_coalesce",
                ]
                .as_slice()
            )
        );

        let projection_pushdown = position(&names, "ProjectionPushdown");
        assert_eq!(
            names.get(projection_pushdown.saturating_sub(1)..projection_pushdown),
            Some(["chowder_ai_project_rule"].as_slice())
        );

        let sanity = position(&names, "SanityCheckPlan");
        assert_eq!(
            names.get(sanity.saturating_sub(5)..sanity),
            Some(
                [
                    "chowder_ai_rules_rule",
                    "chowder_ai_project_rule",
                    "mcap_aggregate_from_summary",
                    "MemTableOrderRule",
                    "chowder_nonblocking_execution",
                ]
                .as_slice()
            )
        );
        assert_eq!(sanity, names.len() - 1);
    }

    #[test]
    fn python_free_physical_rules_keep_the_names_used_by_the_order_contract() {
        let models = crate::operators::ai_rules::AiModelSet::new(&[], None, false);
        let memo = Arc::new(InferMemo::new());
        let progress = Arc::new(UdfProgress::default());
        let retirements = Arc::new(crate::operators::AiTaskRetirements::default());

        assert_eq!(
            crate::operators::streaming_repartition::StripStreamingRepartitionRule::new().name(),
            "chowder_strip_streaming_repartition"
        );
        assert_eq!(
            crate::knn_join::KnnJoinOrderedCoalesceRule::new().name(),
            "chowder_knn_join_ordered_coalesce"
        );
        assert_eq!(
            crate::operators::ai_rules::AiProjectRule::new(models, memo, progress, retirements,)
                .name(),
            "chowder_ai_project_rule"
        );
        assert_eq!(
            crate::operators::ordered_coalesce::MemTableOrderRule::new().name(),
            "MemTableOrderRule"
        );
        assert_eq!(
            crate::mcap::McapSummaryAggregateRule::new().name(),
            "mcap_aggregate_from_summary"
        );
    }
}
