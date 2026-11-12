//! The GPU stages of one executed plan, read from the completed physical plan before it runs.
//!
//! A stage is one distinct remote compute face of a query (src/flight/reservation.rs,
//! "Stages"): document parsing (`parse`), media decoding and transcription (`media`), and each AI
//! route. Expressions on one route share a stage; several scans of one face
//! share it too (their count is part of the stage set).
//!
//! The walk opens nothing and needs no server: it reads stage keys from plan nodes. Every AI
//! operator column, every AI call left in a bare position (any expression of a projection, filter,
//! sort, aggregate, window, join or repartition), and every scan tagged with a remote GPU stage is
//! recorded, so the reservation never depends on which DataFusion task starts first. Globs and
//! source lists resolve at execution, but only change how much work a stage has, never which
//! stages exist.

use std::collections::BTreeSet;
use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    HashJoinExec, NestedLoopJoinExec, PiecewiseMergeJoinExec, SortMergeJoinExec,
    SymmetricHashJoinExec,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::partial_sort::PartialSortExec;
use datafusion::physical_plan::sorts::partitioned_topk::PartitionedTopKExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::{ExecutionPlan, Partitioning};

/// The remote GPU stage a source scan runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SourceStage {
    /// `read_documents`: document parsing.
    Parse,
    /// `read_audio` / `read_videos`: media decoding and transcription.
    Media,
}

impl SourceStage {
    pub(crate) fn parse(name: &str) -> Option<Self> {
        match name {
            "parse" => Some(Self::Parse),
            "media" => Some(Self::Media),
            _ => None,
        }
    }
}

/// An AI stage: its route (`infer`, `infer:bool`, `embed`).
pub(crate) type AiStageKey = String;

/// A source scan's cache probe: a Python callable answering whether the scan has work for its
/// stage from the result cache's cheap lookup hints alone (documents: whether some source misses
/// them). Run before the query's reservation; never reads a source's content.
#[derive(Clone)]
pub(crate) struct StageProbe(pub(crate) Arc<crate::python_bridge::DeferredPy>);

impl StageProbe {
    /// Whether the scan needs its stage. A probe that fails says yes: reserving a stage that turns
    /// out idle costs a GPU, while missing one would fail the query at its first miss.
    pub(crate) fn needed(&self) -> bool {
        crate::python_bridge::invoke_stage_probe(&self.0)
    }
}

impl PartialEq for StageProbe {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for StageProbe {}

impl std::fmt::Debug for StageProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StageProbe")
    }
}

/// The GPU stages one executed plan uses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageSet {
    pub(crate) ai: BTreeSet<AiStageKey>,
    /// Remote document scans; `0` means no `parse` stage.
    pub(crate) parse_scans: usize,
    /// Each remote document scan's cache probe (`None`: the scan always needs `parse`), in plan
    /// order. The reservation reserves `parse` only if some scan needs it.
    pub(crate) parse_probes: Vec<Option<StageProbe>>,
    /// Remote media scans; `0` means no `media` stage.
    pub(crate) media_scans: usize,
}

impl StageSet {
    pub(crate) fn is_empty(&self) -> bool {
        self.ai.is_empty() && self.parse_scans == 0 && self.media_scans == 0
    }
}

/// The GPU stages of `plan`.
pub(crate) fn discover(plan: &Arc<dyn ExecutionPlan>) -> StageSet {
    let mut stages = StageSet::default();
    visit(plan, &mut stages);
    stages
}

fn visit(node: &Arc<dyn ExecutionPlan>, stages: &mut StageSet) {
    if let Some(scan) = node.downcast_ref::<crate::PyGenExec>() {
        match scan.gpu_stage() {
            Some(SourceStage::Parse) => {
                stages.parse_scans += 1;
                stages.parse_probes.push(scan.stage_probe().cloned());
            }
            Some(SourceStage::Media) => stages.media_scans += 1,
            None => {}
        }
    }
    let columns = if let Some(filter) =
        node.downcast_ref::<crate::operators::ai_conveyor::AiFilterExec>()
    {
        filter.ai_columns()
    } else if let Some(project) = node.downcast_ref::<crate::operators::ai_project::AiProjectExec>()
    {
        project.ai_columns()
    } else {
        &[]
    };
    let input = node.children().first().map(|child| child.schema());
    for column in columns {
        if column.target.is_remote() {
            stages.ai.insert(column.call.model_key().to_string());
        }
        // An AI call nested in the column's arguments runs as a bare call.
        if let Some(schema) = &input {
            for argument in column.call.argument_exprs() {
                bare_calls(argument, schema, stages);
            }
        }
    }
    for (expr, schema) in expressions(node) {
        bare_calls(&expr, &schema, stages);
    }
    for child in node.children() {
        visit(child, stages);
    }
}

/// Every AI call inside `expr`, a bare call evaluated by the scalar UDF.
fn bare_calls(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef, stages: &mut StageSet) {
    // The visitor never fails, so neither does the walk.
    let _ = expr.apply(|node| {
        if let Some(call) = node.downcast_ref::<ScalarFunctionExpr>() {
            if let Some(key) = crate::operators::ai_rules::ai_stage_of(call, schema) {
                stages.ai.insert(key);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
}

/// The expressions `node` evaluates, each with the schema it is evaluated against.
fn expressions(node: &Arc<dyn ExecutionPlan>) -> Vec<(Arc<dyn PhysicalExpr>, SchemaRef)> {
    let input = || {
        node.children()
            .first()
            .map(|child| child.schema())
            .unwrap_or_else(|| node.schema())
    };
    let mut out = Vec::new();
    if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
        let schema = input();
        out.extend(
            projection
                .expr()
                .iter()
                .map(|projected| (projected.expr.clone(), schema.clone())),
        );
    } else if let Some(filter) = node.downcast_ref::<FilterExec>() {
        out.push((filter.predicate().clone(), input()));
    } else if let Some(filter) = node.downcast_ref::<crate::operators::ai_conveyor::AiFilterExec>()
    {
        // Its cheap conjuncts, and its AI conjuncts as written (their calls are also its
        // columns, recorded above; a call nested in an argument is found here).
        let schema = input();
        out.extend(
            filter
                .progress_cheap_exprs()
                .iter()
                .chain(filter.progress_ai_exprs())
                .map(|conjunct| (conjunct.clone(), schema.clone())),
        );
    } else if let Some(knn) = node.downcast_ref::<crate::operators::knn::KnnGraphExec>() {
        let schema = input();
        out.extend(
            knn.progress_expressions()
                .into_iter()
                .map(|e| (e.clone(), schema.clone())),
        );
    } else if let Some(knn) = node.downcast_ref::<crate::knn_join::KnnJoinExec>() {
        let children = node.children();
        let side = |index: usize| {
            children
                .get(index)
                .map(|child| child.schema())
                .unwrap_or_else(|| node.schema())
        };
        out.push((knn.progress_query_expr().clone(), side(0)));
        let corpus = side(1);
        out.extend(
            knn.progress_corpus_exprs()
                .into_iter()
                .map(|e| (e.clone(), corpus.clone())),
        );
        out.extend(
            knn.progress_filter_expr()
                .map(|e| (e.clone(), node.schema())),
        );
    } else if let Some(sort) = node.downcast_ref::<PartitionedTopKExec>() {
        let schema = input();
        out.extend(sort.expr().iter().map(|e| (e.expr.clone(), schema.clone())));
    } else if let Some(join) = node.downcast_ref::<PiecewiseMergeJoinExec>() {
        out.push((join.on.0.clone(), join.buffered().schema()));
        out.push((join.on.1.clone(), join.streamed().schema()));
    } else if let Some(sort) = node.downcast_ref::<SortExec>() {
        let schema = input();
        out.extend(sort.expr().iter().map(|e| (e.expr.clone(), schema.clone())));
    } else if let Some(sort) = node.downcast_ref::<SortPreservingMergeExec>() {
        let schema = input();
        out.extend(sort.expr().iter().map(|e| (e.expr.clone(), schema.clone())));
    } else if let Some(sort) = node.downcast_ref::<PartialSortExec>() {
        let schema = input();
        out.extend(sort.expr().iter().map(|e| (e.expr.clone(), schema.clone())));
    } else if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
        let schema = aggregate.input_schema();
        let group = aggregate.group_expr();
        out.extend(
            group
                .expr()
                .iter()
                .chain(group.null_expr())
                .map(|(e, _)| (e.clone(), schema.clone())),
        );
        for function in aggregate.aggr_expr() {
            out.extend(
                function
                    .expressions()
                    .into_iter()
                    .chain(function.order_bys().iter().map(|e| e.expr.clone()))
                    .map(|e| (e, schema.clone())),
            );
        }
        out.extend(
            aggregate
                .filter_expr()
                .iter()
                .flatten()
                .map(|e| (e.clone(), schema.clone())),
        );
    } else if let Some(window) = node.downcast_ref::<WindowAggExec>() {
        let schema = input();
        for function in window.window_expr() {
            out.extend(window_expressions(function.as_ref(), &schema));
        }
    } else if let Some(window) = node.downcast_ref::<BoundedWindowAggExec>() {
        let schema = input();
        for function in window.window_expr() {
            out.extend(window_expressions(function.as_ref(), &schema));
        }
    } else if let Some(join) = node.downcast_ref::<HashJoinExec>() {
        out.extend(join_keys(join.on(), node));
        out.extend(
            join.filter()
                .map(|f| (f.expression().clone(), f.schema().clone())),
        );
    } else if let Some(join) = node.downcast_ref::<SortMergeJoinExec>() {
        out.extend(join_keys(join.on(), node));
        out.extend(
            join.filter()
                .as_ref()
                .map(|f| (f.expression().clone(), f.schema().clone())),
        );
    } else if let Some(join) = node.downcast_ref::<SymmetricHashJoinExec>() {
        out.extend(join_keys(join.on(), node));
        out.extend(
            join.filter()
                .map(|f| (f.expression().clone(), f.schema().clone())),
        );
    } else if let Some(join) = node.downcast_ref::<NestedLoopJoinExec>() {
        out.extend(
            join.filter()
                .map(|f| (f.expression().clone(), f.schema().clone())),
        );
    } else if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
        if let Partitioning::Hash(exprs, _) = repartition.partitioning() {
            let schema = input();
            out.extend(exprs.iter().map(|e| (e.clone(), schema.clone())));
        }
    }
    out
}

fn window_expressions(
    function: &dyn datafusion::physical_expr::window::WindowExpr,
    schema: &SchemaRef,
) -> Vec<(Arc<dyn PhysicalExpr>, SchemaRef)> {
    function
        .expressions()
        .into_iter()
        .chain(function.partition_by().iter().cloned())
        .chain(function.order_by().iter().map(|e| e.expr.clone()))
        .map(|e| (e, schema.clone()))
        .collect()
}

/// A join's equality keys: (left, right) expression pairs.
type JoinOn = [(Arc<dyn PhysicalExpr>, Arc<dyn PhysicalExpr>)];

/// A join's key pairs, each side against its own input's schema.
fn join_keys(
    on: &JoinOn,
    node: &Arc<dyn ExecutionPlan>,
) -> Vec<(Arc<dyn PhysicalExpr>, SchemaRef)> {
    let children = node.children();
    let (Some(left), Some(right)) = (children.first(), children.get(1)) else {
        return Vec::new();
    };
    let (left, right) = (left.schema(), right.schema());
    on.iter()
        .flat_map(|(l, r)| [(l.clone(), left.clone()), (r.clone(), right.clone())])
        .collect()
}
