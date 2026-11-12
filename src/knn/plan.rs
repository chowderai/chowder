//! Lower self-kNN before logical optimization. A graph owns its input relation;
//! neither predicates nor limits may cross it. Operands are materialized below
//! the graph in ordinary projections so AI calls retain their concurrent lowering.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields};
use async_trait::async_trait;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{
    plan_err, Column, DFSchema, DFSchemaRef, ExprSchema, Result, ScalarValue,
};
use datafusion::execution::SessionState;
use datafusion::logical_expr::{
    Expr, Extension, LogicalPlan, Projection, UserDefinedLogicalNode, UserDefinedLogicalNodeCore,
};
use datafusion::optimizer::simplify_expressions::{ExprSimplifier, SimplifyContext};
use datafusion::physical_expr::create_physical_expr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_planner::{ExtensionPlanner, PhysicalPlanner};

use super::{nested_neighbors_type, ClusterizeUdf, KnnIndexCache, NeighborsUdf};
use crate::operators::knn::{KnnGraphExec, Surface};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Hash)]
enum GraphSurface {
    Neighbors {
        k: usize,
        carried: Vec<(Column, String)>,
    },
    Cluster {
        k: usize,
        min_similarity_bits: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KnnGraphNode {
    pub(super) input: LogicalPlan,
    embedding: Expr,
    surface: GraphSurface,
    result_name: String,
    schema: DFSchemaRef,
}

impl Hash for KnnGraphNode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.input.hash(state);
        self.embedding.hash(state);
        self.surface.hash(state);
        self.result_name.hash(state);
    }
}

impl PartialOrd for KnnGraphNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (self == other).then_some(Ordering::Equal)
    }
}

impl KnnGraphNode {
    fn new(
        input: LogicalPlan,
        embedding: Expr,
        surface: GraphSurface,
        result_name: String,
    ) -> Result<Self> {
        for column in embedding.column_refs() {
            input.schema().index_of_column(column)?;
        }
        let output_type = match &surface {
            GraphSurface::Neighbors { carried, .. } => {
                nested_neighbors_type(&carried_fields(carried, input.schema())?)
            }
            GraphSurface::Cluster { .. } => DataType::Int64,
        };
        let mut fields: Vec<_> = input
            .schema()
            .iter()
            .map(|(q, f)| (q.cloned(), f.clone()))
            .collect();
        fields.push((None, Arc::new(Field::new(&result_name, output_type, true))));
        let schema = Arc::new(DFSchema::new_with_metadata(
            fields,
            input.schema().as_arrow().metadata().clone(),
        )?);
        Ok(Self {
            input,
            embedding,
            surface,
            result_name,
            schema,
        })
    }
}

fn carried_fields(carried: &[(Column, String)], schema: &DFSchema) -> Result<Fields> {
    carried
        .iter()
        .map(|(col, name)| {
            Ok(Arc::new(Field::new(
                name,
                schema.field_from_column(col)?.data_type().clone(),
                true,
            )))
        })
        .collect()
}

impl UserDefinedLogicalNodeCore for KnnGraphNode {
    fn name(&self) -> &str {
        "KnnGraph"
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }
    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }
    fn expressions(&self) -> Vec<Expr> {
        // These are stored-reference operand slots, not scalar evaluation sites. Exposing
        // their producers here would let generic projection rewrites inline embed()
        // into the blocking graph and bypass the concurrent AI projection operator.
        // necessary_children_exprs declares all dependencies for column pruning.
        vec![]
    }
    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "KnnGraph: {:?}", self.surface)
    }
    fn with_exprs_and_inputs(
        &self,
        _exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        Self::new(
            inputs.remove(0),
            self.embedding.clone(),
            self.surface.clone(),
            self.result_name.clone(),
        )
    }
    fn necessary_children_exprs(&self, output_columns: &[usize]) -> Option<Vec<Vec<usize>>> {
        // A surviving graph needs its operands. PruneUnusedKnnGraphRule removes
        // the operator itself when no consumer needs the appended result.
        let width = self.input.schema().fields().len();
        let mut required: Vec<usize> = output_columns
            .iter()
            .copied()
            .filter(|i| *i < width)
            .collect();
        required.extend(self.embedding.column_refs().into_iter().map(|c| {
            self.input
                .schema()
                .index_of_column(c)
                .expect("graph embedding belongs to its input")
        }));
        if let GraphSurface::Neighbors { carried, .. } = &self.surface {
            required.extend(carried.iter().map(|(c, _)| {
                self.input
                    .schema()
                    .index_of_column(c)
                    .expect("graph payload belongs to its input")
            }));
        }
        required.sort_unstable();
        required.dedup();
        Some(vec![required])
    }
    // Default contracts forbid predicate and limit pushdown across the graph.
}

fn is_knn(expr: &Expr) -> bool {
    matches!(expr, Expr::ScalarFunction(f) if f.func.inner().is::<NeighborsUdf>() || f.func.inner().is::<ClusterizeUdf>())
}

// Preserve the existing constant-expression surface (e.g. k = 1 + 1) while
// resolving parameters before the graph is handed to the optimizer.
fn simplify_constant(expr: &Expr) -> Result<Expr> {
    if !expr.column_refs().is_empty()
        || expr.is_volatile()
        || expr.exists(|e| {
            Ok(matches!(
                e,
                Expr::ScalarSubquery(_) | Expr::Exists(_) | Expr::InSubquery(_)
            ))
        })?
    {
        return Ok(expr.clone());
    }
    ExprSimplifier::new(SimplifyContext::builder().build()).simplify(expr.clone())
}

fn const_integer(function: &str, arg: &str, expr: &Expr) -> Result<usize> {
    let value = simplify_constant(expr)?;
    let signed = match &value {
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => Some(*v as i128),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => Some(*v as i128),
        Expr::Literal(ScalarValue::UInt64(Some(v)), _) => Some(*v as i128),
        Expr::Literal(ScalarValue::UInt32(Some(v)), _) => Some(*v as i128),
        _ => None,
    };
    match signed {
        Some(v) => usize::try_from(v).map_err(|_| datafusion::common::DataFusionError::Plan(format!("{function}() requires a non-negative integer `{arg}`, but got {v}."))),
        None => plan_err!("{function}() requires a constant integer `{arg}`, but got the non-constant expression `{expr}`. Pass a literal (e.g. a number), not a column or a computed value."),
    }
}

fn const_similarity(expr: &Expr) -> Result<f32> {
    let value = simplify_constant(expr)?;
    match &value {
        Expr::Literal(ScalarValue::Float64(Some(v)), _) => Ok(*v as f32),
        Expr::Literal(ScalarValue::Float32(Some(v)), _) => Ok(*v),
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => Ok(*v as f32),
        _ => plan_err!("clusterize() requires a constant numeric `min_similarity`, but got the non-constant expression `{expr}`. Pass a literal (e.g. a number), not a column or a computed value."),
    }
}

fn fresh_name(input: &LogicalPlan, prefix: &str) -> String {
    (0..)
        .map(|i| format!("{prefix}_{i}"))
        .find(|name| !input.schema().has_column_with_unqualified_name(name))
        .unwrap()
}

// Stored struct-field access borrows the original vector buffer, preserving the
// index cache identity without introducing a computed producer projection.
fn stored_reference(expr: &Expr) -> bool {
    match expr {
        Expr::Column(_) => true,
        Expr::ScalarFunction(f)
            if f.func
                .inner()
                .is::<datafusion::functions::core::getfield::GetFieldFunc>() =>
        {
            f.args.first().is_some_and(stored_reference)
                && f.args
                    .iter()
                    .skip(1)
                    .all(|e| matches!(e, Expr::Literal(..)))
        }
        _ => false,
    }
}

/// Existing columns remain references; computed operands get an ordinary producer
/// projection. In particular embed() is never evaluated inside KnnGraphExec.
fn materialize(expr: Expr, input: &LogicalPlan, producers: &mut Vec<Expr>) -> Column {
    if let Expr::Column(col) = &expr {
        return col.clone();
    }
    let mut index = producers.len();
    let name = loop {
        let name = format!("__knn_operand_{index}");
        if !input.schema().has_column_with_unqualified_name(&name)
            && !producers
                .iter()
                .any(|p| matches!(p, Expr::Alias(a) if a.name == name))
        {
            break name;
        }
        index += 1;
    };
    producers.push(expr.alias(&name));
    Column::from_name(name)
}

/// Run on the original, typed plan after neighbors projection expansion, before
/// any optimizer sees a scalar placeholder. Recurse into expression-owned subqueries.
pub(crate) fn lower_self_knn(plan: LogicalPlan) -> Result<LogicalPlan> {
    plan.transform_up(lower_node).map(|t| t.data)
}

fn lower_node(node: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let subqueries = node.map_subqueries(|p| p.transform_up(lower_node))?;
    let node = subqueries.data;
    let mut has_knn = false;
    for expr in node.expressions() {
        has_knn |= expr.exists(|e| Ok(is_knn(e)))?;
    }
    if !has_knn {
        return Ok(Transformed::new(
            node,
            subqueries.transformed,
            subqueries.tnr,
        ));
    }
    if node.inputs().len() != 1 {
        return plan_err!("neighbors()/clusterize() requires a single input relation; move the call into a SELECT over the joined relation");
    }
    let input = node.inputs()[0].clone();
    let original_schema = node.schema().clone();
    let name = fresh_name(&input, "__knn_result");
    let mut found: Option<Expr> = None;
    let mapped = node
        .map_expressions(|expr| {
            let original_name = expr.name_for_alias()?;
            let rewritten = expr.transform_down(|e| {
                if !is_knn(&e) {
                    return Ok(Transformed::no(e));
                }
                let call_name = e.name_for_alias()?;
                if let Some(previous) = &found {
                    if previous != &e {
                        return plan_err!(
                            "only one neighbors()/clusterize() call is supported per SELECT"
                        );
                    }
                } else {
                    found = Some(e);
                }
                Ok(Transformed::yes(
                    Expr::Column(Column::from_name(&name)).alias_if_changed(call_name)?,
                ))
            })?;
            if rewritten.transformed && !matches!(rewritten.data, Expr::GroupingSet(_)) {
                Ok(Transformed::yes(
                    rewritten.data.alias_if_changed(original_name)?,
                ))
            } else {
                Ok(rewritten)
            }
        })?
        .data;
    let Some(Expr::ScalarFunction(call)) = found else {
        return Ok(Transformed::no(mapped));
    };
    let mut producers = vec![];
    let embedding_expr = call.args.first().ok_or_else(|| {
        datafusion::common::plan_datafusion_err!(
            "{}() needs an embedding argument",
            call.func.name()
        )
    })?;
    // Nested self-kNN operands would define an ambiguous second relation boundary.
    for arg in &call.args {
        if arg.exists(|e| Ok(is_knn(e)))? {
            return plan_err!(
                "nested neighbors()/clusterize() operands are not supported; use an input subquery"
            );
        }
    }
    let embedding = if stored_reference(embedding_expr) {
        embedding_expr.clone()
    } else {
        Expr::Column(materialize(embedding_expr.clone(), &input, &mut producers))
    };
    let surface = if call.func.inner().is::<NeighborsUdf>() {
        if call.args.len() < 3 {
            return plan_err!("neighbors(embedding, k, <projection>) needs a projection argument");
        }
        let k = const_integer("neighbors", "k", &call.args[1])?;
        let carried = call.args[2..]
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let field_name = match e {
                    Expr::Column(c) => c.name.clone(),
                    _ => format!("col_{i}"),
                };
                (materialize(e.clone(), &input, &mut producers), field_name)
            })
            .collect();
        GraphSurface::Neighbors { k, carried }
    } else {
        if call.args.len() > 3 {
            return plan_err!("clusterize() expects one to three arguments");
        }
        let min_similarity = call
            .args
            .get(1)
            .map(const_similarity)
            .transpose()?
            .unwrap_or(0.9);
        let k = call
            .args
            .get(2)
            .map(|e| const_integer("clusterize", "k", e))
            .transpose()?
            .unwrap_or(16);
        GraphSurface::Cluster {
            k,
            min_similarity_bits: min_similarity.to_bits(),
        }
    };
    let input = if producers.is_empty() {
        input
    } else {
        let mut exprs: Vec<_> = input
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect();
        exprs.extend(producers);
        LogicalPlan::Projection(Projection::try_new(exprs, Arc::new(input))?)
    };
    let graph = LogicalPlan::Extension(Extension {
        node: Arc::new(KnnGraphNode::new(input, embedding, surface, name)?),
    });
    let rewritten = mapped
        .with_new_exprs(mapped.expressions(), vec![graph])?
        .recompute_schema()?;
    // Filters, sorts and windows pass through their input columns. Hide the
    // graph result/operand slots unless they were selected by the original node.
    let restored = Projection::try_new_with_schema(
        original_schema
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect(),
        Arc::new(rewritten),
        original_schema,
    )?;
    Ok(Transformed::yes(LogicalPlan::Projection(restored)))
}

#[derive(Debug)]
pub(crate) struct KnnGraphPlanner {
    pub(crate) cache: Arc<KnnIndexCache>,
}

#[async_trait]
impl ExtensionPlanner for KnnGraphPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        state: &SessionState,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(graph) = node.as_any().downcast_ref::<KnnGraphNode>() else {
            return Ok(None);
        };
        let schema = logical_inputs[0].schema();
        let embedding = create_physical_expr(&graph.embedding, schema, state.execution_props())?;
        let surface = match &graph.surface {
            GraphSurface::Neighbors { k, carried } => Surface::Nested {
                k: *k,
                nest_cols: carried
                    .iter()
                    .map(|(c, _)| {
                        create_physical_expr(
                            &Expr::Column(c.clone()),
                            schema,
                            state.execution_props(),
                        )
                    })
                    .collect::<Result<_>>()?,
                fields: carried_fields(carried, schema)?,
            },
            GraphSurface::Cluster {
                k,
                min_similarity_bits,
            } => Surface::Cluster {
                k: *k,
                min_similarity: f32::from_bits(*min_similarity_bits),
            },
        };
        Ok(Some(Arc::new(KnnGraphExec::new(
            physical_inputs[0].clone(),
            embedding,
            surface,
            graph.result_name.clone(),
            self.cache.clone(),
        )?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::logical_expr::{create_udf, lit, ScalarUDF, Volatility};

    #[test]
    fn graph_recognition_uses_udf_identity() {
        let foreign = create_udf(
            "neighbors",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Immutable,
            Arc::new(|args| Ok(args[0].clone())),
        );
        assert!(!is_knn(&foreign.call(vec![lit(1_i64)])));
        assert!(is_knn(
            &ScalarUDF::new_from_impl(NeighborsUdf::new()).call(vec![])
        ));
        assert!(is_knn(
            &ScalarUDF::new_from_impl(ClusterizeUdf::new()).call(vec![])
        ));
    }
}
