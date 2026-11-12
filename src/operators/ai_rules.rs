//! Physical optimizer rules for AI-aware filters and projections.
//!
//! Split cheap conjuncts from registered AI calls and preserve alias/CTE expression
//! bindings when replacing stock operators. `AiFilterExec` supplies bounded continuous
//! inference and LIMIT short-circuiting; `AiProjectExec` handles projection calls.

use std::sync::Arc;

use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::config::ConfigOptions;
use datafusion::datasource::memory::DataSourceExec;
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::logical_expr::{Operator, Volatility};
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::ExecutionPlan;
use pyo3::prelude::*;

use crate::ai::call::{is_image_type, AiCall, AiColumn, ComputeTarget};
use crate::ai::envelope::embed_dim_from_envelope;
use crate::ai::router::{embed_call_shape, resolve_infer_plan, InputModality, ResolvedInferPlan};
use crate::operators::ai_conveyor::RustFilterPlan;
use crate::operators::ai_project::AiProjectExec;
use crate::session::AiUdfKind;
use crate::DeferredPy;

type Conjunct = Arc<dyn PhysicalExpr>;
type BudgetedInput = (Arc<dyn ExecutionPlan>, Option<Arc<DeferredPy>>);

/// True if a projection over `input` sits in a LINEAR chain above a FILE-scan `DataSourceExec`
/// (parquet/csv/json/arrow) — the source kind whose scan ABSORBS a projection (incl. our AI exprs)
/// into itself via `FileSource::try_pushdown_projection`, which DataFusion's `ProjectionPushdown`
/// does before the late `AiProjectRule` can claim them. We walk DOWN through single-input operators
/// (a `LocalLimitExec`, `CoalesceBatchesExec`, `FilterExec`, … — whatever `ProjectionPushdown` could
/// push the projection through to reach the scan) rather than only checking the immediate child, so
/// e.g. `… FROM <parquet> LIMIT k` (a limit between the projection and the scan) is covered. The
/// walk stops at a leaf or a multi-input node (join/union — a projection there isn't inlined into one
/// scan). Over-approximating is SAFE: claiming a projection that wouldn't have inlined just forms
/// `AiProjectExec` early (the correct, concurrent shape); it never touches a filter PREDICATE (a
/// separate `FilterExec` node), so the `WHERE infer` conveyor is untouched. A `MemTable`
/// (`MemorySourceConfig`), the PyGen document provider, or any non-`FileScanConfig` source never
/// inlines and is left to the late, unscoped rule. Mirrors the inner-`DataSource` downcast in
/// `ordered_coalesce`.
pub(crate) fn projection_reaches_file_scan(input: &Arc<dyn ExecutionPlan>) -> bool {
    let mut node: Arc<dyn ExecutionPlan> = Arc::clone(input);
    loop {
        if let Some(dse) = node.downcast_ref::<DataSourceExec>() {
            return dse.data_source().is::<FileScanConfig>();
        }
        let children = node.children();
        let [single] = children.as_slice() else {
            return false; // leaf (non-file source) or multi-input (join/union) — not inlined
        };
        node = Arc::clone(single);
    }
}

/// True if `sf` is an AI scalar function, identified by its concrete implementation
/// (see [`contains_ai_fn`] for why this is intrinsic rather than a name list).
fn is_ai_fn(sf: &ScalarFunctionExpr) -> bool {
    crate::session::is_ai_udf(sf.fun())
}

/// A Utf8 constant carried by a physical expr (`Literal`), as an owned `String` — `infer`'s schema
/// argument must be a constant, so we read it at plan time. `None` for any non-literal or
/// non-string expr (→ the call falls back to the bare UDF, which errors clearly that the argument
/// must be constant).
fn physical_literal_utf8(expr: &Arc<dyn PhysicalExpr>) -> Option<String> {
    let lit = expr.downcast_ref::<Literal>()?;
    crate::session::scalar_value_utf8(lit.value())
}

/// The AI stage a call runs on remotely: its route (as the call derives it). `None` for a call
/// whose route this plan cannot resolve; it reports its own error when it runs.
pub(crate) fn ai_stage_of(
    sf: &ScalarFunctionExpr,
    input_schema: &Schema,
) -> Option<crate::flight::stages::AiStageKey> {
    detect_ai_call(sf, true, input_schema).map(|call| call.model_key().to_string())
}

/// Detect any AI call → its [`AiCall`]: `infer(document, question, BOOL)` or `embed(value)`,
/// cloning the argument expressions. `embed`'s `normalize` comes from the engine's `EmbedConfig`,
/// and the embedding width `N` is read straight off the resolved return type (`embed`'s
/// `FixedSizeList<f32, N>` envelope, computed at plan time by `return_field_from_args`) — the single
/// resolution point, so the operator never re-resolves it. `None` for an unknown AI fn, wrong arity,
/// or a return type that isn't the resolved envelope (→ falls back to the bare UDF). The projection
/// pivots on this.
fn detect_ai_call(
    sf: &ScalarFunctionExpr,
    embed_normalize: bool,
    input_schema: &Schema,
) -> Option<AiCall> {
    let metadata = crate::session::ai_udf_metadata(sf.fun())?;
    let children = sf.children();
    match metadata.kind {
        // The managed model serves text and images in one Qwen3-VL space.
        AiUdfKind::Embed { .. } if children.len() == 1 => {
            let input_type = children[0].data_type(input_schema).ok()?;
            let shape = embed_call_shape(&input_type);
            Some(AiCall::Embed {
                text: Arc::clone(children[0]),
                normalize: embed_normalize,
                dim: embed_dim_from_envelope(sf.return_type())?,
                vision: shape.modality == InputModality::Image,
            })
        }
        // infer(document, question, '<type>'): the schema (arg 3) is a constant whose one parse
        // supplies the Arrow output type, the JSON Schema (for the grammar) and the cache-key hash.
        // A non-constant schema or an unresolved return type → None (falls back to the bare UDF,
        // which errors clearly).
        AiUdfKind::Infer if children.len() == 3 => {
            let schema_spec = physical_literal_utf8(children[2])?;
            let return_field = sf.return_field(input_schema).ok()?;
            let parsed = crate::session::planned_infer_schema(sf.fun(), &schema_spec).ok()?;
            // Vision-ness = the document arg's data type is an encoded-image column (resolved against
            // the input schema at plan time). Drives the pin only (upgrade the server to the mmproj
            // projector); the transport is data-driven. An unresolvable type declines the operator rewrite, leaving the scalar UDF fallback.
            let input_type = children[0].data_type(input_schema).ok()?;
            // Consume the plan-time decision, reconciled against the same plan-owned schema by the
            // router — the one place that pairing rule lives. A mismatch declines the operator and
            // the bare UDF reports it (`session/ai_udf.rs`).
            let resolved = resolve_infer_plan(return_field.as_ref(), &parsed).ok()?;
            Some(match resolved {
                ResolvedInferPlan::Boolean => AiCall::InferBoolean {
                    document: Arc::clone(children[0]),
                    question: Arc::clone(children[1]),
                },
                ResolvedInferPlan::Generative(schema) => AiCall::Infer {
                    document: Arc::clone(children[0]),
                    question: Arc::clone(children[1]),
                    schema,
                    vision: is_image_type(&input_type),
                },
            })
        }
        _ => None,
    }
}

/// Rewrite the AI conjuncts for the Rust transport: every `infer` or `embed` call becomes a
/// column-ref onto a synthetic envelope column (collected as [`AiColumn`] specs,
/// each carrying ITS OWN model pin + in-flight window), while the surrounding structure —
/// `['output']`, nested field access, comparisons, negation, `AND`, multiple conjuncts — is left for
/// `PhysicalExpr` evaluation over the augmented row. This is what lets the conveyor handle EVERY
/// filter shape GIL-free over ANY AI function used as a predicate (`WHERE infer(..., BOOL).output`,
/// `WHERE infer(...).output.flag`, or the two composed).
///
/// `None` (→ the conveyor doesn't fire; the stock `FilterExec`'s registered UDF runs) if ANY AI call
/// is non-canonical (wrong arity, a non-constant schema) OR its model isn't pinned (a remote
/// engine that advertised no endpoint). The `column_offset` is the input width (envelope columns are
/// appended after the input columns).
fn rewrite_ai_conjuncts(
    models: &AiModelSet,
    ai: &[Conjunct],
    column_offset: usize,
    input_schema: &Schema,
) -> Option<(Vec<AiColumn>, Vec<Conjunct>)> {
    let mut specs: Vec<AiColumn> = Vec::new();
    let mut rewritten: Vec<Conjunct> = Vec::new();
    let mut bail = false;
    for conjunct in ai {
        let r = conjunct
            .clone()
            .transform_down(|e| {
                let Some(sf) = e.downcast_ref::<ScalarFunctionExpr>() else {
                    return Ok(Transformed::no(e));
                };
                if !is_ai_fn(sf) {
                    return Ok(Transformed::no(e));
                }
                // ANY AI function is eligible as a predicate — detect it (infer/embed) and
                // select ITS model's pin + window. A non-canonical call or an unpinned model bails
                // the whole filter to the stock UDF (which then errors/type-errors clearly).
                let Some(call) = detect_ai_call(sf, models.embed_normalize, input_schema) else {
                    bail = true;
                    return Ok(Transformed::no(e));
                };
                let Some((target, window)) = models.route_for(&call) else {
                    bail = true;
                    return Ok(Transformed::no(e));
                };
                let field_metadata = sf.return_field(input_schema)?.metadata().clone();
                let k = specs
                    .iter()
                    .position(|s| s.call == call)
                    .unwrap_or_else(|| {
                        let k = specs.len();
                        let is_const = call.is_constant();
                        specs.push(AiColumn {
                            call,
                            field_name: format!("__ai_{k}"),
                            field_metadata,
                            target,
                            window,
                            is_const,
                        });
                        k
                    });
                let column = Column::new(&specs[k].field_name, column_offset + k);
                Ok(Transformed::yes(Arc::new(column) as Conjunct))
            })
            .ok()?
            .data;
        rewritten.push(r);
    }
    if bail || specs.is_empty() {
        return None;
    }
    Some((specs, rewritten))
}

/// The conveyor's per-row scratch schema for the Rust path: the input fields followed by one
/// envelope field per spec (each spec's function type), so the row + its computed envelopes can be
/// assembled into one batch and the rewritten predicate evaluated against it.
fn augmented_filter_schema(input: &SchemaRef, specs: &[AiColumn]) -> SchemaRef {
    let mut fields: Vec<Field> = input.fields().iter().map(|f| f.as_ref().clone()).collect();
    for s in specs {
        fields.push(
            Field::new(&s.field_name, s.call.envelope_type(), true)
                .with_metadata(s.field_metadata.clone()),
        );
    }
    Arc::new(Schema::new(fields).with_metadata(input.metadata().clone()))
}

/// Create the shared growable `RowBudget` (a `chowder.pipeline` Python object) the scan paces
/// on and the conveyor grants to, by calling the factory `ChowderSession` injected at
/// construction (kept Python-side so this layer stays uniform with the other injected
/// callables — see [`AiFilterRule::budget_factory`]).
fn new_dynamic_budget(factory: &Py<PyAny>) -> DFResult<Py<PyAny>> {
    Python::attach(|py| -> PyResult<Py<PyAny>> { Ok(factory.bind(py).call0()?.unbind()) })
        .map_err(|e| exec_datafusion_err!("dynamic budget construction failed: {e}"))
}

/// Count the chowder scans below `plan` that do NOT already carry a dynamic parse budget.
/// The rule wires a budget only when there's exactly one such scan, so a nested AI filter
/// (an inner operator already budgeted the shared scan) does not install a SECOND budget —
/// which would overwrite the scan's handle, orphan the inner grantor, and degrade the parse
/// to anti-starvation pacing. Already-budgeted/non-PyGen scans do not count; more than one unbudgeted
/// PyGen scan disqualifies a plan. Other budget-free
/// shapes are excluded.
fn count_unbudgeted_pygen_scans(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let self_hit = plan
        .downcast_ref::<crate::PyGenExec>()
        .is_some_and(|s| !s.has_budget()) as usize;
    self_hit
        + plan
            .children()
            .into_iter()
            .map(count_unbudgeted_pygen_scans)
            .sum::<usize>()
}

/// True if `expr` (or any sub-expression) calls an AI scalar function. AI-ness is
/// INTRINSIC — we identify the UDF's concrete AI implementation — so there is NO name
/// list to keep in sync, every function the session registered as AI is recognized,
/// and a user's plain UDF (even one named `infer`) is correctly NOT treated as AI.
fn contains_ai_fn(expr: &Arc<dyn PhysicalExpr>) -> bool {
    if let Some(sf) = expr.downcast_ref::<ScalarFunctionExpr>() {
        if is_ai_fn(sf) {
            return true;
        }
    }
    expr.children().iter().any(|c| contains_ai_fn(c))
}

/// Only AI envelopes are carried by the filter rewrite. An ordinary volatile
/// projection (e.g. random() AS r) must stay materialized below it, or an AI
/// argument could observe a different r from the returned row.
fn contains_volatile_outside_ai(expr: &Conjunct) -> bool {
    if let Some(sf) = expr.downcast_ref::<ScalarFunctionExpr>() {
        if is_ai_fn(sf) {
            return false;
        }
        if sf.fun().signature().volatility == Volatility::Volatile {
            return true;
        }
    }
    expr.children()
        .iter()
        .any(|c| contains_volatile_outside_ai(c))
}

/// Peel consecutive `ProjectionExec`s below `input`, rewriting `pred` into the
/// innermost input's coordinates as it goes (DataFusion's own unprojection —
/// the inverse rewrite its projection-pushdown machinery uses), stopping as
/// soon as an AI fn is exposed. Returns the peeled NODES, top-down, for
/// re-application above the operator. This undoes the alias indirection a
/// CTE/subquery introduces (`WHERE hit.output` over `SELECT infer(content,…, BOOL) AS
/// hit`). The filter MUST carry the evaluated envelopes back to the peeled
/// projections: recomputing them would make SQL correctness depend on cache
/// admission, eviction, and model determinism.
fn peel_projections(
    pred: &mut Conjunct,
    input: &mut Arc<dyn ExecutionPlan>,
) -> DFResult<Vec<Arc<dyn ExecutionPlan>>> {
    let mut peeled = Vec::new();
    while let Some(proj) = input.downcast_ref::<ProjectionExec>() {
        if proj
            .expr()
            .iter()
            .any(|e| contains_volatile_outside_ai(&e.expr))
        {
            break;
        }
        let projects_ai = proj.expr().iter().any(|e| contains_ai_fn(&e.expr));
        *pred = proj.projection_expr().unproject_expr(pred)?;
        let inner = Arc::clone(proj.input());
        peeled.push(Arc::clone(input));
        *input = inner;
        if projects_ai && contains_ai_fn(pred) {
            break;
        }
    }
    Ok(peeled)
}

/// A `ProjectionExec` selecting `indices` (by position) from `input`'s schema — the
/// column-selection a `FilterExec` fuses into its own `projection` to drop a helper
/// column. We re-apply it ON TOP of the rebuilt operator when the peel fired AND the
/// filter carried a projection: DataFusion extracts a complex predicate like
/// `get_field(infer(content,'q', BOOL), 'output')` into a `ProjectionExec` column and gives
/// the `FilterExec` a projection to drop it — so after peeling that projection to expose
/// the AI fn, the trailing column-selection has to be reinstated to restore the output schema.
pub(crate) fn project_columns(
    input: Arc<dyn ExecutionPlan>,
    indices: &[usize],
) -> DFResult<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = indices
        .iter()
        .map(|&i| {
            let f = schema.field(i);
            (
                Arc::new(Column::new(f.name(), i)) as Arc<dyn PhysicalExpr>,
                f.name().to_string(),
            )
        })
        .collect();
    Ok(Arc::new(ProjectionExec::try_new(exprs, input)?))
}

/// Split a predicate into top-level `AND` conjuncts, partitioned into cheap (no AI fn)
/// and AI conjuncts. `AND` is commutative, so evaluating cheap-then-AI yields the same
/// rows — but the model only ever runs on rows that survived the cheap filters.
fn split_conjuncts(pred: &Conjunct, cheap: &mut Vec<Conjunct>, ai: &mut Vec<Conjunct>) {
    if let Some(be) = pred.downcast_ref::<BinaryExpr>() {
        if *be.op() == Operator::And {
            split_conjuncts(be.left(), cheap, ai);
            split_conjuncts(be.right(), cheap, ai);
            return;
        }
    }
    if contains_ai_fn(pred) {
        ai.push(pred.clone());
    } else {
        cheap.push(pred.clone());
    }
}

/// Registered route wiring shared by filter and projection planning. Local routes
/// carry model pins; remote routes use the session's Flight endpoint and negotiate
/// capacity at execution. Neither rule invents a target or capacity for an absent route.
#[derive(Clone, Debug)]
pub(crate) struct AiModelSet {
    /// Route-keyed compute wiring shared by pin and concurrency lookup.
    by_route: std::collections::HashMap<(String, String), AiFace>,
    /// The session-scoped remote compute endpoint (`Engine(location=…)` / env fallback), resolved once
    /// in `ChowderSession::new`. `Some` = every AI call in this operator offloads over Arrow Flight (no
    /// pin needed — the server owns residency); `None` = local. Uniform across the session, so it makes
    /// a call RUNNABLE in the operator even when its pin is `None` (the remote-Flight path).
    remote: Option<crate::flight::RemoteConfig>,
    /// The `EmbedConfig` normalize knob — engine-wide rather than per function, so it stays here
    /// rather than on a face. `detect_ai_call` stamps it on an `embed` call.
    embed_normalize: bool,
}

/// One AI function's compute wiring, as the rules need it.
#[derive(Clone, Debug)]
struct AiFace {
    /// `pin_*()` → `(url, lease, model, model_hash, api_key, concurrency)` plus an optional seventh
    /// route-specific contract/geometry element, making that model resident. `Some`
    /// whenever the model is pinned (local always); `None` for a remote engine — the server owns
    /// residency and the call routes to Flight.
    pin: Option<Arc<DeferredPy>>,
    /// This route's resolved concurrency → its in-flight window W
    /// (`CHOWDER_AI_CONVEYOR_WINDOW` overrides).
    window: usize,
}

impl AiModelSet {
    /// Built straight from the session's prepared AI functions — the SAME values that register the
    /// UDFs, so a per-function fact (a pin, a window) cannot describe one and not the other. Takes
    /// the prepared functions by reference and copies registered route pins/windows keyed by function and route.
    pub(crate) fn new(
        faces: &[crate::session::PreparedAiFn],
        remote: Option<crate::flight::RemoteConfig>,
        embed_normalize: bool,
    ) -> Self {
        Self {
            by_route: faces
                .iter()
                .flat_map(|f| {
                    f.routes.iter().map(|route| {
                        (
                            (f.name.clone(), route.name.clone()),
                            AiFace {
                                pin: route.pin.clone(),
                                window: route.window,
                            },
                        )
                    })
                })
                .collect(),
            remote,
            embed_normalize,
        }
    }

    /// Resolve both facts from the same registered route. Missing wiring leaves
    /// the expression with the scalar UDF, which retains its normal diagnostics.
    fn route_for(&self, call: &AiCall) -> Option<(ComputeTarget, usize)> {
        let route = self
            .by_route
            .get(&(call.face().to_string(), call.route().to_string()))?;
        let target = ComputeTarget::resolve(route.pin.clone(), self.remote.clone())?;
        Some((target, route.window))
    }

    /// True if this operator has ANY compute target — a locally pinned model OR a remote Flight
    /// endpoint (`Engine(location=…)`). When false the rule is inert (no model host, no endpoint), so
    /// the projection falls through to the stock UDF path (which then errors clearly). Remote mode has
    /// no pins (the server owns residency), so `remote` MUST count here or `AiProjectExec` never forms.
    fn any_target(&self) -> bool {
        self.remote.is_some() || self.by_route.values().any(|f| f.pin.is_some())
    }
}

#[cfg(test)]
mod route_tests {
    use super::*;

    #[test]
    fn remote_target_requires_registered_route_wiring() {
        let mut models = AiModelSet::new(
            &[],
            crate::flight::RemoteConfig::resolve(Some("http://127.0.0.1:1".into()), None).unwrap(),
            true,
        );
        let call = AiCall::InferBoolean {
            document: Arc::new(Column::new("content", 0)),
            question: Arc::new(Column::new("question", 1)),
        };
        // An endpoint alone must not create a route with an invented capacity.
        assert!(models.route_for(&call).is_none());
        models.by_route.insert(
            (call.face().into(), call.route().into()),
            AiFace {
                pin: None,
                window: 7,
            },
        );
        assert!(matches!(
            models.route_for(&call),
            Some((ComputeTarget::Remote(_), 7))
        ));
        // Registered metadata alone does not make an unpinned local route runnable.
        models.remote = None;
        assert!(models.route_for(&call).is_none());
    }
}

#[derive(Debug)]
pub(crate) struct AiFilterRule {
    /// Zero-arg Python callable returning a fresh dynamic `RowBudget`, injected by
    /// `ChowderSession` at construction. Kept here (rather than importing
    /// `chowder.pipeline.RowBudget` by name at plan time) so the Rust↔Python seam is uniform
    /// with the other injected callables (the `read_documents` provider + the `infer`
    /// predicate) — the budget recipe stays in Python, resolved once at startup.
    budget_factory: Arc<DeferredPy>,
    /// Registered per-function compute targets/windows, including negotiated remote routes.
    /// See [`AiModelSet`] for local pins and remote execution configuration.
    models: AiModelSet,
    /// The session's durable result cache. Alias reuse travels in row columns,
    /// independently of memo admission and transport completion.
    memo: Arc<crate::ai::memo::InferMemo>,
    /// Fallback inference counters; execution builds replace these from TaskContext.
    progress: Arc<crate::udf_progress::UdfProgress>,
    /// Session-owned cancellation barrier for abandoned local-AI executions.
    retirements: Arc<super::AiTaskRetirements>,
    /// Claim aliased filters before generic physical pushdown can inline their
    /// AI expressions across projections/UNION. Direct predicates stay late.
    aliases_only: bool,
}

impl AiFilterRule {
    pub(crate) fn new(
        budget_factory: Arc<DeferredPy>,
        models: AiModelSet,
        memo: Arc<crate::ai::memo::InferMemo>,
        progress: Arc<crate::udf_progress::UdfProgress>,
        retirements: Arc<super::AiTaskRetirements>,
    ) -> Self {
        Self {
            budget_factory,
            models,
            memo,
            progress,
            retirements,
            aliases_only: false,
        }
    }

    pub(crate) fn for_aliases(mut self) -> Self {
        self.aliases_only = true;
        self
    }

    fn materialize_projections(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        AiProjectRule::new(
            self.models.clone(),
            self.memo.clone(),
            self.progress.clone(),
            self.retirements.clone(),
        )
        .optimize(plan, config)
    }

    fn bind_budget(&self, input: Arc<dyn ExecutionPlan>, fetch: usize) -> DFResult<BudgetedInput> {
        if fetch == usize::MAX || count_unbudgeted_pygen_scans(&input) != 1 {
            return Ok((input, None));
        }
        let handle = Arc::new(DeferredPy::decref_only(new_dynamic_budget(
            &self.budget_factory,
        )?));
        let input = input
            .transform_up(|node| {
                if let Some(scan) = node.downcast_ref::<crate::PyGenExec>() {
                    if !scan.has_budget() {
                        return Ok(Transformed::yes(
                            Arc::new(scan.with_budget(handle.clone())) as Arc<dyn ExecutionPlan>
                        ));
                    }
                }
                Ok(Transformed::no(node))
            })?
            .data;
        Ok((input, Some(handle)))
    }
}

impl PhysicalOptimizerRule for AiFilterRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let transformed = plan.transform_up(|node| {
            // An early alias filter may acquire a fetch during LimitPushdown.
            // Install its parse budget now, using the same late binding as other filters.
            if !self.aliases_only {
                if let Some(filter) =
                    node.downcast_ref::<crate::operators::ai_conveyor::AiFilterExec>()
                {
                    let (input, budget) =
                        self.bind_budget(filter.progress_input().clone(), filter.progress_fetch())?;
                    if let Some(budget) = budget {
                        return Ok(Transformed::yes(filter.with_budget(input, budget)));
                    }
                    return Ok(Transformed::no(node));
                }
            }
            let Some(filter) = node.downcast_ref::<FilterExec>() else {
                return Ok(Transformed::no(node));
            };
            let mut pred = filter.predicate().clone();
            let mut input = filter.input().clone();
            // The alias shape: a CTE/subquery names the AI expression
            // (`SELECT infer(…, BOOL) AS hit … WHERE hit.output`) and plans as
            // Filter(column-ref) over Projection(ai-fn AS column) — DataFusion
            // won't push a filter through an expensive expression, so the AI
            // call hides BELOW the predicate and the textual-predicate check
            // misses it. peel_projections exposes it; the peeled projections
            // are re-applied ON TOP of AiFilterExec in the rebuild below.
            // Also resolve aliases when the predicate already contains another
            // AI call: mixed alias/direct predicates must share the same value contract.
            let peeled = peel_projections(&mut pred, &mut input)?;
            if self.aliases_only
                && input.downcast_ref::<ProjectionExec>().is_some_and(|proj| {
                    proj.expr()
                        .iter()
                        .any(|e| contains_volatile_outside_ai(&e.expr))
                })
            {
                // The peel deliberately stopped at a genuinely volatile projection.
                // Materialize its AI cells before generic pushdown can duplicate them;
                // leave ordinary volatile expressions at their original evaluation site.
                return Ok(Transformed::yes(
                    self.materialize_projections(node, _config)?,
                ));
            }
            if self.aliases_only && peeled.is_empty() {
                return Ok(Transformed::no(node));
            }
            if !contains_ai_fn(&pred) {
                return Ok(Transformed::no(node));
            }
            // Without LIMIT, the conveyor still performs cheap-first pruning; only quota
            // truncation and early exit are disabled.
            let fetch = filter.fetch().unwrap_or(usize::MAX);
            // Split the predicate into CHEAP conjuncts (no AI fn) and AI conjuncts. The conveyor
            // prunes on the cheap ones (vectorized) before the model, then evaluates the AI conjuncts
            // per row in its continuous feed (`contains_ai_fn` was true, so `ai` is non-empty).
            let mut cheap = Vec::new();
            let mut ai = Vec::new();
            split_conjuncts(&pred, &mut cheap, &mut ai);
            // Replace canonical AI calls with computed envelope columns; PhysicalExpr handles
            // the surrounding predicate. Decline to the stock UDF if any call lacks a valid
            // route or shape, retaining its normal diagnostics.
            let input_width = input.schema().fields().len();
            let Some((specs, rewritten_ai)) =
                rewrite_ai_conjuncts(&self.models, &ai, input_width, &input.schema())
            else {
                return Ok(Transformed::no(node));
            };
            if !peeled.is_empty() && specs.iter().any(|s| s.is_const) {
                // Reuse the projection conveyor's compute-once constant cells.
                // Do not turn a constant alias into one evaluation per filter row.
                let materialized = self.materialize_projections(node, _config)?;
                return Ok(Transformed::yes(materialized));
            }
            if specs.iter().all(|s| s.is_const) {
                // Direct constant predicates retain the stock scalar path.
                return Ok(Transformed::no(node));
            }
            // Each row fans out to every model, so use the smallest model concurrency.
            // specs is non-empty after rewrite_ai_conjuncts; the fallback is unreachable.
            let window = specs.iter().map(|s| s.window).min().unwrap_or(1);
            let rust_plan = RustFilterPlan {
                augmented_schema: augmented_filter_schema(&input.schema(), &specs),
                retain_envelopes: !peeled.is_empty(),
                specs,
                rewritten_ai,
                memo: self.memo.clone(),
                progress: self.progress.clone(),
            };
            // Dynamic parse budget (only now that we've committed to firing): when a finite fetch sits
            // over exactly ONE un-budgeted chowder scan, create a shared growable RowBudget, install it
            // on the scan (which paces its parse on it), and make the conveyor the grantor — it tops
            // the budget up from observed selectivity (src/row_budget.rs),
            // page-grain flow control under the WHERE-blocked LIMIT. Zero or multiple un-budgeted
            // scans (joins), or no LIMIT: no budget, cooperative-close. A scan an inner AI filter
            // already budgeted is left alone — a second handle would orphan the inner grantor + stall.
            let (input, budget) = self.bind_budget(input, fetch)?;
            // When the peel fired, the operator runs over the peeled-to input (the scan),
            // whose schema the filter's projection no longer indexes — so the operator
            // carries NO projection (full input width), the peeled projections rebuild that
            // schema on top, and the filter's own projection (a column-selection DataFusion
            // fuses in when it extracts a complex predicate like get_field(infer(…, BOOL),'output')
            // into a projection column) is re-applied as a final ProjectionExec. When the peel
            // did NOT fire, the predicate held the AI fn directly: pass filter.projection()
            // straight through, exactly as before.
            let peeled_fired = !peeled.is_empty();
            let (ai_projection, out_schema) = if peeled_fired {
                (None, rust_plan.augmented_schema.clone())
            } else {
                (filter.projection().clone(), filter.schema())
            };
            // Coalesce to one input partition to avoid N×W model requests. This rule runs
            // after EnforceDistribution, so required_input_distribution alone is insufficient.
            let input = crate::operators::ordered_coalesce::coalesce_if_multipartition(input);
            // Rewrite only the bottom peeled projection: its expressions use
            // the same input coordinates as the filter's calls. Higher aliases
            // already refer to the columns this projection produces.
            let mut bottom_exprs = peeled
                .last()
                .map(|node| {
                    let proj = node
                        .downcast_ref::<ProjectionExec>()
                        .expect("peeled projection");
                    proj.expr()
                        .iter()
                        .map(|expr| {
                            let rewritten = expr
                                .expr
                                .clone()
                                .transform_down(|e| {
                                    let Some(sf) = e.downcast_ref::<ScalarFunctionExpr>() else {
                                        return Ok(Transformed::no(e));
                                    };
                                    let Some(call) = detect_ai_call(
                                        sf,
                                        self.models.embed_normalize,
                                        &input.schema(),
                                    ) else {
                                        return Ok(Transformed::no(e));
                                    };
                                    let Some(k) =
                                        rust_plan.specs.iter().position(|s| s.call == call)
                                    else {
                                        return Ok(Transformed::no(e));
                                    };
                                    Ok(Transformed::yes(Arc::new(Column::new(
                                        &rust_plan.specs[k].field_name,
                                        input_width + k,
                                    ))
                                        as Conjunct))
                                })?
                                .data;
                            Ok((rewritten, expr.alias.clone()))
                        })
                        .collect::<DFResult<Vec<_>>>()
                })
                .transpose()?;
            let mut rebuilt: Arc<dyn ExecutionPlan> =
                Arc::new(crate::operators::ai_conveyor::AiFilterExec::new(
                    input,
                    cheap,
                    ai,
                    fetch,
                    window,
                    ai_projection,
                    out_schema,
                    budget,
                    rust_plan,
                    self.retirements.clone(),
                ));
            for (index, proj) in peeled.into_iter().rev().enumerate() {
                rebuilt = if index == 0 {
                    Arc::new(ProjectionExec::try_new(
                        bottom_exprs.take().expect("peeled expressions"),
                        rebuilt,
                    )?)
                } else {
                    proj.with_new_children(vec![rebuilt])?
                };
            }
            if peeled_fired {
                if let Some(indices) = filter.projection() {
                    rebuilt = project_columns(rebuilt, indices)?;
                }
            }
            Ok(Transformed::yes(rebuilt))
        })?;
        Ok(transformed.data)
    }

    fn name(&self) -> &str {
        if self.aliases_only {
            "chowder_ai_alias_filter_rule"
        } else {
            "chowder_ai_rules_rule"
        }
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Rewrites a `ProjectionExec` containing canonical AI calls (`infer(col,q, BOOL)` / `embed(col)`) into
/// an [`AiProjectExec`] (which appends one envelope column per distinct call via the Rust transport)
/// with a thin `ProjectionExec` above it that references those columns — the projection peer of
/// `AiFilterRule`. Each call routes to its function's pin (so one projection can span models); a call
/// with no injected pin (remote, no advertised endpoint) or a non-canonical shape is left as the
/// registered UDF (which errors when unpinned).
#[derive(Debug)]
pub(crate) struct AiProjectRule {
    /// Registered per-function compute targets/windows, including negotiated remote capacity.
    /// Each selected route supplies its own slot count. See [`AiModelSet`].
    models: AiModelSet,
    /// The session's durable result cache, shared with `AiFilterRule`.
    memo: Arc<crate::ai::memo::InferMemo>,
    /// Fallback inference counters; execution builds replace these from TaskContext.
    progress: Arc<crate::udf_progress::UdfProgress>,
    /// Session-owned cancellation barrier for abandoned local-AI executions.
    retirements: Arc<super::AiTaskRetirements>,
    /// When set, the rule fires ONLY for a projection whose linear single-input chain reaches a file-scan
    /// `DataSourceExec` (parquet/csv/json/arrow). This instance is registered BEFORE DataFusion's
    /// `ProjectionPushdown` to claim the AI calls before that rule inlines them into the scan
    /// (which would delete the `ProjectionExec` and bypass `AiProjectExec`). Scoped to file scans so
    /// it leaves every other source — and the aliased `infer(.., BOOL) AS hit … WHERE hit.output` pattern over
    /// them — to the original late rules (the conveyor still claims a filter-fed `infer` first).
    /// A second, unscoped instance stays registered last for MemTable/PyGen/post-filter projections.
    file_scan_only: bool,
}

impl AiProjectRule {
    pub(crate) fn new(
        models: AiModelSet,
        memo: Arc<crate::ai::memo::InferMemo>,
        progress: Arc<crate::udf_progress::UdfProgress>,
        retirements: Arc<super::AiTaskRetirements>,
    ) -> Self {
        Self {
            models,
            memo,
            progress,
            retirements,
            file_scan_only: false,
        }
    }

    /// Scope this instance to only rewrite projections over a file-scan `DataSourceExec` (see the
    /// [`Self::file_scan_only`] field). Used for the early, pre-`ProjectionPushdown` registration.
    pub(crate) fn for_file_scans(mut self) -> Self {
        self.file_scan_only = true;
        self
    }
}

impl PhysicalOptimizerRule for AiProjectRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if !self.models.any_target() {
            return Ok(plan);
        }
        let transformed = plan.transform_up(|node| {
            let Some(proj) = node.downcast_ref::<ProjectionExec>() else {
                return Ok(Transformed::no(node));
            };
            // The early, pre-`ProjectionPushdown` instance fires ONLY for a projection that would be
            // inlined into a file scan (the bug). Everything else falls through to the unscoped
            // instance registered last, so the conveyor still claims a filter-fed `infer`.
            if self.file_scan_only && !projection_reaches_file_scan(proj.input()) {
                return Ok(Transformed::no(node));
            }
            let input = proj.input();
            let input_width = input.schema().fields().len();

            // Rewrite each projection expr, collecting the distinct AI calls to append. Each
            // canonical call node becomes a Column ref to its appended envelope; the surrounding expr
            // (alias, `['output']` get_field, …) is untouched, so the rebuilt ProjectionExec handles
            // it over AiProjectExec's wider schema. A call without a supported configured compute target remains a scalar UDF.
            let mut appends: Vec<AiColumn> = Vec::new();
            let mut new_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = Vec::new();
            for proj_expr in proj.expr() {
                let rewritten = proj_expr
                    .expr
                    .clone()
                    .transform_down(|e| {
                        let Some(sf) = e.downcast_ref::<ScalarFunctionExpr>() else {
                            return Ok(Transformed::no(e));
                        };
                        let Some(call) =
                            detect_ai_call(sf, self.models.embed_normalize, &input.schema())
                        else {
                            return Ok(Transformed::no(e));
                        };
                        let Some((target, window)) = self.models.route_for(&call) else {
                            return Ok(Transformed::no(e));
                        };
                        let field_metadata = sf.return_field(&input.schema())?.metadata().clone();
                        let k = appends
                            .iter()
                            .position(|a| a.call == call)
                            .unwrap_or_else(|| {
                                let k = appends.len();
                                let is_const = call.is_constant();
                                appends.push(AiColumn {
                                    call,
                                    field_name: format!("__ai_{k}"),
                                    field_metadata,
                                    target,
                                    window,
                                    is_const,
                                });
                                k
                            });
                        let column = Column::new(&appends[k].field_name, input_width + k);
                        Ok(Transformed::yes(Arc::new(column) as Arc<dyn PhysicalExpr>))
                    })?
                    .data;
                new_exprs.push((rewritten, proj_expr.alias.clone()));
            }
            if appends.is_empty() {
                return Ok(Transformed::no(node));
            }
            // Coalesce a multi-partition input to one (same rationale as the conveyor: each partition
            // would open its own W in-flight inferences → N×W, oversubscribing the llama-server).
            let proj_input =
                crate::operators::ordered_coalesce::coalesce_if_multipartition(input.clone());
            let ai: Arc<dyn ExecutionPlan> = Arc::new(AiProjectExec::new(
                proj_input,
                appends,
                self.memo.clone(),
                self.progress.clone(),
                self.retirements.clone(),
            ));
            let rebuilt = Arc::new(ProjectionExec::try_new(new_exprs, ai)?);
            Ok(Transformed::yes(rebuilt as Arc<dyn ExecutionPlan>))
        })?;
        Ok(transformed.data)
    }

    fn name(&self) -> &str {
        "chowder_ai_project_rule"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
