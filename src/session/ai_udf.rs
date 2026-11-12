//! AI scalar-UDF planning, typing, execution, and registration.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::Transformed;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::expr_rewriter::FunctionRewrite;
use datafusion::logical_expr::{
    ColumnarValue, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    TypeSignature, Volatility,
};
use datafusion::scalar::ScalarValue;

use pyo3::prelude::*;
use tokio::runtime::Handle;

use crate::ai::call::{
    boolean_envelope_from_arrays, embed_envelope_from_arrays, infer_envelope_from_arrays,
    ComputeTarget,
};
use crate::ai::envelope::{
    embed_dim_from_envelope, embed_output_type, envelope_fields, infer_envelope_fields,
};
use crate::ai::memo::InferMemo;
use crate::ai::router::{
    field_with_inference_plan, plan_inference, resolve_infer_plan, InferenceRoute,
    InferenceSignals, ResolvedInferPlan,
};
use crate::ai::runtime::build_runtime;
use crate::ai::schema::{
    GenerativeSchema, InferSchema, InferSchemaRegistry, INFER_SCHEMA_EXPECTED,
};
use crate::udf_progress::UdfProgress;

// Downcast the registered UDF to detect AI intrinsically; avoid a parallel name list.

/// One named AI route with its concurrency and pin configuration.
#[derive(FromPyObject)]
struct AiRouteSpec {
    name: String,
    /// Local backend capacity, required for local routes. Remote capacity is negotiated
    /// during runtime construction rather than supplied by the Python registry.
    concurrency: Option<usize>,
    pin: Option<Py<PyAny>>,
}

/// One [`AiFunctionSpec`] → its [`PreparedAiFn`]: pins wrapped in shared `Arc`s (so the operator
/// rules and the registered scalar UDF pin the SAME model object) and every route's window
/// validated. Fallible only because of that validation — an unwired route is a wiring bug in
/// `_engine.py`, and the one thing it must never do is silently acquire a plausible number.
pub(super) fn prepare_ai_fn(f: AiFunctionSpec, remote: bool) -> PyResult<PreparedAiFn> {
    let name = f.name;
    let routes = f
        .routes
        .into_iter()
        .map(|route| {
            let window = match route.concurrency {
                Some(concurrency) => crate::operators::ai_conveyor::effective_window(concurrency),
                // Planning placeholder only: execution replaces it with negotiated capacity
                // before admitting rows. No separate client exchange-window configuration.
                None if remote => 1,
                None => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "AI function {name:?} route {:?} has no concurrency: a local Engine must \
                         wire every declared route from its resolved launch plan",
                        route.name
                    )))
                }
            };
            Ok(PreparedAiRoute {
                name: route.name,
                window,
                pin: route
                    .pin
                    .map(|pin| Arc::new(crate::DeferredPy::decref_only(pin))),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PreparedAiFn {
        name,
        arg_types: f.arg_types,
        return_type: f.return_type,
        accepts_image_arg0: f.accepts_image_arg0,
        routes,
        dim_resolver: f
            .dim_resolver
            .map(|resolver| Arc::new(crate::DeferredPy::decref_only(resolver))),
    })
}

#[derive(FromPyObject)]
/// One typed AI-function registration read from the Python registry by field name.
/// Keep per-function metadata together so same-typed capacities cannot be transposed
/// and new facts extend this record rather than widening session constructor arguments.
pub(crate) struct AiFunctionSpec {
    /// The SQL function / Flight face name. Server capabilities add the selected route so one face
    /// may own several independently identified models.
    name: String,
    /// Arrow arg / return types by name (see `parse_dtype`). `embed`/`infer` register a PLACEHOLDER
    /// return whose real type is resolved per call in `return_field_from_args`.
    arg_types: Vec<String>,
    return_type: String,
    /// Arg 0 may also be an ENCODED-IMAGE column (`embed(image)` → Qwen3-VL,
    /// `infer(image, …)` → VLM). Together with `arg_types` this IS the registered SQL signature
    /// (`ai_signature`) — declared once, in Python, rather than half declared and half hard-coded
    /// in a name-keyed match here.
    accepts_image_arg0: bool,
    /// Named execution routes available to this function. The planner selects one route from the
    /// normalized call once; each route owns its model pin and concurrency window.
    routes: Vec<AiRouteSpec>,
    /// `embed` only: `() -> int`, the plan-time `FixedSizeList<f32, N>` width.
    dim_resolver: Option<Py<PyAny>>,
}

/// An [`AiFunctionSpec`] with its pins wrapped in shared `Arc`s — the form both consumers take
/// (the operator rules' `AiModelSet` and the registered scalar UDF), so every position pins the
/// SAME model object.
pub(crate) struct PreparedAiFn {
    pub(crate) name: String,
    arg_types: Vec<String>,
    return_type: String,
    accepts_image_arg0: bool,
    pub(crate) routes: Vec<PreparedAiRoute>,
    dim_resolver: Option<Arc<crate::DeferredPy>>,
}

pub(crate) struct PreparedAiRoute {
    pub(crate) name: String,
    pub(crate) window: usize,
    pub(crate) pin: Option<Arc<crate::DeferredPy>>,
}

/// Which AI function this UDF computes, carrying the per-function transport params (embed's
/// normalize; embedding dim belongs to the resolved call/return type). Drives the Rust-transport dispatch in `invoke_with_args`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AiUdfKind {
    Embed { normalize: bool },
    Infer,
}

/// Intrinsic planner metadata read from one AI UDF downcast.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AiUdfMetadata {
    pub(crate) kind: AiUdfKind,
}

/// A bare-UDF call resolved for ONE invocation. The Embed variant outputs a
/// `FixedSizeList<f32, dim>` at the model's embedding width (`dim` read off the call's resolved
/// `return_field`). Other variants carry Boolean or general Infer invocation parameters.
enum InvokeKind {
    Boolean,
    Embed {
        normalize: bool,
        /// The embedding width `N` (output `FixedSizeList<f32, N>`), read off the call's resolved
        /// `return_field` — the SAME plan-time resolution the operator path uses, so the bare UDF
        /// builds the array at exactly the declared width.
        dim: i32,
    },
    Infer {
        /// The normalized output schema — the output type, the grammar (or its absence), the prompt
        /// rendering and the cache-key hash, all built ONCE at plan time (`parse_infer_schema`).
        /// The same value the operator path carries on its `AiCall`, so the bare position and the
        /// operator cannot decode a call differently. A `Boolean` schema cannot appear here by
        /// type for text input — it is [`InvokeKind::Boolean`] there. Image `BOOL` is represented
        /// here as a constrained Boolean schema on the general vision route.
        schema: GenerativeSchema,
    },
}

pub(crate) struct PyScalarUdf {
    name: String,
    signature: Signature,
    return_type: DataType,
    /// Which AI function (+ embed params) — drives the Rust-transport dispatch.
    kind: AiUdfKind,
    /// The one authority for `infer` schema compilation. A bounded quick-cache deduplicates planning
    /// work; analyzer specialization then moves the compiled `Arc<InferSchema>` onto the logical UDF
    /// call itself, which becomes the plan-lifetime owner. Empty for `embed` (keeping one UDF struct
    /// is simpler than a function-specific split).
    infer_schemas: InferSchemaRegistry,
    /// Route registry shared with the optimizer. A bare-position call selects the same named route
    /// from its normalized inputs, so optimizer shape cannot change model choice.
    routes: HashMap<String, BareRoute>,
    /// `embed` ONLY: a Python `() -> int` that resolves the model's
    /// embedding width from local GGUF metadata. Remote planning uses negotiated capability
    /// directly and does not require this Python resolver. Called at PLAN time in
    /// [`PyScalarUdf::return_field_from_args`] to declare `embed`'s `FixedSizeList<f32, N>` output —
    /// the dimension is config-driven, never hardcoded. `None` for `infer` (no vector output) and
    /// for remote routes (missing negotiated width makes planning `embed` error
    /// clearly). The resolution is memoized Python-side, so repeated planning is cheap.
    embed_dim: Option<Arc<crate::DeferredPy>>,
    /// Durable result-cache bridge shared with operators; evaluated aliases carry row identity
    /// independently of cache admission or hits.
    memo: Arc<InferMemo>,
    /// Session counter fallback shared with operators; production queries resolve execution-owned
    /// counters from ConfigOptions, so `infer`/`embed` in ORDER BY / GROUP BY / a subquery still drive the progress bar.
    udf_progress: Arc<UdfProgress>,
    /// Handle to the DEDICATED inference runtime (separate from the query runtime): the sync UDF
    /// spawns the async transport there + blocks on a channel, so it never nests a `block_on` and
    /// never contends with the query runtime's workers — robust regardless of which thread invokes
    /// it (a 1-worker box can't deadlock).
    infer_handle: Handle,
    /// Session-owned graveyard for a bare UDF task whose synchronous caller was cancelled. Aborting
    /// then retaining the handle until the next safe reclaim proves the task dropped its model lease.
    retirements: Arc<crate::operators::AiTaskRetirements>,
}

/// One logical `infer` call after analyzer specialization.
///
/// The registered [`PyScalarUdf`] owns transport/session state shared by every call. This wrapper
/// owns the one piece that is call-specific but cannot fit in an Arrow type: the compiled schema.
/// DataFusion carries the `ScalarUDF` object itself from logical expression to physical
/// `ScalarFunctionExpr`, so rebuilding fields/schemas cannot detach this `Arc` and cache eviction is
/// irrelevant once analysis has produced the wrapper.
pub(crate) struct PlannedInferUdf {
    base: Arc<ScalarUDF>,
    spec: Arc<str>,
    schema: Arc<InferSchema>,
}

impl PlannedInferUdf {
    fn base(&self) -> &PyScalarUdf {
        self.base
            .inner()
            .downcast_ref::<PyScalarUdf>()
            .expect("PlannedInferUdf is constructed only from PyScalarUdf")
    }
}

impl fmt::Debug for PlannedInferUdf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlannedInferUdf")
            .field("name", &self.base.name())
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl PartialEq for PlannedInferUdf {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base && self.spec == other.spec
    }
}

impl Eq for PlannedInferUdf {}

impl std::hash::Hash for PlannedInferUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.base.hash(state);
        self.spec.hash(state);
    }
}

impl ScalarUDFImpl for PlannedInferUdf {
    fn name(&self) -> &str {
        self.base.name()
    }

    fn signature(&self) -> &Signature {
        self.base.signature()
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        self.base.return_type(arg_types)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        self.base()
            .return_field_impl(args, Some((self.spec.as_ref(), Arc::clone(&self.schema))))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        self.base()
            .invoke_impl(args, Some((self.spec.as_ref(), Arc::clone(&self.schema))))
    }
}

/// Analyzer rewrite that turns every generic logical `infer` call into a call-specific UDF owning
/// its compiled schema. It runs recursively over every logical expression position, so ORDER BY,
/// GROUP BY, HAVING, windows and subqueries receive the same plan-owned state as projections and
/// filters without enumerating physical operator types.
#[derive(Debug)]
pub(super) struct PlanInferCalls;

impl FunctionRewrite for PlanInferCalls {
    fn name(&self) -> &str {
        "plan_infer_calls"
    }

    fn rewrite(
        &self,
        expr: Expr,
        _schema: &datafusion::common::DFSchema,
        _config: &ConfigOptions,
    ) -> DFResult<Transformed<Expr>> {
        let Expr::ScalarFunction(mut call) = expr else {
            return Ok(Transformed::no(expr));
        };
        if call.func.inner().is::<PlannedInferUdf>() {
            return Ok(Transformed::no(Expr::ScalarFunction(call)));
        }
        let Some(base) = call.func.inner().downcast_ref::<PyScalarUdf>() else {
            return Ok(Transformed::no(Expr::ScalarFunction(call)));
        };
        if !matches!(base.kind, AiUdfKind::Infer) {
            return Ok(Transformed::no(Expr::ScalarFunction(call)));
        }
        let spec = call.args.get(2).and_then(literal_string).ok_or_else(|| {
            exec_datafusion_err!(
                "infer schema argument was not a string literal during analyzer specialization"
            )
        })?;
        let schema = base.plan_infer_schema(&spec)?;
        call.func = Arc::new(ScalarUDF::new_from_impl(PlannedInferUdf {
            base: Arc::clone(&call.func),
            spec: Arc::from(spec),
            schema,
        }));
        Ok(Transformed::yes(Expr::ScalarFunction(call)))
    }
}

#[derive(Clone)]
struct BareRoute {
    target: Option<ComputeTarget>,
}

impl PyScalarUdf {
    fn plan_infer_schema(&self, spec: &str) -> DFResult<Arc<InferSchema>> {
        self.infer_schemas
            .plan(spec)
            .map_err(|e| exec_datafusion_err!("infer schema: {e}"))
    }

    /// GIL-free Rust transport for a bare-position call. The UDF is synchronous and runs INSIDE the
    /// query's `block_on`, so it can neither `.await` nor nest a `block_on`; instead it spawns the
    /// async transport on the dedicated inference runtime and blocks on a channel for the result.
    ///
    /// The runtime (reqwest client + model-host LEASE) is built fresh per invoke and MOVED into the
    /// task, so its lease releases promptly when the task completes — same lifecycle as the
    /// operators (per-`execute`), NOT cached for the session. A session-long lease would keep the
    /// model pinned past the query, and `Engine.close()` closes the host before the `ChowderSession`
    /// drops → the host would block its close-drain waiting for that pin.
    fn invoke_rust(
        &self,
        arrays: Vec<ArrayRef>,
        kind: InvokeKind,
        cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
        progress: Arc<UdfProgress>,
    ) -> DFResult<ColumnarValue> {
        // Every call uses the session compute target (a local llama-server or remote Flight).
        // Free-form and constrained `infer` share one route: decoding mode never reaches the pin.
        let (route_id, model_key) = match &kind {
            InvokeKind::Boolean => (
                InferenceRoute::Boolean.id(),
                InferenceRoute::Boolean.model_key(),
            ),
            InvokeKind::Infer { .. } => (
                InferenceRoute::Structured.id(),
                InferenceRoute::Structured.model_key(),
            ),
            InvokeKind::Embed { .. } => ("embed", "embed"),
        };
        let route = self.routes.get(route_id).ok_or_else(|| {
            exec_datafusion_err!("AI function {} has no route {route_id:?}", self.name)
        })?;
        let target = route.target.clone().ok_or_else(|| {
            exec_datafusion_err!(
                "AI function {} route {route_id:?} has no inference endpoint",
                self.name
            )
        })?;
        let confidence_required = matches!(
            &kind,
            InvokeKind::Infer {
                schema: GenerativeSchema::Constrained { .. },
                ..
            }
        );
        let embed_prompt_contract = match &kind {
            InvokeKind::Embed { .. } => Some(crate::ai::transport::EMBED_PROMPT_QWEN3_VL_V1),
            _ => None,
        };
        // The bare-UDF fallback for infer/embed over an image (document arg is a binary column) needs the
        // vision projector too, same as the operator path — detect it from arg 0's type so the pin
        // upgrades the server. Text arg0 is Utf8 → false (pin unchanged).
        let image_input = matches!(
            arrays[0].data_type(),
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView
        );
        let vision = image_input
            && (matches!(kind, InvokeKind::Infer { .. })
                || matches!(kind, InvokeKind::Embed { .. }));
        // Use the registered face and selected model route to resolve the same remote
        // identity and cache as the operator path.
        let nonblocking_init = target.nonblocking_runtime_init();
        let memo = self.memo.clone();
        let build = move || {
            build_runtime(
                &target,
                model_key,
                embed_prompt_contract,
                vision,
                confidence_required,
                memo,
                progress,
                None,
            )
        };
        let name = self.name.clone();
        // Both infer and embed return query-level transport/structural failures through DFResult;
        // only row-level inference errors belong in the result envelope.
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let _task =
            self.retirements
                .spawn_managed(&self.infer_handle, cancellation.clone(), async move {
                    let built = if nonblocking_init {
                        build()
                    } else {
                        crate::execution_boundary::run(build).await
                    };
                    let rt = match built {
                        Ok(runtime) => runtime,
                        Err(error) => {
                            let _ = tx.send(Err(error));
                            return;
                        }
                    };
                    let window =
                        crate::operators::ai_conveyor::effective_window(rt.current_concurrency());
                    let out: DFResult<ArrayRef> = crate::ai::runtime::execution_work(async {
                        match kind {
                            // infer(document, question, BOOL): args[0]=document, args[1]=question (signature order).
                            // The bare singleton has only the evaluated arrays (no arg expressions), so it can't
                            // tell its call site apart — it reports under the per-function label. The operator
                            // paths (WHERE/SELECT) carry the real per-call-site label via `AiCall::progress_label`.
                            InvokeKind::Boolean => {
                                boolean_envelope_from_arrays(
                                    &rt, &arrays[0], &arrays[1], window, "infer",
                                )
                                .await
                            }
                            InvokeKind::Embed { normalize, dim, .. } => {
                                embed_envelope_from_arrays(
                                    &rt, &arrays[0], normalize, dim, window, "embed",
                                )
                                .await
                            }
                            InvokeKind::Infer { schema, .. } => {
                                infer_envelope_from_arrays(
                                    &rt, &arrays[0], &arrays[1], &schema, window, "infer",
                                )
                                .await
                            }
                        }
                    })
                    .await;
                    // Unlike a conveyor, this scalar invocation owns the whole runtime lifetime.
                    // Row results are provisional until duplex receipts/trailers are validated.
                    // Preserve an existing compute error rather than waiting for completion after failure.
                    let out = match out {
                        Ok(array) => rt.finish().await.map(|()| array),
                        Err(error) => Err(error),
                    };
                    // Completion is an ownership barrier: drop the native model lease BEFORE waking the
                    // query thread. Otherwise `recv()` can win the scheduling race and return a fully
                    // materialized result while this task is still counted as using the resident model.
                    drop(rt);
                    let _ = tx.send(out); // receiver dropped only if the query was abandoned
                });
        let received = crate::query_cancel::recv_interruptible(&rx, cancellation.as_ref());
        let out = match received {
            Ok(crate::query_cancel::InterruptibleRecv::Ready(out)) => out?,
            Ok(crate::query_cancel::InterruptibleRecv::Cancelled) => {
                let marker = crate::query_cancel::marker_for_cancelled(cancellation.as_ref());
                return Err(exec_datafusion_err!("{marker}: AI UDF {name} cancelled"));
            }
            Ok(crate::query_cancel::InterruptibleRecv::Disconnected) => {
                return Err(exec_datafusion_err!("AI UDF {name} inference task dropped"));
            }
            Err(error) => {
                let marker = crate::query_cancel::marker_for_cancelled(cancellation.as_ref());
                return Err(exec_datafusion_err!("{marker}: {error}"));
            }
        };
        Ok(ColumnarValue::Array(out))
    }

    /// Resolve embed output width N at plan time: remote routes use negotiated server capability;
    /// local routes call the injected Python resolver
    /// `() -> int` (it reads the GGUF's `embedding_length` — config-driven, never
    /// hardcoded). Runs during planning, where the GIL is released (`sql`/`plan_query` are under
    /// `py.detach`), so it re-acquires via `Python::attach` — the same pattern as the table-provider
    /// builder. Errors clearly if required width facts are absent or resolution fails (no metadata / unreachable model), so `embed` never
    /// silently degrades to a variable-width list.
    fn resolve_embed_dim(&self) -> DFResult<i32> {
        // Remote embed: the client has no GGUF, so resolve the width from the server at plan time.
        if let Some(ComputeTarget::Remote(remote)) = self
            .routes
            .get("embed")
            .and_then(|route| route.target.as_ref())
        {
            // Planning needs the same authoritative contract as execution. In
            // particular, do not disguise discovery/auth/TLS errors as a missing
            // dimension, or accept dimensions from an incompatible peer.
            remote.ai_stream_window("embed")?;
            return remote
                .capabilities()
                .models
                .get("embed")
                .and_then(|capability| capability.dim)
                .ok_or_else(|| exec_datafusion_err!(
                    "remote embed requires a positive dimension in server_capabilities; configure the server's embedding dimension and upgrade its capability contract"
                ));
        }
        let resolver = self.embed_dim.as_ref().ok_or_else(|| {
            exec_datafusion_err!(
                "embed cannot resolve its embedding dimension: no resolver is configured. This is a \
                 remote chowder.Engine whose chowder.serve() server advertised no embed dimension — set \
                 CHOWDER_EMBED_INFERENCE_DIM on the server, or use a local chowder.Engine()."
            )
        })?;
        let dim: i64 =
            Python::attach(|py| -> PyResult<i64> { resolver.bind(py).call0()?.extract() })
                .map_err(|e| exec_datafusion_err!("embed dimension resolution failed: {e}"))?;
        i32::try_from(dim).ok().filter(|&n| n > 0).ok_or_else(|| {
            exec_datafusion_err!("embed model reported a non-positive dimension {dim}")
        })
    }
}

impl fmt::Debug for PyScalarUdf {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "PyScalarUdf({})", self.name)
    }
}

// datafusion's ScalarUDFImpl requires DynEq + DynHash (blanket-impl'd for any Eq + Hash);
// we hold a non-Eq Py<PyAny>, so identify by name (a registered UDF name is unique in a session).
impl PartialEq for PyScalarUdf {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}
impl Eq for PyScalarUdf {}
impl std::hash::Hash for PyScalarUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl PyScalarUdf {
    fn return_field_impl(
        &self,
        args: ReturnFieldArgs,
        planned: Option<(&str, Arc<InferSchema>)>,
    ) -> DFResult<FieldRef> {
        // `infer` declares the caller's contract-specific output type, resolved at PLAN time from
        // the constant schema arg (arg 3, 0-indexed 2). The schema MUST be a constant so the
        // output type is knowable now. This is also the ONE compilation site for the JSON Schema,
        // prompt rendering and cache-key hash; analyzer specialization makes both execution paths
        // own that exact artifact.
        if let AiUdfKind::Infer = self.kind {
            let schema_spec = const_utf8_arg(
                args.scalar_arguments.get(2).copied().flatten(),
                "infer schema argument (3rd)",
                INFER_SCHEMA_EXPECTED,
            )?;
            let parsed = match planned {
                Some((expected, schema)) if expected == schema_spec => schema,
                Some((expected, _)) => {
                    return Err(exec_datafusion_err!(
                        "planned infer schema {expected:?} does not match call argument {schema_spec:?}"
                    ));
                }
                None => self.plan_infer_schema(&schema_spec)?,
            };
            let input_type = args
                .arg_fields
                .first()
                .ok_or_else(|| exec_datafusion_err!("infer requires a document argument"))?
                .data_type();
            // Plan once at plan time and persist the decision on the resolved return field.
            // DataFusion carries this field into both optimized expressions and bare UDF
            // invocation, so execution never has to reconstruct planner signals.
            let plan = plan_inference(InferenceSignals {
                output_schema: &parsed,
                input_type,
            });
            let envelope = DataType::Struct(infer_envelope_fields(parsed.output_type()));
            let field = field_with_inference_plan(Field::new(self.name(), envelope, true), plan);
            return Ok(Arc::new(field));
        }
        // The remaining kind is embed: resolve its FixedSizeList width at plan time,
        // rather than returning the registration placeholder as an execution type.
        let dim = self.resolve_embed_dim()?;
        let envelope = DataType::Struct(envelope_fields(embed_output_type(dim)));
        Ok(Arc::new(Field::new(self.name(), envelope, true)))
    }
    fn invoke_impl(
        &self,
        args: ScalarFunctionArgs,
        planned: Option<(&str, Arc<InferSchema>)>,
    ) -> DFResult<ColumnarValue> {
        // Read constant arguments before broadcasting scalar args to equal-length arrays. Both
        // local and remote inference use Rust transport.
        let kind = match self.kind {
            AiUdfKind::Embed { normalize } => {
                // The output width is read off the call's resolved `return_field` — the SAME
                // plan-time `FixedSizeList<f32, N>` the projection operator reads — so the bare path
                // (ORDER BY / GROUP BY / subquery) builds the array at exactly the declared width.
                let dim =
                    embed_dim_from_envelope(args.return_field.data_type()).ok_or_else(|| {
                        exec_datafusion_err!(
                            "embed return field is not a resolved FixedSizeList envelope \
                         (plan-time dimension resolution did not run)"
                        )
                    })?;
                InvokeKind::Embed { normalize, dim }
            }
            AiUdfKind::Infer => {
                // schema (arg 3) is a constant; document/question are the per-row inputs
                // (arrays[0], arrays[1]). The signature guarantees arity 3.
                let schema_spec = const_utf8_arg(
                    columnar_scalar(&args.args[2]),
                    "infer schema argument (3rd)",
                    INFER_SCHEMA_EXPECTED,
                )?;
                let parsed = match planned {
                    Some((expected, schema)) if expected == schema_spec => schema,
                    Some((expected, _)) => {
                        return Err(exec_datafusion_err!(
                            "planned infer schema {expected:?} does not match call argument {schema_spec:?}"
                        ));
                    }
                    None => {
                        return Err(exec_datafusion_err!(
                            "infer reached execution without plan-owned schema state"
                        ));
                    }
                };
                // Consume the plan-time decision, reconciled against the same plan-owned schema by
                // the router — the one place that pairing rule lives.
                let resolved = resolve_infer_plan(args.return_field.as_ref(), &parsed)
                    .map_err(|e| exec_datafusion_err!("infer routing: {e}"))?;
                match resolved {
                    ResolvedInferPlan::Boolean => InvokeKind::Boolean,
                    ResolvedInferPlan::Generative(schema) => InvokeKind::Infer { schema },
                }
            }
        };
        // DataFusion’s scalar-in/scalar-out path evaluates constant calls once:
        // values_to_arrays uses length 1 when all args are scalar, and evaluate restores
        // a Scalar result. Any array input broadcasts to its row count.
        let cancellation = crate::query_cancel::from_config(&args.config_options);
        let progress =
            crate::query_cancel::progress_from_config(&args.config_options, &self.udf_progress);
        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        self.invoke_rust(arrays, kind, cancellation, progress)
    }
}

impl ScalarUDFImpl for PyScalarUdf {
    fn name(&self) -> &str {
        &self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
        // `embed` and `infer` both replace this registration placeholder in
        // `return_field_from_args`; it remains the fallback required by ScalarUDFImpl.
        Ok(self.return_type.clone())
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        self.return_field_impl(args, None)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        self.invoke_impl(args, None)
    }
}

/// Map a Python-supplied type name to an Arrow `DataType` for an AI function's
/// signature. Small on purpose — extend as new AI functions need new arg/return types.
///
/// The `"list"` token is `embed`'s REGISTRATION PLACEHOLDER (a variable `List<float32>`); its real
/// output is a `FixedSizeList<float32, N>` resolved per-call in [`PyScalarUdf::return_field_from_args`]
/// (N from local model metadata or remote capability), which overrides this everywhere the planner asks. Elements are non-null
/// either way (a null EMBED row is a null LIST slot, never a list of null floats).
///
/// The `"envelope:<inner>"` token (e.g. `embed`'s actual return `envelope:list`)
/// wraps the inner output type in the **uniform AI-function envelope** struct
/// `{output, confidence, error, input_tokens, input_ms, output_tokens, output_ms,
/// model, model_id}`. Generic envelopes use `envelope_fields` here
/// and in the Rust builder; structured `infer` overrides the per-call return field with
/// `infer_envelope_fields`, which also drives its builder. Both helpers live in
/// `src/ai/envelope.rs`, keeping each declared struct paired with the array construction that
/// implements it. The four timing fields are
/// provider telemetry: input/output token counts and milliseconds where available, with
/// usage-count fallback and no invented latency. Consumers derive tokens/second; fields
/// are null when the route provides no such telemetry.
/// Recursive in `<inner>`, so the output field is itself `parse_dtype(inner)`.
pub(super) fn parse_dtype(name: &str) -> DFResult<DataType> {
    if let Some(inner) = name.strip_prefix("envelope:") {
        let output = parse_dtype(inner)?;
        return Ok(DataType::Struct(envelope_fields(output)));
    }
    Ok(match name {
        "utf8" | "string" => DataType::Utf8,
        "boolean" | "bool" => DataType::Boolean,
        "int64" => DataType::Int64,
        "float64" | "double" => DataType::Float64,
        // Registration placeholder only; return_field_from_args supplies the concrete
        // FixedSizeList<float32, N> envelope before execution.
        "list" => DataType::new_list(DataType::Float32, false),
        // Registration placeholder only; return_field_from_args supplies infer’s
        // contract-specific output before execution.
        "struct" => DataType::Struct(Fields::empty()),
        other => {
            return Err(exec_datafusion_err!(
                "unsupported AI-function type {other:?} (add it to parse_dtype)"
            ))
        }
    })
}

/// Read a required constant Utf8 argument with distinct diagnostics for a nonconstant
/// expression, a NULL constant and an invalid string type. Shared by planning and execution.
fn const_utf8_arg(scalar: Option<&ScalarValue>, label: &str, expected: &str) -> DFResult<String> {
    let Some(sv) = scalar else {
        return Err(exec_datafusion_err!(
            "{label} must be a constant, so it can be resolved at plan time — not a column or \
             expression. Expected {expected}."
        ));
    };
    if sv.is_null() {
        return Err(exec_datafusion_err!(
            "{label} is NULL. Expected {expected}."
        ));
    }
    scalar_value_utf8(sv).ok_or_else(|| {
        exec_datafusion_err!("{label} is not a string constant. Expected {expected}.")
    })
}

/// The `ScalarValue` behind a constant argument at EXECUTION time, or `None` for an array (a
/// per-row column). Lets [`const_utf8_arg`] serve `invoke_with_args` with the same messages
/// `return_field_from_args` produces.
fn columnar_scalar(value: &ColumnarValue) -> Option<&ScalarValue> {
    match value {
        ColumnarValue::Scalar(sv) => Some(sv),
        _ => None,
    }
}

/// A Utf8 constant carried by a `ScalarValue` (any string variant), as an owned `String`; `None` for
/// a null or non-string scalar. The single source for "read a string literal" — shared by the logical
/// `literal_string`, the physical `physical_literal_utf8` (`ai_rules.rs`), and the bare-UDF
/// `const_utf8_arg`, which only differ in the wrapper they unwrap to reach this `ScalarValue`.
pub(crate) fn scalar_value_utf8(sv: &ScalarValue) -> Option<String> {
    match sv {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(s.clone()),
        _ => None,
    }
}

pub(super) fn literal_string(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Literal(sv, _) => scalar_value_utf8(sv),
        _ => None,
    }
}

/// Identify a registered AI scalar UDF by concrete implementation. Function names are not semantic
/// identities, and the base is resolved once even when a caller needs several metadata fields.
fn ai_udf_base(func: &ScalarUDF) -> Option<&PyScalarUdf> {
    let inner = func.inner();
    if let Some(base) = inner.downcast_ref::<PyScalarUdf>() {
        Some(base)
    } else {
        Some(inner.downcast_ref::<PlannedInferUdf>()?.base())
    }
}

pub(crate) fn ai_udf_metadata(func: &ScalarUDF) -> Option<AiUdfMetadata> {
    let base = ai_udf_base(func)?;
    Some(AiUdfMetadata { kind: base.kind })
}

pub(crate) fn is_ai_udf(func: &ScalarUDF) -> bool {
    ai_udf_metadata(func).is_some()
}

/// The schema owned directly by a specialized logical/physical `infer` call.
pub(crate) fn planned_infer_schema(func: &ScalarUDF, spec: &str) -> DFResult<Arc<InferSchema>> {
    let planned = func
        .inner()
        .downcast_ref::<PlannedInferUdf>()
        .ok_or_else(|| exec_datafusion_err!("infer function has no plan-owned schema state"))?;
    if planned.spec.as_ref() != spec {
        return Err(exec_datafusion_err!(
            "planned infer schema {:?} does not match call argument {spec:?}",
            planned.spec
        ));
    }
    Ok(Arc::clone(&planned.schema))
}

/// An AI function's registered SQL signature, derived from its DECLARED arg types plus its overload
/// flag — the whole surface comes from the spec, so a new function (or a new overload on an
/// existing one) is a field on the Python `AiFunction`, never another arm here.
///
/// `accepts_image_arg0`: arg 0 may be an ENCODED-IMAGE column instead of text (`embed(image)` or
/// `infer(image, …)` → VLM). The backend is picked from arg 0's real type at plan time
/// (`detect_ai_call` / `return_field_from_args`), so registration only has to ADMIT the binary
/// encodings; the variants are emitted text-first, which keeps the text overload preferred.
/// Without it ⇒ a single exact signature.
fn ai_signature(arg_dtypes: Vec<DataType>, accepts_image_arg0: bool) -> Signature {
    if !accepts_image_arg0 {
        return Signature::exact(arg_dtypes, Volatility::Volatile);
    }
    // Arg 0's admissible encodings: the declared type, plus the encoded-image columns when the
    // function takes one. `read_images`' `image` is `large_binary`; the other two are what an
    // upstream projection / a different reader can produce.
    let mut arg0_types = vec![arg_dtypes[0].clone()];
    if accepts_image_arg0 {
        arg0_types.extend([
            DataType::Binary,
            DataType::LargeBinary,
            DataType::BinaryView,
        ]);
    }
    let variants = arg0_types
        .into_iter()
        .map(|t| {
            let mut base = arg_dtypes.clone();
            base[0] = t;
            TypeSignature::Exact(base)
        })
        .collect();
    Signature::one_of(variants, Volatility::Volatile)
}

pub(super) struct AiUdfServices {
    pub(super) memo: Arc<InferMemo>,
    pub(super) progress: Arc<UdfProgress>,
    pub(super) infer_handle: Handle,
    pub(super) retirements: Arc<crate::operators::AiTaskRetirements>,
}

/// Register the scalar-UDF adapter for positions not rewritten into AI operators.
/// Both consumers share the prepared route pins. Volatile signatures prevent planning
/// from executing models or generic CSE from moving AI calls across filters; concrete
/// implementation types, not volatility or function names, identify AI functions.
pub(super) fn register_ai_udfs(
    ctx: &SessionContext,
    ai_functions: Vec<PreparedAiFn>,
    embed_normalize: bool,
    remote_config: Option<crate::flight::RemoteConfig>,
    services: AiUdfServices,
) -> PyResult<()> {
    for spec in ai_functions {
        let PreparedAiFn {
            name,
            arg_types,
            return_type,
            accepts_image_arg0,
            routes,
            dim_resolver,
        } = spec;
        let arg_dtypes = arg_types
            .iter()
            .map(|t| parse_dtype(t))
            .collect::<DFResult<Vec<_>>>()
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("AI fn {name:?}: {e}"))
            })?;
        let ret = parse_dtype(&return_type).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("AI fn {name:?}: {e}"))
        })?;
        // Only transport kind selects code by name. Pins, concurrency and dimension
        // resolution travel together in the spec.
        let kind = match name.as_str() {
            "embed" => AiUdfKind::Embed {
                normalize: embed_normalize,
            },
            "infer" => AiUdfKind::Infer,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown AI function {other:?} — only embed / infer are supported \
                     (add a kind arm in session/ai_udf.rs + an AiCall arm in ai/call.rs)"
                )))
            }
        };
        let signature = ai_signature(arg_dtypes, accepts_image_arg0);
        ctx.register_udf(ScalarUDF::new_from_impl(PyScalarUdf {
            name,
            // Use Volatile to prevent plan-time constant inference and generic CSE from
            // hoisting AI calls out of filters. AI rules recognize the UDF by downcast;
            // runtime memoization still deduplicates repeated inputs.
            signature,
            return_type: ret,
            kind,
            infer_schemas: InferSchemaRegistry::default(),
            routes: routes
                .into_iter()
                .map(|route| {
                    (
                        route.name,
                        BareRoute {
                            target: ComputeTarget::resolve(route.pin, remote_config.clone()),
                        },
                    )
                })
                .collect(),
            embed_dim: dim_resolver,
            memo: services.memo.clone(),
            udf_progress: services.progress.clone(),
            infer_handle: services.infer_handle.clone(),
            retirements: services.retirements.clone(),
        }));
    }
    Ok(())
}
#[cfg(test)]
mod infer_planning_tests {
    use super::*;
    use datafusion::common::DFSchema;
    use datafusion::logical_expr::expr::ScalarFunction;

    fn infer_udf(handle: Handle) -> Arc<ScalarUDF> {
        Arc::new(ScalarUDF::new_from_impl(PyScalarUdf {
            name: "infer".to_string(),
            signature: ai_signature(vec![DataType::Utf8, DataType::Utf8, DataType::Utf8], false),
            return_type: DataType::Struct(envelope_fields(DataType::Struct(Fields::empty()))),
            kind: AiUdfKind::Infer,
            infer_schemas: InferSchemaRegistry::default(),
            routes: HashMap::new(),
            embed_dim: None,
            memo: Arc::new(InferMemo::new()),
            udf_progress: Arc::new(UdfProgress::default()),
            infer_handle: handle,
            retirements: Arc::new(crate::operators::AiTaskRetirements::default()),
        }))
    }

    fn infer_return_field(udf: &ScalarUDF, schema: &ScalarValue) -> FieldRef {
        let arg_fields = [
            Arc::new(Field::new("document", DataType::Utf8, true)),
            Arc::new(Field::new("question", DataType::Utf8, true)),
            Arc::new(Field::new("schema", DataType::Utf8, false)),
        ];
        let scalar_arguments = [None, None, Some(schema)];
        udf.return_field_from_args(ReturnFieldArgs {
            arg_fields: &arg_fields,
            scalar_arguments: &scalar_arguments,
        })
        .expect("infer return field")
    }

    /// The finalized call, rather than a `FieldRef` identity or an unbounded session map, owns the
    /// compiled schema. Evicting the planning cache and rebuilding the return field therefore cannot
    /// compile again, and the user-visible field metadata remains deterministic.
    #[test]
    fn specialized_infer_owns_schema_across_cache_eviction() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime");
        let generic = infer_udf(runtime.handle().clone());
        assert!(is_ai_udf(&generic));
        let schema = ScalarValue::Utf8(Some("STRUCT<answer VARCHAR>".to_string()));

        let initial_field = infer_return_field(generic.as_ref(), &schema);
        let base = generic
            .inner()
            .downcast_ref::<PyScalarUdf>()
            .expect("generic infer UDF");
        assert_eq!(base.infer_schemas.compilations(), 1);

        let args = vec![
            Expr::Literal(ScalarValue::Utf8(Some("document".to_string())), None),
            Expr::Literal(ScalarValue::Utf8(Some("question".to_string())), None),
            Expr::Literal(schema.clone(), None),
        ];
        let rewritten = PlanInferCalls
            .rewrite(
                Expr::ScalarFunction(ScalarFunction::new_udf(Arc::clone(&generic), args)),
                &DFSchema::empty(),
                &ConfigOptions::default(),
            )
            .expect("analyzer rewrite");
        assert!(rewritten.transformed);
        let Expr::ScalarFunction(call) = rewritten.data else {
            panic!("expected scalar function")
        };
        assert!(call.func.inner().is::<PlannedInferUdf>());
        assert_eq!(ai_udf_metadata(&generic), ai_udf_metadata(&call.func));
        assert_eq!(base.infer_schemas.compilations(), 1);

        let planned = planned_infer_schema(call.func.as_ref(), "STRUCT<answer VARCHAR>")
            .expect("plan-owned schema");
        base.infer_schemas.clear();
        let compilations = base.infer_schemas.compilations();

        // Both execution paths read the specialized UDF after cache eviction; neither may plan.
        let again = planned_infer_schema(call.func.as_ref(), "STRUCT<answer VARCHAR>")
            .expect("plan-owned schema after eviction");
        assert!(Arc::ptr_eq(&planned, &again));
        let specialized_field = infer_return_field(call.func.as_ref(), &schema);
        assert_eq!(base.infer_schemas.compilations(), compilations);

        assert_eq!(initial_field, specialized_field);
        assert!(specialized_field
            .metadata()
            .contains_key("chowder.infer.plan"));
        assert!(!specialized_field
            .metadata()
            .contains_key("chowder.infer.schema_pin"));
    }
}
