//! `AiCall` — the function-agnostic core both AI operators dispatch on. A call holds the AI
//! function's ARGUMENT EXPRESSIONS (not column indices), so any argument shape works — a column, a
//! literal, or a computed expression (`infer(c, 'x' || q, BOOL)`, `embed(upper(c))`). [`AiCall::compute`]
//! evaluates those expressions over a batch and turns the result into the call's envelope column via
//! the Rust transport. The filter (per-row, LIMIT-bounded) and the projection (per-batch,
//! order-preserving) share this one dispatch — adding an AI function is a new variant + its arm
//! here, NOT a new operator or a parallel column type.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::array::{
    new_null_array, Array, ArrayRef, BinaryArray, BinaryViewArray, LargeBinaryArray,
    LargeStringArray, RecordBatch, StringArray, StringViewArray, StructArray, UInt32Array,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::logical_expr::Volatility;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};

use super::backend::PortRows;
use super::envelope::{
    boolean_envelope_fields, build_boolean_envelope, build_embed_envelope,
    build_infer_envelope_with_decoded_confidence, embed_output_type, envelope_fields,
    infer_envelope_fields, validate_infer_confidence,
};
use super::memo::{
    boolean_key, decode_embedding, embed_image_key, embed_text_key, encode_embedding, infer_key,
    MemoKey, BOOLEAN_CODEC, EMBEDDING_CODEC, INFER_CODEC,
};
use super::parse::{BooleanParsed, InferParsed};
use super::router::InferenceRoute;
use super::runtime::RustRuntime;
use super::schema::GenerativeSchema;
use super::transport::{EmbedInput, InferInput};
use crate::udf_progress::CallCounter;
use crate::DeferredPy;

type Expr = Arc<dyn PhysicalExpr>;

/// One AI-function call to evaluate per row, holding its argument expressions. `PartialEq` (via
/// DataFusion's `PhysicalExpr` equality) so an optimizer rule can dedup identical calls before
/// appending a column (common-subexpression elimination — the moat's "minimize inference").
#[derive(Clone, PartialEq, Eq)]
pub(crate) enum AiCall {
    InferBoolean {
        document: Expr,
        question: Expr,
    },
    Embed {
        text: Expr,
        normalize: bool,
        /// The model's embedding width `N` (output is `FixedSizeList<f32, N>`), resolved at plan time
        /// from local model metadata or remote server capability, and read straight off the already-resolved return type (`detect_ai_call`),
        /// so the operator builds the array at exactly the declared width. Distinct models can have
        /// distinct `dim`, so it participates in equality (no CSE across mismatched widths).
        dim: i32,
        /// True when arg 0 is an encoded image routed through a served multimodal embedder. Drives
        /// the lazy `--mmproj` pin and the image HTTP payload.
        vision: bool,
    },
    /// `infer(document, question, <schema>)` on the general model — constrained decoding against a
    /// JSON Schema, or free-form generation. The two are ONE variant because they differ in nothing
    /// an operator cares about: same weights, same endpoint, same pin, same cache keyspace, same
    /// envelope. Only [`GenerativeSchema`] differs, and it is exactly the thing that carries the
    /// difference down to the transport.
    Infer {
        document: Expr,
        question: Expr,
        /// The normalized output schema — the WHOLE parse, carried from plan time rather than
        /// decomposed into loose fields. It holds the Arrow output type, the JSON Schema for the
        /// grammar, its prompt rendering, and the cache-key hash; all are functions of a constant
        /// argument, so nothing here could give them a new value per batch.
        ///
        /// A root `Boolean` schema appears here only for image input: it uses the general vision
        /// model with constrained decoding because the specialist has no projector. Text Boolean is
        /// [`AiCall::InferBoolean`]. Distinct schemas are distinct calls, so this participates in
        /// equality (no CSE across mismatched schemas, and no CSE between a constrained and a
        /// free-form call over the same document).
        schema: GenerativeSchema,
        /// True when the `document` arg (arg 0) is an ENCODED IMAGE column (`Binary`/`LargeBinary`/
        /// `BinaryView` — the `read_images` `image`), resolved at plan time from its data type in
        /// `detect_ai_call`. Drives the PIN only: a vision call upgrades the `infer` server to load
        /// the `--mmproj` projector (see `build_runtime`). `compute` itself is data-driven (the array
        /// type picks text vs image), so this participates in equality but never gates the transport.
        vision: bool,
    },
}

/// Where an AI call runs, resolved once from the session's compute configuration.
/// The enum permits exactly one target; local pins and remote endpoints cannot both be active.
#[derive(Clone)]
pub(crate) enum ComputeTarget {
    /// Local: a pinned llama-server via the `pin_*()` callable (`LocalModelManager.pin`).
    Local(Arc<DeferredPy>),
    /// Remote: offload over Arrow Flight to this endpoint — the server owns model residency.
    Remote(crate::flight::RemoteConfig),
}

impl ComputeTarget {
    /// A Local pin can block; a remote target can also block if its plan-time
    /// metadata has not been resolved. Used by physical boundary placement.
    pub(crate) fn nonblocking_runtime_init(&self) -> bool {
        matches!(self, Self::Remote(remote) if remote.has_cached_capabilities())
    }

    pub(crate) fn needs_remote_negotiation(&self) -> bool {
        matches!(self, Self::Remote(remote) if !remote.has_cached_capabilities())
    }

    /// Settle an execution's metadata on the existing blocking boundary, once per session
    /// for all of `targets`: every expression shares one negotiation (and at most one wait
    /// for a starting endpoint). A failed attempt remains private to the execution, never
    /// the session.
    pub(crate) fn resolve_execution_metadata<'a>(
        targets: impl IntoIterator<Item = &'a mut ComputeTarget>,
        execution: Option<&crate::query_cancel::QueryCancellation>,
    ) {
        let mut settled: Option<crate::flight::RemoteConfig> = None;
        for target in targets {
            if let Self::Remote(remote) = target {
                let snapshot = match &settled {
                    Some(snapshot) if snapshot.same_session(remote) => snapshot.clone(),
                    _ => remote.execution_snapshot(execution),
                };
                *remote = snapshot.clone();
                settled = Some(snapshot);
            }
        }
    }

    /// Resolve the target from the session's `(pin, remote)`. REMOTE wins: with an endpoint configured
    /// the local pins are `None` anyway, but resolving remote-first makes the choice explicit and
    /// ORDER-INDEPENDENT. `None` = no target (a remote engine that advertised no endpoint, or a local
    /// unpinned model) — the caller then leaves the call as the stock UDF (which errors clearly).
    pub(crate) fn resolve(
        pin: Option<Arc<DeferredPy>>,
        remote: Option<crate::flight::RemoteConfig>,
    ) -> Option<Self> {
        match (remote, pin) {
            (Some(r), _) => Some(ComputeTarget::Remote(r)),
            (None, Some(p)) => Some(ComputeTarget::Local(p)),
            (None, None) => None,
        }
    }

    /// True if this call offloads over Flight. Scheduling is selected separately
    /// by negotiated capabilities: current peers reuse the local row conveyor.
    pub(crate) fn is_remote(&self) -> bool {
        matches!(self, ComputeTarget::Remote(_))
    }
}

/// Register every remote column's AI lease need with `execution`'s lease group. Metadata only:
/// nothing opens until the execution opens its first lease (`crate::flight::lease_group`), so an
/// operator that starts executing but whose rows all replay from the cache leases nothing.
pub(crate) fn register_ai_leases<'a>(
    columns: impl IntoIterator<Item = &'a AiColumn>,
    execution: &crate::query_cancel::QueryCancellation,
) {
    for column in columns {
        if let ComputeTarget::Remote(remote) = &column.target {
            remote.register_ai_lease(execution, column.call.model_key());
        }
    }
}

/// A resolved AI call the operator appends as a struct column: its function + args, the plan-time
/// field name, the compute target, and the in-flight window.
#[derive(Clone)]
pub(crate) struct AiColumn {
    pub(crate) call: AiCall,
    pub(crate) field_name: String,
    /// Metadata from the planner-resolved UDF return field. The projection operator must preserve
    /// it on its synthetic column so the rebuilt stock projection has exactly the original schema.
    pub(crate) field_metadata: HashMap<String, String>,
    /// Where this call runs — a local pin or remote Flight (mutually exclusive by construction). The
    /// operator only appends a column when the model HAS a target, so it is never absent here.
    pub(crate) target: ComputeTarget,
    pub(crate) window: usize,
    /// True if `call` is CONSTANT (see [`AiCall::is_constant`]) — its arguments reference no input
    /// column, so it yields the same envelope for every row. `AiProjectExec` computes such a column
    /// ONCE and fans the result to all rows, instead of one inference per row.
    pub(crate) is_const: bool,
}

/// Whether an argument varies across rows through a column reference or a volatile
/// function such as `random()` or `uuid()`. Inspect nested argument expressions too:
/// a query-stable function such as `now()` remains constant for this purpose.
fn expr_varies_per_row(expr: &Expr) -> bool {
    if expr.downcast_ref::<Column>().is_some() {
        return true;
    }
    if let Some(sf) = expr.downcast_ref::<ScalarFunctionExpr>() {
        if sf.fun().signature().volatility == Volatility::Volatile {
            return true;
        }
    }
    expr.children().iter().any(|c| expr_varies_per_row(c))
}

/// Evaluate an argument expression over the batch to a full-length array (a literal broadcasts, a
/// column passes through, a computed expr is materialized). Type-agnostic: the caller reads the cells
/// with the right accessor (`utf8_at` for a text arg, `infer_input_at` for infer's text-OR-image arg).
async fn eval_arg(expr: &Expr, batch: &RecordBatch) -> DFResult<ArrayRef> {
    if crate::execution_boundary::nonblocking_expr(expr) {
        return expr.evaluate(batch)?.into_array(batch.num_rows());
    }
    let expr = expr.clone();
    let batch = batch.clone();
    crate::execution_boundary::run(move || expr.evaluate(&batch)?.into_array(batch.num_rows()))
        .await
}

/// The string cell at `row` of an evaluated argument array (Utf8 / LargeUtf8 / Utf8View). `None` for
/// a NULL cell or a non-string array (→ that row isn't inferred — a null-output envelope).
fn utf8_at(array: &ArrayRef, row: usize) -> Option<String> {
    if array.is_null(row) {
        return None;
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = array.as_any().downcast_ref::<StringViewArray>() {
        return Some(a.value(row).to_string());
    }
    None
}

/// Read one text or encoded-image input from any supported Arrow string/binary type.
/// Null or unsupported cells return `None` and receive null-output envelopes.
/// The plan-time `vision` flag selects the model; this helper selects the input form.
fn infer_input_at(array: &ArrayRef, row: usize) -> Option<InferInput> {
    if let Some(text) = utf8_at(array, row) {
        return Some(InferInput::Text(text));
    }
    if array.is_null(row) {
        return None;
    }
    if let Some(a) = array.as_any().downcast_ref::<BinaryArray>() {
        return Some(InferInput::Image(a.value(row).to_vec()));
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeBinaryArray>() {
        return Some(InferInput::Image(a.value(row).to_vec()));
    }
    if let Some(a) = array.as_any().downcast_ref::<BinaryViewArray>() {
        return Some(InferInput::Image(a.value(row).to_vec()));
    }
    None
}

/// Borrow an embed input through the memo probe. Large image bytes are copied only for genuine
/// cache misses, immediately before the async transport takes ownership; a warm hit never memcpy's
/// the Arrow cell merely to hash and discard it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum EmbedInputRef<'a> {
    Text(&'a str),
    Image(&'a [u8]),
}

fn embed_input_at(array: &ArrayRef, row: usize) -> Option<EmbedInputRef<'_>> {
    if array.is_null(row) {
        return None;
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Some(EmbedInputRef::Text(a.value(row)));
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Some(EmbedInputRef::Text(a.value(row)));
    }
    if let Some(a) = array.as_any().downcast_ref::<StringViewArray>() {
        return Some(EmbedInputRef::Text(a.value(row)));
    }
    if let Some(a) = array.as_any().downcast_ref::<BinaryArray>() {
        return Some(EmbedInputRef::Image(a.value(row)));
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeBinaryArray>() {
        return Some(EmbedInputRef::Image(a.value(row)));
    }
    if let Some(a) = array.as_any().downcast_ref::<BinaryViewArray>() {
        return Some(EmbedInputRef::Image(a.value(row)));
    }
    None
}

impl From<EmbedInputRef<'_>> for EmbedInput {
    fn from(input: EmbedInputRef<'_>) -> Self {
        match input {
            EmbedInputRef::Text(text) => Self::Text(text.to_owned()),
            EmbedInputRef::Image(image) => Self::Image(image.to_vec()),
        }
    }
}

// Share backend routing between optimizer operators and bare UDF calls so the same
// SQL cannot select different models when a rewrite fires.
// test_rust_python_bridge.py pins the remaining Rust↔Python agreement.

/// True for an encoded-image column type — `infer`'s / `embed`'s arg 0 when it is a `read_images`
/// `image` (`large_binary`) rather than text. Drives the plan-time `vision` flag on [`AiCall::Infer`]
/// and the `vision` flag on [`AiCall::Embed`].
pub(crate) fn is_image_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    )
}

/// Render one argument expression for a progress label: a column as its bare name (so the bar reads
/// `infer(content, …, BOOLEAN)`, not the physical `content@0`), a string/scalar literal single-quoted (the
/// prompt as written), anything else via its Display. Presentation only — keeps physical-plan noise
/// out of the user-facing bar while staying unique per distinct argument expression.
fn render_arg(expr: &Expr) -> String {
    if let Some(col) = expr.downcast_ref::<Column>() {
        col.name().to_string()
    } else if let Some(lit) = expr.downcast_ref::<Literal>() {
        format!("'{}'", lit.value())
    } else {
        expr.to_string()
    }
}

impl AiCall {
    /// The envelope struct type this call appends — only `output`'s type differs per function
    /// (`Boolean` for infer, a `FixedSizeList<f32, dim>` for embed).
    pub(crate) fn envelope_type(&self) -> DataType {
        match self {
            AiCall::InferBoolean { .. } => DataType::Struct(boolean_envelope_fields()),
            AiCall::Embed { dim, .. } => DataType::Struct(envelope_fields(embed_output_type(*dim))),
            AiCall::Infer { schema, .. } => {
                DataType::Struct(infer_envelope_fields(schema.output_type()))
            }
        }
    }

    /// This call's public SQL/Flight face. Model selection and capability/cache identity use the
    /// separate route/model key below, so both inference strategies still share `infer`.
    pub(crate) fn face(&self) -> &'static str {
        match self {
            AiCall::InferBoolean { .. } | AiCall::Infer { .. } => "infer",
            AiCall::Embed { .. } => "embed",
        }
    }

    /// The planner-selected model/backend route. It is carried with the call so every optimizer
    /// shape and runtime position consumes exactly the same decision.
    pub(crate) fn route(&self) -> &'static str {
        match self {
            AiCall::InferBoolean { .. } => InferenceRoute::Boolean.id(),
            AiCall::Infer { .. } => InferenceRoute::Structured.id(),
            AiCall::Embed { .. } => "embed",
        }
    }

    pub(crate) fn model_key(&self) -> &'static str {
        match self {
            AiCall::InferBoolean { .. } => InferenceRoute::Boolean.model_key(),
            AiCall::Infer { .. } => InferenceRoute::Structured.model_key(),
            AiCall::Embed { .. } => "embed",
        }
    }

    /// The embedding vector-space prompt contract, when this is an embed call. Remote servers
    /// advertise the same value at plan/runtime construction so a raw endpoint cannot silently
    /// satisfy a managed Qwen request.
    pub(crate) fn embed_prompt_contract(&self) -> Option<&'static str> {
        match self {
            AiCall::Embed { .. } => Some(super::transport::EMBED_PROMPT_QWEN3_VL_V1),
            _ => None,
        }
    }

    /// Whether this call's decoding mode produces field-level confidence. Free-form `TEXT`
    /// shares the structured model route but deliberately has no grammar, logprobs, or scorer.
    pub(crate) fn requires_confidence(&self) -> bool {
        matches!(
            self,
            AiCall::Infer {
                schema: GenerativeSchema::Constrained { .. },
                ..
            }
        )
    }

    /// True if every ROW-VARYING argument is constant across rows — references no input column AND no
    /// volatile function (see [`expr_varies_per_row`]) — so this call yields the SAME envelope for
    /// every row. The model / schema arguments are already query-constant literals, so only the
    /// document / question / text inputs decide it. `AiProjectExec` computes a constant call ONCE and
    /// fans the result to its (CSE-deduped) column rather than per row.
    pub(crate) fn is_constant(&self) -> bool {
        match self {
            AiCall::InferBoolean {
                document, question, ..
            }
            | AiCall::Infer {
                document, question, ..
            } => !expr_varies_per_row(document) && !expr_varies_per_row(question),
            AiCall::Embed { text, .. } => !expr_varies_per_row(text),
        }
    }

    /// The call's row arguments (its document and question, or its text): any AI call nested in
    /// them runs too.
    pub(crate) fn argument_exprs(&self) -> Vec<&Expr> {
        match self {
            AiCall::InferBoolean {
                document, question, ..
            }
            | AiCall::Infer {
                document, question, ..
            } => vec![document, question],
            AiCall::Embed { text, .. } => vec![text],
        }
    }

    /// True when this call runs a served model over an IMAGE. The runtime passes it to the pin so
    /// the server loads the `--mmproj` projector — the lazy single-copy vision upgrade.
    pub(crate) fn is_vision(&self) -> bool {
        matches!(
            self,
            AiCall::Infer { vision: true, .. } | AiCall::Embed { vision: true, .. }
        )
    }

    /// This call site's progress key — the call rendered from its argument EXPRESSIONS, which is also
    /// the bar's label. Distinct calls (e.g. two `infer` prompts) get distinct keys → distinct
    /// bars; the matrix `infer(c, question_col, BOOLEAN)` renders ONE key (the column expr, not the per-row
    /// value), so the whole matrix stays one bar. See [`crate::udf_progress`].
    pub(crate) fn progress_label(&self) -> String {
        match self {
            AiCall::InferBoolean { document, question } => format!(
                "infer({}, {}, BOOLEAN)",
                render_arg(document),
                render_arg(question)
            ),
            AiCall::Embed { text, .. } => format!("embed({})", render_arg(text)),
            AiCall::Infer {
                document, question, ..
            } => format!("infer({}, {})", render_arg(document), render_arg(question)),
        }
    }

    /// Compute this call's envelope column over `batch` (all rows), `window` inferences in flight,
    /// results in INPUT ORDER (`buffered`, not `buffer_unordered`). The single place that dispatches
    /// on the AI function: evaluate the argument expressions, run the per-function transport, build
    /// the envelope. The filter passes a 1-row batch (window 1, its W is across rows); the projection
    /// can also pass a full batch (window = W). A NULL/non-string argument row is not inferred.
    /// Provider rejections become row errors; transport/contract failures fail the query.
    pub(crate) async fn compute(
        &self,
        rt: &RustRuntime,
        batch: &RecordBatch,
        window: usize,
    ) -> DFResult<ArrayRef> {
        super::runtime::execution_work(self.compute_inner(rt, batch, window)).await
    }

    async fn compute_inner(
        &self,
        rt: &RustRuntime,
        batch: &RecordBatch,
        window: usize,
    ) -> DFResult<ArrayRef> {
        match self {
            AiCall::InferBoolean {
                document, question, ..
            } => {
                let docs = eval_arg(document, batch).await?;
                let questions = eval_arg(question, batch).await?;
                let label = self.progress_label();
                let key = (rt.row_work.is_some() && batch.num_rows() == 1)
                    .then(|| {
                        Some(boolean_key(
                            "execution",
                            &utf8_at(&questions, 0)?,
                            &utf8_at(&docs, 0)?,
                        ))
                    })
                    .flatten();
                coalesced_row(
                    rt,
                    key,
                    &label,
                    boolean_envelope_from_arrays(rt, &docs, &questions, window, &label),
                )
                .await
            }
            AiCall::Embed {
                text,
                normalize,
                dim,
                ..
            } => {
                let arr = eval_arg(text, batch).await?;
                let label = self.progress_label();
                let key = (rt.row_work.is_some() && batch.num_rows() == 1)
                    .then(|| {
                        embed_input_at(&arr, 0).map(|input| match input {
                            EmbedInputRef::Text(text) => {
                                embed_text_key("execution", *normalize, "expression", text)
                            }
                            EmbedInputRef::Image(image) => {
                                embed_image_key("execution", *normalize, "expression", image)
                            }
                        })
                    })
                    .flatten();
                coalesced_row(
                    rt,
                    key,
                    &label,
                    embed_envelope_from_arrays(rt, &arr, *normalize, *dim, window, &label),
                )
                .await
            }
            AiCall::Infer {
                document,
                question,
                schema,
                ..
            } => {
                let docs = eval_arg(document, batch).await?;
                let questions = eval_arg(question, batch).await?;
                let label = self.progress_label();
                let key = (rt.row_work.is_some() && batch.num_rows() == 1)
                    .then(|| {
                        let question = utf8_at(&questions, 0)?;
                        let input = embed_input_at(&docs, 0)?;
                        let (modality, content) = match input {
                            EmbedInputRef::Text(text) => (0, text.as_bytes()),
                            EmbedInputRef::Image(image) => (1, image),
                        };
                        Some(infer_key(
                            "execution",
                            &question,
                            modality,
                            content,
                            schema.schema_hash(),
                            super::transport::INFER_N_PREDICT,
                            rt.confidence_method.as_deref(),
                        ))
                    })
                    .flatten();
                coalesced_row(
                    rt,
                    key,
                    &label,
                    infer_envelope_from_arrays(rt, &docs, &questions, schema, window, &label),
                )
                .await
            }
        }
    }
}

/// Keep deduplication above the backend port when the conveyor slices batches
/// into rows. Followers share the envelope, not token/work counters. The bounded
/// execution memo is discarded with this runtime and never authorizes disk hits.
async fn coalesced_row(
    rt: &RustRuntime,
    key: Option<MemoKey>,
    label: &str,
    compute: impl std::future::Future<Output = DFResult<ArrayRef>>,
) -> DFResult<ArrayRef> {
    let (Some(work), Some(key)) = (&rt.row_work, key) else {
        return compute.await;
    };
    let entry = work.entry(key);
    let mut entry = entry.lock().await;
    if let Some(value) = entry.as_ref() {
        let value = value
            .as_ref()
            .map_err(|error| datafusion::common::DataFusionError::Shared(error.clone()))?;
        let counter = rt.progress.activate(label, rt.expected_rows);
        counter.add_rows(1);
        counter.add_deduplicated_rows(1);
        report_envelope_errors(value, &counter);
        return Ok(value.clone());
    }
    let value = match compute.await {
        Ok(value) => value,
        Err(error) => {
            // A duplicate waiter must observe the same systemic failure, not
            // retry the model while the query is propagating that failure.
            let error = Arc::new(error);
            *entry = Some(Err(error.clone()));
            return Err(datafusion::common::DataFusionError::Shared(error));
        }
    };
    *entry = Some(Ok(value.clone()));
    work.complete(key, value.clone());
    Ok(value)
}

// Deduplicate above ComputeBackend so Local and Remote infer the same distinct rows,
// then scatter envelopes back to input order. NULL is a distinct key producing a
// null-output envelope. The memo handles cross-query reuse separately.

/// Collapse identical input rows to the DISTINCT set (first-seen order) + a per-row index into it. A
/// NULL is an ordinary distinct KEY (`inputs` is `Vec<(Option<_>, Option<_>)>` / `Vec<Option<_>>`), so
/// every row maps to a valid distinct index — no empty-set edge beyond a genuinely 0-row batch. Clones
/// each distinct key exactly once (`seen` borrows `inputs`); a duplicate row clones nothing.
fn dedup_inputs<K: Eq + std::hash::Hash + Clone>(inputs: &[K]) -> (Vec<K>, Vec<u32>) {
    // Single-row calls cannot contain duplicates; skip allocation on this hot path.
    if inputs.len() <= 1 {
        return (inputs.to_vec(), vec![0u32; inputs.len()]);
    }
    let mut distinct: Vec<K> = Vec::new();
    let mut seen: std::collections::HashMap<&K, u32> = std::collections::HashMap::new();
    let mut row_to_distinct = Vec::with_capacity(inputs.len());
    for k in inputs {
        let idx = match seen.get(k) {
            Some(&i) => i,
            None => {
                let i = distinct.len() as u32;
                distinct.push(k.clone());
                seen.insert(k, i);
                i
            }
        };
        row_to_distinct.push(idx);
    }
    (distinct, row_to_distinct)
}

/// Fan a DISTINCT-row envelope back to full per-row length via the `dedup_inputs` map — one `take`
/// over the nested envelope (`StructArray`/`FixedSizeList`). Every index is valid (nulls are distinct
/// keys, not skipped), so the output is exactly `indices.len()` rows in input order.
fn scatter_envelope(distinct_env: &ArrayRef, indices: Vec<u32>) -> DFResult<ArrayRef> {
    // An identity map can reuse the distinct envelope without copying its buffers.
    if indices.len() == distinct_env.len()
        && indices.iter().enumerate().all(|(i, &j)| j as usize == i)
    {
        return Ok(Arc::clone(distinct_env));
    }
    let idx = UInt32Array::from(indices);
    datafusion::arrow::compute::take(distinct_env, &idx, None)
        .map_err(|e| exec_datafusion_err!("scatter deduped envelope: {e}"))
}

/// Observe the final public error field after scatter, so every affected input row counts and
/// envelope-only validation/confidence errors are included. Arrow already stores the null count:
/// this adds no row traversal, bitmap allocation, or Python callback. Query failures never reach
/// this successful-envelope boundary. Progress is inert when disabled.
fn scatter_reported_envelope(
    distinct_env: StructArray,
    indices: Vec<u32>,
    counter: &CallCounter,
) -> DFResult<ArrayRef> {
    let full = scatter_envelope(&(Arc::new(distinct_env) as ArrayRef), indices)?;
    report_envelope_errors(&full, counter);
    Ok(full)
}

fn report_envelope_errors(full: &ArrayRef, counter: &CallCounter) {
    if counter.is_enabled() {
        if let Some(errors) = full
            .as_any()
            .downcast_ref::<StructArray>()
            .and_then(|envelope| envelope.column_by_name("error"))
        {
            counter.add_error_rows((errors.len() - errors.null_count()) as u64);
        }
    }
}

// ── the results cache, above the compute port ──
// Keep this section marker stable for external source-level profiling tools.
// Splice cached and fresh rows before envelope construction for both Local and Remote.
// Require memo_identity (remote: advertised output_identity from server_capabilities); without it,
// disable caching so different models or servers cannot replay one another’s answers.

/// Which distinct rows the cache already knows, and the keys to persist the rest under. `hits[i]` is
/// `Some` for a row served from disk; `misses` are the indices the port must actually infer, in
/// order; `keys[i]` is the key row `i` was probed with (`None` = uncacheable, i.e. a null input).
///
/// The whole gate lives here rather than at the three call sites so that the two invariants the
/// faces kept re-establishing by hand are structural instead: `misses` is exactly the indices where
/// `hits` is `None` (which [`Self::merge`] depends on), and a row is persisted under the SAME key it
/// was probed with — computed ONCE, since hashing it means hashing a whole document or image.
struct MemoSplit<T> {
    hits: Vec<Option<T>>,
    misses: Vec<usize>,
    keys: Vec<Option<MemoKey>>,
}

impl<T> MemoSplit<T> {
    /// Probe the cache once per distinct input. `key_of` returns `None` for a row that cannot be
    /// cached (a null input: no model call, so nothing to remember); those are misses the port
    /// answers instantly. Hits are counted here — they are instant, and the bar must still reach `n`.
    fn probe<K>(
        distinct: &[K],
        counter: &Arc<CallCounter>,
        key_of: impl Fn(&K) -> Option<MemoKey>,
        get_many: impl FnOnce(&[Option<MemoKey>]) -> Vec<Option<T>>,
    ) -> Self {
        let keys: Vec<_> = distinct.iter().map(key_of).collect();
        let mut hits = get_many(&keys);
        if hits.len() != keys.len() {
            hits = (0..keys.len()).map(|_| None).collect();
        }
        let mut misses = Vec::new();
        for (i, hit) in hits.iter().enumerate() {
            if hit.is_none() {
                misses.push(i);
            }
        }
        let split = Self { hits, misses, keys };
        let cache_hits = (distinct.len() - split.misses.len()) as u64;
        counter.add_rows(cache_hits);
        counter.add_cache_hits(cache_hits);
        split
    }

    /// Everything is a miss — the cache-DISABLED case (no model identity, so a key would have to be
    /// the shared empty slot; see the section header).
    fn all_miss(n: usize) -> Self {
        Self {
            hits: (0..n).map(|_| None).collect(),
            misses: (0..n).collect(),
            keys: vec![None; n],
        }
    }

    /// The inputs the port must infer, MOVED out of the distinct set in miss order. Moving rather
    /// than cloning matters: an `infer` over `read_images` would otherwise memcpy every missed
    /// image, and the port takes ownership anyway.
    fn take_misses<K>(&self, distinct: Vec<K>) -> Vec<K> {
        distinct
            .into_iter()
            .zip(&self.hits)
            .filter_map(|(input, hit)| hit.is_none().then_some(input))
            .collect()
    }

    /// Persist the port's FRESH results (miss order) under the keys the probe already computed.
    /// `put` decides what is worth keeping — every face filters to genuine successes, because
    /// caching an error would poison that key forever (the memo invariant). `observe` runs in this
    /// same existing pass so progress telemetry never adds another traversal of response rows.
    fn store<'a>(
        &'a self,
        fresh: &'a [T],
        mut observe: impl FnMut(&T),
        put_many: impl FnOnce(Vec<(MemoKey, &'a T)>),
    ) {
        let mut cacheable = Vec::new();
        for (&i, value) in self.misses.iter().zip(fresh) {
            observe(value);
            if let Some(key) = &self.keys[i] {
                cacheable.push((*key, value));
            }
        }
        put_many(cacheable);
    }

    /// Splice the port's miss-ordered results back into DISTINCT order. `misses` is ascending and
    /// `hits[i]` is `None` exactly there, so this is a straight in-order fill. `fresh` is exactly
    /// `misses.len()` long (the port preserves input order), except when it was truncated by a
    /// systemic failure — the caller checks that first, so any leftover slot here is unreachable.
    fn merge(mut self, fresh: Vec<T>, fill: impl Fn() -> T) -> Vec<T> {
        let mut fresh = fresh.into_iter();
        for &i in &self.misses {
            match fresh.next() {
                Some(v) => self.hits[i] = Some(v),
                None => break,
            }
        }
        self.hits
            .into_iter()
            .map(|hit| hit.unwrap_or_else(&fill))
            .collect()
    }
}

/// One authoritative non-negative token count from a fresh completion. Prompt and generated
/// counts are intentionally validated independently: a partial timing object can still truthfully
/// contribute the field it supplied without fabricating the other half.
fn completion_token_count(value: Option<i64>) -> Option<u64> {
    u64::try_from(value?).ok()
}

/// `infer` over already-evaluated argument arrays (`docs` + `questions`, equal length). The shared
/// inference core for BOTH the operator path ([`AiCall::compute`], which evaluates arg expressions
/// first) and the bare registered scalar UDF (which receives the broadcast arg arrays directly).
/// Within-batch dedup happens HERE (above the port), so [`ComputeBackend::boolean_rows`] receives
/// the DISTINCT `(question, document)` pairs and `Local` (the `W` conveyor + memo) and `Remote` (one
/// `DoExchange`) infer identically. A NULL/non-string row is a distinct key → a null-output envelope;
/// a per-row model failure → null output + the error string; a remote transport failure → a hard
/// `DFError`.
pub(crate) async fn boolean_envelope_from_arrays(
    rt: &RustRuntime,
    docs: &ArrayRef,
    questions: &ArrayRef,
    window: usize,
    label: &str,
) -> DFResult<ArrayRef> {
    let counter = rt.progress.activate(label, rt.expected_rows);
    let n = docs.len();
    let inputs: Vec<(Option<String>, Option<String>)> = (0..n)
        .map(|r| (utf8_at(questions, r), utf8_at(docs, r)))
        .collect();
    counter.add_null_rows(
        inputs
            .iter()
            .filter(|(question, document)| question.is_none() || document.is_none())
            .count() as u64,
    );
    let (distinct, row_map) = dedup_inputs(&inputs);
    // Duplicate rows do NO inference — count them here (instant) so the bar still reaches `n`.
    let deduplicated = (n - distinct.len()) as u64;
    counter.add_rows(deduplicated);
    counter.add_deduplicated_rows(deduplicated);
    if distinct.is_empty() {
        return Ok(new_null_array(
            &DataType::Struct(boolean_envelope_fields()),
            n,
        ));
    }
    // Results-cache gate (both arms). A null-input row is a distinct key with no model call, so it
    // is never cached — it is a miss that the port answers instantly.
    let identity = rt.memo_identity();
    let split = match identity.as_deref() {
        Some(id) => MemoSplit::probe(
            &distinct,
            &counter,
            |(q, d)| match (q, d) {
                (Some(q), Some(d)) => Some(boolean_key(id, q, d)),
                _ => None,
            },
            |keys| {
                rt.memo.get_many_decoded(BOOLEAN_CODEC, keys, |bytes| {
                    serde_json::from_slice::<BooleanParsed>(bytes).ok().map(Ok)
                })
            },
        ),
        None => MemoSplit::all_miss(distinct.len()),
    };
    let misses = split.take_misses(distinct);
    let port = if misses.is_empty() {
        PortRows::local(Vec::new())
    } else {
        rt.backend()?
            .backend()
            .boolean_rows(misses, &counter, window)
            .await?
    };
    // Persist ONLY real verdicts with successfully extracted confidence. A degenerate 200, an
    // unparseable token, or a transient missing-logprobs response must retry rather than poison the
    // persistent key forever (the memo invariant).
    let (mut input_tokens, mut input_token_observations) = (0_u64, 0_u64);
    let (mut output_tokens, mut output_token_observations) = (0_u64, 0_u64);
    split.store(
        &port.rows,
        |parsed| {
            if let Ok(p) = parsed {
                if let Some(tokens) = completion_token_count(p.prompt_n) {
                    input_tokens = input_tokens.saturating_add(tokens);
                    input_token_observations = input_token_observations.saturating_add(1);
                }
                if let Some(tokens) = completion_token_count(p.predicted_n) {
                    output_tokens = output_tokens.saturating_add(tokens);
                    output_token_observations = output_token_observations.saturating_add(1);
                }
            }
        },
        |entries| {
            rt.memo.put_many(
                BOOLEAN_CODEC,
                entries
                    .into_iter()
                    .filter_map(|(key, parsed)| {
                        let parsed = parsed.as_ref().ok()?;
                        parsed
                            .is_cacheable()
                            .then(|| serde_json::to_vec(parsed).ok().map(|bytes| (key, bytes)))?
                    })
                    .collect(),
            );
        },
    );
    counter.add_input_token_stats(input_tokens, input_token_observations);
    counter.add_output_token_stats(output_tokens, output_token_observations);
    let rows = split.merge(port.rows, || Ok(BooleanParsed::null()));
    let (model, model_hash) = rt.provenance(port.model, port.model_hash);
    let distinct_env = build_boolean_envelope(&rows, model.as_deref(), model_hash.as_deref());
    scatter_reported_envelope(distinct_env, row_map, &counter)
}

/// `embed` over an already-evaluated `texts` array — the embed peer of [`boolean_envelope_from_arrays`],
/// shared by the projection operator and the bare scalar UDF. Optional L2 normalize happens in the
/// transport; the output is a `FixedSizeList<f32, dim>` at the model's embedding width. A null input
/// row → null output; a transport vector whose width ≠ `dim` → a per-row error (see
/// [`build_embed_envelope`]).
pub(crate) async fn embed_envelope_from_arrays(
    rt: &RustRuntime,
    texts: &ArrayRef,
    normalize: bool,
    dim: i32,
    window: usize,
    label: &str,
) -> DFResult<ArrayRef> {
    let counter = rt.progress.activate(label, rt.expected_rows);
    let n = texts.len();
    let inputs: Vec<Option<EmbedInputRef<'_>>> = (0..n).map(|r| embed_input_at(texts, r)).collect();
    counter.add_null_rows(inputs.iter().filter(|input| input.is_none()).count() as u64);
    let (distinct, row_map) = dedup_inputs(&inputs);
    let deduplicated = (n - distinct.len()) as u64;
    counter.add_rows(deduplicated);
    counter.add_deduplicated_rows(deduplicated);
    if distinct.is_empty() {
        return Ok(new_null_array(
            &DataType::Struct(envelope_fields(embed_output_type(dim))),
            n,
        ));
    }
    // Results-cache gate (both arms). Embedding is deterministic for a fixed model, so a repeat
    // `(identity, normalize, text)` is served from disk. A null input is a miss with no model call.
    let identity = rt.memo_identity();
    let prompt_contract = rt.embed_prompt_contract()?;
    let split = match identity.as_deref() {
        Some(id) => MemoSplit::probe(
            &distinct,
            &counter,
            |input| match input {
                Some(EmbedInputRef::Text(text)) => {
                    Some(embed_text_key(id, normalize, prompt_contract, text))
                }
                Some(EmbedInputRef::Image(image)) => {
                    Some(embed_image_key(id, normalize, prompt_contract, image))
                }
                None => None,
            },
            |keys| {
                rt.memo.get_many_decoded(EMBEDDING_CODEC, keys, |bytes| {
                    decode_embedding(bytes)
                        .filter(|vector| vector.len() == dim as usize)
                        .map(|vector| {
                            Ok(Some(super::transport::EmbedParsed {
                                vector,
                                processed_tokens: None,
                            }))
                        })
                })
            },
        ),
        None => MemoSplit::all_miss(distinct.len()),
    };
    let misses = split
        .take_misses(distinct)
        .into_iter()
        .map(|input| input.map(EmbedInput::from))
        .collect::<Vec<_>>();
    let port = if misses.is_empty() {
        PortRows::local(Vec::new())
    } else {
        rt.backend()?
            .backend()
            .embed_rows(misses, normalize, prompt_contract, &counter, window)
            .await?
    };
    // Match the envelope's declared-width check before publication. Any wrong-width
    // vector is a row error, not a reusable result, even when it is nonempty.
    let (mut processed_tokens, mut token_observations) = (0_u64, 0_u64);
    split.store(
        &port.rows,
        |row| {
            if let Ok(Some(parsed)) = row {
                if let Some(tokens) = parsed.processed_tokens {
                    processed_tokens = processed_tokens.saturating_add(tokens);
                    token_observations = token_observations.saturating_add(1);
                }
            }
        },
        |entries| {
            rt.memo.put_many(
                EMBEDDING_CODEC,
                entries
                    .into_iter()
                    .filter_map(|(key, row)| {
                        let parsed = row.as_ref().ok()?.as_ref()?;
                        (parsed.vector.len() == dim as usize)
                            .then(|| (key, encode_embedding(&parsed.vector)))
                    })
                    .collect(),
            );
        },
    );
    counter.add_input_token_stats(processed_tokens, token_observations);
    let rows = split.merge(port.rows, || Ok(None));
    let (model, model_hash) = rt.provenance(port.model, port.model_hash);
    let distinct_env = build_embed_envelope(&rows, dim, model.as_deref(), model_hash.as_deref());
    scatter_reported_envelope(distinct_env, row_map, &counter)
}

fn prepare_infer_result(parsed: &mut InferParsed, schema: &GenerativeSchema) {
    if matches!(schema, GenerativeSchema::Text) {
        return;
    }
    let Some(output) = parsed.output_json.as_deref() else {
        return;
    };
    match schema.normalize_output_json(output) {
        Ok(normalized) => {
            parsed.output_json = Some(normalized);
            parsed.output_validation = Some(Ok(()));
        }
        Err(error) => parsed.output_validation = Some(Err(error)),
    }
}

fn infer_result_is_cacheable(parsed: &InferParsed, confidence_required: bool) -> bool {
    parsed.is_cacheable(confidence_required)
        && (!confidence_required || matches!(parsed.output_validation, Some(Ok(()))))
}

/// Infer over evaluated document and question arrays for both the projection operator
/// and the bare scalar UDF. Deduplicate identical pairs within the batch, run bounded
/// concurrent requests, and restore input order.
///
/// Null inputs are not inferred. Provider rejections and decode errors become row
/// errors; Arrow structural, transport and systemic failures abort the query.
/// Constrained JSON is decoded through [`build_infer_envelope`]; free-form text is preserved.
///
/// The plan-owned `schema` supplies the Arrow type, grammar, prompt rendering and cache
/// hash together, preventing those contracts from being derived independently.
pub(crate) async fn infer_envelope_from_arrays(
    rt: &RustRuntime,
    docs: &ArrayRef,
    questions: &ArrayRef,
    schema: &GenerativeSchema,
    window: usize,
    label: &str,
) -> DFResult<ArrayRef> {
    // The three faces of the one parse, each read where it is used: the grammar goes to the
    // transport, the hash to the cache key, the type to the envelope builder.
    let constraint = schema.constraint();
    let schema_hash = schema.schema_hash();
    let counter = rt.progress.activate(label, rt.expected_rows);
    let n = docs.len();
    // `docs` is Utf8 (text infer) OR Binary (image infer — the `read_images` `image`); `infer_input_at`
    // maps each cell to the transport's text-vs-image branch, so one dedup + scatter serves both.
    let inputs: Vec<(Option<String>, Option<InferInput>)> = (0..n)
        .map(|r| (utf8_at(questions, r), infer_input_at(docs, r)))
        .collect();
    counter.add_null_rows(
        inputs
            .iter()
            .filter(|(question, document)| question.is_none() || document.is_none())
            .count() as u64,
    );
    let (distinct, row_map) = dedup_inputs(&inputs);
    let deduplicated = (n - distinct.len()) as u64;
    counter.add_rows(deduplicated);
    counter.add_deduplicated_rows(deduplicated);
    if distinct.is_empty() {
        return Ok(new_null_array(
            &DataType::Struct(infer_envelope_fields(schema.output_type())),
            n,
        ));
    }
    // Key by modality, content, schema and token budget. Free-form uses a schema sentinel;
    // it must never collide with constrained output, nor a smaller-budget result with a larger one.
    let identity = rt.memo_identity();
    let confidence_required = constraint.is_some();
    let confidence_method = constraint.and(rt.confidence_method.as_deref());
    // A constrained cache key requires BOTH model identity and the compute side's advertised
    // confidence semantics. A route that does not certify its scoring method is non-cacheable;
    // never guess a local method for remote scores.
    let cache_identity = match (identity.as_deref(), confidence_required, confidence_method) {
        (Some(id), false, _) | (Some(id), true, Some(_)) => Some(id),
        _ => None,
    };
    let split = match cache_identity {
        Some(id) => MemoSplit::probe(
            &distinct,
            &counter,
            |(q, d)| match (q, d) {
                (Some(q), Some(d)) => {
                    let (modality, content): (u8, &[u8]) = match d {
                        InferInput::Text(s) => (0, s.as_bytes()),
                        InferInput::Image(b) => (1, b.as_slice()),
                    };
                    Some(infer_key(
                        id,
                        q,
                        modality,
                        content,
                        schema_hash,
                        crate::ai::transport::INFER_N_PREDICT,
                        confidence_method,
                    ))
                }
                _ => None,
            },
            |keys| {
                rt.memo.get_many_decoded(INFER_CODEC, keys, |bytes| {
                    let mut parsed = serde_json::from_slice::<InferParsed>(bytes).ok()?;
                    prepare_infer_result(&mut parsed, schema);
                    // Revalidate every deserialized value against the plan-owned semantic schema;
                    // cache bytes never carry the query-local validation marker.
                    infer_result_is_cacheable(&parsed, confidence_required).then_some(Ok(parsed))
                })
            },
        ),
        None => MemoSplit::all_miss(distinct.len()),
    };
    let misses = split.take_misses(distinct);
    let mut port = if misses.is_empty() {
        PortRows::local(Vec::new())
    } else {
        rt.backend()?
            .backend()
            .infer_rows(misses, constraint, &counter, window)
            .await?
    };
    if let Some(expected) = confidence_method {
        for parsed in port
            .rows
            .iter_mut()
            .filter_map(|row| row.as_mut().ok())
            .filter(|parsed| parsed.should_score_confidence())
        {
            parsed.validate_confidence_method(expected);
        }
    }
    let fresh_confidence = validate_infer_confidence(&mut port.rows, schema)?;
    for parsed in port.rows.iter_mut().filter_map(|row| row.as_mut().ok()) {
        prepare_infer_result(parsed, schema);
    }
    let mut decoded_confidence = vec![None; split.hits.len()];
    for (&distinct_index, decoded) in split.misses.iter().zip(fresh_confidence) {
        decoded_confidence[distinct_index] = decoded;
    }
    // Cache ONLY a complete, non-empty parse: `truncated` (finish_reason=length) becomes a targeted
    // per-row error, and `output_json: None` is a degenerate 200 — persisting either poisons the key
    // forever (the memo invariant: errors are never cached).
    let (mut input_tokens, mut input_token_observations) = (0_u64, 0_u64);
    let (mut output_tokens, mut output_token_observations) = (0_u64, 0_u64);
    split.store(
        &port.rows,
        |parsed| {
            if let Ok(p) = parsed {
                if let Some(tokens) = completion_token_count(p.prompt_n) {
                    input_tokens = input_tokens.saturating_add(tokens);
                    input_token_observations = input_token_observations.saturating_add(1);
                }
                if let Some(tokens) = completion_token_count(p.predicted_n) {
                    output_tokens = output_tokens.saturating_add(tokens);
                    output_token_observations = output_token_observations.saturating_add(1);
                }
            }
        },
        |entries| {
            rt.memo.put_many(
                INFER_CODEC,
                entries
                    .into_iter()
                    .filter_map(|(key, parsed)| {
                        let parsed = parsed.as_ref().ok()?;
                        infer_result_is_cacheable(parsed, confidence_required)
                            .then(|| serde_json::to_vec(parsed).ok().map(|bytes| (key, bytes)))?
                    })
                    .collect(),
            );
        },
    );
    counter.add_input_token_stats(input_tokens, input_token_observations);
    counter.add_output_token_stats(output_tokens, output_token_observations);
    let rows = split.merge(port.rows, || Ok(InferParsed::null()));
    let (model, model_hash) = rt.provenance(port.model, port.model_hash);
    let distinct_env = build_infer_envelope_with_decoded_confidence(
        &rows,
        schema,
        model.as_deref(),
        model_hash.as_deref(),
        Some(&decoded_confidence),
    )?;
    scatter_reported_envelope(distinct_env, row_map, &counter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::memo::{results_key, NS_INFER};
    use datafusion::arrow::array::Int32Array;

    #[test]
    fn boolean_progress_label_emits_the_canonical_sql_type() {
        let call = AiCall::InferBoolean {
            document: Arc::new(Column::new("content", 0)),
            question: Arc::new(Column::new("question", 1)),
        };
        assert_eq!(call.progress_label(), "infer(content, question, BOOLEAN)");
    }

    // Local and Remote share this dedup/scatter. Remote coverage lives in
    // test_flight.py::test_engine_remote_dedups_identical_rows_before_shipping.

    #[test]
    fn dedup_collapses_duplicates_and_keeps_nulls_as_keys() {
        let s = |x: &str| Some(x.to_string());
        let inputs = vec![
            (s("q"), s("a")),
            (s("q"), s("a")),
            (s("q"), s("b")),
            (None, None), // a null is its OWN distinct key (not skipped) → a null-output row
            (None, None),
            (s("q"), s("a")),
        ];
        let (distinct, row_map) = dedup_inputs(&inputs);
        assert_eq!(
            distinct.len(),
            3,
            "a, b, null → 3 distinct inferences, not 6"
        );
        // First-seen order; EVERY row maps to a valid index (no skipped/null index).
        assert_eq!(row_map, vec![0, 0, 1, 2, 2, 0]);
    }

    #[test]
    fn scatter_fans_distinct_rows_back_in_input_order() {
        // A stand-in distinct "envelope" of 3 rows; the map fans them to 6 rows.
        let distinct: ArrayRef = Arc::new(Int32Array::from(vec![10, 20, 30]));
        let full = scatter_envelope(&distinct, vec![0, 0, 1, 2, 2, 0]).unwrap();
        let full = full.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(full.values(), &[10, 10, 20, 30, 30, 10]);
    }

    #[test]
    fn scatter_identity_map_returns_the_input_untouched() {
        // No duplicates → identity map → the fast path returns the same Arc, not a copy.
        let distinct: ArrayRef = Arc::new(Int32Array::from(vec![10, 20, 30]));
        let full = scatter_envelope(&distinct, vec![0, 1, 2]).unwrap();
        assert!(
            Arc::ptr_eq(&distinct, &full),
            "identity scatter must skip the take copy"
        );
    }

    #[test]
    fn constrained_cache_admission_rejects_semantically_invalid_output() {
        let schema = crate::ai::schema::parse_infer_schema("INT")
            .unwrap()
            .generative()
            .unwrap();
        let prepared = |output: &str| {
            let mut parsed = InferParsed {
                output_json: Some(output.to_string()),
                confidence: crate::ai::parse::InferConfidence::Scored {
                    json: "0.9".to_string(),
                    method: "test".to_string(),
                },
                ..InferParsed::null()
            };
            prepare_infer_result(&mut parsed, &schema);
            parsed
        };

        assert!(infer_result_is_cacheable(&prepared("2147483647"), true));
        assert!(!infer_result_is_cacheable(&prepared("2147483648"), true));
    }

    #[test]
    fn partial_batch_store_keeps_successes_under_their_original_probe_keys() {
        let counter = Arc::new(CallCounter::default());
        let distinct = vec![0_u8, 1, 2, 3];
        let keys: Vec<_> = distinct
            .iter()
            .map(|value| results_key(NS_INFER, &[&[*value]]))
            .collect();
        let split = MemoSplit::probe(
            &distinct,
            &counter,
            |value| Some(keys[*value as usize]),
            |_| vec![Some(Ok("cached")), None, None, None],
        );
        let fresh = vec![Ok("one"), Err("row error"), Ok("three")];
        let mut stored = Vec::new();
        split.store(
            &fresh,
            |_| {},
            |entries| {
                stored.extend(
                    entries
                        .into_iter()
                        .filter_map(|(key, value)| value.as_ref().ok().map(|value| (key, *value))),
                );
            },
        );

        assert_eq!(stored, vec![(keys[1], "one"), (keys[3], "three")]);
        assert_eq!(
            split.merge(fresh, || Err("missing")),
            vec![Ok("cached"), Ok("one"), Err("row error"), Ok("three")]
        );
    }
}
