//! Build AI-function envelope StructArrays from native inference results.
//!
//! `envelope_fields` defines both the builder's layout and the declared UDF return type.
//! Unit tests pin field order; projection tests exercise the Arrow C-Data handoff.

use std::borrow::Cow;
use std::sync::Arc;

use datafusion::arrow::array::{
    new_empty_array, new_null_array, Array, ArrayRef, BooleanArray, FixedSizeListArray,
    Float32Array, Float64Array, Int64Array, StringArray, StringBuilder, StructArray,
};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::compute::concat;
use datafusion::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::arrow::json::reader::Decoder;
use datafusion::arrow::json::ReaderBuilder;
use datafusion::common::{exec_datafusion_err, Result as DFResult};

use super::backend::{BooleanRow, EmbedRow, InferRow, RowError};
use super::parse::{BooleanConfidence, InferConfidence, BOOLEAN_LABELS};
use super::schema::GenerativeSchema;

const MODEL_HASH_HEX_LEN: usize = 64;
const MODEL_ID_HEX_LEN: usize = 12;
const CONFIDENCE_UNAVAILABLE_PREFIX: &str = "confidence unavailable: ";

fn model_id_from_hash(model_hash: Option<&str>) -> Option<String> {
    let hash = model_hash?;
    if hash.len() != MODEL_HASH_HEX_LEN || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(hash[..MODEL_ID_HEX_LEN].to_ascii_lowercase())
}

/// Give confidence diagnostics the canonical public prefix exactly once.
fn public_confidence_error(error: &str) -> Cow<'_, str> {
    if error.starts_with(CONFIDENCE_UNAVAILABLE_PREFIX) {
        Cow::Borrowed(error)
    } else {
        Cow::Owned(format!("{CONFIDENCE_UNAVAILABLE_PREFIX}{error}"))
    }
}

/// The uniform AI-function envelope fields wrapping an `output_type` — the SINGLE definition of the
/// envelope struct layout, used by the projection builders below and `parse_dtype`'s `envelope:`
/// arm (`src/session/ai_udf.rs`, the declared UDF return type). Names/order/types/nullability live
/// here only, so the declared type and the built array can't drift. `output` varies by function; the
/// generic envelope uses scalar confidence, while constrained infer uses
/// [`infer_envelope_fields`] to derive a shape-preserving confidence type.
pub(crate) fn envelope_fields(output_type: DataType) -> Fields {
    envelope_fields_with_confidence(output_type, DataType::Float32)
}

fn confidence_field(field: &Field) -> Field {
    field
        .clone()
        .with_data_type(confidence_type(field.data_type()))
}

/// The confidence twin's Arrow type: containers preserve the output's names and shape, while every
/// scalar leaf becomes `Float32`. This is the Arrow spelling of the scorer's shape-preserving result.
pub(crate) fn confidence_type(output_type: &DataType) -> DataType {
    match output_type {
        DataType::Struct(fields) => DataType::Struct(
            fields
                .iter()
                .map(|field| confidence_field(field.as_ref()))
                .collect(),
        ),
        DataType::List(field) => DataType::List(Arc::new(confidence_field(field))),
        DataType::LargeList(field) => DataType::LargeList(Arc::new(confidence_field(field))),
        DataType::FixedSizeList(field, size) => {
            DataType::FixedSizeList(Arc::new(confidence_field(field)), *size)
        }
        _ => DataType::Float32,
    }
}

/// The envelope declaration for `infer`. Scalars retain the existing `Float32` confidence field;
/// structured/list outputs receive the recursively shape-preserving confidence type above.
pub(crate) fn infer_envelope_fields(output_type: DataType) -> Fields {
    let confidence = confidence_type(&output_type);
    envelope_fields_with_confidence(output_type, confidence)
}

fn envelope_fields_with_confidence(output_type: DataType, confidence_type: DataType) -> Fields {
    let probabilities = probabilities_type(&output_type);
    Fields::from(vec![
        Field::new(OUTPUT_FIELD, output_type, true),
        Field::new("confidence", confidence_type, true),
        Field::new("error", DataType::Utf8, true),
        Field::new("input_tokens", DataType::Int64, true),
        Field::new("input_ms", DataType::Float64, true),
        Field::new("output_tokens", DataType::Int64, true),
        Field::new("output_ms", DataType::Float64, true),
        Field::new("model", DataType::Utf8, true),
        Field::new("model_id", DataType::Utf8, true),
        Field::new(PROBABILITIES_FIELD, probabilities, true),
    ])
}

/// The envelope's per-label probability field: every label a classifier scored, with its
/// probability.
pub(crate) const PROBABILITIES_FIELD: &str = "probabilities";

/// `probabilities`' type follows the output, like `confidence`: a Boolean output has
/// `STRUCT<true FLOAT, false FLOAT, unknown FLOAT>` (filled by a classifier, null for a generative
/// model or a failed row), and every other output a null-typed field. A struct, not a map, so the
/// envelope keeps Arrow's row format and composes in `GROUP BY`, `DISTINCT` and set operations.
pub(crate) fn probabilities_type(output_type: &DataType) -> DataType {
    match output_type {
        DataType::Boolean => DataType::Struct(boolean_probability_fields()),
        _ => DataType::Null,
    }
}

fn boolean_probability_fields() -> Fields {
    BOOLEAN_LABELS
        .iter()
        .map(|label| Field::new(*label, DataType::Float32, true))
        .collect()
}

/// The probabilities column for Boolean rows: `{true: p, false: p, unknown: p}` where the model is
/// a classifier, null otherwise (a generative model, a failed or a null-input row).
fn boolean_probabilities(rows: &[BooleanRow]) -> ArrayRef {
    let scored: Vec<Option<[f64; 3]>> = rows
        .iter()
        .map(|r| r.as_ref().ok().and_then(|p| p.probabilities))
        .collect();
    let columns: Vec<ArrayRef> = (0..BOOLEAN_LABELS.len())
        .map(|label| {
            Arc::new(Float32Array::from_iter(
                scored.iter().map(|p| p.map(|p| p[label] as f32)),
            )) as ArrayRef
        })
        .collect();
    let validity = NullBuffer::from(scored.iter().map(Option::is_some).collect::<Vec<_>>());
    Arc::new(StructArray::new(
        boolean_probability_fields(),
        columns,
        Some(validity),
    ))
}

/// The infer envelope fields (`output: Boolean`).
pub(crate) fn boolean_envelope_fields() -> Fields {
    envelope_fields(DataType::Boolean)
}

/// `output`'s type for an embed envelope: a `FixedSizeList<f32, dim>` at the model's embedding
/// width. `dim` is resolved at plan time from local model metadata or remote capability
/// and read from the resolved return type. Response-width mismatches become row errors;
/// array construction enforces the declared width. A fixed size (vs a
/// variable `List`) is what downstream SIMD/vector ops want (`array_distance`, a Lance/vector index).
/// The child field is `"item"`, non-nullable (a null embed row is a null LIST slot, never a list of
/// null floats — the masked slot's child values are unread). `dim` is the model's width.
pub(crate) fn embed_output_type(dim: i32) -> DataType {
    DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), dim)
}

/// The embed dimension `N` carried by a resolved embed envelope type — the `Struct{output:
/// FixedSizeList<f32, N>, …}` that [`embed_output_type`] wraps. `None` for any other type (e.g. a
/// pre-resolution placeholder), so callers (`detect_ai_call`, the bare UDF) can read the plan-time
/// `N` straight off the already-resolved return type instead of re-resolving it.
pub(crate) fn embed_dim_from_envelope(dt: &DataType) -> Option<i32> {
    let DataType::Struct(fields) = dt else {
        return None;
    };
    let output = fields.iter().find(|f| f.name() == OUTPUT_FIELD)?;
    match output.data_type() {
        DataType::FixedSizeList(_, n) => Some(*n),
        _ => None,
    }
}

/// Named component arrays for the uniform envelope. Keeping same-typed columns in a struct prevents
/// call sites from silently swapping confidence diagnostics or timing fields positionally.
struct EnvelopeColumns {
    output: ArrayRef,
    confidence: ArrayRef,
    error: ArrayRef,
    input_tokens: ArrayRef,
    input_ms: ArrayRef,
    output_tokens: ArrayRef,
    output_ms: ArrayRef,
    /// Per-label probabilities for a classifier route; `None` builds the null column.
    probabilities: Option<ArrayRef>,
}

impl EnvelopeColumns {
    /// Assemble aligned component arrays and broadcast user-facing provenance to every row. The
    /// runtime keeps the full SHA-256 for integrity and cache identity; the envelope exposes only
    /// its compact 12-hex-character prefix.
    fn into_struct_array(self, model: Option<&str>, model_hash: Option<&str>) -> StructArray {
        let n = self.output.len();
        let output_type = &self.output.data_type().clone();
        let fields = envelope_fields_with_confidence(
            self.output.data_type().clone(),
            self.confidence.data_type().clone(),
        );
        let model_col = Arc::new(StringArray::from_iter((0..n).map(|_| model))) as ArrayRef;
        let model_id = model_id_from_hash(model_hash);
        let model_id_col =
            Arc::new(StringArray::from_iter((0..n).map(|_| model_id.as_deref()))) as ArrayRef;
        StructArray::new(
            fields,
            vec![
                self.output,
                self.confidence,
                self.error,
                self.input_tokens,
                self.input_ms,
                self.output_tokens,
                self.output_ms,
                model_col,
                model_id_col,
                self.probabilities
                    .unwrap_or_else(|| new_null_array(&probabilities_type(output_type), n)),
            ],
            None,
        )
    }
}

/// Assemble the infer envelope from per-row inference outcomes, in input order. `Ok(parsed)` → the
/// envelope from its fields (including a partial-success `error` when confidence failed);
/// `Err(msg)` → null `output` + the `error` string (per-row isolation: a failed row is a struct with
/// a null output + a non-null error, never a null struct).
pub(crate) fn build_boolean_envelope(
    rows: &[BooleanRow],
    model: Option<&str>,
    model_hash: Option<&str>,
) -> StructArray {
    let output =
        BooleanArray::from_iter(rows.iter().map(|r| r.as_ref().ok().and_then(|p| p.answer)));
    let confidence = Float32Array::from_iter(rows.iter().map(|r| {
        let state = &r.as_ref().ok()?.confidence;
        match state {
            BooleanConfidence::Scored { probability, .. } => Some(*probability as f32),
            _ => None,
        }
    }));
    let error = StringArray::from_iter(rows.iter().map(|r| match r {
        Err(error) => Some(Cow::Borrowed(error.as_str())),
        Ok(parsed) => match &parsed.confidence {
            BooleanConfidence::Failed { error, .. } => Some(public_confidence_error(error)),
            _ => None,
        },
    }));
    let input_tokens = Int64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.prompt_n)),
    );
    let input_ms = Float64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.prompt_ms)),
    );
    let output_tokens = Int64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.predicted_n)),
    );
    let output_ms = Float64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.predicted_ms)),
    );
    EnvelopeColumns {
        output: Arc::new(output),
        confidence: Arc::new(confidence),
        error: Arc::new(error),
        input_tokens: Arc::new(input_tokens),
        input_ms: Arc::new(input_ms),
        output_tokens: Arc::new(output_tokens),
        output_ms: Arc::new(output_ms),
        probabilities: Some(boolean_probabilities(rows)),
    }
    .into_struct_array(model, model_hash)
}

/// Assemble the embed envelope from per-row outcomes (vectors already normalized by the transport),
/// output as a `FixedSizeList<f32, dim>`. `Ok(None)` → a null-input row (null output, null `error` — no
/// inference ran); `Ok(Some(parsed))` → the vector (must be exactly `dim` wide); `Err(RowError)` →
/// null output + the `error` string. `confidence` + all four timing fields are null (an embedding is
/// deterministic and llama.cpp's embedding endpoints report no timings).
///
/// A fixed size means every row occupies exactly `dim` child slots: a null/error row keeps `dim`
/// **zero** placeholders masked by the null bit (Arrow ignores a null slot's child content — verified
/// against pyarrow's representation, which masks them too). A vector whose width ≠ `dim` is a (rare)
/// model/declared mismatch — surfaced as a per-row error rather than panicking the array build, so
/// the declared `dim` always equals the built width (the FFI invariant).
pub(crate) fn build_embed_envelope(
    rows: &[EmbedRow],
    dim: i32,
    model: Option<&str>,
    model_hash: Option<&str>,
) -> StructArray {
    let n = rows.len();
    let d = dim as usize;
    let mut flat: Vec<f32> = vec![0.0; n * d]; // null/error rows keep their `d` zeros
    let mut validity: Vec<bool> = Vec::with_capacity(n);
    let mut errors = StringBuilder::new();
    for (i, r) in rows.iter().enumerate() {
        match r {
            Ok(Some(parsed)) if parsed.vector.len() == d => {
                flat[i * d..(i + 1) * d].copy_from_slice(&parsed.vector);
                validity.push(true);
                errors.append_null();
            }
            Ok(Some(parsed)) => {
                validity.push(false);
                errors.append_value(format!(
                    "embed dimension mismatch: model returned {} floats, declared {d}",
                    parsed.vector.len()
                ));
            }
            Err(RowError(e)) => {
                validity.push(false);
                errors.append_value(e);
            }
            Ok(None) => {
                validity.push(false);
                errors.append_null();
            }
        }
    }
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let output: ArrayRef = Arc::new(FixedSizeListArray::new(
        item,
        dim,
        Arc::new(Float32Array::from(flat)),
        Some(NullBuffer::from(validity)),
    ));
    let error = errors.finish();
    let null = |dt: DataType| new_null_array(&dt, n);
    EnvelopeColumns {
        output,
        confidence: null(DataType::Float32),
        error: Arc::new(error),
        input_tokens: null(DataType::Int64),
        input_ms: null(DataType::Float64),
        output_tokens: null(DataType::Int64),
        output_ms: null(DataType::Float64),
        probabilities: None,
    }
    .into_struct_array(model, model_hash)
}

/// Construct the batch-reused decoder used by `decode_infer_row` to decode a row into
/// the declared output type via
/// the arrow-json decoder — which maps object keys to fields BY NAME (robust to the grammar-fixed key
/// order) and handles nesting/lists uniformly, so there is no hand-rolled recursive builder.
/// Row decoding reports invalid/non-conforming JSON in the envelope's error field.
///
/// The decoder only reads NDJSON **objects**, while a root type may be a scalar, a list or a struct.
/// Rather than fork into a per-type builder, every root is wrapped in a synthetic one-field object
/// (`{"output": <content>}`) and decoded against a one-field schema — so a root `ENUM`, a root
/// `ARRAY<VARCHAR>` and a `STRUCT<...>` all travel the SAME path, and `STRUCT` keeps no privilege it
/// hasn't earned.
/// Build the arrow-json decoder for the one-field wrapper schema. Held across a batch and rebuilt
/// only after a failed decode, which can leave partial tape state behind.
fn build_wrapper_decoder(wrapper: &SchemaRef) -> DFResult<Decoder> {
    ReaderBuilder::new(wrapper.clone())
        .build_decoder()
        .map_err(|e| exec_datafusion_err!("infer decoder init failed: {e}"))
}

fn decode_infer_row(decoder: &mut Decoder, open: &str, json: &str) -> Result<ArrayRef, String> {
    // Feed the wrapper INCREMENTALLY. arrow-json's tape decoder buffers a partial record across
    // `decode` calls, so the row's own bytes are read straight out of the model's string — no
    // per-row allocation and no copy of the whole generation just to prepend a key.
    let invalid = |e| format!("infer output is not valid JSON: {e}");
    decoder.decode(open.as_bytes()).map_err(invalid)?;
    decoder.decode(json.as_bytes()).map_err(invalid)?;
    decoder.decode(b"}").map_err(invalid)?;
    let batch = decoder
        .flush()
        .map_err(|e| format!("infer output did not conform to the schema: {e}"))?
        .ok_or_else(|| "infer output produced no complete JSON object".to_string())?;
    if batch.num_rows() != 1 {
        return Err(format!(
            "infer output decoded to {} rows, expected exactly 1",
            batch.num_rows()
        ));
    }
    // The single column IS the output, already at the declared type (it decoded against this
    // schema) — no reconstruction, so nothing here can disagree with the plan-time type.
    batch
        .columns()
        .first()
        .cloned()
        .ok_or_else(|| "infer output decoded to no columns".to_string())
}

/// The envelope's output field name — also the synthetic key `decode_infer_row` wraps every root
/// type under, and the name `embed_dim_from_envelope` looks up. One spelling, so the wrapper and the
/// lookups cannot drift apart.
pub(crate) const OUTPUT_FIELD: &str = "output";

/// The per-row error for a generation cut off at the token budget. The two decoding modes hit the
/// ceiling for different reasons and the advice differs: a constrained output is bounded by its
/// schema (so the fix is to narrow it), while free-form output is bounded by nothing at all — the
/// budget IS the length limit, and telling a user to "narrow the schema" when they asked for `VARCHAR`
/// names a knob that does not exist on their query.
fn truncated_message(schema: &GenerativeSchema) -> String {
    let budget = super::transport::INFER_N_PREDICT;
    match schema {
        GenerativeSchema::Constrained(_) => format!(
            "infer output truncated at the {budget}-token budget (finish_reason=length): the \
             structured JSON was cut off before completing — shorten the document, narrow the \
             schema, or reduce the number of fields"
        ),
        GenerativeSchema::Text => format!(
            "infer(..., VARCHAR) output truncated at the {budget}-token budget \
             (finish_reason=length): free-form generation is bounded only by this budget — ask for \
             a shorter answer (e.g. 'in one sentence'), or use a STRUCT<...> schema to bound the \
             shape of what you want back"
        ),
    }
}

/// Assemble the `infer` envelope from per-row outcomes, `output` typed by `mode`. `Ok(parsed)` with
/// content → the decoded value (null `error`); `Ok(parsed)` with no content → a null-input row (null
/// output, null error); `Err(msg)` OR a decode/conformance failure → null output + the `error` string
/// (per-row isolation — a bad row is a null slot + a populated error, never a null envelope row).
/// Constrained rows decode the scorer's confidence JSON against a recursively derived twin type.
/// Confidence failures leave a valid output intact, set `confidence` null, and populate `error` as
/// a partial-success diagnostic. The four usage/timing fields come from the response.
///
/// Free-form rows ([`GenerativeSchema::Text`]) skip decoding entirely: the content IS the value, so the
/// only per-row failure left is a transport error or a truncation.
///
/// Fallible only on a genuine Arrow structural error (an impossible concat) — the expected per-row
/// failures live in the envelope, never propagate.
#[cfg(test)]
fn build_infer_envelope(
    rows: &[InferRow],
    schema: &GenerativeSchema,
    model: Option<&str>,
    model_hash: Option<&str>,
) -> DFResult<StructArray> {
    build_infer_envelope_with_decoded_confidence(rows, schema, model, model_hash, None)
}

/// Build an infer envelope while reusing confidence arrays decoded for fresh-row cache admission.
/// A `None` slot belongs to a cache hit or an unscored/invalid fresh row and follows the ordinary
/// decode/state path below.
pub(crate) fn build_infer_envelope_with_decoded_confidence(
    rows: &[InferRow],
    schema: &GenerativeSchema,
    model: Option<&str>,
    model_hash: Option<&str>,
    decoded_confidence: Option<&[Option<ArrayRef>]>,
) -> DFResult<StructArray> {
    let n = rows.len();
    let output_type = schema.output_type();
    // The one-field schema `decode_infer_row` wraps each root type into. Built once per batch.
    let wrapper: SchemaRef = Arc::new(Schema::new(vec![Field::new(
        OUTPUT_FIELD,
        output_type.clone(),
        true,
    )]));
    // Reuse one decoder per batch: flush clears its tape, avoiding a recursive
    // field-decoder rebuild for every cached row.
    let open = format!("{{\"{OUTPUT_FIELD}\":");
    let mut decoder = build_wrapper_decoder(&wrapper)?;

    // One 1-row array per input row — a decoded value or a null slot — concatenated at the end so
    // the validity bitmap falls out of `concat` (no manual masking of nested children).
    let mut per_row: Vec<ArrayRef> = Vec::with_capacity(n);
    let mut errors = StringBuilder::new();
    for r in rows {
        match r {
            Err(e) => {
                per_row.push(new_null_array(&output_type, 1));
                errors.append_value(e);
            }
            Ok(p) => match &p.output_json {
                None => {
                    per_row.push(new_null_array(&output_type, 1));
                    errors.append_null();
                }
                Some(content) => {
                    // Try constrained JSON decoding before interpreting truncation: a generation ending
                    // exactly at the budget may still be complete. On decode failure, length termination
                    // gets the actionable budget error. Free-form has no parse failure to reveal an
                    // incomplete answer, so check truncation first on that arm.
                    let decoded = match schema {
                        GenerativeSchema::Text if p.truncated => Err(truncated_message(schema)),
                        GenerativeSchema::Text => {
                            Ok(Arc::new(StringArray::from(vec![content.as_str()])) as ArrayRef)
                        }
                        GenerativeSchema::Constrained(_) => {
                            let prepared: Result<Cow<'_, str>, String> =
                                match p.output_validation.as_ref() {
                                    Some(Ok(())) => Ok(Cow::Borrowed(content.as_str())),
                                    Some(Err(error)) => Err(error.clone()),
                                    // Direct builder callers (principally focused unit tests) may
                                    // not have crossed cache admission. The production call path
                                    // prepares each row once and reuses that result here.
                                    None => schema.normalize_output_json(content).map(Cow::Owned),
                                };
                            match prepared {
                                Err(error) => Err(if p.truncated {
                                    truncated_message(schema)
                                } else {
                                    error
                                }),
                                Ok(content) => {
                                    match decode_infer_row(&mut decoder, &open, &content) {
                                        Ok(value) => Ok(value),
                                        Err(error) => {
                                            // A failed decode can leave partial tape state, so only this
                                            // path spends the decoder and rebuilds its recursive field tree.
                                            decoder = build_wrapper_decoder(&wrapper)?;
                                            Err(if p.truncated {
                                                truncated_message(schema)
                                            } else {
                                                error
                                            })
                                        }
                                    }
                                }
                            }
                        }
                    };
                    match decoded {
                        Ok(arr) => {
                            if arr.data_type() != &output_type {
                                return Err(exec_datafusion_err!(
                                    "infer decoder invariant failed: planned output type \
                                     {output_type:?}, built array type {:?}",
                                    arr.data_type()
                                ));
                            }
                            per_row.push(arr);
                            errors.append_null();
                        }
                        Err(msg) => {
                            per_row.push(new_null_array(&output_type, 1));
                            errors.append_value(msg);
                        }
                    }
                }
            },
        }
    }

    let output: ArrayRef = if per_row.is_empty() {
        new_empty_array(&output_type)
    } else {
        let refs: Vec<&dyn Array> = per_row.iter().map(|a| a.as_ref()).collect();
        concat(&refs).map_err(|e| exec_datafusion_err!("infer output concat failed: {e}"))?
    };

    let output_errors = errors.finish();

    // Free-form inference never requests field confidence. Build its two columns directly instead
    // of allocating and concatenating one null array per row. Constrained inference decodes the
    // confidence twin only where OUTPUT decoded successfully. This ordering is the failure-isolation
    // contract: malformed model JSON remains an output error, while missing or misaligned logprobs
    // never erase a valid output.
    let confidence_type = confidence_type(&output_type);
    let (confidence, merged_errors): (ArrayRef, StringArray) = if !schema
        .confidence_mode()
        .required()
    {
        (new_null_array(&confidence_type, n), output_errors)
    } else {
        let confidence_wrapper: SchemaRef = Arc::new(Schema::new(vec![Field::new(
            OUTPUT_FIELD,
            confidence_type.clone(),
            true,
        )]));
        let mut confidence_decoder = build_wrapper_decoder(&confidence_wrapper)?;
        let mut confidence_rows: Vec<ArrayRef> = Vec::with_capacity(n);
        let mut merged_errors = StringBuilder::new();
        for (idx, row) in rows.iter().enumerate() {
            if output_errors.is_valid(idx) {
                confidence_rows.push(new_null_array(&confidence_type, 1));
                merged_errors.append_value(output_errors.value(idx));
                continue;
            }
            if output.is_null(idx) {
                confidence_rows.push(new_null_array(&confidence_type, 1));
                merged_errors.append_null();
                continue;
            }
            let Ok(parsed) = row else {
                confidence_rows.push(new_null_array(&confidence_type, 1));
                merged_errors.append_null();
                continue;
            };
            match &parsed.confidence {
                InferConfidence::Scored { json, .. } => {
                    let decoded = decoded_confidence
                        .and_then(|values| values.get(idx))
                        .and_then(Option::as_ref)
                        .cloned()
                        .map(Ok)
                        .unwrap_or_else(|| decode_infer_row(&mut confidence_decoder, &open, json));
                    match decoded {
                        Ok(value) => {
                            confidence_rows.push(value);
                            merged_errors.append_null();
                        }
                        Err(error) => {
                            // As with output decoding, a failed row can leave partial state.
                            confidence_decoder = build_wrapper_decoder(&confidence_wrapper)?;
                            confidence_rows.push(new_null_array(&confidence_type, 1));
                            merged_errors.append_value(format!(
                                "{CONFIDENCE_UNAVAILABLE_PREFIX}field confidence did not conform: {error}"
                            ));
                        }
                    }
                }
                InferConfidence::Failed { error, .. } => {
                    confidence_rows.push(new_null_array(&confidence_type, 1));
                    merged_errors.append_value(public_confidence_error(error).as_ref());
                }
                InferConfidence::NotRequested => {
                    confidence_rows.push(new_null_array(&confidence_type, 1));
                    merged_errors.append_null();
                }
            }
        }
        let confidence = if confidence_rows.is_empty() {
            new_empty_array(&confidence_type)
        } else {
            let refs: Vec<&dyn Array> = confidence_rows.iter().map(|a| a.as_ref()).collect();
            concat(&refs)
                .map_err(|e| exec_datafusion_err!("infer confidence concat failed: {e}"))?
        };
        (confidence, merged_errors.finish())
    };

    let input_tokens = Int64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.prompt_n)),
    );
    let input_ms = Float64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.prompt_ms)),
    );
    let output_tokens = Int64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.predicted_n)),
    );
    let output_ms = Float64Array::from_iter(
        rows.iter()
            .map(|r| r.as_ref().ok().and_then(|p| p.predicted_ms)),
    );
    Ok(EnvelopeColumns {
        output,
        confidence,
        error: Arc::new(merged_errors),
        input_tokens: Arc::new(input_tokens),
        input_ms: Arc::new(input_ms),
        output_tokens: Arc::new(output_tokens),
        output_ms: Arc::new(output_ms),
        probabilities: None,
    }
    .into_struct_array(model, model_hash))
}

/// Validate fresh scored confidence before cache admission. The bridge returning JSON only proves
/// that it serialized; the cache contract also requires that JSON to conform to the recursively
/// derived Arrow twin. Convert a shape failure into the same confidence-only state the envelope
/// exposes, so it remains visible on this response but cannot poison the persistent key.
pub(crate) fn validate_infer_confidence(
    rows: &mut [InferRow],
    schema: &GenerativeSchema,
) -> DFResult<Vec<Option<ArrayRef>>> {
    if !schema.confidence_mode().required() {
        for parsed in rows.iter_mut().filter_map(|row| row.as_mut().ok()) {
            parsed.confidence = InferConfidence::NotRequested;
        }
        return Ok(vec![None; rows.len()]);
    }

    let confidence_type = confidence_type(&schema.output_type());
    let wrapper: SchemaRef = Arc::new(Schema::new(vec![Field::new(
        OUTPUT_FIELD,
        confidence_type,
        true,
    )]));
    let open = format!("{{\"{OUTPUT_FIELD}\":");
    let mut decoder = build_wrapper_decoder(&wrapper)?;

    let mut decoded = Vec::with_capacity(rows.len());
    for row in rows {
        let Ok(parsed) = row else {
            decoded.push(None);
            continue;
        };
        let (value, failure) = match &parsed.confidence {
            InferConfidence::Scored { json, method } => {
                match decode_infer_row(&mut decoder, &open, json) {
                    Ok(value) => (Some(value), None),
                    Err(error) => {
                        // A failed row can leave partial decoder state; the next row starts clean.
                        decoder = build_wrapper_decoder(&wrapper)?;
                        (
                            None,
                            Some((
                                format!("field confidence did not conform: {error}"),
                                method.clone(),
                            )),
                        )
                    }
                }
            }
            _ => (None, None),
        };
        if let Some((error, method)) = failure {
            parsed.confidence = InferConfidence::Failed {
                error,
                method: Some(method),
            };
        }
        decoded.push(value);
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::super::parse::{BooleanParsed, InferConfidence, InferParsed};
    use super::*;
    use datafusion::arrow::array::{Array, Int32Array};

    fn parsed(answer: Option<bool>, confidence: Option<f64>) -> BooleanParsed {
        BooleanParsed {
            answer,
            confidence: confidence
                .map(BooleanConfidence::scored)
                .unwrap_or_default(),
            raw_token: answer.map(|a| if a { "true".into() } else { "false".into() }),
            prompt_n: Some(42),
            prompt_ms: Some(1.5),
            predicted_n: Some(1),
            predicted_ms: Some(0.5),
            probabilities: None,
        }
    }

    #[test]
    fn envelope_has_ten_fields_in_lockstep_order() {
        let env =
            build_boolean_envelope(&[Ok(parsed(Some(true), Some(0.9)))], Some("m"), Some("h"));
        let fields = boolean_envelope_fields();
        assert_eq!(fields.len(), 10);
        let names: Vec<_> = fields.iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            [
                "output",
                "confidence",
                "error",
                "input_tokens",
                "input_ms",
                "output_tokens",
                "output_ms",
                "model",
                "model_id",
                "probabilities"
            ]
        );
        assert_eq!(env.len(), 1);
        assert_eq!(env.null_count(), 0); // the struct itself never has a null row
        assert!(env.column(8).is_null(0)); // malformed provenance cannot become a model_id
        assert!(env.column(9).is_null(0)); // a generative Boolean model has no label probabilities
        assert_eq!(
            env.column(9).data_type(),
            &probabilities_type(&DataType::Boolean)
        );
    }

    #[test]
    fn a_classifier_row_carries_all_three_label_probabilities() {
        let mut unknown = parsed(None, Some(0.6));
        unknown.probabilities = Some([0.25, 0.125, 0.625]);
        let env = build_boolean_envelope(
            &[Ok(unknown), Err(RowError("rejected".into()))],
            Some("bitsy"),
            None,
        );
        assert!(env.column(0).is_null(0), "unknown is SQL NULL");
        let probabilities = env
            .column(9)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert!(probabilities.is_valid(0) && probabilities.is_null(1));
        let values: Vec<_> = ["true", "false", "unknown"]
            .iter()
            .map(|label| {
                let column = probabilities.column_by_name(label).unwrap();
                column
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .unwrap()
                    .value(0)
            })
            .collect();
        assert_eq!(values, [0.25, 0.125, 0.625]);
        // The declared type (UDF return field) and the built column agree exactly.
        assert_eq!(
            probabilities.data_type(),
            &probabilities_type(&DataType::Boolean)
        );
        let embed = build_embed_envelope(&[Ok(None)], 2, None, None);
        assert_eq!(embed.column(9).data_type(), &DataType::Null);
    }

    #[test]
    fn the_envelope_keeps_arrows_row_format_for_grouping_and_distinct() {
        use datafusion::arrow::row::{RowConverter, SortField};
        let mut row = parsed(Some(true), Some(0.9));
        row.probabilities = Some([0.9, 0.05, 0.05]);
        let env = build_boolean_envelope(&[Ok(row)], Some("m"), None);
        let converter = RowConverter::new(vec![SortField::new(env.data_type().clone())]);
        assert!(converter.is_ok(), "GROUP BY / DISTINCT need the row format");
        let embed = build_embed_envelope(&[Ok(None)], 2, None, None);
        assert!(RowConverter::new(vec![SortField::new(embed.data_type().clone())]).is_ok());
    }

    #[test]
    fn ok_row_carries_output_no_error_err_row_inverts() {
        let env = build_boolean_envelope(
            &[
                Ok(parsed(Some(true), Some(0.8))),
                Err(RowError("boom".to_string())),
            ],
            Some("boolean"),
            Some("hash123"),
        );
        let output = env
            .column(0)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        let error = env
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let model = env
            .column(7)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        assert!(output.value(0));
        assert!(error.is_null(0));
        assert!(output.is_null(1));
        assert_eq!(error.value(1), "boom");
        assert_eq!(model.value(0), "boolean");
        assert_eq!(model.value(1), "boolean");
    }

    #[test]
    fn boolean_envelope_carries_confidence_and_timings() {
        // `parsed` sets confidence 0.9 + timings (prompt_n=42, prompt_ms=1.5, predicted_n=1,
        // predicted_ms=0.5); they must land in the right (typed) columns. confidence is Float32.
        let env = build_boolean_envelope(
            &[Ok(parsed(Some(true), Some(0.9)))],
            Some("m"),
            Some("B765B28E045C8D5C9B94C38D857E362865CDB23390D6508EF1B109AA75B5C864"),
        );
        let conf = env
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert!((conf.value(0) - 0.9_f32).abs() < 1e-6);
        let input_tokens = env.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(input_tokens.value(0), 42);
        let input_ms = env
            .column(4)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!((input_ms.value(0) - 1.5).abs() < 1e-12);
        let output_tokens = env.column(5).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(output_tokens.value(0), 1);
        let model_id = env
            .column(8)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(model_id.value(0), "b765b28e045c");
    }

    #[test]
    fn boolean_confidence_failure_preserves_output_and_reports_diagnostic() {
        let mut row = parsed(Some(true), None);
        row.confidence = BooleanConfidence::failed("provider omitted logprobs");
        let env = build_boolean_envelope(&[Ok(row)], Some("m"), Some("h"));

        let output = env
            .column(0)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        let confidence = env
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        let error = env
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        assert!(output.value(0));
        assert!(confidence.is_null(0));
        assert_eq!(
            error.value(0),
            "confidence unavailable: provider omitted logprobs"
        );
    }

    #[test]
    fn canonical_wire_confidence_error_is_not_double_prefixed() {
        let mut row = parsed(Some(true), None);
        row.confidence = BooleanConfidence::from_wire(
            None,
            Some(
                "confidence unavailable: response omitted a numeric emitted-token logprob"
                    .to_string(),
            ),
            Some("emitted_token_probability".to_string()),
        );
        let env = build_boolean_envelope(&[Ok(row)], Some("m"), None);
        let error = env
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        assert_eq!(
            error.value(0),
            "confidence unavailable: response omitted a numeric emitted-token logprob"
        );
    }

    #[test]
    fn not_requested_confidence_is_not_a_public_error() {
        let boolean =
            build_boolean_envelope(&[Ok(parsed(Some(true), None))], Some("boolean"), None);
        assert!(boolean.column(1).is_null(0));
        assert!(boolean.column(2).is_null(0));

        let schema = crate::ai::schema::parse_infer_schema("INT")
            .expect("spec parses")
            .generative()
            .expect("INT is generative");
        let structured = build_infer_envelope(
            &[Ok(InferParsed {
                output_json: Some("1".to_string()),
                ..InferParsed::null()
            })],
            &schema,
            Some("structured"),
            None,
        )
        .unwrap();
        assert!(structured.column(0).is_valid(0));
        assert!(structured.column(1).is_null(0));
        assert!(structured.column(2).is_null(0));
    }

    #[test]
    fn embed_envelope_layout_output_validity_and_errors() {
        let dim = 3;
        let rows: Vec<EmbedRow> = vec![
            Ok(Some(crate::ai::transport::EmbedParsed {
                vector: vec![1.0, 2.0, 3.0],
                processed_tokens: None,
            })),
            Err(RowError("boom".to_string())),
            Ok(None),
            Ok(Some(crate::ai::transport::EmbedParsed {
                vector: vec![1.0, 2.0],
                processed_tokens: None,
            })),
        ];
        let env = build_embed_envelope(&rows, dim, Some("emb"), Some("h"));

        assert_eq!(env.column(0).data_type(), &embed_output_type(dim));
        let output = env
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert!(output.is_valid(0));
        assert!(output.is_null(1));
        assert!(output.is_null(2));
        assert!(output.is_null(3));

        let error = env
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(error.is_null(0));
        assert_eq!(error.value(1), "boom");
        assert!(error.is_null(2)); // null-input row → null error, not a failure
        assert!(error.value(3).contains("dimension mismatch"));

        // embed has no confidence/timings — those columns are entirely null.
        let conf = env
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(conf.null_count(), 4);
        let model = env
            .column(7)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(model.value(0), "emb");
    }

    #[test]
    fn infer_envelope_decodes_json_and_isolates_failures() {
        let ok = |json: &str| {
            Ok(InferParsed {
                output_json: Some(json.to_string()),
                output_validation: None,
                confidence: InferConfidence::Scored {
                    json: r#"{"sentiment":0.8,"score":0.7}"#.to_string(),
                    method: "field-confidence:geometric-mean:v1".to_string(),
                },
                truncated: false,
                prompt_n: Some(10),
                prompt_ms: Some(1.5),
                predicted_n: Some(5),
                predicted_ms: Some(2.0),
            })
        };
        let rows: Vec<InferRow> = vec![
            ok(r#"{"sentiment":"positive","score":3}"#),
            Ok(InferParsed {
                // A confidence failure MUST preserve this valid output.
                output_json: Some(r#"{"sentiment":"negative","score":1}"#.to_string()),
                confidence: InferConfidence::Failed {
                    error: "field confidence: tokens missing".to_string(),
                    method: Some("field-confidence:geometric-mean:v1".to_string()),
                },
                ..InferParsed::null()
            }),
            Err(RowError("boom".to_string())),
            Ok(InferParsed::null()),
            Ok(InferParsed {
                output_json: Some("{not json".to_string()),
                ..InferParsed::null()
            }),
            Ok(InferParsed {
                // Incomplete JSON with length termination must report the targeted budget error.
                output_json: Some(r#"{"sentiment":"positi"#.to_string()),
                truncated: true,
                ..InferParsed::null()
            }),
        ];
        let schema = crate::ai::schema::parse_infer_schema("STRUCT<sentiment VARCHAR, score INT>")
            .expect("spec parses")
            .generative()
            .expect("a struct schema is generative");
        let env = build_infer_envelope(&rows, &schema, Some("infer-model"), Some("h")).unwrap();
        assert_eq!(env.len(), 6);

        assert_eq!(env.column(0).data_type(), &schema.output_type());
        let output = env
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert!(output.is_valid(0));
        assert!(output.is_valid(1));
        assert!(output.is_null(2));
        assert!(output.is_null(3));
        assert!(output.is_null(4));
        assert!(output.is_null(5));
        let sentiment = output
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let score = output
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(sentiment.value(0), "positive");
        assert_eq!(score.value(0), 3);

        // error column: null for full success/null input, set for partial confidence failure and
        // output/transport failures.
        let error = env
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(error.is_null(0));
        assert_eq!(
            error.value(1),
            "confidence unavailable: field confidence: tokens missing"
        );
        assert_eq!(error.value(2), "boom");
        assert!(error.is_null(3));
        assert!(error.value(4).to_lowercase().contains("json"));
        // truncated row: the TARGETED budget message, not the generic decoder error.
        assert!(error.value(5).contains("truncated"));
        assert!(error.value(5).contains("finish_reason=length"));

        // Confidence mirrors the output struct. Row 1 proves confidence failure is isolated.
        let conf = env
            .column(1)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert!(conf.is_valid(0));
        assert!(conf.is_null(1));
        let sentiment_conf = conf
            .column(0)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert!((sentiment_conf.value(0) - 0.8).abs() < 1e-6);
        let input_tokens = env.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(input_tokens.value(0), 10);
        let model = env
            .column(7)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(model.value(0), "infer-model");
    }

    #[test]
    fn fixed_array_and_integer_violations_are_row_local_envelope_errors() {
        let schema = crate::ai::schema::parse_infer_schema("INT[2]")
            .expect("spec parses")
            .generative()
            .expect("fixed array is generative");
        let row = |json: &str| {
            Ok(InferParsed {
                output_json: Some(json.to_string()),
                ..InferParsed::null()
            })
        };
        let env = build_infer_envelope(
            &[row("[1, 2]"), row("[1]"), row("[2147483648, 0]")],
            &schema,
            None,
            None,
        )
        .unwrap();

        assert_eq!(env.column(0).data_type(), &schema.output_type());
        assert!(env.column(0).is_valid(0));
        assert!(env.column(0).is_null(1));
        assert!(env.column(0).is_null(2));
        let errors = env
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(errors.value(1).contains("exactly 2"));
        assert!(errors.value(2).contains("INT"));
    }

    #[test]
    fn json_schema_integer_spellings_normalize_before_arrow_decode() {
        let schema = crate::ai::schema::parse_infer_schema("INT")
            .expect("spec parses")
            .generative()
            .expect("INT is generative");
        let rows = ["-0", "1.0", "1e2"].map(|json| {
            Ok(InferParsed {
                output_json: Some(json.to_string()),
                ..InferParsed::null()
            })
        });
        let env = build_infer_envelope(&rows, &schema, None, None).unwrap();
        let output = env.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(output.values(), &[0, 1, 100]);
        let error = env
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(error.null_count(), 3);
    }

    #[test]
    fn fresh_confidence_decode_is_reused_after_cache_admission() {
        let schema = crate::ai::schema::parse_infer_schema("STRUCT<label VARCHAR>")
            .expect("spec parses")
            .generative()
            .expect("a struct schema is generative");
        let mut rows = vec![Ok(InferParsed {
            output_json: Some(r#"{"label":"x"}"#.to_string()),
            confidence: InferConfidence::Scored {
                json: r#"{"label":0.5}"#.to_string(),
                method: "field-confidence:test:v1".to_string(),
            },
            ..InferParsed::null()
        })];
        let decoded = validate_infer_confidence(&mut rows, &schema).unwrap();

        // Make a second decode impossible. A successful envelope proves that the array handed
        // forward by cache admission, rather than the JSON, supplied the confidence column.
        if let Ok(parsed) = &mut rows[0] {
            parsed.confidence = InferConfidence::Scored {
                json: "not json".to_string(),
                method: "field-confidence:test:v1".to_string(),
            };
        }
        let env = build_infer_envelope_with_decoded_confidence(
            &rows,
            &schema,
            None,
            None,
            Some(&decoded),
        )
        .unwrap();
        let confidence = env
            .column(1)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let label = confidence
            .column(0)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(label.value(0), 0.5);
        assert!(env.column(2).is_null(0));
    }
}
