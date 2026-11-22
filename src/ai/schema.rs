//! Compile an `infer()` output contract from sqlparser's [`SqlDataType`] AST into
//! its Arrow type and constrained-decoding JSON Schema. Syntax follows DataFusion;
//! this module defines the supported inference subset and retains constraints such
//! as `ENUM` variants.

use std::str::FromStr;
use std::sync::{Arc, LazyLock};

#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

use bigdecimal::BigDecimal;
use datafusion::arrow::datatypes::{DataType, Field, Fields};
use datafusion::sql::planner::IdentNormalizer;
use datafusion::sql::sqlparser::ast::{
    ArrayElemTypeDef, DataType as SqlDataType, EnumMember, ExactNumberInfo, StructBracketKind,
};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser;
use datafusion::sql::sqlparser::tokenizer::{Token, TokenWithSpan, Tokenizer};
use quick_cache::sync::{Cache, DefaultLifecycle};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};

use super::transport::InferConstraint;
use crate::sql_types::{format_fixed_size_array, format_sql_identifier_lossless};
use serde_json::value::RawValue;
use serde_json::{json, Map, Value};

/// The parsed type tree — the shape both the Arrow type and the JSON Schema are derived from. Enum
/// keeps its variant strings (dropped by the Arrow `Utf8` mapping, needed by the JSON Schema `enum`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum SchemaType {
    Text,
    Int32,
    Int64,
    Float32,
    Float64,
    Bool,
    Enum(Vec<String>),
    List(Box<SchemaType>),
    FixedSizeList(Box<SchemaType>, i32),
    Struct(Vec<(String, SchemaType)>),
}

impl SchemaType {
    /// Heap retained by the inference-only logical tree, excluding the inline root node itself.
    /// Used by the bounded plan cache so large structs/enums are charged instead of hidden in the
    /// cache's fixed allowance.
    fn estimated_heap_bytes(&self) -> usize {
        match self {
            Self::Text | Self::Int32 | Self::Int64 | Self::Float32 | Self::Float64 | Self::Bool => {
                0
            }
            Self::Enum(values) => {
                values.capacity() * std::mem::size_of::<String>()
                    + values.iter().map(String::capacity).sum::<usize>()
            }
            Self::List(inner) | Self::FixedSizeList(inner, _) => {
                std::mem::size_of::<SchemaType>() + inner.estimated_heap_bytes()
            }
            Self::Struct(fields) => {
                fields.capacity() * std::mem::size_of::<(String, SchemaType)>()
                    + fields
                        .iter()
                        .map(|(name, field)| name.capacity() + field.estimated_heap_bytes())
                        .sum::<usize>()
            }
        }
    }
}

/// The indivisible artifact produced by compiling a constrained output type. Arrow output type,
/// provider-neutral contract, local llama.cpp adaptation, prompt rendering, and cache discriminator
/// travel together so no consumer can mix pieces compiled from different schemas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledConstraint {
    output_type: DataType,
    validation_type: Arc<SchemaType>,
    canonical_json_schema: Arc<Value>,
    llama_cpp_json_schema: Arc<Value>,
    prompt_instruction: Arc<str>,
    schema_hash: [u8; 32],
}

/// Max infer-schema nesting depth (stack-safety bound for AST interpretation and validation).
const MAX_SCHEMA_DEPTH: usize = 32;

/// Maximum fixed physical layout per output value. Arrow materializes every child slot of a
/// `FixedSizeList` even when its parent row is null, and infer mirrors that layout for confidence.
/// Bounding the recursively expanded value prevents a schema constant from turning a few error or
/// null rows into an unbounded allocation. Variable lists remain bounded by actual model output.
const MAX_INFER_OUTPUT_SLOTS_PER_VALUE: u64 = 4_096;

/// Bare scalar spellings that are safe for the dialect's AST-only third-argument lowering. The
/// parser remains the semantic authority; a dialect test feeds every entry through it so this
/// transport list cannot silently drift from the supported inference subset.
pub(crate) const INFER_SCALAR_TYPE_KEYWORDS: &[&str] = &[
    "text", "string", "varchar", "int", "integer", "bigint", "float", "double", "real", "bool",
    "boolean",
];

/// Canonical user-facing summary for a required `infer()` output-contract argument. Keep this
/// beside the parser vocabulary so planning errors and unsupported-type diagnostics cannot drift.
pub(crate) const INFER_SCHEMA_EXPECTED: &str =
    "a type: BOOLEAN, VARCHAR, ENUM('a','b'), INT, BIGINT, FLOAT, DOUBLE, ARRAY<T>, \
     T[], T[N], or STRUCT<field T, ...>";

/// A normalized `infer()` output schema — the declared type, normalized into the THREE execution
/// shapes it can take. Keeping this typed prevents routing, return-type resolution, and execution
/// from interpreting the schema independently.
///
/// The variants partition the supported SQL-type subset by output semantics, not spelling: root `BOOL` is a
/// Boolean output whose production route depends on modality, a bare `TEXT` is free-form generation
/// with no grammar at all, and everything else is constrained decoding against a JSON Schema. That is why
/// `Text` is separate from `Constrained` even though `STRUCT<s VARCHAR>` also yields a `Utf8` leaf —
/// the leaf rides a grammar, the root does not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InferSchema {
    /// `BOOL` / `BOOLEAN` at the root — the specialized single-token classifier for text, or a
    /// constrained root Boolean on the general vision model for images.
    Boolean,
    /// `TEXT` / `STRING` / `VARCHAR` at the root — free-form generation, NO `response_format` and
    /// no grammar. The output is the model's raw content, taken verbatim as `Utf8`.
    ///
    /// A root `{"type":"string"}` grammar was the alternative and was rejected on measurement: it
    /// forces the model to emit a JSON-ESCAPED string (quote-wrapped, `\n` for every newline), which
    /// spends the token budget on escaping and cannot hold raw multi-paragraph prose.
    Text,
    /// Other supported root types use constrained JSON decoding and token-aligned confidence.
    Constrained(CompiledConstraint),
}

/// Approximate resident-byte budget for cross-plan reuse of compiled schemas. A finalized plan owns
/// its schema directly on its specialized UDF, so eviction can never affect execution.
const INFER_SCHEMA_CACHE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone)]
struct InferSchemaWeigher;

impl Weighter<String, Arc<InferSchema>> for InferSchemaWeigher {
    fn weight(&self, spec: &String, schema: &Arc<InferSchema>) -> u64 {
        // `prompt_instruction` approximates both itself and the parsed serde_json tree. Add the source
        // spec and a small fixed allowance for the Arrow type / enum allocation structure. The
        // contract is a conservative bound, not byte-perfect allocator accounting.
        let (rendered, logical_tree, arrow_type) = match schema.as_ref() {
            InferSchema::Constrained(schema) => (
                schema.prompt_instruction.len(),
                schema.validation_type.estimated_heap_bytes(),
                schema.output_type.size(),
            ),
            InferSchema::Boolean | InferSchema::Text => (0, 0, 0),
        };
        (spec.len() as u64)
            // Canonical pretty text + canonical serde tree + the provider-adapted serde tree.
            .saturating_add((rendered as u64).saturating_mul(3))
            .saturating_add(logical_tree as u64)
            .saturating_add(arrow_type as u64)
            .saturating_add(256)
            .max(1)
    }
}

/// Session-scoped, bounded plan-time compiler cache for `infer` schemas.
///
/// A schema argument is a required query constant, so its parsed type tree, Arrow output type, JSON
/// Schema, prompt rendering and cache-key hash are constants too. [`Self::plan`] is the ONLY method
/// that may compile them. Its quick-cache is bounded and single-flight. Logical planning clones the
/// returned `Arc` into a call-specific UDF, making the finalized plan—not this cache—the execution
/// owner. Cache eviction therefore only affects reuse while planning future calls.
pub(crate) struct InferSchemaRegistry {
    cache: Cache<String, Arc<InferSchema>, InferSchemaWeigher>,
    #[cfg(test)]
    compilations: AtomicU64,
}

impl std::fmt::Debug for InferSchemaRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InferSchemaRegistry")
            .field("cache_byte_budget", &self.cache.capacity())
            .finish_non_exhaustive()
    }
}

impl Default for InferSchemaRegistry {
    fn default() -> Self {
        Self::with_byte_capacity(INFER_SCHEMA_CACHE_BYTES)
    }
}

impl InferSchemaRegistry {
    pub(crate) fn with_byte_capacity(byte_capacity: usize) -> Self {
        let options = OptionsBuilder::new()
            .estimated_items_capacity(256)
            .weight_capacity(byte_capacity as u64)
            .hot_allocation(1.0)
            .shards(1)
            .build()
            .expect("valid infer schema cache options");
        Self {
            cache: Cache::with_options(
                options,
                InferSchemaWeigher,
                DefaultHashBuilder::default(),
                DefaultLifecycle::default(),
            ),
            #[cfg(test)]
            compilations: AtomicU64::new(0),
        }
    }

    /// Compile `spec` once per cache residency window. quick-cache supplies per-key single-flight
    /// without an outer write lock; the caller that constructs a specialized logical UDF becomes the
    /// strong owner for the whole physical-plan lifetime.
    pub(crate) fn plan(&self, spec: &str) -> Result<Arc<InferSchema>, String> {
        self.cache.get_or_insert_with(spec, || {
            let schema = Arc::new(parse_infer_schema(spec)?);
            #[cfg(test)]
            self.compilations.fetch_add(1, Ordering::Relaxed);
            Ok(schema)
        })
    }

    #[cfg(test)]
    pub(crate) fn compilations(&self) -> u64 {
        self.compilations.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn clear(&self) {
        self.cache.clear();
    }
}

/// Free-form output's fixed cache discriminant.
///
/// Free-form and constrained calls share the model identity, question and document; the decoding
/// mode must reach the key. Constrained calls hash both the schema and rendered instruction;
/// free-form calls use this fixed domain tag. `LazyLock` because BLAKE3 is not a const fn.
static TEXT_SCHEMA_HASH: LazyLock<[u8; 32]> =
    LazyLock::new(|| *blake3::hash(b"chowder.infer.text").as_bytes());

/// The schema artifact the GENERAL model serves. A root Boolean normally rides the specialized
/// classifier for text, but image input routes that same declared output through this type with a
/// root `{"type":"boolean"}` grammar because the specialist has no vision projector.
///
/// A separate type because `AiCall::Infer`, `InvokeKind::Infer` and the envelope builder can only
/// ever see these two. Carrying [`InferSchema`] there instead would make every consumer repeat the
/// planner's route decision; this type carries only the transport-ready artifact selected by that
/// plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GenerativeSchema {
    /// Free-form generation — no `response_format`, output taken verbatim as `Utf8`.
    Text,
    /// Constrained decoding against a JSON Schema, decoded into `output_type`.
    Constrained(CompiledConstraint),
}

/// Root Boolean is constrained only for an image. Keep the dominant text-Boolean parse lightweight
/// and compile this fixed grammar lazily on the first vision call; later calls clone only its Arcs.
static BOOLEAN_CONSTRAINT: LazyLock<CompiledConstraint> = LazyLock::new(|| {
    compile_constraint(&SchemaType::Bool)
        .expect("the fixed root-Boolean schema must always compile")
});

impl GenerativeSchema {
    /// The envelope's `output` type.
    pub(crate) fn output_type(&self) -> DataType {
        match self {
            Self::Text => DataType::Utf8,
            Self::Constrained(schema) => schema.output_type.clone(),
        }
    }

    /// The grammar to impose, or `None` for free-form — the decoding mode as the transport sees it.
    pub(crate) fn constraint(&self) -> Option<InferConstraint<'_>> {
        match self {
            Self::Text => None,
            Self::Constrained(schema) => Some(InferConstraint {
                canonical_json_schema: &schema.canonical_json_schema,
                llama_cpp_json_schema: &schema.llama_cpp_json_schema,
                prompt_instruction: &schema.prompt_instruction,
            }),
        }
    }

    /// The results-cache discriminant — see [`TEXT_SCHEMA_HASH`].
    pub(crate) fn schema_hash(&self) -> &[u8; 32] {
        match self {
            Self::Text => &TEXT_SCHEMA_HASH,
            Self::Constrained(schema) => &schema.schema_hash,
        }
    }

    /// Validate constrained model JSON against the semantic contract before Arrow decoding. The
    /// model-side grammar is an optimization, not the trust boundary: integer ranges and fixed
    /// array widths are enforced here even if a backend ignores JSON Schema bounds.
    pub(crate) fn normalize_output_json(&self, raw: &str) -> Result<String, String> {
        let Self::Constrained(schema) = self else {
            return Ok(raw.to_owned());
        };
        let raw_value: Box<RawValue> = serde_json::from_str(raw)
            .map_err(|e| format!("infer output is not valid JSON: {e}"))?;
        let value = validate_value(raw_value.get(), &schema.validation_type, &mut Vec::new())?;
        serde_json::to_string(&value)
            .map_err(|e| format!("infer output JSON could not be normalized: {e}"))
    }

    #[cfg(test)]
    pub(crate) fn validate_output_json(&self, raw: &str) -> Result<(), String> {
        self.normalize_output_json(raw).map(|_| ())
    }
}

enum ValidationPathSegment<'a> {
    Field(&'a str),
    Index(usize),
}

fn validation_path(path: &[ValidationPathSegment<'_>]) -> String {
    use std::fmt::Write;

    let mut rendered = "$".to_string();
    for segment in path {
        match segment {
            ValidationPathSegment::Field(name) => {
                rendered.push('.');
                rendered.push_str(name);
            }
            ValidationPathSegment::Index(index) => {
                let _ = write!(rendered, "[{index}]");
            }
        }
    }
    rendered
}

fn mismatch_error(path: &[ValidationPathSegment<'_>], expected: &str) -> String {
    format!(
        "infer output did not conform to the schema at {}: expected {expected}",
        validation_path(path)
    )
}

fn type_mismatch<T>(path: &[ValidationPathSegment<'_>], expected: &str) -> Result<T, String> {
    Err(mismatch_error(path, expected))
}

fn validate_integer(
    raw: &str,
    minimum: i64,
    maximum: i64,
    path: &[ValidationPathSegment<'_>],
    expected: &str,
) -> Result<Value, String> {
    // RawValue preserves this number's source lexeme without enabling serde_json's process-wide
    // `arbitrary_precision` representation. That distinction is load-bearing: f64 cannot
    // distinguish the BIGINT extrema, while the global feature changes ordinary f64 enum/cache
    // deserialization. It also lets JSON Schema's mathematical-integer spellings (`-0`, `1.0`,
    // `1e2`) normalize to the lexical integer Arrow's JSON decoder requires.
    let decimal = BigDecimal::from_str(raw).map_err(|_| mismatch_error(path, expected))?;
    if !decimal.is_integer() || decimal < minimum || decimal > maximum {
        return type_mismatch(path, expected);
    }
    let normalized = decimal.with_scale(0).to_plain_string();
    let integer = normalized
        .parse::<i64>()
        .map_err(|_| mismatch_error(path, expected))?;
    Ok(Value::Number(integer.into()))
}

fn validate_value<'a>(
    raw: &str,
    ty: &'a SchemaType,
    path: &mut Vec<ValidationPathSegment<'a>>,
) -> Result<Value, String> {
    match ty {
        SchemaType::Text => serde_json::from_str::<String>(raw)
            .map(Value::String)
            .map_err(|_| mismatch_error(path, "a string")),
        SchemaType::Enum(variants) => match serde_json::from_str::<String>(raw) {
            Ok(value) if variants.iter().any(|candidate| candidate == &value) => {
                Ok(Value::String(value))
            }
            Ok(value) => Err(format!(
                "infer output did not conform to the schema at {}: {v:?} is not an ENUM variant",
                validation_path(path),
                v = value,
            )),
            Err(_) => type_mismatch(path, "an ENUM string"),
        },
        SchemaType::Int32 => validate_integer(
            raw,
            i32::MIN.into(),
            i32::MAX.into(),
            path,
            "an INT between -2147483648 and 2147483647",
        ),
        SchemaType::Int64 => validate_integer(
            raw,
            i64::MIN,
            i64::MAX,
            path,
            "a BIGINT between -9223372036854775808 and 9223372036854775807",
        ),
        SchemaType::Float32 => match serde_json::from_str::<f64>(raw) {
            Ok(number) if number.is_finite() && (number as f32).is_finite() => {
                serde_json::Number::from_f64(number)
                    .map(Value::Number)
                    .ok_or_else(|| mismatch_error(path, "a finite value representable as FLOAT"))
            }
            _ => type_mismatch(path, "a finite value representable as FLOAT"),
        },
        SchemaType::Float64 => match serde_json::from_str::<f64>(raw) {
            Ok(number) if number.is_finite() => serde_json::Number::from_f64(number)
                .map(Value::Number)
                .ok_or_else(|| mismatch_error(path, "a finite DOUBLE value")),
            _ => type_mismatch(path, "a finite DOUBLE value"),
        },
        SchemaType::Bool => serde_json::from_str::<bool>(raw)
            .map(Value::Bool)
            .map_err(|_| mismatch_error(path, "a boolean")),
        SchemaType::List(inner) => validate_array(raw, inner, None, path),
        SchemaType::FixedSizeList(inner, width) => {
            validate_array(raw, inner, Some(*width as usize), path)
        }
        SchemaType::Struct(fields) => {
            let mut object: std::collections::BTreeMap<String, Box<RawValue>> =
                serde_json::from_str(raw).map_err(|_| mismatch_error(path, "an object"))?;
            if object.len() != fields.len() {
                return Err(format!(
                    "infer output did not conform to the schema at {}: expected exactly {} fields, \
                     got {}",
                    validation_path(path),
                    fields.len(),
                    object.len()
                ));
            }
            let mut normalized = Map::new();
            for (name, field_ty) in fields {
                let field = object.remove(name).ok_or_else(|| {
                    format!(
                        "infer output did not conform to the schema at {}: missing field {name:?}",
                        validation_path(path)
                    )
                })?;
                path.push(ValidationPathSegment::Field(name));
                let result = validate_value(field.get(), field_ty, path);
                path.pop();
                normalized.insert(name.clone(), result?);
            }
            Ok(Value::Object(normalized))
        }
    }
}

fn validate_array<'a>(
    raw: &str,
    inner: &'a SchemaType,
    expected_width: Option<usize>,
    path: &mut Vec<ValidationPathSegment<'a>>,
) -> Result<Value, String> {
    let values: Vec<Box<RawValue>> =
        serde_json::from_str(raw).map_err(|_| mismatch_error(path, "an array"))?;
    if let Some(width) = expected_width {
        if values.len() != width {
            return Err(format!(
                "infer output did not conform to the schema at {}: expected exactly {width} \
                 array items, got {}",
                validation_path(path),
                values.len()
            ));
        }
    }
    let mut normalized = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        path.push(ValidationPathSegment::Index(index));
        let result = validate_value(value.get(), inner, path);
        path.pop();
        normalized.push(result?);
    }
    Ok(Value::Array(normalized))
}

impl InferSchema {
    /// The envelope's `output` type for this schema.
    pub(crate) fn output_type(&self) -> DataType {
        match self {
            Self::Boolean => DataType::Boolean,
            Self::Text => DataType::Utf8,
            Self::Constrained(schema) => schema.output_type.clone(),
        }
    }

    /// The ordinary generative half, or `None` for root `Boolean` (whose modality-specific
    /// constrained form is requested explicitly through [`Self::constrained`]).
    pub(crate) fn generative(&self) -> Option<GenerativeSchema> {
        match self {
            Self::Boolean => None,
            Self::Text => Some(GenerativeSchema::Text),
            Self::Constrained(schema) => Some(GenerativeSchema::Constrained(schema.clone())),
        }
    }

    /// This declared output as a constrained schema for the general model. A root `TEXT` is the
    /// sole shape that cannot take this path (its contract is deliberately unescaped free-form
    /// prose). Root `BOOL` acquires the shared lazy Boolean artifact only when routing selects the
    /// vision model; every other constrained root already owns its compiled artifact.
    pub(crate) fn constrained(&self) -> Option<GenerativeSchema> {
        match self {
            Self::Boolean => Some(GenerativeSchema::Constrained(BOOLEAN_CONSTRAINT.clone())),
            Self::Text => None,
            Self::Constrained(schema) => Some(GenerativeSchema::Constrained(schema.clone())),
        }
    }
}

/// Parse a top-level type spec into its normalized [`InferSchema`]. `Err(message)` for any
/// malformed spec — surfaced as a clear plan-time error (the schema arg must be a constant, so this
/// runs during planning, never per row).
pub(crate) fn parse_infer_schema(spec: &str) -> Result<InferSchema, String> {
    compile_infer_schema(parse_schema_type(spec, true)?)
}

/// Canonicalize a schema literal before DataFusion asks the generic UDF for its return field. The
/// SQL planner's identifier-normalization option is available at this statement-rewrite seam but
/// not in `ScalarUDFImpl::return_field_from_args`; making field names explicit here keeps initial
/// type resolution, analyzer specialization, JSON Schema, and field access on one session policy.
pub(crate) fn canonicalize_infer_schema_spec(
    spec: &str,
    normalize_identifiers: bool,
) -> Result<String, String> {
    let ty = parse_schema_type(spec, normalize_identifiers)?;
    validate_output_schema(&ty)?;
    Ok(render_schema_type(&ty))
}

fn compile_infer_schema(ty: SchemaType) -> Result<InferSchema, String> {
    validate_output_schema(&ty)?;
    // Every supported inference type is legal at the root. The two special execution shapes are
    // picked off first and the remaining supported SQL-type AST nodes use constrained decoding.
    match &ty {
        SchemaType::Bool => Ok(InferSchema::Boolean),
        SchemaType::Text => Ok(InferSchema::Text),
        _ => {
            // Compile constant schema artifacts once during planning.
            Ok(InferSchema::Constrained(compile_constraint(&ty)?))
        }
    }
}

fn validate_output_schema(ty: &SchemaType) -> Result<(), String> {
    if matches!(ty, SchemaType::Enum(values) if values.iter().any(String::is_empty)) {
        return Err("Standalone ENUM labels must be non-empty".to_string());
    }
    let slots = physical_slots_per_value(ty);
    if slots > MAX_INFER_OUTPUT_SLOTS_PER_VALUE {
        return Err(format!(
            "infer output type expands to more than {MAX_INFER_OUTPUT_SLOTS_PER_VALUE} physical \
             slots per value; reduce fixed array widths or schema width"
        ));
    }
    Ok(())
}

fn next_significant_token(tokens: &[TokenWithSpan], from: usize) -> Option<usize> {
    (from..tokens.len()).find(|index| !matches!(tokens[*index].token, Token::Whitespace(_)))
}

fn is_unquoted_word(token: &Token, value: &str) -> bool {
    matches!(token, Token::Word(word) if word.quote_style.is_none() && word.value.eq_ignore_ascii_case(value))
}

/// Reject pathological nesting before entering sqlparser's recursive type parser. This guard is
/// shared by quoted schema parsing and the bare third-argument transport, so neither route can
/// reach sqlparser with a stack-exhausting type. It measures nesting, not the total number of
/// containers, and therefore does not reject wide, shallow structs.
pub(crate) fn validate_infer_type_tokens(tokens: &[TokenWithSpan]) -> Result<(), String> {
    let mut depth = 0usize;
    for (index, token) in tokens.iter().enumerate() {
        if matches!(token.token, Token::ShiftRight)
            && next_significant_token(tokens, index + 1)
                .is_some_and(|next| matches!(tokens[next].token, Token::LBracket))
        {
            return Err(
                "a fixed-array postfix after adjacent nested '>' tokens is ambiguous in \
                 DataFusion; separate the closing tokens with spaces (for example, '> >[N]')"
                    .to_string(),
            );
        }

        match token.token {
            Token::Lt | Token::LBracket | Token::LParen => {
                depth += 1;
                if depth > MAX_SCHEMA_DEPTH {
                    return Err(format!(
                        "infer output type nests deeper than {MAX_SCHEMA_DEPTH} levels"
                    ));
                }
            }
            Token::ShiftRight => depth = depth.saturating_sub(2),
            Token::Gt | Token::RBracket | Token::RParen => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    validate_enum_literal_tokens(tokens)
}

fn validate_enum_literal_tokens(tokens: &[TokenWithSpan]) -> Result<(), String> {
    let mut index = 0usize;
    while index < tokens.len() {
        if !is_unquoted_word(&tokens[index].token, "ENUM") {
            index += 1;
            continue;
        }
        let Some(open) = next_significant_token(tokens, index + 1) else {
            break;
        };
        if !matches!(tokens[open].token, Token::LParen) {
            index += 1;
            continue;
        }
        let mut cursor = next_significant_token(tokens, open + 1)
            .ok_or_else(|| "ENUM requires at least one single-quoted string variant".to_string())?;
        loop {
            if !matches!(tokens[cursor].token, Token::SingleQuotedString(_)) {
                return Err("ENUM variants must be single-quoted string literals".to_string());
            }
            cursor = next_significant_token(tokens, cursor + 1)
                .ok_or_else(|| "ENUM requires a closing ')' after its variants".to_string())?;
            match tokens[cursor].token {
                Token::Comma => {
                    cursor = next_significant_token(tokens, cursor + 1)
                        .ok_or_else(|| "ENUM requires a variant after ','".to_string())?;
                }
                Token::RParen => {
                    index = cursor + 1;
                    break;
                }
                _ => {
                    return Err(
                        "ENUM variants must be comma-separated single-quoted strings".to_string(),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Parse exactly one SQL type. `Parser::parse_data_type` intentionally accepts a prefix, so the EOF
/// check is part of Chowder's public contract rather than optional validation.
fn parse_schema_type(spec: &str, normalize_identifiers: bool) -> Result<SchemaType, String> {
    let dialect = GenericDialect {};
    let tokens = Tokenizer::new(&dialect, spec)
        .tokenize_with_location()
        .map_err(|e| schema_parse_error(spec, &e.to_string()))?;
    validate_infer_type_tokens(&tokens)?;
    let mut parser = Parser::new(&dialect).with_tokens_with_locations(tokens);
    let parsed = parser
        .parse_data_type()
        .map_err(|e| schema_parse_error(spec, &e.to_string()))?;
    if parser.peek_token_ref().token != Token::EOF {
        return Err(format!(
            "trailing tokens after the top-level type in {spec:?}"
        ));
    }
    schema_type_from_sql(&parsed, 0, normalize_identifiers)
}

fn schema_parse_error(spec: &str, detail: &str) -> String {
    format!("invalid infer output type {spec:?}: {detail}")
}

fn schema_type_from_sql(
    sql: &SqlDataType,
    depth: usize,
    normalize_identifiers: bool,
) -> Result<SchemaType, String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!(
            "infer output type nests deeper than {MAX_SCHEMA_DEPTH} levels"
        ));
    }

    match sql {
        SqlDataType::Varchar(None) | SqlDataType::Text | SqlDataType::String(None) => {
            Ok(SchemaType::Text)
        }
        SqlDataType::Bool | SqlDataType::Boolean => Ok(SchemaType::Bool),
        SqlDataType::Int(None) | SqlDataType::Integer(None) => Ok(SchemaType::Int32),
        SqlDataType::BigInt(None) => Ok(SchemaType::Int64),
        SqlDataType::Float(ExactNumberInfo::None) | SqlDataType::Real => Ok(SchemaType::Float32),
        SqlDataType::Double(ExactNumberInfo::None) => Ok(SchemaType::Float64),
        SqlDataType::Enum(members, None) => parse_enum(members),
        SqlDataType::Array(ArrayElemTypeDef::AngleBracket(inner))
        | SqlDataType::Array(ArrayElemTypeDef::SquareBracket(inner, None)) => {
            Ok(SchemaType::List(Box::new(schema_type_from_sql(
                inner,
                depth + 1,
                normalize_identifiers,
            )?)))
        }
        SqlDataType::Array(ArrayElemTypeDef::SquareBracket(inner, Some(width))) => {
            let width = i32::try_from(*width).map_err(|_| {
                format!(
                    "fixed array width {width} exceeds Arrow's maximum of {}",
                    i32::MAX
                )
            })?;
            if width == 0 {
                return Err("fixed array width must be greater than zero".to_string());
            }
            Ok(SchemaType::FixedSizeList(
                Box::new(schema_type_from_sql(
                    inner,
                    depth + 1,
                    normalize_identifiers,
                )?),
                width,
            ))
        }
        SqlDataType::Struct(fields, StructBracketKind::AngleBrackets) => {
            parse_struct(fields, depth, normalize_identifiers)
        }
        other => Err(format!(
            "type {other} is not supported as an infer output; expected {INFER_SCHEMA_EXPECTED}"
        )),
    }
}

fn parse_enum(members: &[EnumMember]) -> Result<SchemaType, String> {
    let mut values = Vec::with_capacity(members.len());
    let mut seen = std::collections::HashSet::with_capacity(members.len());
    for member in members {
        let EnumMember::Name(value) = member else {
            return Err(
                "ENUM expects quoted string variants without numeric assignments".to_string(),
            );
        };
        if !seen.insert(value.clone()) {
            return Err(format!("duplicate ENUM variant {value:?}"));
        }
        values.push(value.clone());
    }
    Ok(SchemaType::Enum(values))
}

fn parse_struct(
    fields: &[datafusion::sql::sqlparser::ast::StructField],
    depth: usize,
    normalize_identifiers: bool,
) -> Result<SchemaType, String> {
    if fields.is_empty() {
        return Err("STRUCT has no fields".to_string());
    }
    let mut parsed = Vec::with_capacity(fields.len());
    let mut seen = std::collections::HashSet::with_capacity(fields.len());
    let normalizer = IdentNormalizer::new(normalize_identifiers);
    for field in fields {
        let ident = field
            .field_name
            .as_ref()
            .ok_or_else(|| "every STRUCT field must have a name".to_string())?;
        if field.options.is_some() {
            return Err("STRUCT field OPTIONS are not supported in infer output types".to_string());
        }
        let name = normalizer.normalize(ident.clone());
        if !seen.insert(name.clone()) {
            return Err(format!("duplicate field name {name:?} in STRUCT<...>"));
        }
        parsed.push((
            name,
            schema_type_from_sql(&field.field_type, depth + 1, normalize_identifiers)?,
        ));
    }
    Ok(SchemaType::Struct(parsed))
}

fn physical_slots_per_value(ty: &SchemaType) -> u64 {
    match ty {
        SchemaType::Text
        | SchemaType::Int32
        | SchemaType::Int64
        | SchemaType::Float32
        | SchemaType::Float64
        | SchemaType::Bool
        | SchemaType::Enum(_) => 1,
        SchemaType::List(inner) => physical_slots_per_value(inner),
        SchemaType::FixedSizeList(inner, width) => physical_slots_per_value(inner)
            .saturating_mul(*width as u64)
            .min(MAX_INFER_OUTPUT_SLOTS_PER_VALUE + 1),
        SchemaType::Struct(fields) => fields
            .iter()
            .map(|(_, field)| physical_slots_per_value(field))
            .fold(0u64, u64::saturating_add)
            .min(MAX_INFER_OUTPUT_SLOTS_PER_VALUE + 1),
    }
}

fn render_schema_type(ty: &SchemaType) -> String {
    match ty {
        SchemaType::Text => "VARCHAR".to_string(),
        SchemaType::Int32 => "INT".to_string(),
        SchemaType::Int64 => "BIGINT".to_string(),
        SchemaType::Float32 => "FLOAT".to_string(),
        SchemaType::Float64 => "DOUBLE".to_string(),
        SchemaType::Bool => "BOOLEAN".to_string(),
        SchemaType::Enum(values) => format!(
            "ENUM({})",
            values
                .iter()
                .map(|value| format!("'{}'", value.replace('\'', "''")))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        SchemaType::List(inner) => format!("ARRAY<{}>", render_schema_type(inner)),
        SchemaType::FixedSizeList(inner, width) => {
            format_fixed_size_array(render_schema_type(inner), *width)
        }
        SchemaType::Struct(fields) => format!(
            "STRUCT<{}>",
            fields
                .iter()
                .map(|(name, field)| {
                    format!(
                        "{} {}",
                        format_sql_identifier_lossless(name),
                        render_schema_type(field)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn constraint_hash(pretty: &str, instruction: &str) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(pretty.as_bytes());
    hash.update(&[0]);
    hash.update(instruction.as_bytes());
    *hash.finalize().as_bytes()
}

/// Compile the grammar/prompt/cache artifacts shared by every constrained route, including root
/// Boolean when input modality selects vision. Keeping this below the one type parse guarantees the
/// wire schema and its cache discriminator are derived from the same tree as the Arrow output type.
fn compile_constraint(ty: &SchemaType) -> Result<CompiledConstraint, String> {
    let canonical_json_schema = Arc::new(json_schema_of(ty));
    let llama_cpp_json_schema = Arc::new(llama_cpp_schema(canonical_json_schema.as_ref()));
    let pretty = serde_json::to_string_pretty(canonical_json_schema.as_ref())
        .map_err(|e| format!("could not serialize JSON schema: {e}"))?;
    let prompt_instruction: Arc<str> =
        super::prompt::json_instruction(&canonical_json_schema, &pretty).into();
    let schema_hash = constraint_hash(&pretty, &prompt_instruction);
    Ok(CompiledConstraint {
        output_type: arrow_type(ty),
        validation_type: Arc::new(ty.clone()),
        canonical_json_schema,
        llama_cpp_json_schema,
        prompt_instruction,
        schema_hash,
    })
}

fn arrow_type(ty: &SchemaType) -> DataType {
    match ty {
        SchemaType::Text | SchemaType::Enum(_) => DataType::Utf8,
        SchemaType::Int32 => DataType::Int32,
        SchemaType::Int64 => DataType::Int64,
        SchemaType::Float32 => DataType::Float32,
        SchemaType::Float64 => DataType::Float64,
        SchemaType::Bool => DataType::Boolean,
        SchemaType::List(inner) => {
            DataType::List(Arc::new(Field::new_list_field(arrow_type(inner), true)))
        }
        SchemaType::FixedSizeList(inner, width) => DataType::FixedSizeList(
            Arc::new(Field::new_list_field(arrow_type(inner), true)),
            *width,
        ),
        SchemaType::Struct(fields) => DataType::Struct(struct_fields(fields)),
    }
}

fn struct_fields(fields: &[(String, SchemaType)]) -> Fields {
    Fields::from(
        fields
            .iter()
            .map(|(name, ty)| Field::new(name, arrow_type(ty), true))
            .collect::<Vec<_>>(),
    )
}

fn json_schema_of(ty: &SchemaType) -> Value {
    match ty {
        SchemaType::Text => json!({ "type": "string" }),
        SchemaType::Int32 => json!({
            "type": "integer",
            "minimum": i32::MIN,
            "maximum": i32::MAX,
        }),
        SchemaType::Int64 => json!({
            "type": "integer",
            "minimum": i64::MIN,
            "maximum": i64::MAX,
        }),
        SchemaType::Float32 | SchemaType::Float64 => json!({ "type": "number" }),
        SchemaType::Bool => json!({ "type": "boolean" }),
        SchemaType::Enum(values) => json!({ "type": "string", "enum": values }),
        SchemaType::List(inner) => json!({ "type": "array", "items": json_schema_of(inner) }),
        SchemaType::FixedSizeList(inner, width) => json!({
            "type": "array",
            "items": json_schema_of(inner),
            "minItems": width,
            "maxItems": width,
        }),
        SchemaType::Struct(fields) => {
            let mut properties = Map::new();
            let mut required = Vec::with_capacity(fields.len());
            for (name, ty) in fields {
                properties.insert(name.clone(), json_schema_of(ty));
                required.push(Value::String(name.clone()));
            }
            json!({
                "type": "object",
                "properties": Value::Object(properties),
                // Every field required + no extras: constrained decoding then emits EXACTLY this
                // struct's keys, so the arrow-json decoder (which maps by name) never sees a missing
                // or surprise column.
                "required": required,
                "additionalProperties": false,
            })
        }
    }
}

/// Adapt only the local llama.cpp grammar schema. Build 10454 treats the literal i64 extrema as
/// internal "bound absent" sentinels, so its grammar compiler rejects the canonical full-range
/// schema. The split is semantically identical, but it must not leak into the prompt, cache key, or
/// remote/provider wire contract.
fn llama_cpp_schema(canonical: &Value) -> Value {
    match canonical {
        Value::Object(object)
            if object.get("type").and_then(Value::as_str) == Some("integer")
                && object.get("minimum").and_then(Value::as_i64) == Some(i64::MIN)
                && object.get("maximum").and_then(Value::as_i64) == Some(i64::MAX) =>
        {
            json!({
                "anyOf": [
                    { "const": i64::MIN },
                    { "const": i64::MIN + 1 },
                    {
                        "type": "integer",
                        "minimum": i64::MIN + 2,
                        "maximum": i64::MAX - 1,
                    },
                    { "const": i64::MAX },
                ]
            })
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, value)| (key.clone(), llama_cpp_schema(value)))
                .collect(),
        ),
        Value::Array(values) => Value::Array(values.iter().map(llama_cpp_schema).collect()),
        other => other.clone(),
    }
}

pub(crate) fn llama_cpp_schema_for_transport(canonical: &Value) -> Value {
    llama_cpp_schema(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(spec: &str) -> InferSchema {
        parse_infer_schema(spec).unwrap_or_else(|e| panic!("parse {spec:?} failed: {e}"))
    }

    fn json(spec: &str) -> Value {
        let InferSchema::Constrained(schema) = parse(spec) else {
            panic!("expected a constrained schema")
        };
        (*schema.canonical_json_schema).clone()
    }

    fn llama_json(spec: &str) -> Value {
        let InferSchema::Constrained(schema) = parse(spec) else {
            panic!("expected a constrained schema")
        };
        (*schema.llama_cpp_json_schema).clone()
    }

    fn fields(spec: &str) -> Fields {
        match parse(spec).output_type() {
            DataType::Struct(fields) => fields,
            other => panic!("expected a struct output, got {other:?}"),
        }
    }

    #[test]
    fn empty_enum_labels_are_rejected_only_at_the_root() {
        for spec in ["ENUM('', 'other')", "ENUM('other', '')"] {
            assert!(parse_infer_schema(spec)
                .unwrap_err()
                .contains("Standalone ENUM labels must be non-empty"));
            assert!(canonicalize_infer_schema_spec(spec, true)
                .unwrap_err()
                .contains("Standalone ENUM labels must be non-empty"));
        }
        for spec in [
            "STRUCT<label ENUM('', 'other')>",
            "ARRAY<ENUM('', 'other')>",
            "ENUM(' ', 'other')",
        ] {
            assert!(parse_infer_schema(spec).is_ok(), "{spec}");
        }
    }

    #[test]
    fn constraint_cache_identity_covers_prompt_and_schema_independently() {
        let schema = r#"{"type":"integer","maximum":100}"#;
        let instruction = "Respond with only an integer";
        let key = constraint_hash(schema, instruction);
        assert_ne!(key, constraint_hash(schema, "A different instruction"));
        assert_ne!(
            key,
            constraint_hash(r#"{"type":"integer","maximum":101}"#, instruction)
        );
        assert_eq!(key, constraint_hash(schema, instruction));
    }

    #[test]
    fn schema_serialization_keeps_release_order_in_test_builds() {
        let InferSchema::Constrained(schema) = parse("STRUCT<z INT, a BOOLEAN>") else {
            panic!("expected a constrained schema")
        };
        // The properties deliberately arrive out of alphabetical order. A dev
        // dependency enabling serde_json/preserve_order would change this text
        // and therefore the prompt, wire schema and persistent cache identity.
        let expected = r#"{"additionalProperties":false,"properties":{"a":{"type":"boolean"},"z":{"maximum":2147483647,"minimum":-2147483648,"type":"integer"}},"required":["z","a"],"type":"object"}"#;
        assert_eq!(
            serde_json::to_string(schema.canonical_json_schema.as_ref()).unwrap(),
            expected,
        );
    }

    #[test]
    fn planned_schema_is_compiled_once_while_cached() {
        let registry = InferSchemaRegistry::default();
        let spec = "STRUCT<a VARCHAR>";
        let planned = registry.plan(spec).unwrap();
        let planned_again = registry.plan(spec).unwrap();
        assert!(Arc::ptr_eq(&planned, &planned_again));
        assert_eq!(registry.compilations(), 1);
    }

    #[test]
    fn cache_non_admission_recompiles_for_a_future_planner() {
        let registry = InferSchemaRegistry::with_byte_capacity(1);
        let spec = "STRUCT<a VARCHAR>";
        registry.plan(spec).unwrap();
        assert!(registry.cache.get(spec).is_none());
        registry.plan(spec).unwrap();
        assert_eq!(registry.compilations(), 2);
    }

    #[test]
    fn canonical_example_maps_to_arrow_and_json_schema() {
        let spec = "STRUCT<entities ARRAY<STRUCT<entity VARCHAR, type VARCHAR>>>";
        let output = parse(spec).output_type();
        let DataType::Struct(root) = &output else {
            panic!("expected struct, got {output:?}")
        };
        let DataType::List(item) = root[0].data_type() else {
            panic!("expected list")
        };
        let DataType::Struct(entity) = item.data_type() else {
            panic!("expected list of structs")
        };
        assert_eq!(entity[0].name(), "entity");
        assert_eq!(entity[0].data_type(), &DataType::Utf8);
        assert_eq!(entity[1].name(), "type");

        let schema = json(spec);
        assert_eq!(schema["properties"]["entities"]["type"], "array");
        assert_eq!(
            schema["properties"]["entities"]["items"]["additionalProperties"],
            false
        );
    }

    #[test]
    fn scalar_widths_and_bounds_match_datafusion_meaning() {
        let s = fields("STRUCT<s VARCHAR, a INT, b BIGINT, c FLOAT, d DOUBLE, flag BOOLEAN>");
        let actual: Vec<_> = s.iter().map(|f| f.data_type().clone()).collect();
        assert_eq!(
            actual,
            vec![
                DataType::Utf8,
                DataType::Int32,
                DataType::Int64,
                DataType::Float32,
                DataType::Float64,
                DataType::Boolean,
            ]
        );
        let schema = json("STRUCT<a INT, b BIGINT>");
        assert_eq!(schema["properties"]["a"]["minimum"], i32::MIN);
        assert_eq!(schema["properties"]["a"]["maximum"], i32::MAX);
        let bigint = &schema["properties"]["b"];
        assert_eq!(bigint["type"], "integer");
        assert_eq!(bigint["minimum"], i64::MIN);
        assert_eq!(bigint["maximum"], i64::MAX);

        let llama = llama_json("BIGINT");
        let bigint = &llama["anyOf"];
        assert_eq!(bigint[0]["const"], i64::MIN);
        assert_eq!(bigint[1]["const"], i64::MIN + 1);
        assert_eq!(bigint[2]["minimum"], i64::MIN + 2);
        assert_eq!(bigint[2]["maximum"], i64::MAX - 1);
        assert_eq!(bigint[3]["const"], i64::MAX);
    }

    #[test]
    fn supported_scalar_aliases_normalize_identically() {
        for spec in ["VARCHAR", "TEXT", "STRING"] {
            assert!(matches!(parse(spec), InferSchema::Text), "{spec}");
            assert_eq!(parse(spec).output_type(), DataType::Utf8, "{spec}");
        }
        for spec in ["BOOLEAN", "BOOL"] {
            assert!(matches!(parse(spec), InferSchema::Boolean), "{spec}");
        }
        assert_eq!(parse("INTEGER").output_type(), DataType::Int32);
        assert_eq!(parse("REAL").output_type(), DataType::Float32);
    }

    #[test]
    fn enum_retains_constraint_and_decodes_as_utf8() {
        assert_eq!(parse("ENUM('a''b', 'c')").output_type(), DataType::Utf8);
        assert_eq!(
            json("ENUM('a''b', 'c')"),
            json!({"type":"string", "enum":["a'b", "c"]})
        );
        assert!(parse_infer_schema("ENUM(Positive, Negative)")
            .unwrap_err()
            .contains("single-quoted"));
    }

    #[test]
    fn variable_array_spellings_agree_and_list_is_rejected() {
        let want = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        for spec in ["ARRAY<VARCHAR>", "VARCHAR[]", "array<text>", "string []"] {
            assert_eq!(parse(spec).output_type(), want, "{spec}");
        }
        assert!(parse_infer_schema("LIST<VARCHAR>").is_err());
    }

    #[test]
    fn fixed_arrays_preserve_postfix_binding_and_json_bounds() {
        let fixed = parse("DOUBLE[2]").output_type();
        assert_eq!(
            fixed,
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 2,)
        );
        let variable_of_fixed = parse("ARRAY<DOUBLE[2]>").output_type();
        assert!(matches!(variable_of_fixed, DataType::List(_)));
        let fixed_of_variable = parse("ARRAY<DOUBLE>[3]").output_type();
        let DataType::FixedSizeList(item, 3) = fixed_of_variable else {
            panic!("expected fixed array of variable arrays")
        };
        assert!(matches!(item.data_type(), DataType::List(_)));

        let schema = json("DOUBLE[2]");
        assert_eq!(schema["minItems"], 2);
        assert_eq!(schema["maxItems"], 2);
        assert!(parse_infer_schema("DOUBLE[0]")
            .unwrap_err()
            .contains("greater than zero"));

        let ambiguous = "STRUCT<a ARRAY<VARCHAR>>[5]";
        assert!(parse_infer_schema(ambiguous)
            .unwrap_err()
            .contains("ambiguous"));
        let DataType::FixedSizeList(item, 5) = parse("STRUCT<a ARRAY<VARCHAR> >[5]").output_type()
        else {
            panic!("spaced nested closers must bind [5] to the outer STRUCT")
        };
        assert!(matches!(item.data_type(), DataType::Struct(_)));

        assert!(parse_infer_schema("DOUBLE[4097]")
            .unwrap_err()
            .contains("physical slots"));
    }

    #[test]
    fn struct_identifier_folding_matches_datafusion() {
        let fields = fields("STRUCT<firstName VARCHAR, \"firstName\" VARCHAR, \"select\" BOOLEAN>");
        assert_eq!(fields[0].name(), "firstname");
        assert_eq!(fields[1].name(), "firstName");
        assert_eq!(fields[2].name(), "select");
        let schema = json("STRUCT<firstName VARCHAR, \"firstName\" VARCHAR, \"select\" BOOLEAN>");
        assert!(schema["properties"].get("firstname").is_some());
        assert!(schema["properties"].get("firstName").is_some());

        assert_eq!(
            canonicalize_infer_schema_spec("STRUCT<firstName TEXT>", true).unwrap(),
            "STRUCT<firstname VARCHAR>"
        );
        assert_eq!(
            canonicalize_infer_schema_spec("STRUCT<firstName TEXT>", false).unwrap(),
            "STRUCT<\"firstName\" VARCHAR>"
        );

        let control_name = "line\nbreak";
        let spec = format!("STRUCT<\"{control_name}\" VARCHAR>");
        let canonical = canonicalize_infer_schema_spec(&spec, true).unwrap();
        assert_eq!(canonical, spec);
        let DataType::Struct(control_fields) = parse(&canonical).output_type() else {
            panic!("expected a struct")
        };
        assert_eq!(control_fields[0].name(), control_name);
    }

    #[test]
    fn duplicate_names_are_checked_after_normalization() {
        let err = parse_infer_schema("STRUCT<Score INT, score VARCHAR>").unwrap_err();
        assert!(
            err.contains("duplicate field name") && err.contains("score"),
            "{err}"
        );
        assert!(parse_infer_schema("STRUCT<a INT, nested STRUCT<a VARCHAR>>").is_ok());
    }

    #[test]
    fn unsupported_types_and_trailing_tokens_are_rejected() {
        assert!(parse_infer_schema("DATE")
            .unwrap_err()
            .contains("not supported"));
        assert!(parse_infer_schema("WAT")
            .unwrap_err()
            .contains("not supported"));
        assert!(parse_infer_schema("VARCHAR junk")
            .unwrap_err()
            .contains("trailing tokens"));
    }

    #[test]
    fn nesting_is_bounded() {
        let deep = format!("VARCHAR{}", "[]".repeat(MAX_SCHEMA_DEPTH + 5));
        assert!(parse_infer_schema(&deep)
            .unwrap_err()
            .contains("nests deeper"));
        assert!(parse_infer_schema(&format!("VARCHAR{}", "[]".repeat(5))).is_ok());

        let recursive = format!(
            "{}VARCHAR{}",
            "ARRAY<".repeat(MAX_SCHEMA_DEPTH + 1),
            ">".repeat(MAX_SCHEMA_DEPTH + 1)
        );
        assert!(parse_infer_schema(&recursive)
            .unwrap_err()
            .contains("nests deeper"));

        let wide = format!(
            "STRUCT<{}>",
            (0..257)
                .map(|index| format!("f{index} ARRAY<INT>"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        assert!(parse_infer_schema(&wide).is_ok());
    }

    #[test]
    fn post_decode_validator_enforces_widths_ranges_and_keys() {
        let fixed = parse("INT[2]").generative().unwrap();
        fixed.validate_output_json("[1, 2]").unwrap();
        assert!(fixed
            .validate_output_json("[1]")
            .unwrap_err()
            .contains("exactly 2"));
        assert!(fixed
            .validate_output_json("[2147483648, 0]")
            .unwrap_err()
            .contains("INT"));

        let bigint = parse("BIGINT").generative().unwrap();
        bigint.validate_output_json("-9223372036854775808").unwrap();
        bigint.validate_output_json("9223372036854775807").unwrap();
        assert_eq!(bigint.normalize_output_json("-0").unwrap(), "0");
        assert_eq!(bigint.normalize_output_json("1.0").unwrap(), "1");
        assert_eq!(bigint.normalize_output_json("1e2").unwrap(), "100");
        assert!(bigint
            .validate_output_json("-9223372036854775809")
            .unwrap_err()
            .contains("BIGINT"));

        let float = parse("FLOAT").generative().unwrap();
        float.validate_output_json("3.4028235e38").unwrap();
        assert!(float
            .validate_output_json("3.4028236e38")
            .unwrap_err()
            .contains("representable"));
        assert!(bigint
            .validate_output_json("9223372036854775808")
            .unwrap_err()
            .contains("BIGINT"));

        let object = parse("STRUCT<a BIGINT>").generative().unwrap();
        assert_eq!(
            object.normalize_output_json(r#"{"a": 1e2}"#).unwrap(),
            r#"{"a":100}"#
        );
        assert!(object
            .validate_output_json("{}")
            .unwrap_err()
            .contains("exactly 1"));
        assert!(object
            .validate_output_json("{\"a\": 1, \"extra\": 2}")
            .unwrap_err()
            .contains("exactly 1"));
    }

    #[test]
    fn free_form_text_has_its_own_cache_discriminant() {
        let text = *parse("VARCHAR").generative().unwrap().schema_hash();
        for spec in ["ENUM('a','b')", "STRUCT<a VARCHAR>", "INT"] {
            assert_ne!(
                text,
                *parse(spec).generative().unwrap().schema_hash(),
                "{spec}"
            );
        }
        assert_eq!(text, *parse("string").generative().unwrap().schema_hash());
    }
}
