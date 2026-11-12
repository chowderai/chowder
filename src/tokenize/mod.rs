//! LLM tokenization — the deterministic, non-AI UDFs `tokenize` and `tokens`.
//!
//! Both run HuggingFace's `tokenizers` Rust crate (NOT the Python API) GIL-free over the Arrow
//! buffer, so a whole corpus tokenizes in one parallel pass. They are plain `ScalarUDFImpl`s (not
//! `PyScalarUdf`), so the `AiFilterRule` downcast skips them and they
//! run as non-AI, run-first conjuncts — e.g. `WHERE tokens(content) < 2048 AND infer(content, …, BOOL).output`
//! filters by token length (cheap) before the model ever sees a row.
//!
//! - `tokenize(text [, 'hf/path'])` → `list<utf8>` — the token surface strings.
//! - `tokens(text [, 'hf/path'])` → `int64` — the token COUNT, without materializing the array
//!   (the hot path for "how big is my corpus" / length filtering).
//!
//! The 2nd arg is a constant: an HF repo id or local `tokenizer.json` path. The default identity is
//! `Qwen/Qwen3.5-0.8B`, but its exact `tokenizer.json` is resolved through Chowder's packaged release
//! catalog and shared `CHOWDER_ARTIFACT_SOURCE`. Tokenizers use single-flight cold builds per path while resident in a count-bounded
//! process cache (evicted paths may reload) and are shared as `Arc`s across every call/batch/thread. Special tokens are NOT counted
//! (`add_special_tokens = false`): the count is the content's length, not the template's.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use arrow::array::{Array, ArrayRef, Int64Builder, ListBuilder, StringArray, StringBuilder};
use arrow::datatypes::{DataType, Field};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl, Signature, TypeSignature, Volatility,
};
use datafusion::scalar::ScalarValue;
use pyo3::prelude::*;
use rayon::prelude::*;
use tokenizers::{Encoding, Tokenizer};

use crate::model_cache::{model_cache, ModelCache};
use crate::udf_progress::UdfProgress;

/// The tokenizer used when `tokenize`/`tokens` is called with no explicit path.
pub(crate) const DEFAULT_TOKENIZER: &str = "Qwen/Qwen3.5-0.8B";
/// Stable target ID whose semantic path and content identity live in the packaged catalog.
const DEFAULT_TOKENIZER_TARGET: &str = "tokenizer.default";

/// Fan per-row encoding across cores only above this batch-byte size — a literal-arg call
/// (`tokens('hi')`) is one tiny row and shouldn't pay the rayon fork/join.
const PARALLEL_MIN_BYTES: usize = 64 * 1024;

/// Cap on distinct cached tokenizers, so a long-running session that loads many custom tokenizer
/// paths can't grow the cache without bound (each tokenizer is tens of MB). Realistic cardinality is
/// 1–3, so this never evicts in practice — a defensive count ceiling (no available-RAM estimate; see
/// src/model_manager/mod.rs).
const MAX_TOKENIZERS: usize = 16;

/// Process-scoped cache of loaded tokenizers, keyed by HF repo id or local file path — count-bounded
/// + single-flight via quick-cache (the shared `model_cache`; see python/chowder/_cache/_results.py).
static CACHE: LazyLock<ModelCache<Tokenizer>> = LazyLock::new(|| model_cache(MAX_TOKENIZERS));

/// Load (or reuse) the tokenizer at `path`: an existing file loads from disk; a non-default missing
/// path remains an HF repo ID, while the managed default resolves through Chowder's Python artifact
/// source adapter. Both paths are blocking: their enclosing execution boundary must isolate them
/// from scheduler polling, including the AI filter's cheap-predicate boundary. "Cheap" describes
/// their ordering before model calls, not a promise of non-blocking cold acquisition.
///
/// SINGLE-FLIGHT per key via `get_or_insert_with`: the N partitions that hit a cold cache on their
/// first batch trigger ONE load, not N — the slower callers block on the in-flight build, then clone the
/// `Arc`; the load runs OUTSIDE the shard lock, so DIFFERENT tokenizers never block each other. (An
/// earlier design deserialized the same 31 MB tokenizer once per partition, ~14 s cold on 10 cores;
/// single-flight kills that herd.) A failed load is NOT cached, so a later call retries.
fn load_tokenizer(path: &str) -> DFResult<Arc<Tokenizer>> {
    // Pass the BORROWED `path`: `get_or_insert_with` owns the `String` key only on a cold miss, so a
    // warm per-batch call in the UDF hot path allocates nothing.
    CACHE.get_or_insert_with(path, || {
        let loaded = if Path::new(path).is_file() {
            Tokenizer::from_file(path)
                .map_err(|e| exec_datafusion_err!("loading tokenizer from file {path:?}: {e}"))?
        } else {
            if path != DEFAULT_TOKENIZER {
                Tokenizer::from_pretrained(path, None).map_err(|e| {
                    exec_datafusion_err!(
                        "fetching tokenizer {path:?} from HuggingFace Hub: {e} (check the repo id, \
                         set HF_TOKEN for a gated repo, or pass a local tokenizer.json path)"
                    )
                })?
            } else {
                let tokenizer_file = Python::attach(|py| -> PyResult<String> {
                    use crate::python_bridge::release_catalog;

                    let resolver = py
                        .import(release_catalog::MODULE)?
                        .getattr(release_catalog::RESOLVE_RELEASE_FILE)?;
                    let kwargs = pyo3::types::PyDict::new(py);
                    kwargs.set_item("role", "tokenizer")?;
                    let resolved = resolver.call((DEFAULT_TOKENIZER_TARGET,), Some(&kwargs))?;
                    Ok(resolved.str()?.to_str()?.to_owned())
                })
                .map_err(|e| {
                    exec_datafusion_err!(
                        "resolving managed tokenizer target {DEFAULT_TOKENIZER_TARGET:?}: {e} \
                         (check CHOWDER_ARTIFACT_SOURCE access or pass a local tokenizer.json path)"
                    )
                })?;
                Tokenizer::from_file(&tokenizer_file).map_err(|e| {
                    exec_datafusion_err!("loading tokenizer from {tokenizer_file:?}: {e}")
                })?
            }
        };
        Ok(Arc::new(loaded))
    })
}

/// The shared `(text [, path])` signature: 1 or 2 Utf8 args, `Stable` so CSE can dedup repeated calls.
fn token_signature() -> Signature {
    Signature::one_of(
        vec![
            TypeSignature::Exact(vec![DataType::Utf8]),
            TypeSignature::Exact(vec![DataType::Utf8, DataType::Utf8]),
        ],
        Volatility::Stable,
    )
}

/// The tokenizer path (2nd arg) — a constant string, or the default when omitted.
fn resolve_path(args: &[ColumnarValue]) -> DFResult<String> {
    match args.get(1) {
        None => Ok(DEFAULT_TOKENIZER.to_string()),
        Some(ColumnarValue::Scalar(sv)) => scalar_utf8(sv).ok_or_else(|| {
            exec_datafusion_err!(
                "the tokenizer path (2nd arg) must be a non-null constant string — an HF repo id \
                 like 'Qwen/Qwen3.5-0.8B', or a local tokenizer.json path"
            )
        }),
        Some(ColumnarValue::Array(_)) => Err(exec_datafusion_err!(
            "the tokenizer path (2nd arg) must be a constant string literal, not a column"
        )),
    }
}

/// The text column (1st arg) coerced to a `StringArray` (a scalar broadcast to the batch).
fn content_array(args: &ScalarFunctionArgs) -> DFResult<ArrayRef> {
    let value = args
        .args
        .first()
        .ok_or_else(|| exec_datafusion_err!("tokenize() takes (text[, tokenizer_path])"))?;
    let array = match value {
        ColumnarValue::Array(a) => a.clone(),
        ColumnarValue::Scalar(s) => s.to_array_of_size(args.number_rows)?,
    };
    arrow::compute::cast(&array, &DataType::Utf8)
        .map_err(|e| exec_datafusion_err!("tokenize(): text (1st arg) must be Utf8-coercible: {e}"))
}

fn scalar_utf8(sv: &ScalarValue) -> Option<String> {
    match sv {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(s.clone()),
        _ => None,
    }
}

/// The text → tokenizer → `Vec<Option<T>>` work shared by both UDFs: resolve the path, load
/// (cached), cast the content to Utf8, then encode every row (special tokens OFF), extracting `T`
/// from each `Encoding` (a null row → `None` → null output). Fanned across cores for a large batch,
/// serial for a small one; index-ordered, so the result is identical to a fully-serial build.
fn encode_rows<T, F>(args: &ScalarFunctionArgs, path: &str, extract: F) -> DFResult<Vec<Option<T>>>
where
    F: Fn(&Encoding) -> T + Sync,
    T: Send,
{
    let tk = load_tokenizer(path)?;
    let content = content_array(args)?;
    let content = content
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("cast to Utf8 yields a StringArray");
    let one = |i: usize| -> DFResult<Option<T>> {
        if content.is_null(i) {
            return Ok(None);
        }
        let enc = tk
            .encode(content.value(i), false)
            .map_err(|e| exec_datafusion_err!("tokenizing row {i} failed: {e}"))?;
        Ok(Some(extract(&enc)))
    };
    let n = content.len();
    if content.value_data().len() >= PARALLEL_MIN_BYTES {
        (0..n).into_par_iter().map(one).collect()
    } else {
        (0..n).map(one).collect()
    }
}

/// `tokenize(text [, 'hf/path'])` → the token surface strings as a `list<utf8>`.
pub(crate) struct TokenizeUdf {
    signature: Signature,
    return_type: DataType,
    /// Fallback counters for direct invocation outside a query context.
    progress: Arc<UdfProgress>,
}

impl TokenizeUdf {
    pub(crate) fn new(progress: Arc<UdfProgress>) -> Self {
        Self {
            signature: token_signature(),
            return_type: DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
            progress,
        }
    }
}

impl fmt::Debug for TokenizeUdf {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "TokenizeUdf")
    }
}

// DataFusion requires ScalarUDFImpl: Eq + Hash; identify by the unique function name.
impl PartialEq for TokenizeUdf {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for TokenizeUdf {}
impl std::hash::Hash for TokenizeUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        "tokenize".hash(state);
    }
}

impl ScalarUDFImpl for TokenizeUdf {
    fn name(&self) -> &str {
        "tokenize"
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
        Ok(self.return_type.clone())
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let path = resolve_path(&args.args)?;
        // Activate at the TOP (before the work) so this call site's bar shows at 0 immediately, even
        // for a single giant batch that won't bump `rows` until it finishes.
        let progress =
            crate::query_cancel::progress_from_config(&args.config_options, &self.progress);
        let counter = progress.activate(&format!("tokenize({path})"), None);
        let rows = encode_rows(&args, &path, |e| e.get_tokens().to_vec())?;
        // One progress tick PER BATCH (not per row): a shared atomic bumped inside the rayon map
        // would false-share across cores on this CPU-bound hot path. See src/udf_progress.rs.
        counter.add_rows(args.number_rows as u64);
        let mut builder = ListBuilder::new(StringBuilder::new());
        let (mut processed_tokens, mut token_observations) = (0_u64, 0_u64);
        for row in rows {
            match row {
                None => builder.append_null(),
                Some(tokens) => {
                    processed_tokens = processed_tokens.saturating_add(tokens.len() as u64);
                    token_observations = token_observations.saturating_add(1);
                    for t in &tokens {
                        builder.values().append_value(t);
                    }
                    builder.append(true);
                }
            }
        }
        counter.add_token_stats(processed_tokens, token_observations);
        Ok(ColumnarValue::Array(Arc::new(builder.finish())))
    }
}

/// `tokens(text [, 'hf/path'])` → the token COUNT as `int64`. Avoids building the list of token-surface strings,
/// so `WHERE tokens(content) < 2048` stays cheap on a big corpus.
pub(crate) struct TokensUdf {
    signature: Signature,
    /// Fallback counters for direct invocation outside a query context.
    progress: Arc<UdfProgress>,
}

impl TokensUdf {
    pub(crate) fn new(progress: Arc<UdfProgress>) -> Self {
        Self {
            signature: token_signature(),
            progress,
        }
    }
}

impl fmt::Debug for TokensUdf {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "TokensUdf")
    }
}

impl PartialEq for TokensUdf {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for TokensUdf {}
impl std::hash::Hash for TokensUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        "tokens".hash(state);
    }
}

impl ScalarUDFImpl for TokensUdf {
    fn name(&self) -> &str {
        "tokens"
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
        Ok(DataType::Int64)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let path = resolve_path(&args.args)?;
        let progress =
            crate::query_cancel::progress_from_config(&args.config_options, &self.progress);
        let counter = progress.activate(&format!("tokens({path})"), None);
        let rows = encode_rows(&args, &path, |e| e.len() as i64)?;
        // One progress tick per batch (see TokenizeUdf::invoke_with_args for the false-sharing note).
        counter.add_rows(args.number_rows as u64);
        let mut builder = Int64Builder::with_capacity(rows.len());
        let (mut processed_tokens, mut token_observations) = (0_u64, 0_u64);
        for row in rows {
            match row {
                None => builder.append_null(),
                Some(count) => {
                    processed_tokens = processed_tokens.saturating_add(count as u64);
                    token_observations = token_observations.saturating_add(1);
                    builder.append_value(count);
                }
            }
        }
        counter.add_token_stats(processed_tokens, token_observations);
        Ok(ColumnarValue::Array(Arc::new(builder.finish())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    // A minimal whitespace WordLevel tokenizer.json (mirrors tests/engine/test_tokenize.py) — parses
    // via `Tokenizer::from_file` offline, no network.
    const TINY_TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,
        "added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
        "post_processor":null,"decoder":null,
        "model":{"type":"WordLevel","vocab":{"hello":0,"world":1,"[UNK]":2},"unk_token":"[UNK]"}}"#;

    #[test]
    fn managed_default_has_stable_catalog_target() {
        assert_eq!(DEFAULT_TOKENIZER, "Qwen/Qwen3.5-0.8B");
        assert_eq!(DEFAULT_TOKENIZER_TARGET, "tokenizer.default");
    }

    /// N threads cold-loading the SAME tokenizer path at once must all get the SAME `Arc` — proof the
    /// tokenizer deserialized ONCE (single-flight), not once per thread. Guards the thundering-herd
    /// regression: round-robin fanning to `target_partitions` had every partition load the same 31 MB
    /// tokenizer on the first batch (~14 s cold). The pre-fix code returned each cold caller its OWN
    /// freshly built `Arc`, so this `ptr_eq` check would fail; single-flight makes it hold.
    #[test]
    fn concurrent_cold_load_is_single_flight() {
        let path = std::env::temp_dir().join(format!("chowder_sf_{}.json", std::process::id()));
        std::fs::write(&path, TINY_TOKENIZER).expect("write tokenizer fixture");
        let path_str = path.to_str().expect("utf8 temp path").to_string();

        const N: usize = 8;
        let barrier = Arc::new(Barrier::new(N));
        let handles: Vec<_> = (0..N)
            .map(|_| {
                let (b, p) = (barrier.clone(), path_str.clone());
                thread::spawn(move || {
                    b.wait();
                    load_tokenizer(&p).expect("tokenizer loads")
                })
            })
            .collect();
        let arcs: Vec<Arc<Tokenizer>> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        for other in &arcs[1..] {
            assert!(
                Arc::ptr_eq(&arcs[0], other),
                "concurrent cold loads returned distinct tokenizers — single-flight regressed"
            );
        }
        std::fs::remove_file(&path).ok();
    }
}
