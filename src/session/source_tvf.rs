//! Table-valued source functions, native listing resolution, and bare-path routing.

use super::ai_udf::literal_string;
use std::fmt;
use std::sync::Arc;

use datafusion::catalog::{
    MemorySchemaProvider, SchemaProvider, Session, TableFunctionImpl, TableProvider,
};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::logical_expr::Expr;
use datafusion::scalar::ScalarValue;

use async_trait::async_trait;
use futures::TryStreamExt;
use object_store::{Error as StoreError, ObjectMeta, ObjectStoreExt};
use pyo3::prelude::*;
use tokio::runtime::Handle;
use url::Url;

use crate::PyGenProvider;

pub(super) struct PyProviderTableFn {
    pub(super) source: Arc<SourceBuilder>,
    pub(super) kind: &'static str,
    pub(super) name: &'static str,
}

impl fmt::Debug for PyProviderTableFn {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "PyProviderTableFn")
    }
}

/// Build a Python-backed processing provider through make(kind, glob, window_s=None).
/// Explicit processing TVFs and bare-path routing share this helper. SourceBuilder separately
/// selects native file/MCAP providers; those do not all use PyGenExec. See resolve_source_kind.
fn build_source_provider(
    registry: &Py<PyAny>,
    kind: &str,
    glob: &str,
    window_s: Option<f64>,
) -> DFResult<PyGenProvider> {
    Python::attach(|py| -> PyResult<PyGenProvider> {
        // `window_s` is read_videos/read_audio's optional sampling-window arg in seconds (None → the
        // Python default); it's passed to every kind but ignored by document/image `make`.
        let obj = registry
            .bind(py)
            .call_method1("make", (kind, glob, window_s))?;
        // downcast to the pyclass + clone (PyGenProvider: Clone) — avoids the
        // `from_py_object`-derived FromPyObject whose Error type isn't PyErr.
        Ok(obj.cast::<PyGenProvider>()?.borrow().clone())
    })
    .map_err(|e| exec_datafusion_err!("{kind} source provider build failed for {glob:?}: {e}"))
}

/// An optional constant numeric literal (any int/float variant) as `f64` — for the read_videos /
/// read_audio optional `window_s` argument. `None` for a null or non-numeric expression.
fn literal_f64(expr: &Expr) -> Option<f64> {
    let Expr::Literal(sv, _) = expr else {
        return None;
    };
    match sv {
        ScalarValue::Float64(Some(v)) => Some(*v),
        ScalarValue::Float32(Some(v)) => Some(*v as f64),
        ScalarValue::Int64(Some(v)) => Some(*v as f64),
        ScalarValue::Int32(Some(v)) => Some(*v as f64),
        ScalarValue::Int16(Some(v)) => Some(*v as f64),
        ScalarValue::Int8(Some(v)) => Some(*v as f64),
        ScalarValue::UInt64(Some(v)) => Some(*v as f64),
        ScalarValue::UInt32(Some(v)) => Some(*v as f64),
        _ => None,
    }
}

/// The SINGLE source-provider builder, shared by every source surface (the `read_*(glob)` table
/// functions AND the bare-path `FROM '/docs/*.pdf'` schema provider) so a kind's forms can't
/// diverge. Structured formats use DataFusion file sources; text and MCAP have native
/// fixed-schema providers; every other kind uses the Python registry's streaming provider.
///
/// Sources are read by the client in every execution mode: a remote engine moves *compute*
/// (document parsing, media decoding and transcription, the AI faces) to a server through the
/// client-owned source paths, never the act of reading a source. See
/// src/flight/mod.rs, "Media and document sources".
#[derive(Debug)]
pub(super) struct SourceBuilder {
    /// The Python source registry: `make(kind, glob, window_s) -> PyGenProvider` + `resolve_kind(name)`.
    /// Supplies semantic source factories and bare-path kind resolution; native file
    /// providers bypass its producer factory.
    pub(super) registry: Arc<crate::DeferredPy>,
    /// Handle to the dedicated inference runtime, for `read_json`'s DataFusion-native schema
    /// inference: `provider` runs at plan time INSIDE the query `block_on`, so it spawns the async
    /// `infer_schema` here + blocks a channel rather than nesting a `block_on`.
    pub(super) infer_handle: Handle,
    /// The session's `RuntimeEnv` (its object-store registry), so `read_json`'s inference state
    /// reads through the same stores a scan would.
    pub(super) runtime_env: Arc<RuntimeEnv>,
    /// Parquet schemas this engine already inferred, reused while their files are unchanged.
    pub(super) parquet_schemas: Arc<crate::tabular_source::ParquetSchemaMemo>,
}

impl SourceBuilder {
    /// Resolve one provider for either SQL source spelling. Media sampling `window_s` reaches the
    /// shared registry.
    fn provider(
        &self,
        kind: &str,
        glob: &str,
        window_s: Option<f64>,
    ) -> DFResult<Arc<dyn TableProvider>> {
        // Native file TVFs (see `NATIVE_TVFS`) bypass the Python producer registry. Text uses
        // Chowder's fixed-schema, projection-aware line source; JSON/CSV/Parquet use DataFusion
        // formats; MCAP uses its indexed message-grain provider.
        if is_native_tvf_kind(kind) {
            if kind == "mcap" {
                return build_native_mcap_table(&self.registry, glob);
            }
            return build_native_listing_table(
                &self.infer_handle,
                self.runtime_env.clone(),
                Arc::clone(&self.parquet_schemas),
                &self.registry,
                kind,
                glob,
            );
        }
        Ok(Arc::new(build_source_provider(
            &self.registry,
            kind,
            glob,
            window_s,
        )?))
    }
}

/// Native file TVFs — `(source kind, SQL function name)`. The SINGLE owner of which source kinds
/// bypass the Python producer registry. The registration loop and `SourceBuilder::provider` consume
/// this list; each kind then selects its native builder or DataFusion format. Keep it in lockstep
/// with Python's `EXTS_BY_KIND`, `READ_FN_BY_KIND`, and `NATIVE_KINDS`.
pub(crate) const NATIVE_TVFS: &[(&str, &str)] = &[
    ("text", "read_text"),
    ("json", "read_json"),
    ("csv", "read_csv"),
    ("parquet", "read_parquet"),
    ("mcap", "read_mcap"),
];

/// Whether a source `kind` has a Rust-native file provider.
fn is_native_tvf_kind(kind: &str) -> bool {
    NATIVE_TVFS.iter().any(|&(k, _)| k == kind)
}

/// The single `format name → DataFusion FileFormat` authority — shared by the native TVF builder
/// (`build_native_listing_table`, `json`/`csv`/`parquet`) and `register_listing` (`parquet`/`csv`/
/// `json`/`arrow`), so the two can't drift on format construction. `csv` sets `has_header(true)` explicitly
/// (first row = column names, the pandas/polars default) — the one place header semantics live. An
/// unrecognized name is a caller error.
pub(super) fn native_file_format(
    name: &str,
) -> DFResult<Arc<dyn datafusion::datasource::file_format::FileFormat>> {
    use datafusion::datasource::file_format::arrow::ArrowFormat;
    use datafusion::datasource::file_format::csv::CsvFormat;
    use datafusion::datasource::file_format::json::JsonFormat;
    use datafusion::datasource::file_format::parquet::ParquetFormat;
    Ok(match name {
        "parquet" => Arc::new(ParquetFormat::default()),
        "csv" => Arc::new(CsvFormat::default().with_has_header(true)),
        "json" => Arc::new(JsonFormat::default()),
        "arrow" => Arc::new(ArrowFormat),
        other => return Err(exec_datafusion_err!("unsupported file format {other:?}")),
    })
}

/// Build a DataFusion-native tabular source (`read_json` / `read_csv` / `read_parquet`): a
/// scan using the `kind`'s `FileFormat`. Schema is INFERRED — each JSON key / CSV column
/// / Parquet column becomes a typed column (json: nested objects/arrays → struct/list columns too;
/// parquet: the file's own typed schema) — and projection, predicate, and `LIMIT` pushdown all come
/// from the engine (parquet additionally prunes row groups by its statistics — free predicate
/// pushdown json/csv can't get). There is no custom parsing: `.json`/`.jsonl` are both read as NDJSON
/// (DataFusion's convention — one JSON value per line); a `.csv` file's first row is its header.
///
/// Inference is async (it reads the files through `object_store`), but this runs at PLAN time,
/// INSIDE the query runtime's `block_on` (`TableFunctionImpl::call` / the bare-path resolver both
/// call it) — so nesting a `block_on` here would panic. We spawn `infer_schema` onto the dedicated
/// inference runtime and block a channel for the result: the same sync→async bridge the bare AI UDF
/// uses (`PyScalarUdf::invoke_rust`), robust on any worker count.
///
/// `hf://` (datasets + buckets) is not an `object_store` scheme, so its files are resolved to their
/// `https://huggingface.co/.../resolve/…` URLs via `HfFileSystem` (the Python registry's
/// `resolve_hf_source` — HF's own robust client does enumeration/auth/revisions, never reimplemented)
/// and read through the native http store (registered by `_register_native_source_stores`). Everything
/// downstream — schema inference, streaming, pushdown — is identical to a local / s3 read.
fn build_native_listing_table(
    infer_handle: &Handle,
    runtime_env: Arc<RuntimeEnv>,
    parquet_schemas: Arc<crate::tabular_source::ParquetSchemaMemo>,
    registry: &Py<PyAny>,
    kind: &str,
    glob: &str,
) -> DFResult<Arc<dyn TableProvider>> {
    use datafusion::arrow::datatypes::Schema;
    use datafusion::datasource::listing::ListingOptions;
    use datafusion::datasource::MemTable;

    if kind == "text" {
        return build_native_text_table(registry, glob);
    }

    let file_format = native_file_format(kind)?;
    let fn_name = format!("read_{kind}");

    let empty_table = || -> DFResult<Arc<dyn TableProvider>> {
        // No match → a 0-column, 0-row table (a schemaless source has no columns to advertise). One
        // EMPTY partition (`vec![vec![]]`) — MemTable rejects zero partitions.
        Ok(Arc::new(MemTable::try_new(
            Arc::new(Schema::empty()),
            vec![vec![]],
        )?))
    };

    let ResolvedNativeSource { urls, is_hf, .. } =
        resolve_native_source_urls(registry, kind, &fn_name, glob)?;
    if urls.is_empty() {
        return empty_table();
    }

    // Explicit files/globs select their own files. Bare directories get format-specific
    // discovery below; a global extension filter would change explicit selections and cannot
    // represent both `.json` and `.jsonl`.
    let options = ListingOptions::new(file_format).with_file_extension("");
    let kind = kind.to_owned();
    let source = glob.to_owned();

    // A default session state sharing the ctx's RuntimeEnv sees the same object stores a scan would.
    let state = SessionStateBuilder::new()
        .with_runtime_env(runtime_env)
        .with_default_features()
        .build();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let cancellation = crate::query_cancel::current();
    // Carry this execution's bindings onto the independent inference runtime.
    let state = match &cancellation {
        Some(query) => super::prepare_query_state(state, query),
        None => state,
    };
    let task = infer_handle.spawn(async move {
        let out = infer_native_tabular_table(
            &state,
            &kind,
            &source,
            urls,
            !is_hf,
            options,
            &parquet_schemas,
        )
        .await;
        let _ = tx.send(out);
    });
    let inferred =
        match crate::query_cancel::recv_planning_interruptible(&rx, cancellation.as_ref()) {
            Ok(crate::query_cancel::InterruptibleRecv::Ready(inferred)) => inferred,
            Ok(crate::query_cancel::InterruptibleRecv::Cancelled) => {
                task.abort();
                let marker = crate::query_cancel::marker_for_cancelled(cancellation.as_ref());
                return Err(exec_datafusion_err!(
                    "{marker}: {fn_name} schema inference cancelled"
                ));
            }
            Ok(crate::query_cancel::InterruptibleRecv::Disconnected) => {
                task.abort();
                return Err(exec_datafusion_err!(
                    "{fn_name}: schema-inference channel closed"
                ));
            }
            Err(error) => {
                task.abort();
                let marker = crate::query_cancel::marker_for_cancelled(cancellation.as_ref());
                return Err(exec_datafusion_err!("{marker}: {error}"));
            }
        }
        .map_err(|e| exec_datafusion_err!("{fn_name}: reading {glob:?} failed: {e}"))?;

    match inferred {
        Some(table) => Ok(table),
        None => empty_table(),
    }
}

async fn infer_native_tabular_table(
    state: &datafusion::execution::SessionState,
    kind: &str,
    source_input: &str,
    urls: Vec<datafusion::datasource::listing::ListingTableUrl>,
    check_glob: bool,
    options: datafusion::datasource::listing::ListingOptions,
    parquet_schemas: &crate::tabular_source::ParquetSchemaMemo,
) -> DFResult<Option<Arc<dyn TableProvider>>> {
    use datafusion::datasource::file_format::parquet::ParquetFormat;
    use datafusion::datasource::listing::{ListingTable, ListingTableConfig};

    if check_glob {
        let url = &urls[0]; // Non-HF resolution returns one URL.
        let (source, mut files) = TabularSource::bind(state, kind, url.clone()).await?;
        files.retain(|file| file.size > 0);
        // With no matching non-empty files, return an empty table. Invalid data still fails inference.
        if files.is_empty() {
            return Ok(None);
        }
        let schema = match options.format.downcast_ref::<ParquetFormat>() {
            // Through the footer cache that statistics and scans use, so each footer is read once.
            Some(parquet) => {
                crate::tabular_source::infer_parquet_schema(
                    state,
                    parquet,
                    &url.object_store(),
                    files,
                    parquet_schemas,
                )
                .await?
            }
            None => {
                let store = crate::source_stores::execution_store(state, &url.object_store())?;
                options.format.infer_schema(state, &store, &files).await?
            }
        };
        // Keep the original selector, including any glob suffix or Azure alias.
        // HTTP userinfo and query parameters may carry credentials.
        let display_source = if matches!(url.scheme(), "http" | "https") {
            format!(
                "{}://{}",
                url.scheme(),
                &url.get_url()[url::Position::BeforeHost..url::Position::AfterPath]
            )
        } else {
            source_input.to_owned()
        };
        let discovery_context = format!("read_{kind}('{}')", display_source.replace('\'', "''"));
        return Ok(Some(Arc::new(crate::tabular_source::TabularTable::new(
            schema,
            source,
            options.format,
            options.target_partitions,
            discovery_context,
        ))));
    }
    let config = ListingTableConfig::new_with_multi_paths(urls).with_listing_options(options);
    Ok(Some(Arc::new(ListingTable::try_new(
        config.infer_schema(state).await?,
    )?)))
}

#[derive(Debug)]
pub(crate) struct TabularSource {
    pub(crate) url: ListingTableUrl,
    extensions: Option<&'static [&'static str]>,
}

impl TabularSource {
    async fn bind(
        state: &dyn Session,
        kind: &str,
        url: ListingTableUrl,
    ) -> DFResult<(Self, Vec<ObjectMeta>)> {
        let extensions = native_directory_extensions(kind)?;
        let mut source = Self {
            url,
            extensions: None,
        };
        let mut require_prefix = false;
        if source.url.get_glob().is_none() {
            let url = &source.url;
            if !url.is_collection() {
                let store = crate::source_stores::execution_store(state, &url.object_store())?;
                match store.head(url.prefix()).await {
                    Ok(file) => return Ok((source, vec![file])),
                    Err(StoreError::NotFound { .. }) => {}
                    Err(error) => return Err(error.into()),
                }
                let not_found = || exec_datafusion_err!("file not found: {}", url.prefix());
                require_prefix = match url.scheme() {
                    "http" | "https" => return Err(not_found()),
                    "file" => {
                        // A file URI can name an empty directory without a trailing slash.
                        let path = url.get_url().to_file_path().map_err(|()| {
                            exec_datafusion_err!("invalid local file URL: {}", url.prefix())
                        })?;
                        match tokio::fs::metadata(path).await {
                            Ok(metadata) if metadata.is_dir() => false,
                            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                                return Err(error.into());
                            }
                            _ => return Err(not_found()),
                        }
                    }
                    _ => true,
                };
            }
            source.extensions = Some(extensions);
        }
        let files =
            list_native_tabular_files(state, &source.url, source.extensions, require_prefix)
                .await?;
        Ok((source, files))
    }

    pub(crate) async fn discover(&self, state: &dyn Session) -> DFResult<Vec<ObjectMeta>> {
        let url = &self.url;
        if self.extensions.is_none() && url.get_glob().is_none() {
            let store = crate::source_stores::execution_store(state, &url.object_store())?;
            return match store.head(url.prefix()).await {
                Ok(file) if file.size > 0 => Ok(vec![file]),
                Ok(_) => Ok(Vec::new()),
                Err(StoreError::NotFound { path, .. }) => {
                    Err(exec_datafusion_err!("file not found: {path}"))
                }
                Err(error) => Err(error.into()),
            };
        }

        list_native_tabular_files(state, url, self.extensions, false).await
    }
}

fn native_directory_extensions(kind: &str) -> DFResult<&'static [&'static str]> {
    // Keep directory extensions in sync with Python's _source_kinds.py.
    Ok(match kind {
        "csv" => &["csv"],
        "json" => &["json", "jsonl"],
        "parquet" => &["parquet"],
        other => {
            return Err(exec_datafusion_err!(
                "unsupported tabular source kind {other:?}"
            ))
        }
    })
}

async fn list_native_tabular_files(
    state: &dyn Session,
    url: &ListingTableUrl,
    directory_extensions: Option<&[&str]>,
    require_prefix: bool,
) -> DFResult<Vec<ObjectMeta>> {
    let store = crate::source_stores::execution_store(state, &url.object_store())?;
    // List directly so both inference and execution see fresh object metadata.
    let glob_options = glob::MatchOptions {
        require_literal_separator: true,
        ..glob::MatchOptions::new()
    };
    let mut files = store.list(Some(url.prefix()));
    let mut metadata = Vec::new();
    let mut prefix_exists = false;
    while let Some(file) = files.try_next().await? {
        // A zero-byte directory marker or a file of another format still proves the prefix exists.
        prefix_exists = true;
        if file.size == 0 {
            continue;
        }
        let Some(relative) = file.location.as_ref().strip_prefix(url.prefix().as_ref()) else {
            continue;
        };
        let relative = if url.prefix().is_root() || relative.is_empty() {
            relative
        } else {
            let Some(relative) = relative.strip_prefix('/') else {
                continue;
            };
            relative
        };
        // Visibility is relative to the selected directory or literal glob prefix.
        let (directories, filename) = relative.rsplit_once('/').unwrap_or(("", relative));
        if filename.starts_with('.')
            || directories
                .split('/')
                .any(|part| part.starts_with('.') || (part.starts_with('_') && !part.contains('=')))
        {
            continue;
        }
        if let Some(pattern) = url.get_glob() {
            if filename.is_empty() {
                continue;
            }
            if pattern.matches_with(relative, glob_options) {
                metadata.push(file);
                continue;
            }
            // Preserve implicit traversal when the pattern skips Hive partition folders.
            let mut segments = directories.split_terminator('/').collect::<Vec<_>>();
            let folder_count = segments.len();
            segments.retain(|segment| !segment.contains('='));
            if segments.len() == folder_count {
                continue;
            }
            segments.push(filename);
            if pattern.matches_with(&segments.join("/"), glob_options) {
                metadata.push(file);
            }
            continue;
        }
        let Some(extensions) = directory_extensions else {
            metadata.push(file);
            continue;
        };
        if !file.location.extension().is_some_and(|extension| {
            extensions
                .iter()
                .any(|allowed| extension.eq_ignore_ascii_case(allowed))
        }) {
            continue;
        }
        metadata.push(file);
    }
    if require_prefix && !prefix_exists {
        return Err(exec_datafusion_err!("file not found: {}", url.prefix()));
    }
    Ok(metadata)
}

struct ResolvedNativeSource {
    urls: Vec<datafusion::datasource::listing::ListingTableUrl>,
    is_hf: bool,
    display_prefix: Option<String>,
}

/// HF returns concrete HTTPS files. Azure's fully qualified aliases use the same
/// normalization here and during object store registration.
fn resolve_native_source_urls(
    registry: &Py<PyAny>,
    kind: &str,
    fn_name: &str,
    glob: &str,
) -> DFResult<ResolvedNativeSource> {
    let parse_url = |url: &str| {
        parse_native_listing_url(url)
            .map_err(|error| exec_datafusion_err!("{fn_name}: bad path {url:?}: {error}"))
    };
    if glob.starts_with("hf://") {
        let urls = resolve_hf_source(registry, kind, glob)?
            .iter()
            .map(|url| parse_url(url))
            .collect::<DFResult<_>>()?;
        return Ok(ResolvedNativeSource {
            urls,
            is_hf: true,
            display_prefix: None,
        });
    }

    let rewrite = if glob.starts_with("az://") || glob.starts_with("azure://") {
        Python::attach(|py| -> PyResult<Option<(String, String)>> {
            registry
                .bind(py)
                .call_method1("normalize_azure_source", (glob,))?
                .extract()
        })
        .map_err(|error| {
            exec_datafusion_err!("{fn_name}: Azure source resolution failed: {error}")
        })?
    } else {
        None
    };
    let (scan_url, display_prefix) = match &rewrite {
        Some((scan_url, prefix)) => (scan_url.as_str(), Some(prefix.clone())),
        None => (glob, None),
    };
    Ok(ResolvedNativeSource {
        urls: vec![parse_url(scan_url)?],
        is_hf: false,
        display_prefix,
    })
}

/// DataFusion's `ListingTableUrl::parse` intentionally recognizes globs only in filesystem paths.
/// Split the path portion of scheme-bearing URLs ourselves, leaving credentials/query parameters
/// untouched, and construct the URL with DataFusion's public prefix + pattern API.  Object-store
/// listing then sees `s3://bucket/logs/` plus `**/*.mcap`, rather than a literal `*` in the key.
fn parse_native_listing_url(
    source: &str,
) -> DFResult<datafusion::datasource::listing::ListingTableUrl> {
    use datafusion::datasource::listing::ListingTableUrl;

    let Ok(mut url) = Url::parse(source) else {
        return ListingTableUrl::parse(source);
    };
    if matches!(url.scheme(), "http" | "https") {
        return ListingTableUrl::try_new(url, None);
    }
    let Some((prefix, pattern)) = split_url_glob(url.path()) else {
        return ListingTableUrl::parse(source);
    };
    // `Url::path()` is percent-encoded. ListingTableUrl decodes its prefix into object_store::Path,
    // so decode both halves before setting the URL and compiling the glob or spaces/Unicode in a
    // directory or wildcard-bearing filename silently mismatch the decoded object keys.
    let prefix = percent_encoding::percent_decode_str(prefix)
        .decode_utf8()
        .map_err(|error| datafusion::common::DataFusionError::External(Box::new(error)))?
        .into_owned();
    let pattern = decode_url_glob_pattern(pattern)?;
    let pattern = glob::Pattern::new(&pattern)
        .map_err(|error| datafusion::common::DataFusionError::External(Box::new(error)))?;
    url.set_path(&prefix);
    ListingTableUrl::try_new(url, Some(pattern))
}

/// Decode percent-encoded URL pattern text while preserving encoded glob metacharacters as
/// literals. Raw `*`/`[` remain syntax; `%2A`/`%5B` address object keys containing those bytes.
fn decode_url_glob_pattern(encoded: &str) -> DFResult<String> {
    let bytes = encoded.as_bytes();
    let mut decoded = String::with_capacity(encoded.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let start = index;
            while index + 2 < bytes.len()
                && bytes[index] == b'%'
                && bytes[index + 1].is_ascii_hexdigit()
                && bytes[index + 2].is_ascii_hexdigit()
            {
                index += 3;
            }
            if index > start {
                let literal = percent_encoding::percent_decode_str(&encoded[start..index])
                    .decode_utf8()
                    .map_err(|error| {
                        datafusion::common::DataFusionError::External(Box::new(error))
                    })?;
                decoded.push_str(&glob::Pattern::escape(&literal));
                continue;
            }
        }
        let character = encoded[index..]
            .chars()
            .next()
            .expect("index remains on a UTF-8 boundary");
        decoded.push(character);
        index += character.len_utf8();
    }
    Ok(decoded)
}

/// Return the longest directory prefix before the first URL path segment containing a glob.
/// `?` is excluded because the URL grammar reserves it for query parameters; `*` and `[` cover
/// ordinary and recursive object-store patterns without mistaking signed-URL queries for globs.
fn split_url_glob(path: &str) -> Option<(&str, &str)> {
    let wildcard = path
        .char_indices()
        .find_map(|(index, character)| matches!(character, '*' | '[').then_some(index))?;
    let separator = path[..wildcard].rfind('/')?;
    Some(path.split_at(separator + 1))
}

/// Build the custom Rust-native MCAP provider.  Its schema is fixed, so unlike JSON/CSV it performs
/// no native schema-inference I/O; HF URL resolution can still list/authenticate
/// through the Python client during construction; file listing and footer/chunk reads remain lazy in `McapTable::scan/execute`.
fn build_native_mcap_table(registry: &Py<PyAny>, glob: &str) -> DFResult<Arc<dyn TableProvider>> {
    let ResolvedNativeSource {
        urls,
        display_prefix,
        ..
    } = resolve_native_source_urls(registry, "mcap", "read_mcap", glob)?;
    Ok(Arc::new(
        crate::mcap::McapTable::new(urls).with_source_prefix(display_prefix),
    ))
}

/// Discovered text source: (scan URL, display source, size, ETag, version, last-modified-ns).
type ResolvedTextSource = (
    String,
    String,
    u64,
    Option<String>,
    Option<String>,
    Option<u64>,
);

/// Build the fixed-schema native `read_text` table.
///
/// Python retains only file discovery here: it returns exact
/// `(scan URL, display source, size, ETag, version, last-modified-ns)` tuples so recursive
/// directory filtering, URI spelling, and source identity stay intact.
/// DataFusion owns every byte read, line decode, projection, LIMIT, and physical repartitioning
/// decision.
///
/// Discovery runs on a registered OS worker. Planning is already inside the session's Tokio runtime,
/// while remote discovery uses `RemoteSource`'s synchronous bridge; invoking that bridge directly
/// here would try to start a runtime from within a runtime. The worker has no ambient Tokio
/// context, inherits query cancellation, and stays owned by the shared finalization registry
/// if the caller cancels before a non-cooperative callback returns.
fn build_native_text_table(registry: &Py<PyAny>, glob: &str) -> DFResult<Arc<dyn TableProvider>> {
    use std::collections::HashMap;

    use datafusion::datasource::listing::ListingTableUrl;
    use datafusion::datasource::MemTable;
    use datafusion_datasource::PartitionedFile;

    let registry = Python::attach(|py| registry.clone_ref(py));
    let discovery_glob = glob.to_owned();
    let cancellation = crate::query_cancel::current();
    let worker_cancel = cancellation.clone();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    crate::pipeline_rt::spawn_query_worker(
        std::thread::Builder::new().name("chowder-text-discovery".into()),
        cancellation.clone(),
        move || {
            let result = Python::attach(|py| -> PyResult<Vec<ResolvedTextSource>> {
                let scope = worker_cancel
                    .map(|token| crate::python_bridge::PythonQueryCancel::new(py, token))
                    .transpose()?;
                crate::python_bridge::with_python_query_cancel(py, scope.as_ref(), || {
                    registry
                        .bind(py)
                        .call_method1("resolve_text_source", (&discovery_glob,))?
                        .extract()
                })
            });
            let _ = tx.send(result);
        },
    )
    .map_err(|error| exec_datafusion_err!("read_text: cannot start source discovery: {error}"))?;
    let resolved =
        match crate::query_cancel::recv_planning_interruptible(&rx, cancellation.as_ref()) {
            Ok(crate::query_cancel::InterruptibleRecv::Ready(result)) => result,
            Ok(crate::query_cancel::InterruptibleRecv::Cancelled) => {
                let marker = crate::query_cancel::marker_for_cancelled(cancellation.as_ref());
                return Err(exec_datafusion_err!(
                    "{marker}: read_text discovery cancelled"
                ));
            }
            Ok(crate::query_cancel::InterruptibleRecv::Disconnected) => {
                return Err(exec_datafusion_err!(
                    "read_text: source-discovery worker disconnected"
                ));
            }
            Err(error) => return Err(exec_datafusion_err!("read_text discovery: {error}")),
        }
        .map_err(|e| {
            exec_datafusion_err!("read_text: source resolution failed for {glob:?}: {e}")
        })?;

    let schema = crate::text_source::text_schema();
    if resolved.is_empty() {
        return Ok(Arc::new(MemTable::try_new(schema, vec![vec![]])?));
    }

    let mut display_sources = HashMap::with_capacity(resolved.len());
    let mut files = Vec::with_capacity(resolved.len());
    let mut object_store = None;
    for (scan_url, display_source, size, e_tag, version, last_modified_ns) in resolved {
        let url = ListingTableUrl::parse(&scan_url)
            .map_err(|e| exec_datafusion_err!("read_text: bad path {scan_url:?}: {e}"))?;
        let this_store = url.object_store();
        if let Some(expected) = &object_store {
            if expected != &this_store {
                return Err(exec_datafusion_err!(
                    "read_text: one scan cannot span object stores {expected} and {this_store}"
                ));
            }
        }
        object_store = Some(this_store);
        display_sources.insert(url.prefix().as_ref().to_string(), display_source);
        let mut file = PartitionedFile::new(url.prefix().as_ref(), size);
        if matches!(url.get_url().scheme(), "http" | "https") {
            // The HTTP store escapes the parsed key when it builds the request URL.
            file.object_meta.location = url.prefix().clone();
        }
        file.object_meta.e_tag = e_tag;
        file.object_meta.version = version;
        if let Some(ns) = last_modified_ns {
            let modified = std::time::SystemTime::UNIX_EPOCH
                .checked_add(std::time::Duration::from_nanos(ns))
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "read_text: last-modified timestamp overflows for {scan_url:?}"
                    )
                })?;
            file.object_meta.last_modified = modified.into();
        }
        files.push(file);
    }

    Ok(Arc::new(crate::text_source::TextTable::new(
        object_store.expect("non-empty resolved text source has an object store"),
        files,
        display_sources,
    )))
}

/// Resolve a `hf://` glob to its files' https resolve URLs via the Python registry
/// (`HfFileSystem` — HF's own client does the enumeration/auth). Called at plan time with the GIL.
fn resolve_hf_source(registry: &Py<PyAny>, kind: &str, glob: &str) -> DFResult<Vec<String>> {
    Python::attach(|py| -> PyResult<Vec<String>> {
        registry
            .bind(py)
            .call_method1("resolve_hf_source", (kind, glob))?
            .extract()
    })
    .map_err(|e| exec_datafusion_err!("read_{kind}: hf resolution failed for {glob:?}: {e}"))
}

/// Inspect only the URL path so signed query strings can contain glob characters.
fn validate_http_source(source: &str) -> DFResult<()> {
    let Some(url) = source
        .strip_prefix("https://")
        .or_else(|| source.strip_prefix("http://"))
    else {
        return Ok(());
    };
    let authority_and_path = url.split(['?', '#']).next().unwrap_or_default();
    let path = authority_and_path
        .split_once('/')
        .map_or("", |(_, path)| path);
    if path.is_empty() || path.ends_with('/') || path.contains('*') {
        return Err(exec_datafusion_err!(
            "HTTP sources must be a URL to a single file; globs and directories aren't supported over HTTP"
        ));
    }
    Ok(())
}

impl TableFunctionImpl for PyProviderTableFn {
    fn call(&self, args: &[Expr]) -> DFResult<Arc<dyn TableProvider>> {
        let string_glob = |e: &Expr| {
            literal_string(e)
                .ok_or_else(|| exec_datafusion_err!("{} expects a constant string glob", self.name))
        };
        // read_videos / read_audio take an optional sampling window (seconds per row);
        // the other sources take only the glob.
        let takes_window = matches!(self.kind, "video" | "audio");
        let (glob, window_s) = match args {
            [one] => (string_glob(one)?, None),
            [g, f] if takes_window => {
                let window_s = literal_f64(f).ok_or_else(|| {
                    exec_datafusion_err!("{} window_s must be a constant number", self.name)
                })?;
                (string_glob(g)?, Some(window_s))
            }
            _ if takes_window => {
                return Err(exec_datafusion_err!(
                    "{} expects (glob) or (glob, window_s)",
                    self.name
                ))
            }
            _ => {
                return Err(exec_datafusion_err!(
                    "{} expects exactly one argument (the glob)",
                    self.name
                ))
            }
        };
        validate_http_source(&glob)?;
        self.source.provider(self.kind, &glob, window_s)
    }
}

/// Ask the Python source registry which source KIND a bare table-reference name denotes
/// (`SELECT * FROM '/imgs/*.jpg'`), by extension: `Some("image")` / `Some("document")`, or `None`
/// for an ordinary name (`FROM orders`, or a typo) which then falls through to a normal
/// "table not found" instead of being silently globbed. This is the one bit of bare-path policy;
/// it lives in Python (`resolve_source_kind`) so the extension→kind map is single-sourced with the
/// `make` builder, and it takes only the name string (no caller-frame access), so it avoids the
/// planning-time frame/GIL hazard `_engine.py` documents.
///
/// A path-shaped name with no recognized extension is AMBIGUOUS (a folder/glob may hold any kind):
/// `resolve_kind` raises a clear, user-facing `ValueError` naming the explicit source functions.
/// Surface that message verbatim (it is already the guidance the user needs) rather than wrapping
/// it — this is the `SELECT * FROM '/dir/'` "which reader did you mean?" error.
fn resolve_source_kind(registry: &Py<PyAny>, name: &str) -> DFResult<Option<String>> {
    Python::attach(|py| -> PyResult<Option<String>> {
        registry
            .bind(py)
            .call_method1("resolve_kind", (name,))?
            .extract()
    })
    .map_err(|e| {
        Python::attach(|py| {
            let msg = e
                .value(py)
                .str()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| e.to_string());
            exec_datafusion_err!("{msg}")
        })
    })
}

/// A `SchemaProvider` that adds the bare-path convenience on top of a normal in-memory
/// schema. DataFusion's catalog calls `table(name)` for any reference not already
/// registered (its canonical dynamic-resolution / "replacement scan" hook), so:
///   - registered tables — in-scope DataFrames (leased), `register_listing`/`register_table`
///     — resolve from the inner `MemorySchemaProvider` and ALWAYS win;
///   - a leftover **path/glob** name (`SELECT * FROM '/docs/*.pdf'` or `'/imgs/*.jpg'`) is routed
///     by `resolve_source_kind` to its source kind, then built through the SAME `SourceBuilder` as the
///     matching table function (`read_documents`/`read_images`/…) — so the bare-path form and the
///     explicit function produce an identical scan (streaming, the `RowBudget`+LIMIT pushdown, and
///     `AiFilterExec` all apply unchanged);
///   - anything else returns `None` → ordinary "table not found".
///
/// `source` is the same [`SourceBuilder`] the table functions use, queried with the name string alone
/// (no caller-frame access), so this avoids the planning-time frame/GIL hazard that made `_engine.py`
/// pre-resolve in-scope tables in Python — see its `_autocapture_scope` note.
#[derive(Debug)]
pub(super) struct GlobSchemaProvider {
    pub(super) inner: Arc<MemorySchemaProvider>,
    pub(super) source: Arc<SourceBuilder>,
}

#[async_trait]
impl SchemaProvider for GlobSchemaProvider {
    fn table_names(&self) -> Vec<String> {
        self.inner.table_names()
    }

    fn table_exist(&self, name: &str) -> bool {
        // Consistent with `table`: a registered name, or any path-shaped name the registry resolves
        // to a source kind (which `table` will then build into a provider).
        self.inner.table_exist(name)
            || resolve_source_kind(&self.source.registry, name)
                .ok()
                .flatten()
                .is_some()
    }

    async fn table(&self, name: &str) -> DFResult<Option<Arc<dyn TableProvider>>> {
        // Registered tables win — preserves register_table / register_listing / in-scope leases.
        if let Some(table) = self.inner.table(name).await? {
            return Ok(Some(table));
        }
        // Route the bare path to its source kind by extension, then build via the SAME SourceBuilder as
        // the matching table function — one source path per kind, local or remote. The bare-path form
        // can't carry the `window_s` arg, so video/audio use the default window.
        validate_http_source(name)?;
        match resolve_source_kind(&self.source.registry, name)? {
            Some(kind) => Ok(Some(self.source.provider(&kind, name, None)?)),
            None => Ok(None),
        }
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> DFResult<Option<Arc<dyn TableProvider>>> {
        self.inner.register_table(name, table)
    }

    fn deregister_table(&self, name: &str) -> DFResult<Option<Arc<dyn TableProvider>>> {
        self.inner.deregister_table(name)
    }
}

#[cfg(test)]
mod native_source_url_tests {
    use super::*;

    #[tokio::test]
    async fn unsupported_tabular_kind_returns_an_error_before_io() {
        let ctx = datafusion::prelude::SessionContext::new();
        let error = TabularSource::bind(
            &ctx.state(),
            "unsupported",
            parse_native_listing_url("memory://bucket/folder/").unwrap(),
        )
        .await
        .expect_err("unsupported kind must return an error");
        assert!(error
            .to_string()
            .contains("unsupported tabular source kind"));
    }

    #[tokio::test]
    async fn tabular_object_store_directories_filter_extensions_but_explicit_selections_do_not() {
        use datafusion::prelude::SessionContext;
        use object_store::{memory::InMemory, path::Path, ObjectStoreExt};

        let ctx = SessionContext::new();
        let store = Arc::new(InMemory::new());
        let paths = [
            "folder/a.csv",
            "folder/nested/b.CSV",
            "folder/a.json",
            "folder/nested/b.JSONL",
            "folder/a.parquet",
            "folder/nested/b.PARQUET",
            "folder/notes.txt",
            "folder/a.json.bak",
            "folder/nested/data",
            "folder/_delta_log/checkpoint.parquet",
            "folder/_temporary/part.csv",
            "folder/nested/_temporary/part.json",
            "folder/_metadata.csv",
            "folder/_metadata.json",
            "folder/_metadata.parquet",
            "folder/nested/_kept.csv",
            "folder/nested/_kept.json",
            "folder/nested/_kept.parquet",
            "folder/_partition=one/part.csv",
            "folder/_partition=one/part.json",
            "folder/_partition=one/part.parquet",
        ];
        for path in paths {
            store
                .put(&Path::from(path), bytes::Bytes::from_static(b"data").into())
                .await
                .unwrap();
        }
        ctx.register_object_store(&Url::parse("memory://bucket").unwrap(), store.clone());
        let state = ctx.state();
        for kind in ["csv", "json", "parquet"] {
            for source in ["memory://bucket/folder", "memory://bucket/folder/"] {
                let (_, files) =
                    TabularSource::bind(&state, kind, parse_native_listing_url(source).unwrap())
                        .await
                        .unwrap();
                let mut found = files
                    .into_iter()
                    .map(|file| file.location.to_string())
                    .collect::<Vec<_>>();
                found.sort();
                let second_extension = if kind == "json" { "JSONL" } else { kind };
                let mut expected = vec![
                    format!("folder/a.{kind}"),
                    format!("folder/nested/b.{}", second_extension.to_ascii_uppercase()),
                    format!("folder/_metadata.{kind}"),
                    format!("folder/nested/_kept.{kind}"),
                    format!("folder/_partition=one/part.{kind}"),
                ];
                expected.sort();
                assert_eq!(found, expected, "{kind}: {source}",);
            }
            for (source, expected) in [
                ("memory://bucket/folder/notes.txt", "folder/notes.txt"),
                ("memory://bucket/folder/nested/data", "folder/nested/data"),
                ("memory://bucket/folder/*.txt", "folder/notes.txt"),
                ("memory://bucket/folder/*", "folder/notes.txt"),
            ] {
                let (_, files) =
                    TabularSource::bind(&state, kind, parse_native_listing_url(source).unwrap())
                        .await
                        .unwrap();
                assert!(files.iter().any(|file| file.location.as_ref() == expected));
            }
        }
    }

    #[test]
    fn scheme_url_globs_have_a_listing_prefix_and_relative_pattern() {
        let url = parse_native_listing_url("s3://docs/robot/**/*.mcap").unwrap();
        assert_eq!(url.get_url().as_str(), "s3://docs/robot/");
        assert_eq!(url.prefix().as_ref(), "robot");
        assert_eq!(url.get_glob().as_ref().unwrap().as_str(), "**/*.mcap");
    }

    #[test]
    fn scheme_url_globs_decode_prefixes_and_patterns_without_losing_literal_wildcards() {
        let url = parse_native_listing_url(
            "s3://docs/fold tshirt/recording%2A-literal/recording 00*.mcap",
        )
        .unwrap();
        assert_eq!(
            url.get_url().as_str(),
            "s3://docs/fold%20tshirt/recording*-literal/"
        );
        assert_eq!(url.prefix().as_ref(), "fold tshirt/recording*-literal");
        assert_eq!(
            url.get_glob().as_ref().unwrap().as_str(),
            "recording 00*.mcap"
        );
        assert!(url.contains(
            &object_store::path::Path::parse("fold tshirt/recording*-literal/recording 0001.mcap")
                .unwrap(),
            false,
        ));

        let literal_in_pattern =
            parse_native_listing_url("s3://docs/robot/recording%2A-literal-*.mcap").unwrap();
        assert_eq!(
            literal_in_pattern.get_glob().as_ref().unwrap().as_str(),
            "recording[*]-literal-*.mcap"
        );
        assert!(literal_in_pattern.contains(
            &object_store::path::Path::parse("robot/recording*-literal-0001.mcap").unwrap(),
            false,
        ));
    }

    #[test]
    fn signed_url_query_is_not_mistaken_for_a_glob() {
        let source = "https://example.test/run[1].mcap?X-Amz-Signature=abc*[def]&partNumber=1#{x}";
        validate_http_source(source).unwrap();
        let url = parse_native_listing_url(source).unwrap();
        assert!(url.get_glob().is_none());
        assert_eq!(url.get_url().path(), "/run[1].mcap");
    }
}

#[cfg(test)]
mod tabular_directory_metadata_tests {
    use super::*;
    use datafusion::arrow::{
        array::{ArrayRef, Int64Array},
        record_batch::RecordBatch,
    };
    use datafusion::datasource::listing::ListingOptions;
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::prelude::SessionContext;
    use futures::stream::BoxStream;
    use object_store::{memory::InMemory, path::Path, *};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, Default)]
    struct CountedStore {
        inner: InMemory,
        heads: AtomicUsize,
        gets: AtomicUsize,
        lists: AtomicUsize,
        allow_heads: bool,
        listed: Option<Vec<ObjectMeta>>,
    }

    impl fmt::Display for CountedStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "counted store")
        }
    }

    #[async_trait]
    impl ObjectStore for CountedStore {
        async fn put_opts(
            &self,
            path: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(path, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            path: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(path, opts).await
        }
        async fn get_opts(&self, path: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
            if opts.head {
                self.heads.fetch_add(1, Ordering::Relaxed);
                if !self.allow_heads {
                    return Err(object_store::Error::Generic {
                        store: "counted",
                        source: "discovery and scan must reuse listed metadata".into(),
                    });
                }
            } else {
                self.gets.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.get_opts(path, opts).await
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.lists.fetch_add(1, Ordering::Relaxed);
            if let Some(files) = &self.listed {
                return Box::pin(futures::stream::iter(files.clone().into_iter().map(Ok)));
            }
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    fn payload(kind: &str) -> bytes::Bytes {
        match kind {
            "csv" => bytes::Bytes::from_static(b"v\n1\n"),
            "json" => bytes::Bytes::from_static(b"{\"v\":1}\n"),
            _ => {
                let batch = RecordBatch::try_from_iter([(
                    "v",
                    Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                )])
                .unwrap();
                let mut buffer = Vec::new();
                let mut writer = ArrowWriter::try_new(&mut buffer, batch.schema(), None).unwrap();
                writer.write(&batch).unwrap();
                writer.close().unwrap();
                bytes::Bytes::from(buffer)
            }
        }
    }

    #[tokio::test]
    async fn directory_binding_and_scans_list_without_per_file_heads() {
        for kind in ["csv", "json", "parquet"] {
            let payload = payload(kind);
            for count in [0, 1, 40] {
                let store = Arc::new(CountedStore::default());
                for index in 0..count {
                    let extension = if kind == "json" && index % 2 == 1 {
                        "jsonl"
                    } else {
                        kind
                    };
                    let path = Path::from(format!("folder/nested/{index}.{extension}"));
                    store
                        .inner
                        .put(&path, payload.clone().into())
                        .await
                        .unwrap();
                }
                // Inference must ignore unrelated and empty files just as DataFusion does.
                store
                    .inner
                    .put(
                        &Path::from("folder/notes.txt"),
                        bytes::Bytes::from_static(b"invalid").into(),
                    )
                    .await
                    .unwrap();
                if count > 1 {
                    store
                        .inner
                        .put(
                            &Path::from(format!("folder/empty.{kind}")),
                            bytes::Bytes::new().into(),
                        )
                        .await
                        .unwrap();
                }
                let ctx = SessionContext::new();
                ctx.register_object_store(&Url::parse("memory://bucket").unwrap(), store.clone());
                let options =
                    ListingOptions::new(native_file_format(kind).unwrap()).with_file_extension("");
                let table = infer_native_tabular_table(
                    &ctx.state(),
                    kind,
                    "memory://bucket/folder/",
                    vec![parse_native_listing_url("memory://bucket/folder/").unwrap()],
                    true,
                    options,
                    &Default::default(),
                )
                .await
                .unwrap();
                if count == 0 {
                    assert!(table.is_none());
                } else {
                    let table = table.unwrap();
                    assert!(table.schema().field_with_name("v").is_ok());
                    ctx.register_table("data", table).unwrap();
                    for (query, expected) in [
                        ("SELECT v FROM data", count),
                        ("SELECT v FROM data LIMIT 1", 1),
                    ] {
                        let batches = ctx.sql(query).await.unwrap().collect().await.unwrap();
                        assert_eq!(
                            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                            expected
                        );
                    }
                }
                assert_eq!(
                    store.heads.load(Ordering::Relaxed),
                    0,
                    "{kind}: {count} files"
                );
                assert_eq!(
                    store.lists.load(Ordering::Relaxed),
                    if count == 0 { 1 } else { 3 },
                    "{kind}: {count} files"
                );
            }
        }
    }

    #[tokio::test]
    async fn directory_binding_bypasses_the_shared_listing_cache() {
        use datafusion::execution::cache::TableScopedPath;

        for kind in ["csv", "json", "parquet"] {
            for trailing_slash in [false, true] {
                let store = Arc::new(CountedStore {
                    allow_heads: true,
                    ..Default::default()
                });
                store
                    .inner
                    .put(
                        &Path::parse(format!("folder % 日本/data.{kind}")).unwrap(),
                        payload(kind).into(),
                    )
                    .await
                    .unwrap();
                let ctx = SessionContext::new();
                ctx.register_object_store(&Url::parse("memory://bucket").unwrap(), store.clone());
                let mut source = Url::parse("memory://bucket").unwrap();
                source.path_segments_mut().unwrap().push("folder % 日本");
                if trailing_slash {
                    source.path_segments_mut().unwrap().push("");
                }
                let url = parse_native_listing_url(source.as_str())
                    .unwrap()
                    .with_table_ref("listing_scope".into());
                let cache_key = TableScopedPath {
                    table: url.get_table_ref().clone(),
                    path: url.prefix().clone(),
                };
                for _ in 0..2 {
                    let table = infer_native_tabular_table(
                        &ctx.state(),
                        kind,
                        source.as_str(),
                        vec![url.clone()],
                        true,
                        ListingOptions::new(native_file_format(kind).unwrap())
                            .with_file_extension(""),
                        &Default::default(),
                    )
                    .await
                    .unwrap()
                    .unwrap();
                    assert!(table.schema().field_with_name("v").is_ok());
                    assert!(ctx
                        .runtime_env()
                        .cache_manager
                        .get_list_files_cache()
                        .unwrap()
                        .get(&cache_key)
                        .is_none());
                }
                assert_eq!(
                    store.heads.load(Ordering::Relaxed),
                    if trailing_slash { 0 } else { 2 },
                    "{kind}"
                );
                assert_eq!(store.lists.load(Ordering::Relaxed), 2, "{kind}");
            }
        }
    }

    #[tokio::test]
    async fn literal_file_refreshes_metadata_on_each_scan() {
        for kind in ["csv", "json", "parquet"] {
            let store = Arc::new(CountedStore {
                allow_heads: true,
                ..Default::default()
            });
            store
                .inner
                .put(&Path::from("data.unusual"), payload(kind).into())
                .await
                .unwrap();
            let ctx = SessionContext::new();
            ctx.register_object_store(&Url::parse("memory://bucket").unwrap(), store.clone());
            let table = infer_native_tabular_table(
                &ctx.state(),
                kind,
                "memory://bucket/data.unusual",
                vec![parse_native_listing_url("memory://bucket/data.unusual").unwrap()],
                true,
                ListingOptions::new(native_file_format(kind).unwrap()).with_file_extension(""),
                &Default::default(),
            )
            .await
            .unwrap()
            .unwrap();
            ctx.register_table("data", table).unwrap();
            let heads_before_scan = store.heads.load(Ordering::Relaxed);
            let batches = ctx
                .sql("SELECT v FROM data LIMIT 1")
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            assert_eq!(
                batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                1
            );
            assert_eq!(
                store.heads.load(Ordering::Relaxed),
                heads_before_scan + 1,
                "{kind}"
            );
            ctx.sql("SELECT v FROM data LIMIT 1")
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            assert_eq!(
                store.heads.load(Ordering::Relaxed),
                heads_before_scan + 2,
                "{kind}"
            );
            assert_eq!(store.lists.load(Ordering::Relaxed), 0, "{kind}");
        }
    }

    #[tokio::test]
    async fn planning_twenty_thousand_files_uses_one_listing_and_no_heads() {
        use crate::tabular_source::TabularTable;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::physical_plan::{
            visit_execution_plan, ExecutionPlan, ExecutionPlanVisitor,
        };
        use datafusion_datasource::file_scan_config::FileScanConfig;
        use datafusion_datasource::source::DataSourceExec;

        #[derive(Default)]
        struct FileCount(usize);
        impl ExecutionPlanVisitor for FileCount {
            type Error = datafusion::common::DataFusionError;

            fn pre_visit(&mut self, plan: &dyn ExecutionPlan) -> DFResult<bool> {
                if let Some(config) = plan
                    .downcast_ref::<DataSourceExec>()
                    .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
                {
                    self.0 += config
                        .file_groups
                        .iter()
                        .map(|group| group.len())
                        .sum::<usize>();
                }
                Ok(true)
            }
        }

        for kind in ["csv", "json", "parquet"] {
            // Projected scans must start without a statistics pass over all 20k
            // objects, even when statistics collection is enabled.
            let ctx = SessionContext::new();
            let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
            let files = (0..20_000)
                .map(|index| ObjectMeta {
                    location: Path::from(format!("folder/{index}.{kind}")),
                    size: 1,
                    e_tag: Some(format!("etag-{index}")),
                    version: None,
                    last_modified: std::time::SystemTime::UNIX_EPOCH.into(),
                })
                .collect();
            let store = Arc::new(CountedStore {
                listed: Some(files),
                ..Default::default()
            });
            ctx.register_object_store(&Url::parse("memory://bucket").unwrap(), store.clone());
            let (source, _) = TabularSource::bind(
                &ctx.state(),
                kind,
                parse_native_listing_url("memory://bucket/folder/").unwrap(),
            )
            .await
            .unwrap();
            store.lists.store(0, Ordering::Relaxed);
            ctx.register_table(
                "data",
                Arc::new(TabularTable::new(
                    schema.clone(),
                    source,
                    native_file_format(kind).unwrap(),
                    4,
                    format!("read_{kind}('memory://bucket/folder/')"),
                )),
            )
            .unwrap();
            let plan = ctx
                .sql("SELECT v FROM data")
                .await
                .unwrap()
                .create_physical_plan()
                .await
                .unwrap();
            assert_eq!(plan.schema(), schema);
            let mut file_count = FileCount::default();
            visit_execution_plan(plan.as_ref(), &mut file_count).unwrap();
            assert_eq!(file_count.0, 20_000, "{kind}");
            assert_eq!(store.gets.load(Ordering::Relaxed), 0, "{kind}");
            assert_eq!(store.heads.load(Ordering::Relaxed), 0, "{kind}");
            assert_eq!(store.lists.load(Ordering::Relaxed), 1, "{kind}");
        }
    }
}

#[cfg(test)]
mod json_listing_sort_statistics_tests {
    use datafusion::datasource::listing::{
        ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
    };
    use datafusion::prelude::SessionContext;
    use std::sync::Arc;

    /// Two NDJSON files behind one `read_json`-style listing table.
    fn two_files(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "chowder-json-sort-stats-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("1.jsonl"),
            "{\"message\":\"b\",\"fields\":{\"route\":\"infer\"}}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("2.jsonl"),
            "{\"message\":\"a\",\"fields\":{\"start\":\"build\"}}\n",
        )
        .unwrap();
        dir
    }

    /// The listing table `build_native_listing_table` constructs, on a stock DataFusion session:
    /// projecting two struct fields pushes `get_field` expressions into the scan, and `ORDER BY` a
    /// column that isn't selected makes sort pushdown read per-file statistics. DataFusion 54.0
    /// indexed those statistics at the sort column's projected position, past their end, and
    /// panicked (apache/datafusion#23277, fixed in 54.1). The query must plan and order its rows.
    #[tokio::test]
    async fn ordering_a_multi_file_struct_projection_by_an_unselected_column_plans() {
        let dir = two_files("unselected");
        let ctx = SessionContext::new();
        let url = ListingTableUrl::parse(format!("{}/*.jsonl", dir.display())).unwrap();
        let options =
            ListingOptions::new(super::native_file_format("json").unwrap()).with_file_extension("");
        let config = ListingTableConfig::new_with_multi_paths(vec![url])
            .with_listing_options(options)
            .infer_schema(&ctx.state())
            .await
            .unwrap();
        ctx.register_table("t", Arc::new(ListingTable::try_new(config).unwrap()))
            .unwrap();
        let batches = ctx
            .sql("SELECT fields.route AS r, fields.start AS s FROM t ORDER BY message")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let table = datafusion::arrow::util::pretty::pretty_format_batches(&batches)
            .unwrap()
            .to_string();
        assert_eq!(
            table,
            "+-------+-------+\n\
             | r     | s     |\n\
             +-------+-------+\n\
             |       | build |\n\
             | infer |       |\n\
             +-------+-------+"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod tabular_parquet_statistics_tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{Array, AsArray, Int64Array, RecordBatch};
    use datafusion::arrow::compute::cast;
    use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema};
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::parquet::file::metadata::{ParquetMetaDataReader, ParquetMetaDataWriter};
    use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties};
    use datafusion::prelude::{SessionConfig, SessionContext};

    use super::{native_file_format, parse_native_listing_url, TabularSource};
    use crate::tabular_source::TabularTable;

    /// A valid Parquet file with row groups `[1, 1]` and `[2, NULL]`, where only the first row
    /// group carries column statistics. Writers may omit them for any column chunk.
    fn partially_described_file(path: &std::path::Path) {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build();
        let mut bytes = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut bytes, schema.clone(), Some(properties)).unwrap();
        let values = Int64Array::from(vec![Some(1), Some(1), Some(2), None]);
        writer
            .write(&RecordBatch::try_new(schema, vec![Arc::new(values)]).unwrap())
            .unwrap();
        writer.close().unwrap();

        let footer = ParquetMetaDataReader::new()
            .parse_and_finish(&bytes::Bytes::from(bytes.clone()))
            .unwrap();
        let footer_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap());
        bytes.truncate(bytes.len() - 8 - footer_len as usize);
        let mut builder = footer.into_builder();
        let mut groups = builder.take_row_groups();
        assert_eq!(groups.len(), 2);
        let second = groups.pop().unwrap();
        let columns = second
            .columns()
            .iter()
            .map(|column| {
                column
                    .clone()
                    .into_builder()
                    .clear_statistics()
                    .build()
                    .unwrap()
            })
            .collect();
        groups.push(
            second
                .into_builder()
                .set_column_metadata(columns)
                .build()
                .unwrap(),
        );
        let footer = builder.set_row_groups(groups).build();
        ParquetMetaDataWriter::new(&mut bytes, &footer)
            .finish()
            .unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    /// Each query's values, row by row and column by column.
    async fn answers(collect_statistics: bool, path: &std::path::Path) -> Vec<Vec<Option<i64>>> {
        let ctx = SessionContext::new_with_config(
            SessionConfig::new().with_collect_statistics(collect_statistics),
        );
        let url = parse_native_listing_url(&path.display().to_string()).unwrap();
        let (source, files) = TabularSource::bind(&ctx.state(), "parquet", url)
            .await
            .unwrap();
        let format = native_file_format("parquet").unwrap();
        let store = ctx
            .runtime_env()
            .object_store(source.url.object_store())
            .unwrap();
        let schema = format
            .infer_schema(&ctx.state(), &store, &files)
            .await
            .unwrap();
        let table = TabularTable::new(schema, source, format, 4, "read_parquet".into());
        ctx.register_table("t", Arc::new(table)).unwrap();
        let mut out = Vec::new();
        for sql in [
            "SELECT v FROM t ORDER BY v NULLS LAST",
            "SELECT count(*), count(v), min(v), max(v) FROM t",
            "SELECT count(*) FROM t WHERE v IS NULL",
            "SELECT count(*) FROM t WHERE v = 2",
        ] {
            let mut values = Vec::new();
            for batch in ctx.sql(sql).await.unwrap().collect().await.unwrap() {
                for row in 0..batch.num_rows() {
                    for column in batch.columns() {
                        let column = cast(column, &DataType::Int64).unwrap();
                        let column = column.as_primitive::<Int64Type>();
                        values.push(column.is_valid(row).then(|| column.value(row)));
                    }
                }
            }
            out.push(values);
        }
        out
    }

    /// Statistics are a shortcut: a scan with them returns the same rows and aggregates as one
    /// without. Summarizing these footers as DataFusion does treats the second row group as
    /// holding no values, so `SELECT v` returned four 1s, `count(v)` 4 and `max(v)` 1.
    #[tokio::test]
    async fn incomplete_row_group_statistics_do_not_change_results() {
        let dir =
            std::env::temp_dir().join(format!("chowder-partial-stats-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("partial.parquet");
        partially_described_file(&path);
        let with = answers(true, &path).await;
        let without = answers(false, &path).await;
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(with, without);
        assert_eq!(
            with,
            vec![
                vec![Some(1), Some(1), Some(2), None],
                vec![Some(4), Some(3), Some(1), Some(2)],
                vec![Some(1)],
                vec![Some(1)],
            ]
        );
    }
}
