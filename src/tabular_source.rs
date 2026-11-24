//! Native directory scans with execution-scoped file discovery.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{exec_datafusion_err, project_schema, Result};
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::datasource::TableType;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::{empty::EmptyExec, ExecutionPlan};
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::{PartitionedFile, TableSchema};
use futures::{StreamExt, TryStreamExt};
use object_store::ObjectMeta;

pub(crate) fn directory_extensions(kind: &str) -> Result<&'static [&'static str]> {
    // Keep directory extensions in sync with Python's _source_kinds.py.
    match kind {
        "csv" => Ok(&["csv"]),
        "json" => Ok(&["json", "jsonl"]),
        "parquet" => Ok(&["parquet"]),
        other => Err(exec_datafusion_err!(
            "unsupported tabular source kind {other:?}"
        )),
    }
}

type SnapshotCell = tokio::sync::OnceCell<
    std::result::Result<Arc<SourceSnapshot>, Arc<datafusion::common::DataFusionError>>,
>;

/// A public execution owns this scope from preflight through statement execution and draining.
/// Snapshots are independent of LRU eviction; retained discovery memory uses the engine pool.
pub(crate) struct ExecutionSources {
    pub(crate) runtime: Arc<datafusion::execution::runtime_env::RuntimeEnv>,
    pub(crate) headers:
        std::sync::Mutex<std::collections::HashMap<String, Arc<crate::named_csv::HeaderCell>>>,
    stores: std::sync::Mutex<
        std::collections::HashMap<String, Arc<datafusion::execution::runtime_env::RuntimeEnv>>,
    >,
    snapshots: std::sync::Mutex<std::collections::HashMap<String, Arc<SnapshotCell>>>,
}
impl ExecutionSources {
    pub(crate) fn new(runtime: Arc<datafusion::execution::runtime_env::RuntimeEnv>) -> Self {
        Self {
            runtime,
            snapshots: Default::default(),
            headers: Default::default(),
            stores: Default::default(),
        }
    }
}

pub(crate) struct SourceSnapshot {
    pub(crate) files: Vec<ObjectMeta>,
    _memory: datafusion::execution::memory_pool::MemoryReservation,
}

#[derive(Debug)]
pub(crate) struct TabularSource {
    url: ListingTableUrl,
    kind: String,
    extensions: &'static [&'static str],
}
impl TabularSource {
    pub(crate) fn new(kind: &str, url: ListingTableUrl) -> Result<Self> {
        Ok(Self {
            url,
            kind: kind.into(),
            extensions: directory_extensions(kind)?,
        })
    }
    pub(crate) fn format_state(
        &self,
        state: &dyn Session,
    ) -> Result<datafusion::execution::session_state::SessionState> {
        let runtime = if let Some(scope) = state.config().get_extension::<ExecutionSources>() {
            let mut stores = scope.stores.lock().unwrap_or_else(|e| e.into_inner());
            let key = self.url.object_store().as_str().to_owned();
            if let Some(runtime) = stores.get(&key) {
                runtime.clone()
            } else {
                let runtime = crate::session::source_cache::scoped_runtime(&scope.runtime)?;
                stores.insert(key, runtime.clone());
                runtime
            }
        } else {
            state.runtime_env().clone()
        };
        Ok(SessionStateBuilder::new()
            .with_config(state.config().clone())
            .with_runtime_env(runtime)
            .with_default_features()
            .build())
    }
    pub(crate) async fn discover(&self, state: &dyn Session) -> Result<Arc<SourceSnapshot>> {
        if let Some(scope) = state.config().get_extension::<ExecutionSources>() {
            let key = format!(
                "{:?}:{:?}:{}",
                self.kind,
                self.url.get_glob().as_ref().map(|g| g.as_str()),
                self.url.as_str()
            );
            let cell = scope
                .snapshots
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(key)
                .or_insert_with(|| Arc::new(SnapshotCell::new()))
                .clone();
            return cell
                .get_or_init(|| async {
                    self.discover_uncached(state)
                        .await
                        .map(Arc::new)
                        .map_err(Arc::new)
                })
                .await
                .clone()
                .map_err(datafusion::common::DataFusionError::Shared);
        }
        self.discover_uncached(state).await.map(Arc::new)
    }
    async fn discover_uncached(&self, state: &dyn Session) -> Result<SourceSnapshot> {
        use object_store::ObjectStoreExt;
        let store = state.runtime_env().object_store(self.url.object_store())?;
        let mut directory = self.url.get_glob().is_none();
        let mut url = self.url.clone();
        let mut explicit = None;
        if directory && !url.is_collection() {
            match store.head(url.prefix()).await {
                Ok(file) => {
                    explicit = Some(file);
                    directory = false;
                }
                Err(object_store::Error::NotFound { .. }) => {
                    let mut collection = url.get_url().clone();
                    collection
                        .path_segments_mut()
                        .map_err(|_| exec_datafusion_err!("cannot set directory path in {url}"))?
                        .push("");
                    let mut normalized = ListingTableUrl::try_new(collection, None)?;
                    if let Some(table) = url.get_table_ref() {
                        normalized = normalized.with_table_ref(table.clone());
                    }
                    url = normalized;
                }
                Err(error) => return Err(error.into()),
            }
        }
        let mut files = Vec::new();
        if let Some(file) = explicit {
            if file.size > 0 {
                files.push(file);
            }
        } else {
            let mut config = state.config().clone();
            if directory {
                config
                    .options_mut()
                    .execution
                    .listing_table_ignore_subdirectory = false;
            }
            let listing_state = SessionStateBuilder::new()
                .with_config(config)
                .with_runtime_env(Arc::clone(state.runtime_env()))
                .build();
            let mut listed = url
                .list_all_files(&listing_state, store.as_ref(), "")
                .await?;
            while let Some(file) = listed.try_next().await? {
                if file.size == 0 {
                    continue;
                }
                if directory {
                    if !file.location.extension().is_some_and(|ext| {
                        self.extensions.iter().any(|e| ext.eq_ignore_ascii_case(e))
                    }) {
                        continue;
                    }
                    let relative = file
                        .location
                        .as_ref()
                        .strip_prefix(url.prefix().as_ref())
                        .unwrap_or_default()
                        .trim_start_matches('/');
                    let (dirs, name) = relative.rsplit_once('/').unwrap_or(("", relative));
                    if name.starts_with('.')
                        || dirs
                            .split('/')
                            .any(|p| p.starts_with('.') || (p.starts_with('_') && !p.contains('=')))
                    {
                        continue;
                    }
                }
                files.push(file);
            }
        }
        let bytes = files
            .iter()
            .map(|f| {
                std::mem::size_of::<ObjectMeta>()
                    + f.location.as_ref().len()
                    + f.e_tag.as_ref().map_or(0, String::len)
                    + f.version.as_ref().map_or(0, String::len)
            })
            .sum::<usize>();
        let memory = datafusion::execution::memory_pool::MemoryConsumer::new("tabular discovery")
            .register(&state.runtime_env().memory_pool);
        memory.try_grow(bytes)?;
        Ok(SourceSnapshot {
            files,
            _memory: memory,
        })
    }
}

/// Keep the bound schema and source selector; each scan uses its execution's current listing.
/// Discovered metadata feeds FileScanConfig directly, avoiding per-file HEAD requests.
#[derive(Debug)]
pub(crate) struct TabularTable {
    schema: SchemaRef,
    source: TabularSource,
    format: Arc<dyn FileFormat>,
    target_partitions: usize,
}

impl TabularTable {
    pub(crate) fn new(
        schema: SchemaRef,
        source: TabularSource,
        format: Arc<dyn FileFormat>,
        target_partitions: usize,
    ) -> Self {
        Self {
            schema,
            source,
            format,
            target_partitions,
        }
    }
}

#[async_trait]
impl TableProvider for TabularTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let snapshot = self.source.discover(state).await?;
        if snapshot.files.is_empty() {
            return Ok(Arc::new(EmptyExec::new(project_schema(
                &self.schema,
                projection,
            )?)));
        }
        let source = self
            .format
            .file_source(TableSchema::new(self.schema.clone(), vec![]));
        let format_state = self.source.format_state(state)?;
        // Eager statistics defeat a pushed-down limit; open files only as the reader needs them.
        let collect_stats =
            self.source.kind == "parquet" && state.config().collect_statistics() && limit.is_none();
        let store = format_state
            .runtime_env()
            .object_store(self.source.url.object_store())?;
        let cache = format_state
            .runtime_env()
            .cache_manager
            .get_file_statistic_cache();
        // Saved and newly bound relations can project different schemas over the same files.
        let statistics_table = Some(datafusion::common::TableReference::bare(format!(
            "{:?}:{:?}",
            self.source.url.get_table_ref(),
            self.schema
        )));
        let files: Vec<_> = futures::stream::iter(snapshot.files.iter().cloned())
            .map(|meta| {
                let store = store.clone();
                let cache = cache.clone();
                let statistics_table = statistics_table.clone();
                let format_state = &format_state;
                async move {
                    let file = PartitionedFile::from(meta.clone());
                    if !collect_stats {
                        return Ok(file);
                    }
                    let key = datafusion::execution::cache::TableScopedPath {
                        table: statistics_table,
                        path: meta.location.clone(),
                    };
                    if let Some(cached) = cache
                        .as_ref()
                        .and_then(|c| c.get(&key))
                        .filter(|c| c.is_valid_for(&meta))
                    {
                        return Ok(file
                            .with_statistics(cached.statistics.clone())
                            .with_ordering(cached.ordering.clone()));
                    }
                    let inferred = self
                        .format
                        .infer_stats_and_ordering(format_state, &store, self.schema.clone(), &meta)
                        .await?;
                    let statistics = Arc::new(inferred.statistics);
                    if let Some(cache) = cache {
                        cache.put(
                            &key,
                            datafusion::execution::cache::cache_manager::CachedFileMetadata::new(
                                meta,
                                statistics.clone(),
                                inferred.ordering.clone(),
                            ),
                        );
                    }
                    Ok::<_, datafusion::common::DataFusionError>(
                        file.with_statistics(statistics)
                            .with_ordering(inferred.ordering),
                    )
                }
            })
            .buffer_unordered(state.config_options().execution.meta_fetch_concurrency)
            .try_collect()
            .await?;
        let (groups, statistics) = datafusion_datasource::compute_all_files_statistics(
            FileGroup::new(files).split_files(self.target_partitions),
            self.schema.clone(),
            collect_stats,
            false,
        )?;
        let config = FileScanConfigBuilder::new(self.source.url.object_store(), source)
            .with_file_groups(groups)
            .with_statistics(statistics)
            .with_projection_indices(projection.cloned())?
            .with_limit(limit)
            .build();
        let plan = self
            .format
            .create_physical_plan(&format_state, config)
            .await?;
        if self.source.kind == "csv" {
            crate::named_csv::with_named_headers(plan, format_state)
        } else {
            Ok(plan)
        }
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        // Format sources can prune during physical optimization; retain the row-level filter.
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}
