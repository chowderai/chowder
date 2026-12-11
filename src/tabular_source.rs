//! Native tabular scans that discover files for each execution.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::object_version::{
    current_object_store, strong_object_identity, version_pinned_objects, version_pinned_store,
    StrongObjectIdentity,
};
use crate::session::TabularSource;
use crate::source_stores::{execution_store, store_id};

use async_trait::async_trait;
use datafusion::arrow::array::BooleanArray;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::stats::Precision;
use datafusion::common::Statistics;
use datafusion::common::{plan_err, project_schema, DFSchema, Result, ScalarValue};
use datafusion::config::TableParquetOptions;
use datafusion::datasource::file_format::parquet::ParquetFormat;
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::listing::{helpers::expr_applicable_for_cols, ListingTableUrl};
use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
use datafusion::datasource::physical_plan::parquet::{
    CachedParquetFileReaderFactory, ParquetFileReaderFactory,
};
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::datasource::TableType;
use datafusion::execution::cache::cache_manager::{
    CacheManager, CacheManagerConfig, CachedFileMetadataEntry, FileMetadataCache,
    FileMetadataCacheEntry,
};
use datafusion::execution::cache::CacheAccessor;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::session_state::{SessionState, SessionStateBuilder};
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::parquet::arrow::async_reader::AsyncFileReader;
use datafusion::parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::{empty::EmptyExec, ExecutionPlan};
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_datasource::{PartitionedFile, TableSchema};
use futures::{stream, StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{Error as StoreError, ObjectMeta, ObjectStore, ObjectStoreExt};

/// Keep the client and its cache namespace together across inference, statistics
/// and the physical reader. Calculate the namespace once per source, never per file.
#[derive(Debug)]
struct ParquetStore {
    client: Arc<dyn ObjectStore>,
    namespace: String,
}

impl ParquetStore {
    fn resolve(state: &dyn Session, origin: &ObjectStoreUrl) -> Result<Self> {
        let client = execution_store(state, origin)?;
        let namespace = format!("{}:{}", store_id(&client), origin.as_str());
        Ok(Self { client, namespace })
    }
}

#[derive(Debug)]
pub(crate) struct TabularTable {
    schema: SchemaRef,
    source: TabularSource,
    format: Arc<dyn FileFormat>,
    target_partitions: usize,
    discovery_context: String,
}

impl TabularTable {
    pub(crate) fn new(
        schema: SchemaRef,
        source: TabularSource,
        format: Arc<dyn FileFormat>,
        target_partitions: usize,
        discovery_context: String,
    ) -> Self {
        Self {
            schema,
            source,
            format,
            target_partitions,
            discovery_context,
        }
    }

    /// Fold footer counts into one scan statistic. Per-file Statistics would allocate
    /// an unknown ColumnStatistics for every (file, column) pair, even for COUNT(*).
    /// A missing count invalidates the total and prevents LIMIT pruning.
    async fn count_rows(
        &self,
        state: &dyn Session,
        parquet: &ParquetFormat,
        backend: &ParquetStore,
        files: Vec<ObjectMeta>,
        limit: Option<usize>,
    ) -> Result<(Vec<PartitionedFile>, Precision<usize>)> {
        let origin = self.source.url.object_store();
        let store = &backend.client;
        let footers = state.runtime_env().cache_manager.get_file_metadata_cache();
        let (footers, origin) = (&footers, origin.as_str());
        let total = files.len();
        let objects = files.as_slice();
        let mut counts = stream::iter(0..total)
            .map(|index| async move {
                let meta = &objects[index];
                let identity = strong_object_identity(meta)?;
                let store = if origin.starts_with("file:") {
                    Arc::clone(store)
                } else {
                    version_pinned_store(Arc::clone(store), meta.clone())
                };
                let footers: Arc<dyn FileMetadataCache> = Arc::new(VersionCheckedMetadata {
                    inner: Arc::clone(footers),
                    namespace: backend.namespace.clone(),
                    identities: HashMap::from([(meta.location.clone(), identity)]),
                });
                // A row count needs only the footer. Without `Skip`, a cached footer from a file
                // without a page index is copied and stored again on every lookup.
                DFParquetMetadata::new(store.as_ref(), meta)
                    .with_metadata_size_hint(parquet.metadata_size_hint())
                    .with_file_metadata_cache(Some(footers))
                    .with_page_index_policy(Some(PageIndexPolicy::Skip))
                    .fetch_metadata()
                    .await
                    .ok()
                    .and_then(|footer| row_count(&footer))
            })
            .buffered(
                state
                    .config_options()
                    .execution
                    .meta_fetch_concurrency
                    .max(1),
            );
        let mut selected = total;
        let mut rows = Some(0usize);
        let mut seen = 0;
        while let Some(count) = counts.next().await {
            seen += 1;
            rows = rows.zip(count).and_then(|(sum, n)| sum.checked_add(n));
            // Once the total is unknown, further reads cannot help either optimization.
            let Some(n) = rows else { break };
            if limit.is_some_and(|limit| n >= limit) {
                selected = seen;
                break;
            }
        }
        drop(counts);
        let rows = match rows {
            Some(n) if selected == total => Precision::Exact(n),
            Some(n) => Precision::Inexact(n),
            None => Precision::Absent,
        };
        Ok((
            files
                .into_iter()
                .take(selected)
                .map(PartitionedFile::from)
                .collect(),
            rows,
        ))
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
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let origin = self.source.url.object_store();
        let backend = ParquetStore::resolve(state, &origin)?;
        let files = self
            .source
            .discover(state)
            .await
            .map_err(|error| error.context(self.discovery_context.clone()))?;
        if files.is_empty() {
            return Ok(Arc::new(EmptyExec::new(project_schema(
                &self.schema,
                projection,
            )?)));
        }
        let parquet = self.format.downcast_ref::<ParquetFormat>();
        let files = if parquet.is_some() {
            parquet_objects(&origin, files).await?
        } else {
            files
        };
        // Ordinary projections stream directly from the reader. Only a zero-column
        // scan (e.g. COUNT(*)) or a pushed LIMIT can use footer counts here.
        let need_rows = filters.is_empty()
            && (limit.is_some() || projection.is_some_and(Vec::is_empty))
            && state.config_options().execution.collect_statistics;
        let (files, rows) = match parquet {
            Some(format) if need_rows => {
                self.count_rows(state, format, &backend, files, limit)
                    .await?
            }
            _ => (
                files.into_iter().map(PartitionedFile::from).collect(),
                Precision::Absent,
            ),
        };
        let groups = FileGroup::new(files).split_files(self.target_partitions);
        let statistics = Statistics::new_unknown(&self.schema).with_num_rows(rows);
        let source = self
            .format
            .file_source(TableSchema::new(Arc::clone(&self.schema), vec![]));
        let config = FileScanConfigBuilder::new(origin.clone(), source)
            .with_file_groups(groups)
            .with_statistics(statistics)
            .with_projection_indices(projection.cloned())?
            .with_limit(limit)
            .build();
        let plan = self.format.create_physical_plan(state, config).await?;
        let remote = !origin.as_str().starts_with("file:");
        Ok(with_version_checked_footers(plan, state, backend, remote))
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        // Format sources can prune during physical optimization; retain the row-level filter.
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

/// An Arrow dataset's fixed file list and the Hive values Arrow assigned to each file.
#[derive(Debug)]
pub(crate) struct PartitionedFileTable {
    schema: TableSchema,
    store_url: ObjectStoreUrl,
    files: Vec<Path>,
    partitions: RecordBatch,
    format: Arc<dyn FileFormat>,
}

impl PartitionedFileTable {
    pub(crate) fn try_new(
        file_schema: SchemaRef,
        files: Vec<ListingTableUrl>,
        partitions: RecordBatch,
        format: Arc<dyn FileFormat>,
    ) -> Result<Self> {
        let Some(first) = files.first() else {
            return plan_err!("partitioned listing needs at least one file");
        };
        let store_url = first.object_store();
        if partitions.num_rows() != files.len()
            || files.iter().any(|file| {
                file.is_collection()
                    || file.get_glob().is_some()
                    || file.object_store() != store_url
            })
        {
            return plan_err!("expected explicit partitioned files from one object store");
        }
        Ok(Self {
            schema: TableSchema::new(file_schema, partitions.schema().fields().to_vec()),
            store_url,
            files: files.iter().map(|file| file.prefix().clone()).collect(),
            partitions,
            format,
        })
    }

    async fn list_matching_metadata<'a>(
        &'a self,
        store: &dyn ObjectStore,
        matching: &[usize],
    ) -> Result<HashMap<&'a Path, ObjectMeta>> {
        // Local stats and a single remote HEAD avoid walking a directory.
        if self.store_url.as_str().starts_with("file:") || matching.len() < 2 {
            return Ok(HashMap::new());
        }
        let mut prefix = self.files[matching[0]].parent().unwrap_or_default();
        for &index in &matching[1..] {
            let path = &self.files[index];
            while !prefix.is_root() && (path == &prefix || !path.prefix_matches(&prefix)) {
                prefix = prefix.parent().unwrap_or_default();
            }
        }
        // Scattered keys can be queried without permission to list the whole bucket.
        if prefix.is_root() {
            return Ok(HashMap::new());
        }

        let mut pending: HashSet<_> = matching.iter().map(|&index| &self.files[index]).collect();
        let mut metadata = HashMap::with_capacity(pending.len());
        // Bypass the listing cache and use this execution's size, time and ETag.
        // The listing supplies metadata only; it cannot add paths to the scan.
        let mut listing = store.list(Some(&prefix));
        // For a sparse selection, use exact reads instead of paging through an
        // arbitrarily large directory. Allow up to one S3 page of unrelated keys.
        let mut unrelated = 0;
        while !pending.is_empty() && unrelated < 1_000 {
            match listing.next().await {
                Some(Ok(meta)) => {
                    if let Some(path) = pending.take(&meta.location) {
                        if strong_object_identity(&meta).is_some() {
                            metadata.insert(path, meta);
                        }
                    } else {
                        unrelated += 1;
                    }
                }
                // Exact-path reads can work even when the caller cannot list the prefix.
                Some(Err(
                    StoreError::PermissionDenied { .. }
                    | StoreError::NotSupported { .. }
                    | StoreError::NotImplemented { .. },
                ))
                | None => break,
                Some(Err(error)) => return Err(error.into()),
            }
        }
        Ok(metadata)
    }

    fn matching_files(&self, state: &dyn Session, filters: &[Expr]) -> Result<Vec<usize>> {
        let schema = DFSchema::try_from(self.partitions.schema())?;
        let names = schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>();
        let mut matches = vec![true; self.files.len()];
        for filter in filters
            .iter()
            .filter(|filter| !filter.is_volatile() && expr_applicable_for_cols(&names, filter))
        {
            // Keep the SQL filter in the plan. If it cannot be evaluated against the
            // partition values alone, leave those files available to the scan.
            let Ok(value) = state
                .create_physical_expr(filter.clone(), &schema)
                .and_then(|expr| expr.evaluate(&self.partitions))
                .and_then(|value| value.into_array(self.files.len()))
            else {
                continue;
            };
            if let Some(mask) = value.as_any().downcast_ref::<BooleanArray>() {
                for (matched, value) in matches.iter_mut().zip(mask.iter()) {
                    *matched &= value == Some(true);
                }
            }
        }
        Ok(matches
            .into_iter()
            .enumerate()
            .filter_map(|(index, matches)| matches.then_some(index))
            .collect())
    }
}

#[async_trait]
impl TableProvider for PartitionedFileTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(self.schema.table_schema())
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let matching = self.matching_files(state, filters)?;
        if matching.is_empty() {
            return Ok(Arc::new(EmptyExec::new(project_schema(
                &self.schema(),
                projection,
            )?)));
        }
        let mut backend = ParquetStore::resolve(state, &self.store_url)?;
        let local = self.store_url.as_str().starts_with("file:");
        if !local {
            backend.client = current_object_store(backend.client);
        }
        let store = &backend.client;
        let execution = &state.config_options().execution;
        let listed = self
            .list_matching_metadata(store.as_ref(), &matching)
            .await?;
        let listed = &listed;
        let files = stream::iter(matching)
            .map(|index| async move {
                let values = self
                    .partitions
                    .columns()
                    .iter()
                    .map(|column| ScalarValue::try_from_array(column, index))
                    .collect::<Result<Vec<_>>>()?;
                let path = &self.files[index];
                let meta = match listed.get(path) {
                    Some(meta) => meta.clone(),
                    // Confirm missing files and obtain identity omitted by some listings.
                    None => store.head(path).await?,
                };
                Ok::<_, datafusion::error::DataFusionError>(
                    PartitionedFile::from(meta).with_partition_values(values),
                )
            })
            .buffered(execution.meta_fetch_concurrency.max(1))
            .try_collect::<Vec<_>>()
            .await?;
        let source = self.format.file_source(self.schema.clone());
        let config = FileScanConfigBuilder::new(self.store_url.clone(), source)
            .with_file_groups(FileGroup::new(files).split_files(execution.target_partitions))
            .with_projection_indices(projection.cloned())?
            .with_limit(limit)
            .build();
        let plan = self.format.create_physical_plan(state, config).await?;
        if local {
            return Ok(plan);
        }
        Ok(with_version_checked_footers(plan, state, backend, true))
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

/// The file's row count, from its row groups, with every column's statistics unknown.
///
/// DataFusion treats column statistics as facts about the rows: exact bounds can replace a
/// column with a constant, and bounds and null counts can answer aggregates or skip files. A
/// footer's column statistics are not always complete enough for that. They leave NaN out of
/// float bounds, and a row group may carry none, which DataFusion's summary skips as if that
/// group held no values. The row count is what the reader decodes, so only it is reported.
fn row_count(footer: &ParquetMetaData) -> Option<usize> {
    footer.row_groups().iter().try_fold(0usize, |sum, group| {
        sum.checked_add(usize::try_from(group.num_rows()).ok()?)
    })
}

/// Prepare the same cache identities for schema inference, counts and the scan.
/// Remote reads target the current object (no GetObjectVersion permission required).
/// LocalFileSystem's ETag uses only inode, size and microsecond mtime. Replace it
/// in the Parquet metadata with a local cache token, never sent as an If-Match.
/// Keep blocking work off the executor and bound outstanding work on cancellation.
async fn parquet_objects(
    origin: &ObjectStoreUrl,
    mut files: Vec<ObjectMeta>,
) -> Result<Vec<ObjectMeta>> {
    for file in &mut files {
        file.version = None;
    }
    if !origin.as_str().starts_with("file:") {
        return Ok(files);
    }
    for chunk in files.chunks_mut(256) {
        let paths: Vec<_> = chunk.iter().map(|file| file.location.clone()).collect();
        let tokens = tokio::task::spawn_blocking(move || {
            let fs = object_store::local::LocalFileSystem::new();
            paths
                .iter()
                .map(|path| local_cache_token(&fs, path))
                .collect::<Vec<_>>()
        })
        .await
        .map_err(|err| datafusion::error::DataFusionError::External(Box::new(err)))?;
        for (file, token) in chunk.iter_mut().zip(tokens) {
            file.e_tag = token;
        }
    }
    Ok(files)
}

#[cfg(unix)]
fn local_cache_token(fs: &object_store::local::LocalFileSystem, path: &Path) -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(fs.path_to_filesystem(path).ok()?).ok()?;
    Some(format!(
        "{}:{}:{}:{}:{}:{}:{}",
        m.dev(),
        m.ino(),
        m.size(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec()
    ))
}

#[cfg(not(unix))]
fn local_cache_token(_: &object_store::local::LocalFileSystem, _: &Path) -> Option<String> {
    None
}

/// Store instance, origin and file identities, ordered by path as inference orders them.
#[derive(Clone, PartialEq, Eq, Hash)]
struct InferredSchemaKey {
    namespace: String,
    files: Vec<(Path, StrongObjectIdentity)>,
}

impl InferredSchemaKey {
    /// A single file without an identity makes the whole schema ineligible for reuse.
    fn new(namespace: &str, files: &[ObjectMeta]) -> Option<Self> {
        let mut files = files
            .iter()
            .map(|meta| Some((meta.location.clone(), strong_object_identity(meta)?)))
            .collect::<Option<Vec<_>>>()?;
        files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Some(Self {
            namespace: namespace.to_owned(),
            files,
        })
    }
}

/// Charge estimated retained bytes, including wide schemas and variable-length file keys.
#[derive(Clone)]
struct InferredSchemaWeigher;

impl quick_cache::Weighter<InferredSchemaKey, (TableParquetOptions, SchemaRef)>
    for InferredSchemaWeigher
{
    fn weight(&self, key: &InferredSchemaKey, value: &(TableParquetOptions, SchemaRef)) -> u64 {
        let schema = &value.1;
        let mut bytes = size_of_val(key)
            + size_of_val(value)
            + size_of_val(schema.as_ref())
            + key.namespace.capacity()
            + key.files.capacity() * size_of::<(Path, StrongObjectIdentity)>();
        for (path, identity) in &key.files {
            let (StrongObjectIdentity::Version(tag) | StrongObjectIdentity::Etag(tag)) = identity;
            bytes += path.as_ref().len() + tag.capacity();
        }
        for field in schema.fields() {
            bytes += field.size();
        }
        bytes += schema.metadata().capacity() * size_of::<(String, String)>();
        for (name, value) in schema.metadata() {
            bytes += name.capacity() + value.capacity();
        }
        bytes as u64
    }
}

/// Per-engine because different engines can map an origin to different endpoints.
pub(crate) struct ParquetSchemaMemo(
    quick_cache::sync::Cache<
        InferredSchemaKey,
        (TableParquetOptions, SchemaRef),
        InferredSchemaWeigher,
    >,
);

impl Default for ParquetSchemaMemo {
    fn default() -> Self {
        // One shard lets a large directory use the full budget. Oversized
        // schemas still work, but are not retained between queries.
        let options = quick_cache::OptionsBuilder::new()
            .estimated_items_capacity(256)
            .weight_capacity(16 * 1024 * 1024)
            .shards(1)
            .build()
            .expect("valid Parquet schema cache options");
        Self(quick_cache::sync::Cache::with_options(
            options,
            InferredSchemaWeigher,
            Default::default(),
            Default::default(),
        ))
    }
}

impl std::fmt::Debug for ParquetSchemaMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetSchemaMemo")
            .field("len", &self.0.len())
            .finish()
    }
}

/// Infer a Parquet schema with DataFusion's own `infer_schema`, reading each listed file
/// through the footer cache that statistics and scans use, validated by its cache identity. Inference
/// would otherwise warm only DataFusion's path-keyed entries, and statistics would fetch every
/// footer a second time. A schema already inferred from the same objects is reused (see
/// [`ParquetSchemaMemo`]).
pub(crate) async fn infer_parquet_schema(
    state: &SessionState,
    format: &ParquetFormat,
    origin: &ObjectStoreUrl,
    files: Vec<ObjectMeta>,
    memo: &ParquetSchemaMemo,
) -> Result<SchemaRef> {
    let files = parquet_objects(origin, files).await?;
    let backend = ParquetStore::resolve(state, origin)?;
    let key = InferredSchemaKey::new(&backend.namespace, &files);
    if let Some((options, schema)) = key.as_ref().and_then(|key| memo.0.get(key)) {
        if options == *format.options() {
            return Ok(schema);
        }
    }
    let schema = infer_parquet_schema_from_footers(state, format, origin, backend, &files).await?;
    if let Some(key) = key {
        memo.0
            .insert(key, (format.options().clone(), Arc::clone(&schema)));
    }
    Ok(schema)
}

async fn infer_parquet_schema_from_footers(
    state: &SessionState,
    format: &ParquetFormat,
    origin: &ObjectStoreUrl,
    backend: ParquetStore,
    files: &[ObjectMeta],
) -> Result<SchemaRef> {
    let runtime = state.runtime_env();
    let caches = &runtime.cache_manager;
    let footers = Arc::new(VersionCheckedMetadata::for_objects(
        caches.get_file_metadata_cache(),
        &backend.namespace,
        files,
    ));
    // Keep the session's caches and limits; only footer reads go through the checked view.
    let config = CacheManagerConfig::default()
        .with_file_metadata_cache(Some(footers))
        .with_metadata_cache_limit(caches.get_metadata_cache_limit())
        .with_file_statistics_cache(caches.get_file_statistic_cache())
        .with_file_statistics_cache_limit(caches.get_file_statistic_cache_limit())
        .with_list_files_cache(caches.get_list_files_cache())
        .with_list_files_cache_limit(caches.get_list_files_cache_limit());
    let checked = SessionStateBuilder::new_from_existing(state.clone())
        .with_runtime_env(Arc::new(RuntimeEnv {
            memory_pool: Arc::clone(&runtime.memory_pool),
            disk_manager: Arc::clone(&runtime.disk_manager),
            cache_manager: CacheManager::try_new(&config)?,
            object_store_registry: Arc::clone(&runtime.object_store_registry),
        }))
        .build();
    let store = backend.client;
    let store = if origin.as_str().starts_with("file:") {
        store
    } else {
        version_pinned_objects(store, files.iter().cloned())
    };
    format.infer_schema(&checked, &store, files).await
}

/// Have a Parquet scan read footers through [`VersionCheckedMetadata`], which schema inference
/// and statistics fill, instead of DataFusion's path-keyed entries. With `pin`, every read is
/// also pinned to its file's listed version. Without it, reads go to `store` as DataFusion's
/// own reader sends them, keeping the local store's single-open multi-range reads.
fn with_version_checked_footers(
    plan: Arc<dyn ExecutionPlan>,
    state: &dyn Session,
    backend: ParquetStore,
    pin: bool,
) -> Arc<dyn ExecutionPlan> {
    let Some((scan, parquet)) = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|exec| exec.downcast_to_file_source::<ParquetSource>())
    else {
        return plan;
    };
    let reader = VersionCheckedParquetReader {
        backend,
        cache: state.runtime_env().cache_manager.get_file_metadata_cache(),
        pin,
    };
    let source = parquet
        .clone()
        .with_parquet_file_reader_factory(Arc::new(reader));
    let config = FileScanConfigBuilder::from(scan.clone())
        .with_source(Arc::new(source))
        .build();
    DataSourceExec::from_data_source(config)
}

#[derive(Debug)]
struct VersionCheckedParquetReader {
    backend: ParquetStore,
    cache: Arc<dyn FileMetadataCache>,
    pin: bool,
}

impl ParquetFileReaderFactory for VersionCheckedParquetReader {
    fn create_reader(
        &self,
        partition_index: usize,
        file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Result<Box<dyn AsyncFileReader + Send>> {
        let cache = Arc::new(VersionCheckedMetadata::for_objects(
            Arc::clone(&self.cache),
            &self.backend.namespace,
            [&file.object_meta],
        ));
        let store = if self.pin {
            version_pinned_store(Arc::clone(&self.backend.client), file.object_meta.clone())
        } else {
            Arc::clone(&self.backend.client)
        };
        CachedParquetFileReaderFactory::new(store, cache).create_reader(
            partition_index,
            file,
            metadata_size_hint,
            metrics,
        )
    }
}

/// DataFusion's footer cache is keyed by path and validates size and modification time. Entries
/// here are keyed by store instance, origin and path, and are used and stored only for a listed object
/// whose local token, version or strong ETag matches. Inference, counts and scans share entries.
struct VersionCheckedMetadata {
    inner: Arc<dyn FileMetadataCache>,
    namespace: String,
    identities: HashMap<Path, StrongObjectIdentity>,
}

impl VersionCheckedMetadata {
    fn for_objects<'a>(
        inner: Arc<dyn FileMetadataCache>,
        namespace: &str,
        objects: impl IntoIterator<Item = &'a ObjectMeta>,
    ) -> Self {
        let identities = objects
            .into_iter()
            .filter_map(|meta| Some((meta.location.clone(), strong_object_identity(meta)?)))
            .collect();
        Self {
            inner,
            namespace: namespace.to_owned(),
            identities,
        }
    }

    fn key(&self, path: &Path) -> Path {
        Path::from_iter(
            std::iter::once(self.namespace.clone())
                .chain(path.parts().map(|part| part.as_ref().to_owned())),
        )
    }
}

impl CacheAccessor<Path, CachedFileMetadataEntry> for VersionCheckedMetadata {
    fn get(&self, key: &Path) -> Option<CachedFileMetadataEntry> {
        let identity = self.identities.get(key)?;
        self.inner
            .get(&self.key(key))
            .filter(|cached| strong_object_identity(&cached.meta).as_ref() == Some(identity))
    }

    fn put(&self, key: &Path, value: CachedFileMetadataEntry) -> Option<CachedFileMetadataEntry> {
        let identity = self.identities.get(key)?;
        (strong_object_identity(&value.meta).as_ref() == Some(identity))
            .then(|| self.inner.put(&self.key(key), value))
            .flatten()
    }

    fn remove(&self, key: &Path) -> Option<CachedFileMetadataEntry> {
        self.inner.remove(&self.key(key))
    }

    fn contains_key(&self, key: &Path) -> bool {
        self.get(key).is_some()
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn clear(&self) {
        self.inner.clear();
    }

    fn name(&self) -> String {
        self.inner.name()
    }
}

impl FileMetadataCache for VersionCheckedMetadata {
    fn cache_limit(&self) -> usize {
        self.inner.cache_limit()
    }

    fn update_cache_limit(&self, limit: usize) {
        self.inner.update_cache_limit(limit);
    }

    fn list_entries(&self) -> HashMap<Path, FileMetadataCacheEntry> {
        self.inner.list_entries()
    }
}
