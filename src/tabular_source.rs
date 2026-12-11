//! Native tabular scans that discover files for each execution.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::object_version::{
    current_object_store, strong_object_identity, version_pinned_objects, version_pinned_store,
    StrongObjectIdentity,
};
use crate::session::TabularSource;

use async_trait::async_trait;
use datafusion::arrow::array::BooleanArray;
use datafusion::arrow::datatypes::{Schema, SchemaRef};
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
use datafusion_datasource::compute_all_files_statistics;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_datasource::{PartitionedFile, TableSchema};
use futures::{stream, StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{Error as StoreError, ObjectMeta, ObjectStore, ObjectStoreExt};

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
}

impl TabularTable {
    /// Attach each Parquet file's footer row count, so the optimizer can answer `count(*)` from
    /// metadata. Column statistics stay unknown (see [`row_count_statistics`]). Other formats
    /// report no statistics.
    ///
    /// Row counts come only from a footer tied to this exact object: its store origin, path and
    /// strong ETag. The footer is read with that ETag and cached under it, so a rewritten
    /// object, or a same-named object on another origin, never answers from another file's
    /// footer. An object without a strong ETag, or whose footer cannot be read, has unknown
    /// statistics, so its count is computed from the rows.
    ///
    /// Like `ListingTable`, an unfiltered scan with a `limit` stops reading footers once the
    /// files read so far hold more rows than the limit, and scans only those files. The
    /// returned flag is set when files were left out, so the totals are no longer exact.
    async fn with_file_statistics(
        &self,
        state: &dyn Session,
        files: Vec<ObjectMeta>,
        limit: Option<usize>,
    ) -> Result<(Vec<PartitionedFile>, bool)> {
        let Some(parquet) = self.format.downcast_ref::<ParquetFormat>() else {
            return Ok((
                files.into_iter().map(PartitionedFile::from).collect(),
                false,
            ));
        };
        let origin = self.source.url.object_store();
        let store = state.runtime_env().object_store(&origin)?;
        let footers = state.runtime_env().cache_manager.get_file_metadata_cache();
        let (store, footers, origin) = (&store, &footers, origin.as_str());
        let total = files.len();
        let mut files = stream::iter(files)
            .map(|meta| async move {
                let Some(identity) = strong_object_identity(&meta) else {
                    return PartitionedFile::from(meta)
                        .with_statistics(Arc::new(Statistics::new_unknown(&self.schema)));
                };
                let store = version_pinned_store(Arc::clone(store), meta.clone());
                let footers: Arc<dyn FileMetadataCache> = Arc::new(VersionCheckedMetadata {
                    inner: Arc::clone(footers),
                    origin: origin.to_owned(),
                    identities: HashMap::from([(meta.location.clone(), identity)]),
                });
                // A row count needs only the footer. Without `Skip`, a cached footer from a file
                // without a page index is copied and stored again on every lookup.
                let statistics = DFParquetMetadata::new(store.as_ref(), &meta)
                    .with_metadata_size_hint(parquet.metadata_size_hint())
                    .with_file_metadata_cache(Some(footers))
                    .with_page_index_policy(Some(PageIndexPolicy::Skip))
                    .fetch_metadata()
                    .await
                    .map(|footer| row_count_statistics(&footer, &self.schema))
                    .unwrap_or_else(|_| Statistics::new_unknown(&self.schema));
                PartitionedFile::from(meta).with_statistics(Arc::new(statistics))
            })
            .buffered(
                state
                    .config_options()
                    .execution
                    .meta_fetch_concurrency
                    .max(1),
            );
        let mut selected = Vec::with_capacity(total);
        let mut rows = Precision::Absent;
        while let Some(file) = files.next().await {
            if let Some(statistics) = &file.statistics {
                rows = if selected.is_empty() {
                    statistics.num_rows
                } else {
                    rows.add(&statistics.num_rows)
                };
            }
            selected.push(file);
            if matches!((limit, rows), (Some(limit), Precision::Exact(rows)) if rows > limit) {
                break;
            }
        }
        let truncated = selected.len() < total;
        Ok((selected, truncated))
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
        let files: Vec<ObjectMeta> = self
            .source
            .discover(state)
            .await
            .map_err(|error| error.context(self.discovery_context.clone()))?
            .into_iter()
            .map(current_object)
            .collect();
        if files.is_empty() {
            return Ok(Arc::new(EmptyExec::new(project_schema(
                &self.schema,
                projection,
            )?)));
        }
        let collect_stats = state.config_options().execution.collect_statistics;
        // A limit bounds the files to read only when no filter can discard their rows.
        let statistics_limit = limit.filter(|_| filters.is_empty());
        let (files, inexact) = if collect_stats {
            self.with_file_statistics(state, files, statistics_limit)
                .await?
        } else {
            (
                files.into_iter().map(PartitionedFile::from).collect(),
                false,
            )
        };
        let (groups, statistics) = compute_all_files_statistics(
            FileGroup::new(files).split_files(self.target_partitions),
            Arc::clone(&self.schema),
            collect_stats,
            inexact,
        )?;
        let source = self
            .format
            .file_source(TableSchema::new(Arc::clone(&self.schema), vec![]));
        let config = FileScanConfigBuilder::new(self.source.url.object_store(), source)
            .with_file_groups(groups)
            .with_statistics(statistics)
            .with_projection_indices(projection.cloned())?
            .with_limit(limit)
            .build();
        let plan = self.format.create_physical_plan(state, config).await?;
        let origin = self.source.url.object_store();
        let store = state.runtime_env().object_store(&origin)?;
        let remote = !origin.as_str().starts_with("file:");
        Ok(with_version_checked_footers(
            plan, state, store, &origin, remote,
        ))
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
        let store = state.runtime_env().object_store(&self.store_url)?;
        let local = self.store_url.as_str().starts_with("file:");
        let store = if local {
            store
        } else {
            current_object_store(store)
        };
        let execution = &state.config_options().execution;
        let listed = self
            .list_matching_metadata(store.as_ref(), &matching)
            .await?;
        let store_ref = &store;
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
                    None => store_ref.head(path).await?,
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
        Ok(with_version_checked_footers(
            plan,
            state,
            store,
            &self.store_url,
            true,
        ))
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
fn row_count_statistics(footer: &ParquetMetaData, schema: &Schema) -> Statistics {
    let rows = footer
        .row_groups()
        .iter()
        .map(|group| usize::try_from(group.num_rows()).ok())
        .sum::<Option<usize>>();
    Statistics::new_unknown(schema).with_num_rows(rows.map_or(Precision::Absent, Precision::Exact))
}

/// `read_*` sources read the current object. Drop the version a `HEAD` or listing reported, so
/// reads are validated by ETag: a `GET` naming a version needs version-specific permission
/// (`s3:GetObjectVersion`) that reading the current object does not.
fn current_object(meta: ObjectMeta) -> ObjectMeta {
    ObjectMeta {
        version: None,
        ..meta
    }
}

/// The exact objects a Parquet schema was inferred from: their store origin, and each file's
/// path and strong ETag, ordered by path as inference orders them.
#[derive(Clone, PartialEq, Eq, Hash)]
struct InferredSchemaKey {
    origin: String,
    files: Vec<(Path, StrongObjectIdentity)>,
}

impl InferredSchemaKey {
    /// `None` unless every file has a strong ETag: only then does the key name its contents.
    fn new(origin: &ObjectStoreUrl, files: &[ObjectMeta]) -> Option<Self> {
        let mut files = files
            .iter()
            .map(|meta| Some((meta.location.clone(), strong_object_identity(meta)?)))
            .collect::<Option<Vec<_>>>()?;
        files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Some(Self {
            origin: origin.as_str().to_owned(),
            files,
        })
    }
}

/// Weighs an entry by its file count, so the memo is bounded by files remembered.
#[derive(Clone)]
struct InferredSchemaWeigher;

impl quick_cache::Weighter<InferredSchemaKey, (TableParquetOptions, SchemaRef)>
    for InferredSchemaWeigher
{
    fn weight(&self, key: &InferredSchemaKey, _: &(TableParquetOptions, SchemaRef)) -> u64 {
        u64::try_from(key.files.len())
            .unwrap_or(u64::MAX)
            .saturating_add(1)
    }
}

/// Parquet schemas already inferred, for one engine. Inference is a function of each file's
/// footer and the format options alone, so when every file's origin, path and strong ETag are
/// unchanged and the options are equal, the schema is the same and no footer is read or
/// converted again. Any rewritten, added or removed file changes the key. Like the footer
/// cache, it belongs to one engine: another engine may map the same origin to another endpoint.
pub(crate) struct ParquetSchemaMemo(
    quick_cache::sync::Cache<
        InferredSchemaKey,
        (TableParquetOptions, SchemaRef),
        InferredSchemaWeigher,
    >,
);

impl Default for ParquetSchemaMemo {
    fn default() -> Self {
        // Bounded by files remembered, not by sources.
        Self(quick_cache::sync::Cache::with_weighter(
            256,
            200_000,
            InferredSchemaWeigher,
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
/// through the footer cache that statistics and scans use, validated by its ETag. Inference
/// would otherwise warm only DataFusion's path-keyed entries, and statistics would fetch every
/// footer a second time. A schema already inferred from the same objects is reused (see
/// [`ParquetSchemaMemo`]).
pub(crate) async fn infer_parquet_schema(
    state: &SessionState,
    format: &ParquetFormat,
    origin: &ObjectStoreUrl,
    files: &[ObjectMeta],
    memo: &ParquetSchemaMemo,
) -> Result<SchemaRef> {
    let files: Vec<ObjectMeta> = files.iter().cloned().map(current_object).collect();
    let key = InferredSchemaKey::new(origin, &files);
    if let Some((options, schema)) = key.as_ref().and_then(|key| memo.0.get(key)) {
        if options == *format.options() {
            return Ok(schema);
        }
    }
    let schema = infer_parquet_schema_from_footers(state, format, origin, &files).await?;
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
    files: &[ObjectMeta],
) -> Result<SchemaRef> {
    let runtime = state.runtime_env();
    let caches = &runtime.cache_manager;
    let footers = Arc::new(VersionCheckedMetadata::for_objects(
        caches.get_file_metadata_cache(),
        origin.as_str(),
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
    let store = version_pinned_objects(runtime.object_store(origin)?, files.iter().cloned());
    format.infer_schema(&checked, &store, files).await
}

/// Have a Parquet scan read footers through [`VersionCheckedMetadata`], which schema inference
/// and statistics fill, instead of DataFusion's path-keyed entries. With `pin`, every read is
/// also pinned to its file's listed version. Without it, reads go to `store` as DataFusion's
/// own reader sends them, keeping the local store's single-open multi-range reads.
fn with_version_checked_footers(
    plan: Arc<dyn ExecutionPlan>,
    state: &dyn Session,
    store: Arc<dyn ObjectStore>,
    origin: &ObjectStoreUrl,
    pin: bool,
) -> Arc<dyn ExecutionPlan> {
    let Some((scan, parquet)) = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|exec| exec.downcast_to_file_source::<ParquetSource>())
    else {
        return plan;
    };
    let reader = VersionCheckedParquetReader {
        store,
        origin: origin.as_str().to_owned(),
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
    store: Arc<dyn ObjectStore>,
    origin: String,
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
            &self.origin,
            [&file.object_meta],
        ));
        let store = if self.pin {
            version_pinned_store(Arc::clone(&self.store), file.object_meta.clone())
        } else {
            Arc::clone(&self.store)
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
/// here are keyed by store origin and path, and are used and stored only for a listed object
/// with a version or strong ETag that matches, so neither another origin's object at the same
/// path nor a rewrite with the same size and time can answer. Schema inference, statistics and
/// scans share these entries, so each footer is fetched once.
struct VersionCheckedMetadata {
    inner: Arc<dyn FileMetadataCache>,
    origin: String,
    identities: HashMap<Path, StrongObjectIdentity>,
}

impl VersionCheckedMetadata {
    fn for_objects<'a>(
        inner: Arc<dyn FileMetadataCache>,
        origin: &str,
        objects: impl IntoIterator<Item = &'a ObjectMeta>,
    ) -> Self {
        let identities = objects
            .into_iter()
            .filter_map(|meta| Some((meta.location.clone(), strong_object_identity(meta)?)))
            .collect();
        Self {
            inner,
            origin: origin.to_owned(),
            identities,
        }
    }

    fn key(&self, path: &Path) -> Path {
        Path::from_iter(
            std::iter::once(self.origin.clone())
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
