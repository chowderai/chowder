//! Native tabular scans that discover files for each execution.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::object_version::{
    current_object_store, strong_object_identity, version_pinned_store, StrongObjectIdentity,
};
use crate::session::TabularSource;

use async_trait::async_trait;
use datafusion::arrow::array::BooleanArray;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{plan_err, project_schema, DFSchema, Result, ScalarValue};
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::listing::{helpers::expr_applicable_for_cols, ListingTableUrl};
use datafusion::datasource::physical_plan::parquet::{
    CachedParquetFileReaderFactory, ParquetFileReaderFactory,
};
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::datasource::TableType;
use datafusion::execution::cache::cache_manager::{
    CachedFileMetadataEntry, FileMetadataCache, FileMetadataCacheEntry,
};
use datafusion::execution::cache::CacheAccessor;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::parquet::arrow::async_reader::AsyncFileReader;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::{empty::EmptyExec, ExecutionPlan};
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
        let groups = FileGroup::new(files.into_iter().map(PartitionedFile::from).collect())
            .split_files(self.target_partitions);
        let source = self
            .format
            .file_source(TableSchema::new(Arc::clone(&self.schema), vec![]));
        let config = FileScanConfigBuilder::new(self.source.url.object_store(), source)
            .with_file_groups(groups)
            .with_projection_indices(projection.cloned())?
            .with_limit(limit)
            .build();
        self.format.create_physical_plan(state, config).await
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
        let Some((scan, parquet)) = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.downcast_to_file_source::<ParquetSource>())
        else {
            return Ok(plan);
        };
        let reader = VersionCheckedParquetReader {
            store,
            cache: state.runtime_env().cache_manager.get_file_metadata_cache(),
        };
        let source = parquet
            .clone()
            .with_parquet_file_reader_factory(Arc::new(reader));
        let config = FileScanConfigBuilder::from(scan.clone())
            .with_source(Arc::new(source))
            .build();
        Ok(DataSourceExec::from_data_source(config))
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

#[derive(Debug)]
struct VersionCheckedParquetReader {
    store: Arc<dyn ObjectStore>,
    cache: Arc<dyn FileMetadataCache>,
}

impl ParquetFileReaderFactory for VersionCheckedParquetReader {
    fn create_reader(
        &self,
        partition_index: usize,
        file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Result<Box<dyn AsyncFileReader + Send>> {
        let cache = Arc::new(VersionCheckedMetadata {
            inner: Arc::clone(&self.cache),
            identity: strong_object_identity(&file.object_meta),
        });
        let store = version_pinned_store(Arc::clone(&self.store), file.object_meta.clone());
        CachedParquetFileReaderFactory::new(store, cache).create_reader(
            partition_index,
            file,
            metadata_size_hint,
            metrics,
        )
    }
}

/// DataFusion's footer cache validates size and modification time. Verify the
/// object identity at lookup as well, including when another scan warms the cache.
struct VersionCheckedMetadata {
    inner: Arc<dyn FileMetadataCache>,
    identity: Option<StrongObjectIdentity>,
}

impl CacheAccessor<Path, CachedFileMetadataEntry> for VersionCheckedMetadata {
    fn get(&self, key: &Path) -> Option<CachedFileMetadataEntry> {
        let identity = self.identity.as_ref()?;
        self.inner
            .get(key)
            .filter(|cached| strong_object_identity(&cached.meta).as_ref() == Some(identity))
    }

    fn put(&self, key: &Path, value: CachedFileMetadataEntry) -> Option<CachedFileMetadataEntry> {
        self.inner.put(key, value)
    }

    fn remove(&self, key: &Path) -> Option<CachedFileMetadataEntry> {
        self.inner.remove(key)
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
