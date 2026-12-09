//! Native tabular scans that discover files for each execution.

use std::sync::Arc;

use crate::session::TabularSource;

use async_trait::async_trait;
use datafusion::arrow::array::BooleanArray;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{plan_err, project_schema, DFSchema, Result, ScalarValue};
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::listing::{helpers::expr_applicable_for_cols, ListingTableUrl};
use datafusion::datasource::TableType;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::{empty::EmptyExec, ExecutionPlan};
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::{PartitionedFile, TableSchema};
use futures::{stream, StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::ObjectStoreExt;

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
pub(crate) struct PartitionedParquetTable {
    schema: TableSchema,
    store_url: ObjectStoreUrl,
    files: Vec<Path>,
    partitions: RecordBatch,
    format: Arc<dyn FileFormat>,
}

impl PartitionedParquetTable {
    pub(crate) fn try_new(
        file_schema: SchemaRef,
        paths: Vec<String>,
        partitions: RecordBatch,
        format: Arc<dyn FileFormat>,
    ) -> Result<Self> {
        let files = paths
            .iter()
            .map(ListingTableUrl::parse)
            .collect::<Result<Vec<_>>>()?;
        let Some(first) = files.first() else {
            return plan_err!("partitioned Parquet needs at least one file");
        };
        let store_url = first.object_store();
        if partitions.num_rows() != files.len()
            || files.iter().any(|file| {
                file.is_collection()
                    || file.get_glob().is_some()
                    || file.object_store() != store_url
            })
        {
            return plan_err!("expected explicit partitioned Parquet files from one object store");
        }
        Ok(Self {
            schema: TableSchema::new(file_schema, partitions.schema().fields().to_vec()),
            store_url,
            files: files.iter().map(|file| file.prefix().clone()).collect(),
            partitions,
            format,
        })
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
impl TableProvider for PartitionedParquetTable {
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
        let execution = &state.config_options().execution;
        let store = &store;
        let files = stream::iter(matching)
            .map(|index| async move {
                let values = self
                    .partitions
                    .columns()
                    .iter()
                    .map(|column| ScalarValue::try_from_array(column, index))
                    .collect::<Result<Vec<_>>>()?;
                let meta = store.head(&self.files[index]).await?;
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
        self.format.create_physical_plan(state, config).await
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}
