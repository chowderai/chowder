//! Native format scans over files whose metadata was already discovered during planning.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{project_schema, Result};
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::TableType;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::{empty::EmptyExec, ExecutionPlan};
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::{PartitionedFile, TableSchema};
use object_store::ObjectMeta;

/// Retain discovery metadata through physical planning so selected files need no second listing
/// or per-file HEAD. DataFusion still owns decoding, projection, pruning and range repartitioning.
#[derive(Debug)]
pub(crate) struct TabularTable {
    schema: SchemaRef,
    object_store_url: ObjectStoreUrl,
    format: Arc<dyn FileFormat>,
    files: Vec<PartitionedFile>,
    target_partitions: usize,
}

impl TabularTable {
    pub(crate) fn new(
        schema: SchemaRef,
        object_store_url: ObjectStoreUrl,
        format: Arc<dyn FileFormat>,
        files: Vec<ObjectMeta>,
        target_partitions: usize,
    ) -> Self {
        Self {
            schema,
            object_store_url,
            format,
            files: files.into_iter().map(PartitionedFile::from).collect(),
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
        if self.files.is_empty() {
            return Ok(Arc::new(EmptyExec::new(project_schema(
                &self.schema,
                projection,
            )?)));
        }
        let groups = FileGroup::new(self.files.clone()).split_files(self.target_partitions);
        let source = self
            .format
            .file_source(TableSchema::new(Arc::clone(&self.schema), vec![]));
        let config = FileScanConfigBuilder::new(self.object_store_url.clone(), source)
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
