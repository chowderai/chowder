//! Native tabular scans that discover files for each execution.

use std::sync::Arc;

use crate::session::TabularSource;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{project_schema, Result};
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::TableType;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::{empty::EmptyExec, ExecutionPlan};
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::{PartitionedFile, TableSchema};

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
        let plan = self.format.create_physical_plan(state, config).await?;
        if self
            .format
            .downcast_ref::<datafusion::datasource::file_format::csv::CsvFormat>()
            .is_some()
        {
            crate::csv_headers::check_scan_headers(plan)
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
