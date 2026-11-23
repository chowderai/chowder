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
use futures::TryStreamExt;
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

#[derive(Debug)]
pub(crate) struct DirectorySource {
    url: ListingTableUrl,
    extensions: &'static [&'static str],
}

impl DirectorySource {
    pub(crate) fn new(kind: &str, url: ListingTableUrl) -> Result<Self> {
        Ok(Self {
            url,
            extensions: directory_extensions(kind)?,
        })
    }

    pub(crate) async fn discover(&self, state: &dyn Session) -> Result<Vec<ObjectMeta>> {
        let mut config = state.config().clone();
        config
            .options_mut()
            .execution
            .listing_table_ignore_subdirectory = false;
        let directory_state = SessionStateBuilder::new()
            .with_config(config)
            .with_runtime_env(Arc::clone(state.runtime_env()))
            .build();
        let store = state.runtime_env().object_store(self.url.object_store())?;
        let mut listed = self
            .url
            .list_all_files(&directory_state, store.as_ref(), "")
            .await?;
        let mut files = Vec::new();
        while let Some(file) = listed.try_next().await? {
            if file.size == 0
                || !file.location.extension().is_some_and(|extension| {
                    self.extensions
                        .iter()
                        .any(|allowed| extension.eq_ignore_ascii_case(allowed))
                })
            {
                continue;
            }
            let relative = file
                .location
                .as_ref()
                .strip_prefix(self.url.prefix().as_ref())
                .unwrap_or_default()
                .trim_start_matches('/');
            let (directories, filename) = relative.rsplit_once('/').unwrap_or(("", relative));
            // ListingTable already traversed Hive partition folders, including underscore names.
            if filename.starts_with('.')
                || directories.split('/').any(|part| {
                    part.starts_with('.') || (part.starts_with('_') && !part.contains('='))
                })
            {
                continue;
            }
            files.push(file);
        }
        Ok(files)
    }
}

/// Keep the bound schema and source selector; each scan uses its execution's current listing.
/// Discovered metadata feeds FileScanConfig directly, avoiding per-file HEAD requests.
#[derive(Debug)]
pub(crate) struct TabularTable {
    schema: SchemaRef,
    source: DirectorySource,
    format: Arc<dyn FileFormat>,
    target_partitions: usize,
}

impl TabularTable {
    pub(crate) fn new(
        schema: SchemaRef,
        source: DirectorySource,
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
        let files = self.source.discover(state).await?;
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
