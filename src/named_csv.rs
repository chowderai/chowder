//! Match CSV columns by header name while retaining DataFusion's streaming parser and projections.

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{config::CsvOptions, exec_datafusion_err, Result};
use datafusion::datasource::physical_plan::CsvSource;
use datafusion::execution::session_state::SessionState;
use datafusion::physical_plan::{
    metrics::ExecutionPlanMetricsSet, projection::ProjectionExprs, ExecutionPlan,
};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::{FileOpenFuture, FileOpener};
use datafusion_datasource::projection::{ProjectionOpener, SplitProjection};
use datafusion_datasource::{source::DataSourceExec, PartitionedFile, TableSchema};
use futures::StreamExt;
use object_store::ObjectStore;
use std::collections::HashSet;
use std::sync::Arc;

pub(crate) type HeaderCell = tokio::sync::OnceCell<
    std::result::Result<Arc<Header>, Arc<datafusion::common::DataFusionError>>,
>;
pub(crate) struct Header {
    names: Vec<String>,
    _memory: datafusion::execution::memory_pool::MemoryReservation,
}

pub(crate) fn with_named_headers(
    plan: Arc<dyn ExecutionPlan>,
    state: SessionState,
) -> Result<Arc<dyn ExecutionPlan>> {
    let exec = plan
        .downcast_ref::<DataSourceExec>()
        .ok_or_else(|| exec_datafusion_err!("CSV format did not produce a file scan"))?;
    let mut config = exec
        .data_source()
        .downcast_ref::<FileScanConfig>()
        .ok_or_else(|| exec_datafusion_err!("CSV format did not produce a file config"))?
        .clone();
    config.file_source = Arc::new(NamedCsvSource {
        inner: config.file_source.clone(),
        batch_size: state.config_options().execution.batch_size,
        state,
    });
    Ok(DataSourceExec::from_data_source(config))
}

#[derive(Clone)]
struct NamedCsvSource {
    inner: Arc<dyn FileSource>,
    state: SessionState,
    batch_size: usize,
}
impl FileSource for NamedCsvSource {
    fn create_file_opener(
        &self,
        store: Arc<dyn ObjectStore>,
        config: &FileScanConfig,
        partition: usize,
    ) -> Result<Arc<dyn FileOpener>> {
        let split = SplitProjection::new(
            self.table_schema().file_schema(),
            self.projection()
                .ok_or_else(|| exec_datafusion_err!("CSV projection is missing"))?,
        );
        let inner = Arc::new(NamedCsvOpener {
            source: self.clone(),
            store,
            config: config.clone(),
            partition,
            columns: split.file_indices.clone(),
        });
        ProjectionOpener::try_new(split, inner, self.table_schema().file_schema())
    }
    fn table_schema(&self) -> &TableSchema {
        self.inner.table_schema()
    }
    fn with_batch_size(&self, size: usize) -> Arc<dyn FileSource> {
        Arc::new(Self {
            inner: self.inner.with_batch_size(size),
            batch_size: size,
            state: self.state.clone(),
        })
    }
    fn projection(&self) -> Option<&ProjectionExprs> {
        self.inner.projection()
    }
    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        self.inner.metrics()
    }
    fn file_type(&self) -> &str {
        "csv"
    }
    fn fmt_extra(
        &self,
        t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        self.inner.fmt_extra(t, f)
    }
    fn supports_repartitioning(&self) -> bool {
        self.inner.supports_repartitioning()
    }
    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn FileSource>>> {
        Ok(self
            .inner
            .try_pushdown_projection(projection)?
            .map(|inner| {
                Arc::new(Self {
                    inner,
                    ..self.clone()
                }) as Arc<dyn FileSource>
            }))
    }
}
struct NamedCsvOpener {
    source: NamedCsvSource,
    store: Arc<dyn ObjectStore>,
    config: FileScanConfig,
    partition: usize,
    columns: Vec<usize>,
}
impl FileOpener for NamedCsvOpener {
    fn open(&self, file: PartitionedFile) -> Result<FileOpenFuture> {
        let store = self.store.clone();
        let source = self.source.clone();
        let config = self.config.clone();
        let columns = self.columns.clone();
        let partition = self.partition;
        Ok(Box::pin(async move {
            let csv = source
                .inner
                .downcast_ref::<CsvSource>()
                .ok_or_else(|| exec_datafusion_err!("named CSV source is not CSV"))?;
            let header = read_header(&source.state, store.clone(), &file, &config, csv).await?;
            // Blank lines contain no header record; there is nothing for a decoder to read.
            if header.names.is_empty() {
                return Ok(futures::stream::empty().boxed());
            }
            let bound = source.table_schema().file_schema();
            let fields: Vec<_> = header
                .names
                .iter()
                .map(|name| {
                    bound
                        .field_with_name(name)
                        .cloned()
                        .unwrap_or_else(|_| Field::new(name, DataType::Utf8, true))
                })
                .collect();
            let schema = Arc::new(Schema::new_with_metadata(fields, bound.metadata().clone()));
            let mut indices = Vec::new();
            for column in columns {
                let name = bound.field(column).name();
                indices.push(header.names.iter().position(|h|h==name).ok_or_else(||exec_datafusion_err!("read_csv: {} is missing bound column {name:?}; recreate the relation to infer its current schema",file.object_meta.location))?);
            }
            let options = CsvOptions {
                has_header: Some(true),
                delimiter: csv.delimiter(),
                quote: csv.quote(),
                escape: csv.escape(),
                terminator: csv.terminator(),
                comment: csv.comment(),
                truncated_rows: Some(csv.truncate_rows()),
                newlines_in_values: Some(csv.newlines_in_values()),
                ..Default::default()
            };
            let actual = CsvSource::new(TableSchema::new(schema.clone(), vec![]))
                .with_csv_options(options)
                .with_batch_size(source.batch_size);
            let actual = actual
                .try_pushdown_projection(&ProjectionExprs::from_indices(&indices, &schema))?
                .ok_or_else(|| exec_datafusion_err!("CSV column projection was rejected"))?;
            let opened = actual
                .create_file_opener(store, &config, partition)?
                .open(file)?;
            for metric in actual.metrics().clone_inner().iter() {
                source.metrics().register(metric.clone());
            }
            opened.await
        }))
    }
}

async fn read_header(
    state: &SessionState,
    store: Arc<dyn ObjectStore>,
    file: &PartitionedFile,
    config: &FileScanConfig,
    csv: &CsvSource,
) -> Result<Arc<Header>> {
    let read = || async {
        use futures::{AsyncReadExt, TryStreamExt};
        use object_store::ObjectStoreExt;
        // Stop the response stream after the header; ordinary HTTP servers need not support ranges.
        let mut reader = store
            .get(&file.object_meta.location)
            .await?
            .into_stream()
            .map_err(std::io::Error::other)
            .into_async_read();
        let mut bytes = Vec::new();
        let mut target = 8192_usize.min(file.object_meta.size as usize);
        let memory = datafusion::execution::memory_pool::MemoryConsumer::new("CSV header")
            .register(&state.runtime_env().memory_pool);
        let names = loop {
            memory.try_grow(target.saturating_sub(bytes.len()))?;
            let wanted = target - bytes.len();
            let read = (&mut reader)
                .take(wanted as u64)
                .read_to_end(&mut bytes)
                .await?;
            if read != wanted {
                return Err(exec_datafusion_err!(
                    "read_csv: {} changed while reading its header",
                    file.object_meta.location
                ));
            }
            let mut options = csv::ReaderBuilder::new();
            options
                .has_headers(true)
                .delimiter(csv.delimiter())
                .quote(csv.quote())
                .escape(csv.escape())
                .comment(csv.comment());
            if let Some(terminator) = csv.terminator() {
                options.terminator(csv::Terminator::Any(terminator));
            }
            let mut parsed = options.from_reader(bytes.as_slice());
            let header = parsed
                .byte_headers()
                .map_err(|e| {
                    exec_datafusion_err!(
                        "read_csv: invalid header in {}: {e}",
                        file.object_meta.location
                    )
                })?
                .clone();
            if parsed.position().byte() < bytes.len() as u64
                || bytes.len() as u64 >= file.object_meta.size
            {
                break header
                    .iter()
                    .map(|field| {
                        String::from_utf8(field.to_vec()).map_err(|e| {
                            exec_datafusion_err!(
                                "read_csv: invalid UTF-8 header in {}: {e}",
                                file.object_meta.location
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
            }
            target = target.saturating_mul(2).min(file.object_meta.size as usize);
        };
        if names.iter().collect::<HashSet<_>>().len() != names.len() {
            return Err(exec_datafusion_err!(
                "read_csv: duplicate header names in {}",
                file.object_meta.location
            ));
        }
        let memory = datafusion::execution::memory_pool::MemoryConsumer::new("CSV headers")
            .register(&state.runtime_env().memory_pool);
        memory.try_grow(
            names
                .iter()
                .map(|s| std::mem::size_of::<String>() + s.len())
                .sum(),
        )?;
        Ok(Arc::new(Header {
            names,
            _memory: memory,
        }))
    };
    if let Some(scope) = state
        .config()
        .get_extension::<crate::tabular_source::ExecutionSources>()
    {
        let key = format!("{}:{}", config.object_store_url, file.object_meta.location);
        let cell = scope
            .headers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_insert_with(|| Arc::new(HeaderCell::new()))
            .clone();
        cell.get_or_init(|| async { read().await.map_err(Arc::new) })
            .await
            .clone()
            .map_err(datafusion::common::DataFusionError::Shared)
    } else {
        read().await
    }
}
