//! Validate ordered CSV headers while retaining DataFusion's CSV decoder.

use std::fmt;
use std::io::{Seek, SeekFrom};
use std::sync::Arc;

use async_trait::async_trait;
use csv_core::ReadRecordResult;
use datafusion::arrow::csv::reader::Format;
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::catalog::Session;
use datafusion::common::{exec_datafusion_err, Result};
use datafusion::datasource::file_format::{csv::CsvFormat, DEFAULT_SCHEMA_INFER_MAX_RECORD};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::projection::ProjectionExprs;
use datafusion::physical_plan::{DisplayFormatType, ExecutionPlan};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::source::DataSourceExec;
use datafusion_datasource::TableSchema;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

pub(crate) async fn infer_schema(
    csv: &CsvFormat,
    state: &dyn Session,
    store: &Arc<dyn ObjectStore>,
    files: &[ObjectMeta],
) -> Result<SchemaRef> {
    let mut remaining = csv
        .options()
        .schema_infer_max_rec
        .unwrap_or(DEFAULT_SCHEMA_INFER_MAX_RECORD);
    let mut schemas: Vec<Schema> = Vec::new();
    for file in files {
        let input = store.get(&file.location).await?.into_stream();
        let chunks = csv
            .read_to_delimited_chunks_from_stream(input.map_err(Into::into).boxed())
            .await;
        let (schema, records) = csv
            .infer_schema_from_stream(state, remaining, chunks)
            .await
            .map_err(|err| err.context(format!("reading CSV file {}", file.location)))?;
        if !schema.fields().is_empty() {
            if let Some(first) = schemas.first() {
                check_names(
                    &file.location,
                    first,
                    schema.fields().iter().map(|field| field.name().as_str()),
                )?;
            }
            schemas.push(schema);
        }
        remaining -= records;
        if remaining == 0 {
            break;
        }
    }
    Ok(Arc::new(Schema::try_merge(schemas)?))
}

fn check_names<'a>(
    path: &Path,
    expected: &Schema,
    names: impl Iterator<Item = &'a str> + Clone,
) -> Result<()> {
    let fields = || expected.fields().iter().map(|field| field.name().as_str());
    if !names.clone().eq(fields()) {
        return Err(exec_datafusion_err!(
            "CSV header mismatch in {path}: expected {:?}, found {:?}",
            fields().collect::<Vec<_>>(),
            names.collect::<Vec<_>>()
        ));
    }
    Ok(())
}

pub(crate) fn check_scan_headers(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    let config = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
        .ok_or_else(|| exec_datafusion_err!("CSV did not produce a file scan"))?;
    let mut config = config.clone();
    config.file_source = Arc::new(CheckedCsvSource(config.file_source));
    Ok(DataSourceExec::from_data_source(config))
}

struct CheckedCsvSource(Arc<dyn FileSource>);

impl FileSource for CheckedCsvSource {
    fn create_file_opener(
        &self,
        store: Arc<dyn ObjectStore>,
        config: &FileScanConfig,
        partition: usize,
    ) -> Result<Arc<dyn FileOpener>> {
        let store = Arc::new(HeaderStore {
            inner: store,
            schema: Arc::clone(self.table_schema().file_schema()),
        });
        self.0.create_file_opener(store, config, partition)
    }

    fn table_schema(&self) -> &TableSchema {
        self.0.table_schema()
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        Arc::new(Self(self.0.with_batch_size(batch_size)))
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn FileSource>>> {
        Ok(self
            .0
            .try_pushdown_projection(projection)?
            .map(|source| Arc::new(Self(source)) as Arc<dyn FileSource>))
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        self.0.projection()
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        self.0.metrics()
    }

    fn file_type(&self) -> &str {
        self.0.file_type()
    }

    fn fmt_extra(&self, format: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.fmt_extra(format, f)
    }

    fn supports_repartitioning(&self) -> bool {
        // Each file must be validated from byte zero before its rows are emitted.
        // Different files can still be read in parallel.
        false
    }
}

#[derive(Debug)]
struct HeaderStore {
    inner: Arc<dyn ObjectStore>,
    schema: SchemaRef,
}

impl fmt::Display for HeaderStore {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

#[async_trait]
impl ObjectStore for HeaderStore {
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
        let mut result = self.inner.get_opts(path, opts).await?;
        match &mut result.payload {
            GetResultPayload::File(file, _) => {
                // Keep the local decoder and the already-open descriptor.
                let validation = (|| -> Result<()> {
                    let (header, _) = Format::default()
                        .with_header(true)
                        .infer_schema(&mut *file, Some(0))?;
                    file.seek(SeekFrom::Start(0))?;
                    if header.fields().is_empty() {
                        return Ok(());
                    }
                    check_names(
                        path,
                        &self.schema,
                        header.fields().iter().map(|field| field.name().as_str()),
                    )
                })();
                validation.map_err(header_error)?;
            }
            GetResultPayload::Stream(input) => {
                let mut bytes = std::mem::replace(input, stream::empty().boxed());
                let mut header = Some(StreamHeader::new());
                let path = path.clone();
                let schema = Arc::clone(&self.schema);
                *input = stream::poll_fn(move |cx| {
                    let chunk = std::task::ready!(bytes.poll_next_unpin(cx));
                    if let (Some(check), Some(Ok(chunk))) = (&mut header, &chunk) {
                        match check.consume(chunk, false, &path, &schema) {
                            Ok(true) => header = None,
                            Ok(false) => {}
                            Err(err) => {
                                header = None;
                                bytes = stream::empty().boxed();
                                return std::task::Poll::Ready(Some(Err(header_error(err))));
                            }
                        }
                    } else if let (Some(mut check), None) = (header.take(), &chunk) {
                        if let Err(err) = check.consume(&[], true, &path, &schema) {
                            return std::task::Poll::Ready(Some(Err(header_error(err))));
                        }
                    }
                    std::task::Poll::Ready(chunk)
                })
                .boxed();
            }
        }
        Ok(result)
    }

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

    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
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

fn header_error(error: datafusion::common::DataFusionError) -> object_store::Error {
    object_store::Error::Generic {
        store: "native CSV",
        source: Box::new(error),
    }
}

struct StreamHeader {
    reader: csv_core::Reader,
    prefix: Vec<u8>,
    data: Vec<u8>,
    ends: Vec<usize>,
}

impl StreamHeader {
    fn new() -> Self {
        Self {
            reader: csv_core::Reader::new(),
            prefix: Vec::new(),
            data: Vec::new(),
            ends: Vec::new(),
        }
    }

    fn consume(
        &mut self,
        mut input: &[u8],
        eof: bool,
        path: &Path,
        schema: &Schema,
    ) -> Result<bool> {
        // The CSV parser must get all three possible BOM bytes on its first call.
        if self.prefix.len() < 3 {
            let count = input.len().min(3 - self.prefix.len());
            self.prefix.extend_from_slice(&input[..count]);
            input = &input[count..];
            if self.prefix.len() < 3 && !eof {
                return Ok(false);
            }
            let prefix = self.prefix.clone();
            if !prefix.is_empty() && self.read(&prefix, path, schema)? {
                return Ok(true);
            }
        }
        if input.is_empty() && !eof {
            return Ok(false);
        }
        self.read(input, path, schema)
    }

    fn read(&mut self, mut input: &[u8], path: &Path, schema: &Schema) -> Result<bool> {
        let mut data = [0; 1024];
        let mut ends = [0; 64];
        loop {
            let (result, consumed, written, fields) =
                self.reader.read_record(input, &mut data, &mut ends);
            input = &input[consumed..];
            self.data.extend_from_slice(&data[..written]);
            self.ends.extend_from_slice(&ends[..fields]);
            match result {
                ReadRecordResult::InputEmpty => return Ok(false),
                ReadRecordResult::End => return Ok(true),
                ReadRecordResult::Record => {
                    let mut names = Vec::with_capacity(self.ends.len());
                    let mut start = 0;
                    for &end in &self.ends {
                        let name = std::str::from_utf8(&self.data[start..end]).map_err(|_| {
                            exec_datafusion_err!("invalid UTF-8 in CSV header in {path}")
                        })?;
                        names.push(name);
                        start = end;
                    }
                    check_names(path, schema, names.into_iter())?;
                    return Ok(true);
                }
                ReadRecordResult::OutputFull | ReadRecordResult::OutputEndsFull => {}
            }
        }
    }
}
