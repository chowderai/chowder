//! DataFusion-native line-grain source for `read_text`.
//!
//! The source deliberately has two physical shapes:
//! - scans that need `line_number` keep each file whole, because an exact per-file ordinal cannot be
//!   derived independently inside arbitrary byte ranges;
//! - other scans advertise byte-range repartitioning and align every range to newline boundaries,
//!   allowing one large file to feed all DataFusion partitions.
//!
//! File discovery stays at plan time so chowder can preserve its existing recursive `.txt`/`.log`
//! selection and the user-facing `source` spelling. Bytes are opened only by the `FileOpener`, and
//! dropping the stream cancels further reads promptly.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use datafusion::arrow::array::{
    ArrayRef, Int64Array, RecordBatch, RecordBatchOptions, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::config::ConfigOptions;
use datafusion::common::{exec_datafusion_err, Result, ScalarValue};
use datafusion::datasource::physical_plan::{FileOpenFuture, FileOpener, FileScanConfig};
use datafusion::datasource::TableType;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::logical_expr::{Expr, Operator};
use datafusion::physical_expr::projection::ProjectionExprs;
use datafusion::physical_expr::{
    expressions::{BinaryExpr, Column, Literal},
    PhysicalExpr,
};
use datafusion::physical_plan::filter_pushdown::{FilterPushdownPropagation, PushedDown};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::{DisplayFormatType, ExecutionPlan};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::projection::{ProjectionOpener, SplitProjection};
use datafusion_datasource::source::DataSourceExec;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::TableSchema;
use datafusion_datasource_json::boundary_stream::AlignedBoundaryStream;
use futures::stream::{self, BoxStream};
use futures::StreamExt;
use object_store::{ObjectStore, ObjectStoreExt};

use crate::object_version::version_pinned_store;

/// The canonical schema of `read_text`: one row per line.
pub(crate) fn text_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("source", DataType::Utf8, false),
        Field::new("line_number", DataType::Int64, false),
        Field::new("content", DataType::Utf8, false),
    ]))
}

/// Fixed-schema table over an explicit, already-discovered file set.
///
/// Keeping the `PartitionedFile`s here is load-bearing for remote scans: discovery already returned
/// each object's size, so physical planning must not turn the URLs back into a `ListingTable` and
/// issue one `HEAD` per file. The source still uses DataFusion's normal `FileScanConfig`, physical
/// projection/filter pushdown, file grouping, and range repartitioning.
#[derive(Debug)]
pub(crate) struct TextTable {
    schema: SchemaRef,
    object_store_url: ObjectStoreUrl,
    files: Vec<PartitionedFile>,
    display_sources: Arc<HashMap<String, String>>,
}

impl TextTable {
    pub(crate) fn new(
        object_store_url: ObjectStoreUrl,
        files: Vec<PartitionedFile>,
        mut display_sources: HashMap<String, String>,
    ) -> Self {
        // Most scan/display spellings are identical. Retain only aliases (HF and normalized Azure)
        // instead of a second full path index for large listings.
        display_sources.retain(|location, display| {
            source_from_location(&object_store_url, location) != *display
        });
        Self {
            schema: text_schema(),
            object_store_url,
            files,
            display_sources: Arc::new(display_sources),
        }
    }
}

#[async_trait]
impl TableProvider for TextTable {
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
        let target_partitions = state.config_options().execution.target_partitions.max(1);
        let file_groups = group_whole_files(&self.files, target_partitions);
        let source = Arc::new(TextSource::new(
            Arc::clone(&self.schema).into(),
            Arc::clone(&self.display_sources),
        ));
        let config = FileScanConfigBuilder::new(self.object_store_url.clone(), source)
            .with_file_groups(file_groups)
            .with_projection_indices(projection.cloned())?
            .with_limit(limit)
            .build();
        Ok(DataSourceExec::from_data_source(config))
    }
}

/// Balance complete files across the initial source partitions. Large-file byte-range splitting is
/// a later physical-optimizer decision and is projection-aware through
/// `TextSource::supports_repartitioning`; this stage never creates ranges, so exact per-file line
/// ordinals remain possible while multiple files still scan concurrently.
fn group_whole_files(files: &[PartitionedFile], target_partitions: usize) -> Vec<FileGroup> {
    if files.is_empty() {
        return vec![];
    }
    let group_count = target_partitions.max(1).min(files.len());
    let mut groups: Vec<Vec<PartitionedFile>> = vec![vec![]; group_count];
    let mut loads = (0..group_count)
        .map(|index| Reverse((0_u64, index)))
        .collect::<BinaryHeap<_>>();
    let mut by_size = files.iter().cloned().enumerate().collect::<Vec<_>>();
    by_size.sort_by(|(left_index, left), (right_index, right)| {
        right
            .object_meta
            .size
            .cmp(&left.object_meta.size)
            .then_with(|| left_index.cmp(right_index))
    });
    for (_index, file) in by_size {
        let Reverse((assigned_bytes, group)) = loads
            .pop()
            .expect("at least one file group exists for a non-empty file set");
        let new_assigned_bytes = assigned_bytes.saturating_add(file.object_meta.size);
        groups[group].push(file);
        loads.push(Reverse((new_assigned_bytes, group)));
    }
    groups.into_iter().map(FileGroup::new).collect()
}

/// Projection-aware physical source for text lines.
#[derive(Clone)]
struct TextSource {
    table_schema: TableSchema,
    batch_size: Option<usize>,
    metrics: ExecutionPlanMetricsSet,
    projection: SplitProjection,
    display_sources: Arc<HashMap<String, String>>,
    /// Exclusive per-file row ceiling derived from a structural `line_number` predicate.
    line_ceiling: Option<i64>,
}

impl TextSource {
    fn new(table_schema: TableSchema, display_sources: Arc<HashMap<String, String>>) -> Self {
        Self {
            projection: SplitProjection::unprojected(&table_schema),
            table_schema,
            batch_size: None,
            metrics: ExecutionPlanMetricsSet::new(),
            display_sources,
            line_ceiling: None,
        }
    }

    fn needs_column(&self, name: &str) -> bool {
        let index = self
            .table_schema
            .file_schema()
            .index_of(name)
            .unwrap_or_else(|_| panic!("read_text canonical schema is missing {name:?}"));
        self.projection.file_indices.contains(&index)
    }

    fn needs_line_number(&self) -> bool {
        self.needs_column("line_number")
    }
}

impl FileSource for TextSource {
    fn create_file_opener(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        _partition: usize,
    ) -> Result<Arc<dyn FileOpener>> {
        let file_schema = self.table_schema.file_schema();
        let projected_schema = Arc::new(file_schema.project(&self.projection.file_indices)?);
        let opener: Arc<dyn FileOpener> = Arc::new(TextOpener {
            batch_size: self
                .batch_size
                .expect("batch size must be set before creating a text opener"),
            projected_schema,
            object_store,
            object_store_url: base_config.object_store_url.clone(),
            display_sources: Arc::clone(&self.display_sources),
            line_ceiling: self.line_ceiling,
        });

        ProjectionOpener::try_new(self.projection.clone(), opener, file_schema)
    }

    fn table_schema(&self) -> &TableSchema {
        &self.table_schema
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        let mut source = self.clone();
        source.batch_size = Some(batch_size);
        Arc::new(source)
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn FileSource>>> {
        let mut source = self.clone();
        let merged = self.projection.source.try_merge(projection)?;
        source.projection = SplitProjection::new(self.table_schema.file_schema(), &merged);
        Ok(Some(Arc::new(source)))
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        Some(&self.projection.source)
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        &self.metrics
    }

    fn file_type(&self) -> &str {
        "text"
    }

    fn fmt_extra(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        if let Some(ceiling) = self.line_ceiling {
            write!(f, ", line_ceiling={ceiling}")?;
        }
        Ok(())
    }

    fn supports_repartitioning(&self) -> bool {
        !self.needs_line_number()
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        let ceiling = filters
            .iter()
            .filter_map(|filter| line_number_ceiling(filter.as_ref()))
            .fold(self.line_ceiling, |current, candidate| {
                Some(current.map_or(candidate, |value| value.min(candidate)))
            });
        if ceiling == self.line_ceiling {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            ));
        }

        let mut source = self.clone();
        source.line_ceiling = ceiling;
        // This is an inexact work bound: the retained FilterExec still evaluates the predicate.
        Ok(FilterPushdownPropagation::with_parent_pushdown_result(vec![
            PushedDown::No;
            filters.len()
        ])
        .with_updated_node(Arc::new(source)))
    }
}

struct TextOpener {
    batch_size: usize,
    projected_schema: SchemaRef,
    object_store: Arc<dyn ObjectStore>,
    object_store_url: ObjectStoreUrl,
    display_sources: Arc<HashMap<String, String>>,
    line_ceiling: Option<i64>,
}

impl FileOpener for TextOpener {
    fn open(&self, file: PartitionedFile) -> Result<FileOpenFuture> {
        let exact_http_store = file.extension::<Arc<dyn ObjectStore>>();
        let uses_root_key = exact_http_store.is_some();
        let store = exact_http_store
            .cloned()
            .unwrap_or_else(|| Arc::clone(&self.object_store));
        let schema = Arc::clone(&self.projected_schema);
        let batch_size = self.batch_size;
        let line_ceiling = self.line_ceiling;
        let object_store_url = self.object_store_url.clone();
        let display_sources = Arc::clone(&self.display_sources);

        Ok(Box::pin(async move {
            let mut meta = file.object_meta;
            let display_source = display_sources
                .get(meta.location.as_ref())
                .cloned()
                .unwrap_or_else(|| source_from_location(&object_store_url, meta.location.as_ref()));
            if uses_root_key {
                meta.location = object_store::path::Path::default();
            }
            let location = meta.location.clone();
            let size = meta.size;
            let pinned_store = version_pinned_store(store, meta);
            let starts_at_file_start = file.range.as_ref().is_none_or(|range| range.start == 0);
            let input: object_store::Result<BoxStream<'static, object_store::Result<Bytes>>> =
                if let Some(range) = file.range {
                    let start =
                        u64::try_from(range.start).map_err(|_| object_store::Error::Generic {
                            store: "read_text",
                            source: format!("negative text range start {}", range.start).into(),
                        })?;
                    let end =
                        u64::try_from(range.end).map_err(|_| object_store::Error::Generic {
                            store: "read_text",
                            source: format!("negative text range end {}", range.end).into(),
                        })?;
                    AlignedBoundaryStream::new(
                        Arc::clone(&pinned_store),
                        location.clone(),
                        start,
                        end,
                        size,
                        b'\n',
                    )
                    .await
                    .map(|stream| stream.boxed())
                } else {
                    pinned_store
                        .get(&location)
                        .await
                        .map(|result| result.into_stream())
                };

            let input = match input {
                Ok(input) => input,
                Err(error) => {
                    return Err(exec_datafusion_err!(
                        "read_text: opening {display_source:?} failed: {error}"
                    ));
                }
            };
            let state = TextStreamState {
                input,
                decoder: crate::text_lines::LineDecoder::new(schema.index_of("content").is_ok()),
                next_line_index: 0,
                starts_at_file_start,
                display_source,
                schema,
                batch_size,
                line_ceiling,
            };
            Ok(stream::unfold(state, next_text_batch).boxed())
        }))
    }
}

struct TextStreamState {
    input: BoxStream<'static, object_store::Result<Bytes>>,
    decoder: crate::text_lines::LineDecoder,
    next_line_index: i64,
    starts_at_file_start: bool,
    display_source: String,
    schema: SchemaRef,
    batch_size: usize,
    line_ceiling: Option<i64>,
}

async fn next_text_batch(
    mut state: TextStreamState,
) -> Option<(Result<RecordBatch>, TextStreamState)> {
    let remaining = state
        .line_ceiling
        .map(|ceiling| ceiling.saturating_sub(state.next_line_index));
    if remaining.is_some_and(|remaining| remaining <= 0) {
        return None;
    }
    let target_rows = remaining
        .and_then(|remaining| usize::try_from(remaining).ok())
        .map_or(state.batch_size, |remaining| {
            remaining.min(state.batch_size)
        });
    let mut content = state
        .schema
        .index_of("content")
        .is_ok()
        .then(|| Vec::with_capacity(target_rows));
    let mut rows = 0;
    while rows < target_rows {
        if let Some(line) = state.decoder.next_line() {
            if let Some(content) = &mut content {
                content.push(line.expect("content decoder matches projection"));
            }
            rows += 1;
            continue;
        }
        if state.decoder.done {
            break;
        }
        match state.input.next().await {
            Some(Ok(chunk)) => state.decoder.push(chunk),
            Some(Err(error)) => {
                // A failed read cannot turn an incomplete tail into a successful EOF.
                state.decoder = crate::text_lines::LineDecoder::new(false);
                state.decoder.done = true;
                return Some((
                    Err(exec_datafusion_err!(
                        "read_text: reading {:?} failed: {error}",
                        state.display_source
                    )),
                    state,
                ));
            }
            None => state.decoder.done = true,
        }
    }
    if rows == 0 {
        return None;
    }
    let start = state.next_line_index;
    state.next_line_index += i64::try_from(rows).unwrap_or(i64::MAX);
    let result = build_batch(&state, start, rows, content);
    Some((result, state))
}

/// An exclusive row ceiling that is safe to apply before the retained physical filter.
fn line_number_ceiling(expr: &dyn PhysicalExpr) -> Option<i64> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    if *binary.op() == Operator::And {
        return match (
            line_number_ceiling(binary.left().as_ref()),
            line_number_ceiling(binary.right().as_ref()),
        ) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (left, right) => left.or(right),
        };
    }

    let direct = binary
        .left()
        .downcast_ref::<Column>()
        .filter(|column| column.name() == "line_number")
        .and_then(|_| literal_i64(binary.right().as_ref()))
        .and_then(|value| upper_ceiling(*binary.op(), value));
    if direct.is_some() {
        return direct;
    }

    binary
        .right()
        .downcast_ref::<Column>()
        .filter(|column| column.name() == "line_number")
        .and_then(|_| literal_i64(binary.left().as_ref()))
        .and_then(|value| binary.op().swap().and_then(|op| upper_ceiling(op, value)))
}

fn literal_i64(expr: &dyn PhysicalExpr) -> Option<i64> {
    match expr.downcast_ref::<Literal>()?.value() {
        ScalarValue::Int8(Some(value)) => Some(i64::from(*value)),
        ScalarValue::Int16(Some(value)) => Some(i64::from(*value)),
        ScalarValue::Int32(Some(value)) => Some(i64::from(*value)),
        ScalarValue::Int64(Some(value)) => Some(*value),
        ScalarValue::UInt8(Some(value)) => Some(i64::from(*value)),
        ScalarValue::UInt16(Some(value)) => Some(i64::from(*value)),
        ScalarValue::UInt32(Some(value)) => Some(i64::from(*value)),
        ScalarValue::UInt64(Some(value)) => i64::try_from(*value).ok(),
        _ => None,
    }
}

fn upper_ceiling(operator: Operator, value: i64) -> Option<i64> {
    match operator {
        Operator::Lt => Some(value.saturating_sub(1).max(0)),
        Operator::LtEq | Operator::Eq => Some(value.max(0)),
        _ => None,
    }
}

fn build_batch(
    state: &TextStreamState,
    start: i64,
    rows: usize,
    mut content: Option<Vec<String>>,
) -> Result<RecordBatch> {
    if state.schema.fields().is_empty() {
        return RecordBatch::try_new_with_options(
            Arc::clone(&state.schema),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(Into::into);
    }

    let mut columns: Vec<ArrayRef> = Vec::with_capacity(state.schema.fields().len());
    for field in state.schema.fields() {
        let column: ArrayRef = match field.name().as_str() {
            "source" => Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                state.display_source.as_str(),
                rows,
            ))),
            "line_number" => {
                if !state.starts_at_file_start {
                    return Err(exec_datafusion_err!(
                        "read_text: line_number cannot be produced from a byte-range scan"
                    ));
                }
                let end = start.checked_add(rows as i64).ok_or_else(|| {
                    exec_datafusion_err!(
                        "read_text: line_number overflow in {}",
                        state.display_source
                    )
                })?;
                Arc::new(Int64Array::from_iter_values((start..end).map(|v| v + 1)))
            }
            "content" => Arc::new(StringArray::from(content.take().ok_or_else(|| {
                exec_datafusion_err!("read_text: projected content was not decoded")
            })?)),
            other => {
                return Err(exec_datafusion_err!(
                    "read_text: unexpected projected column {other:?}"
                ));
            }
        };
        columns.push(column);
    }
    RecordBatch::try_new(Arc::clone(&state.schema), columns).map_err(Into::into)
}

fn source_from_location(object_store_url: &ObjectStoreUrl, location: &str) -> String {
    let url: &url::Url = object_store_url.as_ref();
    if url.scheme() == "file" {
        return format!("/{location}");
    }
    format!("{}{location}", object_store_url.as_str())
}

impl fmt::Debug for TextOpener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextOpener")
            .field("batch_size", &self.batch_size)
            .field("projected_schema", &self.projected_schema)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn content_free_projection_discards_unterminated_bytes() {
        let bytes = Bytes::from(vec![b'x'; 1_000_000]);
        let state = TextStreamState {
            input: stream::iter(vec![Ok::<_, object_store::Error>(bytes)]).boxed(),
            decoder: crate::text_lines::LineDecoder::new(false),
            next_line_index: 0,
            starts_at_file_start: true,
            display_source: "large.txt".to_string(),
            schema: Arc::new(Schema::empty()),
            batch_size: 1024,
            line_ceiling: None,
        };

        let (batch, state) = next_text_batch(state).await.expect("one final row");
        assert_eq!(batch.expect("valid zero-column batch").num_rows(), 1);
        assert!(state.decoder.done);
    }

    #[tokio::test]
    async fn content_free_projection_preserves_rows_across_batches() {
        let state = TextStreamState {
            input: stream::iter(vec![Ok::<_, object_store::Error>(Bytes::from_static(
                b"a\nb\nc",
            ))])
            .boxed(),
            decoder: crate::text_lines::LineDecoder::new(false),
            next_line_index: 0,
            starts_at_file_start: true,
            display_source: "rows.txt".to_string(),
            schema: Arc::new(Schema::empty()),
            batch_size: 2,
            line_ceiling: None,
        };

        let (first, state) = next_text_batch(state).await.expect("first batch");
        assert_eq!(first.expect("valid first batch").num_rows(), 2);
        let (second, state) = next_text_batch(state).await.expect("second batch");
        assert_eq!(second.expect("valid second batch").num_rows(), 1);
        assert!(next_text_batch(state).await.is_none());
    }

    #[test]
    fn text_table_retains_only_noncanonical_display_aliases() {
        let object_store_url = ObjectStoreUrl::parse("s3://bucket").expect("valid store URL");
        let display_sources = HashMap::from([
            ("plain.txt".to_string(), "s3://bucket/plain.txt".to_string()),
            (
                "alias.txt".to_string(),
                "hf://dataset/alias.txt".to_string(),
            ),
        ]);
        let table = TextTable::new(object_store_url, vec![], display_sources);
        assert_eq!(
            table.display_sources.as_ref(),
            &HashMap::from([(
                "alias.txt".to_string(),
                "hf://dataset/alias.txt".to_string()
            )])
        );
    }

    #[test]
    fn whole_file_grouping_balances_without_creating_ranges() {
        let files = vec![
            PartitionedFile::new("large.txt", 10),
            PartitionedFile::new("medium.txt", 6),
            PartitionedFile::new("small.txt", 4),
        ];
        let groups = group_whole_files(&files, 2);
        assert_eq!(groups.len(), 2);
        assert!(groups
            .iter()
            .flat_map(FileGroup::iter)
            .all(|f| f.range.is_none()));
        let sizes = groups
            .iter()
            .map(|group| group.iter().map(|file| file.object_meta.size).sum::<u64>())
            .collect::<Vec<_>>();
        assert_eq!(sizes, vec![10, 10]);
    }

    #[test]
    fn structural_filter_derives_safe_exclusive_ceiling() {
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("line_number", 1));
        let three: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Int32(Some(3))));
        let lt = BinaryExpr::new(Arc::clone(&column), Operator::Lt, Arc::clone(&three));
        let lte = BinaryExpr::new(Arc::clone(&column), Operator::LtEq, Arc::clone(&three));
        let reversed = BinaryExpr::new(three, Operator::Gt, column);
        assert_eq!(line_number_ceiling(&lt), Some(2));
        assert_eq!(line_number_ceiling(&lte), Some(3));
        assert_eq!(line_number_ceiling(&reversed), Some(2));
    }
}
