//! Rust-native `read_mcap` source.
//!
//! One MCAP [`mcap::Message`] is one Arrow row. The container is serialization-agnostic, so raw
//! message and embedded schema bytes remain the lossless contract. Projecting `decoded`, `payload`,
//! `payload_type`, or `decode_error` additionally invokes the row's registered decoder: JSON is
//! normalized directly and self-describing Protobuf is reflected through its embedded descriptor
//! set. Indexed scans use MCAP's official record parser over retained `object_store` buffers so
//! Message Index offsets and Arrow views can share the same bytes; the streaming fallback drives
//! MCAP's `sans_io` reader. Files without a Summary remain fully supported.

mod aggregate;
mod batch;
mod decode;
mod filter;
mod io;
mod media;
mod plan;
mod safety;
mod scan;
mod source_window;

use std::borrow::Cow;
use std::collections::{hash_map::DefaultHasher, BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::io::{Read, SeekFrom};
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Duration, Instant};

use arrow::array::builder::{
    BinaryViewBuilder, Int32Builder, Int64Builder, LargeStringBuilder, ListBuilder, StringBuilder,
    StringViewBuilder, StructBuilder, TimestampNanosecondBuilder, UInt16Builder, UInt32Builder,
    UInt64Builder,
};
use arrow::array::{
    new_empty_array, Array, ArrayRef, Date32Array, RecordBatch, RecordBatchOptions,
    TimestampNanosecondArray,
};
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef, TimeUnit};
use async_trait::async_trait;
use bytes::Bytes;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{exec_datafusion_err, DataFusionError, Result as DFResult};
use datafusion::config::ConfigOptions;
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::datasource::TableType;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::functions_aggregate::count::Count as BuiltinCount;
use datafusion::functions_aggregate::min_max::{Max, Min};
use datafusion::logical_expr::{Between, BinaryExpr, Expr, Operator, TableProviderFilterPushDown};
use datafusion::physical_expr::expressions::{
    BinaryExpr as PhysicalBinaryExpr, CastExpr, Column as PhysicalColumn,
    DynamicFilterPhysicalExpr, IsNotNullExpr, IsNullExpr, Literal as PhysicalLiteral,
};
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, PhysicalExpr, PhysicalSortExpr, ScalarFunctionExpr,
};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterPushdownPhase, FilterPushdownPropagation, PushedDown,
};
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricCategory, MetricType, MetricsSet, Time,
};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sort_pushdown::SortOrderPushdownResult;
use datafusion::physical_plan::stream::{
    RecordBatchReceiverStreamBuilder, RecordBatchStreamAdapter,
};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use datafusion::scalar::ScalarValue;
use futures::{StreamExt, TryStreamExt};
use mcap::records::{
    op, ChunkHeader, ChunkIndex, Header, MessageHeader, MessageIndexEntry, Metadata, MetadataIndex,
    Record,
};
use mcap::sans_io::linear_reader::{LinearReadEvent, LinearReader, LinearReaderOptions};
use mcap::sans_io::summary_reader::{SummaryReadEvent, SummaryReader, SummaryReaderOptions};
use mcap::{Channel, Schema as McapSchema, Summary};
use object_store::path::Path as ObjectPath;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use quick_cache::sync::{Cache, DefaultLifecycle};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};

#[cfg(test)]
use batch::*;
use batch::{
    publish_batch, BinaryBufferView, McapBatchSink, McapRow, McapSettlementPoint,
    McapWorkSettlement,
};
use decode::{DecodedRow, DecoderCache, DecoderRegistry};
use filter::{is_pushable_filter, string_scalar, time_scalar, McapFilter};
#[cfg(test)]
use io::*;
use io::{
    read_file_metadata_with_metrics, read_header_with_metrics, read_range_with_metrics,
    read_validated_metadata_with_metrics, summary_channels_complete,
};
use media::{MediaDecode, MediaDecoderRegistry, MediaRow, VideoKey};
#[cfg(test)]
use plan::*;
use plan::{
    summary_requires_ordered_media, IndexedAggregateObject, McapExec, McapIoMetrics,
    McapMessageIndexMetrics, McapMessageIndexReadMetrics, McapProgressRun, McapScanMetrics,
    McapWork,
};
use safety::*;
#[cfg(test)]
use scan::*;
use scan::{arrow_view_len, next_record_range, scan_work, ARROW_VIEW_BLOCK_LIMIT};

pub(crate) use aggregate::McapSummaryAggregateRule;
#[cfg(test)]
use aggregate::*;
use aggregate::{
    is_remote_source, read_chunk_message_index, IndexedMessage, IndexedMessageSelection,
    McapMessageIndexAggregateExec, McapSummaryAggregateExec,
};

use crate::object_version::{strong_object_identity, StrongObjectIdentity};

fn node_source_progress_registration(
    plan: &Arc<dyn ExecutionPlan>,
) -> Option<crate::source_progress::RegisteredSourceProgress<McapProgressRun>> {
    plan.downcast_ref::<McapExec>()
        .map(|exec| exec.progress.clone())
        .or_else(|| {
            plan.downcast_ref::<McapSummaryAggregateExec>()
                .map(McapSummaryAggregateExec::progress_registration)
        })
        .or_else(|| {
            plan.downcast_ref::<McapMessageIndexAggregateExec>()
                .map(McapMessageIndexAggregateExec::progress_registration)
        })
}

/// Find the registration owned by an MCAP subtree. Used when DataFusion rebuilds an aggregate
/// wrapper after resetting its fallback child, so both paths adopt the same fresh execution run.
fn source_progress_registration(
    plan: &Arc<dyn ExecutionPlan>,
) -> Option<crate::source_progress::RegisteredSourceProgress<McapProgressRun>> {
    node_source_progress_registration(plan).or_else(|| {
        plan.children()
            .into_iter()
            .find_map(source_progress_registration)
    })
}

/// Collect the stable query-local source registries retained by the final optimized physical plan.
/// Optimizer wrappers can retain the same registry as a fallback child, so pointer-deduplicate
/// while traversing. Reset-created runs register themselves after this collection and remain
/// visible to the Python monitor paired with the returned reader.
pub(crate) fn source_progress_registries(
    plan: &Arc<dyn ExecutionPlan>,
) -> Vec<Arc<crate::source_progress::SourceProgressRegistry>> {
    fn visit(
        plan: &Arc<dyn ExecutionPlan>,
        seen: &mut HashSet<usize>,
        registries: &mut Vec<Arc<crate::source_progress::SourceProgressRegistry>>,
    ) {
        if let Some(progress) = node_source_progress_registration(plan) {
            let registry = progress.registry();
            let identity = Arc::as_ptr(&registry) as usize;
            if seen.insert(identity) {
                registries.push(registry);
            }
        }
        for child in plan.children() {
            visit(child, seen, registries);
        }
    }

    let mut seen = HashSet::new();
    let mut registries = Vec::new();
    visit(plan, &mut seen, &mut registries);
    registries
}

const DECODED_COLUMN: &str = "decoded";
const PAYLOAD_COLUMN: &str = "payload";
const PAYLOAD_TYPE_COLUMN: &str = "payload_type";
const DECODE_ERROR_COLUMN: &str = "decode_error";
const IMAGE_COLUMN: &str = "image";
const FORMAT_COLUMN: &str = "format";
const WIDTH_COLUMN: &str = "width";
const HEIGHT_COLUMN: &str = "height";
const SIZE_BYTES_COLUMN: &str = "size_bytes";
const IMAGE_ERROR_COLUMN: &str = "image_error";
const SUMMARY_CACHE_BYTES: usize = 64 * 1024 * 1024;
const HEADER_CACHE_BYTES: usize = 2 * 1024 * 1024;
const MESSAGE_INDEX_CACHE_BYTES: usize = 64 * 1024 * 1024;
const FILE_METADATA_CACHE_BYTES: usize = 8 * 1024 * 1024;
const FILE_METADATA_COLUMN: &str = "file_metadata";
const FILE_METADATA_READ_CONCURRENCY: usize = 16;

/// A derived binary value either owns decoder output or identifies a zero-copy span of the MCAP
/// Message body. Payload and image columns share this representation and its Arrow append logic.
#[derive(Clone)]
pub(super) enum McapByteValue {
    Owned(Bytes),
    MessageSlice(Range<usize>),
}

impl McapByteValue {
    fn resolve<'a>(&'a self, message: &'a [u8]) -> Option<&'a [u8]> {
        match self {
            Self::MessageSlice(range) => message.get(range.clone()),
            Self::Owned(bytes) => Some(bytes.as_ref()),
        }
    }

    fn owned_len(&self) -> usize {
        match self {
            Self::Owned(bytes) => bytes.len(),
            Self::MessageSlice(_) => 0,
        }
    }

    fn shares_owned_allocation(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Owned(left), Self::Owned(right)) => {
                left.as_ptr() == right.as_ptr() && left.len() == right.len()
            }
            _ => false,
        }
    }

    fn is_message_slice(&self) -> bool {
        matches!(self, Self::MessageSlice(_))
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct McapSummaryCacheKey {
    /// Scope reuse to one registered store instance (normally one Engine session). This prevents
    /// unrelated credentials/backends that happen to expose the same path/version from sharing
    /// metadata while still allowing independently-created TVF providers in one session to hit.
    store_id: u64,
    source: String,
    size: u64,
    identity: StrongObjectIdentity,
}

#[derive(Default)]
struct McapStoreIdentityRegistry {
    next: u64,
    stores: HashMap<usize, (Weak<dyn ObjectStore>, u64)>,
}

static MCAP_STORE_IDENTITIES: LazyLock<Mutex<McapStoreIdentityRegistry>> =
    LazyLock::new(|| Mutex::new(McapStoreIdentityRegistry::default()));

fn mcap_store_id(store: &Arc<dyn ObjectStore>) -> u64 {
    let address = Arc::as_ptr(store) as *const () as usize;
    let mut registry = MCAP_STORE_IDENTITIES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((registered, id)) = registry.stores.get(&address) {
        if registered
            .upgrade()
            .is_some_and(|registered| Arc::ptr_eq(&registered, store))
        {
            return *id;
        }
    }
    // Pointer addresses are reusable after an Arc is dropped. Assign a monotonic generation and
    // retain only Weak references so a newly allocated store at the same address cannot inherit
    // another store's cached bytes or credentials.
    registry.next = registry.next.wrapping_add(1).max(1);
    let id = registry.next;
    registry.stores.insert(address, (Arc::downgrade(store), id));
    if registry.stores.len() > 1_024 {
        registry
            .stores
            .retain(|_, (store, _)| store.strong_count() > 0);
    }
    id
}

#[derive(Debug)]
struct CachedMcapMetadata {
    summary: Option<Arc<Summary>>,
}

#[derive(Clone)]
struct McapSummaryWeigher;

impl Weighter<McapSummaryCacheKey, Arc<CachedMcapMetadata>> for McapSummaryWeigher {
    fn weight(&self, key: &McapSummaryCacheKey, value: &Arc<CachedMcapMetadata>) -> u64 {
        let mut bytes = key.source.len().saturating_add(256);
        if let Some(summary) = &value.summary {
            bytes = bytes
                .saturating_add(std::mem::size_of::<Summary>())
                .saturating_add(
                    summary
                        .chunk_indexes
                        .iter()
                        .map(|chunk| {
                            std::mem::size_of::<ChunkIndex>()
                                .saturating_add(chunk.compression.len())
                                .saturating_add(
                                    chunk.message_index_offsets.len().saturating_mul(16),
                                )
                        })
                        .sum::<usize>(),
                );
            bytes = bytes.saturating_add(summary.metadata_indexes.iter().fold(
                0usize,
                |total, index| {
                    total
                        .saturating_add(std::mem::size_of::<MetadataIndex>())
                        .saturating_add(index.name.len())
                },
            ));
            bytes = bytes.saturating_add(summary.attachment_indexes.iter().fold(
                0usize,
                |total, index| {
                    total
                        .saturating_add(std::mem::size_of::<mcap::records::AttachmentIndex>())
                        .saturating_add(index.name.len())
                        .saturating_add(index.media_type.len())
                },
            ));
            if let Some(stats) = &summary.stats {
                // Like the other index maps, weigh retained entries rather than claiming
                // an exact allocator/RSS measurement. Statistics itself is inline in Summary.
                bytes = bytes.saturating_add(
                    stats
                        .channel_message_counts
                        .len()
                        .saturating_mul(std::mem::size_of::<(u16, u64)>()),
                );
            }
            for channel in summary.channels.values() {
                bytes = bytes
                    .saturating_add(std::mem::size_of::<Channel<'static>>())
                    .saturating_add(channel.topic.len())
                    .saturating_add(channel.message_encoding.len())
                    .saturating_add(channel.metadata.iter().fold(0usize, |total, (key, value)| {
                        total.saturating_add(key.len()).saturating_add(value.len())
                    }));
            }
            for schema in summary.schemas.values() {
                bytes = bytes
                    .saturating_add(std::mem::size_of::<McapSchema<'static>>())
                    .saturating_add(schema.name.len())
                    .saturating_add(schema.encoding.len())
                    .saturating_add(schema.data.len());
            }
        }
        u64::try_from(bytes).unwrap_or(u64::MAX).max(1)
    }
}

/// Build one byte-weighted process cache.
///
/// The four MCAP metadata caches differ only in capacity, shard count, and weigher; centralizing
/// construction keeps the `hot_allocation(1.0)` admission ceiling — the non-obvious setting, without
/// which a large entry can be rejected outright rather than evicting — defined once.
fn bounded_metadata_cache<Key, Value, W>(
    items: usize,
    bytes: usize,
    shards: usize,
    weigher: W,
    label: &'static str,
) -> Cache<Key, Value, W>
where
    Key: Eq + Hash,
    Value: Clone,
    W: Weighter<Key, Value> + Clone,
{
    let options = OptionsBuilder::new()
        .estimated_items_capacity(items)
        .weight_capacity(bytes as u64)
        .hot_allocation(1.0)
        .shards(shards)
        .build()
        .unwrap_or_else(|_| panic!("valid MCAP {label} cache options"));
    Cache::with_options(
        options,
        weigher,
        DefaultHashBuilder::default(),
        DefaultLifecycle::default(),
    )
}

static MCAP_SUMMARY_CACHE: LazyLock<
    Cache<McapSummaryCacheKey, Arc<CachedMcapMetadata>, McapSummaryWeigher>,
> = LazyLock::new(|| {
    bounded_metadata_cache(64, SUMMARY_CACHE_BYTES, 1, McapSummaryWeigher, "summary")
});

#[derive(Clone)]
struct McapFileMetadataWeigher;

impl Weighter<McapSummaryCacheKey, Arc<str>> for McapFileMetadataWeigher {
    fn weight(&self, key: &McapSummaryCacheKey, value: &Arc<str>) -> u64 {
        u64::try_from(
            key.source
                .len()
                .saturating_add(value.len())
                .saturating_add(128),
        )
        .unwrap_or(u64::MAX)
        .max(1)
    }
}

static MCAP_FILE_METADATA_CACHE: LazyLock<
    Cache<McapSummaryCacheKey, Arc<str>, McapFileMetadataWeigher>,
> = LazyLock::new(|| {
    bounded_metadata_cache(
        64,
        FILE_METADATA_CACHE_BYTES,
        1,
        McapFileMetadataWeigher,
        "file metadata",
    )
});

static MCAP_FILE_METADATA_READ_PERMITS: LazyLock<Arc<tokio::sync::Semaphore>> =
    LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(FILE_METADATA_READ_CONCURRENCY)));

#[derive(Clone)]
struct McapHeaderWeigher;

impl Weighter<McapSummaryCacheKey, Arc<Header>> for McapHeaderWeigher {
    fn weight(&self, key: &McapSummaryCacheKey, header: &Arc<Header>) -> u64 {
        u64::try_from(
            key.source
                .len()
                .saturating_add(header.profile.len())
                .saturating_add(header.library.len())
                .saturating_add(128),
        )
        .unwrap_or(u64::MAX)
        .max(1)
    }
}

static MCAP_HEADER_CACHE: LazyLock<Cache<McapSummaryCacheKey, Arc<Header>, McapHeaderWeigher>> =
    LazyLock::new(|| {
        bounded_metadata_cache(64, HEADER_CACHE_BYTES, 1, McapHeaderWeigher, "header")
    });

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct McapMessageIndexCacheKey {
    object: McapSummaryCacheKey,
    start: u64,
    length: u64,
}

#[derive(Debug)]
struct CachedMessageIndexChannel {
    channel_id: u16,
    /// Sorted by Chowder after validation. The format does not require Message Index entries to
    /// be timestamp-ordered, so query-time binary search must not rely on writer behavior.
    entries: Vec<MessageIndexEntry>,
}

#[derive(Debug)]
struct CachedMessageIndex {
    channels: Vec<CachedMessageIndexChannel>,
}

#[derive(Clone)]
struct McapMessageIndexWeigher;

impl Weighter<McapMessageIndexCacheKey, Arc<CachedMessageIndex>> for McapMessageIndexWeigher {
    fn weight(&self, key: &McapMessageIndexCacheKey, value: &Arc<CachedMessageIndex>) -> u64 {
        let bytes = key
            .object
            .source
            .len()
            .saturating_add(std::mem::size_of::<McapMessageIndexCacheKey>())
            .saturating_add(std::mem::size_of::<CachedMessageIndex>())
            .saturating_add(value.channels.iter().fold(0usize, |bytes, channel| {
                bytes
                    .saturating_add(std::mem::size_of::<CachedMessageIndexChannel>())
                    .saturating_add(
                        channel
                            .entries
                            .len()
                            .saturating_mul(std::mem::size_of::<MessageIndexEntry>()),
                    )
            }));
        u64::try_from(bytes).unwrap_or(u64::MAX).max(1)
    }
}

static MCAP_MESSAGE_INDEX_CACHE: LazyLock<
    Cache<McapMessageIndexCacheKey, Arc<CachedMessageIndex>, McapMessageIndexWeigher>,
> = LazyLock::new(|| {
    bounded_metadata_cache(
        1_024,
        MESSAGE_INDEX_CACHE_BYTES,
        4,
        McapMessageIndexWeigher,
        "Message Index",
    )
});

/// The stable SQL contract. MCAP times are unsigned nanoseconds whose epoch is defined by the
/// producer/profile; the container format does not require Unix time. Arrow's timestamp physical
/// value is signed, so the ergonomic timestamp columns are nullable for the theoretical upper half
/// of the MCAP domain while the adjacent `*_ns` columns are lossless and authoritative.
pub(crate) static MCAP_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    // Arrow's row format does not support Map, which prevents GROUP BY and
    // DISTINCT. A canonical list of key/value structs remains fully composable.
    let ts = DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into()));
    Arc::new(Schema::new(vec![
        Field::new("source", DataType::Utf8View, false),
        Field::new("profile", DataType::Utf8View, false),
        Field::new("library", DataType::Utf8View, false),
        Field::new("topic", DataType::Utf8View, false),
        Field::new("channel_id", DataType::UInt16, false),
        Field::new("sequence", DataType::UInt32, false),
        Field::new("log_time", ts.clone(), true).with_metadata(HashMap::from([
            (
                "mcap.time_origin".to_string(),
                "producer-defined".to_string(),
            ),
            ("mcap.raw_column".to_string(), "log_time_ns".to_string()),
        ])),
        Field::new("publish_time", ts, true).with_metadata(HashMap::from([
            (
                "mcap.time_origin".to_string(),
                "producer-defined".to_string(),
            ),
            ("mcap.raw_column".to_string(), "publish_time_ns".to_string()),
        ])),
        Field::new("log_time_ns", DataType::UInt64, false),
        Field::new("publish_time_ns", DataType::UInt64, false),
        Field::new("message_encoding", DataType::Utf8View, false),
        Field::new(
            "channel_metadata",
            DataType::List(Arc::new(channel_metadata_item())),
            false,
        ),
        // File-level Metadata records are an ordered collection, and MCAP permits duplicate
        // record names. Canonical JSON preserves both facts while Utf8View lets every message row
        // reference one batch-local value instead of copying file metadata per message. A nested
        // ListView would provide the same sharing but is not accepted by Polars' Arrow bridge.
        Field::new(FILE_METADATA_COLUMN, DataType::Utf8View, false).with_metadata(HashMap::from([
            (
                "mcap.logical_type".to_string(),
                "metadata_records_json".to_string(),
            ),
        ])),
        Field::new("schema_id", DataType::UInt16, true),
        Field::new("schema_name", DataType::Utf8View, true),
        Field::new("schema_encoding", DataType::Utf8View, true),
        // Schema bytes are channel-level metadata repeated by many message rows. BinaryView keeps
        // the logical binary value while allowing every row to reference one shared descriptor
        // buffer instead of copying it into a LargeBinary value per message.
        Field::new("schema_data", DataType::BinaryView, true),
        Field::new("data", DataType::BinaryView, false),
        Field::new(DECODED_COLUMN, DataType::LargeUtf8, true),
        Field::new(PAYLOAD_COLUMN, DataType::BinaryView, true),
        Field::new(PAYLOAD_TYPE_COLUMN, DataType::Utf8View, true),
        Field::new(DECODE_ERROR_COLUMN, DataType::Utf8View, true),
        // Projection-gated inference-ready visual. Compressed image envelopes retain their
        // original encoded bytes; H.264/H.265 video envelopes decode one message image to JPEG.
        Field::new(IMAGE_COLUMN, DataType::BinaryView, true),
        Field::new(FORMAT_COLUMN, DataType::Utf8View, true),
        Field::new(WIDTH_COLUMN, DataType::Int32, true),
        Field::new(HEIGHT_COLUMN, DataType::Int32, true),
        Field::new(SIZE_BYTES_COLUMN, DataType::Int64, true),
        Field::new(IMAGE_ERROR_COLUMN, DataType::Utf8View, true),
    ]))
});

fn channel_metadata_item() -> Field {
    Field::new("item", DataType::Struct(channel_metadata_fields()), false)
}

fn channel_metadata_fields() -> Fields {
    Fields::from(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("value", DataType::Utf8, false),
    ])
}

/// Fixed-schema custom native source.  `urls` may be a glob, directory, explicit file set (HF), or
/// any object-store URL understood by the session runtime.
#[derive(Debug)]
pub(crate) struct McapTable {
    urls: Vec<ListingTableUrl>,
    source_prefix: Option<String>,
    http_file: Option<(String, Arc<dyn ObjectStore>)>,
}

impl McapTable {
    pub(crate) fn new(urls: Vec<ListingTableUrl>) -> Self {
        Self {
            urls,
            source_prefix: None,
            http_file: None,
        }
    }

    pub(crate) fn from_http_file(source: String, store: Arc<dyn ObjectStore>) -> Self {
        Self {
            http_file: Some((source, store)),
            ..Self::new(vec![])
        }
    }

    pub(crate) fn with_source_prefix(mut self, source_prefix: Option<String>) -> Self {
        self.source_prefix = source_prefix;
        self
    }
}

#[derive(Clone)]
struct McapObject {
    source: String,
    store: Arc<dyn ObjectStore>,
    object_meta: ObjectMeta,
}

impl fmt::Debug for McapObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McapObject")
            .field("source", &self.source)
            .field("location", &self.object_meta.location)
            .field("size", &self.object_meta.size)
            .finish()
    }
}

impl McapObject {
    fn summary_cache_key(&self) -> Option<McapSummaryCacheKey> {
        let identity = strong_object_identity(&self.object_meta)?;
        let store_id = mcap_store_id(&self.store);
        Some(McapSummaryCacheKey {
            store_id,
            source: self.source.clone(),
            size: self.object_meta.size,
            identity,
        })
    }
}

#[async_trait]
impl TableProvider for McapTable {
    fn schema(&self) -> SchemaRef {
        MCAP_SCHEMA.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DFResult<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|expr| {
                if is_pushable_filter(expr) {
                    // Both the indexed and linear paths apply this predicate to every emitted
                    // message. The index is only an I/O-pruning hint; correctness comes from the
                    // shared `matches` check, so DataFusion may safely push LIMIT below the filter.
                    TableProviderFilterPushDown::Exact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let (schema, _) = crate::project_schema_named(&MCAP_SCHEMA, projection)?;
        let source_concurrency = crate::reader_config::ReaderConfig::from_session(state.config())
            .source_concurrency
            .get();
        let listing_concurrency = state
            .config()
            .target_partitions()
            .max(1)
            .min(source_concurrency);
        let objects = if let Some((source, store)) = &self.http_file {
            vec![McapObject {
                source: source.clone(),
                store: Arc::clone(store),
                object_meta: store.head(&ObjectPath::default()).await?,
            }]
        } else {
            list_mcap_objects(
                &self.urls,
                self.source_prefix.as_deref(),
                state,
                listing_concurrency,
            )
            .await?
        };
        let file_count = objects.len();

        let mut pushed = McapFilter::default();
        for expr in filters {
            if is_pushable_filter(expr) {
                pushed.apply_expr(expr);
            }
        }

        let work = plan_work(objects, &schema, &pushed, limit, listing_concurrency).await?;
        Ok(Arc::new(
            McapExec::new_with_progress(
                schema,
                work,
                pushed,
                limit,
                state.config().target_partitions(),
                file_count,
                crate::query_cancel::progress_enabled_from_config(state.config_options()),
            )
            .with_source_concurrency(source_concurrency),
        ))
    }
}

async fn list_mcap_objects(
    urls: &[ListingTableUrl],
    source_prefix: Option<&str>,
    state: &dyn Session,
    concurrency: usize,
) -> DFResult<Vec<McapObject>> {
    let listed = futures::stream::iter(urls.iter().cloned())
        .map(|url| async move {
            let store_url = url.object_store();
            let store = state.runtime_env().object_store(store_url.clone())?;
            // An explicit object is valid regardless of its suffix. Collections and globs retain
            // the format filter so unrelated files are not parsed as MCAP.
            let extension = if url.is_collection() { ".mcap" } else { "" };
            let mut files = url.list_all_files(state, store.as_ref(), extension).await?;
            let mut objects = Vec::new();
            while let Some(meta) = files.next().await.transpose()? {
                let store_url_ref: &url::Url = store_url.as_ref();
                let source = match source_prefix {
                    Some(prefix) => format!("{prefix}{}", meta.location),
                    None => source_name(store_url_ref, &meta.location)?,
                };
                objects.push(McapObject {
                    source,
                    store: store.clone(),
                    object_meta: meta,
                });
            }
            Ok::<_, DataFusionError>(objects)
        })
        .buffer_unordered(concurrency.max(1))
        .try_collect::<Vec<_>>()
        .await?;
    let mut objects = listed.into_iter().flatten().collect::<Vec<_>>();
    objects.sort_by(|a, b| a.source.cmp(&b.source));
    objects.dedup_by(|a, b| a.source == b.source);
    Ok(objects)
}

fn source_name(store_url: &url::Url, location: &ObjectPath) -> DFResult<String> {
    if store_url.scheme() != "file" {
        return Ok(format!("{}{}", store_url.as_str(), location));
    }

    let source_url = store_url.join(location.as_ref()).map_err(|error| {
        DataFusionError::Execution(format!(
            "could not construct local MCAP source path for {location}: {error}"
        ))
    })?;
    let source_path = source_url.to_file_path().map_err(|_| {
        DataFusionError::Execution(format!(
            "could not convert local MCAP source URL to a path: {source_url}"
        ))
    })?;
    Ok(source_path.to_string_lossy().into_owned())
}

fn selected_chunk_indexes(summary: &Summary, filter: &McapFilter) -> Vec<usize> {
    let channel_ids = filter.has_channel_constraints().then(|| {
        summary
            .channels
            .iter()
            .filter_map(|(id, channel)| filter.matches_channel(channel).then_some(*id))
            .collect::<BTreeSet<_>>()
    });
    let mut selected = summary
        .chunk_indexes
        .iter()
        .enumerate()
        .filter(|(_, chunk)| {
            if (chunk.message_end_time as u128) < filter.start
                || (chunk.message_start_time as u128) >= filter.end
            {
                return false;
            }
            let Some(channel_ids) = &channel_ids else {
                return true;
            };
            if channel_ids.is_empty() {
                return false;
            }
            // Message indexes are optional. Their absence means the chunk might contain any
            // Channel and therefore cannot be pruned by topic.
            chunk.message_index_offsets.is_empty()
                || chunk
                    .message_index_offsets
                    .keys()
                    .any(|id| channel_ids.contains(id))
        })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    // MCAP requires summary records to be grouped by opcode, but does not require ChunkIndex
    // records within their group to follow data-section order. File order is the stable scan order
    // (and is particularly important for a pushed LIMIT), so never inherit summary-record order.
    selected.sort_unstable_by_key(|index| summary.chunk_indexes[*index].chunk_start_offset);
    selected
}

/// Build source work without sacrificing LIMIT short-circuiting.
///
/// Unlimited scans pay the concurrent summary sweep at plan time because those ChunkIndexes are
/// what let DataFusion repartition one large file safely. A pushed limit explicitly declines that
/// repartitioning, so probing every matched object would buy no execution capability and turn a
/// one-row limited query into a corpus-wide metadata read. Leave those objects deferred;
/// `McapExec::new`
/// keeps them in one ordered partition and execution prepares only the required prefix.
async fn plan_work(
    objects: Vec<McapObject>,
    schema: &SchemaRef,
    filter: &McapFilter,
    limit: Option<usize>,
    concurrency: usize,
) -> DFResult<Vec<McapWork>> {
    if filter.empty || limit == Some(0) {
        return Ok(Vec::new());
    }
    if limit.is_some() {
        return Ok(objects
            .into_iter()
            .map(|object| McapWork::Deferred { object })
            .collect());
    }

    // Unlike a generic custom ExecutionPlan, the native Parquet scan can synchronously repartition
    // one file later because its planning phase has already read the footer. Do the MCAP equivalent:
    // read summaries concurrently, retain only ChunkIndexes surviving exact topic/time pruning,
    // and hand that prepared structure to McapExec's `repartitioned` hook. Indexless files remain
    // indivisible linear work units.
    futures::stream::iter(objects)
        .map(|object| {
            let schema = schema.clone();
            let filter = filter.clone();
            async move { prepare_object(object, &schema, &filter).await }
        })
        .buffer_unordered(concurrency.max(1))
        .try_collect::<Vec<_>>()
        .await
        .map(|work| work.into_iter().flatten().collect())
}

async fn prepare_object(
    object: McapObject,
    schema: &SchemaRef,
    filter: &McapFilter,
) -> DFResult<Vec<McapWork>> {
    prepare_object_with_metrics(object, schema, filter, None).await
}

async fn prepare_object_with_metrics(
    object: McapObject,
    schema: &SchemaRef,
    filter: &McapFilter,
    metrics: Option<&McapScanMetrics>,
) -> DFResult<Vec<McapWork>> {
    if filter.empty || !filter.matches_source(&object.source) {
        return Ok(Vec::new());
    }
    // The cached entry is admitted only after both leading magic and SummaryReader's trailing
    // magic/CRC validation succeed for this immutable object version.
    let summary =
        read_validated_metadata_with_metrics(&object, metrics.map(McapScanMetrics::io)).await?;
    let needs_header = filter.has_header_constraints()
        || schema.field_with_name("profile").is_ok()
        || schema.field_with_name("library").is_ok();
    let header = if needs_header {
        Some(read_header_with_metrics(&object, metrics.map(McapScanMetrics::io)).await?)
    } else {
        None
    };
    if filter.has_header_constraints()
        && !header
            .as_deref()
            .is_some_and(|header| filter.matches_header(header))
    {
        return Ok(Vec::new());
    }

    // DataFusion represents `count(*)` as an empty projection. MCAP Statistics make that a true
    // metadata query, represented as one indivisible work unit so chunk repartitioning can never
    // multiply the file-level count.
    if schema.fields().is_empty() && filter.has_unrestricted_message_rows() {
        if let Some(count) = summary
            .as_deref()
            .and_then(|summary| summary.stats.as_ref())
            .map(|stats| stats.message_count)
        {
            return Ok(vec![McapWork::Metadata { object, count }]);
        }
    }

    if let Some(summary) = summary {
        let count = summary.stats.as_ref().map(|stats| stats.message_count);
        // Chunk indexes are usable for SQL rows only when the summary also repeats every Channel.
        // Otherwise the linear reader must learn Schema/Channel records from the data section.
        if !summary.chunk_indexes.is_empty() && summary_channels_complete(&summary) {
            let chunk_filter = if MediaDecoderRegistry::projected(schema)
                && summary_requires_ordered_media(&summary, filter)
            {
                filter.media_prerequisites()
            } else {
                filter.clone()
            };
            let chunks = selected_chunk_indexes(&summary, &chunk_filter);
            if chunks.is_empty() {
                return Ok(Vec::new());
            }
            let file_metadata = if schema.field_with_name(FILE_METADATA_COLUMN).is_ok() {
                Some(
                    read_file_metadata_with_metrics(
                        &object,
                        Some(&summary),
                        metrics.map(McapScanMetrics::io),
                    )
                    .await?,
                )
            } else {
                None
            };
            return Ok(vec![McapWork::Indexed {
                object,
                summary,
                header,
                file_metadata,
                chunks: Arc::new(chunks),
                decoder_cache: Arc::new(DecoderCache::default()),
            }]);
        }
        if count == Some(0) {
            return Ok(Vec::new());
        }
    }
    let file_metadata = if schema.field_with_name(FILE_METADATA_COLUMN).is_ok() {
        Some(
            read_file_metadata_with_metrics(&object, None, metrics.map(McapScanMetrics::io))
                .await?,
        )
    } else {
        None
    };
    Ok(vec![McapWork::Linear {
        object,
        file_metadata,
    }])
}

fn summary_for_chunks(summary: &Summary, chunks: &[usize]) -> Summary {
    Summary {
        stats: summary.stats.clone(),
        channels: summary.channels.clone(),
        schemas: summary.schemas.clone(),
        chunk_indexes: chunks
            .iter()
            .map(|index| summary.chunk_indexes[*index].clone())
            .collect(),
        // The message scan does not consume these independent index families.
        attachment_indexes: Vec::new(),
        metadata_indexes: Vec::new(),
    }
}

#[derive(Clone, Copy)]
struct McapScanOutput<'a> {
    tx: &'a tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
    metrics: &'a McapScanMetrics,
    settlement: Option<McapSettlementPoint<'a>>,
}

#[cfg(test)]
mod tests;
