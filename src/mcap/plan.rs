//! MCAP work partitioning and the DataFusion physical execution plan.

use super::source_window::McapSourceWindow;
use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Once;

#[derive(Clone)]
pub(super) enum McapWork {
    /// A pushed-LIMIT scan prepares this object only if the ordered source stream reaches it.
    Deferred { object: McapObject },
    /// A summary Statistics count needs no header or message chunk read.
    Metadata { object: McapObject, count: u64 },
    /// An indexed file paired with the subset of chunk indexes this work unit owns.
    Indexed {
        object: McapObject,
        summary: Arc<Summary>,
        header: Option<Arc<Header>>,
        file_metadata: Option<Arc<str>>,
        chunks: Arc<Vec<usize>>,
        decoder_cache: Arc<DecoderCache>,
    },
    /// Indexless or incomplete-summary files cannot be safely divided at record boundaries.
    Linear {
        object: McapObject,
        file_metadata: Option<Arc<str>>,
    },
}

impl McapWork {
    pub(super) fn object(&self) -> &McapObject {
        match self {
            Self::Deferred { object }
            | Self::Metadata { object, .. }
            | Self::Indexed { object, .. }
            | Self::Linear { object, .. } => object,
        }
    }

    /// Balance indexed work by decompressed bytes (the parsing/decoding cost), falling back to the
    /// compressed size. Whole-file work uses the listed object size.
    fn weight(&self) -> u64 {
        match self {
            Self::Indexed {
                summary, chunks, ..
            } => chunks.iter().fold(0u64, |weight, index| {
                let chunk = &summary.chunk_indexes[*index];
                weight.saturating_add(chunk.uncompressed_size.max(chunk.compressed_size).max(1))
            }),
            Self::Metadata { .. } => 1,
            Self::Deferred { object } | Self::Linear { object, .. } => {
                object.object_meta.size.max(1)
            }
        }
    }

    pub(super) fn chunk_count(&self) -> usize {
        match self {
            Self::Indexed { chunks, .. } => chunks.len(),
            _ => 0,
        }
    }

    fn selected_chunk_bytes(&self) -> u64 {
        match self {
            Self::Indexed {
                summary, chunks, ..
            } => chunks.iter().fold(0u64, |bytes, index| {
                bytes.saturating_add(summary.chunk_indexes[*index].chunk_length)
            }),
            _ => 0,
        }
    }

    fn selected_uncompressed_bytes(&self) -> u64 {
        match self {
            Self::Indexed {
                summary, chunks, ..
            } => chunks.iter().fold(0u64, |bytes, index| {
                bytes.saturating_add(summary.chunk_indexes[*index].uncompressed_size)
            }),
            _ => 0,
        }
    }

    fn first_offset(&self) -> u64 {
        match self {
            Self::Indexed {
                summary, chunks, ..
            } => chunks
                .first()
                .map_or(0, |index| summary.chunk_indexes[*index].chunk_start_offset),
            _ => 0,
        }
    }

    fn with_chunks(&self, mut chunks: Vec<usize>) -> Self {
        let Self::Indexed {
            object,
            summary,
            header,
            file_metadata,
            decoder_cache,
            ..
        } = self
        else {
            unreachable!("only indexed work can be split by chunk")
        };
        chunks.sort_unstable_by_key(|index| summary.chunk_indexes[*index].chunk_start_offset);
        Self::Indexed {
            object: object.clone(),
            summary: Arc::clone(summary),
            header: header.clone(),
            file_metadata: file_metadata.clone(),
            chunks: Arc::new(chunks),
            decoder_cache: Arc::clone(decoder_cache),
        }
    }

    fn requires_ordered_media(&self, schema: &Schema, filter: &McapFilter) -> bool {
        if !MediaDecoderRegistry::projected(schema) {
            return false;
        }
        match self {
            Self::Indexed { summary, .. } => summary_requires_ordered_media(summary, filter),
            // A deferred or indexless file has no complete Channel catalog from which absence of
            // stateful video could be proven. Stay conservative until the file is prepared.
            Self::Deferred { .. } | Self::Linear { .. } => true,
            Self::Metadata { .. } => false,
        }
    }
}

pub(super) fn summary_requires_ordered_media(summary: &Summary, filter: &McapFilter) -> bool {
    summary.channels.values().any(|channel| {
        filter.matches_channel(channel) && MediaDecoderRegistry::recognizes_video_channel(channel)
    })
}

impl fmt::Debug for McapWork {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deferred { object } => f
                .debug_struct("Deferred")
                .field("source", &object.source)
                .finish(),
            Self::Metadata { object, count } => f
                .debug_struct("Metadata")
                .field("source", &object.source)
                .field("count", count)
                .finish(),
            Self::Indexed { object, chunks, .. } => f
                .debug_struct("Indexed")
                .field("source", &object.source)
                .field("chunks", &chunks.len())
                .finish(),
            Self::Linear { object, .. } => f
                .debug_struct("Linear")
                .field("source", &object.source)
                .finish(),
        }
    }
}

pub(super) fn work_order(left: &McapWork, right: &McapWork) -> std::cmp::Ordering {
    left.object()
        .source
        .cmp(&right.object().source)
        .then_with(|| left.first_offset().cmp(&right.first_offset()))
}

/// Size-balance indivisible work units into at most `target_partitions`. This is the file-level
/// baseline; indexed work remains one unit per file until DataFusion asks `repartitioned` to split
/// it at MCAP chunk boundaries.
pub(super) fn partition_whole_work(
    mut work: Vec<McapWork>,
    target_partitions: usize,
) -> Vec<Vec<McapWork>> {
    if work.is_empty() {
        return vec![Vec::new()];
    }
    let partition_count = work.len().min(target_partitions.max(1));
    // `weight()` folds every ChunkIndex in the unit, so decorate once rather than recomputing it
    // on both sides of every comparison — `repartition_indexed_work` precomputes it the same way.
    let mut weighted = work
        .drain(..)
        .map(|item| (item.weight(), item))
        .collect::<Vec<_>>();
    weighted.sort_by(|(left_weight, left), (right_weight, right)| {
        right_weight
            .cmp(left_weight)
            .then_with(|| work_order(left, right))
    });
    let mut partitions = vec![Vec::new(); partition_count];
    let mut weights = vec![0u64; partition_count];
    for (weight, item) in weighted {
        let partition = weights
            .iter()
            .enumerate()
            .min_by_key(|(index, weight)| (**weight, *index))
            .map_or(0, |(index, _)| index);
        weights[partition] = weights[partition].saturating_add(weight);
        partitions[partition].push(item);
    }
    for partition in &mut partitions {
        partition.sort_by(work_order);
    }
    partitions
}

#[derive(Clone)]
pub(super) struct McapWorkPiece {
    work: usize,
    chunks: Option<Vec<usize>>,
    weight: u64,
}

pub(super) fn contiguous_chunk_pieces(
    work: usize,
    summary: &Summary,
    chunks: &[usize],
    target_partitions: usize,
) -> Vec<McapWorkPiece> {
    let weight = |chunk: usize| {
        let chunk = &summary.chunk_indexes[chunk];
        chunk.uncompressed_size.max(chunk.compressed_size).max(1)
    };
    let total = chunks
        .iter()
        .fold(0u64, |total, chunk| total.saturating_add(weight(*chunk)));
    let target = total
        .saturating_add(target_partitions as u64 - 1)
        .checked_div(target_partitions as u64)
        .unwrap_or(1)
        .max(1);
    let mut pieces = Vec::new();
    let mut current = Vec::new();
    let mut current_weight = 0u64;
    for chunk in chunks.iter().copied() {
        let chunk_weight = weight(chunk);
        if !current.is_empty()
            && pieces.len() + 1 < target_partitions
            && current_weight.saturating_add(chunk_weight) > target
        {
            pieces.push(McapWorkPiece {
                work,
                chunks: Some(std::mem::take(&mut current)),
                weight: current_weight,
            });
            current_weight = 0;
        }
        current.push(chunk);
        current_weight = current_weight.saturating_add(chunk_weight);
    }
    if !current.is_empty() {
        pieces.push(McapWorkPiece {
            work,
            chunks: Some(current),
            weight: current_weight,
        });
    }
    pieces
}

/// Rebuild file groups as contiguous, decompressed-byte-balanced ChunkIndex runs, then distribute
/// those runs across output partitions. Chunk-level LPT balancing gave excellent theoretical CPU
/// balance but scattered adjacent chunks across partitions, preventing bounded HTTP range
/// coalescing. Runs retain nearly the same balance while preserving remote read locality.
pub(super) fn repartition_indexed_work(
    work: Vec<McapWork>,
    target_partitions: usize,
    min_size: usize,
) -> Option<Vec<Vec<McapWork>>> {
    if target_partitions <= 1 {
        return None;
    }
    let indexed_compressed_bytes = work.iter().fold(0u64, |total, item| match item {
        McapWork::Indexed {
            summary, chunks, ..
        } => chunks.iter().fold(total, |total, index| {
            total.saturating_add(summary.chunk_indexes[*index].compressed_size)
        }),
        _ => total,
    });
    if indexed_compressed_bytes < min_size as u64 {
        return None;
    }

    let mut pieces = Vec::new();
    for (work_index, item) in work.iter().enumerate() {
        match item {
            McapWork::Indexed {
                summary, chunks, ..
            } => {
                pieces.extend(contiguous_chunk_pieces(
                    work_index,
                    summary,
                    chunks,
                    target_partitions,
                ));
            }
            _ => pieces.push(McapWorkPiece {
                work: work_index,
                chunks: None,
                weight: item.weight(),
            }),
        }
    }
    let partition_count = pieces.len().min(target_partitions);
    if partition_count <= 1 {
        return None;
    }
    pieces.sort_by(|left, right| {
        right
            .weight
            .cmp(&left.weight)
            .then_with(|| left.work.cmp(&right.work))
            .then_with(|| left.chunks.cmp(&right.chunks))
    });

    let mut assignments = vec![Vec::new(); partition_count];
    let mut weights = vec![0u64; partition_count];
    for piece in pieces {
        let partition = weights
            .iter()
            .enumerate()
            .min_by_key(|(index, weight)| (**weight, *index))
            .map_or(0, |(index, _)| index);
        weights[partition] = weights[partition].saturating_add(piece.weight);
        assignments[partition].push(piece);
    }

    let mut partitions = Vec::with_capacity(partition_count);
    for assignment in assignments {
        let mut grouped: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut whole = Vec::new();
        for piece in assignment {
            if let Some(chunks) = piece.chunks {
                grouped.entry(piece.work).or_default().extend(chunks);
            } else {
                whole.push(piece.work);
            }
        }
        let mut partition = whole
            .into_iter()
            .map(|index| work[index].clone())
            .chain(
                grouped
                    .into_iter()
                    .map(|(index, chunks)| work[index].with_chunks(chunks)),
            )
            .collect::<Vec<_>>();
        partition.sort_by(work_order);
        partitions.push(partition);
    }
    Some(partitions)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum McapTimeOrder {
    Ascending,
    Descending,
}

impl McapTimeOrder {
    fn chunk_key(self, chunk: &ChunkIndex) -> u64 {
        match self {
            Self::Ascending => chunk.message_start_time,
            Self::Descending => u64::MAX - chunk.message_end_time,
        }
    }
}

pub(super) fn time_ordered_work(work: Vec<McapWork>, time_order: McapTimeOrder) -> Vec<McapWork> {
    let mut pieces = Vec::new();
    let mut fallback = Vec::new();
    for work in work {
        match &work {
            McapWork::Indexed {
                summary, chunks, ..
            } => pieces.extend(chunks.iter().map(|index| {
                let chunk = &summary.chunk_indexes[*index];
                (
                    time_order.chunk_key(chunk),
                    work.object().source.clone(),
                    chunk.chunk_start_offset,
                    work.with_chunks(vec![*index]),
                )
            })),
            _ => fallback.push(work),
        }
    }
    pieces.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    fallback.sort_by(work_order);
    pieces
        .into_iter()
        .map(|(_, _, _, work)| work)
        .chain(fallback)
        .collect()
}

#[derive(Clone, Debug)]
pub(super) struct McapExec {
    pub(super) schema: SchemaRef,
    pub(super) partitions: Arc<Vec<Vec<McapWork>>>,
    pub(super) source_concurrency: usize,
    source_window: Arc<McapSourceWindow>,
    pub(super) filter: McapFilter,
    pub(super) limit: Option<usize>,
    pub(super) file_count: usize,
    pub(super) time_order: Option<McapTimeOrder>,
    pub(super) dynamic_time_filter: Option<Arc<dyn PhysicalExpr>>,
    pub(super) requires_ordered_media: bool,
    pub(super) metrics: ExecutionPlanMetricsSet,
    pub(super) props: Arc<PlanProperties>,
    /// Query-local settlement state paired with this query's returned Arrow stream.
    pub(super) progress: crate::source_progress::RegisteredSourceProgress<McapProgressRun>,
}

/// One physical MCAP scan's semantic progress state.
///
/// `McapExec::repartitioned` may split one file into several chunk groups. The remaining-piece map
/// makes those groups settle exactly one `mcap` only when the last piece finishes. It is mutexed
/// rather than atomic-per-file because updates happen once per completed chunk group, never per
/// message, and the map must also reconcile the deferred `ORDER BY ... LIMIT` path after its lazy
/// summaries expand one file into time-ordered chunks.
#[derive(Debug)]
pub(super) struct McapProgressRun {
    enabled: bool,
    total: usize,
    limit: Option<usize>,
    initial_remaining: HashMap<String, usize>,
    remaining: Mutex<HashMap<String, usize>>,
    activation: Once,
    settled: AtomicUsize,
    messages: AtomicUsize,
    limit_reached: AtomicBool,
}

impl McapProgressRun {
    #[cfg(test)]
    pub(super) fn new<'a>(
        total: usize,
        sources: impl Iterator<Item = &'a str>,
        limit: Option<usize>,
    ) -> Arc<Self> {
        Self::new_enabled(total, sources, limit, true)
    }

    pub(super) fn new_enabled<'a>(
        total: usize,
        sources: impl Iterator<Item = &'a str>,
        limit: Option<usize>,
        enabled: bool,
    ) -> Arc<Self> {
        let mut initial_remaining = HashMap::new();
        if enabled {
            for source in sources {
                *initial_remaining.entry(source.to_string()).or_insert(0) += 1;
            }
        }
        Arc::new(Self {
            enabled,
            total,
            limit,
            remaining: Mutex::new(initial_remaining.clone()),
            initial_remaining,
            activation: Once::new(),
            settled: AtomicUsize::new(0),
            messages: AtomicUsize::new(0),
            limit_reached: AtomicBool::new(false),
        })
    }

    fn from_partitions(
        total: usize,
        partitions: &[Vec<McapWork>],
        limit: Option<usize>,
        enabled: bool,
    ) -> Arc<Self> {
        Self::new_enabled(
            total,
            partitions
                .iter()
                .flatten()
                .map(|work| work.object().source.as_str()),
            limit,
            enabled,
        )
    }

    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn activate(&self) {
        if !self.enabled {
            return;
        }
        self.activation.call_once(|| {
            // A pushed predicate can prove a whole file contributes no work. It still settled; it
            // must not leave an exact file total permanently short of completion.
            self.settled.fetch_add(
                self.total.saturating_sub(self.initial_remaining.len()),
                AtomicOrdering::Relaxed,
            );
        });
    }

    pub(super) fn add_messages(&self, messages: usize) {
        if !self.enabled {
            return;
        }
        self.activate();
        let previous = self.messages.fetch_add(messages, AtomicOrdering::Relaxed);
        if self
            .limit
            .is_some_and(|limit| previous.saturating_add(messages) >= limit)
        {
            // Latch at the executor's output boundary, before this batch is returned by the map
            // that called us. Deriving the flag later from a sampled count can lose the False→True
            // edge across a reset/re-execution.
            self.limit_reached.store(true, AtomicOrdering::Relaxed);
        }
    }

    pub(super) fn complete_work(&self, source: &str) {
        if !self.enabled {
            return;
        }
        self.activate();
        let settled = {
            let mut remaining = self
                .remaining
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(pieces) = remaining.get_mut(source) else {
                return;
            };
            *pieces = pieces.saturating_sub(1);
            if *pieces == 0 {
                remaining.remove(source);
                true
            } else {
                false
            }
        };
        if settled {
            self.settled.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }

    /// Replace deferred one-file work with the pieces discovered during ordered preparation.
    /// Called only by the single-partition all-deferred path, before any piece begins scanning.
    pub(super) fn reconcile_deferred(&self, work: &[McapWork]) {
        if !self.enabled {
            return;
        }
        self.activate();
        let mut replacement = HashMap::new();
        for item in work {
            *replacement.entry(item.object().source.clone()).or_insert(0) += 1;
        }
        let newly_filtered = {
            let mut remaining = self
                .remaining
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let newly_filtered = remaining
                .keys()
                .filter(|source| !replacement.contains_key(*source))
                .count();
            *remaining = replacement;
            newly_filtered
        };
        if newly_filtered > 0 {
            self.settled
                .fetch_add(newly_filtered, AtomicOrdering::Relaxed);
        }
    }

    pub(super) fn settle_all(&self) {
        if !self.enabled {
            return;
        }
        self.activate();
        let unsettled = self
            .remaining
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain()
            .count();
        if unsettled > 0 {
            self.settled.fetch_add(unsettled, AtomicOrdering::Relaxed);
        }
    }

    pub(super) fn reset(&self) -> Arc<Self> {
        Arc::new(Self {
            enabled: self.enabled,
            total: self.total,
            limit: self.limit,
            initial_remaining: self.initial_remaining.clone(),
            remaining: Mutex::new(self.initial_remaining.clone()),
            activation: Once::new(),
            settled: AtomicUsize::new(0),
            messages: AtomicUsize::new(0),
            limit_reached: AtomicBool::new(false),
        })
    }
}

impl crate::source_progress::SourceProgressRun for McapProgressRun {
    fn key(&self) -> Option<String> {
        Some("mcap".to_string())
    }

    fn counts(&self) -> (u64, u64, u64, u64, u64) {
        (
            u64::from(self.activation.is_completed()),
            self.settled.load(AtomicOrdering::Relaxed) as u64,
            self.messages.load(AtomicOrdering::Relaxed) as u64,
            self.total as u64,
            u64::from(self.limit_reached.load(AtomicOrdering::Relaxed)),
        )
    }
}

#[derive(Clone, Debug)]
pub(super) struct McapIoMetrics {
    pub(super) range_requests: Count,
    pub(super) range_bytes_requested: Count,
    pub(super) bytes_read: Count,
    pub(super) range_elapsed_time: Time,
}

/// Every MCAP metric is a summary counter; only the byte-valued ones carry a category.
pub(super) fn summary_counter(
    metrics: &ExecutionPlanMetricsSet,
    name: &'static str,
    partition: usize,
) -> Count {
    MetricBuilder::new(metrics)
        .with_type(MetricType::Summary)
        .counter(name, partition)
}

pub(super) fn summary_byte_counter(
    metrics: &ExecutionPlanMetricsSet,
    name: &'static str,
    partition: usize,
) -> Count {
    MetricBuilder::new(metrics)
        .with_type(MetricType::Summary)
        .with_category(MetricCategory::Bytes)
        .counter(name, partition)
}

pub(super) fn summary_time(
    metrics: &ExecutionPlanMetricsSet,
    name: &'static str,
    partition: usize,
) -> Time {
    MetricBuilder::new(metrics)
        .with_type(MetricType::Summary)
        .subset_time(name, partition)
}

impl McapIoMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            range_requests: summary_counter(metrics, "mcap_range_requests", partition),
            range_bytes_requested: summary_byte_counter(
                metrics,
                "mcap_range_bytes_requested",
                partition,
            ),
            bytes_read: summary_byte_counter(metrics, "mcap_bytes_read", partition),
            range_elapsed_time: summary_time(metrics, "mcap_range_elapsed_time", partition),
        }
    }
}

/// The counters every Message Index read reports, owned once and embedded by both the scan and the
/// metadata-only aggregate. Registering them in one place is what keeps `EXPLAIN ANALYZE` output
/// identical across the two plans instead of dependent on two constructors staying in lockstep.
#[derive(Clone, Debug)]
pub(super) struct McapMessageIndexReadMetrics {
    pub(super) io: McapIoMetrics,
    pub(super) index_ranges_read: Count,
    pub(super) cache_hits: Count,
    pub(super) cache_misses: Count,
}

impl McapMessageIndexReadMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            io: McapIoMetrics::new(metrics, partition),
            index_ranges_read: summary_counter(
                metrics,
                "mcap_message_index_ranges_read",
                partition,
            ),
            cache_hits: summary_counter(metrics, "mcap_message_index_cache_hits", partition),
            cache_misses: summary_counter(metrics, "mcap_message_index_cache_misses", partition),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct McapScanMetrics {
    pub(super) index_read: McapMessageIndexReadMetrics,
    pub(super) chunks_read: Count,
    pub(super) chunks_pruned_dynamic: Count,
    pub(super) message_index_fallbacks: Count,
    pub(super) sparse_index_chunks: Count,
    pub(super) sparse_index_messages: Count,
    pub(super) sparse_message_ranges: Count,
    pub(super) chunks_skipped_by_message_index: Count,
    pub(super) output_rows: Count,
    pub(super) chunk_decode_time: Time,
    pub(super) projected_decode_time: Time,
    pub(super) arrow_build_time: Time,
}

impl McapScanMetrics {
    pub(super) fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            index_read: McapMessageIndexReadMetrics::new(metrics, partition),
            chunks_read: summary_counter(metrics, "mcap_chunks_read", partition),
            chunks_pruned_dynamic: summary_counter(
                metrics,
                "mcap_chunks_pruned_dynamic",
                partition,
            ),
            message_index_fallbacks: summary_counter(
                metrics,
                "mcap_message_index_fallbacks",
                partition,
            ),
            sparse_index_chunks: summary_counter(metrics, "mcap_sparse_index_chunks", partition),
            sparse_index_messages: summary_counter(
                metrics,
                "mcap_sparse_index_messages",
                partition,
            ),
            sparse_message_ranges: summary_counter(
                metrics,
                "mcap_sparse_message_ranges",
                partition,
            ),
            chunks_skipped_by_message_index: summary_counter(
                metrics,
                "mcap_chunks_skipped_by_message_index",
                partition,
            ),
            output_rows: MetricBuilder::new(metrics)
                .with_type(MetricType::Summary)
                .output_rows(partition),
            chunk_decode_time: summary_time(metrics, "mcap_chunk_decode_time", partition),
            projected_decode_time: summary_time(metrics, "mcap_projected_decode_time", partition),
            arrow_build_time: summary_time(metrics, "mcap_arrow_build_time", partition),
        }
    }

    pub(super) fn io(&self) -> &McapIoMetrics {
        &self.index_read.io
    }
}

#[derive(Clone, Debug)]
pub(super) struct McapMessageIndexMetrics {
    pub(super) index_read: McapMessageIndexReadMetrics,
    pub(super) fallbacks: Count,
    pub(super) output_rows: Count,
}

impl McapMessageIndexMetrics {
    pub(super) fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            index_read: McapMessageIndexReadMetrics::new(metrics, partition),
            fallbacks: summary_counter(metrics, "mcap_message_index_fallbacks", partition),
            output_rows: MetricBuilder::new(metrics)
                .with_type(MetricType::Summary)
                .output_rows(partition),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct IndexedAggregateObject {
    pub(super) object: Arc<McapObject>,
    pub(super) summary: Arc<Summary>,
    pub(super) header: Option<Arc<Header>>,
    pub(super) file_metadata: Option<Arc<str>>,
    pub(super) chunks: Vec<usize>,
}

impl McapExec {
    #[cfg(test)]
    pub(super) fn new(
        schema: SchemaRef,
        work: Vec<McapWork>,
        filter: McapFilter,
        limit: Option<usize>,
        target_partitions: usize,
        file_count: usize,
    ) -> Self {
        Self::new_with_progress(
            schema,
            work,
            filter,
            limit,
            target_partitions,
            file_count,
            true,
        )
    }

    pub(super) fn new_with_progress(
        schema: SchemaRef,
        mut work: Vec<McapWork>,
        filter: McapFilter,
        limit: Option<usize>,
        target_partitions: usize,
        file_count: usize,
        progress_enabled: bool,
    ) -> Self {
        let partitions = if limit.is_some() {
            // A limit is global, while `execute` owns a per-partition remaining count. Keep the
            // deferred objects in one deterministic queue so execution prepares only the source
            // prefix that can contribute rows instead of racing one object per target partition.
            work.sort_by(work_order);
            vec![work]
        } else {
            partition_whole_work(work, target_partitions)
        };
        Self::from_partitions(
            schema,
            partitions,
            filter,
            limit,
            file_count,
            progress_enabled,
        )
    }

    pub(super) fn from_partitions(
        schema: SchemaRef,
        partitions: Vec<Vec<McapWork>>,
        filter: McapFilter,
        limit: Option<usize>,
        file_count: usize,
        progress_enabled: bool,
    ) -> Self {
        let partition_count = partitions.len().max(1);
        let requires_ordered_media = partitions
            .iter()
            .flatten()
            .any(|work| work.requires_ordered_media(&schema, &filter));
        let props = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::UnknownPartitioning(partition_count),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        let progress = crate::source_progress::RegisteredSourceProgress::new(
            McapProgressRun::from_partitions(file_count, &partitions, limit, progress_enabled),
        );
        let source_concurrency = crate::reader_config::ReaderConfig::default()
            .source_concurrency
            .get();
        Self {
            schema,
            source_concurrency,
            source_window: McapSourceWindow::new(&partitions, source_concurrency, None),
            partitions: Arc::new(partitions),
            filter,
            limit,
            file_count,
            time_order: None,
            dynamic_time_filter: None,
            requires_ordered_media,
            metrics: ExecutionPlanMetricsSet::new(),
            props,
            progress,
        }
    }

    pub(super) fn with_source_concurrency(mut self, width: usize) -> Self {
        self.source_concurrency = width;
        self.source_window = McapSourceWindow::new(&self.partitions, width, self.time_order);
        self
    }

    fn with_time_order(&self, time_order: McapTimeOrder) -> Option<Self> {
        let partition_count = self.partitions.len().max(1);
        let work = self
            .partitions
            .iter()
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        if work
            .iter()
            .any(|work| matches!(work, McapWork::Deferred { .. }))
        {
            if !work
                .iter()
                .all(|work| matches!(work, McapWork::Deferred { .. }))
            {
                return None;
            }
            // A logical LIMIT is available to TableProvider planning before DataFusion knows it
            // sits above a Sort, so those objects were deliberately left deferred. Accept the sort
            // hint synchronously and expand all summaries inside the one execution partition.
            let mut ordered = Self::from_partitions(
                self.schema.clone(),
                vec![work],
                self.filter.clone(),
                self.limit,
                self.file_count,
                self.progress.enabled(),
            );
            ordered.time_order = Some(time_order);
            ordered = ordered.with_source_concurrency(self.source_concurrency);
            return Some(ordered);
        }

        let pieces = time_ordered_work(work, time_order);
        if pieces
            .iter()
            .all(|work| !matches!(work, McapWork::Indexed { .. }))
        {
            return None;
        }
        let mut partitions = vec![Vec::new(); partition_count];
        for (rank, work) in pieces.into_iter().enumerate() {
            partitions[rank % partition_count].push(work);
        }
        let mut ordered = Self::from_partitions(
            self.schema.clone(),
            partitions,
            self.filter.clone(),
            self.limit,
            self.file_count,
            self.progress.enabled(),
        );
        ordered.time_order = Some(time_order);
        ordered = ordered.with_source_concurrency(self.source_concurrency);
        ordered.dynamic_time_filter = self.dynamic_time_filter.clone();
        Some(ordered)
    }

    fn supports_dynamic_time_filter(&self, filter: &DynamicFilterPhysicalExpr) -> bool {
        let children = filter.children();
        let [child] = children.as_slice() else {
            return false;
        };
        let Some(column) = child.downcast_ref::<PhysicalColumn>() else {
            return false;
        };
        self.schema
            .fields()
            .get(column.index())
            .is_some_and(|field| field.name() == "log_time_ns" && column.name() == field.name())
    }
}

impl DisplayAs for McapExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "McapExec: files={}, chunk_groups={}, chunks={}, selected_chunk_bytes={}, selected_uncompressed_bytes={}, partitions={}, requested_source_window={}, projection=[{}], filter={:?}, limit={:?}, time_order={:?}, dynamic_time_filter={}",
                self.file_count,
                self.partitions
                    .iter()
                    .flatten()
                    .filter(|work| matches!(work, McapWork::Indexed { .. }))
                    .count(),
                self.partitions
                    .iter()
                    .flatten()
                    .map(McapWork::chunk_count)
                    .sum::<usize>(),
                self.partitions
                    .iter()
                    .flatten()
                    .map(McapWork::selected_chunk_bytes)
                    .sum::<u64>(),
                self.partitions
                    .iter()
                    .flatten()
                    .map(McapWork::selected_uncompressed_bytes)
                    .sum::<u64>(),
                self.partitions.len(),
                self.source_concurrency,
                self.schema
                    .fields()
                    .iter()
                    .map(|field| field.name().as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                self.filter,
                self.limit,
                self.time_order,
                self.dynamic_time_filter.is_some()
            ),
            DisplayFormatType::TreeRender => write!(f, "McapExec"),
        }
    }
}

impl ExecutionPlan for McapExec {
    fn name(&self) -> &str {
        "McapExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn reset_state(self: Arc<Self>) -> DFResult<Arc<dyn ExecutionPlan>> {
        let mut reset = Arc::unwrap_or_clone(self);
        // SortExec creates a fresh DynamicFilterPhysicalExpr when a physical plan is re-executed.
        // Keeping the old threshold could prune even the row that established that threshold and
        // make the new TopK return too few rows. The optimizer does not reconnect filters during a
        // reset walk, so fall back to ordered (but unpruned) chunks for that uncommon execution.
        reset.dynamic_time_filter = None;
        reset.metrics = ExecutionPlanMetricsSet::new();
        reset.source_window = McapSourceWindow::new(
            &reset.partitions,
            reset.source_concurrency,
            reset.time_order,
        );
        reset.progress = reset.progress.with_run(reset.progress.reset());
        Ok(Arc::new(reset))
    }

    fn repartitioned(
        &self,
        target_partitions: usize,
        config: &ConfigOptions,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        // DataFusion may ask a projected scan to repartition even beneath GlobalLimit. Splitting
        // there would make the winning partition nondeterministic and eagerly range-read up to one
        // chunk per core for a query that previously needed one. Preserve MCAP file-order LIMIT
        // semantics and its short-circuit I/O by keeping limited scans as one deferred source queue.
        if self.limit.is_some() || self.time_order.is_some() || self.requires_ordered_media {
            return Ok(None);
        }
        let work = self
            .partitions
            .iter()
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        let Some(partitions) = repartition_indexed_work(
            work,
            target_partitions,
            config.optimizer.repartition_file_min_size,
        ) else {
            return Ok(None);
        };
        let mut repartitioned = Self::from_partitions(
            self.schema.clone(),
            partitions,
            self.filter.clone(),
            self.limit,
            self.file_count,
            self.progress.enabled(),
        );
        repartitioned.dynamic_time_filter = self.dynamic_time_filter.clone();
        repartitioned = repartitioned.with_source_concurrency(self.source_concurrency);
        Ok(Some(Arc::new(repartitioned)))
    }

    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
    ) -> DFResult<SortOrderPushdownResult<Arc<dyn ExecutionPlan>>> {
        // Stateful video reference frames follow MCAP record order. A pushed time order would
        // reorder chunks before decoding, so retain the SortExec above the ordered file scan.
        if self.requires_ordered_media {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        let [sort] = order else {
            return Ok(SortOrderPushdownResult::Unsupported);
        };
        let Some(column) = sort.expr.downcast_ref::<PhysicalColumn>() else {
            return Ok(SortOrderPushdownResult::Unsupported);
        };
        let Some(field) = self.schema.fields().get(column.index()) else {
            return Ok(SortOrderPushdownResult::Unsupported);
        };
        // `log_time_ns` is lossless and non-null. The ergonomic `log_time` column becomes NULL for
        // the upper unsigned half of MCAP's domain, whose NULL ordering needs a separate proof.
        if field.name() != "log_time_ns" || column.name() != field.name() {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        let time_order = if sort.options.descending {
            McapTimeOrder::Descending
        } else {
            McapTimeOrder::Ascending
        };
        let Some(ordered) = self.with_time_order(time_order) else {
            return Ok(SortOrderPushdownResult::Unsupported);
        };
        Ok(SortOrderPushdownResult::Inexact {
            inner: Arc::new(ordered),
        })
    }

    fn handle_child_pushdown_result(
        &self,
        phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> DFResult<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        if phase != FilterPushdownPhase::Post || self.time_order.is_none() {
            return Ok(FilterPushdownPropagation::all_unsupported(
                child_pushdown_result,
            ));
        }

        let mut updated = self.clone();
        let mut accepted = false;
        let filters = child_pushdown_result
            .parent_filters
            .into_iter()
            .map(|result| {
                let predicate = result.filter;
                if let Some(dynamic) = predicate.downcast_ref::<DynamicFilterPhysicalExpr>() {
                    if self.supports_dynamic_time_filter(dynamic) {
                        updated.dynamic_time_filter = Some(Arc::clone(&predicate));
                        accepted = true;
                    }
                }
                // The dynamic predicate is a pruning hint. SortExec remains authoritative for
                // row-level TopK semantics, including equal-key ties.
                PushedDown::No
            })
            .collect();
        Ok(FilterPushdownPropagation {
            filters,
            updated_node: accepted.then(|| Arc::new(updated) as Arc<dyn ExecutionPlan>),
        })
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let Some(work) = self.partitions.get(partition).cloned() else {
            return Err(exec_datafusion_err!(
                "read_mcap: invalid partition {partition}"
            ));
        };
        let schema = self.schema.clone();
        let output_schema = schema.clone();
        let task_schema = schema.clone();
        let filter = self.filter.clone();
        let dynamic_time_filter = self.dynamic_time_filter.clone();
        let time_order = self.time_order;
        let mut remaining = self.limit;
        let batch_size = context.session_config().batch_size();
        let prepare_concurrency = context
            .session_config()
            .target_partitions()
            .max(1)
            .min(self.source_concurrency);
        let metrics = McapScanMetrics::new(&self.metrics, partition);
        let progress = self.progress.clone();
        progress.activate();
        // Limited scans keep their existing single-partition short-circuit. Other scans share
        // whole-source admission, including time-prioritized indexed work, without changing the
        // number of execution tasks or discarding single-file chunk parallelism.
        let source_window = self.limit.is_none().then(|| self.source_window.clone());
        let source_worker = source_window.as_ref().map(|window| window.worker());
        let mut builder = RecordBatchReceiverStreamBuilder::new(schema, 2);
        let tx = builder.tx();
        // The builder owns the task and aborts it when DataFusion drops the stream. The bounded
        // sender supplies backpressure and also lets scans stop promptly after an upstream LIMIT.
        builder.spawn(async move {
            let was_deferred = work
                .iter()
                .all(|item| matches!(item, McapWork::Deferred { .. }));
            let work = if let Some(time_order) = time_order.filter(|_| source_window.is_none()) {
                prepare_time_ordered_work(
                    work,
                    task_schema.clone(),
                    filter.clone(),
                    time_order,
                    prepare_concurrency,
                    &metrics,
                )
                .await?
            } else {
                work
            };
            if was_deferred && time_order.is_some() {
                progress.reconcile_deferred(&work);
            }
            let mut work = work.into_iter();
            loop {
                if tx.is_closed() {
                    return Ok(()); // worker guard closes shared admission
                }
                let item = match &source_window {
                    Some(window) => window.next().await,
                    None => work.next(),
                };
                let Some(item) = item else { break };
                let source = item.object().source.clone();
                let settlement = McapWorkSettlement::new(progress.run(), &source);
                let outcome = scan_work(
                    item,
                    task_schema.clone(),
                    filter.clone(),
                    dynamic_time_filter.clone(),
                    remaining,
                    batch_size,
                    McapScanOutput {
                        tx: &tx,
                        metrics: &metrics,
                        settlement: Some(McapSettlementPoint {
                            work: &settlement,
                            at_input_end: true,
                        }),
                    },
                )
                .await?;
                if outcome.interrupted {
                    // A cancelled sink is not successful source retirement:
                    // its media decoder may still be unwinding native work. A scan that met
                    // its limit or input end is retired even if its consumer then closed.
                    return Ok(());
                }
                // Usually already settled before the batch that ended this work was published.
                settlement.settle();
                if let Some(window) = &source_window {
                    window.complete(&source);
                }
                remaining = remaining.map(|limit| limit.saturating_sub(outcome.emitted));
                if remaining == Some(0) {
                    break;
                }
            }
            if let Some(worker) = source_worker {
                worker.finish();
            }
            Ok(())
        });
        let progress = self.progress.clone();
        let stream = builder.build().map(move |batch| {
            if let Ok(batch) = &batch {
                progress.add_messages(batch.num_rows());
            }
            batch
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            stream,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

pub(super) async fn prepare_time_ordered_work(
    work: Vec<McapWork>,
    schema: SchemaRef,
    filter: McapFilter,
    time_order: McapTimeOrder,
    concurrency: usize,
    metrics: &McapScanMetrics,
) -> DFResult<Vec<McapWork>> {
    let prepared = futures::stream::iter(work)
        .map(|work| {
            let schema = schema.clone();
            let filter = filter.clone();
            let metrics = metrics.clone();
            async move {
                match work {
                    McapWork::Deferred { object } => {
                        prepare_object_with_metrics(object, &schema, &filter, Some(&metrics)).await
                    }
                    work => Ok(vec![work]),
                }
            }
        })
        .buffer_unordered(concurrency.max(1))
        .try_collect::<Vec<_>>()
        .await?;
    Ok(time_ordered_work(
        prepared.into_iter().flatten().collect(),
        time_order,
    ))
}
