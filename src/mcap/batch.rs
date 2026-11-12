//! Arrow row materialization, zero-copy view builders, and bounded media reordering.

use super::*;

/// Variable-width robotics payloads make a row-only batch limit unsafe: 8,192 camera messages can
/// be many GiB. Keep each projected batch near this logical Arrow size while retaining DataFusion's
/// row limit as a second ceiling. A single oversized message is necessarily emitted on its own.
pub(super) const MCAP_BATCH_BYTE_TARGET: usize = 8 * 1024 * 1024;

// Codec reordering is bounded per video channel, but a sparse video channel can be interleaved
// with arbitrarily many unrelated messages. Bound the ordered row queue independently so malformed
// or extremely sparse streams become a row-local diagnostic rather than retaining an entire file.
pub(super) const MCAP_PENDING_MEDIA_ROW_LIMIT: usize = 4_096;
pub(super) const MCAP_PENDING_MEDIA_BYTE_LIMIT: usize = 64 * 1024 * 1024;
pub(super) const MCAP_PENDING_MEDIA_LIMIT_ERROR: &str =
    "video image exceeded read_mcap's bounded reorder buffer";

pub(super) fn pending_media_over_limit(rows: usize, bytes: usize) -> bool {
    rows > MCAP_PENDING_MEDIA_ROW_LIMIT || bytes > MCAP_PENDING_MEDIA_BYTE_LIMIT
}

/// Settles one work item's source in progress exactly once.
///
/// A consumer satisfied by a batch may close the stream as soon as it arrives, and closing ends
/// the query's progress with one final sample, while this producer has not run another statement.
/// Settling after publishing that batch would therefore race the final sample. A scan that knows
/// a batch ends its work instead settles after reserving the channel slot and before publishing
/// into it: whoever observes the batch observes the settlement. A reservation the departed
/// consumer refuses settles nothing, so an interrupted scan still does not count as retired.
pub(super) struct McapWorkSettlement<'a> {
    progress: &'a McapProgressRun,
    source: &'a str,
    settled: std::sync::atomic::AtomicBool,
}

impl<'a> McapWorkSettlement<'a> {
    pub(super) fn new(progress: &'a McapProgressRun, source: &'a str) -> Self {
        Self {
            progress,
            source,
            settled: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Idempotent: the producer also settles after an uninterrupted scan whose work ended without
    /// a final batch to publish.
    pub(super) fn settle(&self) {
        if !self
            .settled
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            self.progress.complete_work(self.source);
        }
    }
}

/// Where a scan of one piece of work may settle it: whenever a batch meets the scan's limit, and,
/// when the piece is the work item's last, with the batch published at the end of its input.
#[derive(Clone, Copy)]
pub(super) struct McapSettlementPoint<'a> {
    pub(super) work: &'a McapWorkSettlement<'a>,
    pub(super) at_input_end: bool,
}

/// Publish one batch, settling `ends_work` (when given) only once its delivery is reserved.
pub(super) async fn publish_batch(
    tx: &tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
    batch: RecordBatch,
    ends_work: Option<&McapWorkSettlement<'_>>,
) -> bool {
    let Some(work) = ends_work else {
        return tx.send(Ok(batch)).await.is_ok();
    };
    let Ok(permit) = tx.reserve().await else {
        return false;
    };
    work.settle();
    permit.send(Ok(batch));
    true
}

pub(super) enum OwnedMessageData {
    View(BinaryBufferView),
    Bytes(Bytes),
}

impl OwnedMessageData {
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::View(view) => {
                let start = view.offset as usize;
                &view.buffer.as_slice()[start..start + view.len as usize]
            }
            Self::Bytes(bytes) => bytes,
        }
    }

    pub(super) fn view(&self) -> Option<BinaryBufferView> {
        match self {
            Self::View(view) => Some(view.clone()),
            Self::Bytes(_) => None,
        }
    }
}

pub(super) struct OwnedMcapRow {
    pub(super) source: Arc<str>,
    pub(super) profile: Arc<str>,
    pub(super) library: Arc<str>,
    pub(super) file_metadata: Option<Arc<str>>,
    pub(super) channel: Arc<Channel<'static>>,
    pub(super) message: MessageHeader,
    pub(super) data: OwnedMessageData,
}

impl OwnedMcapRow {
    pub(super) fn borrowed(&self) -> McapRow<'_> {
        McapRow {
            source: &self.source,
            profile: &self.profile,
            library: &self.library,
            file_metadata: self.file_metadata.as_deref(),
            channel: &self.channel,
            message: &self.message,
            data: self.data.as_slice(),
            data_view: self.data.view(),
        }
    }
}

#[derive(Default)]
pub(super) struct PendingRowOwner {
    strings: HashMap<Arc<str>, ()>,
    channels: HashMap<u16, Arc<Channel<'static>>>,
}

impl PendingRowOwner {
    pub(super) fn string(&mut self, value: &str) -> Arc<str> {
        if let Some((owned, ())) = self.strings.get_key_value(value) {
            return Arc::clone(owned);
        }
        let owned: Arc<str> = Arc::from(value);
        self.strings.insert(Arc::clone(&owned), ());
        owned
    }

    pub(super) fn channel(&mut self, channel: &Channel<'_>) -> Arc<Channel<'static>> {
        self.channels
            .entry(channel.id)
            .or_insert_with(|| {
                Arc::new(Channel {
                    id: channel.id,
                    topic: channel.topic.clone(),
                    schema: channel.schema.as_deref().map(|schema| {
                        Arc::new(McapSchema {
                            id: schema.id,
                            name: schema.name.clone(),
                            encoding: schema.encoding.clone(),
                            data: Cow::Owned(schema.data.to_vec()),
                        })
                    }),
                    message_encoding: channel.message_encoding.clone(),
                    metadata: channel.metadata.clone(),
                })
            })
            .clone()
    }

    pub(super) fn row(&mut self, row: McapRow<'_>, retain_data: bool) -> OwnedMcapRow {
        let data = if retain_data {
            row.data_view.map_or_else(
                || OwnedMessageData::Bytes(Bytes::copy_from_slice(row.data)),
                OwnedMessageData::View,
            )
        } else {
            OwnedMessageData::Bytes(Bytes::new())
        };
        OwnedMcapRow {
            source: self.string(row.source),
            profile: self.string(row.profile),
            library: self.string(row.library),
            file_metadata: row.file_metadata.map(|value| self.string(value)),
            channel: self.channel(row.channel),
            message: *row.message,
            data,
        }
    }
}

pub(super) enum PendingMedia {
    Ready(MediaRow),
    Video(VideoKey),
}

pub(super) struct PendingMcapRow {
    pub(super) row: OwnedMcapRow,
    pub(super) decoded: DecodedRow,
    pub(super) media: PendingMedia,
    pub(super) retained_bytes: usize,
    pub(super) retained_buffer: Option<(usize, usize)>,
}

pub(super) fn pending_row_retention(
    row: &McapRow<'_>,
    decoded: &DecodedRow,
    media: &MediaDecode,
    retain_data: bool,
) -> (usize, Option<(usize, usize)>) {
    let retained_buffer = retain_data
        .then_some(row.data_view.as_ref())
        .flatten()
        .map(|view| (view.buffer.as_ptr() as usize, view.buffer.len()));
    let retained_data = if retain_data {
        row.data_view.as_ref().map_or(row.data.len(), |_| 0)
    } else {
        0
    };
    let decoded_bytes = decoded
        .decoded
        .as_ref()
        .map_or(0, String::len)
        .saturating_add(decoded.payload.as_ref().map_or(0, McapByteValue::owned_len))
        .saturating_add(decoded.payload_type.as_ref().map_or(0, String::len))
        .saturating_add(decoded.decode_error.as_ref().map_or(0, |error| error.len()));
    let media_bytes = match media {
        MediaDecode::Ready(media) => media
            .image
            .as_ref()
            .filter(|image| {
                !decoded
                    .payload
                    .as_ref()
                    .is_some_and(|payload| image.shares_owned_allocation(payload))
            })
            .map_or(0, McapByteValue::owned_len)
            .saturating_add(media.format.as_ref().map_or(0, String::len))
            .saturating_add(media.error.as_ref().map_or(0, |error| error.len())),
        MediaDecode::Pending(_) => 0,
    };
    (
        retained_data
            .saturating_add(decoded_bytes)
            .saturating_add(media_bytes),
        retained_buffer,
    )
}

#[derive(Default)]
struct AccumulatedTime {
    metric: Option<Time>,
    elapsed: Duration,
    measured: bool,
}

enum AppendDisposition {
    Appended,
    NeedsFlush,
}

impl AccumulatedTime {
    fn new(metric: Option<Time>) -> Self {
        Self {
            metric,
            elapsed: Duration::ZERO,
            measured: false,
        }
    }

    fn measure<T, U>(&mut self, target: &mut U, work: impl FnOnce(&mut U) -> T) -> T {
        let started = self.metric.is_some().then(Instant::now);
        let value = work(target);
        if let Some(started) = started {
            self.measured = true;
            self.elapsed = self.elapsed.saturating_add(started.elapsed());
        }
        value
    }

    fn flush(&mut self) {
        if !self.measured {
            return;
        }
        if let Some(metric) = &self.metric {
            metric.add_duration(self.elapsed);
        }
        self.elapsed = Duration::ZERO;
        self.measured = false;
    }
}

pub(super) struct McapBatchSink<'a> {
    pub(super) builder: McapBatchBuilder,
    batch_size: usize,
    limit: Option<usize>,
    pub(super) emitted: usize,
    output_rows: Option<Count>,
    tx: &'a tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
    pub(super) pending: VecDeque<PendingMcapRow>,
    pub(super) pending_bytes: usize,
    pub(super) pending_buffers: HashMap<(usize, usize), usize>,
    pending_owner: PendingRowOwner,
    requires_ordered_media: bool,
    pub(super) ordered_media_active: bool,
    projected_decode_time: AccumulatedTime,
    arrow_build_time: AccumulatedTime,
    /// The consumer left while this sink still had work: a send failed, a continue-scanning check
    /// found the channel closed, or finishing discarded undelivered rows. A scan that stopped at its
    /// own limit or at the end of its input, and was then closed by a satisfied consumer, is not
    /// interrupted: progress settles its source either way the race goes.
    interrupted: bool,
    settlement: Option<McapSettlementPoint<'a>>,
}

impl<'a> McapBatchSink<'a> {
    #[cfg(test)]
    pub(super) fn new(
        schema: SchemaRef,
        batch_size: usize,
        limit: Option<usize>,
        tx: &'a tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
    ) -> DFResult<Self> {
        let requires_ordered_media = MediaDecoderRegistry::projected(&schema);
        Self::with_decoder_cache_metrics_and_media(
            schema,
            batch_size,
            limit,
            tx,
            Arc::new(DecoderCache::default()),
            None,
            requires_ordered_media,
        )
    }

    pub(super) fn new_with_metrics(
        schema: SchemaRef,
        batch_size: usize,
        limit: Option<usize>,
        tx: &'a tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
        metrics: &McapScanMetrics,
    ) -> DFResult<Self> {
        let requires_ordered_media = MediaDecoderRegistry::projected(&schema);
        Self::with_decoder_cache_metrics_and_media(
            schema,
            batch_size,
            limit,
            tx,
            Arc::new(DecoderCache::default()),
            Some(metrics),
            requires_ordered_media,
        )
    }

    pub(super) fn with_decoder_cache_metrics_and_media(
        schema: SchemaRef,
        batch_size: usize,
        limit: Option<usize>,
        tx: &'a tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
        decoder_cache: Arc<DecoderCache>,
        metrics: Option<&McapScanMetrics>,
        requires_ordered_media: bool,
    ) -> DFResult<Self> {
        let builder = McapBatchBuilder::new(schema, decoder_cache)?;
        let has_projected_decode = builder.has_projected_decode();
        let projected_decode_time = metrics
            .filter(|_| has_projected_decode)
            .map(|metrics| metrics.projected_decode_time.clone());
        let arrow_build_time = metrics
            .filter(|_| has_projected_decode)
            .map(|metrics| metrics.arrow_build_time.clone());
        Ok(Self {
            builder,
            batch_size,
            limit,
            emitted: 0,
            output_rows: metrics.map(|metrics| metrics.output_rows.clone()),
            tx,
            pending: VecDeque::new(),
            pending_bytes: 0,
            pending_buffers: HashMap::new(),
            pending_owner: PendingRowOwner::default(),
            requires_ordered_media,
            ordered_media_active: false,
            projected_decode_time: AccumulatedTime::new(projected_decode_time),
            arrow_build_time: AccumulatedTime::new(arrow_build_time),
            interrupted: false,
            settlement: None,
        })
    }

    /// Settle the scanned work before publishing the batch that ends it (see
    /// [`McapWorkSettlement`]).
    pub(super) fn with_settlement(mut self, settlement: Option<McapSettlementPoint<'a>>) -> Self {
        self.settlement = settlement;
        self
    }

    fn time_projected_decode<T>(&mut self, work: impl FnOnce(&mut McapBatchBuilder) -> T) -> T {
        self.projected_decode_time.measure(&mut self.builder, work)
    }

    fn time_arrow_build<T>(&mut self, work: impl FnOnce(&mut McapBatchBuilder) -> T) -> T {
        self.arrow_build_time.measure(&mut self.builder, work)
    }

    fn flush_compute_metrics(&mut self) {
        self.projected_decode_time.flush();
        self.arrow_build_time.flush();
    }

    pub(super) async fn append(&mut self, row: McapRow<'_>) -> DFResult<bool> {
        let decoded_media = self.time_projected_decode(|builder| builder.decode(&row, true));
        let (decoded, media) = decoded_media;
        // Planning is conservative about whether a file *may* need ordered media, because an
        // indexless or deferred object has no proven Channel catalog. Queuing is driven by the
        // first packet that actually defers a picture: until then every row resolves in place, so
        // nothing needs retroactive reordering and no row pays the owned-row copy.
        let media = if self.ordered_media_active {
            media
        } else {
            match media {
                MediaDecode::Ready(media) => return self.append_ready(row, decoded, media).await,
                MediaDecode::Pending(key) => {
                    if !self.requires_ordered_media {
                        return Err(DataFusionError::Internal(
                            "unprojected MCAP media decoder returned a pending row".into(),
                        ));
                    }
                    self.ordered_media_active = true;
                    MediaDecode::Pending(key)
                }
            }
        };
        let retain_data = self.builder.retains_row_data(&decoded, &media);
        let (retained_bytes, retained_buffer) =
            pending_row_retention(&row, &decoded, &media, retain_data);
        let row = self.pending_owner.row(row, retain_data);
        let media = match media {
            MediaDecode::Ready(media) => PendingMedia::Ready(media),
            MediaDecode::Pending(key) => PendingMedia::Video(key),
        };
        self.pending.push_back(PendingMcapRow {
            row,
            decoded,
            media,
            retained_bytes,
            retained_buffer,
        });
        self.retain_pending_bytes(retained_bytes, retained_buffer);
        if !self.drain_pending(false).await? {
            return Ok(false);
        }
        self.enforce_pending_bounds().await
    }

    pub(super) async fn append_ready(
        &mut self,
        row: McapRow<'_>,
        decoded: DecodedRow,
        media: MediaRow,
    ) -> DFResult<bool> {
        if self.limit.is_some_and(|limit| self.emitted >= limit) {
            return Ok(false);
        }
        // Time estimate+append together to reduce per-row clock overhead.
        let disposition = self.time_arrow_build(|builder| -> DFResult<AppendDisposition> {
            let row_bytes = builder.estimated_row_size(&row, &decoded, &media);
            if builder.len() > 0
                && builder.estimated_bytes().saturating_add(row_bytes) > MCAP_BATCH_BYTE_TARGET
            {
                Ok(AppendDisposition::NeedsFlush)
            } else {
                builder.append(&row, &decoded, &media, row_bytes)?;
                Ok(AppendDisposition::Appended)
            }
        })?;
        if matches!(disposition, AppendDisposition::NeedsFlush) {
            if !self.send().await? {
                return Ok(false);
            }
            // Finishing a BinaryView batch clears its shared schema buffers. Re-estimate against
            // the fresh builder so the first descriptor in the next batch is charged exactly once,
            // then append it inside the same timed region.
            self.time_arrow_build(|builder| {
                let row_bytes = builder.estimated_row_size(&row, &decoded, &media);
                builder.append(&row, &decoded, &media, row_bytes)
            })?;
        }
        self.emitted += 1;
        let limit_met = self.limit.is_some_and(|limit| self.emitted >= limit);
        if (self.builder.len() >= self.batch_size
            || self.builder.estimated_bytes() >= MCAP_BATCH_BYTE_TARGET
            || limit_met)
            && !self.publish(limit_met).await?
        {
            return Ok(false);
        }
        // The limit short-circuits first: a scan that met its limit stops without consulting the
        // channel, so a consumer satisfied by those rows is never mistaken for an interruption.
        Ok(self.limit.is_none_or(|limit| self.emitted < limit) && self.consumer_open())
    }

    pub(super) async fn drain_pending(&mut self, finishing: bool) -> DFResult<bool> {
        loop {
            let pending_video = match self.pending.front().map(|pending| &pending.media) {
                Some(PendingMedia::Ready(_)) => None,
                Some(PendingMedia::Video(key)) => Some(*key),
                None => return Ok(self.consumer_open()),
            };
            let resolved = if let Some(key) = pending_video {
                let Some(media) =
                    self.time_projected_decode(|builder| builder.resolve_media(key, finishing))
                else {
                    return Ok(self.consumer_open());
                };
                Some(media)
            } else {
                None
            };
            let pending = self
                .pending
                .pop_front()
                .expect("pending row inspected above");
            self.release_pending_bytes(pending.retained_bytes, pending.retained_buffer);
            let media = match pending.media {
                PendingMedia::Ready(media) => media,
                PendingMedia::Video(_) => resolved.expect("pending video row was resolved"),
            };
            if !self
                .append_ready(pending.row.borrowed(), pending.decoded, media)
                .await?
            {
                return Ok(false);
            }
        }
    }

    pub(super) fn retain_pending_bytes(
        &mut self,
        owned_bytes: usize,
        shared_buffer: Option<(usize, usize)>,
    ) {
        self.pending_bytes = self.pending_bytes.saturating_add(owned_bytes);
        if let Some(key @ (_, buffer_bytes)) = shared_buffer {
            let references = self.pending_buffers.entry(key).or_default();
            if *references == 0 {
                self.pending_bytes = self.pending_bytes.saturating_add(buffer_bytes);
            }
            *references = references.saturating_add(1);
        }
    }

    pub(super) fn release_pending_bytes(
        &mut self,
        owned_bytes: usize,
        shared_buffer: Option<(usize, usize)>,
    ) {
        self.pending_bytes = self.pending_bytes.saturating_sub(owned_bytes);
        let Some(key @ (_, buffer_bytes)) = shared_buffer else {
            return;
        };
        let Some(references) = self.pending_buffers.get_mut(&key) else {
            debug_assert!(false, "pending MCAP shared buffer was not retained");
            return;
        };
        *references = references.saturating_sub(1);
        if *references == 0 {
            self.pending_buffers.remove(&key);
            self.pending_bytes = self.pending_bytes.saturating_sub(buffer_bytes);
        }
    }

    pub(super) async fn enforce_pending_bounds(&mut self) -> DFResult<bool> {
        while pending_media_over_limit(
            self.pending.len(),
            self.pending_bytes
                .saturating_add(self.builder.pending_media_bytes()),
        ) {
            let key = match self.pending.front().map(|pending| &pending.media) {
                Some(PendingMedia::Video(key)) => *key,
                Some(PendingMedia::Ready(_)) => {
                    return Err(DataFusionError::Internal(
                        "ready MCAP row remained after pending drain".into(),
                    ));
                }
                None => return Ok(self.consumer_open()),
            };
            let media = self.time_projected_decode(|builder| {
                builder.abort_media(key, MCAP_PENDING_MEDIA_LIMIT_ERROR)
            });
            self.pending
                .front_mut()
                .expect("pending video inspected above")
                .media = PendingMedia::Ready(media);
            if !self.drain_pending(false).await? {
                return Ok(false);
            }
        }
        Ok(self.consumer_open())
    }

    /// Feed an ordered prerequisite to a stateful media decoder without materializing a SQL row.
    /// Non-media messages terminate before structured decoding, so broad time ranges do not make
    /// unrelated robotics channels pay decoder work.
    pub(super) async fn observe(&mut self, row: McapRow<'_>, emit: bool) -> DFResult<bool> {
        if emit {
            return self.append(row).await;
        }
        let decoded_media = self.time_projected_decode(|builder| builder.decode_media(&row, false));
        if decoded_media.is_some() {
            if !self.drain_pending(false).await? {
                return Ok(false);
            }
            return self.enforce_pending_bounds().await;
        }
        Ok(self.consumer_open())
    }

    pub(super) async fn finish(&mut self) -> DFResult<()> {
        let consumer_closed = self.tx.is_closed();
        let limit_met = self.limit.is_some_and(|limit| self.emitted >= limit);
        if consumer_closed && !limit_met && (self.builder.len() > 0 || !self.pending.is_empty()) {
            // Rows the departed consumer still needed will never reach it. Once the limit is met,
            // buffered rows beyond it (ordered media still pending) were never wanted.
            self.interrupted = true;
        }
        if consumer_closed || limit_met {
            self.builder.cancel_media();
            self.pending.clear();
            self.pending_bytes = 0;
            self.pending_buffers.clear();
            if consumer_closed {
                self.flush_compute_metrics();
                return Ok(());
            }
            return self.publish(limit_met).await.map(|_| ());
        }
        if self.requires_ordered_media() {
            self.time_projected_decode(McapBatchBuilder::finish_media);
            let _ = self.drain_pending(true).await?;
        }
        let at_input_end = self
            .settlement
            .is_some_and(|settlement| settlement.at_input_end);
        self.publish(at_input_end).await.map(|_| ())
    }

    pub(super) fn emitted(&self) -> usize {
        self.emitted
    }

    /// Whether a departed consumer cut this sink's work short (see the field).
    pub(super) fn interrupted(&self) -> bool {
        self.interrupted
    }

    /// Whether to keep scanning for the consumer; a closed channel marks the work interrupted.
    fn consumer_open(&mut self) -> bool {
        let open = !self.tx.is_closed();
        if !open {
            self.interrupted = true;
        }
        open
    }

    pub(super) fn remaining_limit(&self) -> Option<usize> {
        self.limit.map(|limit| limit.saturating_sub(self.emitted))
    }

    pub(super) fn has_limit(&self) -> bool {
        self.limit.is_some()
    }

    pub(super) fn retains_message_data(&self) -> bool {
        self.builder.retains_message_data()
    }

    pub(super) fn requires_ordered_media(&self) -> bool {
        self.requires_ordered_media
    }

    /// Publish a batch that does not end this sink's work.
    pub(super) async fn send(&mut self) -> DFResult<bool> {
        self.publish(false).await
    }

    /// Publish the buffered batch; `ends_work` settles this sink's work before the consumer can
    /// observe it. An empty builder publishes nothing and settles nothing: the producer settles
    /// after the scan returns, because no batch remains that a consumer could observe first.
    async fn publish(&mut self, ends_work: bool) -> DFResult<bool> {
        if self.builder.len() == 0 {
            self.flush_compute_metrics();
            return Ok(true);
        }
        let batch = self.time_arrow_build(McapBatchBuilder::finish);
        self.flush_compute_metrics();
        let batch = batch?;
        let rows = batch.num_rows();
        let settlement = self
            .settlement
            .filter(|_| ends_work)
            .map(|settlement| settlement.work);
        let sent = publish_batch(self.tx, batch, settlement).await;
        if !sent {
            self.interrupted = true;
        }
        if sent {
            if let Some(output_rows) = &self.output_rows {
                output_rows.add(rows);
            }
        }
        Ok(sent)
    }
}

impl Drop for McapBatchSink<'_> {
    fn drop(&mut self) {
        self.flush_compute_metrics();
    }
}

pub(super) struct McapRow<'a> {
    pub(super) source: &'a str,
    pub(super) profile: &'a str,
    pub(super) library: &'a str,
    pub(super) file_metadata: Option<&'a str>,
    pub(super) channel: &'a Channel<'a>,
    pub(super) message: &'a MessageHeader,
    pub(super) data: &'a [u8],
    pub(super) data_view: Option<BinaryBufferView>,
}

pub(super) type ChannelMetadataBuilder = ListBuilder<StructBuilder>;

#[derive(Clone, Copy)]
pub(super) struct SchemaDataView {
    block: u32,
    len: u32,
}

/// A batch-local BinaryView dictionary keyed by the MCAP schema ID. Unlike Arrow Dictionary this
/// keeps `schema_data` a normal binary value to SQL/PyArrow consumers; only its physical storage is
/// shared. Each distinct descriptor is copied into one Arrow buffer per output batch, then every
/// message row appends a 16-byte view of that buffer.
pub(super) struct SchemaDataBuilder {
    values: BinaryViewBuilder,
    views: HashMap<u16, SchemaDataView>,
}

#[derive(Clone)]
pub(super) struct FileMetadataView {
    source: (usize, usize),
    buffer: Buffer,
    block: u32,
    len: u32,
}

/// One file-metadata value shared by every row in an output batch.
///
/// A scan sink belongs to one [`McapWork`] unit, so its file metadata allocation is stable for the
/// sink's lifetime. Remembering that allocation by identity makes repeated row appends O(1): the
/// general string interner would otherwise hash and compare the complete JSON during both batch
/// sizing and append. The identity check turns any future violation of the one-file invariant into
/// an internal error instead of silently reusing the wrong Arrow view.
pub(super) struct FileMetadataBuilder {
    values: StringViewBuilder,
    view: Option<FileMetadataView>,
}

#[derive(Clone)]
pub(super) struct BinaryBufferView {
    pub(super) buffer: Buffer,
    pub(super) offset: u32,
    pub(super) len: u32,
}

impl BinaryBufferView {
    pub(super) fn subview(&self, range: &std::ops::Range<usize>) -> Option<Self> {
        if range.start > range.end || range.end > self.len as usize {
            return None;
        }
        let start = u32::try_from(range.start).ok()?;
        let len = u32::try_from(range.len()).ok()?;
        Some(Self {
            buffer: self.buffer.clone(),
            offset: self.offset.checked_add(start)?,
            len,
        })
    }
}

/// Builds ordinary Arrow BinaryView values while retaining existing object-store, decompression,
/// or decoder buffers. A buffer is registered once per output batch; subsequent rows append only
/// a 16-byte view. Values produced by the linear MCAP fallback have no retainable backing buffer
/// and use Arrow's normal copied append path.
pub(super) struct SharedBinaryViewBuilder {
    values: BinaryViewBuilder,
    blocks: HashMap<(usize, usize), u32>,
}

impl SharedBinaryViewBuilder {
    pub(super) fn new() -> Self {
        Self {
            values: BinaryViewBuilder::new(),
            blocks: HashMap::new(),
        }
    }

    pub(super) fn block(&mut self, buffer: &Buffer) -> DFResult<u32> {
        if buffer.len() >= ARROW_VIEW_BLOCK_LIMIT {
            return Err(exec_datafusion_err!(
                "read_mcap: binary backing buffer reaches or exceeds Arrow view storage's 4 GiB block limit"
            ));
        }
        let key = (buffer.as_ptr() as usize, buffer.len());
        if let Some(block) = self.blocks.get(&key) {
            return Ok(*block);
        }
        let block = self.values.append_block(buffer.clone());
        self.blocks.insert(key, block);
        Ok(block)
    }

    pub(super) fn append(&mut self, value: &[u8], view: Option<&BinaryBufferView>) -> DFResult<()> {
        if arrow_view_len(value.len()).is_none() {
            return Err(exec_datafusion_err!(
                "read_mcap: message data reaches or exceeds Arrow view storage's 4 GiB block limit"
            ));
        }
        if value.len() <= 12 {
            self.values.try_append_value(value)?;
            return Ok(());
        }
        if let Some(view) = view {
            let block = self.block(&view.buffer)?;
            self.values.try_append_view(block, view.offset, view.len)?;
        } else {
            self.values.try_append_value(value)?;
        }
        Ok(())
    }

    pub(super) fn append_option_bytes(&mut self, value: Option<&Bytes>) -> DFResult<()> {
        let Some(value) = value else {
            self.values.append_null();
            return Ok(());
        };
        let len = arrow_view_len(value.len()).ok_or_else(|| {
            exec_datafusion_err!(
                "read_mcap: decoded payload reaches or exceeds Arrow view storage's 4 GiB block limit"
            )
        })?;
        if len <= 12 {
            self.values.try_append_value(value)?;
            return Ok(());
        }
        let buffer = Buffer::from(value.clone());
        let block = self.block(&buffer)?;
        self.values.try_append_view(block, 0, len)?;
        Ok(())
    }

    pub(super) fn additional_buffer_size(&self, view: Option<&BinaryBufferView>) -> usize {
        let Some(view) = view else {
            return 0;
        };
        if view.len <= 12 {
            return 0;
        }
        let key = (view.buffer.as_ptr() as usize, view.buffer.len());
        if self.blocks.contains_key(&key) {
            0
        } else {
            view.buffer.len()
        }
    }

    pub(super) fn finish(&mut self) -> ArrayRef {
        self.blocks.clear();
        Arc::new(self.values.finish())
    }
}

#[derive(Clone)]
pub(super) struct SharedStringView {
    buffer: Buffer,
    block: u32,
    len: u32,
}

/// Batch-local interning for file-, channel-, and schema-level strings. Hash collisions are
/// resolved by comparing the retained bytes, so correctness does not depend on a hash alone.
/// Every distinct value is copied once into an Arrow-owned buffer and all repeated rows share it.
pub(super) struct SharedStringViewBuilder {
    values: StringViewBuilder,
    views: HashMap<u64, Vec<SharedStringView>>,
}

impl SharedStringViewBuilder {
    pub(super) fn new() -> Self {
        Self {
            values: StringViewBuilder::new(),
            views: HashMap::new(),
        }
    }

    pub(super) fn hash(value: &str) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    pub(super) fn find(&self, value: &str) -> Option<(u32, u32)> {
        self.views.get(&Self::hash(value)).and_then(|entries| {
            entries
                .iter()
                .find(|entry| entry.buffer.as_slice() == value.as_bytes())
                .map(|entry| (entry.block, entry.len))
        })
    }

    pub(super) fn append(&mut self, value: &str) -> DFResult<()> {
        let len = arrow_view_len(value.len()).ok_or_else(|| {
            exec_datafusion_err!(
                "read_mcap: string value reaches or exceeds Arrow view storage's 4 GiB block limit"
            )
        })?;
        // A value this short is stored inline in the 16-byte view itself, so there is no buffer to
        // share. Test the length before hashing: `message_encoding` and `schema_encoding` are
        // usually short enough to be inline; custom encoding names may exceed inline capacity.
        if len <= 12 {
            self.values.append_value(value);
            return Ok(());
        }
        let (block, len) = if let Some(view) = self.find(value) {
            view
        } else {
            let buffer = Buffer::from(Bytes::copy_from_slice(value.as_bytes()));
            let block = self.values.append_block(buffer.clone());
            self.views
                .entry(Self::hash(value))
                .or_default()
                .push(SharedStringView { buffer, block, len });
            (block, len)
        };
        self.values.try_append_view(block, 0, len)?;
        Ok(())
    }

    pub(super) fn append_option(&mut self, value: Option<&str>) -> DFResult<()> {
        if let Some(value) = value {
            self.append(value)
        } else {
            self.values.append_null();
            Ok(())
        }
    }

    pub(super) fn additional_buffer_size(&self, value: Option<&str>) -> usize {
        value.map_or(0, |value| {
            if value.len() <= 12 || self.find(value).is_some() {
                0
            } else {
                value.len()
            }
        })
    }

    pub(super) fn finish(&mut self) -> ArrayRef {
        self.views.clear();
        Arc::new(self.values.finish())
    }
}

impl FileMetadataBuilder {
    pub(super) fn new() -> Self {
        Self {
            values: StringViewBuilder::new(),
            view: None,
        }
    }

    pub(super) fn source(value: &str) -> (usize, usize) {
        (value.as_ptr() as usize, value.len())
    }

    pub(super) fn append(&mut self, value: Option<&str>) -> DFResult<()> {
        let value = value.ok_or_else(|| {
            DataFusionError::Internal("projected MCAP file metadata was not prepared".into())
        })?;
        let source = Self::source(value);
        let (block, len) = if let Some(view) = &mut self.view {
            if view.source != source {
                if view.buffer.as_slice() != value.as_bytes() {
                    return Err(DataFusionError::Internal(
                        "MCAP file metadata changed within one scan batch".into(),
                    ));
                }
                // Preserve the O(1) common path even if an equivalent value arrives from a new
                // stable allocation.
                view.source = source;
            }
            (view.block, view.len)
        } else {
            let len = arrow_view_len(value.len()).ok_or_else(|| {
                exec_datafusion_err!(
                    "read_mcap: file metadata reaches or exceeds Arrow view storage's 4 GiB block limit"
                )
            })?;
            let buffer = Buffer::from(Bytes::copy_from_slice(value.as_bytes()));
            let view = FileMetadataView {
                source,
                block: self.values.append_block(buffer.clone()),
                buffer,
                len,
            };
            let output = (view.block, view.len);
            self.view = Some(view);
            output
        };
        self.values.try_append_view(block, 0, len)?;
        Ok(())
    }

    pub(super) fn additional_buffer_size(&self, value: Option<&str>) -> usize {
        if self.view.is_some() {
            0
        } else {
            value.map_or(0, str::len)
        }
    }

    pub(super) fn finish(&mut self) -> ArrayRef {
        self.view = None;
        Arc::new(self.values.finish())
    }
}

impl SchemaDataBuilder {
    pub(super) fn new() -> Self {
        Self {
            values: BinaryViewBuilder::new(),
            views: HashMap::new(),
        }
    }

    pub(super) fn append(&mut self, schema: Option<&McapSchema<'_>>) -> DFResult<()> {
        let Some(schema) = schema else {
            self.values.append_null();
            return Ok(());
        };
        let view = if let Some(view) = self.views.get(&schema.id) {
            *view
        } else {
            let len = arrow_view_len(schema.data.len()).ok_or_else(|| {
                exec_datafusion_err!(
                    "read_mcap: schema {} data reaches or exceeds Arrow view storage's 4 GiB block limit",
                    schema.id
                )
            })?;
            let view = SchemaDataView {
                block: self
                    .values
                    .append_block(Buffer::from(schema.data.as_ref().to_vec())),
                len,
            };
            self.views.insert(schema.id, view);
            view
        };
        self.values.try_append_view(view.block, 0, view.len)?;
        Ok(())
    }

    pub(super) fn additional_buffer_size(&self, schema: Option<&McapSchema<'_>>) -> usize {
        schema.map_or(0, |schema| {
            if self.views.contains_key(&schema.id) {
                0
            } else {
                schema.data.len()
            }
        })
    }

    pub(super) fn finish(&mut self) -> ArrayRef {
        // `BinaryViewBuilder::finish` moves out its data blocks, so their indexes restart at zero.
        self.views.clear();
        Arc::new(self.values.finish())
    }
}

pub(super) enum McapColumnBuilder {
    Source(SharedStringViewBuilder),
    Profile(SharedStringViewBuilder),
    Library(SharedStringViewBuilder),
    Topic(SharedStringViewBuilder),
    ChannelId(UInt16Builder),
    Sequence(UInt32Builder),
    LogTime(TimestampNanosecondBuilder),
    PublishTime(TimestampNanosecondBuilder),
    LogTimeNs(UInt64Builder),
    PublishTimeNs(UInt64Builder),
    MessageEncoding(SharedStringViewBuilder),
    ChannelMetadata(Box<ChannelMetadataBuilder>),
    FileMetadata(FileMetadataBuilder),
    SchemaId(UInt16Builder),
    SchemaName(SharedStringViewBuilder),
    SchemaEncoding(SharedStringViewBuilder),
    SchemaData(SchemaDataBuilder),
    Data(SharedBinaryViewBuilder),
    Decoded(LargeStringBuilder),
    Payload(SharedBinaryViewBuilder),
    PayloadType(SharedStringViewBuilder),
    DecodeError(SharedStringViewBuilder),
    Image(SharedBinaryViewBuilder),
    Format(SharedStringViewBuilder),
    Width(Int32Builder),
    Height(Int32Builder),
    SizeBytes(Int64Builder),
    ImageError(SharedStringViewBuilder),
}

pub(super) fn append_mcap_byte_value(
    builder: &mut SharedBinaryViewBuilder,
    row: &McapRow<'_>,
    value: Option<&McapByteValue>,
    column: &str,
) -> DFResult<()> {
    let Some(value) = value else {
        return builder.append_option_bytes(None);
    };
    match value {
        McapByteValue::Owned(bytes) => builder.append_option_bytes(Some(bytes)),
        McapByteValue::MessageSlice(range) => {
            let bytes = row.data.get(range.clone()).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "decoded MCAP {column} range is outside message data"
                ))
            })?;
            let view = row.data_view.as_ref().and_then(|view| view.subview(range));
            builder.append(bytes, view.as_ref())
        }
    }
}

pub(super) fn mcap_byte_value_size(
    builder: &SharedBinaryViewBuilder,
    row: &McapRow<'_>,
    value: Option<&McapByteValue>,
) -> usize {
    let Some(value) = value else {
        return 0;
    };
    match value {
        McapByteValue::MessageSlice(range) => {
            let view = row.data_view.as_ref().and_then(|view| view.subview(range));
            if view.is_some() {
                builder.additional_buffer_size(view.as_ref())
            } else {
                range.len()
            }
        }
        McapByteValue::Owned(bytes) => bytes.len(),
    }
}

impl McapColumnBuilder {
    pub(super) fn new(field: &Field) -> DFResult<Self> {
        Ok(match field.name().as_str() {
            "source" => Self::Source(SharedStringViewBuilder::new()),
            "profile" => Self::Profile(SharedStringViewBuilder::new()),
            "library" => Self::Library(SharedStringViewBuilder::new()),
            "topic" => Self::Topic(SharedStringViewBuilder::new()),
            "channel_id" => Self::ChannelId(UInt16Builder::new()),
            "sequence" => Self::Sequence(UInt32Builder::new()),
            "log_time" => Self::LogTime(
                TimestampNanosecondBuilder::new().with_data_type(field.data_type().clone()),
            ),
            "publish_time" => Self::PublishTime(
                TimestampNanosecondBuilder::new().with_data_type(field.data_type().clone()),
            ),
            "log_time_ns" => Self::LogTimeNs(UInt64Builder::new()),
            "publish_time_ns" => Self::PublishTimeNs(UInt64Builder::new()),
            "message_encoding" => Self::MessageEncoding(SharedStringViewBuilder::new()),
            "channel_metadata" => Self::ChannelMetadata(Box::new(
                ListBuilder::new(StructBuilder::from_fields(channel_metadata_fields(), 0))
                    .with_field(channel_metadata_item()),
            )),
            FILE_METADATA_COLUMN => Self::FileMetadata(FileMetadataBuilder::new()),
            "schema_id" => Self::SchemaId(UInt16Builder::new()),
            "schema_name" => Self::SchemaName(SharedStringViewBuilder::new()),
            "schema_encoding" => Self::SchemaEncoding(SharedStringViewBuilder::new()),
            "schema_data" => Self::SchemaData(SchemaDataBuilder::new()),
            "data" => Self::Data(SharedBinaryViewBuilder::new()),
            DECODED_COLUMN => Self::Decoded(LargeStringBuilder::new()),
            PAYLOAD_COLUMN => Self::Payload(SharedBinaryViewBuilder::new()),
            PAYLOAD_TYPE_COLUMN => Self::PayloadType(SharedStringViewBuilder::new()),
            DECODE_ERROR_COLUMN => Self::DecodeError(SharedStringViewBuilder::new()),
            IMAGE_COLUMN => Self::Image(SharedBinaryViewBuilder::new()),
            FORMAT_COLUMN => Self::Format(SharedStringViewBuilder::new()),
            WIDTH_COLUMN => Self::Width(Int32Builder::new()),
            HEIGHT_COLUMN => Self::Height(Int32Builder::new()),
            SIZE_BYTES_COLUMN => Self::SizeBytes(Int64Builder::new()),
            IMAGE_ERROR_COLUMN => Self::ImageError(SharedStringViewBuilder::new()),
            other => return Err(exec_datafusion_err!("unknown read_mcap column {other:?}")),
        })
    }

    pub(super) fn append(
        &mut self,
        row: &McapRow<'_>,
        decoded: &DecodedRow,
        media: &MediaRow,
    ) -> DFResult<()> {
        let schema = row.channel.schema.as_deref();
        match self {
            Self::Source(builder) => builder.append(row.source)?,
            Self::Profile(builder) => builder.append(row.profile)?,
            Self::Library(builder) => builder.append(row.library)?,
            Self::Topic(builder) => builder.append(&row.channel.topic)?,
            Self::ChannelId(builder) => builder.append_value(row.channel.id),
            Self::Sequence(builder) => builder.append_value(row.message.sequence),
            Self::LogTime(builder) => {
                builder.append_option(i64::try_from(row.message.log_time).ok())
            }
            Self::PublishTime(builder) => {
                builder.append_option(i64::try_from(row.message.publish_time).ok())
            }
            Self::LogTimeNs(builder) => builder.append_value(row.message.log_time),
            Self::PublishTimeNs(builder) => builder.append_value(row.message.publish_time),
            Self::MessageEncoding(builder) => builder.append(&row.channel.message_encoding)?,
            Self::ChannelMetadata(builder) => {
                append_map(builder, &row.channel.metadata)?;
            }
            Self::FileMetadata(builder) => builder.append(row.file_metadata)?,
            Self::SchemaId(builder) => builder.append_option(schema.map(|schema| schema.id)),
            Self::SchemaName(builder) => {
                builder.append_option(schema.map(|schema| schema.name.as_str()))?
            }
            Self::SchemaEncoding(builder) => {
                builder.append_option(schema.map(|schema| schema.encoding.as_str()))?
            }
            Self::SchemaData(builder) => {
                builder.append(schema)?;
            }
            Self::Data(builder) => builder.append(row.data, row.data_view.as_ref())?,
            Self::Decoded(builder) => builder.append_option(decoded.decoded.as_deref()),
            Self::Payload(builder) => {
                append_mcap_byte_value(builder, row, decoded.payload.as_ref(), "payload")?
            }
            Self::PayloadType(builder) => builder.append_option(decoded.payload_type.as_deref())?,
            Self::DecodeError(builder) => builder.append_option(decoded.decode_error.as_deref())?,
            Self::Image(builder) => {
                append_mcap_byte_value(builder, row, media.image.as_ref(), "image")?
            }
            Self::Format(builder) => builder.append_option(media.format.as_deref())?,
            Self::Width(builder) => builder.append_option(media.width),
            Self::Height(builder) => builder.append_option(media.height),
            Self::SizeBytes(builder) => builder.append_option(media.size_bytes),
            Self::ImageError(builder) => builder.append_option(media.error.as_deref())?,
        }
        Ok(())
    }

    pub(super) fn retains_message_data(&self) -> bool {
        matches!(self, Self::Data(_) | Self::Payload(_) | Self::Image(_))
    }

    pub(super) fn estimated_row_size(
        &self,
        row: &McapRow<'_>,
        decoded: &DecodedRow,
        media: &MediaRow,
    ) -> usize {
        // Covers fixed values, offsets, and validity bits conservatively; variable payload bytes
        // dominate MCAP rows and are counted exactly for the projected columns only.
        const SLOT_OVERHEAD: usize = 8;
        let schema = row.channel.schema.as_deref();
        let variable = match self {
            Self::Source(builder) => builder.additional_buffer_size(Some(row.source)),
            Self::Profile(builder) => builder.additional_buffer_size(Some(row.profile)),
            Self::Library(builder) => builder.additional_buffer_size(Some(row.library)),
            Self::Topic(builder) => builder.additional_buffer_size(Some(&row.channel.topic)),
            Self::MessageEncoding(builder) => {
                builder.additional_buffer_size(Some(&row.channel.message_encoding))
            }
            Self::ChannelMetadata(_) => {
                row.channel
                    .metadata
                    .iter()
                    .fold(0usize, |size, (key, value)| {
                        size.saturating_add(key.len())
                            .saturating_add(value.len())
                            .saturating_add(16)
                    })
            }
            // StringView occupies 16 bytes rather than the generic fixed-width estimate's eight;
            // the backing JSON enters the batch only on its first row.
            Self::FileMetadata(builder) => {
                8usize.saturating_add(builder.additional_buffer_size(row.file_metadata))
            }
            Self::SchemaName(builder) => {
                builder.additional_buffer_size(schema.map(|schema| schema.name.as_str()))
            }
            Self::SchemaEncoding(builder) => {
                builder.additional_buffer_size(schema.map(|schema| schema.encoding.as_str()))
            }
            // A BinaryView itself occupies 16 bytes; descriptor bytes enter the batch only once
            // per schema and are therefore charged only on their first row.
            Self::SchemaData(builder) => {
                8usize.saturating_add(builder.additional_buffer_size(schema))
            }
            Self::Data(builder) => {
                let retained = builder.additional_buffer_size(row.data_view.as_ref());
                if row.data_view.is_some() {
                    retained
                } else {
                    row.data.len()
                }
            }
            Self::Decoded(_) => decoded.decoded.as_ref().map_or(0, String::len),
            Self::Payload(builder) => mcap_byte_value_size(builder, row, decoded.payload.as_ref()),
            Self::PayloadType(builder) => {
                builder.additional_buffer_size(decoded.payload_type.as_deref())
            }
            Self::DecodeError(builder) => {
                builder.additional_buffer_size(decoded.decode_error.as_deref())
            }
            Self::Image(builder) => mcap_byte_value_size(builder, row, media.image.as_ref()),
            Self::Format(builder) => builder.additional_buffer_size(media.format.as_deref()),
            Self::ImageError(builder) => builder.additional_buffer_size(media.error.as_deref()),
            Self::ChannelId(_)
            | Self::Sequence(_)
            | Self::LogTime(_)
            | Self::PublishTime(_)
            | Self::LogTimeNs(_)
            | Self::PublishTimeNs(_)
            | Self::SchemaId(_)
            | Self::Width(_)
            | Self::Height(_)
            | Self::SizeBytes(_) => 0,
        };
        SLOT_OVERHEAD.saturating_add(variable)
    }

    pub(super) fn finish(&mut self) -> ArrayRef {
        match self {
            Self::Source(builder)
            | Self::Profile(builder)
            | Self::Library(builder)
            | Self::Topic(builder)
            | Self::MessageEncoding(builder)
            | Self::SchemaName(builder)
            | Self::SchemaEncoding(builder)
            | Self::PayloadType(builder)
            | Self::DecodeError(builder)
            | Self::Format(builder)
            | Self::ImageError(builder) => builder.finish(),
            Self::Decoded(builder) => Arc::new(builder.finish()),
            Self::ChannelId(builder) | Self::SchemaId(builder) => Arc::new(builder.finish()),
            Self::Sequence(builder) => Arc::new(builder.finish()),
            Self::Width(builder) | Self::Height(builder) => Arc::new(builder.finish()),
            Self::SizeBytes(builder) => Arc::new(builder.finish()),
            Self::LogTime(builder) | Self::PublishTime(builder) => Arc::new(builder.finish()),
            Self::LogTimeNs(builder) | Self::PublishTimeNs(builder) => Arc::new(builder.finish()),
            Self::ChannelMetadata(builder) => Arc::new(builder.finish()),
            Self::FileMetadata(builder) => builder.finish(),
            Self::SchemaData(builder) => builder.finish(),
            Self::Data(builder) | Self::Payload(builder) | Self::Image(builder) => builder.finish(),
        }
    }
}

pub(super) fn append_map(
    builder: &mut ChannelMetadataBuilder,
    values: &BTreeMap<String, String>,
) -> DFResult<()> {
    let entries = builder.values();
    for (key, value) in values {
        entries
            .field_builder::<StringBuilder>(0)
            .ok_or_else(|| DataFusionError::Internal("missing MCAP metadata key builder".into()))?
            .append_value(key);
        entries
            .field_builder::<StringBuilder>(1)
            .ok_or_else(|| DataFusionError::Internal("missing MCAP metadata value builder".into()))?
            .append_value(value);
        entries.append(true);
    }
    builder.append(true);
    Ok(())
}

pub(super) struct McapBatchBuilder {
    schema: SchemaRef,
    columns: Vec<McapColumnBuilder>,
    pub(super) decoders: DecoderRegistry,
    media: MediaDecoderRegistry,
    len: usize,
    estimated_bytes: usize,
}

impl McapBatchBuilder {
    pub(super) fn new(schema: SchemaRef, decoder_cache: Arc<DecoderCache>) -> DFResult<Self> {
        let decoders = DecoderRegistry::with_cache(&schema, decoder_cache);
        let media = MediaDecoderRegistry::new(&schema);
        let columns = schema
            .fields()
            .iter()
            .map(|field| McapColumnBuilder::new(field))
            .collect::<DFResult<Vec<_>>>()?;
        Ok(Self {
            schema,
            columns,
            decoders,
            media,
            len: 0,
            estimated_bytes: 0,
        })
    }

    fn has_projected_decode(&self) -> bool {
        self.decoders.is_projected() || self.media.is_projected()
    }

    pub(super) fn decode(&mut self, row: &McapRow<'_>, wanted: bool) -> (DecodedRow, MediaDecode) {
        self.decode_media(row, wanted).unwrap_or_else(|| {
            (
                self.decoders.decode(row),
                MediaDecode::Ready(MediaRow::default()),
            )
        })
    }

    pub(super) fn decode_media(
        &mut self,
        row: &McapRow<'_>,
        wanted: bool,
    ) -> Option<(DecodedRow, MediaDecode)> {
        if !self.media.is_projected() {
            return None;
        }
        let envelope = self.media.envelope(row.channel)?;
        let mut decoded = self.decoders.decode_for_media(row);
        let media = self.media.decode_envelope(row, &decoded, wanted, envelope);
        // Media extraction temporarily broadens the decoder projection for recognized channels.
        // Drop those private intermediates immediately after use so delayed video rows retain only
        // values the SQL projection actually requested.
        self.decoders.retain_output_projection(&mut decoded);
        Some((decoded, media))
    }

    pub(super) fn resolve_media(&mut self, key: VideoKey, finishing: bool) -> Option<MediaRow> {
        self.media.resolve(key, finishing)
    }

    pub(super) fn abort_media(&mut self, key: VideoKey, message: &'static str) -> MediaRow {
        self.media.abort(key, message)
    }

    pub(super) fn pending_media_bytes(&self) -> usize {
        self.media.pending_bytes()
    }

    pub(super) fn finish_media(&mut self) {
        self.media.finish();
    }

    pub(super) fn cancel_media(&mut self) {
        self.media.cancel();
    }

    pub(super) fn retains_message_data(&self) -> bool {
        self.columns
            .iter()
            .any(McapColumnBuilder::retains_message_data)
    }

    pub(super) fn retains_row_data(&self, decoded: &DecodedRow, media: &MediaDecode) -> bool {
        self.columns.iter().any(|column| match column {
            McapColumnBuilder::Data(_) => true,
            McapColumnBuilder::Payload(_) => decoded
                .payload
                .as_ref()
                .is_some_and(McapByteValue::is_message_slice),
            McapColumnBuilder::Image(_) => match media {
                MediaDecode::Ready(row) => row
                    .image
                    .as_ref()
                    .is_some_and(McapByteValue::is_message_slice),
                MediaDecode::Pending(_) => false,
            },
            _ => false,
        })
    }

    pub(super) fn estimated_row_size(
        &self,
        row: &McapRow<'_>,
        decoded: &DecodedRow,
        media: &MediaRow,
    ) -> usize {
        self.columns.iter().fold(0usize, |size, column| {
            size.saturating_add(column.estimated_row_size(row, decoded, media))
        })
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }

    pub(super) fn append(
        &mut self,
        row: &McapRow<'_>,
        decoded: &DecodedRow,
        media: &MediaRow,
        row_bytes: usize,
    ) -> DFResult<()> {
        for column in &mut self.columns {
            column.append(row, decoded, media)?;
        }
        self.len += 1;
        self.estimated_bytes = self.estimated_bytes.saturating_add(row_bytes);
        Ok(())
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn finish(&mut self) -> DFResult<RecordBatch> {
        let rows = std::mem::take(&mut self.len);
        self.estimated_bytes = 0;
        let arrays = self
            .columns
            .iter_mut()
            .map(McapColumnBuilder::finish)
            .collect();
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        Ok(RecordBatch::try_new_with_options(
            self.schema.clone(),
            arrays,
            &options,
        )?)
    }
}
