//! The client half of the sources exchange over a shared authenticated channel.
//!
//! Client-read sources (a query's documents, forwarded as found) are uploaded through a `DoExchange`
//! one per server grant, and the server's rows stream back. Dropping the response stream cancels
//! upload and server work, including on LIMIT. Wire rows carry `(name, data, size_bytes, offset)`
//! bounded chunks; the server reassembles only an admitted, size-capped source.
//! See `src/flight/mod.rs`.

use std::sync::{Arc, LazyLock};

use crate::flight::remote_status::flight_error;
use arrow::array::{Array, LargeBinaryArray, RecordBatch, StringArray, UInt64Array};
use arrow::buffer::{Buffer, OffsetBuffer};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow_flight::decode::DecodedPayload;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::FlightDescriptor;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use futures::stream::{BoxStream, StreamExt, TryStreamExt};
use serde_json::json;
use tokio::sync::mpsc;

use super::RemoteConfig;

const SOURCE_WINDOW_FEATURE: &str = "parse_source_window";
const SOURCE_CHUNKS_FEATURE: &str = "parse_source_chunks";

/// Semantic Flight parse input: one document row with LargeBinary data, matching
/// `arrow.schema.PARSE_INPUT_SCHEMA`. The wire upload derives CHUNKED_INPUT_SCHEMA with size/offset
/// and one row per chunk. This semantic schema is constant across blob batches.
static PARSE_INPUT_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("data", DataType::LargeBinary, true),
    ]))
});

static DEMANDED_INPUT_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    let mut fields = PARSE_INPUT_SCHEMA.fields().to_vec();
    fields.push(Arc::new(Field::new("size_bytes", DataType::UInt64, true)));
    Arc::new(Schema::new(fields))
});

struct SourceGrant {
    index: usize,
    max_file_bytes: u64,
}

static CHUNKED_INPUT_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    let mut fields = DEMANDED_INPUT_SCHEMA.fields().to_vec();
    fields.push(Arc::new(Field::new("offset", DataType::UInt64, false)));
    Arc::new(Schema::new(fields))
});

/// Reassemble one admitted source below the semantic Python boundary. Both
/// directions share the same schema and frame limit; existing RPC cancellation
/// remains active while awaiting every frame. `None`: the upload ended before another
/// source began, which is how a sender says its last source was the previous one.
pub(super) async fn read_chunked_source(
    input: &super::batch_exchange::BatchExchange,
    max_bytes: u64,
) -> Result<Option<RecordBatch>, tonic::Status> {
    let invalid = tonic::Status::invalid_argument;
    let mut identity: Option<(String, u64)> = None;
    let mut bytes = Vec::new();
    loop {
        let Some(frame) = input.read_chunk().await? else {
            return match identity {
                None => Ok(None),
                Some(_) => Err(invalid("parse upload ended before source completion")),
            };
        };
        if !frame.app_metadata().is_empty() {
            return Err(invalid("unexpected parse source chunk metadata"));
        }
        let DecodedPayload::RecordBatch(batch) = frame.payload else {
            return Err(invalid("expected parse source chunk"));
        };
        if batch.num_rows() != 1 || batch.schema() != *CHUNKED_INPUT_SCHEMA {
            return Err(invalid("invalid parse source chunk schema or row count"));
        }
        let names = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let data = batch
            .column(1)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        let sizes = batch
            .column(2)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let offsets = batch
            .column(3)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        if names.is_null(0) || sizes.is_null(0) || offsets.is_null(0) {
            return Err(invalid("invalid parse source identity or offset"));
        }
        let (name, size, offset) = (names.value(0), sizes.value(0), offsets.value(0));
        if identity
            .as_ref()
            .is_some_and(|(expected, total)| expected != name || *total != size)
        {
            return Err(invalid("parse source identity changed within upload"));
        }
        if offset != bytes.len() as u64 {
            return Err(invalid("invalid parse source chunk offset"));
        }
        if data.is_null(0) {
            if size <= max_bytes || offset != 0 {
                return Err(invalid("parse source payload missing below byte limit"));
            }
            return batch
                .project(&[0, 1, 2])
                .map(Some)
                .map_err(|e| tonic::Status::invalid_argument(e.to_string()));
        }
        let chunk = data.value(0);
        if size > max_bytes
            || offset > size
            || chunk.len() as u64 > size - offset
            || chunk.len() > super::media_protocol::READ_SIZE
            || (chunk.is_empty() && size != 0)
        {
            return Err(invalid("invalid parse source chunk length or byte limit"));
        }
        if identity.is_none() {
            let capacity =
                usize::try_from(size).map_err(|_| invalid("parse source exceeds address space"))?;
            bytes
                .try_reserve_exact(capacity)
                .map_err(|e| tonic::Status::resource_exhausted(e.to_string()))?;
            identity = Some((name.to_owned(), size));
        }
        bytes.extend_from_slice(chunk);
        if bytes.len() as u64 == size {
            let data = LargeBinaryArray::new(
                OffsetBuffer::from_lengths([bytes.len()]),
                Buffer::from_vec(bytes),
                None,
            );
            return RecordBatch::try_new(
                DEMANDED_INPUT_SCHEMA.clone(),
                vec![
                    batch.column(0).clone(),
                    Arc::new(data),
                    batch.column(2).clone(),
                ],
            )
            .map(Some)
            .map_err(|e| tonic::Status::invalid_argument(e.to_string()));
        }
    }
}

/// One item of a parse exchange's response: projected pages, or the server's confirmation that
/// a source finished (every one of its pages was sent, then nothing failed it). Callers that
/// publish per-source results do so only on that confirmation.
pub(crate) enum ParseEvent {
    Pages(RecordBatch),
    SourceDone(String),
}

/// One lane of a streamed exchange: the stream's shared sources, and this lane's count of the
/// sources it took. Sources are sent one per server grant; the upload ends when the stream's
/// sender (a query's cache misses, forwarded as found) is dropped, which is how the server learns
/// the stream ended.
pub(crate) struct ParseSources(
    pub(crate) Arc<SharedSources>,
    pub(crate) Arc<std::sync::atomic::AtomicUsize>,
);

/// A streamed exchange's sources, shared by every lane of one query stream: a lane takes the
/// next source only after the server granted it one, so each source goes to a lane that asked.
pub(crate) struct SharedSources {
    receiver: tokio::sync::Mutex<mpsc::Receiver<RecordBatch>>,
    /// Sources handed to lanes, across all of them.
    taken: std::sync::atomic::AtomicUsize,
    taken_changed: tokio::sync::Notify,
}

impl SharedSources {
    pub(crate) fn new(receiver: mpsc::Receiver<RecordBatch>) -> Arc<Self> {
        Arc::new(Self {
            receiver: tokio::sync::Mutex::new(receiver),
            taken: std::sync::atomic::AtomicUsize::new(0),
            taken_changed: tokio::sync::Notify::new(),
        })
    }

    /// The next source for a lane its server just granted; `None` once the sources ended. The
    /// lane's own count rises before the stream's: whoever sees every source taken also sees
    /// which lane took the last one, so a lane holding a source is never taken for idle.
    async fn take(&self, lane: &std::sync::atomic::AtomicUsize) -> Option<RecordBatch> {
        let source = self.receiver.lock().await.recv().await;
        if source.is_some() {
            lane.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.taken.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.taken_changed.notify_waiters();
        }
        source
    }

    /// No lane takes another source: senders still waiting for room wake with an error.
    pub(crate) async fn close(&self) {
        self.receiver.lock().await.close();
    }

    /// Wait until lanes have taken at least `count` sources.
    pub(crate) async fn taken_at_least(&self, count: usize) {
        loop {
            let changed = self.taken_changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.taken.load(std::sync::atomic::Ordering::Acquire) >= count {
                return;
            }
            changed.await;
        }
    }
}

pub(crate) async fn open_sources_exchange(
    config: RemoteConfig,
    mut cmd: serde_json::Value,
    sources: ParseSources,
    projected_schema: SchemaRef,
) -> DFResult<BoxStream<'static, DFResult<ParseEvent>>> {
    // The server grants one source per admitted slot, at most the window requested here.
    let window = cmd["source_concurrency"]
        .as_u64()
        .filter(|window| *window > 0 && *window <= usize::MAX as u64)
        .ok_or_else(|| exec_datafusion_err!("parse exchange requires a positive source window"))?
        as usize;
    let discovery = config.clone();
    crate::execution_boundary::run(move || {
        let capabilities = discovery.capabilities();
        for required in [SOURCE_WINDOW_FEATURE, SOURCE_CHUNKS_FEATURE] {
            if !capabilities
                .features
                .iter()
                .any(|feature| feature == required)
            {
                return Err(exec_datafusion_err!(
                    "Remote image/document reads require {required} for bounded uploads; \
                     check server connectivity and authentication, and upgrade the remote \
                     Chowder server if necessary. No source payload was uploaded."
                ));
            }
        }
        Ok(())
    })
    .await?;
    let channel = config.channel().await?;
    let mut client = config.flight_client(channel)?;
    let upload_stop = tokio_util::sync::CancellationToken::new();
    cmd["source_chunks_v"] = json!(1);
    cmd["source_window_v"] = json!(1);
    let (grants, receiver) = mpsc::channel(window);
    let input = demanded_blobs(sources, receiver).take_until(upload_stop.clone().cancelled_owned());
    let descriptor = FlightDescriptor::new_cmd(cmd.to_string().into_bytes());
    let encoder = FlightDataEncoderBuilder::new()
        // Emit the descriptor/schema before polling a demand-gated first file.
        .with_schema(CHUNKED_INPUT_SCHEMA.clone())
        .with_flight_descriptor(Some(descriptor))
        .build(input);
    let response = client
        .do_exchange(encoder)
        .await
        .map_err(|e| flight_error("Flight parse DoExchange", e))?;
    // Keep the client's fallible upload/response stream. Control messages are
    // metadata on empty Arrow batches, so no custom raw tonic driver is needed.
    let mut next_grant = 0;
    let mut saw_schema = false;
    Ok(response
        .map_err(|e| flight_error("read Flight parse stream", e))
        .try_filter_map(move |data| {
            let metadata = data.app_metadata();
            let result = (|| match data.payload {
                DecodedPayload::Schema(_) if !saw_schema && metadata.is_empty() => {
                    saw_schema = true;
                    Ok(None)
                }
                DecodedPayload::RecordBatch(batch) if metadata.is_empty() => {
                    project_by_name(&batch, &projected_schema).map(|b| Some(ParseEvent::Pages(b)))
                }
                DecodedPayload::RecordBatch(batch) if batch.num_rows() == 0 => {
                    if metadata.len() > 4096 {
                        return Err(exec_datafusion_err!("oversized parse source demand"));
                    }
                    let value: serde_json::Value = serde_json::from_slice(&metadata)
                        .map_err(|_| exec_datafusion_err!("invalid parse source demand"))?;
                    if value["v"].as_u64() != Some(1) {
                        return Err(exec_datafusion_err!("invalid parse source demand version"));
                    }
                    if value["type"] == "parse_upload_stop" {
                        upload_stop.cancel();
                        return Ok(None);
                    }
                    if value["type"] == "parse_source_done" {
                        let source = value["source"].as_str().ok_or_else(|| {
                            exec_datafusion_err!("invalid parse source completion")
                        })?;
                        return Ok(Some(ParseEvent::SourceDone(source.to_string())));
                    }
                    if upload_stop.is_cancelled()
                        || value["type"] != "parse_source"
                        || value["index"].as_u64() != Some(next_grant as u64)
                    {
                        return Err(exec_datafusion_err!("invalid parse source demand sequence"));
                    }
                    let max_file_bytes = value["max_file_bytes"]
                        .as_u64()
                        .filter(|size| *size > 0 && *size < usize::MAX as u64)
                        .ok_or_else(|| {
                            exec_datafusion_err!("invalid parse source demand byte limit")
                        })?;
                    match grants.try_send(SourceGrant {
                        index: next_grant,
                        max_file_bytes,
                    }) {
                        // The upload already ended after its last source: this grant is how the
                        // server discovers that, and there is nothing more to send.
                        Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}
                        Err(mpsc::error::TrySendError::Full(_)) => {
                            return Err(exec_datafusion_err!(
                                "parse source demand exceeded its pending window"
                            ));
                        }
                    }
                    next_grant += 1;
                    Ok(None)
                }
                _ => Err(exec_datafusion_err!("unexpected parse stream message")),
            })();
            futures::future::ready(result)
        })
        .boxed())
}

/// Upload one source only after the server's existing reader admits it. Dropping
/// the response drops the sole grant sender, so a parked upload can terminate too.
/// The upload ends when the stream's sender is dropped; the server's next grant then finds the
/// stream ended.
fn demanded_blobs(
    sources: ParseSources,
    receiver: mpsc::Receiver<SourceGrant>,
) -> BoxStream<'static, Result<RecordBatch, FlightError>> {
    futures::stream::unfold(
        (sources, receiver, 0),
        |(sources, mut receiver, index)| async move {
            let grant = receiver.recv().await?;
            let batch = sources.0.take(&sources.1).await?;
            let result = if grant.index != index {
                Err(FlightError::protocol("out-of-order parse upload grant"))
            } else {
                bounded_source_batch(batch, grant.max_file_bytes)
            };
            Some((result, (sources, receiver, index + 1)))
        },
    )
    .map_ok(source_chunks)
    .try_flatten()
    .boxed()
}

fn bounded_source_batch(batch: RecordBatch, cap: u64) -> Result<RecordBatch, FlightError> {
    if batch.num_rows() != 1 || batch.schema() != *DEMANDED_INPUT_SCHEMA {
        return Err(FlightError::protocol(
            "invalid prepared parse source schema",
        ));
    }
    let names = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let data = batch
        .column(1)
        .as_any()
        .downcast_ref::<LargeBinaryArray>()
        .unwrap();
    let sizes = batch
        .column(2)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    if names.is_null(0)
        || sizes.is_null(0)
        || data.is_null(0)
        || sizes.value(0) != data.value_length(0) as u64
    {
        return Err(FlightError::protocol(
            "invalid prepared parse source payload",
        ));
    }
    if sizes.value(0) <= cap {
        return Ok(batch);
    }
    RecordBatch::try_new(
        DEMANDED_INPUT_SCHEMA.clone(),
        vec![
            batch.column(0).clone(),
            Arc::new(LargeBinaryArray::from(vec![None::<&[u8]>])),
            batch.column(2).clone(),
        ],
    )
    .map_err(FlightError::from)
}

/// Bound wire frames without copying the complete admitted source. Acquisition
/// remains the existing capped Source I/O collector; Arrow slices share its buffer.
fn source_chunks(batch: RecordBatch) -> BoxStream<'static, Result<RecordBatch, FlightError>> {
    let data = batch
        .column(1)
        .as_any()
        .downcast_ref::<LargeBinaryArray>()
        .unwrap();
    let length = data.value_length(0) as usize;
    futures::stream::iter(
        (0..length.max(1))
            .step_by(super::media_protocol::READ_SIZE)
            .map(move |offset| {
                let data = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<LargeBinaryArray>()
                    .unwrap();
                let chunk = if data.is_null(0) {
                    LargeBinaryArray::from(vec![None::<&[u8]>])
                } else {
                    let count = (length - offset).min(super::media_protocol::READ_SIZE);
                    LargeBinaryArray::new(
                        OffsetBuffer::from_lengths([count]),
                        data.values().slice_with_length(offset, count),
                        None,
                    )
                };
                RecordBatch::try_new(
                    CHUNKED_INPUT_SCHEMA.clone(),
                    vec![
                        batch.column(0).clone(),
                        Arc::new(chunk),
                        batch.column(2).clone(),
                        Arc::new(UInt64Array::from(vec![offset as u64])),
                    ],
                )
                .map_err(FlightError::from)
            }),
    )
    .boxed()
}

/// Reorder a server response batch into `target` (the projected schema) by column NAME, so the output
/// matches the projection DataFusion asked for regardless of the server's column order.
fn project_by_name(batch: &RecordBatch, target: &SchemaRef) -> DFResult<RecordBatch> {
    let columns = super::select_columns_by_name(batch, target.fields(), "remote parse")?;
    RecordBatch::try_new(target.clone(), columns)
        .map_err(|e| exec_datafusion_err!("assemble remote parse batch: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whoever sees the stream's taken count reach a source also sees the lane that took it:
    /// idle detection must never find "every source taken, none by this lane" for a lane
    /// holding the last source.
    #[test]
    fn a_lane_counts_its_source_before_the_stream_does() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .unwrap();
        for _ in 0..500 {
            runtime.block_on(async {
                let (sender, receiver) = mpsc::channel(1);
                let shared = SharedSources::new(receiver);
                let lane = Arc::new(AtomicUsize::new(0));
                sender.send(prepared_source(Some(b"pdf"), 3)).await.unwrap();
                let observer = {
                    let (shared, lane) = (shared.clone(), lane.clone());
                    tokio::spawn(async move {
                        shared.taken_at_least(1).await;
                        lane.load(Ordering::Acquire)
                    })
                };
                tokio::task::yield_now().await;
                assert!(shared.take(&lane).await.is_some());
                assert_eq!(observer.await.unwrap(), 1);
            });
        }
    }

    /// A server bounds a document lane's silence from the last received frame, so the exchange's
    /// counters must advance per frame while `read_chunked_source` is still assembling a file.
    #[tokio::test]
    async fn chunked_source_counters_advance_per_frame() {
        use arrow::ipc::writer::IpcWriteOptions;
        use arrow_flight::{FlightData, SchemaAsIpc};
        use std::time::Duration;
        let chunk = |data: &[u8], offset: u64| {
            let batch = RecordBatch::try_new(
                CHUNKED_INPUT_SCHEMA.clone(),
                vec![
                    Arc::new(StringArray::from(vec!["source.pdf"])),
                    Arc::new(LargeBinaryArray::from(vec![Some(data)])),
                    Arc::new(UInt64Array::from(vec![9])),
                    Arc::new(UInt64Array::from(vec![offset])),
                ],
            )
            .unwrap();
            super::super::server::encode_batch(batch)
                .unwrap()
                .collect::<Vec<FlightData>>()
        };
        let (sender, receiver) =
            futures::channel::mpsc::unbounded::<Result<FlightData, tonic::Status>>();
        let (exchange, _output) = super::super::batch_exchange::BatchExchange::new(
            receiver,
            tokio_util::sync::CancellationToken::new(),
        );
        sender
            .unbounded_send(Ok(SchemaAsIpc::new(
                &CHUNKED_INPUT_SCHEMA,
                &IpcWriteOptions::default(),
            )
            .into()))
            .unwrap();
        let reader = exchange.clone();
        let assembling = tokio::spawn(async move { read_chunked_source(&reader, 9).await });
        let mut last = exchange.statistics();
        for (index, part) in [&b"abc"[..], b"def", b"ghi"].into_iter().enumerate() {
            for frame in chunk(part, 3 * index as u64) {
                sender.unbounded_send(Ok(frame)).unwrap();
            }
            let rows = index as u64 + 1;
            tokio::time::timeout(Duration::from_secs(5), async {
                while exchange.statistics().input_rows < rows {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("counters advance as each frame arrives");
            let stats = exchange.statistics();
            assert_eq!(stats.input_rows, rows);
            assert!(stats.input_bytes > last.input_bytes);
            if rows < 3 {
                assert!(!assembling.is_finished(), "the file is still assembling");
            }
            last = stats;
        }
        let source = assembling.await.unwrap().unwrap().unwrap();
        assert_eq!(source.num_rows(), 1);
        assert_eq!(exchange.statistics().output_rows, 0);
    }

    fn prepared_source(payload: Option<&[u8]>, size: u64) -> RecordBatch {
        RecordBatch::try_new(
            DEMANDED_INPUT_SCHEMA.clone(),
            vec![
                Arc::new(StringArray::from(vec!["source.pdf"])),
                Arc::new(LargeBinaryArray::from(vec![payload])),
                Arc::new(UInt64Array::from(vec![size])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn prepared_source_checks_payload_and_admission_limit() {
        let source = prepared_source(Some(b"pdf"), 3);
        let accepted = bounded_source_batch(source.clone(), 3).unwrap();
        assert_eq!(accepted, source);
        let rejected = bounded_source_batch(source, 2).unwrap();
        assert!(rejected.column(1).is_null(0));
        assert_eq!(
            rejected.column(2),
            prepared_source(Some(b"pdf"), 3).column(2)
        );
        assert!(bounded_source_batch(prepared_source(Some(b"pdf"), 4), 4).is_err());
        assert!(bounded_source_batch(prepared_source(None, 3), 4).is_err());
        assert!(bounded_source_batch(prepared_source(Some(b""), 0), 4).is_ok());
        assert!(
            bounded_source_batch(RecordBatch::new_empty(DEMANDED_INPUT_SCHEMA.clone()), 4).is_err()
        );
    }
}
