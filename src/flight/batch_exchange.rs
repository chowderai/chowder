//! Bounded native RPC I/O for existing semantic (non-media) Python handlers.
//! This does not schedule model work. It adapts Arrow batches/metadata while
//! media bytes take the direct source path in media_exchange.
use super::server::{encode_batch, EncodedBatch, ExchangeLifetime, ReplyStream};
use arrow::{datatypes::SchemaRef, ipc::writer::IpcWriteOptions, record_batch::RecordBatch};
use arrow_flight::{
    decode::{DecodedFlightData, DecodedPayload, FlightDataDecoder},
    FlightData, SchemaAsIpc,
};
use bytes::Bytes;
use futures::{Stream, StreamExt};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex};
use tokio_util::sync::CancellationToken;
use tonic::Status;

struct Input {
    decoder: FlightDataDecoder,
    schema: Option<SchemaRef>,
}

enum Output {
    Begin(SchemaRef),
    Batch(RecordBatch, Bytes),
    Metadata(Bytes),
    Complete,
}

/// Progress counters, readable while a reader holds the input (e.g. while
/// `read_chunked_source` assembles a file): a server bounds silence from them.
#[derive(Default)]
struct Counters {
    input_bytes: AtomicU64,
    input_rows: AtomicU64,
    output_rows: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Statistics {
    /// Flight bytes (header, body, metadata) of every received frame, counted before decoding:
    /// schema, dictionary and metadata-only frames included.
    pub input_bytes: u64,
    /// Rows of every received record batch.
    pub input_rows: u64,
    /// Rows of every record batch handed to the reply stream.
    pub output_rows: u64,
}

#[derive(Clone)]
pub(crate) struct BatchExchange {
    input: Arc<Mutex<Input>>,
    output: mpsc::Sender<Output>,
    life: Arc<ExchangeLifetime>,
    counters: Arc<Counters>,
}

impl BatchExchange {
    pub(crate) fn new(
        input: impl Stream<Item = Result<FlightData, Status>> + Send + 'static,
        parent: CancellationToken,
    ) -> (Self, ReplyStream<FlightData>) {
        // Bytes are counted off the raw stream: the decoder consumes dictionary frames without
        // yielding them, and each still shows the upload is alive.
        let counters = Arc::<Counters>::default();
        let input = super::server::input_frames(input.inspect({
            let counters = counters.clone();
            move |frame| {
                if let Ok(frame) = frame {
                    let bytes =
                        frame.data_header.len() + frame.data_body.len() + frame.app_metadata.len();
                    counters
                        .input_bytes
                        .fetch_add(bytes as u64, Ordering::Relaxed);
                }
            }
        }));
        let life = Arc::new(ExchangeLifetime::new(parent));
        let (output, receiver) = mpsc::channel(1);
        let exchange = Self {
            input: Arc::new(Mutex::new(Input {
                decoder: FlightDataDecoder::new(input),
                schema: None,
            })),
            output,
            life: life.clone(),
            counters,
        };
        let stream = output_stream(receiver, life);
        (exchange, stream)
    }

    pub(crate) fn stop_signal(&self) -> CancellationToken {
        self.life.stop.clone()
    }

    pub(crate) fn statistics(&self) -> Statistics {
        let counters = &self.counters;
        Statistics {
            input_bytes: counters.input_bytes.load(Ordering::Relaxed),
            input_rows: counters.input_rows.load(Ordering::Relaxed),
            output_rows: counters.output_rows.load(Ordering::Relaxed),
        }
    }

    fn received(&self, frame: &DecodedFlightData) {
        if let DecodedPayload::RecordBatch(batch) = &frame.payload {
            self.counters
                .input_rows
                .fetch_add(batch.num_rows() as u64, Ordering::Relaxed);
        }
    }
    pub(crate) fn fail(&self, error: Status) {
        self.life.fail(error);
    }

    pub(crate) fn configure_deadline(&self, remaining: std::time::Duration) -> Result<(), Status> {
        self.life.configure_deadline(remaining)
    }

    async fn send(&self, value: Output) -> Result<(), Status> {
        tokio::select! { biased;
            _ = self.life.cancelled() => Err(self.life.status()),
            result = self.output.send(value) => result.map_err(|_| self.life.status()),
        }
    }
    pub(crate) async fn begin(&self, schema: SchemaRef) -> Result<(), Status> {
        self.send(Output::Begin(schema)).await
    }
    pub(crate) async fn write_batch(&self, batch: RecordBatch) -> Result<(), Status> {
        self.write_with_metadata(batch, Bytes::new()).await
    }
    pub(crate) async fn write_with_metadata(
        &self,
        batch: RecordBatch,
        metadata: Bytes,
    ) -> Result<(), Status> {
        let rows = batch.num_rows() as u64;
        self.send(Output::Batch(batch, metadata)).await?;
        self.counters.output_rows.fetch_add(rows, Ordering::Relaxed);
        Ok(())
    }
    pub(crate) async fn write_metadata(&self, bytes: Bytes) -> Result<(), Status> {
        self.send(Output::Metadata(bytes)).await
    }
    pub(crate) async fn complete(&self) -> Result<(), Status> {
        self.send(Output::Complete).await
    }

    pub(crate) async fn schema(&self) -> Result<SchemaRef, Status> {
        tokio::select! { biased;
            _ = self.life.cancelled() => Err(self.life.status()),
            result = async {
                let mut input = self.input.lock().await;
                if let Some(schema) = &input.schema { return Ok(schema.clone()); }
                let frame = input.decoder.next().await.transpose().map_err(invalid)?;
                if let Some(frame) = &frame { self.received(frame); }
                match frame.map(|frame| frame.payload) {
                    Some(DecodedPayload::Schema(schema)) => { input.schema = Some(schema.clone()); Ok(schema) },
                    _ => Err(invalid("missing input schema")),
                }
            } => result,
        }
    }

    pub(crate) async fn read_chunk(&self) -> Result<Option<DecodedFlightData>, Status> {
        tokio::select! { biased;
            _ = self.life.cancelled() => Err(self.life.status()),
            result = async {
                let mut input = self.input.lock().await;
                loop {
                    let Some(frame) = input.decoder.next().await.transpose().map_err(invalid)? else { return Ok(None); };
                    self.received(&frame);
                    match &frame.payload {
                        DecodedPayload::Schema(schema) if input.schema.is_none() => input.schema = Some(schema.clone()),
                        DecodedPayload::Schema(_) => return Err(invalid("duplicate input schema")),
                        _ => return Ok(Some(frame)),
                    }
                }
            } => result,
        }
    }
}

fn invalid(error: impl std::fmt::Display) -> Status {
    Status::invalid_argument(error.to_string())
}

struct OutputState {
    input: mpsc::Receiver<Output>,
    life: Arc<ExchangeLifetime>,
    _guard: tokio_util::sync::DropGuard,
    schema: Option<SchemaRef>,
    encoder: Option<(EncodedBatch, Bytes)>,
}

fn output_stream(
    input: mpsc::Receiver<Output>,
    life: Arc<ExchangeLifetime>,
) -> ReplyStream<FlightData> {
    let state = OutputState {
        input,
        _guard: life.stop.clone().drop_guard(),
        life,
        schema: None,
        encoder: None,
    };
    futures::stream::try_unfold(state, |mut state| async move {
        loop {
            state.life.check()?;
            if let Some((encoder, metadata)) = &mut state.encoder {
                if let Some(mut frame) = encoder.next() {
                    if !metadata.is_empty() && arrow::ipc::root_as_message(&frame.data_header).map_err(invalid)?.header_type() == arrow::ipc::MessageHeader::RecordBatch {
                        frame.app_metadata = std::mem::take(metadata);
                    }
                    return Ok(Some((frame, state)));
                }
                state.encoder = None;
            }
            let command = tokio::select! { biased;
                _ = state.life.cancelled() => Err(state.life.status()),
                command = state.input.recv() => command.ok_or_else(|| state.life.backend_closed("backend ended without completion")),
            }?;
            match command {
                Output::Begin(value) => {
                    if state.schema.is_some() { return Err(invalid("duplicate output schema")); }
                    let frame = SchemaAsIpc::new(&value, &IpcWriteOptions::default()).into();
                    state.schema = Some(value);
                    return Ok(Some((frame, state)));
                },
                Output::Metadata(bytes) => return Ok(Some((FlightData { app_metadata: bytes, ..Default::default() }, state))),
                Output::Batch(batch, metadata) => {
                    if state.schema.as_ref() != Some(&batch.schema()) { return Err(invalid("output batch does not match schema")); }
                    state.encoder = Some((encode_batch(batch)?, metadata));
                },
                Output::Complete => return Ok(None),
            }
        }
    }).boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::{
        array::Int64Array,
        datatypes::{DataType, Field, Schema},
    };
    use arrow_flight::error::FlightError;
    use futures::TryStreamExt;
    use std::time::Duration;

    #[tokio::test]
    async fn a_write_after_the_reply_stream_is_gone_fails_as_cancelled() {
        // A backend polling `stop_signal()` and then writing can see the write fail first: the
        // reply stream's channel closes as it drops, with the stop flagged in the same drop.
        let (exchange, output) =
            BatchExchange::new(futures::stream::pending(), CancellationToken::new());
        drop(output);
        assert!(exchange.stop_signal().is_cancelled());
        let error = exchange
            .write_metadata(Bytes::from_static(b"{}"))
            .await
            .expect_err("a write to a gone client");
        assert_eq!(error.code(), tonic::Code::Cancelled);
    }

    #[tokio::test]
    async fn deadline_wakes_stalled_upload_without_output_polling() {
        let parent = CancellationToken::new();
        let (exchange, _output) = BatchExchange::new(futures::stream::pending(), parent.clone());
        let reader = exchange.clone();
        let waiting = tokio::spawn(async move { reader.read_chunk().await });
        tokio::task::yield_now().await;
        exchange.configure_deadline(Duration::ZERO).unwrap();
        // Reconfiguration must never extend a deadline.
        exchange
            .configure_deadline(Duration::from_secs(60))
            .unwrap();
        let error = tokio::time::timeout(Duration::from_secs(1), waiting)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
        assert!(exchange.stop_signal().is_cancelled());
        assert!(!parent.is_cancelled());
    }

    #[tokio::test]
    async fn deadline_wakes_full_output_and_idle_result_stream() {
        let (exchange, mut output) =
            BatchExchange::new(futures::stream::pending(), CancellationToken::new());
        exchange
            .write_metadata(Bytes::from_static(b"first"))
            .await
            .unwrap();
        exchange
            .configure_deadline(Duration::from_millis(10))
            .unwrap();
        let error = tokio::time::timeout(
            Duration::from_secs(1),
            exchange.write_metadata(Bytes::from_static(b"blocked")),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(
            output.next().await.unwrap().unwrap_err().code(),
            tonic::Code::DeadlineExceeded
        );

        let (exchange, mut output) =
            BatchExchange::new(futures::stream::pending(), CancellationToken::new());
        exchange
            .configure_deadline(Duration::from_millis(10))
            .unwrap();
        let error = tokio::time::timeout(Duration::from_secs(1), output.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
    }

    #[tokio::test]
    async fn failure_wakes_stalled_input_and_output_with_original_status() {
        let parent = CancellationToken::new();
        let (exchange, mut output) = BatchExchange::new(futures::stream::pending(), parent.clone());
        let reader = exchange.clone();
        let waiting = tokio::spawn(async move { reader.schema().await });
        exchange.fail(Status::data_loss("backend failed"));
        assert_eq!(
            output.next().await.unwrap().unwrap_err().code(),
            tonic::Code::DataLoss
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), waiting)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err()
                .code(),
            tonic::Code::DataLoss
        );
        assert!(!parent.is_cancelled());
    }

    #[tokio::test]
    async fn output_is_bounded_and_drop_retires_retained_backend() {
        let (exchange, output) =
            BatchExchange::new(futures::stream::pending(), CancellationToken::new());
        exchange
            .write_metadata(Bytes::from_static(b"first"))
            .await
            .unwrap();
        assert!(tokio::time::timeout(
            Duration::from_millis(10),
            exchange.write_metadata(Bytes::from_static(b"second"))
        )
        .await
        .is_err());
        drop(output);
        assert!(exchange.stop_signal().is_cancelled());
        assert!(exchange.complete().await.is_err());
        assert!(exchange.read_chunk().await.is_err());
    }

    /// A silence watchdog must see every received frame: the decoder consumes dictionary frames
    /// without yielding them, so their bytes are counted before decoding.
    #[tokio::test]
    async fn input_bytes_count_dictionary_frames_as_they_arrive() {
        let wire = |frame: &FlightData| {
            (frame.data_header.len() + frame.data_body.len() + frame.app_metadata.len()) as u64
        };
        let is_dictionary = |frame: &FlightData| {
            arrow::ipc::root_as_message(&frame.data_header)
                .unwrap()
                .header_type()
                == arrow::ipc::MessageHeader::DictionaryBatch
        };
        let batch = |values: [&str; 2]| {
            let dictionary: arrow::array::DictionaryArray<arrow::datatypes::Int8Type> =
                values.into_iter().map(Some).collect();
            RecordBatch::try_from_iter([("value", Arc::new(dictionary) as arrow::array::ArrayRef)])
                .unwrap()
        };
        let batches = [batch(["a", "b"]), batch(["c", "d"]), batch(["e", "f"])];
        let schema = batches[0].schema();
        let (sender, receiver) = futures::channel::mpsc::unbounded::<Result<FlightData, Status>>();
        let (exchange, _output) = BatchExchange::new(receiver, CancellationToken::new());
        let schema_frame: FlightData =
            SchemaAsIpc::new(&schema, &IpcWriteOptions::default()).into();
        let mut expected = wire(&schema_frame);
        sender.unbounded_send(Ok(schema_frame)).unwrap();
        assert_eq!(exchange.schema().await.unwrap(), schema);
        assert_eq!(exchange.statistics().input_bytes, expected);
        let reader = exchange.clone();
        let reading = tokio::spawn(async move {
            let mut rows = 0;
            while let Some(frame) = reader.read_chunk().await.unwrap() {
                if let DecodedPayload::RecordBatch(batch) = frame.payload {
                    rows += batch.num_rows();
                }
            }
            rows
        });
        let wait_for = |bytes: u64| {
            let exchange = exchange.clone();
            async move {
                tokio::time::timeout(Duration::from_secs(5), async {
                    while exchange.statistics().input_bytes < bytes {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("input_bytes advances as each frame arrives");
                assert_eq!(exchange.statistics().input_bytes, bytes);
            }
        };
        for (index, batch) in batches.iter().enumerate() {
            let frames: Vec<_> = encode_batch(batch.clone()).unwrap().collect();
            let (dictionaries, rest) = frames.split_at(frames.len() - 1);
            assert!(!dictionaries.is_empty() && dictionaries.iter().all(is_dictionary));
            // A dictionary-only frame is progress although no batch is yielded for it.
            for frame in dictionaries {
                expected += wire(frame);
                sender.unbounded_send(Ok(frame.clone())).unwrap();
                wait_for(expected).await;
                assert_eq!(exchange.statistics().input_rows, index as u64 * 2);
            }
            expected += wire(&rest[0]);
            sender.unbounded_send(Ok(rest[0].clone())).unwrap();
            wait_for(expected).await;
        }
        drop(sender);
        assert_eq!(reading.await.unwrap(), 6);
        let stats = exchange.statistics();
        assert_eq!((stats.input_bytes, stats.input_rows), (expected, 6));
    }

    #[tokio::test]
    async fn schema_batch_and_explicit_completion_roundtrip() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![7]))])
            .unwrap();
        roundtrip(batch).await;
        roundtrip(RecordBatch::new_empty(schema)).await;
        let dictionary: arrow::array::DictionaryArray<arrow::datatypes::Int8Type> =
            [Some("one"), Some("two")].into_iter().collect();
        let dictionary = Arc::new(dictionary) as arrow::array::ArrayRef;
        roundtrip(RecordBatch::try_from_iter([("value", dictionary)]).unwrap()).await;
    }

    async fn roundtrip(batch: RecordBatch) {
        let schema = batch.schema();
        let schema_frame: FlightData =
            SchemaAsIpc::new(&schema, &IpcWriteOptions::default()).into();
        let input = futures::stream::iter(
            std::iter::once(schema_frame)
                .chain(encode_batch(batch.clone()).unwrap())
                .map(Ok),
        );
        let (exchange, mut output) = BatchExchange::new(input, CancellationToken::new());
        assert_eq!(exchange.schema().await.unwrap(), schema);
        let data = exchange.read_chunk().await.unwrap().unwrap();
        assert!(matches!(data.payload, DecodedPayload::RecordBatch(_)));
        assert!(exchange.read_chunk().await.unwrap().is_none());
        let expected = batch.clone();
        let worker = tokio::spawn(async move {
            exchange.begin(schema).await.unwrap();
            exchange
                .write_with_metadata(batch, Bytes::from_static(b"paired"))
                .await
                .unwrap();
            exchange.complete().await.unwrap();
        });
        let frames: Vec<_> = output.by_ref().collect().await;
        worker.await.unwrap();
        let paired: Vec<_> = frames
            .iter()
            .filter_map(|frame| frame.as_ref().ok())
            .filter(|frame| !frame.app_metadata.is_empty())
            .collect();
        assert_eq!(paired.len(), 1);
        assert_eq!(paired[0].app_metadata, Bytes::from_static(b"paired"));
        assert_eq!(
            arrow::ipc::root_as_message(&paired[0].data_header)
                .unwrap()
                .header_type(),
            arrow::ipc::MessageHeader::RecordBatch
        );
        let mut decoded = arrow_flight::decode::FlightRecordBatchStream::new_from_flight_data(
            futures::stream::iter(frames).map_err(FlightError::from),
        );
        assert_eq!(decoded.next().await.unwrap().unwrap(), expected);
        assert!(decoded.next().await.is_none());
    }
}
