//! Native media client source upload primitives. Source authority remains local;
//! Source access stays client-owned; names may identify sources, but source credentials
//! and authority to open them are not delegated to the compute endpoint.
use super::{
    data_lease::HeldLease,
    media_exchange::input_schema,
    media_protocol::{MediaProtocol, Send, READ_SIZE},
    server::{encode_batch, ExchangeLifetime},
    RemoteConfig,
};
use crate::flight::remote_status::remote_status_error;
use crate::source_io::{BufferedSourceReader, ByteSource, SourceDigest};
use arrow::{
    array::{Int64Array, LargeBinaryArray},
    buffer::{Buffer, OffsetBuffer},
    datatypes::{Schema, SchemaRef},
    ipc::{writer::IpcWriteOptions, MessageHeader},
    record_batch::RecordBatch,
};
use arrow_flight::{FlightData, FlightDescriptor, SchemaAsIpc};
use bytes::Bytes;
use datafusion::common::{exec_datafusion_err, Result};
use futures::{future::BoxFuture, stream::BoxStream, StreamExt};
use serde_json::Value;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tonic::Status;

/// A media exchange fails after this long without progress while it waits on the server: no
/// response message (a row, a directive, an event, the trailers) and no upload. The bound is on
/// silence, not on the exchange's length: a long source on a busy server legitimately streams for
/// hours, and fails only if it stops. Waits on this query's own consumer don't count.
const MEDIA_IDLE: Duration = Duration::from_secs(600);

fn idle_error() -> Status {
    Status::deadline_exceeded(format!(
        "media exchange timed out: no progress for {}s while waiting on the server",
        MEDIA_IDLE.as_secs()
    ))
}

pub(crate) enum MediaEvent {
    Metadata(Bytes),
    Batch(RecordBatch),
}

/// Borrow the reader's pinned source and existing cold-read digest. Transport
/// observes bytes but owns neither cache validity nor durable publication.
#[derive(Clone)]
pub(crate) struct MediaSource {
    source: ByteSource,
    digest: Option<Arc<SourceDigest>>,
    touched: Arc<AtomicBool>,
    activity: Arc<crate::pipeline_rt::PythonActivity>,
    readahead: usize,
}

impl MediaSource {
    pub(crate) fn new(source: ByteSource, digest: Option<Arc<SourceDigest>>) -> Result<Self> {
        if digest
            .as_ref()
            .is_some_and(|digest| digest.size() != source.size())
        {
            return Err(exec_datafusion_err!("media source digest size mismatch"));
        }
        Ok(Self {
            source,
            digest,
            touched: Arc::new(AtomicBool::new(false)),
            activity: crate::pipeline_rt::PythonActivity::register(crate::query_cancel::current())
                .map_err(|error| exec_datafusion_err!("{error}"))?,
            readahead: super::media_protocol::READ_SIZE,
        })
    }

    pub(crate) fn with_readahead(mut self, readahead: usize) -> Result<Self> {
        if readahead == 0 || readahead > super::media_protocol::READAHEAD {
            return Err(exec_datafusion_err!(
                "media source read-ahead must be between 1 and {} bytes",
                super::media_protocol::READAHEAD
            ));
        }
        self.readahead = readahead;
        Ok(self)
    }

    fn size(&self) -> u64 {
        self.source.size()
    }
}

/// One RPC's bounded transport owner, not a source scheduler. Its task replaces
/// the Python range-pump thread and continues pushing source bytes while the
/// existing reader processes a result. Semantic receipt validation/cache
/// publication stay with that reader and must wait for successful next() EOF.
pub(crate) struct MediaClient {
    touched: Arc<AtomicBool>,
    events: mpsc::Receiver<MediaEvent>,
    credits: MediaCredits,
    life: Arc<ExchangeLifetime>,
    driver: Option<tokio::task::JoinHandle<std::result::Result<(), Status>>>,
    _retirement: Option<Arc<dyn crate::query_cancel::ExecutionResource>>,
}

#[derive(Clone)]
pub(crate) struct MediaCredits {
    acknowledgements: mpsc::Sender<()>,
    life: Arc<ExchangeLifetime>,
}

impl MediaCredits {
    pub(crate) fn acknowledge(&self) -> Result<()> {
        if self.life.stop.is_cancelled() {
            return Err(exchange_error(self.life.status()));
        }
        match self.acknowledgements.try_send(()) {
            // The exchange already ended: its driver returned and dropped the receiver,
            // possibly a moment before recording why. The read path, not this credit,
            // reports the outcome (as for upload_batch), so the cause is never replaced
            // by a closed-channel error.
            Ok(()) | Err(mpsc::error::TrySendError::Closed(())) => Ok(()),
            Err(error) => Err(exec_datafusion_err!(
                "media acknowledgement failed: {error}"
            )),
        }
    }
}

impl MediaClient {
    pub(crate) fn start(
        config: RemoteConfig,
        lease: HeldLease,
        source: MediaSource,
        command: String,
        schema: SchemaRef,
        parent: CancellationToken,
    ) -> Result<Self> {
        let options = Options::parse(&command, source.size())?;
        let touched = source.touched.clone();
        let life = Arc::new(ExchangeLifetime::new(parent));
        // Two additional slots cover a paired metadata event and a terminal
        // receipt without consuming a batch credit. Metadata remains bounded.
        let (send, events) = mpsc::channel(options.credits + 2);
        let (acknowledgements, acks) = mpsc::channel(options.credits);
        let worker_life = life.clone();
        let retired = CancellationToken::new();
        let retirement = retired.clone().drop_guard();
        let task = crate::execution_boundary::scope_current(async move {
            let _retirement = retirement;
            let result = exchange(
                config,
                lease,
                source,
                command,
                schema,
                options,
                send,
                acks,
                &worker_life,
            )
            .await;
            if let Err(error) = &result {
                worker_life.fail(error.clone());
            }
            result
        });
        let driver = tokio::spawn(task);
        let retirement =
            crate::query_cancel::current().map(|query| query.register_task(&driver, retired));
        Ok(Self {
            touched,
            events,
            credits: MediaCredits {
                acknowledgements,
                life: life.clone(),
            },
            life,
            driver: Some(driver),
            _retirement: retirement,
        })
    }

    pub(crate) async fn next(&mut self) -> Result<Option<MediaEvent>> {
        let event = tokio::select! { biased;
            _ = self.life.stop.cancelled() => return Err(exchange_error(self.life.status())),
            event = self.events.recv() => event,
        };
        if event.is_none() {
            if let Some(driver) = self.driver.take() {
                driver
                    .await
                    .map_err(|error| exec_datafusion_err!("media driver failed: {error}"))?
                    .map_err(exchange_error)?;
            }
        }
        Ok(event)
    }

    pub(crate) fn credits(&self) -> MediaCredits {
        self.credits.clone()
    }

    pub(crate) fn source_activity(&self) -> Arc<AtomicBool> {
        self.touched.clone()
    }

    pub(crate) async fn close(&mut self) {
        self.life.stop.cancel();
        if let Some(driver) = self.driver.take() {
            driver.abort();
            let _ = driver.await;
        }
    }
}

impl Drop for MediaClient {
    fn drop(&mut self) {
        self.life.stop.cancel();
        if let Some(driver) = self.driver.take() {
            driver.abort();
        }
    }
}

struct Options {
    credits: usize,
    limit: Option<u64>,
    source_receipt: bool,
    transcript_events: bool,
    /// The request offered range pulls; otherwise `range` directives are errors.
    source_ranges: bool,
}

impl Options {
    fn parse(command: &str, size: u64) -> Result<Self> {
        let value: Value = serde_json::from_str(command)
            .map_err(|error| exec_datafusion_err!("invalid media command: {error}"))?;
        let credits = value["result_credits"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| exec_datafusion_err!("invalid media result credits"))?;
        MediaProtocol::new(size, credits).map_err(|error| exec_datafusion_err!("{error}"))?;
        if value["fn"] != "media" || value["size"].as_u64() != Some(size) {
            return Err(exec_datafusion_err!(
                "media command does not match its source"
            ));
        }
        let limit = if value["limit"].is_null() {
            None
        } else {
            Some(
                value["limit"]
                    .as_u64()
                    .ok_or_else(|| exec_datafusion_err!("invalid media row limit"))?,
            )
        };
        Ok(Self {
            credits,
            limit,
            source_receipt: value["source_results"].as_u64() == Some(1),
            transcript_events: value["transcript_stream"].as_u64() == Some(1),
            source_ranges: value[super::SOURCE_RANGES].as_u64() == Some(1),
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn exchange(
    config: RemoteConfig,
    lease: HeldLease,
    source: MediaSource,
    command: String,
    schema: SchemaRef,
    options: Options,
    events: mpsc::Sender<MediaEvent>,
    acks: mpsc::Receiver<()>,
    life: &ExchangeLifetime,
) -> std::result::Result<(), Status> {
    // The opening schema, W acknowledgements and a bounded run of source frames;
    // Flight/HTTP-2 flow control bounds what is actually in flight.
    let (upload, receiver) = mpsc::channel(options.credits + 2 + PUSH_BUFFER);
    let mut opening: FlightData =
        SchemaAsIpc::new(&input_schema(), &IpcWriteOptions::default()).into();
    opening.flight_descriptor = Some(FlightDescriptor::new_cmd(command.into_bytes()));
    upload.try_send(opening).map_err(invalid)?;
    let input = futures::stream::unfold(receiver, |mut receiver| async {
        receiver.recv().await.map(|frame| (frame, receiver))
    });
    // No grpc-timeout: the exchange has no total bound for a server to enforce. Opening it (the
    // route's connection and the server's response headers) is bounded like any other silence.
    let response = tokio::select! { biased;
        _ = life.stop.cancelled() => return Err(life.status()),
        response = tokio::time::timeout(MEDIA_IDLE, async {
            let route = config.media_route(&lease).await.map_err(invalid)?;
            let mut client = config.flight_client(route.channel.clone()).map_err(invalid)?;
            let mut request = tonic::Request::new(input);
            *request.metadata_mut() = route.metadata.clone();
            let response = client.inner_mut().do_exchange(request).await?;
            Ok::<_, Status>((response.into_inner(), route))
        }) => response.map_err(|_| idle_error())??,
    };
    // The route's claim keeps a leased data endpoint alive for this exchange.
    let (response, _route) = response;
    drive(
        source,
        schema,
        options,
        response.boxed(),
        upload,
        events,
        acks,
        life,
    )
    .await
}

/// The query error for an exchange that ended with `status`: a status the server sent on the
/// wire stays a structured refusal; the client's own statuses (made here or by the transport)
/// are execution errors (see [`remote_status_error`]).
fn exchange_error(status: Status) -> datafusion::error::DataFusionError {
    remote_status_error("media exchange", &status)
}

fn invalid(error: impl std::fmt::Display) -> Status {
    Status::invalid_argument(error.to_string())
}

fn upload_batch(
    upload: &mpsc::Sender<FlightData>,
    batch: RecordBatch,
) -> std::result::Result<(), Status> {
    // Encoding errors fail this driver directly, never masquerade as upload EOF.
    // The fixed input schema has no dictionaries: exactly one encoded frame.
    let mut frames = encode_batch(batch)?;
    let frame = frames
        .next()
        .ok_or_else(|| invalid("missing media upload frame"))?;
    if frames.next().is_some() {
        return Err(invalid("unexpected media upload dictionary"));
    }
    match upload.try_send(frame) {
        // The server stopped reading input (its RPC finished or failed); the
        // response stream, not this send, reports the outcome.
        Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => Ok(()),
        Err(error) => Err(invalid(error)),
    }
}

/// Frames a push reader may run ahead of the send path. Together with the
/// cursor's own read-ahead this overlaps source latency with transport.
const PUSH_BUFFER: usize = 16;

/// Source frames allowed to wait in the upload queue. Result acknowledgements
/// share the upload stream, so a deep data queue delays every acknowledgement
/// and stalls the server's result credits when upload is the bottleneck. Two
/// frames keep the transport fed; the push reader buffers the rest.
const DATA_LEAD: usize = 2;

fn queued(upload: &mpsc::Sender<FlightData>) -> usize {
    upload.max_capacity() - upload.capacity()
}

type PushFrames = mpsc::Receiver<(u64, usize, RecordBatch)>;

/// After this long without upload, acknowledgement or response progress while
/// the source still has bytes to push, report what the push is waiting on.
#[cfg(not(test))]
const STALL_REPORT: Duration = Duration::from_secs(15);
/// A push that makes no progress this long, blocked on its source read or on
/// the network, fails the exchange with that diagnosis instead of waiting for
/// the idle deadline. Consumer backpressure and waits for server permission
/// are reported but not failed: they can be legitimately long.
#[cfg(not(test))]
const STALL_FAIL: Duration = Duration::from_secs(120);
#[cfg(not(test))]
const STALL_CHECK: Duration = Duration::from_secs(5);
#[cfg(test)]
const STALL_REPORT: Duration = Duration::from_millis(500);
#[cfg(test)]
const STALL_FAIL: Duration = Duration::from_secs(2);
#[cfg(test)]
const STALL_CHECK: Duration = Duration::from_millis(100);

/// Where the current push's source reader is, for stall diagnosis.
#[derive(Default)]
struct PushProbe {
    /// Milliseconds since `origin` when the current source read began; 0 when idle.
    reading_since_ms: AtomicU64,
    /// End of the last frame the reader produced.
    offset: AtomicU64,
    origin: std::sync::OnceLock<Instant>,
}

impl PushProbe {
    fn now_ms(&self) -> u64 {
        let origin = self.origin.get_or_init(Instant::now);
        origin.elapsed().as_millis().max(1) as u64
    }

    /// How long the current source read has been blocked, if one is.
    fn blocked(&self) -> Option<Duration> {
        let since = self.reading_since_ms.load(Ordering::Acquire);
        (since != 0).then(|| Duration::from_millis(self.now_ms().saturating_sub(since)))
    }
}

/// Start one sequential push of `[offset, end)`. The blocking reader stops at
/// `end`, when `stop` is cancelled, or when its frames are no longer wanted.
fn start_push(
    source: &MediaSource,
    offset: u64,
    end: u64,
    stop: CancellationToken,
    probe: Arc<PushProbe>,
) -> (PushFrames, BoxFuture<'static, Result<()>>) {
    let (frames, receiver) = mpsc::channel(PUSH_BUFFER);
    let source = source.clone();
    let activity = source.activity.clone();
    let task = crate::execution_boundary::run_registered(
        move || push_source(source, offset, end, stop, frames, &probe),
        activity,
    );
    (receiver, Box::pin(task))
}

/// Where a push of the current stream may stop reading: its end once another
/// range is queued behind it (only the last issued range can still grow).
fn push_end(protocol: &MediaProtocol, size: u64) -> u64 {
    match protocol.stream() {
        Some(stream) if protocol.queued() > 0 => stream.until,
        _ => size,
    }
}

#[allow(clippy::too_many_arguments)]
async fn drive(
    source: MediaSource,
    schema: SchemaRef,
    options: Options,
    mut response: BoxStream<'static, std::result::Result<FlightData, Status>>,
    upload: mpsc::Sender<FlightData>,
    events: mpsc::Sender<MediaEvent>,
    mut acks: mpsc::Receiver<()>,
    life: &ExchangeLifetime,
) -> std::result::Result<(), Status> {
    let read_stop = life.stop.child_token();
    let _read_guard = read_stop.clone().drop_guard();
    let mut protocol = MediaProtocol::new(source.size(), options.credits).map_err(invalid)?;
    // The current push: its frames, its reader task, and the guard retiring it.
    let mut frames: Option<PushFrames> = None;
    let mut push_task: Option<BoxFuture<'static, Result<()>>> = None;
    let mut _push_stop: Option<tokio_util::sync::DropGuard> = None;
    let mut pending: Option<(u64, usize, RecordBatch)> = None;
    let mut had_schema = false;
    let mut source_complete = false;
    let mut received = 0_u64;
    // One probe per push: a retired reader must not reset the current one's state.
    let mut probe = Arc::new(PushProbe::default());
    let mut progress = Instant::now();
    let mut reported = Instant::now();
    let mut watchdog = tokio::time::interval(STALL_CHECK);
    watchdog.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // The idle deadline ([`MEDIA_IDLE`]): reset by every response message and upload, and held
    // while this query's consumer holds any result (untaken events, or any unacknowledged
    // result credit). A server that has sent its last result waits for every acknowledgement
    // before it ends the stream (its drain), and the wire does not say when that wait began: with
    // credits to spare it may be draining or may still be working. Holding the clock for any
    // outstanding credit never fails a healthy exchange; a server that stalls while results are
    // held still fails once they are acknowledged and it stays silent for the bound.
    let idle = tokio::time::sleep(MEDIA_IDLE);
    tokio::pin!(idle);
    let mut held_back = false;
    loop {
        if upload.is_closed() && (frames.is_some() || push_task.is_some() || pending.is_some()) {
            // Input is no longer wanted: retire the push and let the response
            // stream deliver the result or the server's status.
            pending = None;
            frames = None;
            push_task = None;
            _push_stop = None;
        } else if let Some(next) = protocol.advance() {
            // The current range is fully sent: retire its push (frames read
            // past its end are unwanted) and stream the next queued range.
            pending = None;
            let stop = read_stop.child_token();
            probe = Arc::new(PushProbe::default());
            let end = push_end(&protocol, source.size());
            let (next, task) = start_push(&source, next.offset, end, stop.clone(), probe.clone());
            frames = Some(next);
            push_task = Some(task);
            _push_stop = Some(stop.drop_guard());
        }
        if let Some((offset, length, batch)) = pending.take() {
            let room = upload.capacity() > 0 && queued(&upload) < DATA_LEAD;
            match protocol.sendable(offset, length).map_err(invalid)? {
                Send::Stale => continue,
                Send::Now if room => {
                    protocol.sent(length).map_err(invalid)?;
                    upload_batch(&upload, batch)?;
                    progress = Instant::now();
                    idle.as_mut()
                        .reset(tokio::time::Instant::now() + MEDIA_IDLE);
                    continue;
                }
                Send::Wait if room && protocol.cut(offset, length).is_some() => {
                    // The frame straddles the end of the issued range: send
                    // the prefix it covers and keep the rest for a grant.
                    let prefix = protocol.cut(offset, length).expect("checked above");
                    let (head, rest) = split_batch(&batch, offset, prefix)?;
                    protocol.sent(prefix).map_err(invalid)?;
                    upload_batch(&upload, head)?;
                    pending = Some((offset + prefix as u64, length - prefix, rest));
                    progress = Instant::now();
                    idle.as_mut()
                        .reset(tokio::time::Instant::now() + MEDIA_IDLE);
                    continue;
                }
                Send::Now | Send::Wait => pending = Some((offset, length, batch)),
            }
        }
        // Restart the clock while held back and on release: only time spent waiting on the
        // server counts.
        let holding = events.capacity() < 2 || !protocol.drained();
        if holding || held_back {
            idle.as_mut()
                .reset(tokio::time::Instant::now() + MEDIA_IDLE);
        }
        held_back = holding;
        tokio::select! { biased;
            _ = life.stop.cancelled() => return Err(life.status()),
            _ = events.closed() => return Err(Status::cancelled("media consumer closed")),
            _ = watchdog.tick(), if frames.is_some() || pending.is_some() || push_task.is_some() => {
                let idle = progress.elapsed();
                if idle >= STALL_REPORT && reported.elapsed() >= STALL_REPORT {
                    reported = Instant::now();
                    let stream = protocol.stream();
                    let (position, allowed) = stream.map_or((0, 0), |s| (s.offset, s.until));
                    let (state, fatal) = if events.capacity() < 2 {
                        ("the query consumer is not reading results".to_string(), false)
                    } else if let Some(blocked) = probe.blocked() {
                        (format!("the source read has been blocked for {}s", blocked.as_secs()), true)
                    } else if let Some((offset, length, _)) = &pending {
                        match protocol.sendable(*offset, *length).map_err(invalid)? {
                            Send::Wait => ("waiting for server permission to send more".to_string(), false),
                            _ => (format!("the network is not accepting data ({} frames queued)", queued(&upload)), true),
                        }
                    } else {
                        ("waiting for the source reader".to_string(), true)
                    };
                    eprintln!(
                        "chowder: media upload idle {}s: {state} (sent to {position}, allowed to {allowed}, read to {}, size {})",
                        idle.as_secs(),
                        probe.offset.load(Ordering::Acquire),
                        source.size(),
                    );
                    if fatal && idle >= STALL_FAIL {
                        return Err(Status::unavailable(format!(
                            "media upload stalled for {}s: {state} (sent to {position} of {} bytes)",
                            idle.as_secs(),
                            source.size(),
                        )));
                    }
                }
            },
            result = async { match push_task.as_mut() { Some(task) => task.await, None => futures::future::pending().await } }, if push_task.is_some() => {
                push_task = None;
                result.map_err(invalid)?;
            },
            frame = async { match frames.as_mut() { Some(frames) => frames.recv().await, None => futures::future::pending().await } }, if frames.is_some() && pending.is_none() => {
                match frame {
                    Some(frame) => pending = Some(frame),
                    // The reader finished (EOF) or retired; its task reports why.
                    None => frames = None,
                }
            },
            // A closed upload wakes these too; the loop head then retires the push.
            room = upload.reserve(), if upload.capacity() == 0 && !upload.is_closed() => drop(room),
            // Wake when the queued data lead drains, without polling.
            room = upload.reserve_many((upload.max_capacity() + 1).saturating_sub(DATA_LEAD).max(1)), if pending.is_some() && queued(&upload) >= DATA_LEAD && !upload.is_closed() => drop(room),
            ack = acks.recv(), if upload.capacity() > 0 || upload.is_closed() => {
                ack.ok_or_else(|| Status::cancelled("media acknowledgements closed"))?;
                progress = Instant::now();
                idle.as_mut().reset(tokio::time::Instant::now() + MEDIA_IDLE);
                protocol.receive(-1, b"").map_err(invalid)?;
                upload_batch(&upload, RecordBatch::try_new(Arc::new(input_schema()), vec![
                    Arc::new(Int64Array::from(vec![-1])), Arc::new(LargeBinaryArray::from(vec![&b""[..]])),
                ]).map_err(invalid)?)?;
            },
            room = events.reserve_many(2), if events.capacity() < 2 => {
                // Demand-driven wakeup, not polling or an extra prefetch worker.
                drop(room.map_err(|_| Status::cancelled("media consumer closed"))?);
            },
            frame = response.next(), if events.capacity() >= 2 => {
                progress = Instant::now();
                idle.as_mut().reset(tokio::time::Instant::now() + MEDIA_IDLE);
                let Some(frame) = frame.transpose()? else {
                    // Clean transport completion does not certify a complete
                    // source. Only the semantic receipt authorizes cache
                    // publication; its absence must not change query success.
                    if !had_schema {
                        return Err(invalid("incomplete media response"));
                    }
                    protocol.finish().map_err(invalid)?;
                    return Ok(());
                };
                let batch = if frame.data_header.is_empty() {
                    if !frame.data_body.is_empty() || frame.app_metadata.is_empty() {
                        return Err(invalid("invalid media metadata frame"));
                    }
                    None
                } else {
                    let message = arrow::ipc::root_as_message(&frame.data_header).map_err(invalid)?;
                    match message.header_type() {
                        MessageHeader::Schema if !had_schema => {
                            if Schema::try_from(&frame).map_err(invalid)? != *schema {
                                return Err(invalid("invalid media result schema"));
                            }
                            had_schema = true;
                            None
                        },
                        MessageHeader::RecordBatch if had_schema => Some(
                            arrow_flight::utils::flight_data_to_arrow_batch(&frame, schema.clone(), &Default::default()).map_err(invalid)?
                        ),
                        _ => return Err(invalid("invalid media IPC message")),
                    }
                };
                if !frame.app_metadata.is_empty() {
                    let bound = if options.transcript_events { 1024 * 1024 } else { 1024 };
                    if frame.app_metadata.len() > bound { return Err(invalid("media metadata exceeds limit")); }
                    let value: Value = serde_json::from_slice(&frame.app_metadata).map_err(invalid)?;
                    let until = || value["until"].as_u64().ok_or_else(|| invalid("invalid media stream limit"));
                    match value["type"].as_str() {
                        Some("stream") => {
                            let offset = value["offset"].as_u64().ok_or_else(|| invalid("invalid media offset"))?;
                            protocol.direct(offset, until()?).map_err(invalid)?;
                            source.touched.store(true, Ordering::Release);
                            // Retire the previous push; its buffered frames are stale.
                            pending = None;
                            let stop = read_stop.child_token();
                            probe = Arc::new(PushProbe::default());
                            let (next, task) = start_push(&source, offset, source.size(), stop.clone(), probe.clone());
                            frames = Some(next);
                            push_task = Some(task);
                            _push_stop = Some(stop.drop_guard());
                        },
                        Some("grant") => {
                            protocol.grant(until()?).map_err(invalid)?;
                        },
                        Some("range") => {
                            if !options.source_ranges { return Err(invalid("unsolicited media range directive")); }
                            let offset = value["offset"].as_u64().ok_or_else(|| invalid("invalid media offset"))?;
                            protocol.append(offset, until()?).map_err(invalid)?;
                        },
                        Some(kind @ ("transcription" | "media_info" | "transcript_window" | "transcript_complete" | "transcript_unavailable" | "media_complete")) => {
                            if kind != "transcription" && !options.transcript_events { return Err(invalid("unsolicited media transcript event")); }
                            if kind == "media_complete" {
                                if !options.source_receipt || source_complete { return Err(invalid("unsolicited or duplicate media completion")); }
                                source_complete = true;
                            }
                            events.try_send(MediaEvent::Metadata(frame.app_metadata)).map_err(invalid)?;
                        },
                        _ => return Err(invalid("unknown media control message")),
                    }
                }
                if let Some(batch) = batch {
                    if source_complete { return Err(invalid("media result arrived after source completion")); }
                    received = received.checked_add(batch.num_rows() as u64).ok_or_else(|| invalid("media row count overflow"))?;
                    if options.limit.is_some_and(|limit| received > limit) { return Err(invalid("media server exceeded requested row limit")); }
                    protocol.publish().map_err(invalid)?;
                    events.try_send(MediaEvent::Batch(batch)).map_err(invalid)?;
                }
            },
            _ = &mut idle, if !holding => return Err(idle_error()),
        }
    }
}

/// Split a one-frame upload batch at `at` bytes into two frames.
fn split_batch(
    batch: &RecordBatch,
    offset: u64,
    at: usize,
) -> std::result::Result<(RecordBatch, RecordBatch), Status> {
    let values = batch
        .column(1)
        .as_any()
        .downcast_ref::<LargeBinaryArray>()
        .ok_or_else(|| invalid("invalid media upload frame"))?;
    let (head, rest) = values.value(0).split_at(at);
    let frame = |offset: u64, data: &[u8]| {
        let offset = i64::try_from(offset).map_err(invalid)?;
        RecordBatch::try_new(
            Arc::new(input_schema()),
            vec![
                Arc::new(Int64Array::from(vec![offset])),
                Arc::new(LargeBinaryArray::from(vec![data])),
            ],
        )
        .map_err(invalid)
    };
    Ok((frame(offset, head)?, frame(offset + at as u64, rest)?))
}

/// Stream the pinned source sequentially from `start` as wire-sized frames,
/// on the existing blocking-work boundary. Neither source reads nor binary
/// Arrow construction acquire the GIL. Bytes feed the existing digest in
/// order, so a complete push leaves nothing for a later verification pass.
/// Cancellation (a redirect or exchange end) is a clean stop, not an error.
fn push_source(
    source: MediaSource,
    start: u64,
    end: u64,
    stop: CancellationToken,
    frames: mpsc::Sender<(u64, usize, RecordBatch)>,
    probe: &PushProbe,
) -> Result<()> {
    let size = source.size();
    let stopped = |error: std::io::Error| {
        if stop.is_cancelled() {
            Ok(())
        } else {
            Err(exec_datafusion_err!("media source read failed: {error}"))
        }
    };
    if start >= size || end <= start || end > size {
        return Err(exec_datafusion_err!("invalid media stream start"));
    }
    if let Err(error) = source.source.validate() {
        return stopped(error);
    }
    let mut reader =
        match BufferedSourceReader::new(source.source.clone(), source.readahead, stop.clone()) {
            Ok(reader) => reader,
            Err(error) => return stopped(error),
        };
    if let Err(error) = reader.seek(SeekFrom::Start(start)) {
        return stopped(error);
    }
    let mut offset = start;
    while offset < end {
        if stop.is_cancelled() {
            return Ok(());
        }
        let length = (end - offset).min(READ_SIZE as u64) as usize;
        let mut bytes = vec![0; length];
        let mut filled = 0;
        // std::Read::read_exact retries Interrupted; here that means
        // cancellation and must stop, not spin forever.
        while filled < length {
            probe
                .reading_since_ms
                .store(probe.now_ms(), Ordering::Release);
            let read = reader.read(&mut bytes[filled..]);
            probe.reading_since_ms.store(0, Ordering::Release);
            match read {
                Ok(0) => {
                    return Err(exec_datafusion_err!(
                        "media source returned a short pinned range"
                    ))
                }
                Ok(count) => filled += count,
                Err(error) => return stopped(error),
            }
        }
        probe
            .offset
            .store(offset + length as u64, Ordering::Release);
        if let Some(digest) = &source.digest {
            digest
                .observe(offset, &bytes)
                .map_err(|error| exec_datafusion_err!("media source digest failed: {error}"))?;
        }
        let wire_offset = i64::try_from(offset)
            .map_err(|_| exec_datafusion_err!("media offset exceeds wire representation"))?;
        // Transfer the native allocation into Arrow rather than constructing
        // Python bytes or copying through a binary-array builder.
        let data = LargeBinaryArray::new(
            OffsetBuffer::new(vec![0_i64, length as i64].into()),
            Buffer::from_vec(bytes),
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::new(input_schema()),
            vec![
                Arc::new(Int64Array::from(vec![wire_offset])),
                Arc::new(data),
            ],
        )?;
        if frames.blocking_send((offset, length, batch)).is_err() {
            return Ok(()); // Retired: a redirect or the exchange ended.
        }
        offset += length as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source_io::ObjectSource;
    use object_store::{memory::InMemory, path::Path, ObjectStoreExt};
    use std::sync::Mutex;
    use std::time::Duration;

    fn schema_frame(schema: &Schema) -> FlightData {
        SchemaAsIpc::new(schema, &IpcWriteOptions::default()).into()
    }

    fn metadata(value: Value) -> FlightData {
        FlightData {
            app_metadata: serde_json::to_vec(&value).unwrap().into(),
            ..Default::default()
        }
    }

    fn options() -> Options {
        Options {
            credits: 1,
            limit: None,
            source_receipt: true,
            transcript_events: true,
            source_ranges: true,
        }
    }

    fn uploaded(frame: FlightData) -> (i64, Vec<u8>) {
        let batch = arrow_flight::utils::flight_data_to_arrow_batch(
            &frame,
            Arc::new(input_schema()),
            &Default::default(),
        )
        .unwrap();
        frame_parts(&batch)
    }

    fn frame_parts(batch: &RecordBatch) -> (i64, Vec<u8>) {
        (
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            batch
                .column(1)
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .unwrap()
                .value(0)
                .to_vec(),
        )
    }

    /// Run one push to completion on a blocking thread and collect its frames.
    async fn push(
        source: MediaSource,
        start: u64,
        stop: CancellationToken,
    ) -> (Result<()>, Vec<(i64, Vec<u8>)>) {
        let (frames, mut receiver) = mpsc::channel(1024);
        let size = source.size();
        let result = tokio::task::spawn_blocking(move || {
            push_source(source, start, size, stop, frames, &PushProbe::default())
        })
        .await
        .unwrap();
        let mut output = Vec::new();
        while let Ok((offset, length, batch)) = receiver.try_recv() {
            let parts = frame_parts(&batch);
            assert_eq!((parts.0 as u64, parts.1.len()), (offset, length));
            output.push(parts);
        }
        (result, output)
    }

    #[tokio::test]
    async fn native_client_and_server_exchange_push_credits_and_receipt() {
        let schema = Arc::new(Schema::new(vec![arrow::datatypes::Field::new(
            "value",
            arrow::datatypes::DataType::Int64,
            false,
        )]));
        let expected =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![7]))])
                .unwrap();
        let (upload, incoming) = mpsc::channel(3);
        upload.try_send(schema_frame(&input_schema())).unwrap();
        let input = futures::stream::unfold(incoming, |mut incoming| async {
            incoming.recv().await.map(|frame| (Ok(frame), incoming))
        });
        let (server, driver) = super::super::media_exchange::MediaExchange::new(
            10,
            1,
            schema.clone(),
            CancellationToken::new(),
        )
        .unwrap();
        let response = driver.into_stream(input);
        let (events, mut output) = mpsc::channel(3);
        let (ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let backend = async {
            assert_eq!(&server.read_at(0, 4).await.unwrap()[..], b"0123");
            assert_eq!(&server.read_at(4, 6).await.unwrap()[..], b"456789");
            server
                .write_metadata(
                    serde_json::to_vec(&serde_json::json!({"type":"media_info"}))
                        .unwrap()
                        .into(),
                )
                .await
                .unwrap();
            server.write_batch(expected.clone()).await.unwrap();
            server.finish().await.unwrap();
            server
                .write_metadata(
                    serde_json::to_vec(&serde_json::json!({"type":"media_complete"}))
                        .unwrap()
                        .into(),
                )
                .await
                .unwrap();
            server.complete().await.unwrap();
        };
        let consumer = async {
            let mut batches = Vec::new();
            let mut controls = Vec::new();
            while let Some(event) = output.recv().await {
                match event {
                    MediaEvent::Batch(batch) => {
                        batches.push(batch);
                        ack.send(()).await.unwrap();
                    }
                    MediaEvent::Metadata(bytes) => {
                        controls.push(serde_json::from_slice::<Value>(&bytes).unwrap())
                    }
                }
            }
            assert_eq!(batches, vec![expected.clone()]);
            assert_eq!(
                controls
                    .iter()
                    .map(|v| v["type"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                vec!["media_info", "media_complete"]
            );
        };
        let source = source().await;
        let digest = Arc::new(SourceDigest::new(source.size()));
        let mut source = source;
        source.digest = Some(digest.clone());
        let client = drive(
            source,
            schema,
            options(),
            response,
            upload,
            events,
            acks,
            &life,
        );
        let (_, result, _) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(backend, client, consumer)
        })
        .await
        .unwrap();
        result.unwrap();
        // The push fed the whole source to the digest in order: no second pass.
        assert_eq!(digest.covered().unwrap(), 10);
        assert!(server.statistics().repositions == 0);
    }

    #[tokio::test]
    async fn streamed_window_crosses_a_single_frame_upload_queue() {
        let size = super::super::media_protocol::READAHEAD;
        let bytes: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let store = Arc::new(InMemory::new());
        let path = Path::from("window");
        store.put(&path, bytes.clone().into()).await.unwrap();
        let meta = store.head(&path).await.unwrap();
        let source =
            MediaSource::new(ByteSource::Object(ObjectSource::new(store, meta)), None).unwrap();
        let schema = Arc::new(Schema::empty());
        let (upload, incoming) = mpsc::channel(1);
        upload.try_send(schema_frame(&input_schema())).unwrap();
        let input = futures::stream::unfold(incoming, |mut incoming| async {
            let frame = incoming.recv().await?;
            tokio::time::sleep(Duration::from_millis(1)).await;
            Some((Ok(frame), incoming))
        });
        let (server, driver) = super::super::media_exchange::MediaExchange::new(
            size as u64,
            1,
            schema.clone(),
            CancellationToken::new(),
        )
        .unwrap();
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let backend = async {
            let mut received = Vec::new();
            while received.len() < size {
                let offset = received.len();
                received.extend_from_slice(
                    &server.read_at(offset as u64, size - offset).await.unwrap(),
                );
            }
            assert_eq!(received, bytes);
            server.finish().await.unwrap();
            server.complete().await.unwrap();
        };
        let client = drive(
            source,
            schema,
            options(),
            driver.into_stream(input),
            upload,
            events,
            acks,
            &life,
        );
        let (_, result) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(backend, client)
        })
        .await
        .unwrap();
        result.unwrap();
        let stats = server.statistics();
        assert_eq!(stats.repositions, 0);
        assert_eq!(stats.stale_bytes, 0);
    }

    #[tokio::test]
    async fn advised_ranges_stream_only_what_reads_need() {
        const MIB: u64 = 1024 * 1024;
        let size = 24 * MIB as usize;
        let bytes: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let store = Arc::new(InMemory::new());
        let path = Path::from("sparse");
        store.put(&path, bytes.clone().into()).await.unwrap();
        let meta = store.head(&path).await.unwrap();
        let source =
            MediaSource::new(ByteSource::Object(ObjectSource::new(store, meta)), None).unwrap();
        let schema = Arc::new(Schema::empty());
        let (upload, incoming) = mpsc::channel(4);
        upload.try_send(schema_frame(&input_schema())).unwrap();
        let input = futures::stream::unfold(incoming, |mut incoming| async {
            let frame = incoming.recv().await?;
            // A slow link: a sequential push would fall far behind the reads.
            tokio::time::sleep(Duration::from_millis(1)).await;
            Some((Ok(frame), incoming))
        });
        let (server, driver) = super::super::media_exchange::MediaExchange::new(
            size as u64,
            1,
            schema.clone(),
            CancellationToken::new(),
        )
        .unwrap();
        server.accept_ranges();
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        // Unaligned spans: ranges end exactly where advised, not on frames.
        let spans = [
            (5 * MIB + 3, 6 * MIB + 100),
            (9 * MIB, 9 * MIB + 7),
            (12 * MIB + 1, 13 * MIB),
            (20 * MIB - 1, 24 * MIB),
        ];
        let backend = async {
            let read = |offset: u64, length: u64| {
                let server = server.clone();
                async move {
                    let mut received = Vec::new();
                    while (received.len() as u64) < length {
                        let at = offset + received.len() as u64;
                        let wanted = (length - received.len() as u64) as usize;
                        received.extend_from_slice(&server.read_at(at, wanted).await.unwrap());
                    }
                    received
                }
            };
            assert_eq!(read(0, 1024).await, bytes[..1024]);
            server.advise(Some(&spans));
            for (start, end) in spans {
                let got = read(start, end - start).await;
                assert_eq!(got, bytes[start as usize..end as usize]);
            }
            server.finish().await.unwrap();
            server.complete().await.unwrap();
        };
        let client = drive(
            source,
            schema,
            options(),
            driver.into_stream(input),
            upload,
            events,
            acks,
            &life,
        );
        let (_, result) = tokio::time::timeout(Duration::from_secs(20), async {
            tokio::join!(backend, client)
        })
        .await
        .unwrap();
        result.unwrap();
        let stats = server.statistics();
        assert_eq!(stats.repositions, 0);
        let advised: u64 = spans.iter().map(|(start, end)| end - start).sum();
        // Before advice the push may run no further than the header reach past
        // the bytes read; after it, only the advised spans cross. Both are
        // grants the client cannot exceed, however fast either side runs.
        assert!(
            stats.input_bytes <= advised + 4 * MIB + 1024,
            "{} bytes for {advised} advised",
            stats.input_bytes
        );
    }

    #[tokio::test]
    async fn directives_start_release_and_redirect_the_push() {
        let schema = Arc::new(input_schema());
        let (script, response) = mpsc::channel(8);
        script.send(Ok(schema_frame(&schema))).await.unwrap();
        script
            .send(Ok(metadata(
                serde_json::json!({"type":"stream","offset":0,"until":4}),
            )))
            .await
            .unwrap();
        let response = futures::stream::unfold(response, |mut response| async {
            response.recv().await.map(|frame| (frame, response))
        })
        .boxed();
        let (upload, mut sent) = mpsc::channel(8);
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let source = source().await;
        let client = tokio::spawn(async move {
            let life = ExchangeLifetime::new(CancellationToken::new());
            drive(
                source,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life,
            )
            .await
        });
        // The whole 10-byte source is one frame; a 4-byte grant sends only
        // the bytes it covers and holds the rest back.
        let frame = tokio::time::timeout(Duration::from_secs(1), sent.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(uploaded(frame), (0, b"0123".to_vec()));
        assert!(
            tokio::time::timeout(Duration::from_millis(100), sent.recv())
                .await
                .is_err()
        );
        script
            .send(Ok(metadata(serde_json::json!({"type":"grant","until":10}))))
            .await
            .unwrap();
        let frame = tokio::time::timeout(Duration::from_secs(1), sent.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(uploaded(frame), (4, b"456789".to_vec()));
        // A queued range follows once the stream is sent.
        script
            .send(Ok(metadata(
                serde_json::json!({"type":"stream","offset":1,"until":3}),
            )))
            .await
            .unwrap();
        script
            .send(Ok(metadata(
                serde_json::json!({"type":"range","offset":5,"until":7}),
            )))
            .await
            .unwrap();
        for expected in [(1, b"12".to_vec()), (5, b"56".to_vec())] {
            let frame = tokio::time::timeout(Duration::from_secs(1), sent.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(uploaded(frame), expected);
        }
        script
            .send(Ok(metadata(
                serde_json::json!({"type":"stream","offset":6,"until":10}),
            )))
            .await
            .unwrap();
        let frame = tokio::time::timeout(Duration::from_secs(1), sent.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(uploaded(frame), (6, b"6789".to_vec()));
        drop(script);
        tokio::time::timeout(Duration::from_secs(1), client)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn invalid_directives_fail_the_exchange() {
        for directive in [
            serde_json::json!({"type":"stream","offset":10,"until":10}),
            serde_json::json!({"type":"stream","offset":0,"until":11}),
            serde_json::json!({"type":"stream","offset":0}),
            serde_json::json!({"type":"grant","until":5}),
            serde_json::json!({"type":"range","offset":0,"length":1}),
        ] {
            let schema = Arc::new(input_schema());
            let response =
                futures::stream::iter([Ok(schema_frame(&schema)), Ok(metadata(directive))])
                    .chain(futures::stream::pending())
                    .boxed();
            let (upload, _sent) = mpsc::channel(8);
            let (events, _output) = mpsc::channel(3);
            let (_ack, acks) = mpsc::channel(1);
            let life = ExchangeLifetime::new(CancellationToken::new());
            let result = tokio::time::timeout(
                Duration::from_secs(1),
                drive(
                    source().await,
                    schema,
                    options(),
                    response,
                    upload,
                    events,
                    acks,
                    &life,
                ),
            )
            .await
            .unwrap();
            assert_eq!(result.unwrap_err().code(), tonic::Code::InvalidArgument);
        }
    }

    #[tokio::test]
    async fn a_range_directive_needs_a_request_that_offered_ranges() {
        let schema = Arc::new(input_schema());
        let directives = [
            serde_json::json!({"type":"stream","offset":0,"until":4}),
            serde_json::json!({"type":"range","offset":6,"until":8}),
        ];
        let response = futures::stream::iter(
            std::iter::once(Ok(schema_frame(&schema))).chain(
                directives
                    .into_iter()
                    .map(|directive| Ok(metadata(directive))),
            ),
        )
        .chain(futures::stream::pending())
        .boxed();
        let (upload, _sent) = mpsc::channel(8);
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let result = tokio::time::timeout(
            Duration::from_secs(1),
            drive(
                source().await,
                schema,
                Options {
                    source_ranges: false,
                    ..options()
                },
                response,
                upload,
                events,
                acks,
                &life,
            ),
        )
        .await
        .unwrap();
        let error = result.unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(
            error.message().contains("unsolicited media range"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn failed_trailers_interrupt_an_actually_stalled_native_source_read() {
        let entered = CancellationToken::new();
        let retired = CancellationToken::new();
        let source_entered = entered.clone();
        let source_retired = retired.clone();
        let source = crate::source_io::python::ByteSourceHandle::from_native_transport(
            10,
            Arc::new(move |_, _| {
                let entered = source_entered.clone();
                let guard = source_retired.clone().drop_guard();
                Box::pin(async move {
                    let _guard = guard;
                    entered.cancel();
                    futures::future::pending().await
                })
            }),
        )
        .snapshot()
        .unwrap();
        let source = MediaSource::new(source, None).unwrap();
        let schema = Arc::new(input_schema());
        let response = futures::stream::iter([
            Ok(schema_frame(&schema)),
            Ok(metadata(
                serde_json::json!({"type":"stream", "offset":0, "until":10}),
            )),
        ])
        .chain(futures::stream::once(async move {
            entered.cancelled().await;
            Err(Status::data_loss("failed while client source is blocked"))
        }))
        .boxed();
        let (upload, _incoming) = mpsc::channel(3);
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let result = tokio::time::timeout(
            Duration::from_secs(3),
            drive(
                source,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(result.code(), tonic::Code::DataLoss);
        assert!(result.message().contains("source is blocked"));
        tokio::time::timeout(Duration::from_secs(3), retired.cancelled())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_push_blocked_on_its_source_read_fails_with_the_diagnosis() {
        let retired = CancellationToken::new();
        let source_retired = retired.clone();
        let source = crate::source_io::python::ByteSourceHandle::from_native_transport(
            10,
            Arc::new(move |_, _| {
                let guard = source_retired.clone().drop_guard();
                Box::pin(async move {
                    let _guard = guard;
                    futures::future::pending().await
                })
            }),
        )
        .snapshot()
        .unwrap();
        let source = MediaSource::new(source, None).unwrap();
        let schema = Arc::new(input_schema());
        let response = futures::stream::iter([
            Ok(schema_frame(&schema)),
            Ok(metadata(
                serde_json::json!({"type":"stream", "offset":0, "until":10}),
            )),
        ])
        .chain(futures::stream::pending())
        .boxed();
        let (upload, _incoming) = mpsc::channel(3);
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            drive(
                source,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(result.code(), tonic::Code::Unavailable);
        assert!(
            result.message().contains("source read has been blocked"),
            "{}",
            result.message()
        );
        tokio::time::timeout(Duration::from_secs(3), retired.cancelled())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn waiting_for_server_permission_is_reported_but_never_failed() {
        let source = source().await;
        let schema = Arc::new(input_schema());
        // The server grants the first 4 bytes and then goes quiet.
        let response = futures::stream::iter([
            Ok(schema_frame(&schema)),
            Ok(metadata(
                serde_json::json!({"type":"stream", "offset":0, "until":4}),
            )),
        ])
        .chain(futures::stream::pending())
        .boxed();
        let (upload, _incoming) = mpsc::channel(8);
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let outcome = tokio::time::timeout(
            STALL_FAIL * 2,
            drive(
                source,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life,
            ),
        )
        .await;
        assert!(outcome.is_err(), "a grant wait must not fail the exchange");
    }

    #[tokio::test]
    async fn clean_eof_without_source_receipt_does_not_certify_source() {
        let schema = Arc::new(input_schema());
        let response = futures::stream::iter([Ok(schema_frame(&schema))]).boxed();
        let (upload, _incoming) = mpsc::channel(3);
        let (events, mut output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        drive(
            source().await,
            schema,
            options(),
            response,
            upload,
            events,
            acks,
            &life,
        )
        .await
        .unwrap();
        assert!(output.recv().await.is_none());
    }

    #[tokio::test]
    async fn limited_and_unlimited_eof_do_not_claim_source_completion() {
        for limit in [Some(0), None] {
            let schema = Arc::new(input_schema());
            let response = futures::stream::iter([Ok(schema_frame(&schema))]).boxed();
            let (upload, _incoming) = mpsc::channel(3);
            let (events, mut output) = mpsc::channel(3);
            let (_ack, acks) = mpsc::channel(1);
            let life = ExchangeLifetime::new(CancellationToken::new());
            let mut policy = options();
            policy.limit = limit;
            drive(
                source().await,
                schema,
                policy,
                response,
                upload,
                events,
                acks,
                &life,
            )
            .await
            .unwrap();
            assert!(
                output.recv().await.is_none(),
                "must not invent a completion receipt"
            );
        }
    }

    #[tokio::test]
    async fn slow_consumer_bounds_control_messages_and_drop_wakes_driver() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let polled = Arc::new(AtomicUsize::new(0));
        let count = polled.clone();
        let full = CancellationToken::new();
        let signal = full.clone();
        let response = futures::stream::iter(0..1000)
            .map(move |_| {
                if count.fetch_add(1, Ordering::SeqCst) == 1 {
                    signal.cancel();
                }
                Ok(metadata(serde_json::json!({"type":"media_info"})))
            })
            .boxed();
        let (upload, _incoming) = mpsc::channel(3);
        let (events, output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let consumer = async {
            full.cancelled().await;
            drop(output);
        };
        let client = drive(
            source().await,
            Arc::new(input_schema()),
            options(),
            response,
            upload,
            events,
            acks,
            &life,
        );
        let (result, _) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(client, consumer)
        })
        .await
        .unwrap();
        assert_eq!(result.unwrap_err().code(), tonic::Code::Cancelled);
        assert_eq!(polled.load(Ordering::SeqCst), 2);
    }

    /// An upload queue a transport drains, as Flight does.
    fn drained_upload() -> mpsc::Sender<FlightData> {
        let (upload, mut incoming) = mpsc::channel(8);
        tokio::spawn(async move { while incoming.recv().await.is_some() {} });
        upload
    }

    fn value_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![arrow::datatypes::Field::new(
            "value",
            arrow::datatypes::DataType::Int64,
            false,
        )]))
    }

    fn row(schema: &SchemaRef, value: i64) -> FlightData {
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![value]))],
        )
        .unwrap();
        encode_batch(batch).unwrap().next().unwrap()
    }

    /// A server that sends its schema, then `rows` rows `every` apart, then (when `silent`) goes
    /// quiet instead of ending the stream. After each row it waits for `released` (its credit).
    fn paced_server(
        schema: SchemaRef,
        rows: i64,
        every: Duration,
        silent: bool,
        mut released: mpsc::Receiver<()>,
    ) -> BoxStream<'static, std::result::Result<FlightData, Status>> {
        let (script, response) = mpsc::channel(4);
        tokio::spawn(async move {
            script.send(Ok(schema_frame(&schema))).await.unwrap();
            for value in 0..rows {
                tokio::time::sleep(every).await;
                if script.send(Ok(row(&schema, value))).await.is_err() {
                    return;
                }
                // A server ends only once every result is acknowledged.
                if released.recv().await.is_none() {
                    return;
                }
            }
            if silent {
                // Hold the stream open without a message, as a stalled server does.
                script.closed().await;
            }
        });
        futures::stream::unfold(response, |mut response| async {
            response.recv().await.map(|frame| (frame, response))
        })
        .boxed()
    }

    /// Take every row, acknowledging each (and releasing the server's next) after `hold`.
    async fn consume(
        mut output: mpsc::Receiver<MediaEvent>,
        ack: mpsc::Sender<()>,
        release: mpsc::Sender<()>,
        hold: Duration,
    ) -> usize {
        let mut rows = 0;
        while let Some(event) = output.recv().await {
            if let MediaEvent::Batch(batch) = event {
                rows += batch.num_rows();
                tokio::time::sleep(hold).await;
                if ack.send(()).await.is_err() {
                    break; // The exchange ended; its result reports why.
                }
                let _ = release.send(()).await;
            }
        }
        rows
    }

    #[tokio::test(start_paused = true)]
    async fn a_progressing_exchange_outlives_the_idle_timeout() {
        // One row a minute for half an hour: three idle timeouts long, never silent for one.
        let schema = value_schema();
        let (release, released) = mpsc::channel(1);
        let response = paced_server(schema.clone(), 30, Duration::from_secs(60), false, released);
        let upload = drained_upload();
        let (events, output) = mpsc::channel(3);
        let (ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let started = tokio::time::Instant::now();
        let (result, rows) = tokio::join!(
            drive(
                source().await,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life
            ),
            consume(output, ack, release, Duration::ZERO),
        );
        result.unwrap();
        assert_eq!(rows, 30);
        assert!(started.elapsed() >= 3 * MEDIA_IDLE);
    }

    #[tokio::test(start_paused = true)]
    async fn a_server_that_goes_silent_fails_after_the_idle_timeout() {
        for rows in [0, 5] {
            let schema = value_schema();
            let (release, released) = mpsc::channel(1);
            let every = Duration::from_secs(60);
            let response = paced_server(schema.clone(), rows, every, true, released);
            let upload = drained_upload();
            let (events, output) = mpsc::channel(3);
            let (ack, acks) = mpsc::channel(1);
            let life = ExchangeLifetime::new(CancellationToken::new());
            let started = tokio::time::Instant::now();
            let client = drive(
                source().await,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life,
            );
            let (result, _) = tokio::join!(client, consume(output, ack, release, Duration::ZERO));
            let error = result.unwrap_err();
            assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
            assert!(
                error.message().contains("media exchange timed out"),
                "{error}"
            );
            // The last message plus one idle timeout, not a total bound.
            let last = every * rows as u32;
            let elapsed = started.elapsed();
            assert!(
                elapsed >= last + MEDIA_IDLE && elapsed < last + MEDIA_IDLE + every,
                "{elapsed:?}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_consumer_holding_results_is_not_server_silence() {
        // Each row is held twice the idle timeout before its credit returns (a slow downstream
        // stage); the server, out of credit, rightly sends nothing meanwhile.
        let schema = value_schema();
        let (release, released) = mpsc::channel(1);
        let response = paced_server(schema.clone(), 3, Duration::from_secs(1), false, released);
        let upload = drained_upload();
        let (events, output) = mpsc::channel(3);
        let (ack, acks) = mpsc::channel(1);
        let life = ExchangeLifetime::new(CancellationToken::new());
        let (result, rows) = tokio::join!(
            drive(
                source().await,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life
            ),
            consume(output, ack, release, 2 * MEDIA_IDLE),
        );
        result.unwrap();
        assert_eq!(rows, 3);
    }

    #[tokio::test(start_paused = true)]
    async fn cancellation_still_ends_an_exchange_waiting_on_the_server() {
        let schema = value_schema();
        let (_release, released) = mpsc::channel(1);
        let response = paced_server(schema.clone(), 0, Duration::ZERO, true, released);
        let upload = drained_upload();
        let (events, _output) = mpsc::channel(3);
        let (_ack, acks) = mpsc::channel(1);
        // An interrupt cancels the query's token, the exchange's parent.
        let query = CancellationToken::new();
        let life = ExchangeLifetime::new(query.clone());
        let started = tokio::time::Instant::now();
        let interrupt = async {
            tokio::time::sleep(Duration::from_secs(100)).await;
            query.cancel();
        };
        let (result, _) = tokio::join!(
            drive(
                source().await,
                schema,
                options(),
                response,
                upload,
                events,
                acks,
                &life
            ),
            interrupt,
        );
        assert_eq!(result.unwrap_err().code(), tonic::Code::Cancelled);
        assert!(started.elapsed() < MEDIA_IDLE);
    }

    /// The real server face with `credits` result credits: it writes `rows` one-row batches, then
    /// either drains and ends (`stall` false) or goes silent mid-stream. The consumer takes every
    /// event at once and acknowledges each batch `hold` after it arrives, in arrival order.
    async fn against_the_server(
        credits: usize,
        rows: i64,
        stall: bool,
        hold: Duration,
    ) -> (std::result::Result<(), Status>, Duration, usize) {
        let schema = value_schema();
        let (upload, incoming) = mpsc::channel(credits + 2 + PUSH_BUFFER);
        upload.try_send(schema_frame(&input_schema())).unwrap();
        let input = futures::stream::unfold(incoming, |mut incoming| async {
            incoming.recv().await.map(|frame| (Ok(frame), incoming))
        });
        let (server, driver) = super::super::media_exchange::MediaExchange::new(
            10,
            credits,
            schema.clone(),
            CancellationToken::new(),
        )
        .unwrap();
        let response = driver.into_stream(input);
        let (events, mut output) = mpsc::channel(credits + 2);
        let (ack, acks) = mpsc::channel(credits);
        let life = ExchangeLifetime::new(CancellationToken::new());
        // A task of its own: a stalled backend never returns.
        let backend = server.clone();
        let backend_schema = schema.clone();
        tokio::spawn(async move {
            for value in 0..rows {
                let batch = RecordBatch::try_new(
                    backend_schema.clone(),
                    vec![Arc::new(Int64Array::from(vec![value]))],
                )
                .unwrap();
                if backend.write_batch(batch).await.is_err() {
                    return;
                }
            }
            if stall {
                futures::future::pending::<()>().await;
            }
            if backend.finish().await.is_ok() {
                let _ = backend.complete().await;
            }
        });
        let consumer = async {
            let (due, mut due_rx) = mpsc::unbounded_channel();
            let acker = async {
                while let Some(at) = due_rx.recv().await {
                    tokio::time::sleep_until(at).await;
                    if ack.send(()).await.is_err() {
                        return;
                    }
                }
            };
            let taker = async {
                let mut taken = 0;
                while let Some(event) = output.recv().await {
                    if let MediaEvent::Batch(batch) = event {
                        taken += batch.num_rows();
                        let _ = due.send(tokio::time::Instant::now() + hold);
                    }
                }
                drop(due);
                taken
            };
            tokio::join!(acker, taker).1
        };
        let started = tokio::time::Instant::now();
        let client = async {
            let result = drive(
                source().await,
                schema.clone(),
                Options {
                    credits,
                    source_receipt: false,
                    ..options()
                },
                response,
                upload,
                events,
                acks,
                &life,
            )
            .await;
            (result, started.elapsed())
        };
        let ((result, elapsed), taken) = tokio::join!(client, consumer);
        (result, elapsed, taken)
    }

    #[tokio::test(start_paused = true)]
    async fn a_drain_awaiting_any_held_credit_is_not_server_silence() {
        // The server has sent every result and waits for all of them to be acknowledged; the
        // consumer holds them twice the idle bound. 1, 2 or 3 of 4 credits are outstanding.
        for rows in 1..=3 {
            let (result, elapsed, taken) = against_the_server(4, rows, false, 2 * MEDIA_IDLE).await;
            result.unwrap_or_else(|error| panic!("{rows} held: {error}"));
            assert_eq!(taken, rows as usize);
            assert!(elapsed >= 2 * MEDIA_IDLE);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mid_stream_stall_fails_once_held_results_are_acknowledged() {
        // The server sends one result of four credits' worth and stalls; it could send three
        // more. The bound runs from the consumer's acknowledgement (no wire signal tells this
        // from a drain while the result is held), and fails then even with credits to spare.
        for hold in [Duration::ZERO, Duration::from_secs(300), 2 * MEDIA_IDLE] {
            let (result, elapsed, taken) = against_the_server(4, 1, true, hold).await;
            let error = result.unwrap_err();
            assert_eq!(error.code(), tonic::Code::DeadlineExceeded, "{error}");
            assert_eq!(taken, 1);
            assert!(
                elapsed >= hold + MEDIA_IDLE
                    && elapsed < hold + MEDIA_IDLE + Duration::from_secs(60),
                "{hold:?}: {elapsed:?}"
            );
        }
    }

    async fn source() -> MediaSource {
        let store = Arc::new(InMemory::new());
        let path = Path::from("source");
        store
            .put(&path, bytes::Bytes::from_static(b"0123456789").into())
            .await
            .unwrap();
        let meta = store.head(&path).await.unwrap();
        MediaSource::new(ByteSource::Object(ObjectSource::new(store, meta)), None).unwrap()
    }

    #[tokio::test]
    async fn push_frames_have_exact_wire_schema_offsets_and_bytes() {
        let (result, frames) = push(source().await, 3, CancellationToken::new()).await;
        result.unwrap();
        assert_eq!(frames, vec![(3, b"3456789".to_vec())]);
    }

    #[tokio::test]
    async fn push_feeds_the_digest_in_order() {
        let mut source = source().await;
        let digest = Arc::new(SourceDigest::new(source.size()));
        source.digest = Some(digest.clone());
        push(source.clone(), 0, CancellationToken::new())
            .await
            .0
            .unwrap();
        let expected = SourceDigest::new(10);
        expected.observe(0, b"0123456789").unwrap();
        assert_eq!(digest.observed().unwrap(), expected.observed().unwrap());
        // A later push from the middle adds nothing already covered.
        push(source.clone(), 6, CancellationToken::new())
            .await
            .0
            .unwrap();
        assert_eq!(digest.observed().unwrap(), expected.observed().unwrap());
        assert!(MediaSource::new(source.source, Some(Arc::new(SourceDigest::new(9)))).is_err());
    }

    #[tokio::test]
    async fn push_coalesces_frames_into_readahead_refills() {
        use crate::source_io::python::ByteSourceHandle;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let seen = calls.clone();
        let block = READ_SIZE;
        let size = 3 * block;
        let handle = ByteSourceHandle::from_native_transport(
            size as u64,
            Arc::new(move |offset, length| {
                seen.lock().unwrap().push((offset, length));
                Box::pin(async move { Ok(Bytes::from(vec![42; length])) })
            }),
        );
        let source = MediaSource::new(handle.snapshot().unwrap(), None)
            .unwrap()
            .with_readahead(size)
            .unwrap();
        let (result, frames) = push(source, 0, CancellationToken::new()).await;
        result.unwrap();
        assert_eq!(
            frames,
            (0..3)
                .map(|i| ((i * block) as i64, vec![42; block]))
                .collect::<Vec<_>>()
        );
        assert_eq!(*calls.lock().unwrap(), vec![(0, size)]);
    }

    #[tokio::test]
    async fn source_readahead_configuration_is_bounded() {
        let source = source().await;
        for invalid in [0, super::super::media_protocol::READAHEAD + 1, usize::MAX] {
            assert!(source.clone().with_readahead(invalid).is_err());
        }
        assert!(source
            .with_readahead(super::super::media_protocol::READAHEAD)
            .is_ok());
    }

    #[tokio::test]
    async fn cancelled_push_stops_cleanly_and_failed_reads_never_become_success() {
        let stop = CancellationToken::new();
        stop.cancel();
        let (result, frames) = push(source().await, 0, stop).await;
        result.unwrap();
        assert!(frames.is_empty());
        assert!(push(source().await, 10, CancellationToken::new())
            .await
            .0
            .is_err());
        let failing = crate::source_io::python::ByteSourceHandle::from_native_transport(
            10,
            Arc::new(|_, _| Box::pin(async { Err(std::io::Error::other("source unavailable")) })),
        )
        .snapshot()
        .unwrap();
        let (result, frames) = push(
            MediaSource::new(failing, None).unwrap(),
            0,
            CancellationToken::new(),
        )
        .await;
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("source unavailable"));
        assert!(frames.is_empty());
    }

    fn credits(capacity: usize) -> (MediaCredits, mpsc::Receiver<()>, Arc<ExchangeLifetime>) {
        let (acknowledgements, acks) = mpsc::channel(capacity);
        let life = Arc::new(ExchangeLifetime::new(CancellationToken::new()));
        let credits = MediaCredits {
            acknowledgements,
            life: life.clone(),
        };
        (credits, acks, life)
    }

    #[test]
    fn a_credit_after_the_exchange_ended_defers_to_the_read_path() {
        // The driver dropped its receiver before recording its failure: the credit must not
        // replace that failure with a closed-channel error.
        let (credits, acks, _life) = credits(1);
        drop(acks);
        credits.acknowledge().unwrap();
    }

    #[test]
    fn a_credit_after_a_recorded_failure_reports_that_failure() {
        let (credits, _acks, life) = credits(1);
        life.fail(Status::invalid_argument(
            "media result arrived after source completion",
        ));
        let error = credits.acknowledge().unwrap_err().to_string();
        assert!(
            error.contains("media result arrived after source completion"),
            "{error}"
        );
    }

    #[test]
    fn a_credit_beyond_the_window_is_still_an_error() {
        let (credits, _acks, _life) = credits(1);
        credits.acknowledge().unwrap();
        let error = credits.acknowledge().unwrap_err().to_string();
        assert!(error.contains("media acknowledgement failed"), "{error}");
    }
}
