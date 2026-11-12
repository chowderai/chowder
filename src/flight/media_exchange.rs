//! Native owner of the media push stream and result-credit exchange.
//! The driver is polled by Flight, not a new scheduler. The client streams the
//! source into an unlinked per-exchange spool; decoder cursors read the spool
//! and wait only for bytes that have not arrived yet. The server directs the
//! stream: by default a grant past the furthest read, or (rarely) a reposition
//! when a read falls outside the stream's reach. A decoder that knows the byte
//! ranges it will read next may advise them; the stream then carries only
//! those ranges, queued ahead so the link stays busy across round trips.
use super::media_protocol::{
    MediaProtocol, Received, MAX_QUEUED_RANGES, PUSH_AHEAD, READAHEAD, READ_SIZE,
};
use super::server::{encode_batch, EncodedBatch, ExchangeLifetime as Lifetime};
use arrow::array::{Array, Int64Array, LargeBinaryArray, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::ipc;
use arrow_flight::{
    decode::{DecodedPayload, FlightDataDecoder},
    error::FlightError,
    FlightData, SchemaAsIpc,
};
use bytes::Bytes;
use futures::{stream::BoxStream, Stream, StreamExt, TryStreamExt};
use std::fs::File;
use std::io;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    Arc, Mutex as StdMutex, MutexGuard,
};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, watch, Notify};
use tokio_util::sync::CancellationToken;
use tonic::Status;

type Reply<T> = oneshot::Sender<Result<T, Status>>;

/// Minimum grant extension, so steady decoding does not cost one directive per read.
const GRANT_STEP: u64 = 8 * 1024 * 1024;
/// Advised mode: issued-but-unstreamed bytes kept ahead of the decoder.
const ADVISED_LEAD: u64 = 32 * 1024 * 1024;
/// Advised mode: a planned span this close to the last issued range extends it
/// rather than starting a new range.
const ADVISED_MERGE_GAP: u64 = 64 * 1024;
/// Advised mode: an unplanned read streams this much after it, and a read this
/// close past the last issued range extends that range instead of repositioning.
const ADVISED_SPAN: u64 = 4 * 1024 * 1024;
/// A client that offers range pulls: until advice arrives (or the decoder says
/// none will) the push runs this far past the current stream's latest read, in
/// grants of `HEADER_STEP`, and a read farther from the received bytes
/// repositions. Headers at the end of a file (MP4 `moov`, Matroska cues) are
/// then read where they lie instead of after the whole file.
const HEADER_REACH: u64 = ADVISED_SPAN;
const HEADER_STEP: u64 = 1024 * 1024;

#[derive(Clone, Default)]
pub(crate) struct Statistics {
    pub input_bytes: u64,
    pub input_rows: u64,
    /// Decoder reads that had to wait for bytes not yet received.
    pub source_reads: u64,
    pub source_wait_s: f64,
    pub credit_waits: u64,
    pub credit_wait_s: f64,
    /// Bytes arriving for a redirected stream; uncovered ranges can still be retained in the spool.
    pub stale_bytes: u64,
    pub repositions: u64,
    /// Byte spans decoders advised (prefetch advice only).
    pub advised_spans: u64,
    credit_started: Option<Instant>,
    /// Decoder reads waiting right now, by id: statistics include their elapsed
    /// wait, so a read stuck behind a stalled upload is visible while it waits.
    source_waiting: Vec<(u64, Instant)>,
    next_wait: u64,
}

/// One decoder read's wait for bytes. Recorded when it ends, including when the
/// read is dropped by cancellation or a deadline rather than returning.
struct SourceWait {
    policy: Arc<Policy>,
    id: u64,
}

impl SourceWait {
    fn start(policy: &Arc<Policy>) -> Self {
        let mut stats = policy.stats();
        let id = stats.next_wait;
        stats.next_wait += 1;
        stats.source_waiting.push((id, Instant::now()));
        Self {
            policy: policy.clone(),
            id,
        }
    }
}

impl Drop for SourceWait {
    fn drop(&mut self) {
        let mut stats = self.policy.stats();
        if let Some(index) = stats
            .source_waiting
            .iter()
            .position(|(id, _)| *id == self.id)
        {
            let (_, started) = stats.source_waiting.swap_remove(index);
            stats.source_reads += 1;
            stats.source_wait_s += started.elapsed().as_secs_f64();
        }
    }
}

struct Policy {
    max_upload_bytes: AtomicUsize,
    statistics: StdMutex<Statistics>,
}

impl Policy {
    fn stats(&self) -> MutexGuard<'_, Statistics> {
        self.statistics
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}

enum Command {
    Batch(RecordBatch, Reply<()>),
    Metadata(Bytes, Reply<()>),
    Drain(Reply<()>),
    Complete,
}

/// An exchange-private file that disappears with its last handle. Disk holds
/// what has been pushed; the page cache keeps recent bytes at memory speed.
struct SpoolFile {
    file: File,
    #[cfg(not(unix))]
    path: std::path::PathBuf,
}

impl SpoolFile {
    fn create() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "chowder-media-{}-{nanos}-{}.spool",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        #[cfg(unix)]
        {
            // Unlink immediately: no path survives a crash or an abandoned exchange.
            std::fs::remove_file(&path)?;
            Ok(Self { file })
        }
        #[cfg(not(unix))]
        Ok(Self { file, path })
    }

    fn write_at(&self, data: &[u8], offset: u64) -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.write_all_at(data, offset)
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let mut done = 0;
            while done < data.len() {
                match self.file.seek_write(&data[done..], offset + done as u64)? {
                    0 => return Err(io::ErrorKind::WriteZero.into()),
                    count => done += count,
                }
            }
            Ok(())
        }
    }

    fn read_at(&self, output: &mut [u8], offset: u64) -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(output, offset)
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let mut done = 0;
            while done < output.len() {
                match self
                    .file
                    .seek_read(&mut output[done..], offset + done as u64)?
                {
                    0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                    count => done += count,
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(unix))]
impl Drop for SpoolFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[derive(Default)]
struct SpoolState {
    /// Sorted, disjoint, merged `[start, end)` ranges written to the spool.
    covered: Vec<(u64, u64)>,
    /// Next offset of the current stream (mirrors the protocol stream).
    position: u64,
    until: u64,
    /// Highest byte offset any decoder read has asked for.
    furthest: u64,
    /// Requested reposition, taken by the driver.
    seek: Option<u64>,
    /// Last issued reposition. Another is issued only once this one has
    /// delivered bytes, so competing cursors cannot starve each other.
    last_seek: Option<u64>,
    directed: bool,
    closed: bool,
    /// Advised byte ranges (sorted, disjoint, merged); None streams by demand.
    plan: Option<Vec<(u64, u64)>>,
    /// Advised mode: the plan is issued through this offset.
    planned: u64,
    /// Advised mode: the stream has been redirected onto the plan.
    advised: bool,
    /// Advised mode: a read just past the last issued range asks to extend it.
    extend: Option<u64>,
    /// The client offered range pulls (its source is local): the header phase
    /// keeps a short reach and advice may switch the stream onto a plan.
    ranged: bool,
}

impl SpoolState {
    fn covered_end(&self, offset: u64) -> Option<u64> {
        let index = self.covered.partition_point(|(start, _)| *start <= offset);
        let (start, end) = *self.covered.get(index.checked_sub(1)?)?;
        (start <= offset && offset < end).then_some(end)
    }

    fn insert(&mut self, start: u64, end: u64) {
        merge(&mut self.covered, start, end);
    }

    /// The first planned bytes at or after `from` that have not arrived yet.
    fn next_span(&self, from: u64) -> Option<(u64, u64)> {
        let plan = self.plan.as_ref()?;
        let index = plan.partition_point(|(_, end)| *end <= from);
        plan[index..].iter().find_map(|&(start, end)| {
            let mut start = start.max(from);
            while let Some(covered) = self.covered_end(start) {
                start = covered;
            }
            (start < end).then_some((start, end))
        })
    }
}

/// Whether advised spans cover over three quarters of the bytes from their
/// first start to their last end.
fn dense(ranges: &[(u64, u64)], size: u64) -> bool {
    let mut union = Vec::new();
    for &(start, end) in ranges {
        let end = end.min(size);
        if start < end {
            merge(&mut union, start, end);
        }
    }
    let (Some(&(first, _)), Some(&(_, last))) = (union.first(), union.last()) else {
        return false;
    };
    let covered: u64 = union.iter().map(|(start, end)| end - start).sum();
    covered.saturating_mul(4) > (last - first).saturating_mul(3)
}

/// Insert `[start, end)` into sorted, disjoint, merged ranges.
fn merge(ranges: &mut Vec<(u64, u64)>, mut start: u64, mut end: u64) {
    let index = ranges.partition_point(|(_, covered)| *covered < start);
    while index < ranges.len() && ranges[index].0 <= end {
        let (a, b) = ranges.remove(index);
        start = start.min(a);
        end = end.max(b);
    }
    ranges.insert(index, (start, end));
}

/// Bytes reserved by live spools. Each exchange reserves its full source size
/// at admission, for process-local admission against observed free space. Other processes or
/// filesystem changes can still cause writes to fail.
static SPOOL_RESERVED: AtomicU64 = AtomicU64::new(0);
/// Free space the spool filesystem must retain after all reservations.
const SPOOL_FLOOR: u64 = 1 << 30;

/// A source-size claim on spool disk, released when the spool drops (completion,
/// failure or cancellation). Refusal happens before any byte is requested, so a
/// known capacity shortfall can fail admission. Unavailable free-space checks or
/// later filesystem changes can still cause mid-stream write failures.
struct Reservation {
    pool: &'static AtomicU64,
    bytes: u64,
}

impl Reservation {
    fn acquire(
        pool: &'static AtomicU64,
        available: Option<u64>,
        bytes: u64,
    ) -> Result<Self, Status> {
        let mut current = pool.load(Ordering::Relaxed);
        loop {
            let total = current.saturating_add(bytes);
            // Conservative: `available` already excludes bytes live spools have
            // written, and `total` still counts them in full.
            if let Some(available) = available {
                if total.saturating_add(SPOOL_FLOOR) > available {
                    return Err(Status::resource_exhausted(format!(
                        "media spool space unavailable: {bytes} bytes requested, {current} reserved, {available} free"
                    )));
                }
            }
            match pool.compare_exchange_weak(current, total, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Ok(Self { pool, bytes }),
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.pool.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Free bytes on the spool filesystem, or None where it cannot be queried.
fn spool_available() -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(std::env::temp_dir().as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: a valid NUL-terminated path and an owned, writable statvfs.
        (unsafe { libc::statvfs(path.as_ptr(), &mut stat) } == 0)
            .then(|| (stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64))
    }
    #[cfg(not(unix))]
    None
}

struct Spool {
    file: SpoolFile,
    _reservation: Reservation,
    size: u64,
    state: StdMutex<SpoolState>,
    /// Bumped on every write or close; waiting reads re-check coverage.
    arrived: watch::Sender<u64>,
    /// Wakes the driver to grant, reposition or extend the stream.
    wake: Notify,
}

impl Spool {
    fn lock(&self) -> MutexGuard<'_, SpoolState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Called only by the input pump. `next` marks the next expected bytes of
    /// the stream. Bytes from a redirected stream are kept too: every byte at
    /// an offset of a pinned source is identical, so none that arrive are lost.
    fn write(&self, offset: u64, data: &[u8], next: bool) -> Result<(), Status> {
        let end = offset + data.len() as u64;
        if !next
            && self
                .lock()
                .covered_end(offset)
                .is_some_and(|covered| covered >= end)
        {
            return Ok(());
        }
        self.file
            .write_at(data, offset)
            .map_err(|error| Status::internal(format!("media spool write failed: {error}")))?;
        {
            let mut state = self.lock();
            state.insert(offset, end);
            if next {
                state.position = end;
            }
        }
        self.arrived.send_modify(|count| *count += 1);
        Ok(())
    }

    fn close(&self) {
        self.lock().closed = true;
        self.arrived.send_modify(|count| *count += 1);
    }

    fn read(&self, offset: u64, length: usize) -> Result<Bytes, Status> {
        let mut bytes = vec![0; length];
        self.file
            .read_at(&mut bytes, offset)
            .map_err(|error| Status::internal(format!("media spool read failed: {error}")))?;
        Ok(Bytes::from(bytes))
    }
}

#[derive(Clone)]
pub struct MediaExchange {
    size: u64,
    commands: mpsc::Sender<Command>,
    spool: Arc<Spool>,
    input: Arc<InputState>,
    life: Arc<Lifetime>,
    policy: Arc<Policy>,
}

impl MediaExchange {
    pub(crate) fn stop_signal(&self) -> CancellationToken {
        self.life.stop.clone()
    }
    pub fn new(
        size: u64,
        credits: usize,
        schema: SchemaRef,
        stop: CancellationToken,
    ) -> Result<(Self, Driver), Status> {
        let protocol = MediaProtocol::new(size, credits).map_err(invalid)?;
        let reservation = Reservation::acquire(&SPOOL_RESERVED, spool_available(), size)?;
        let file = SpoolFile::create()
            .map_err(|error| Status::internal(format!("media spool unavailable: {error}")))?;
        let spool = Arc::new(Spool {
            file,
            _reservation: reservation,
            size,
            state: StdMutex::new(SpoolState::default()),
            arrived: watch::channel(0).0,
            wake: Notify::new(),
        });
        let (commands, receiver) = mpsc::channel(1);
        let life = Arc::new(Lifetime::new(stop));
        let policy = Arc::new(Policy {
            max_upload_bytes: AtomicUsize::new(READ_SIZE + 32),
            statistics: StdMutex::new(Statistics::default()),
        });
        let input = Arc::new(InputState {
            protocol: StdMutex::new(protocol),
            schema_received: AtomicBool::new(false),
            ended: AtomicBool::new(false),
            draining: AtomicBool::new(false),
        });
        let exchange = Self {
            size,
            commands,
            spool: spool.clone(),
            input: input.clone(),
            life: life.clone(),
            policy: policy.clone(),
        };
        let driver = Driver {
            commands: receiver,
            life,
            policy,
            input,
            schema,
            spool,
            drain: None,
            encoded: None,
            started: false,
            pump: None,
        };
        Ok((exchange, driver))
    }

    async fn send(&self, command: Command) -> Result<(), Status> {
        tokio::select! { biased;
            _ = self.life.cancelled() => Err(self.life.status()),
            result = self.commands.send(command) => result.map_err(|_| self.life.status()),
        }
    }

    async fn reply<T>(&self, response: oneshot::Receiver<Result<T, Status>>) -> Result<T, Status> {
        tokio::select! { biased;
            _ = self.life.cancelled() => Err(self.life.status()),
            result = response => result.map_err(|_| self.life.status())?,
        }
    }

    /// Serve decoder reads from pushed bytes. A read returns the contiguous
    /// received prefix of its span (at least one byte) and waits only when its
    /// first byte has not arrived. No Python callback or source URL participates.
    pub async fn read_at(&self, offset: u64, length: usize) -> Result<Bytes, Status> {
        if length == 0 || offset >= self.size {
            return Err(invalid("invalid media source read"));
        }
        let wanted = offset + (self.size - offset).min(length.min(READAHEAD) as u64);
        let mut arrived = self.spool.arrived.subscribe();
        let mut waited: Option<SourceWait> = None;
        loop {
            if let Err(error) = self.life.check() {
                break Err(error);
            }
            let ready = {
                let mut state = self.spool.lock();
                state.furthest = state.furthest.max(wanted);
                match state.covered_end(offset) {
                    Some(end) => Ok(Some(end.min(wanted))),
                    None if state.closed => {
                        Err(invalid("media upload ended before requested bytes"))
                    }
                    None => {
                        // Lock order: spool, then protocol (as in the driver).
                        let protocol = self.input.protocol();
                        let tail = protocol.tail().map_or(0, |tail| tail.until);
                        let reachable = if state.advised || protocol.queued() > 0 {
                            // Issued, and near: a read far into an issued range
                            // repositions rather than wait for the bytes before it.
                            protocol
                                .ahead_of(offset)
                                .is_some_and(|ahead| ahead < ADVISED_LEAD)
                        } else if state.ranged {
                            // Near the received bytes the grant follows demand;
                            // a planned byte waits for the plan to be issued.
                            let received = protocol.stream().map_or(state.position, |s| s.offset);
                            protocol.ahead_of(offset) == Some(0)
                                || (offset >= received && offset - received < HEADER_REACH)
                                || state
                                    .next_span(offset)
                                    .is_some_and(|(start, _)| start == offset)
                        } else {
                            offset >= state.position && offset - state.position < PUSH_AHEAD
                        };
                        let following = state.advised
                            && !reachable
                            && offset >= tail
                            && offset - tail < ADVISED_SPAN;
                        drop(protocol);
                        if following {
                            // Just past the last issued range: extend it, by a
                            // sliding window when nothing further is planned.
                            let span = if state.next_span(tail).is_some() {
                                ADVISED_SPAN
                            } else {
                                ADVISED_LEAD
                            };
                            let until = (offset + span).min(self.size);
                            state.extend = Some(state.extend.map_or(until, |at| at.max(until)));
                        } else {
                            let settled = state
                                .last_seek
                                .is_none_or(|at| state.covered_end(at).is_some());
                            if !reachable && state.seek.is_none() && settled {
                                state.seek = Some(offset);
                            }
                        }
                        Ok(None)
                    }
                }
            };
            // Every read may advance the furthest demand; the driver decides
            // whether that warrants a new grant.
            self.spool.wake.notify_one();
            match ready {
                Err(error) => break Err(error),
                Ok(Some(end)) => break self.spool.read(offset, (end - offset) as usize),
                Ok(None) => {}
            }
            if waited.is_none() {
                waited = Some(SourceWait::start(&self.policy));
            }
            tokio::select! { biased;
                _ = self.life.cancelled() => break Err(self.life.status()),
                changed = arrived.changed() => if changed.is_err() {
                    break Err(self.life.status());
                },
            }
        }
    }

    /// The client offered range pulls: shorten the header phase's reach and
    /// let advice switch the stream onto a plan. Without it, advice is ignored.
    pub fn accept_ranges(&self) {
        self.spool.lock().ranged = true;
    }

    /// Advise the byte ranges decoder reads will need next, in read order.
    /// Advice only changes which bytes are streamed ahead, never what a read
    /// returns. `None` ends advice: the stream follows demand again.
    pub fn advise(&self, ranges: Option<&[(u64, u64)]>) {
        {
            let mut state = self.spool.lock();
            match ranges {
                // No (more) advice: the push follows demand with its full reach.
                None => {
                    state.plan = None;
                    state.advised = false;
                    state.extend = None;
                    state.ranged = false;
                }
                Some(ranges) => {
                    if !state.ranged {
                        return;
                    }
                    // Spans that cover most of the bytes between them gain
                    // nothing over the push: leave the source to it.
                    if state.plan.is_none() && dense(ranges, self.size) {
                        state.ranged = false;
                        drop(state);
                        self.spool.wake.notify_one();
                        return;
                    }
                    self.policy.stats().advised_spans += ranges.len() as u64;
                    let plan = state.plan.get_or_insert_with(Vec::new);
                    for &(start, end) in ranges {
                        let end = end.min(self.size);
                        if start < end {
                            merge(plan, start, end);
                        }
                    }
                    // Forget spans that have fully arrived; the plan stays bounded
                    // by what the decoder has yet to read.
                    let covered = std::mem::take(plan);
                    let mut kept = Vec::with_capacity(covered.len());
                    for (start, end) in covered {
                        if state.covered_end(start).is_none_or(|at| at < end) {
                            kept.push((start, end));
                        }
                    }
                    state.plan = Some(kept);
                }
            }
        }
        self.spool.wake.notify_one();
    }

    pub async fn write_batch(&self, batch: RecordBatch) -> Result<(), Status> {
        let (reply, receive) = oneshot::channel();
        self.send(Command::Batch(batch, reply)).await?;
        self.reply(receive).await
    }

    pub async fn write_metadata(&self, bytes: Bytes) -> Result<(), Status> {
        if bytes.is_empty() || bytes.len() > 1024 * 1024 {
            return Err(invalid("media metadata exceeds limit"));
        }
        let (reply, receive) = oneshot::channel();
        self.send(Command::Metadata(bytes, reply)).await?;
        self.reply(receive).await
    }

    /// Credit barrier only: the backend may still fail while unwinding. Clean
    /// Flight EOF is allowed only after its owner explicitly calls complete().
    pub async fn finish(&self) -> Result<(), Status> {
        let (reply, receive) = oneshot::channel();
        self.send(Command::Drain(reply)).await?;
        self.reply(receive).await
    }

    pub async fn complete(&self) -> Result<(), Status> {
        self.send(Command::Complete).await
    }
    pub fn fail(&self, error: Status) {
        self.life.fail(error);
    }

    /// Deployment policy can only tighten the protocol bounds. No worker or
    /// Python callback is created; every existing async wait observes it.
    pub(crate) fn configure(
        &self,
        remaining: Duration,
        max_upload_bytes: usize,
    ) -> Result<(), Status> {
        if max_upload_bytes == 0 {
            return Err(invalid("invalid media upload limit"));
        }
        self.life.configure_deadline(remaining)?;
        self.policy
            .max_upload_bytes
            .fetch_min(max_upload_bytes, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn statistics(&self) -> Statistics {
        let mut stats = self.policy.stats().clone();
        if let Some(started) = stats.credit_started {
            stats.credit_wait_s += started.elapsed().as_secs_f64();
            stats.credit_waits += 1;
        }
        for (_, started) in std::mem::take(&mut stats.source_waiting) {
            stats.source_wait_s += started.elapsed().as_secs_f64();
            stats.source_reads += 1;
        }
        stats
    }
}

fn invalid(error: impl std::fmt::Display) -> Status {
    Status::invalid_argument(error.to_string())
}
pub(crate) fn input_schema() -> Schema {
    Schema::new(vec![
        Field::new("offset", DataType::Int64, true),
        Field::new("data", DataType::LargeBinary, true),
    ])
}

/// Upload-side state shared by the driver (output) and its input pump.
struct InputState {
    protocol: StdMutex<MediaProtocol>,
    schema_received: AtomicBool,
    ended: AtomicBool,
    /// The backend is waiting for outstanding result credits to drain.
    draining: AtomicBool,
}

impl InputState {
    fn protocol(&self) -> MutexGuard<'_, MediaProtocol> {
        self.protocol
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}

pub struct Driver {
    commands: mpsc::Receiver<Command>,
    life: Arc<Lifetime>,
    policy: Arc<Policy>,
    input: Arc<InputState>,
    schema: SchemaRef,
    spool: Arc<Spool>,
    drain: Option<Reply<()>>,
    encoded: Option<EncodedBatch>,
    started: bool,
    pump: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for Driver {
    fn drop(&mut self) {
        self.life.stop.cancel();
        if let Some(pump) = self.pump.take() {
            pump.abort();
        }
    }
}

impl Driver {
    /// Uploads are consumed by a separate input pump, never by polling the
    /// response: an HTTP/2 intermediary that stops forwarding responses while
    /// it waits for upload capacity would otherwise deadlock with a server that
    /// reads uploads only while its responses are being drained.
    pub fn into_stream(
        mut self,
        input: impl Stream<Item = Result<FlightData, Status>> + Send + 'static,
    ) -> BoxStream<'static, Result<FlightData, Status>> {
        let input = super::server::input_frames(input).try_filter_map(move |frame| {
            // Bound IPC alignment separately from decoded payload bytes.
            let result = if frame.data_body.len() > READ_SIZE + 1024
                || frame.data_header.len() > 65536
                || !frame.app_metadata.is_empty()
            {
                Err(FlightError::protocol("invalid media input frame"))
            } else {
                Ok(Some(frame))
            };
            futures::future::ready(result)
        });
        self.pump = Some(tokio::spawn(pump_input(
            FlightDataDecoder::new(input),
            self.input.clone(),
            self.spool.clone(),
            self.policy.clone(),
            self.life.clone(),
        )));
        futures::stream::try_unfold(self, |mut driver| async move {
            match driver.next().await {
                Ok(Some(frame)) => Ok(Some((frame, driver))),
                Ok(None) => Ok(None),
                Err(error) => {
                    driver.life.fail(error.clone());
                    Err(error)
                }
            }
        })
        .boxed()
    }

    /// The next stream directive, if demand or a reposition warrants one.
    fn directive(&mut self) -> Result<Option<FlightData>, Status> {
        if !self.input.schema_received.load(Ordering::Acquire)
            || self.input.ended.load(Ordering::Acquire)
        {
            return Ok(None);
        }
        let size = self.spool.size;
        let mut state = self.spool.lock();
        // Advice takes over once a planned byte is outstanding; until then (and
        // after advice ends) the push follows demand.
        if state.directed && (state.advised || state.next_span(0).is_some()) {
            return self.advised_directive(&mut state);
        }
        let reposition = if let Some(at) = state.seek.take() {
            state.last_seek = Some(at);
            self.policy.stats().repositions += 1;
            Some(at)
        } else if !state.directed && state.furthest > 0 {
            // Start on the first decoder read, not eagerly: an exchange that
            // fails or finishes before reading leaves the source untouched.
            Some(state.position)
        } else {
            None
        };
        let (reach, step) = if state.ranged {
            (HEADER_REACH, HEADER_STEP)
        } else {
            (PUSH_AHEAD, GRANT_STEP)
        };
        let directive = if let Some(offset) = reposition {
            if state.ranged {
                // The header reach follows the current read, not the furthest
                // ever: a trailing index read must not pull everything before it.
                state.furthest = offset;
            }
            let until = (offset + reach).min(size);
            self.input
                .protocol()
                .direct(offset, until)
                .map_err(invalid)?;
            state.directed = true;
            state.position = offset;
            state.until = until;
            serde_json::json!({"type": "stream", "offset": offset, "until": until})
        } else if !state.directed {
            return Ok(None);
        } else {
            let want = (state.furthest + reach).min(size);
            let extends =
                want >= state.until.saturating_add(step) || (want == size && state.until < size);
            if state.position >= size || !extends {
                return Ok(None);
            }
            self.input.protocol().grant(want).map_err(invalid)?;
            state.until = want;
            serde_json::json!({"type": "grant", "until": want})
        };
        drop(state);
        Ok(Some(FlightData {
            app_metadata: serde_json::to_vec(&directive).map_err(invalid)?.into(),
            ..Default::default()
        }))
    }

    /// Advised mode: reposition on an unplanned read, extend on a read just
    /// past the last range, otherwise issue the plan within a bounded lead.
    fn advised_directive(&self, state: &mut SpoolState) -> Result<Option<FlightData>, Status> {
        let size = self.spool.size;
        let mut protocol = self.input.protocol();
        let reposition = match state.seek.take() {
            Some(at) => {
                state.last_seek = Some(at);
                self.policy.stats().repositions += 1;
                Some(at)
            }
            // Leave the demand-paced push for the first planned span, unless the
            // push is about to deliver it anyway: redirecting there would only
            // resend the bytes in flight.
            None if !state.advised => match (state.next_span(0), protocol.stream()) {
                (Some((start, _)), Some(stream))
                    if stream.offset <= start && start < stream.until =>
                {
                    state.advised = true;
                    state.extend = None;
                    state.planned = state.planned.max(stream.until);
                    None
                }
                (span, _) => span.map(|(start, _)| start),
            },
            None => None,
        };
        let directive = if let Some(offset) = reposition {
            let until = match state.next_span(offset) {
                Some((start, end)) if start == offset => end.min(offset + ADVISED_LEAD),
                _ => (offset + ADVISED_SPAN).min(size),
            };
            protocol.direct(offset, until).map_err(invalid)?;
            state.advised = true;
            state.extend = None;
            state.position = offset;
            state.until = until;
            state.planned = until;
            serde_json::json!({"type": "stream", "offset": offset, "until": until})
        } else if let Some(until) = state.extend.take() {
            let tail = protocol.tail().map_or(0, |tail| tail.until);
            if until <= tail {
                return Ok(None);
            }
            protocol.grant(until).map_err(invalid)?;
            state.planned = state.planned.max(until);
            serde_json::json!({"type": "grant", "until": until})
        } else {
            if protocol.outstanding_bytes() >= ADVISED_LEAD
                || protocol.queued() >= MAX_QUEUED_RANGES
            {
                return Ok(None);
            }
            let tail = protocol.tail().map_or(0, |tail| tail.until);
            // Spans the last issued range already covers need no directive.
            let Some((start, end)) =
                std::iter::successors(state.next_span(state.planned), |&(_, end)| {
                    state.next_span(end)
                })
                .find(|&(_, end)| end > tail)
            else {
                return Ok(None);
            };
            // A long span is issued a lead at a time, like the plan as a whole.
            let end = end.min(start.max(tail).saturating_add(ADVISED_LEAD));
            state.planned = end;
            if start <= tail.saturating_add(ADVISED_MERGE_GAP) {
                protocol.grant(end).map_err(invalid)?;
                serde_json::json!({"type": "grant", "until": end})
            } else {
                protocol.append(start, end).map_err(invalid)?;
                serde_json::json!({"type": "range", "offset": start, "until": end})
            }
        };
        state.until = protocol.tail().map_or(state.until, |tail| tail.until);
        drop(protocol);
        Ok(Some(FlightData {
            app_metadata: serde_json::to_vec(&directive).map_err(invalid)?.into(),
            ..Default::default()
        }))
    }

    async fn next(&mut self) -> Result<Option<FlightData>, Status> {
        loop {
            self.life.check()?;
            if !self.started {
                self.started = true;
                return Ok(Some(
                    SchemaAsIpc::new(&self.schema, &ipc::writer::IpcWriteOptions::default()).into(),
                ));
            }
            if let Some(encoder) = &mut self.encoded {
                if let Some(frame) = encoder.next() {
                    return Ok(Some(frame));
                }
                self.encoded = None;
            }
            if let Some(frame) = self.directive()? {
                return Ok(Some(frame));
            }
            if self.input.protocol().drained() {
                if let Some(reply) = self.drain.take() {
                    self.input.draining.store(false, Ordering::Release);
                    let _ = reply.send(Ok(()));
                }
            }
            let accepting = self.input.schema_received.load(Ordering::Acquire)
                && self.drain.is_none()
                && self.input.protocol().can_publish();
            tokio::select! { biased;
                _ = self.life.cancelled() => return Err(self.life.status()),
                // Input progress (schema, acknowledgements, bytes) and decoder demand.
                _ = self.spool.wake.notified() => {},
                command = self.commands.recv(), if accepting => {
                    match command.ok_or_else(|| self.life.backend_closed("media backend ended without completion"))? {
                        Command::Batch(batch, reply) => {
                            if self.input.ended.load(Ordering::Acquire) { return Err(invalid("media upload ended before result acknowledgement")); }
                            if batch.schema() != self.schema { return Err(invalid("invalid media result schema")); }
                            let exhausted = {
                                let mut protocol = self.input.protocol();
                                protocol.publish().map_err(invalid)?;
                                !protocol.can_publish()
                            };
                            if exhausted {
                                self.policy.stats().credit_started.get_or_insert_with(Instant::now);
                            }
                            // One backend batch is one credit. Do not let the
                            // encoder silently split it into multiple ACK units.
                            // The owning endpoint enforces result message limits.
                            self.encoded = Some(encode_batch(batch)?);
                            let _ = reply.send(Ok(()));
                        },
                        Command::Metadata(bytes, reply) => {
                            let _ = reply.send(Ok(()));
                            return Ok(Some(FlightData { app_metadata: bytes, ..Default::default() }));
                        },
                        Command::Drain(reply) => {
                            if !self.input.protocol().drained() {
                                self.input.draining.store(true, Ordering::Release);
                                self.policy.stats().credit_started.get_or_insert_with(Instant::now);
                            }
                            self.drain = Some(reply);
                        },
                        Command::Complete => { self.input.protocol().finish().map_err(invalid)?; return Ok(None); },
                    }
                },
            }
        }
    }
}

/// Consume the upload stream independently of the response: validate each row,
/// account acknowledgements, and write stream bytes to the spool. Any failure
/// fails the exchange, which the driver then reports.
async fn pump_input(
    mut input: FlightDataDecoder,
    state: Arc<InputState>,
    spool: Arc<Spool>,
    policy: Arc<Policy>,
    life: Arc<Lifetime>,
) {
    let result: Result<(), Status> = async {
        loop {
            let frame = tokio::select! { biased;
                _ = life.cancelled() => return Ok(()),
                frame = input.next() => frame,
            };
            let Some(frame) = frame else {
                if !state.schema_received.load(Ordering::Acquire) || !state.protocol().drained() {
                    return Err(invalid("media upload ended with outstanding work"));
                }
                state.ended.store(true, Ordering::Release);
                spool.close();
                spool.wake.notify_one();
                return Ok(());
            };
            match frame.map_err(invalid)?.payload {
                DecodedPayload::Schema(schema)
                    if !state.schema_received.load(Ordering::Acquire)
                        && schema.as_ref() == &input_schema() =>
                {
                    state.schema_received.store(true, Ordering::Release);
                }
                DecodedPayload::RecordBatch(batch)
                    if state.schema_received.load(Ordering::Acquire) =>
                {
                    if let Some((offset, next)) = receive(&state, &policy, &batch)? {
                        // File I/O never runs on the Flight runtime: a slow
                        // disk delays only this exchange's input.
                        let spool = spool.clone();
                        tokio::task::spawn_blocking(move || {
                            let values = batch
                                .column(1)
                                .as_any()
                                .downcast_ref::<LargeBinaryArray>()
                                .unwrap();
                            spool.write(offset, values.value(0), next)
                        })
                        .await
                        .map_err(|error| {
                            Status::internal(format!("media spool writer failed: {error}"))
                        })??;
                    }
                }
                _ => return Err(invalid("invalid media input schema/message")),
            }
            // Schema, acknowledgements and bytes can each unblock the driver.
            spool.wake.notify_one();
        }
    }
    .await;
    if let Err(error) = result {
        life.fail(error);
    }
}

/// Account one upload row; returns the offset when it carries stream bytes
/// to write to the spool, and whether they are the stream's next bytes.
fn receive(
    state: &InputState,
    policy: &Policy,
    batch: &RecordBatch,
) -> Result<Option<(u64, bool)>, Status> {
    if batch.schema().as_ref() != &input_schema()
        || batch.num_rows() != 1
        || batch.columns().iter().any(|a| a.null_count() != 0)
    {
        return Err(invalid("invalid media byte-frame batch"));
    }
    let offsets = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let values = batch
        .column(1)
        .as_any()
        .downcast_ref::<LargeBinaryArray>()
        .unwrap();
    let offset = offsets.value(0);
    let data = values.value(0);
    // Exact logical byte count of the fixed one-row int64 + large_binary
    // upload (validity has no nulls).
    let bytes = data
        .len()
        .checked_add(16)
        .ok_or_else(|| invalid("media upload size overflow"))?;
    if bytes > policy.max_upload_bytes.load(Ordering::Relaxed) {
        return Err(invalid("invalid media byte frame: upload exceeds limit"));
    }
    let (received, drained) = {
        let mut protocol = state.protocol();
        let received = protocol.receive(offset, data).map_err(invalid)?;
        (received, protocol.drained())
    };
    let mut stats = policy.stats();
    stats.input_rows += 1;
    stats.input_bytes += bytes as u64;
    match received {
        Received::Stale => stats.stale_bytes += data.len() as u64,
        Received::Acknowledgement => {
            if let Some(started) = stats.credit_started.take() {
                stats.credit_waits += 1;
                stats.credit_wait_s += started.elapsed().as_secs_f64();
                if state.draining.load(Ordering::Acquire) && !drained {
                    stats.credit_started = Some(Instant::now());
                }
            }
        }
        Received::Data => {}
    }
    Ok((received != Received::Acknowledgement)
        .then_some((offset as u64, received == Received::Data)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_flight::encode::FlightDataEncoderBuilder;
    use std::time::Duration;

    type Fixture = (
        MediaExchange,
        BoxStream<'static, Result<FlightData, Status>>,
        mpsc::Sender<FlightData>,
    );
    fn fixture() -> Fixture {
        fixture_size(READ_SIZE as u64)
    }

    /// An exchange whose client offered range pulls (a local source).
    fn ranged_fixture(size: u64) -> Fixture {
        let fixture = fixture_size(size);
        fixture.0.accept_ranges();
        fixture
    }

    fn fixture_size(size: u64) -> Fixture {
        let (exchange, driver) =
            MediaExchange::new(size, 1, Arc::new(input_schema()), CancellationToken::new())
                .unwrap();
        // An opened decoder has demanded the first byte.
        exchange.spool.lock().furthest = 1;
        let (sender, receiver) = mpsc::channel(4);
        let schema: FlightData =
            SchemaAsIpc::new(&input_schema(), &ipc::writer::IpcWriteOptions::default()).into();
        let input = futures::stream::once(async { Ok(schema) })
            .chain(futures::stream::unfold(receiver, |mut receiver| async {
                receiver.recv().await.map(|frame| (Ok(frame), receiver))
            }));
        (exchange, driver.into_stream(input), sender)
    }

    fn pattern(offset: u64, length: usize) -> Vec<u8> {
        (offset..offset + length as u64)
            .map(|at| (at % 251) as u8)
            .collect()
    }

    fn frame(offset: i64, data: &[u8]) -> FlightData {
        let batch = RecordBatch::try_new(
            Arc::new(input_schema()),
            vec![
                Arc::new(Int64Array::from(vec![offset])),
                Arc::new(LargeBinaryArray::from(vec![data])),
            ],
        )
        .unwrap();
        encode_batch(batch).unwrap().next().unwrap()
    }

    /// `(Some(offset), until)` for a stream directive, `(None, until)` for a grant.
    fn directive(frame: &FlightData) -> Option<(Option<u64>, u64)> {
        if frame.app_metadata.is_empty() {
            return None;
        }
        let value: serde_json::Value = serde_json::from_slice(&frame.app_metadata).unwrap();
        let until = value["until"].as_u64();
        match value["type"].as_str() {
            Some("stream") => Some((value["offset"].as_u64(), until.unwrap())),
            Some("grant") => Some((None, until.unwrap())),
            _ => None,
        }
    }

    /// The next stream directive or grant, skipping the schema and other frames.
    async fn next_directive(
        stream: &mut BoxStream<'static, Result<FlightData, Status>>,
    ) -> (Option<u64>, u64) {
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(5), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            if let Some(directive) = directive(&frame) {
                return directive;
            }
        }
    }

    #[test]
    fn spool_reservations_bound_aggregate_disk_and_release_on_drop() {
        let pool: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let free = SPOOL_FLOOR + 100;
        let first = Reservation::acquire(pool, Some(free), 60).unwrap();
        // A second source would overcommit the disk together with the first.
        let error = Reservation::acquire(pool, Some(free), 60).err().unwrap();
        assert_eq!(error.code(), tonic::Code::ResourceExhausted);
        let second = Reservation::acquire(pool, Some(free), 40).unwrap();
        assert_eq!(pool.load(Ordering::Relaxed), 100);
        drop(first);
        assert_eq!(pool.load(Ordering::Relaxed), 40);
        let third = Reservation::acquire(pool, Some(free), 60).unwrap();
        drop((second, third));
        assert_eq!(pool.load(Ordering::Relaxed), 0);
        // Unknown free space (non-Unix) never refuses.
        drop(Reservation::acquire(pool, None, u64::MAX / 2).unwrap());
        assert!(spool_available().is_some_and(|bytes| bytes > 0));
    }

    #[test]
    fn exchange_refuses_a_source_larger_than_the_spool_filesystem() {
        let size = i64::MAX as u64;
        let error = MediaExchange::new(size, 1, Arc::new(input_schema()), CancellationToken::new())
            .err()
            .unwrap();
        assert_eq!(error.code(), tonic::Code::ResourceExhausted);
    }

    #[test]
    fn spool_coverage_merges_adjacent_and_overlapping_ranges() {
        let mut state = SpoolState::default();
        state.insert(10, 20);
        state.insert(30, 40);
        assert_eq!(state.covered_end(15), Some(20));
        assert_eq!(state.covered_end(20), None);
        assert_eq!(state.covered_end(5), None);
        state.insert(20, 30);
        assert_eq!(state.covered, vec![(10, 40)]);
        state.insert(0, 12);
        state.insert(45, 50);
        state.insert(38, 46);
        assert_eq!(state.covered, vec![(0, 50)]);
    }

    #[tokio::test]
    async fn push_starts_on_the_first_decoder_read_not_before() {
        let (exchange, driver) =
            MediaExchange::new(1024, 1, Arc::new(input_schema()), CancellationToken::new())
                .unwrap();
        let (sender, receiver) = mpsc::channel(4);
        let schema: FlightData =
            SchemaAsIpc::new(&input_schema(), &ipc::writer::IpcWriteOptions::default()).into();
        sender.send(schema).await.unwrap();
        let input = futures::stream::unfold(receiver, |mut receiver| async {
            receiver.recv().await.map(|frame| (Ok(frame), receiver))
        });
        let mut stream = driver.into_stream(input);
        stream.next().await.unwrap().unwrap(); // Output schema.
        assert!(
            tokio::time::timeout(Duration::from_millis(50), stream.next())
                .await
                .is_err(),
            "no directive before any decoder demand"
        );
        let source = exchange.clone();
        let read = tokio::spawn(async move { source.read_at(0, 4).await });
        assert_eq!(next_directive(&mut stream).await, (Some(0), 1024));
        sender.send(frame(0, &pattern(0, 1024))).await.unwrap();
        let driver = tokio::spawn(async move { while stream.next().await.is_some() {} });
        assert_eq!(&read.await.unwrap().unwrap()[..], &pattern(0, 4)[..]);
        exchange.fail(Status::cancelled("done"));
        driver.await.unwrap();
    }

    #[tokio::test]
    async fn uploads_are_consumed_while_responses_are_not_polled() {
        // An HTTP/2 intermediary may stop forwarding responses while it waits
        // for upload capacity. The server must keep consuming uploads anyway.
        let (exchange, mut stream, sender) = fixture_size(1024);
        next_directive(&mut stream).await;
        // From here on the response stream is never polled again.
        sender.send(frame(0, &pattern(0, 1024))).await.unwrap();
        let bytes = tokio::time::timeout(Duration::from_secs(2), exchange.read_at(0, 1024))
            .await
            .expect("uploads must progress without response polling")
            .unwrap();
        assert_eq!(&bytes[..], &pattern(0, 1024)[..]);
        assert_eq!(exchange.statistics().input_rows, 1);
        drop(stream);
    }

    #[tokio::test]
    async fn invalid_upload_fails_the_exchange_with_its_own_status() {
        let (exchange, mut stream, sender) = fixture_size(1024);
        next_directive(&mut stream).await;
        sender.send(frame(-2, b"x")).await.unwrap();
        let error = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(
            error.message().contains("invalid media byte frame"),
            "{error}"
        );
        assert!(exchange.read_at(0, 1).await.is_err());
    }

    #[tokio::test]
    async fn pushed_bytes_serve_reads_without_range_requests() {
        let size = 6 * 1024 * 1024 + 7;
        let (exchange, mut stream, sender) = fixture_size(size);
        assert_eq!(next_directive(&mut stream).await, (Some(0), size));
        let driver = tokio::spawn(async move {
            // Drain response output and assert no further directive; pump_input consumes input independently.
            while let Some(frame) = stream.next().await {
                if let Ok(frame) = frame {
                    assert!(directive(&frame).is_none());
                }
            }
        });
        for offset in (0..size).step_by(READ_SIZE) {
            let length = (size - offset).min(READ_SIZE as u64) as usize;
            sender
                .send(frame(offset as i64, &pattern(offset, length)))
                .await
                .unwrap();
        }
        let head = tokio::time::timeout(Duration::from_secs(5), exchange.read_at(0, usize::MAX))
            .await
            .unwrap()
            .unwrap();
        assert!(!head.is_empty() && head.len() <= READAHEAD);
        assert_eq!(&head[..], &pattern(0, head.len())[..]);
        let tail = tokio::time::timeout(Duration::from_secs(5), exchange.read_at(size - 7, 100))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&tail[..], &pattern(size - 7, 7)[..]);
        let stats = exchange.statistics();
        assert_eq!(
            stats.input_bytes,
            size + 16 * size.div_ceil(READ_SIZE as u64)
        );
        assert_eq!(stats.repositions, 0);
        exchange.fail(Status::cancelled("done"));
        driver.await.unwrap();
    }

    #[tokio::test]
    async fn waiting_read_returns_the_received_prefix_as_soon_as_it_arrives() {
        let (exchange, mut stream, sender) = fixture_size(1024);
        next_directive(&mut stream).await;
        let driver = tokio::spawn(async move { while stream.next().await.is_some() {} });
        let source = exchange.clone();
        let read = tokio::spawn(async move { source.read_at(0, 1024).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!read.is_finished());
        sender.send(frame(0, &pattern(0, 100))).await.unwrap();
        let bytes = tokio::time::timeout(Duration::from_secs(1), read)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(&bytes[..], &pattern(0, 100)[..]);
        assert_eq!(exchange.statistics().source_reads, 1);
        exchange.fail(Status::cancelled("done"));
        driver.await.unwrap();
    }

    #[tokio::test]
    async fn source_waits_count_while_waiting_and_when_the_read_is_dropped() {
        let (exchange, _stream, _sender) = fixture_size(PUSH_AHEAD);
        // No bytes ever arrive, like a stalled upload.
        let waiting = exchange.clone();
        let read = tokio::spawn(async move { waiting.read_at(0, 10).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let during = exchange.statistics();
        assert_eq!(during.source_reads, 1);
        assert!(
            during.source_wait_s > 0.0,
            "a blocked read is visible while it waits"
        );
        // A deadline or cancellation drops the read instead of letting it return.
        read.abort();
        let _ = read.await;
        let after = exchange.statistics();
        assert_eq!(after.source_reads, 1);
        assert!(after.source_wait_s >= during.source_wait_s);
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn demand_extends_the_grant_and_far_reads_reposition_once() {
        let size = 4 * PUSH_AHEAD;
        let (exchange, mut stream, sender) = fixture_size(size);
        assert_eq!(next_directive(&mut stream).await, (Some(0), PUSH_AHEAD));
        // A read inside the stream's reach extends the grant, not the position.
        let near = exchange.clone();
        let near = tokio::spawn(async move { near.read_at(PUSH_AHEAD / 2, 10).await });
        assert_eq!(
            next_directive(&mut stream).await,
            (None, PUSH_AHEAD / 2 + 10 + PUSH_AHEAD)
        );
        // A read far beyond the stream repositions it exactly once.
        let far = exchange.clone();
        let far = tokio::spawn(async move { far.read_at(3 * PUSH_AHEAD, 10).await });
        let (offset, until) = next_directive(&mut stream).await;
        assert_eq!((offset, until), (Some(3 * PUSH_AHEAD), size));
        let offset = 3 * PUSH_AHEAD;
        // Frames of the redirected stream are counted as stale.
        sender.send(frame(0, b"stale")).await.unwrap();
        sender
            .send(frame(offset as i64, &pattern(offset, 10)))
            .await
            .unwrap();
        let driver = tokio::spawn(async move {
            while let Some(frame) = stream.next().await {
                if let Ok(frame) = frame {
                    // No second reposition while the first is outstanding.
                    assert!(directive(&frame).is_none_or(|(at, _)| at != Some(3 * PUSH_AHEAD)));
                }
            }
        });
        let bytes = tokio::time::timeout(Duration::from_secs(1), far)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(&bytes[..], &pattern(offset, 10)[..]);
        let stats = exchange.statistics();
        // The far read repositioned once; the still-waiting near read may then
        // legitimately reposition back behind it.
        assert!((1..=2).contains(&stats.repositions));
        assert_eq!(stats.stale_bytes, 5);
        exchange.fail(Status::cancelled("done"));
        assert!(near.await.unwrap().is_err());
        driver.await.unwrap();
    }

    /// The next `stream`, `grant` or `range` directive as (type, offset, until).
    async fn next_control(
        stream: &mut BoxStream<'static, Result<FlightData, Status>>,
    ) -> (String, Option<u64>, u64) {
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(5), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            if frame.app_metadata.is_empty() {
                continue;
            }
            let value: serde_json::Value = serde_json::from_slice(&frame.app_metadata).unwrap();
            let kind = value["type"].as_str().unwrap().to_string();
            if ["stream", "grant", "range"].contains(&kind.as_str()) {
                return (
                    kind,
                    value["offset"].as_u64(),
                    value["until"].as_u64().unwrap(),
                );
            }
        }
    }

    async fn push_range(sender: &mpsc::Sender<FlightData>, start: u64, end: u64) {
        let mut offset = start;
        while offset < end {
            let length = (end - offset).min(READ_SIZE as u64) as usize;
            sender
                .send(frame(offset as i64, &pattern(offset, length)))
                .await
                .unwrap();
            offset += length as u64;
        }
    }

    #[tokio::test]
    async fn advised_ranges_replace_the_sequential_push_and_queue_ahead() {
        const MIB: u64 = 1024 * 1024;
        let size = 64 * MIB;
        let (exchange, mut stream, sender) = ranged_fixture(size);
        // The header phase follows demand within a short reach.
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(0), HEADER_REACH)
        );
        push_range(&sender, 0, MIB).await;
        let header = exchange.read_at(0, 1024).await.unwrap();
        assert_eq!(&header[..], &pattern(0, 1024)[..]);
        // Advice redirects onto the first uncovered span and queues the rest.
        let plan = [
            (10 * MIB, 11 * MIB),
            (20 * MIB, 21 * MIB),
            (11 * MIB, 11 * MIB + 10),
        ];
        exchange.advise(Some(&plan));
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(10 * MIB), 11 * MIB + 10)
        );
        assert_eq!(
            next_control(&mut stream).await,
            ("range".into(), Some(20 * MIB), 21 * MIB)
        );
        push_range(&sender, 10 * MIB, 11 * MIB + 10).await;
        push_range(&sender, 20 * MIB, 21 * MIB).await;
        for at in [10 * MIB, 21 * MIB - 5] {
            let bytes = exchange.read_at(at, 5).await.unwrap();
            assert_eq!(&bytes[..], &pattern(at, 5)[..]);
        }
        // Advice extends the tail when its span continues it.
        exchange.advise(Some(&[(21 * MIB + 100, 22 * MIB), (40 * MIB, 41 * MIB)]));
        assert_eq!(
            next_control(&mut stream).await,
            ("grant".into(), None, 22 * MIB)
        );
        assert_eq!(
            next_control(&mut stream).await,
            ("range".into(), Some(40 * MIB), 41 * MIB)
        );
        // A span the issued ranges already cover needs no directive of its own.
        exchange.advise(Some(&[
            (40 * MIB + 10, 40 * MIB + 20),
            (50 * MIB, 51 * MIB),
        ]));
        assert_eq!(
            next_control(&mut stream).await,
            ("range".into(), Some(50 * MIB), 51 * MIB)
        );
        // An unplanned read repositions there and re-issues the plan after it.
        let far = exchange.clone();
        let far = tokio::spawn(async move { far.read_at(30 * MIB, 10).await });
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(30 * MIB), 30 * MIB + ADVISED_SPAN)
        );
        assert_eq!(
            next_control(&mut stream).await,
            ("range".into(), Some(40 * MIB), 41 * MIB)
        );
        assert_eq!(
            next_control(&mut stream).await,
            ("range".into(), Some(50 * MIB), 51 * MIB)
        );
        push_range(&sender, 30 * MIB, 30 * MIB + MIB).await;
        assert_eq!(&far.await.unwrap().unwrap()[..], &pattern(30 * MIB, 10)[..]);
        // Bytes of a redirected range still land: none that arrive are lost.
        push_range(&sender, 21 * MIB, 21 * MIB + 5).await;
        while exchange.spool.lock().covered_end(21 * MIB).is_none() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let late = exchange.read_at(21 * MIB, 5).await.unwrap();
        assert_eq!(&late[..], &pattern(21 * MIB, 5)[..]);
        // A read just past the last range, with nothing planned after it,
        // extends that range by a sliding window rather than repositioning.
        let stats = exchange.statistics();
        let next = exchange.clone();
        let next = tokio::spawn(async move { next.read_at(51 * MIB + 7, 3).await });
        assert_eq!(
            next_control(&mut stream).await,
            (
                "grant".into(),
                None,
                (51 * MIB + 7 + ADVISED_LEAD).min(size)
            )
        );
        push_range(&sender, 50 * MIB, 52 * MIB).await;
        assert_eq!(
            &next.await.unwrap().unwrap()[..],
            &pattern(51 * MIB + 7, 3)[..]
        );
        assert_eq!(exchange.statistics().repositions, stats.repositions);
        // Ending advice returns to demand: a far read beyond reach repositions.
        exchange.advise(None);
        assert!(exchange.statistics().input_bytes < size / 4);
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn advised_lead_bounds_how_far_ahead_ranges_are_issued() {
        const MIB: u64 = 1024 * 1024;
        let size = 512 * MIB;
        let (exchange, mut stream, sender) = ranged_fixture(size);
        next_control(&mut stream).await;
        let plan: Vec<_> = (1..100).map(|k| (k * 4 * MIB, k * 4 * MIB + MIB)).collect();
        exchange.advise(Some(&plan));
        let mut issued = vec![next_control(&mut stream).await];
        while let Ok(control) =
            tokio::time::timeout(Duration::from_millis(200), next_control(&mut stream)).await
        {
            issued.push(control);
        }
        // 1 MiB spans: the 32 MiB lead admits 32 of them, not all 99.
        assert_eq!(issued.len() as u64, ADVISED_LEAD / MIB);
        assert_eq!(issued[0], ("stream".into(), Some(4 * MIB), 5 * MIB));
        assert!(issued[1..].iter().all(|(kind, _, _)| kind == "range"));
        // Arrivals free lead for the next span.
        push_range(&sender, 4 * MIB, 5 * MIB).await;
        let k = ADVISED_LEAD / MIB + 1;
        assert_eq!(
            next_control(&mut stream).await,
            ("range".into(), Some(k * 4 * MIB), k * 4 * MIB + MIB)
        );
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn a_long_advised_span_is_issued_a_lead_at_a_time() {
        const MIB: u64 = 1024 * 1024;
        let size = 512 * MIB;
        let (exchange, mut stream, sender) = ranged_fixture(size);
        next_control(&mut stream).await;
        exchange.advise(Some(&[(4 * MIB, 200 * MIB), (300 * MIB, 301 * MIB)]));
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(4 * MIB), 4 * MIB + ADVISED_LEAD)
        );
        // Nothing more while the lead is outstanding: a far read can still
        // reposition instead of waiting behind the rest of the span.
        assert!(
            tokio::time::timeout(Duration::from_millis(200), next_control(&mut stream))
                .await
                .is_err()
        );
        // Arrivals free lead: the next piece extends the range by at most a lead.
        push_range(&sender, 4 * MIB, 12 * MIB).await;
        assert_eq!(
            next_control(&mut stream).await,
            ("grant".into(), None, 4 * MIB + 2 * ADVISED_LEAD)
        );
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn advice_needs_a_client_that_offered_ranges() {
        const MIB: u64 = 1024 * 1024;
        let (exchange, mut stream, _sender) = fixture_size(64 * MIB);
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(0), 64 * MIB)
        );
        exchange.advise(Some(&[(10 * MIB, 11 * MIB), (40 * MIB, 41 * MIB)]));
        assert!(
            tokio::time::timeout(Duration::from_millis(200), next_control(&mut stream))
                .await
                .is_err(),
            "advice for a remote client source changed the push"
        );
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn a_far_header_read_repositions_when_ranges_are_offered() {
        const MIB: u64 = 1024 * 1024;
        let size = 64 * MIB;
        let (exchange, mut stream, sender) = ranged_fixture(size);
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(0), HEADER_REACH)
        );
        push_range(&sender, 0, 3 * MIB).await;
        // A read near the received bytes is served by the push.
        let near = exchange.read_at(2 * MIB, 10).await.unwrap();
        assert_eq!(&near[..], &pattern(2 * MIB, 10)[..]);
        // A trailing index far past them is read where it lies.
        let far = exchange.clone();
        let far = tokio::spawn(async move { far.read_at(60 * MIB, 10).await });
        let mut control = next_control(&mut stream).await;
        while control.0 == "grant" {
            control = next_control(&mut stream).await;
        }
        assert_eq!(
            control,
            ("stream".into(), Some(60 * MIB), 60 * MIB + HEADER_REACH)
        );
        push_range(&sender, 60 * MIB, 61 * MIB).await;
        assert_eq!(&far.await.unwrap().unwrap()[..], &pattern(60 * MIB, 10)[..]);
        assert_eq!(exchange.statistics().repositions, 1);
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn dense_first_advice_leaves_the_push_alone() {
        const MIB: u64 = 1024 * 1024;
        let size = 64 * MIB;
        let (exchange, mut stream, _sender) = ranged_fixture(size);
        next_control(&mut stream).await;
        // Spans covering most of the bytes between them gain nothing: the push
        // takes the source back with its full reach, and advice is not counted.
        exchange.advise(Some(&[(10 * MIB, 19 * MIB), (20 * MIB, 30 * MIB)]));
        assert_eq!(
            next_control(&mut stream).await,
            ("grant".into(), None, size)
        );
        assert!(exchange.spool.lock().plan.is_none());
        assert_eq!(exchange.statistics().advised_spans, 0);
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn ending_advice_restores_the_full_push() {
        const MIB: u64 = 1024 * 1024;
        let size = 512 * MIB;
        let (exchange, mut stream, _sender) = ranged_fixture(size);
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(0), HEADER_REACH)
        );
        // A sequential decoder announces that no advice will come.
        exchange.advise(None);
        assert_eq!(
            next_control(&mut stream).await,
            ("grant".into(), None, PUSH_AHEAD)
        );
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn advice_inside_the_push_continues_it_without_a_redirect() {
        const MIB: u64 = 1024 * 1024;
        let (exchange, mut stream, _sender) = ranged_fixture(64 * MIB);
        assert_eq!(
            next_control(&mut stream).await,
            ("stream".into(), Some(0), HEADER_REACH)
        );
        // The first span starts inside the bytes the push already carries.
        exchange.advise(Some(&[(MIB, 2 * MIB), (20 * MIB, 21 * MIB)]));
        assert_eq!(
            next_control(&mut stream).await,
            ("range".into(), Some(20 * MIB), 21 * MIB)
        );
        assert_eq!(exchange.statistics().repositions, 0);
        exchange.fail(Status::cancelled("done"));
    }

    #[tokio::test]
    async fn upload_end_fails_reads_that_can_never_be_served() {
        let (exchange, mut stream, sender) = fixture_size(1024);
        next_directive(&mut stream).await;
        let source = exchange.clone();
        let read = tokio::spawn(async move { source.read_at(0, 10).await });
        drop(sender);
        let driver = tokio::spawn(async move { while stream.next().await.is_some() {} });
        let error = tokio::time::timeout(Duration::from_secs(1), read)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(error.message().contains("upload ended"));
        exchange.fail(Status::cancelled("done"));
        driver.await.unwrap();
    }

    #[tokio::test]
    async fn failure_wakes_waiting_decoder_reads() {
        let (exchange, mut stream, _sender) = fixture_size(12 * 1024 * 1024);
        next_directive(&mut stream).await;
        let first = exchange.clone();
        let first = tokio::spawn(async move { first.read_at(0, 5 * 1024 * 1024).await });
        let second = exchange.clone();
        let second = tokio::spawn(async move { second.read_at(6 * 1024 * 1024, 10).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        exchange.fail(Status::data_loss("source failed during decoder refill"));
        for read in [first, second] {
            let error = tokio::time::timeout(Duration::from_secs(1), read)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err();
            assert_eq!(error.code(), tonic::Code::DataLoss);
        }
    }

    #[tokio::test]
    async fn received_tail_does_not_wait_for_an_unrelated_gap() {
        let (exchange, mut stream, _sender) = fixture_size(12 * 1024 * 1024);
        next_directive(&mut stream).await;
        exchange
            .spool
            .write(10 * 1024 * 1024, b"tail", true)
            .unwrap();
        let active = exchange.clone();
        let active = tokio::spawn(async move { active.read_at(0, READAHEAD).await });
        let received = tokio::time::timeout(
            Duration::from_millis(100),
            exchange.read_at(10 * 1024 * 1024, 4),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(&received[..], b"tail");
        exchange.fail(Status::cancelled("done"));
        assert!(active.await.unwrap().is_err());
        assert!(exchange.read_at(10 * 1024 * 1024, 4).await.is_err());
    }

    #[tokio::test]
    async fn received_reads_do_not_bypass_deadline() {
        let (exchange, _stream, _sender) = fixture();
        exchange.spool.write(0, b"received", true).unwrap();
        exchange.configure(Duration::ZERO, READ_SIZE).unwrap();
        assert_eq!(
            exchange.read_at(0, 1).await.unwrap_err().code(),
            tonic::Code::DeadlineExceeded
        );
    }

    #[tokio::test]
    async fn backend_failure_does_not_cancel_ingress_parent() {
        let parent = CancellationToken::new();
        let (exchange, driver) =
            MediaExchange::new(10, 1, Arc::new(input_schema()), parent.clone()).unwrap();
        let mut output = driver.into_stream(futures::stream::pending());
        exchange.fail(Status::data_loss("decoder failed"));
        assert!(!parent.is_cancelled());
        assert_eq!(
            output.next().await.unwrap().unwrap_err().code(),
            tonic::Code::DataLoss
        );
        assert!(!parent.is_cancelled());
    }

    #[tokio::test]
    async fn configured_deadline_wakes_pending_source_without_driver_polling() {
        let (exchange, mut stream, _sender) = fixture();
        next_directive(&mut stream).await;
        let source = exchange.clone();
        let read = tokio::spawn(async move { source.read_at(0, 10).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        exchange.configure(Duration::ZERO, READ_SIZE + 32).unwrap();
        // Do not poll the response stream: backend retirement must not depend
        // on a downstream consumer accepting another outgoing message.
        let error = tokio::time::timeout(Duration::from_secs(1), read)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(
            stream.next().await.unwrap().unwrap_err().code(),
            tonic::Code::DeadlineExceeded
        );
        let stats = exchange.statistics();
        assert_eq!(stats.source_reads, 1);
        assert!(stats.source_wait_s > 0.0);
        assert_eq!(stats.input_rows, 0);
    }

    #[tokio::test]
    async fn configured_deadline_wakes_missing_credit_without_driver_polling() {
        let (exchange, mut stream, _sender) = fixture();
        next_directive(&mut stream).await;
        let source = exchange.clone();
        let backend = tokio::spawn(async move {
            source
                .write_batch(
                    RecordBatch::try_new(
                        Arc::new(input_schema()),
                        vec![
                            Arc::new(Int64Array::from(vec![0])),
                            Arc::new(LargeBinaryArray::from(vec![&b"test"[..]])),
                        ],
                    )
                    .unwrap(),
                )
                .await?;
            source.finish().await
        });
        stream.next().await.unwrap().unwrap(); // Result published, no ACK.
        exchange.configure(Duration::ZERO, READ_SIZE + 32).unwrap();
        let error = tokio::time::timeout(Duration::from_secs(1), backend)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
        let stats = exchange.statistics();
        assert_eq!(stats.credit_waits, 1);
        assert!(stats.credit_wait_s > 0.0);
    }

    #[tokio::test]
    async fn deployment_upload_limit_cannot_be_relaxed() {
        let (exchange, mut stream, sender) = fixture();
        exchange.configure(Duration::from_secs(10), 17).unwrap();
        exchange
            .configure(Duration::from_secs(20), READ_SIZE + 32)
            .unwrap();
        next_directive(&mut stream).await;
        let source = exchange.clone();
        let read = tokio::spawn(async move { source.read_at(0, 10).await });
        sender.send(frame(0, b"xx")).await.unwrap();
        assert!(stream
            .next()
            .await
            .unwrap()
            .unwrap_err()
            .message()
            .contains("upload exceeds limit"));
        assert!(read.await.unwrap().is_err());
    }

    #[tokio::test]
    async fn backend_failure_wakes_pending_source_read_and_rpc() {
        let (exchange, mut stream, _sender) = fixture();
        next_directive(&mut stream).await;
        let source = exchange.clone();
        let read = tokio::spawn(async move { source.read_at(0, 10).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        exchange.fail(Status::data_loss("backend failed while source pending"));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap_err()
                .code(),
            tonic::Code::DataLoss
        );
        assert_eq!(
            read.await.unwrap().unwrap_err().code(),
            tonic::Code::DataLoss
        );
    }

    #[tokio::test]
    async fn credit_drain_is_not_successful_backend_completion() {
        let (exchange, stream, _sender) = fixture();
        let backend = async {
            exchange.finish().await.unwrap();
            exchange.fail(Status::data_loss("failure during backend finalization"));
        };
        let (_, output) = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(backend, stream.try_collect::<Vec<_>>())
        })
        .await
        .unwrap();
        assert_eq!(output.unwrap_err().code(), tonic::Code::DataLoss);
    }

    #[tokio::test]
    async fn retained_source_does_not_keep_abandoned_exchange_alive() {
        let (exchange, mut stream, _sender) = fixture();
        next_directive(&mut stream).await;
        let source = exchange.clone();
        let read = tokio::spawn(async move { source.read_at(0, 10).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(stream);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), read)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err()
                .code(),
            tonic::Code::Cancelled
        );
        assert!(exchange.read_at(0, 1).await.is_err());
    }

    #[tokio::test]
    async fn complete_after_credit_drain_can_follow_clean_upload_eof() {
        let (exchange, stream, sender) = fixture();
        drop(sender);
        let backend = async {
            exchange.finish().await.unwrap();
            exchange.complete().await.unwrap();
        };
        let (_, output) = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(backend, stream.try_collect::<Vec<_>>())
        })
        .await
        .unwrap();
        let frames = output.unwrap();
        // Output schema plus at most the opening stream directive; no fabricated row.
        assert_eq!(
            frames.iter().filter(|f| f.app_metadata.is_empty()).count(),
            1
        );
    }

    #[tokio::test]
    async fn large_result_preserves_one_batch_one_ack() {
        let (exchange, mut stream, sender) = fixture();
        let data = vec![42_u8; 1024 * 1024];
        let batch = RecordBatch::try_new(
            Arc::new(input_schema()),
            vec![
                Arc::new(Int64Array::from(vec![0, 1, 2, 3])),
                Arc::new(LargeBinaryArray::from(vec![data.as_slice(); 4])),
            ],
        )
        .unwrap();
        let backend = tokio::spawn(async move {
            exchange.write_batch(batch).await.unwrap();
            exchange.finish().await.unwrap();
            exchange.complete().await.unwrap();
        });
        stream.next().await.unwrap().unwrap(); // schema
        let frame = loop {
            let frame = stream.next().await.unwrap().unwrap();
            if frame.app_metadata.is_empty() {
                break frame;
            }
        };
        let message = ipc::root_as_message(&frame.data_header).unwrap();
        assert_eq!(message.header_as_record_batch().unwrap().length(), 4);
        let ack = RecordBatch::try_new(
            Arc::new(input_schema()),
            vec![
                Arc::new(Int64Array::from(vec![-1])),
                Arc::new(LargeBinaryArray::from(vec![&b""[..]])),
            ],
        )
        .unwrap();
        let mut encoded = FlightDataEncoderBuilder::new()
            .with_schema(Arc::new(input_schema()))
            .build(futures::stream::once(async { Ok(ack) }));
        encoded.next().await.unwrap().unwrap(); // schema already sent by fixture
        while let Some(frame) = encoded.next().await {
            sender.send(frame.unwrap()).await.unwrap();
        }
        assert!(tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .unwrap()
            .is_none());
        backend.await.unwrap();
    }
}
