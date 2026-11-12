//! Several decoders over one video. Each lane owns a decoder and an encoder on
//! its own native thread and samples contiguous chunks of the grid; the reader
//! returns the chunks' rows in grid order. A chunk is a `VideoSampler` over a
//! sub-range, so rows are those of one sampler over the whole grid.
//!
//! Lane threads never call into Python, hold the reader's state lock or touch
//! another lane's decoder. Stopping `Lanes` joins them; dropping only signals.

use crate::media_decoder::{Error, Result};
use crate::media_grid_core::{grid_index_span, window_count};
use crate::media_video_decoder::VideoDecoder;
use crate::media_video_policy::{LANE_CHUNK_ROWS, LANE_CHUNK_SPAN_S};
use crate::media_video_sampling::{Sample, SamplingOptions, VideoSampler};
use crate::media_video_sessions::{Pool, Released, Session};
use pyo3::PyErr;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// How long a waiting lane or reader sleeps before rechecking cancellation,
/// which a parent token signals without waking this module's condition.
const WAIT: Duration = Duration::from_millis(20);

type OpenDecoder = dyn Fn(&CancellationToken) -> Result<VideoDecoder> + Send + Sync;

/// Opens decoders configured like the first one, each on a fresh cursor of the
/// same pinned source. A pathname or URL is never resolved again.
#[derive(Clone)]
pub(crate) struct LaneFactory {
    open: Arc<OpenDecoder>,
    stop: CancellationToken,
}

impl LaneFactory {
    pub(crate) fn new(open: Arc<OpenDecoder>, stop: CancellationToken) -> Self {
        Self { open, stop }
    }

    pub(crate) fn decoder(&self) -> Result<VideoDecoder> {
        (self.open)(&self.stop)
    }

    /// The token its decoders stop with.
    pub(crate) fn stop(&self) -> &CancellationToken {
        &self.stop
    }

    /// The same factory, its decoders also stopped by `stop`.
    fn with_stop(&self, stop: CancellationToken) -> Self {
        Self {
            open: self.open.clone(),
            stop,
        }
    }

    fn sampler(&self, options: SamplingOptions, limit: Option<usize>) -> Result<VideoSampler> {
        let retry = self.clone();
        Ok(VideoSampler::new(self.decoder()?, options)?
            .with_seek_fallback(limit, move || retry.decoder()))
    }
}

/// One row: the encoded frame (empty for a placeholder), its sample, and the
/// decode diagnostic drained after it.
pub(crate) type LaneRow = (Vec<u8>, Sample, Option<String>);

pub(crate) enum LaneError {
    Native(Error),
    Python(PyErr),
}

pub(crate) type Encoder = Box<
    dyn FnMut(&Sample, &ffmpeg_next::frame::Video) -> std::result::Result<Vec<u8>, PyErr> + Send,
>;
pub(crate) type NewEncoder = Arc<dyn Fn() -> std::result::Result<Encoder, PyErr> + Send + Sync>;

/// Contiguous chunks over the rows owed after the grid range and LIMIT.
pub(crate) fn chunks(
    options: &SamplingOptions,
    limit: Option<usize>,
    rows: i64,
) -> Vec<Range<i64>> {
    let Some(duration) = options.duration_s else {
        return Vec::new();
    };
    let (first, stop) =
        grid_index_span(window_count(duration, options.window_s), options.grid_range);
    let end = limit.map_or(stop, |limit| {
        stop.min(first.saturating_add(i64::try_from(limit).unwrap_or(i64::MAX)))
    });
    (first..end.max(first))
        .step_by(rows.max(1) as usize)
        .map(|start| start..start.saturating_add(rows).min(end))
        .collect()
}

/// Rows per chunk for a window: about a minute of media, at least a few rows.
pub(crate) fn chunk_rows(window_s: f64) -> i64 {
    ((LANE_CHUNK_SPAN_S / window_s).ceil() as i64).max(LANE_CHUNK_ROWS)
}

struct Chunk {
    range: Range<i64>,
    /// The lane sampling this chunk.
    owner: Option<usize>,
    done: bool,
    rows: VecDeque<LaneRow>,
    /// Encoded bytes of `rows`.
    bytes: usize,
    /// Its lane has returned no row yet, so it may still give the chunk back.
    fragile: bool,
    error: Option<LaneError>,
}

impl Chunk {
    fn claimed(&self) -> bool {
        self.owner.is_some() || self.done
    }
}

/// One lane's standing in the merge. Each flag is cleared at most once, and
/// only through `Merge`'s methods, which keep the counts below in step, so no
/// path can uncount a lane twice.
#[derive(Clone, Copy)]
struct Slot {
    /// It may still claim a chunk: counted in `alive`.
    claims: bool,
    /// It has neither given its chunk back nor yielded: counted in `lanes`.
    live: bool,
    /// It has not yet returned a row: counted in `opening`.
    opening: bool,
}

struct Merge {
    chunks: Vec<Chunk>,
    /// The chunk the reader is returning rows from.
    head: usize,
    /// Encoded bytes waiting in every chunk.
    buffered: usize,
    /// Every lane started, by id.
    slots: Vec<Slot>,
    /// Lanes that may still claim a chunk.
    alive: usize,
    /// Lanes started, recruited ones included, less those that gave their
    /// chunk back: lanes claim chunks below `head + 2 × lanes`.
    lanes: usize,
    /// Lanes that have not yet returned a row, so may still be opening their
    /// device. A lane is recruited only while none is: the first decoder
    /// never races its lanes for a device, and lanes join one at a time.
    opening: usize,
    /// A lane gave its chunk back for lack of capacity: no more lanes are
    /// recruited.
    short: bool,
    stopped: bool,
    #[cfg(test)]
    peak: usize,
}

impl Merge {
    /// A new lane, counted in every count; its id.
    fn join(&mut self) -> usize {
        self.slots.push(Slot {
            claims: true,
            live: true,
            opening: true,
        });
        self.alive += 1;
        self.lanes += 1;
        self.opening += 1;
        self.slots.len() - 1
    }

    fn slot(&mut self, lane: usize) -> Option<&mut Slot> {
        self.slots.get_mut(lane)
    }

    /// The lane claims no more chunks.
    fn uncount(&mut self, lane: usize) {
        if self
            .slot(lane)
            .is_some_and(|slot| std::mem::take(&mut slot.claims))
        {
            self.alive -= 1;
        }
    }

    /// The lane gave its chunk back or yielded: it is no lane at all.
    fn unlive(&mut self, lane: usize) {
        self.uncount(lane);
        if self
            .slot(lane)
            .is_some_and(|slot| std::mem::take(&mut slot.live))
        {
            self.lanes -= 1;
        }
    }

    /// The lane returned a row, or ended without one.
    fn opened(&mut self, lane: usize) {
        if self
            .slot(lane)
            .is_some_and(|slot| std::mem::take(&mut slot.opening))
        {
            self.opening -= 1;
        }
    }
}

struct Shared {
    merge: Mutex<Merge>,
    ready: Condvar,
    budget: usize,
    /// The end of the rows owed, where a lane that takes over stops.
    end: i64,
    stop: CancellationToken,
}

impl Shared {
    fn new(chunks: Vec<Range<i64>>, lanes: usize, budget: usize, stop: CancellationToken) -> Self {
        Self {
            end: chunks.last().map_or(0, |chunk| chunk.end),
            merge: Mutex::new(Merge {
                chunks: chunks
                    .into_iter()
                    .map(|range| Chunk {
                        range,
                        owner: None,
                        done: false,
                        rows: VecDeque::new(),
                        bytes: 0,
                        fragile: false,
                        error: None,
                    })
                    .collect(),
                head: 0,
                buffered: 0,
                slots: vec![
                    Slot {
                        claims: true,
                        live: true,
                        opening: true,
                    };
                    lanes
                ],
                alive: lanes,
                lanes,
                opening: lanes,
                short: false,
                stopped: false,
                #[cfg(test)]
                peak: 0,
            }),
            ready: Condvar::new(),
            budget,
            stop,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Merge> {
        // A lane that panicked leaves rows a reader may still return in order.
        self.merge
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn wait<'a>(&self, merge: MutexGuard<'a, Merge>) -> MutexGuard<'a, Merge> {
        match self.ready.wait_timeout(merge, WAIT) {
            Ok((merge, _)) => merge,
            Err(poisoned) => poisoned.into_inner().0,
        }
    }

    fn halted(&self, merge: &Merge) -> bool {
        merge.stopped || self.stop.is_cancelled()
    }

    /// The lowest unclaimed chunk in the window, waiting while the window is
    /// full or a chunk may still be given back. None once every chunk is
    /// claimed for good or the reader stops; the lane then no longer counts as
    /// one that may claim, before the lock is released. `fragile`: this lane
    /// may give the chunk back.
    fn claim(
        &self,
        lane: usize,
        fragile: bool,
        quit: &dyn Fn() -> bool,
    ) -> Option<(usize, Range<i64>)> {
        let mut merge = self.lock();
        loop {
            let head = merge.head;
            let next = (head..merge.chunks.len()).find(|&i| !merge.chunks[i].claimed());
            let pending = merge.chunks[head.min(merge.chunks.len())..]
                .iter()
                .any(|chunk| chunk.fragile);
            match next {
                _ if self.halted(&merge) => break,
                _ if quit() => {
                    // Yielding, not done: no longer a lane at all.
                    merge.unlive(lane);
                    break;
                }
                None if !pending => break,
                Some(i) if i < head + 2 * merge.lanes => {
                    merge.chunks[i].owner = Some(lane);
                    merge.chunks[i].fragile = fragile;
                    return Some((i, merge.chunks[i].range.clone()));
                }
                _ => merge = self.wait(merge),
            }
        }
        merge.uncount(lane);
        self.ready.notify_all();
        None
    }

    /// Give chunk `i` back from row `start` on, for another lane or, with none
    /// left, the reader itself; rows already returned stay. `short`: the lane
    /// lacked capacity, so no more lanes are recruited. The lane stops counting
    /// as one that may claim, or as a lane at all.
    fn release(&self, lane: usize, i: usize, start: i64, short: bool) {
        let mut merge = self.lock();
        if let Some(chunk) = merge.chunks.get_mut(i) {
            chunk.owner = None;
            chunk.fragile = false;
            chunk.range.start = start;
        }
        merge.unlive(lane);
        merge.short |= short;
        self.ready.notify_all();
    }

    /// Admit a row of chunk `i` while the bytes buffered stay within budget.
    /// A row is admitted alone into an empty buffer, into an empty head chunk,
    /// and while the head chunk waits for a lane, so the reader always
    /// progresses. Returns Push::Stopped when abandoned/stopped, Push::Admitted for an ordinary
    /// admission, or Push::Quit when the yielding lane gives its remaining work back.
    /// The lane's first row ends its opening, in the same critical section
    /// that offers the row to the reader. `quit`: a yielding lane's row is
    /// admitted at once, over budget, and the lane then gives the rest back.
    fn push(&self, lane: usize, i: usize, row: LaneRow, quit: &dyn Fn() -> bool) -> Push {
        let mut merge = self.lock();
        merge.opened(lane);
        let size = row.0.len();
        loop {
            if self.halted(&merge) || i >= merge.chunks.len() {
                return Push::Stopped;
            }
            let head = merge.head;
            let empty = if i == head {
                merge.chunks[i].bytes == 0
            } else {
                merge.buffered == 0
            };
            // A head chunk given back has no lane until one finishes its
            // current chunk and claims it; holding lanes back would stall.
            let orphaned = merge
                .chunks
                .get(head)
                .is_some_and(|chunk| chunk.owner.is_none() && !chunk.done);
            let quitting = quit();
            if empty || orphaned || quitting || merge.buffered + size <= self.budget {
                merge.buffered += size;
                merge.chunks[i].bytes += size;
                merge.chunks[i].fragile = false;
                merge.chunks[i].rows.push_back(row);
                #[cfg(test)]
                {
                    merge.peak = merge.peak.max(merge.buffered);
                }
                self.ready.notify_all();
                return if quitting { Push::Quit } else { Push::Admitted };
            }
            merge = self.wait(merge);
        }
    }

    /// Chunk `i` absorbs every later chunk, which no lane then works on, up to
    /// the end of the rows owed. The lane then claims no more, so it stops
    /// counting as one that may. None when chunk `i` was itself abandoned.
    fn absorb(&self, lane: usize, i: usize) -> Option<i64> {
        let mut merge = self.lock();
        if i >= merge.chunks.len() {
            return None;
        }
        merge.uncount(lane);
        // A later chunk's error goes with it: this lane samples those rows
        // again and meets any failure that is not that lane's own.
        Self::truncate(&mut merge, i + 1);
        merge.chunks[i].range.end = self.end;
        self.ready.notify_all();
        Some(self.end)
    }

    fn truncate(merge: &mut Merge, len: usize) {
        let removed: usize = merge.chunks[len.min(merge.chunks.len())..]
            .iter()
            .map(|chunk| chunk.bytes)
            .sum();
        merge.buffered -= removed;
        merge.chunks.truncate(len);
    }

    fn finish(&self, i: usize, error: Option<LaneError>) {
        let mut merge = self.lock();
        Self::finish_locked(&mut merge, i, error);
        self.ready.notify_all();
    }

    fn finish_locked(merge: &mut Merge, i: usize, error: Option<LaneError>) {
        if i < merge.chunks.len() {
            if error.is_some() {
                // Later rows are never returned after an error.
                Self::truncate(merge, i + 1);
            }
            merge.chunks[i].done = true;
            merge.chunks[i].owner = None;
            merge.chunks[i].fragile = false;
            merge.chunks[i].error = error;
        }
    }
}

enum Push {
    Admitted,
    /// The chunk was abandoned or the reader stopped.
    Stopped,
    /// Admitted; the lane is yielding.
    Quit,
}

/// A lane's exit: it stops counting as one that may claim, or as opening, if
/// it still did, and a chunk it leaves unfinished by unwinding fails, so the
/// reader returns an error instead of waiting for rows that never come.
struct Exit<'a> {
    shared: &'a Shared,
    lane: usize,
}

impl Drop for Exit<'_> {
    fn drop(&mut self) {
        let mut merge = self.shared.lock();
        merge.uncount(self.lane);
        merge.opened(self.lane);
        if std::thread::panicking() {
            if let Some(i) = (0..merge.chunks.len())
                .find(|&i| merge.chunks[i].owner == Some(self.lane) && !merge.chunks[i].done)
            {
                let error = LaneError::Native(Error::Invalid("video decoder lane panicked"));
                Shared::finish_locked(&mut merge, i, Some(error));
            }
        }
        self.shared.ready.notify_all();
    }
}

struct Lane {
    id: usize,
    shared: Arc<Shared>,
    factory: LaneFactory,
    options: SamplingOptions,
    limit: Option<usize>,
    new_encoder: NewEncoder,
    /// The reader's first decoder: this lane never gives its chunk back.
    first: Option<VideoDecoder>,
    primary: bool,
    pushed: bool,
    /// The pool of the session it holds, if counted: an extra lane yields to
    /// a first decoder of that pool, and a first decoder waits for them.
    pool: Option<&'static Pool>,
    short: Option<Short>,
    /// Returned when the lane ends, after its decoder drops (fields drop in
    /// order, after `run`'s sampler), or when it is stopped before it starts.
    _session: Option<Session>,
}

/// What to do when a lane had no capacity after all.
pub(crate) type Short = Arc<dyn Fn() + Send + Sync>;

/// Errors after which an extra lane gives its chunk back and pauses extra
/// sessions, and a first decoder waits for extra lanes to yield: the host
/// lacks capacity for one more decoder (device memory or decoder sessions,
/// file descriptors).
pub(crate) fn capacity_error(error: &Error) -> bool {
    match error {
        Error::Capacity(_) => true,
        Error::Source(error) => matches!(
            error.raw_os_error(),
            Some(ffmpeg_next::error::EMFILE | ffmpeg_next::error::ENFILE)
        ),
        _ => false,
    }
}

/// How many times a first decoder is reopened after extra lanes yielded.
const REOPENS: usize = 4;

impl Lane {
    /// An extra lane yields to a first decoder that lacks capacity.
    fn yields(&self) -> bool {
        !self.primary && self.pool.is_some_and(Pool::yielding)
    }

    fn run(mut self) {
        let shared = self.shared.clone();
        let _exit = Exit {
            shared: &shared,
            lane: self.id,
        };
        let mut sampler: Option<VideoSampler> = None;
        let mut encoder: Option<Encoder> = None;
        loop {
            let fragile = !self.primary && !self.pushed;
            let Some((i, range)) = shared.claim(self.id, fragile, &|| self.yields()) else {
                return;
            };
            let restarted = sampler.as_mut().is_some_and(|s| s.restart(range.clone()));
            if !restarted {
                let opened = match self.first.take() {
                    Some(decoder) => VideoSampler::new(decoder, self.options.clone()).map(|s| {
                        let retry = self.factory.clone();
                        s.with_seek_fallback(self.limit, move || retry.decoder())
                    }),
                    None => self.factory.sampler(self.options.clone(), self.limit),
                };
                match opened {
                    Ok(mut opened) => {
                        if !opened.restart(range.clone()) {
                            let error = Error::Invalid("video decoder lane cannot seek");
                            shared.finish(i, Some(LaneError::Native(error)));
                            return;
                        }
                        sampler = Some(opened);
                    }
                    Err(error) => {
                        self.fail(i, range.start, error);
                        return;
                    }
                }
            }
            let sampler = sampler.as_mut().expect("lane sampler");
            if !self.chunk(i, range, sampler, &mut encoder) {
                return;
            }
        }
    }

    /// End this lane on `error` in chunk `i`, whose rows from `next` on are
    /// not returned yet. An extra lane that lacked capacity gives them back
    /// and pauses extra sessions; one whose decoder failed before it returned
    /// a row gives them back for another lane to try. Any other failure is
    /// the chunk's error, as with one decoder.
    fn fail(&self, i: usize, next: i64, error: Error) {
        crate::media_video_hardware::retire_after(&error);
        if !self.primary && capacity_error(&error) {
            self.shared.release(self.id, i, next, true);
            if let Some(short) = &self.short {
                short();
            }
            return;
        }
        if !self.primary && !self.pushed && matches!(error, Error::Hardware(_)) {
            self.shared.release(self.id, i, next, false);
            return;
        }
        self.shared.finish(i, Some(LaneError::Native(error)));
    }

    /// Sample chunk `i`. After a decode error or a fallback to sequential
    /// decoding this lane continues to the end alone, as one sampler would.
    /// An extra lane asked to yield gives the rest of its chunk back.
    fn chunk(
        &mut self,
        i: usize,
        range: Range<i64>,
        sampler: &mut VideoSampler,
        encoder: &mut Option<Encoder>,
    ) -> bool {
        let mut warned = false;
        let mut absorbed = false;
        let (mut next, mut end) = (range.start, range.end);
        loop {
            if self.yields() {
                self.shared.release(self.id, i, next, false);
                return false;
            }
            let sampled = if self.primary {
                let (factory, options, limit) = (&self.factory, &self.options, self.limit);
                next_recovering(sampler, self.pool, &self.factory.stop, || {
                    sampler_at(factory, options, limit, next, Some(end))
                })
            } else {
                sampler.next_sample()
            };
            let sample = match sampled {
                Ok(Some(sample)) => sample,
                Ok(None) if absorbed || (sampler.seeks() && !warned) => break,
                Ok(None) => match self.shared.absorb(self.id, i) {
                    Some(stop) => {
                        sampler.extend_stop(stop);
                        end = stop;
                        absorbed = true;
                        continue;
                    }
                    None => return false,
                },
                Err(error) => {
                    self.fail(i, next, error);
                    return false;
                }
            };
            let bytes = if sample.has_frame {
                let encoded = match encoder {
                    Some(encoder) => Ok(encoder),
                    None => (self.new_encoder)().map(|new| encoder.insert(new)),
                }
                .and_then(|encoder| encoder(&sample, sampler.frame()));
                match encoded {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        self.shared.finish(i, Some(LaneError::Python(error)));
                        return false;
                    }
                }
            } else {
                Vec::new()
            };
            let warning = sampler.take_decode_error().map(|error| error.to_string());
            warned |= warning.is_some();
            let index = sample.index;
            let pushed = self
                .shared
                .push(self.id, i, (bytes, sample, warning), &|| self.yields());
            self.pushed = true;
            next = index + 1;
            match pushed {
                Push::Admitted => {}
                Push::Stopped => return false,
                // The row and its diagnostic are in place; the rest goes back.
                Push::Quit => {
                    self.shared.release(self.id, i, next, false);
                    return false;
                }
            }
        }
        self.shared.finish(i, None);
        !absorbed
    }
}

/// A sampler over rows `next..end` (`end`: the sampler's own stop when None)
/// on a fresh decoder of the pinned source. One that cannot seek decodes up to
/// `next`, so its rows are those the first would have returned; diagnostics of
/// the rows it skips were already reported with them.
pub(crate) fn sampler_at(
    factory: &LaneFactory,
    options: &SamplingOptions,
    limit: Option<usize>,
    next: i64,
    end: Option<i64>,
) -> Result<VideoSampler> {
    let mut sampler = factory.sampler(options.clone(), limit)?;
    let end = end.unwrap_or_else(|| sampler.stop_index());
    if sampler.restart(next..end) {
        return Ok(sampler);
    }
    while sampler.next_index() < next {
        let skipped = sampler.next_sample()?;
        sampler.take_decode_error();
        if skipped.is_none() {
            break;
        }
    }
    Ok(sampler)
}

/// The next sample of a file's first decoder. A lack of capacity is not final
/// while extra lanes of its pool hold sessions: they are asked to yield, and
/// once one has, the decoder is reopened with `reopen` and tried again, at
/// most `REOPENS` times. Any other failure is final, as with one decoder.
pub(crate) fn next_recovering(
    sampler: &mut VideoSampler,
    pool: Option<&'static Pool>,
    stop: &CancellationToken,
    reopen: impl Fn() -> Result<VideoSampler>,
) -> Result<Option<Sample>> {
    // Sessions extra lanes return from here on are room to try again.
    let tried = pool.map(Pool::returned);
    let mut failure = match sampler.next_sample() {
        Err(error) if capacity_error(&error) => error,
        sampled => return sampled,
    };
    let (Some(pool), Some(tried)) = (pool, tried) else {
        return Err(failure);
    };
    if matches!(failure, Error::Capacity(_)) {
        crate::media_video_hardware::retire_failed_device();
    }
    let request = pool.request_yield_since(tried);
    for _ in 0..REOPENS {
        match request.released(false, stop) {
            Released::Yes => {}
            Released::No => return Err(failure),
            Released::Cancelled => return Err(Error::Cancelled),
        }
        match reopen() {
            Ok(fresh) => *sampler = fresh,
            Err(error) if capacity_error(&error) => {
                failure = error;
                continue;
            }
            Err(error) => return Err(error),
        }
        match sampler.next_sample() {
            Err(error) if capacity_error(&error) => failure = error,
            sampled => return sampled,
        }
    }
    Err(failure)
}

pub(crate) struct LanePlan {
    pub chunks: Vec<Range<i64>>,
    pub lanes: usize,
    pub budget_bytes: usize,
    /// Decoder sessions held for lanes in order, the first decoder's first.
    /// Each lane returns its own when it ends.
    pub sessions: Vec<Session>,
    /// The pool of the sessions lanes and the reader's own sampler count in,
    /// if counted.
    pub pool: Option<&'static Pool>,
    /// Another session for one more lane, while the host has one.
    pub recruit: Option<Recruit>,
}

/// How a reader recruits lanes: one more session while the host has one, and
/// what to do when a recruited lane had no capacity after all.
pub(crate) struct Recruit {
    pub take: Box<dyn FnMut() -> Option<Session> + Send>,
    pub short: Short,
}

/// The owner of a chunk the reader samples itself.
const READER: usize = usize::MAX;

/// A sampler on the reader's thread, holding the file's first session again
/// (every lane has ended): a lack of capacity waits for other files' extra
/// lanes to yield, as any first decoder's does.
struct Inline {
    sampler: VideoSampler,
    encoder: Option<Encoder>,
    options: SamplingOptions,
    limit: Option<usize>,
    /// The chunk it samples, or None past the rows owed.
    chunk: Option<usize>,
    next: i64,
    end: i64,
    _session: Option<Session>,
}

impl Inline {
    fn new(
        sampler: VideoSampler,
        options: SamplingOptions,
        limit: Option<usize>,
        chunk: Option<usize>,
        rows: Range<i64>,
        pool: Option<&'static Pool>,
    ) -> Self {
        Self {
            sampler,
            encoder: None,
            options,
            limit,
            chunk,
            next: rows.start,
            end: rows.end,
            _session: pool.map(Pool::first),
        }
    }

    fn row(
        &mut self,
        factory: &LaneFactory,
        new_encoder: &NewEncoder,
        pool: Option<&'static Pool>,
    ) -> std::result::Result<Option<LaneRow>, LaneError> {
        let (options, limit, next, end) = (&self.options, self.limit, self.next, self.end);
        let sampled = next_recovering(&mut self.sampler, pool, &factory.stop, || {
            sampler_at(factory, options, limit, next, Some(end))
        });
        let Some(sample) = sampled.map_err(LaneError::Native)? else {
            return Ok(None);
        };
        let bytes = if sample.has_frame {
            let encoder = match &mut self.encoder {
                Some(encoder) => encoder,
                None => self
                    .encoder
                    .insert(new_encoder().map_err(LaneError::Python)?),
            };
            encoder(&sample, self.sampler.frame()).map_err(LaneError::Python)?
        } else {
            Vec::new()
        };
        self.next = sample.index + 1;
        let warning = self
            .sampler
            .take_decode_error()
            .map(|error| error.to_string());
        Ok(Some((bytes, sample, warning)))
    }
}

/// Rows of one video from several decoder lanes, in grid order.
pub(crate) struct Lanes {
    shared: Arc<Shared>,
    /// Lanes start on the first pull, so opening a reader decodes nothing.
    start: Vec<Lane>,
    threads: Vec<JoinHandle<()>>,
    factory: LaneFactory,
    options: SamplingOptions,
    new_encoder: NewEncoder,
    /// One sampler on the reader's own thread: for a chunk given back when no
    /// lane is left to claim it, and for rows past those owed when the reader
    /// still pulls.
    inline: Option<Inline>,
    pool: Option<&'static Pool>,
    recruit: Option<Recruit>,
    /// Look for another lane on the next pull: while a lane is opening, and
    /// whenever the reader moves to the next chunk.
    recruit_due: bool,
    limit: Option<usize>,
    span_end: i64,
    finished: bool,
}

impl Lanes {
    /// `first` and its cursor must be stopped by `scope`, a child token of
    /// `factory`'s: lanes cancel `scope` to interrupt every decoder, `first`
    /// included, without stopping the reader.
    pub(crate) fn new(
        first: VideoDecoder,
        scope: CancellationToken,
        factory: LaneFactory,
        options: SamplingOptions,
        limit: Option<usize>,
        plan: LanePlan,
        new_encoder: NewEncoder,
    ) -> Self {
        let lanes = plan.lanes.clamp(1, plan.chunks.len().max(1));
        let span_end = options.duration_s.map_or(0, |duration| {
            grid_index_span(window_count(duration, options.window_s), options.grid_range).1
        });
        // Lane decoders and cursors stop with the reader, and when lanes stop.
        let stop = scope;
        let shared = Arc::new(Shared::new(
            plan.chunks,
            lanes,
            plan.budget_bytes,
            stop.clone(),
        ));
        let mut first = Some(first);
        let mut held = plan.sessions.into_iter();
        let start = (0..lanes)
            .map(|id| Lane {
                _session: held.next(),
                id,
                shared: shared.clone(),
                factory: factory.with_stop(stop.clone()),
                options: options.clone(),
                limit,
                new_encoder: new_encoder.clone(),
                primary: first.is_some(),
                first: first.take(),
                pushed: false,
                pool: plan.pool,
                short: plan.recruit.as_ref().map(|recruit| recruit.short.clone()),
            })
            .collect();
        Self {
            shared,
            start,
            threads: Vec::new(),
            factory,
            options,
            new_encoder,
            inline: None,
            pool: plan.pool,
            recruit: plan.recruit,
            recruit_due: true,
            limit,
            span_end,
            finished: false,
        }
    }

    /// Start more lanes while a chunk the lanes may claim is still unclaimed,
    /// so every lane is busy, and the host has a session for another: one a
    /// shorter video, a closed reader or a lane that ended has returned.
    fn recruit(&mut self) -> Result<()> {
        let Some(mut recruit) = self.recruit.take() else {
            self.recruit_due = false;
            return Ok(());
        };
        let started = self.recruit_while_idle(&mut recruit.take, &recruit.short);
        if self.shared.lock().short {
            // A lane found no capacity, and paused recruiting elsewhere: stop
            // recruiting here.
            self.recruit_due = false;
        } else {
            self.recruit = Some(recruit);
        }
        started
    }

    fn recruit_while_idle(
        &mut self,
        take: &mut Box<dyn FnMut() -> Option<Session> + Send>,
        short: &Short,
    ) -> Result<()> {
        loop {
            {
                let merge = self.shared.lock();
                if merge.opening > 0 {
                    // Look again on the next pull.
                    self.recruit_due = true;
                    return Ok(());
                }
                self.recruit_due = false;
                let head = merge.head;
                let window = (head + 2 * merge.lanes).min(merge.chunks.len());
                let idle = merge.chunks[head.min(window)..window]
                    .iter()
                    .any(|chunk| !chunk.claimed());
                if self.shared.halted(&merge) || merge.short || !idle {
                    return Ok(());
                }
            }
            let Some(session) = take() else {
                return Ok(());
            };
            let id = {
                let mut merge = self.shared.lock();
                if self.shared.halted(&merge) {
                    return Ok(());
                }
                merge.join()
            };
            self.start.push(Lane {
                id,
                shared: self.shared.clone(),
                factory: self.factory.with_stop(self.shared.stop.clone()),
                options: self.options.clone(),
                limit: self.limit,
                new_encoder: self.new_encoder.clone(),
                first: None,
                primary: false,
                pushed: false,
                pool: self.pool,
                short: Some(short.clone()),
                _session: Some(session),
            });
            self.spawn()?;
        }
    }

    fn spawn(&mut self) -> Result<()> {
        for lane in std::mem::take(&mut self.start) {
            let spawned = std::thread::Builder::new()
                .name("chowder-video-lane".to_owned())
                .spawn(move || lane.run());
            match spawned {
                Ok(handle) => self.threads.push(handle),
                Err(error) => {
                    self.stop();
                    return Err(Error::Source(Arc::new(error)));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn next(&mut self) -> std::result::Result<Option<LaneRow>, LaneError> {
        if self.finished {
            return Ok(None);
        }
        self.spawn().map_err(LaneError::Native)?;
        if self.recruit_due && self.inline.is_none() {
            self.recruit().map_err(LaneError::Native)?;
        }
        loop {
            if let Some(inline) = self.inline.as_mut() {
                if let Some(row) = inline.row(&self.factory, &self.new_encoder, self.pool)? {
                    return Ok(Some(row));
                }
                match self.inline.take().and_then(|inline| inline.chunk) {
                    Some(i) => {
                        let mut merge = self.shared.lock();
                        if let Some(chunk) = merge.chunks.get_mut(i) {
                            chunk.done = true;
                            chunk.owner = None;
                        }
                    }
                    None => {
                        self.finished = true;
                        return Ok(None);
                    }
                }
            }
            let mut merge = self.shared.lock();
            let orphan = loop {
                if self.factory.stop.is_cancelled() {
                    return Err(LaneError::Native(Error::Cancelled));
                }
                let head = merge.head;
                let Some(chunk) = merge.chunks.get_mut(head) else {
                    break None;
                };
                if let Some(row) = chunk.rows.pop_front() {
                    chunk.bytes -= row.0.len();
                    merge.buffered -= row.0.len();
                    self.shared.ready.notify_all();
                    return Ok(Some(row));
                }
                if let Some(error) = chunk.error.take() {
                    merge.stopped = true;
                    self.shared.ready.notify_all();
                    return Err(error);
                }
                if chunk.done {
                    merge.head += 1;
                    self.recruit_due = true;
                    self.shared.ready.notify_all();
                    continue;
                }
                if chunk.owner.is_none() && merge.alive == 0 {
                    // Given back with no lane left to claim it: the reader
                    // samples it, as the file's one decoder.
                    let chunk = &mut merge.chunks[head];
                    chunk.owner = Some(READER);
                    break Some((head, chunk.range.clone()));
                }
                merge = self.shared.wait(merge);
            };
            if let Some((i, range)) = orphan {
                drop(merge);
                let sampler = sampler_at(
                    &self.factory,
                    &self.options,
                    self.limit,
                    range.start,
                    Some(range.end),
                )
                .map_err(LaneError::Native)?;
                self.inline = Some(Inline::new(
                    sampler,
                    self.options.clone(),
                    self.limit,
                    Some(i),
                    range,
                    self.pool,
                ));
                continue;
            }
            let end = merge.chunks.last().map(|chunk| chunk.range.end);
            drop(merge);
            self.stop();
            match end {
                Some(end) if end < self.span_end => {
                    // Rows past those owed, when the reader still pulls.
                    let options = SamplingOptions {
                        grid_range: (end, self.options.grid_range.1),
                        ..self.options.clone()
                    };
                    let sampler = self
                        .factory
                        .sampler(options.clone(), None)
                        .map_err(LaneError::Native)?;
                    let stop = sampler.stop_index();
                    self.inline = Some(Inline::new(
                        sampler,
                        options,
                        None,
                        None,
                        end..stop,
                        self.pool,
                    ));
                }
                _ => {
                    self.finished = true;
                    return Ok(None);
                }
            }
        }
    }

    /// Lanes started so far, recruited ones included, less those that gave
    /// their chunk back.
    pub(crate) fn started(&self) -> usize {
        self.shared.lock().lanes
    }

    /// Signal every lane to stop: their decoders and cursors are cancelled, so
    /// even a lane blocked in a source read returns promptly.
    fn signal(&mut self) {
        self.start.clear();
        self.shared.lock().stopped = true;
        self.shared.stop.cancel();
        self.shared.ready.notify_all();
    }

    /// Stop and join every lane. Idempotent. Callers detach the GIL.
    pub(crate) fn stop(&mut self) {
        self.signal();
        for thread in self.threads.drain(..) {
            // A lane panic already failed its chunk.
            let _ = thread.join();
        }
    }
}

impl Drop for Lanes {
    /// Never blocks: a drop may run with the GIL held or during garbage
    /// collection. Signalled lanes finish on their own, holding nothing of
    /// Python's; the reader's close and end of rows join them instead.
    fn drop(&mut self) {
        self.signal();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_video::new_encoder;
    use std::io::{self, Cursor, Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const MP4: &[u8] = include_bytes!("../tests/data/gops_h264_96x64.mp4");
    const MKV: &[u8] = include_bytes!("../tests/data/gops_h264_96x64.mkv");
    const TS: &[u8] = include_bytes!("../tests/data/gops_h264_96x64.ts");

    /// A cursor that counts opens and drops and fails reads of 4 KiB at `fail_at`.
    struct Input {
        bytes: Cursor<Vec<u8>>,
        fail_at: u64,
        /// Faults start once the decoder is open.
        armed: Arc<std::sync::atomic::AtomicBool>,
        drops: Arc<AtomicUsize>,
        /// Once armed, reads and seeks block until this decoder's token is
        /// cancelled, as an object-store read waits on the network.
        block: Option<Arc<Block>>,
        stop: CancellationToken,
        /// Set: the read at `fail_at` fails once, for lack of descriptors,
        /// instead of every time.
        emfile: Option<Arc<std::sync::atomic::AtomicBool>>,
    }

    #[derive(Default)]
    struct Block {
        armed: std::sync::atomic::AtomicBool,
        blocked: std::sync::atomic::AtomicBool,
    }

    impl Input {
        fn wait(&self) -> io::Result<()> {
            let Some(block) = self
                .block
                .as_ref()
                .filter(|b| b.armed.load(Ordering::Relaxed))
            else {
                return Ok(());
            };
            block.blocked.store(true, Ordering::Relaxed);
            while !self.stop.is_cancelled() {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "source read cancelled",
            ))
        }
    }

    impl Drop for Input {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl Read for Input {
        fn read(&mut self, target: &mut [u8]) -> io::Result<usize> {
            self.wait()?;
            let start = self.bytes.position();
            if self.armed.load(Ordering::Relaxed)
                && start < self.fail_at.saturating_add(4096)
                && start + target.len() as u64 > self.fail_at
            {
                match &self.emfile {
                    Some(once) if once.swap(false, Ordering::SeqCst) => {
                        return Err(io::Error::from_raw_os_error(ffmpeg_next::error::EMFILE));
                    }
                    Some(_) => {}
                    None => return Err(io::Error::other("injected source failure")),
                }
            }
            self.bytes.read(target)
        }
    }

    impl Seek for Input {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            self.wait()?;
            self.bytes.seek(from)
        }
    }

    /// Opens that still succeed, then the error of the one that fails.
    type OpenFault = (usize, fn() -> Error);

    #[derive(Clone)]
    struct Source {
        bytes: Arc<Vec<u8>>,
        fail_at: u64,
        opens: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
        /// After this many more opens succeed, one fails with this error.
        fail_open: Arc<Mutex<Option<OpenFault>>>,
        /// The next decoder opened blocks once this is armed.
        block_next: Arc<Mutex<Option<Arc<Block>>>>,
        emfile: Option<Arc<std::sync::atomic::AtomicBool>>,
    }

    impl Source {
        fn new(bytes: &[u8]) -> Self {
            Self {
                bytes: Arc::new(bytes.to_vec()),
                fail_at: u64::MAX,
                opens: Arc::default(),
                drops: Arc::default(),
                fail_open: Arc::default(),
                block_next: Arc::default(),
                emfile: None,
            }
        }

        fn fail_open_after(&self, opens: usize, error: fn() -> Error) {
            *self.fail_open.lock().unwrap() = Some((opens, error));
        }

        fn open(&self, stop: &CancellationToken) -> Result<VideoDecoder> {
            {
                let mut fail = self.fail_open.lock().unwrap();
                match fail.as_mut() {
                    Some((0, error)) => {
                        let error = *error;
                        *fail = None;
                        return Err(error());
                    }
                    Some((opens, _)) => *opens -= 1,
                    None => {}
                }
            }
            self.opens.fetch_add(1, Ordering::Relaxed);
            let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let input = Input {
                bytes: Cursor::new(self.bytes.to_vec()),
                fail_at: self.fail_at,
                armed: armed.clone(),
                drops: self.drops.clone(),
                block: self.block_next.lock().unwrap().take(),
                stop: stop.clone(),
                emfile: self.emfile.clone(),
            };
            let decoder = VideoDecoder::open(input, 1, stop.clone())?;
            armed.store(true, Ordering::Relaxed);
            decoder.ok_or(Error::Invalid("no video stream"))
        }

        fn factory(&self, stop: &CancellationToken) -> LaneFactory {
            let source = self.clone();
            LaneFactory::new(Arc::new(move |stop| source.open(stop)), stop.clone())
        }
    }

    type Row = (Vec<u8>, i64, Option<i64>, f64);

    fn options(source: &Source, window_s: f64, grid_range: (i64, Option<i64>)) -> SamplingOptions {
        let decoder = source.open(&CancellationToken::new()).unwrap();
        SamplingOptions {
            window_s,
            duration_s: decoder.info.duration_s,
            grid_range,
            content: true,
        }
    }

    /// One inline sampler: the K=1 reader.
    fn inline(
        source: &Source,
        options: &SamplingOptions,
        limit: Option<usize>,
    ) -> (Vec<Row>, std::result::Result<(), Error>, Vec<String>) {
        let stop = CancellationToken::new();
        let factory = source.factory(&stop);
        let mut sampler = factory.sampler(options.clone(), limit).unwrap();
        let mut encode = (new_encoder(1))().unwrap();
        let (mut rows, mut warnings) = (Vec::new(), Vec::new());
        loop {
            match sampler.next_sample() {
                Ok(Some(sample)) => {
                    let bytes = if sample.has_frame {
                        encode(&sample, sampler.frame()).unwrap()
                    } else {
                        Vec::new()
                    };
                    warnings.extend(sampler.take_decode_error().map(|error| error.to_string()));
                    rows.push((bytes, sample.index, sample.count, sample.timestamp_s));
                }
                Ok(None) => return (rows, Ok(()), warnings),
                Err(error) => return (rows, Err(error), warnings),
            }
        }
    }

    fn lanes(
        source: &Source,
        options: &SamplingOptions,
        limit: Option<usize>,
        lanes: usize,
        rows: i64,
        budget_bytes: usize,
        new_encoder: NewEncoder,
    ) -> (Lanes, CancellationToken) {
        let stop = CancellationToken::new();
        let factory = source.factory(&stop);
        let plan = LanePlan {
            chunks: chunks(options, limit, rows),
            lanes,
            budget_bytes,
            sessions: Vec::new(),
            pool: None,
            recruit: None,
        };
        // As the reader does: the first decoder opens in the lanes' scope.
        let scope = stop.child_token();
        let first = factory.with_stop(scope.clone()).decoder().unwrap();
        let lanes = Lanes::new(
            first,
            scope,
            factory,
            options.clone(),
            limit,
            plan,
            new_encoder,
        );
        (lanes, stop)
    }

    fn drain(lanes: &mut Lanes) -> (Vec<Row>, std::result::Result<(), LaneError>, Vec<String>) {
        let (mut rows, mut warnings) = (Vec::new(), Vec::new());
        loop {
            match lanes.next() {
                Ok(Some((bytes, sample, warning))) => {
                    warnings.extend(warning);
                    rows.push((bytes, sample.index, sample.count, sample.timestamp_s));
                }
                Ok(None) => return (rows, Ok(()), warnings),
                Err(error) => return (rows, Err(error), warnings),
            }
        }
    }

    fn describe(end: &std::result::Result<(), LaneError>) -> String {
        match end {
            Ok(()) => "ok".to_owned(),
            Err(LaneError::Native(error)) => error.to_string(),
            Err(LaneError::Python(_)) => "encode".to_owned(),
        }
    }

    #[test]
    fn lanes_return_the_inline_readers_jpegs() {
        for (format, bytes) in [("mp4", MP4), ("mkv", MKV)] {
            let source = Source::new(bytes);
            for window in [0.04, 0.3, 1.0, 2.0] {
                for range in [(0, None), (3, Some(40)), (10, None)] {
                    let options = options(&source, window, range);
                    for limit in [None, Some(5)] {
                        let (expected, end, _) = inline(&source, &options, limit);
                        assert!(end.is_ok());
                        for k in [2, 3, 7] {
                            for rows in [3, 8] {
                                let (mut lanes, _) = lanes(
                                    &source,
                                    &options,
                                    limit,
                                    k,
                                    rows,
                                    1 << 20,
                                    new_encoder(1),
                                );
                                let (sampled, end, warnings) = drain(&mut lanes);
                                assert!(warnings.is_empty());
                                let shape = format!(
                                    "{format} window {window} range {range:?} limit {limit:?} \
                                     lanes {k} rows {rows}"
                                );
                                assert!(end.is_ok(), "{shape}: {}", describe(&end));
                                assert!(sampled == expected, "{shape}");
                                assert!(
                                    expected.is_empty()
                                        || sampled.iter().any(|row| !row.0.is_empty()),
                                    "{shape}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn only_index_seeking_containers_qualify_for_lanes() {
        for (bytes, bisects) in [(MP4, false), (MKV, false), (TS, true)] {
            let decoder = Source::new(bytes).open(&CancellationToken::new()).unwrap();
            assert_eq!(decoder.seeks_by_bisection(), bisects);
        }
    }

    #[test]
    fn rows_end_at_an_encode_failure_in_grid_order() {
        let source = Source::new(MP4);
        let options = options(&source, 0.04, (0, None));
        let (expected, _, _) = inline(&source, &options, None);
        for failing in [0, 5, 6, 100, 299] {
            let failing_encoder: NewEncoder = Arc::new(move || {
                let mut encode = (new_encoder(1))()?;
                Ok(
                    Box::new(move |sample: &Sample, frame: &ffmpeg_next::frame::Video| {
                        if sample.index == failing {
                            return Err(pyo3::exceptions::PyValueError::new_err("injected"));
                        }
                        encode(sample, frame)
                    }) as Encoder,
                )
            });
            let (mut lanes, _) = lanes(&source, &options, None, 3, 3, 1 << 20, failing_encoder);
            let (rows, end, _) = drain(&mut lanes);
            assert!(matches!(end, Err(LaneError::Python(_))), "row {failing}");
            assert!(rows[..] == expected[..failing as usize], "row {failing}");
            lanes.stop();
            assert_eq!(
                source.opens.load(Ordering::Relaxed),
                source.drops.load(Ordering::Relaxed)
            );
        }
    }

    #[test]
    fn a_source_failure_ends_rows_and_never_becomes_a_placeholder() {
        // The MP4 and Matroska fixtures fit FFmpeg's first read; TS does not.
        // Faults lie before its last keyframe, so #409 rows never precede them.
        let complete_source = Source::new(TS);
        let options = options(&complete_source, 0.3, (0, None));
        let (complete, _, _) = inline(&complete_source, &options, None);
        for fail_at in [40_000, 60_000] {
            let source = Source {
                fail_at,
                ..Source::new(TS)
            };
            let (inline_rows, inline_end, _) = inline(&source, &options, None);
            assert!(matches!(inline_end, Err(Error::Source(_))), "{fail_at}");
            assert!(
                inline_rows[..] == complete[..inline_rows.len()],
                "{fail_at}"
            );
            for k in [2, 3] {
                let (mut lanes, _) = lanes(&source, &options, None, k, 3, 1 << 20, new_encoder(1));
                let (rows, end, _) = drain(&mut lanes);
                let shape = format!("fail at {fail_at} lanes {k}");
                assert!(
                    matches!(end, Err(LaneError::Native(Error::Source(_)))),
                    "{shape}"
                );
                // Complete rows in grid order, then the error.
                assert!(rows[..] == complete[..rows.len()], "{shape}");
                lanes.stop();
                assert_eq!(
                    source.opens.load(Ordering::Relaxed),
                    source.drops.load(Ordering::Relaxed),
                    "{shape}"
                );
            }
        }
    }

    #[test]
    fn cancelling_or_dropping_stops_and_joins_every_lane() {
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        for cancel in [false, true] {
            let (mut lanes, stop) = lanes(&source, &options, None, 3, 3, 1 << 20, new_encoder(1));
            assert!(lanes.next().ok().flatten().is_some());
            assert!(lanes.next().ok().flatten().is_some());
            if cancel {
                stop.cancel();
                assert!(matches!(
                    lanes.next(),
                    Err(LaneError::Native(Error::Cancelled))
                ));
            }
            assert_eq!(lanes.threads.len(), 3);
            lanes.stop();
            assert!(lanes.threads.is_empty());
            // Every decoder, the lanes' and the first one, is gone.
            assert_eq!(
                source.opens.load(Ordering::Relaxed),
                source.drops.load(Ordering::Relaxed),
                "cancel {cancel}"
            );
        }
    }

    #[test]
    fn a_read_blocked_in_the_first_decoder_stops_with_the_lanes() {
        for drop_lanes in [false, true] {
            // The MP4 and MKV fixtures are read whole while opening; the
            // first decoder of the larger TS file still reads for its chunk,
            // half the rows. One lane owns both chunks, so it is always the
            // first decoder that blocks.
            let source = Source::new(TS);
            let options = options(&source, 0.04, (0, None));
            let total = window_count(options.duration_s.unwrap(), options.window_s);
            let block = Arc::new(Block::default());
            *source.block_next.lock().unwrap() = Some(block.clone());
            let (mut lanes, stop) = lanes(
                &source,
                &options,
                None,
                1,
                (total + 1) / 2,
                1 << 20,
                new_encoder(1),
            );
            block.armed.store(true, Ordering::Relaxed);
            lanes.spawn().unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !block.blocked.load(Ordering::Relaxed) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "first decoder never read"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
            let (done, finished) = std::sync::mpsc::channel();
            let closer = std::thread::spawn(move || {
                if drop_lanes {
                    drop(lanes);
                } else {
                    lanes.stop();
                }
                let _ = done.send(());
            });
            let mut stopped = finished.recv_timeout(Duration::from_secs(5)).is_ok();
            // A dropped reader never joins: the lane thread must still exit.
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while stopped
                && source.opens.load(Ordering::Relaxed) != source.drops.load(Ordering::Relaxed)
            {
                stopped = std::time::Instant::now() < deadline;
                std::thread::sleep(Duration::from_millis(10));
            }
            let reader_cancelled = stop.is_cancelled();
            // Unblock a hung lane so the assertion fails instead of hanging.
            stop.cancel();
            closer.join().unwrap();
            assert!(
                stopped,
                "drop {drop_lanes}: the first decoder's read was not interrupted"
            );
            assert!(!reader_cancelled, "drop {drop_lanes}");
        }
    }

    #[test]
    fn every_lane_returns_its_session_however_the_reader_ends() {
        static POOL: crate::media_video_sessions::Pool = crate::media_video_sessions::Pool::new();
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        for end in ["unstarted", "cancelled", "drained", "dropped"] {
            let stop = CancellationToken::new();
            let factory = source.factory(&stop);
            let plan = LanePlan {
                chunks: chunks(&options, None, 3),
                lanes: 3,
                budget_bytes: 1 << 20,
                sessions: (0..3).map(|_| POOL.first()).collect(),
                pool: None,
                recruit: None,
            };
            let scope = stop.child_token();
            let first = factory.with_stop(scope.clone()).decoder().unwrap();
            let mut lanes = Lanes::new(
                first,
                scope,
                factory,
                options.clone(),
                None,
                plan,
                new_encoder(1),
            );
            assert_eq!(POOL.held(), 3);
            match end {
                "unstarted" => lanes.stop(),
                "cancelled" => {
                    assert!(lanes.next().ok().flatten().is_some());
                    stop.cancel();
                    assert!(lanes.next().is_err());
                    lanes.stop();
                }
                "drained" => assert!(drain(&mut lanes).1.is_ok()),
                _ => {
                    assert!(lanes.next().ok().flatten().is_some());
                    drop(lanes);
                    let deadline = std::time::Instant::now() + Duration::from_secs(10);
                    while POOL.held() != 0 {
                        assert!(std::time::Instant::now() < deadline, "{end}");
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    continue;
                }
            }
            assert_eq!(POOL.held(), 0, "{end}");
        }
    }

    #[test]
    fn lanes_recruit_sessions_other_readers_return() {
        static POOL: crate::media_video_sessions::Pool = crate::media_video_sessions::Pool::new();
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        let (expected, end, _) = inline(&source, &options, None);
        assert!(end.is_ok());
        // Another reader holds the second of two sessions.
        let other = POOL.first();
        let stop = CancellationToken::new();
        let factory = source.factory(&stop);
        // A one-byte budget keeps every lane a row ahead of the reader, so a
        // chunk is always unclaimed when the reader looks for another lane.
        let plan = LanePlan {
            chunks: chunks(&options, None, 3),
            lanes: 1,
            budget_bytes: 1,
            sessions: vec![POOL.first()],
            pool: None,
            recruit: Some(Recruit {
                take: Box::new(|| POOL.grant(3)),
                short: Arc::new(|| {}),
            }),
        };
        let scope = stop.child_token();
        let first = factory.with_stop(scope.clone()).decoder().unwrap();
        let mut lanes = Lanes::new(
            first,
            scope,
            factory,
            options.clone(),
            None,
            plan,
            new_encoder(1),
        );
        let mut rows = Vec::new();
        for _ in 0..2 {
            let (bytes, sample, _) = lanes.next().ok().flatten().unwrap();
            rows.push((bytes, sample.index, sample.count, sample.timestamp_s));
        }
        // One session was free: two lanes, until the other reader ends.
        assert_eq!(lanes.started(), 2);
        drop(other);
        let (rest, end, _) = drain(&mut lanes);
        assert!(end.is_ok());
        rows.extend(rest);
        assert_eq!(rows, expected);
        assert_eq!(
            lanes.shared.lock().lanes,
            3,
            "the returned session was taken"
        );
        assert_eq!(POOL.held(), 0);
    }

    #[test]
    fn lanes_join_after_the_first_decoder_and_stop_joining_when_one_has_no_capacity() {
        static POOL: crate::media_video_sessions::Pool = crate::media_video_sessions::Pool::new();
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        let (expected, end, _) = inline(&source, &options, None);
        assert!(end.is_ok());
        let encoded = Arc::new(AtomicUsize::new(0));
        let spy: NewEncoder = {
            let encoded = encoded.clone();
            Arc::new(move || {
                let mut encode = (new_encoder(1))()?;
                let encoded = encoded.clone();
                Ok(
                    Box::new(move |sample: &Sample, frame: &ffmpeg_next::frame::Video| {
                        encoded.fetch_add(1, Ordering::SeqCst);
                        encode(sample, frame)
                    }) as Encoder,
                )
            })
        };
        let (recruits, shorts) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let stop = CancellationToken::new();
        let factory = source.factory(&stop);
        let plan = LanePlan {
            chunks: chunks(&options, None, 3),
            lanes: 1,
            // The first decoder stays a row ahead of the reader: a chunk is
            // unclaimed when the reader looks for a second lane.
            budget_bytes: 1,
            sessions: vec![POOL.first()],
            pool: None,
            recruit: Some(Recruit {
                take: Box::new({
                    let (encoded, recruits) = (encoded.clone(), recruits.clone());
                    move || {
                        // The first decoder has already returned a row.
                        assert!(encoded.load(Ordering::SeqCst) > 0);
                        recruits.fetch_add(1, Ordering::SeqCst);
                        POOL.grant(8)
                    }
                }),
                short: Arc::new({
                    let shorts = shorts.clone();
                    move || {
                        shorts.fetch_add(1, Ordering::SeqCst);
                    }
                }),
            }),
        };
        let scope = stop.child_token();
        let first = factory.with_stop(scope.clone()).decoder().unwrap();
        // The next decoder opened, the first recruited lane's, finds no device.
        source.fail_open_after(0, || Error::Capacity("device initialization".into()));
        let mut lanes = Lanes::new(first, scope, factory, options.clone(), None, plan, spy);
        let (rows, end, _) = drain(&mut lanes);
        assert!(end.is_ok(), "{}", describe(&end));
        assert_eq!(rows, expected);
        // One lane was recruited, failed and gave its chunk back; no more.
        assert_eq!(recruits.load(Ordering::SeqCst), 1);
        assert_eq!(shorts.load(Ordering::SeqCst), 1);
        assert_eq!(lanes.started(), 1);
        assert_eq!(POOL.held(), 0);
    }

    #[test]
    fn the_reader_samples_a_chunk_given_back_with_no_lane_left_then_reports_the_later_error() {
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        let (expected, _, _) = inline(&source, &options, None);
        let ranges = chunks(&options, None, 5);
        let shared = Shared::new(ranges.clone(), 2, 1 << 20, CancellationToken::new());
        let quit = || false;
        assert_eq!(shared.claim(1, true, &quit).unwrap().0, 0);
        assert_eq!(shared.claim(0, false, &quit).unwrap().0, 1);
        // An extra lane gives back chunk 0 after returning two of its rows;
        // the other fails in chunk 1 before claiming it.
        for row in &expected[..2] {
            let sample = Sample {
                index: row.1,
                count: row.2,
                timestamp_s: row.3,
                has_frame: true,
            };
            assert!(matches!(
                shared.push(1, 0, (row.0.clone(), sample, None), &quit),
                Push::Admitted
            ));
        }
        shared.release(1, 0, ranges[0].start + 2, true);
        shared.finish(1, Some(LaneError::Native(Error::Invalid("decode"))));
        shared.lock().uncount(0);
        let stop = CancellationToken::new();
        let mut lanes = Lanes {
            shared: Arc::new(shared),
            start: Vec::new(),
            threads: Vec::new(),
            factory: source.factory(&stop),
            options: options.clone(),
            new_encoder: new_encoder(1),
            inline: None,
            pool: None,
            recruit: None,
            recruit_due: false,
            limit: None,
            span_end: ranges.last().unwrap().end,
            finished: false,
        };
        let (rows, end, _) = drain(&mut lanes);
        // Chunk 0 whole, from the lane and then the reader, then chunk 1's error.
        assert_eq!(rows, expected[..(ranges[0].end - ranges[0].start) as usize]);
        assert!(matches!(
            end,
            Err(LaneError::Native(Error::Invalid("decode")))
        ));
    }

    #[test]
    fn extra_lanes_yield_to_a_first_decoder_and_rows_are_unchanged() {
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        let (expected, _, _) = inline(&source, &options, None);
        let stop = CancellationToken::new();
        let factory = source.factory(&stop);
        // Extra lanes of a pool no other test uses.
        static POOL: Pool = Pool::new();
        // A one-byte budget keeps them a row ahead of the reader, so none
        // finishes the file before it is asked to yield.
        let plan = LanePlan {
            chunks: chunks(&options, None, 3),
            lanes: 3,
            budget_bytes: 1,
            sessions: Vec::new(),
            pool: Some(&POOL),
            recruit: None,
        };
        let scope = stop.child_token();
        let first = factory.with_stop(scope.clone()).decoder().unwrap();
        let mut lanes = Lanes::new(
            first,
            scope,
            factory,
            options.clone(),
            None,
            plan,
            new_encoder(1),
        );
        let mut rows = Vec::new();
        for _ in 0..5 {
            let (bytes, sample, _) = lanes.next().ok().flatten().unwrap();
            rows.push((bytes, sample.index, sample.count, sample.timestamp_s));
        }
        // Another file's first decoder found no capacity: extra lanes give the
        // rest of their chunk back; the first lane and the reader cover it.
        let request = POOL.request_yield();
        let (rest, end, _) = drain(&mut lanes);
        drop(request);
        assert!(end.is_ok(), "{}", describe(&end));
        rows.extend(rest);
        assert_eq!(rows, expected);
        assert_eq!(lanes.started(), 1, "only the first lane is left");
    }

    #[test]
    fn an_absorbed_lane_giving_back_uncounts_itself_once() {
        let shared = Shared::new(vec![0..3, 3..6], 2, 1 << 20, CancellationToken::new());
        let quit = || false;
        assert_eq!(shared.claim(0, false, &quit).unwrap().0, 0);
        assert_eq!(shared.claim(1, false, &quit).unwrap().0, 1);
        // Lane 1 warned, so at its chunk's end it takes over the rest.
        assert_eq!(shared.absorb(1, 1), Some(6));
        shared.finish(0, None);
        // The first lane finds nothing left to claim and exits.
        assert!(shared.claim(0, false, &quit).is_none());
        assert_eq!(shared.lock().alive, 0);
        // Lane 1 is asked to yield mid-takeover, or lacks capacity, and its
        // exit runs too: it was uncounted once, by `absorb`.
        shared.release(1, 1, 4, false);
        drop(Exit {
            shared: &shared,
            lane: 1,
        });
        let merge = shared.lock();
        assert_eq!((merge.alive, merge.lanes, merge.opening), (0, 1, 1));
        assert_eq!(merge.chunks[1].owner, None, "the reader samples the rest");
    }

    #[test]
    fn an_absorbed_extra_lane_asked_to_yield_never_stalls_the_reader() {
        static POOL: Pool = Pool::new();
        for (format, bytes) in [("mp4", MP4), ("mkv", MKV)] {
            for offset in (6_000..33_000).step_by(1_500) {
                if offset + 600 > bytes.len() {
                    continue;
                }
                let mut corrupt = bytes.to_vec();
                for byte in &mut corrupt[offset..offset + 600] {
                    *byte ^= 0x5a;
                }
                let source = Source::new(&corrupt);
                let options = options(&source, 0.04, (0, None));
                let stop = CancellationToken::new();
                let factory = source.factory(&stop);
                let plan = LanePlan {
                    chunks: chunks(&options, None, 3),
                    lanes: 2,
                    budget_bytes: 1,
                    sessions: Vec::new(),
                    pool: Some(&POOL),
                    recruit: None,
                };
                let scope = stop.child_token();
                let first = factory.with_stop(scope.clone()).decoder().unwrap();
                let mut lanes = Lanes::new(
                    first,
                    scope,
                    factory,
                    options.clone(),
                    None,
                    plan,
                    new_encoder(1),
                );
                let owed = chunks(&options, None, 3).len();
                let mut request = None;
                let started = std::time::Instant::now();
                loop {
                    if request.is_none() {
                        let merge = lanes.shared.lock();
                        let absorbed_by_extra = merge.chunks.len() < owed
                            && merge.chunks.last().is_some_and(|chunk| {
                                chunk.owner == Some(1) && chunk.range.end == lanes.shared.end
                            });
                        drop(merge);
                        if absorbed_by_extra {
                            request = Some(POOL.request_yield());
                        }
                    }
                    assert!(
                        started.elapsed() < Duration::from_secs(20),
                        "{format} {offset}: the reader stalled"
                    );
                    match lanes.next() {
                        Ok(Some(_)) => {}
                        Ok(None) | Err(_) => break,
                    }
                }
                drop(request);
                lanes.stop();
                assert_eq!(lanes.shared.lock().alive, 0, "{format} {offset}");
            }
        }
    }

    #[test]
    fn a_first_decoder_reopens_at_its_next_row_once_an_extra_lane_yields() {
        static POOL: Pool = Pool::new();
        let clean = Source::new(TS);
        let options = options(&clean, 0.04, (0, None));
        let (expected, end, _) = inline(&clean, &options, None);
        assert!(end.is_ok() && expected.len() > 20);
        // The reader's own sampler (`Inline`, to a chunk's end) and the inline
        // reader's (`Producer`, to its own stop) both recover.
        for bounded in [true, false] {
            let once = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let mut source = clean.clone();
            source.fail_at = TS.len() as u64 / 2;
            source.emfile = Some(once.clone());
            let stop = CancellationToken::new();
            let factory = source.factory(&stop);
            let mut sampler = factory.sampler(options.clone(), None).unwrap();
            let owed = bounded.then(|| sampler.stop_index());
            // Another file's extra lane holds a session and yields when asked.
            let _first = POOL.first();
            let extra = POOL.grant(8).unwrap();
            let lane = std::thread::spawn(move || {
                while !POOL.yielding() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                drop(extra);
            });
            let mut encode = (new_encoder(1))().unwrap();
            let (mut rows, mut next) = (Vec::new(), 0);
            loop {
                let sampled = next_recovering(&mut sampler, Some(&POOL), &stop, || {
                    sampler_at(&factory, &options, None, next, owed)
                });
                let Some(sample) = sampled.unwrap() else {
                    break;
                };
                let bytes = if sample.has_frame {
                    encode(&sample, sampler.frame()).unwrap()
                } else {
                    Vec::new()
                };
                next = sample.index + 1;
                rows.push((bytes, sample.index, sample.count, sample.timestamp_s));
            }
            lane.join().unwrap();
            assert!(
                !once.load(Ordering::SeqCst),
                "bounded {bounded}: no fault was injected"
            );
            assert_eq!(rows, expected, "bounded {bounded}");
        }
    }

    #[test]
    fn a_first_decoder_fault_that_is_not_capacity_stays_final_and_asks_no_yield() {
        static POOL: Pool = Pool::new();
        let mut source = Source::new(TS);
        source.fail_at = TS.len() as u64 / 2;
        let options = options(&source, 0.04, (0, None));
        let stop = CancellationToken::new();
        let factory = source.factory(&stop);
        let mut sampler = factory.sampler(options.clone(), None).unwrap();
        let _first = POOL.first();
        let _extra = POOL.grant(8).unwrap();
        let end = loop {
            match next_recovering(&mut sampler, Some(&POOL), &stop, || {
                unreachable!("a source fault is not reopened")
            }) {
                Ok(Some(_)) => assert!(!POOL.yielding()),
                end => break end,
            }
        };
        assert!(matches!(end, Err(Error::Source(_))));
        assert!(!POOL.yielding() && POOL.open());
    }

    #[test]
    fn dropping_lanes_never_waits_for_them() {
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        // A slow encoder: a lane is mid-frame whenever the reader drops.
        let slow: NewEncoder = Arc::new(|| {
            let mut encode = (new_encoder(1))()?;
            Ok(
                Box::new(move |sample: &Sample, frame: &ffmpeg_next::frame::Video| {
                    std::thread::sleep(Duration::from_millis(300));
                    encode(sample, frame)
                }) as Encoder,
            )
        });
        let (mut lanes, _) = lanes(&source, &options, None, 3, 3, 1 << 20, slow);
        assert!(lanes.next().ok().flatten().is_some());
        let started = std::time::Instant::now();
        drop(lanes);
        assert!(started.elapsed() < Duration::from_millis(250));
        // Signalled lanes still finish and release every decoder on their own.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while source.opens.load(Ordering::Relaxed) != source.drops.load(Ordering::Relaxed) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn a_lane_that_cannot_open_its_decoder_fails_or_gives_its_chunk_back() {
        for (format, bytes) in [("mp4", MP4), ("mkv", MKV)] {
            let source = Source::new(bytes);
            let options = options(&source, 0.3, (0, None));
            let (expected, _, _) = inline(&source, &options, None);
            for (capacity, error) in [
                (
                    false,
                    (|| Error::Source(Arc::new(io::Error::other("pinned source changed"))))
                        as fn() -> Error,
                ),
                (true, || {
                    Error::Hardware("no decoder session left".to_owned())
                }),
                (true, || {
                    Error::Source(Arc::new(io::Error::from_raw_os_error(
                        ffmpeg_next::error::EMFILE,
                    )))
                }),
            ] {
                // The first decoder opens; the next lane's open fails.
                let (mut lanes, _) = {
                    let lanes = lanes(&source, &options, None, 3, 3, 1 << 20, new_encoder(1));
                    source.fail_open_after(0, error);
                    lanes
                };
                let (rows, end, _) = drain(&mut lanes);
                let shape = format!("{format} capacity {capacity}: {}", describe(&end));
                if capacity {
                    // Another lane samples the chunk given back.
                    assert!(end.is_ok() && rows == expected, "{shape}");
                } else {
                    assert!(
                        matches!(end, Err(LaneError::Native(Error::Source(_)))),
                        "{shape}"
                    );
                    assert!(rows[..] == expected[..rows.len()], "{shape}");
                }
                lanes.stop();
                assert!(source.fail_open.lock().unwrap().is_none(), "{shape}");
            }
        }
    }

    #[test]
    fn a_chunk_given_back_is_sampled_even_when_the_budget_is_full() {
        // A 1-byte budget holds every lane back, so the chunk the failing lane
        // gives back is the head, with no owner, while the others wait.
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        let (expected, _, _) = inline(&source, &options, None);
        for run in 0..3 {
            let (mut lanes, _) = lanes(&source, &options, None, 3, 4, 1, new_encoder(1));
            source.fail_open_after(0, || {
                // Fail late: the head has reached this lane's chunk and the
                // other lanes have filled the budget by then.
                std::thread::sleep(Duration::from_millis(300));
                Error::Hardware("no decoder session left".to_owned())
            });
            let (sender, receiver) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let (rows, end, _) = drain(&mut lanes);
                lanes.stop();
                let _ = sender.send((rows, end.is_ok()));
            });
            let (rows, ok) = receiver
                .recv_timeout(Duration::from_secs(30))
                .unwrap_or_else(|_| panic!("run {run}: the reader stalled"));
            assert!(ok && rows == expected, "run {run}");
        }
    }

    #[test]
    fn a_panicking_lane_fails_its_chunk_instead_of_stalling_the_reader() {
        let source = Source::new(MP4);
        let options = options(&source, 0.04, (0, None));
        let (expected, _, _) = inline(&source, &options, None);
        let panicking: NewEncoder = Arc::new(|| {
            let mut encode = (new_encoder(1))()?;
            Ok(
                Box::new(move |sample: &Sample, frame: &ffmpeg_next::frame::Video| {
                    assert!(sample.index != 50, "injected lane panic");
                    encode(sample, frame)
                }) as Encoder,
            )
        });
        let (mut lanes, _) = lanes(&source, &options, None, 3, 3, 1 << 20, panicking);
        let (rows, end, _) = drain(&mut lanes);
        assert_eq!(describe(&end), "video decoder lane panicked");
        assert!(rows[..] == expected[..50]);
    }

    #[test]
    fn a_takeover_runs_to_the_end_of_the_rows_owed() {
        let shared = Shared::new(
            vec![0..3, 3..6, 6..9, 9..12],
            2,
            1 << 20,
            CancellationToken::new(),
        );
        assert_eq!(shared.claim(0, false, &|| false).unwrap().0, 0);
        assert_eq!(shared.claim(1, false, &|| false).unwrap().0, 1);
        // A later chunk fails, then an earlier lane falls back to sequential.
        shared.finish(1, Some(LaneError::Native(Error::Cancelled)));
        assert_eq!(shared.absorb(0, 0), Some(12));
        let merge = shared.lock();
        assert_eq!(merge.chunks.len(), 1);
        assert_eq!(merge.chunks[0].range, 0..12);
    }

    #[test]
    fn a_chunk_given_back_after_a_takeover_goes_to_a_lane_that_still_claims() {
        // P, F and L sample chunks 0, 1 and 2; F has returned no row yet.
        let shared = Arc::new(Shared::new(
            vec![0..3, 3..6, 6..9, 9..12],
            3,
            1 << 20,
            CancellationToken::new(),
        ));
        let quit = || false;
        assert_eq!(shared.claim(0, false, &quit).unwrap().0, 0);
        assert_eq!(shared.claim(1, true, &quit).unwrap().0, 1);
        assert_eq!(shared.claim(2, false, &quit).unwrap().0, 2);
        // L takes over the rest of the file and claims no more.
        assert_eq!(shared.absorb(2, 2), Some(12));
        shared.finish(0, None);
        // P waits instead of exiting: F's chunk may still come back.
        let waiting = shared.clone();
        let claim = std::thread::spawn(move || waiting.claim(0, false, &|| false));
        std::thread::sleep(Duration::from_millis(100));
        assert!(!claim.is_finished());
        // F cannot open a decoder: P samples its chunk, as one sampler would.
        shared.release(1, 1, 3, true);
        assert_eq!(claim.join().unwrap().map(|(i, _)| i), Some(1));
        // With only F left to claim, the chunk waits for the reader itself.
        let lone = Shared::new(vec![0..3, 3..6], 2, 1 << 20, CancellationToken::new());
        assert_eq!(lone.claim(0, true, &quit).unwrap().0, 0);
        assert_eq!(lone.claim(1, false, &quit).unwrap().0, 1);
        assert_eq!(lone.absorb(1, 1), Some(6));
        lone.release(0, 0, 0, true);
        let merge = lone.lock();
        assert_eq!((merge.alive, merge.chunks[0].owner), (0, None));
    }

    #[test]
    fn no_lane_samples_past_the_rows_owed() {
        let source = Source::new(MP4);
        let options = options(&source, 0.04, (2, None));
        let (expected, _, _) = inline(&source, &options, None);
        let highest = Arc::new(AtomicUsize::new(0));
        let observed = highest.clone();
        let spy: NewEncoder = Arc::new(move || {
            let mut encode = (new_encoder(1))()?;
            let observed = observed.clone();
            Ok(
                Box::new(move |sample: &Sample, frame: &ffmpeg_next::frame::Video| {
                    observed.fetch_max(sample.index as usize, Ordering::Relaxed);
                    encode(sample, frame)
                }) as Encoder,
            )
        });
        let (mut lanes, _) = lanes(&source, &options, Some(10), 3, 3, 1 << 20, spy);
        let mut rows = Vec::new();
        for _ in 0..10 {
            let (bytes, sample, _) = lanes.next().ok().flatten().unwrap();
            rows.push((bytes, sample.index, sample.count, sample.timestamp_s));
        }
        // Give the lanes time to overrun, then check none did.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(highest.load(Ordering::Relaxed), 11);
        // A reader that keeps pulling gets the rest from one inline sampler.
        let (rest, end, _) = drain(&mut lanes);
        assert!(end.is_ok());
        rows.extend(rest);
        assert!(rows == expected);
    }

    #[test]
    fn buffered_frames_stay_within_the_budget_and_the_head_always_progresses() {
        let source = Source::new(MKV);
        let options = options(&source, 0.04, (0, None));
        let (expected, _, _) = inline(&source, &options, None);
        let largest = expected.iter().map(|row| row.0.len()).max().unwrap();
        for budget in [1, 3 * largest, 20 * largest] {
            let (mut lanes, _) = lanes(&source, &options, None, 3, 4, budget, new_encoder(1));
            let mut rows = Vec::new();
            while let Some((bytes, sample, _)) = lanes.next().ok().flatten() {
                if rows.len() % 50 == 0 {
                    // A slow reader: lanes fill the buffer meanwhile.
                    std::thread::sleep(Duration::from_millis(30));
                }
                rows.push((bytes, sample.index, sample.count, sample.timestamp_s));
            }
            assert!(rows == expected, "budget {budget}");
            // Every row counts, the head chunk's too: at most one frame over.
            let peak = lanes.shared.lock().peak;
            assert!(
                peak <= budget.max(largest) + largest,
                "budget {budget}: {peak}"
            );
            assert!(peak > 0, "budget {budget}");
        }
    }

    #[test]
    fn corrupt_input_keeps_the_inline_readers_rows() {
        for (format, bytes) in [("mp4", MP4), ("mkv", MKV)] {
            for offset in [9_000, 15_000, 22_000] {
                let mut corrupt = bytes.to_vec();
                for byte in &mut corrupt[offset..offset + 600] {
                    *byte ^= 0x5a;
                }
                let source = Source::new(&corrupt);
                for window in [0.04, 0.5] {
                    let options = options(&source, window, (0, None));
                    let (expected, end, inline_warnings) = inline(&source, &options, None);
                    for k in [2, 3] {
                        let run = || {
                            let (mut lanes, _) =
                                lanes(&source, &options, None, k, 3, 1 << 20, new_encoder(1));
                            let (rows, end, warnings) = drain(&mut lanes);
                            (rows, end.is_ok(), warnings)
                        };
                        let (rows, lane_end, warnings) = run();
                        let shape = format!("{format} offset {offset} window {window} lanes {k}");
                        // Each chunk is a sampler restarted at its start, so the
                        // same K returns the same rows and diagnostics every time.
                        assert!(
                            run() == (rows.clone(), lane_end, warnings.clone()),
                            "{shape}"
                        );
                        assert_eq!(warnings.is_empty(), inline_warnings.is_empty(), "{shape}");
                        // Which corrupt pictures decode, and how, depends on where
                        // decoding starts, as it already does with grid ranges:
                        // rows, placeholders and the outcome do not.
                        assert_eq!(end.is_ok(), lane_end, "{shape}");
                        let outline = |rows: &[Row]| -> Vec<_> {
                            rows.iter()
                                .map(|row| (row.1, row.2, row.3, row.0.is_empty()))
                                .collect()
                        };
                        assert_eq!(outline(&rows), outline(&expected), "{shape}");
                    }
                }
            }
        }
    }
}
