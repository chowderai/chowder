//! Decoder sessions across every video this process reads, per kind of
//! decoder. A file's first session is always granted; decoder lanes beyond it
//! take a session only while the host has capacity for one more, and return it
//! when their decoder drops.
//!
//! Capacity is an observation of the host, never a device selection: NVDEC
//! engines on the CUDA device FFmpeg opens by default, or effective cores per
//! decoder's threads. `CHOWDER_VIDEO_DECODE_SESSIONS` overrides it; a probe
//! that fails grants no extra session. A lane that cannot open its decoder
//! for lack of capacity pauses extra sessions of that kind for a while.
//!
//! Extra sessions never cost a file its first decoder: an NVDEC lane is only
//! granted while the shared context has room for it and another file's first
//! decoder, and a first decoder that still finds no capacity asks every extra
//! lane of its kind to yield, waits for their sessions and tries again. Recovery stops when no extra session is held, or when YIELD_WAIT expires without
//! a return or the REOPENS retry budget is exhausted; extras can still remain in those cases.

use crate::media_video_hardware::Hardware;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Decoder sessions per kind of decoder, process-wide. Unset: the host's
/// capacity. 1 keeps one decoder per video.
pub(crate) const DECODE_SESSIONS: &str = "CHOWDER_VIDEO_DECODE_SESSIONS";

/// How long extra sessions of a kind pause after a lane could not open its
/// decoder for lack of capacity.
const BACKOFF: Duration = Duration::from_secs(10);
/// How long a failed NVDEC probe stands before it is probed again.
const PROBE_RETRY: Duration = Duration::from_secs(60);
/// How long a first decoder waits for an extra lane to yield its session.
const YIELD_WAIT: Duration = Duration::from_secs(30);
/// Device memory an NVDEC lane must leave free when it is granted: room for
/// its own decoder and another file's first decoder (a 4K HEVC decoder's
/// surfaces take about 200 MiB), and a margin.
const NVDEC_HEADROOM_BYTES: u64 = 768 << 20;

pub(crate) struct Pool {
    held: AtomicUsize,
    /// Extra sessions among those held.
    extra: AtomicUsize,
    /// Milliseconds after `EPOCH` before which no extra session is granted.
    paused_until: AtomicU64,
    /// First decoders waiting for extra lanes to yield.
    yielding: AtomicUsize,
    /// Extra sessions returned so far, so a first decoder sees those
    /// returned before it asked lanes to yield.
    returned: AtomicU64,
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now_ms() -> u64 {
    u64::try_from(EPOCH.elapsed().as_millis()).unwrap_or(u64::MAX)
}

static CPU: Pool = Pool::new();
static NVDEC: Pool = Pool::new();

pub(crate) fn pool(kind: Hardware) -> &'static Pool {
    match kind {
        Hardware::Cpu => &CPU,
        Hardware::Nvidia => &NVDEC,
    }
}

/// One decoder session, returned when dropped.
pub(crate) struct Session {
    pool: &'static Pool,
    extra: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.extra {
            // Counted before it leaves `extra`: a first decoder that finds no
            // extra session held then sees it returned.
            self.pool.returned.fetch_add(1, Ordering::SeqCst);
            self.pool.extra.fetch_sub(1, Ordering::SeqCst);
        }
        self.pool.held.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A file's first session: always granted, and counted, so lanes elsewhere
/// see it.
pub(crate) fn first(kind: Hardware) -> Session {
    pool(kind).first()
}

/// One more session of `kind`, within the host's capacity for decoders of
/// `threads` threads each.
pub(crate) fn extra(kind: Hardware, threads: usize) -> Option<Session> {
    let pool = pool(kind);
    // Neither paused nor yielding before the device is asked.
    if !pool.open()
        || (kind == Hardware::Nvidia
            && !nvdec_room(crate::media_video_hardware::free_device_bytes()))
    {
        return None;
    }
    pool.grant(capacity(kind, threads))
}

/// Whether the shared CUDA context's free memory leaves room for one more
/// NVDEC lane: its decoder and another file's first decoder.
fn nvdec_room(free: Option<u64>) -> bool {
    free.is_some_and(|free| free >= NVDEC_HEADROOM_BYTES)
}

/// A first decoder's request that extra lanes yield.
pub(crate) struct Yield {
    pool: &'static Pool,
    /// Extra sessions returned when the first decoder last tried: any
    /// returned since is room to try again.
    since: std::cell::Cell<u64>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Released {
    /// An extra session was returned: try again.
    Yes,
    /// None is held, or none came back within `YIELD_WAIT`: the first
    /// decoder's failure stands, as with one decoder per file.
    No,
    Cancelled,
}

impl Yield {
    /// Wait for an extra session other than the caller's own (`own`: the
    /// caller holds one) to be returned since the first decoder last tried,
    /// or for `stop`. Each `Yes` starts a new try.
    pub(crate) fn released(&self, own: bool, stop: &CancellationToken) -> Released {
        let deadline = Instant::now() + YIELD_WAIT;
        loop {
            // Held first: a session that leaves `extra` was counted returned
            // before it left.
            let others = self
                .pool
                .extra
                .load(Ordering::SeqCst)
                .saturating_sub(usize::from(own));
            let returned = self.pool.returned.load(Ordering::SeqCst);
            if returned > self.since.get() {
                self.since.set(returned);
                return Released::Yes;
            }
            if others == 0 || Instant::now() >= deadline {
                return Released::No;
            }
            if stop.is_cancelled() {
                return Released::Cancelled;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for Yield {
    fn drop(&mut self) {
        self.pool.yielding.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A lane of `kind` could not open its decoder for lack of capacity.
pub(crate) fn pause(kind: Hardware) {
    pool(kind).pause();
}

/// This kind's capacity for decoders of `threads` threads, and the sessions
/// held now.
pub(crate) fn usage(kind: Hardware, threads: usize) -> (usize, usize) {
    (capacity(kind, threads), pool(kind).held())
}

/// Whether a video decoded with `hardware` could be granted a second session
/// at all: false when the setting or the host keeps one decoder per video.
/// The stream's codec may still decode on the CPU instead.
pub(crate) fn may_lane(hardware: Hardware, threads: usize) -> bool {
    [hardware, Hardware::Cpu]
        .into_iter()
        .any(|kind| capacity(kind, threads) >= 2)
}

impl Pool {
    pub(crate) const fn new() -> Self {
        Self {
            held: AtomicUsize::new(0),
            extra: AtomicUsize::new(0),
            paused_until: AtomicU64::new(0),
            yielding: AtomicUsize::new(0),
            returned: AtomicU64::new(0),
        }
    }

    pub(crate) fn first(&'static self) -> Session {
        self.held.fetch_add(1, Ordering::AcqRel);
        Session {
            pool: self,
            extra: false,
        }
    }

    pub(crate) fn grant(&'static self, capacity: usize) -> Option<Session> {
        if !self.open() {
            return None;
        }
        self.held
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |held| {
                (held < capacity).then_some(held + 1)
            })
            .ok()?;
        // A first decoder may have asked lanes to yield since: it counts the
        // extra sessions held once it has, so either it sees this one or this
        // grant sees its request and withdraws.
        self.extra.fetch_add(1, Ordering::SeqCst);
        if self.yielding.load(Ordering::SeqCst) != 0 {
            // Withdrawn, never used: not a session returned for the first
            // decoder.
            self.extra.fetch_sub(1, Ordering::SeqCst);
            self.held.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Session {
            pool: self,
            extra: true,
        })
    }

    /// Neither paused after a lack of capacity nor yielding to a first
    /// decoder: extra sessions may be granted.
    pub(crate) fn open(&self) -> bool {
        self.yielding.load(Ordering::SeqCst) == 0
            && now_ms() >= self.paused_until.load(Ordering::Acquire)
    }

    /// A first decoder of this kind waits for extra lanes to yield.
    pub(crate) fn yielding(&self) -> bool {
        self.yielding.load(Ordering::SeqCst) > 0
    }

    /// Ask extra lanes to yield, for as long as the guard lives: they give
    /// their chunk back and drop their decoder, and none is granted.
    #[cfg(test)]
    pub(crate) fn request_yield(&'static self) -> Yield {
        self.request_yield_since(self.returned())
    }

    /// As `request_yield`, for a first decoder that last tried when
    /// `returned` extra sessions had been returned: those returned since,
    /// even before this request, are room to try again.
    pub(crate) fn request_yield_since(&'static self, returned: u64) -> Yield {
        self.yielding.fetch_add(1, Ordering::SeqCst);
        Yield {
            pool: self,
            since: std::cell::Cell::new(returned),
        }
    }

    /// Extra sessions returned so far.
    pub(crate) fn returned(&self) -> u64 {
        self.returned.load(Ordering::SeqCst)
    }

    pub(crate) fn pause(&self) {
        let until = now_ms().saturating_add(BACKOFF.as_millis() as u64);
        self.paused_until.fetch_max(until, Ordering::AcqRel);
    }

    pub(crate) fn held(&self) -> usize {
        self.held.load(Ordering::Acquire)
    }
}

/// The setting, if valid. An invalid value warns once per value and falls
/// back to the host's capacity, as every Chowder knob falls back to its
/// default. Read on every use, so a process may change it between queries.
fn setting() -> Option<usize> {
    static WARNED: Mutex<Option<String>> = Mutex::new(None);
    let raw = crate::config::env_nonblank(DECODE_SESSIONS)?;
    match raw.trim().parse::<usize>() {
        Ok(sessions) if sessions > 0 => Some(sessions),
        _ => {
            let mut warned = WARNED.lock().unwrap_or_else(|e| e.into_inner());
            if warned.as_deref() != Some(raw.as_str()) {
                crate::config::warn_ignored(
                    DECODE_SESSIONS,
                    &raw,
                    "want a positive integer",
                    "the host's decoder capacity",
                );
                *warned = Some(raw);
            }
            None
        }
    }
}

fn capacity(kind: Hardware, threads: usize) -> usize {
    setting().unwrap_or_else(|| host_capacity(kind, threads))
}

fn host_capacity(kind: Hardware, threads: usize) -> usize {
    match kind {
        Hardware::Cpu => {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            (cores / threads.max(1)).max(1)
        }
        Hardware::Nvidia => nvdec_engines().unwrap_or(0),
    }
}

/// NVDEC engines on the default CUDA device. A success is kept for the
/// process; a failure stands for `PROBE_RETRY`, then is probed again.
fn nvdec_engines() -> Option<usize> {
    static PROBED: Mutex<Option<(Option<usize>, Instant)>> = Mutex::new(None);
    let mut probed = PROBED.lock().unwrap_or_else(|e| e.into_inner());
    match *probed {
        Some((Some(engines), _)) => Some(engines),
        Some((None, at)) if at.elapsed() < PROBE_RETRY => None,
        _ => {
            // In the shared decoder context when one is open, rather than a
            // second context made for the query.
            let engines = crate::media_video_hardware::with_cuda_context(probe_nvdec_engines)
                .unwrap_or_else(|| probe_nvdec_engines(std::ptr::null_mut()));
            *probed = Some((engines, Instant::now()));
            engines
        }
    }
}

/// Engines that decode H.264 4:2:0 at 8 bits, which every NVDEC generation
/// supports. Engines are a property of the device, so videos in other codecs
/// are sized by this count too; one that an engine cannot decode falls back
/// to the CPU and is counted there.
fn probe_nvdec_engines(context: *mut std::ffi::c_void) -> Option<usize> {
    crate::media_video_hardware::nvdec::engines(context)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_sessions_stay_within_capacity_and_return_on_drop() {
        static POOL: Pool = Pool::new();
        let first = POOL.first();
        let extra: Vec<_> = (0..8).filter_map(|_| POOL.grant(4)).collect();
        assert_eq!(extra.len(), 3, "a first session counts against capacity");
        assert!(POOL.grant(4).is_none());
        drop(extra);
        assert_eq!(POOL.held(), 1);
        assert!(POOL.grant(4).is_some());
        drop(first);
        // Over capacity, only first sessions are ever granted.
        let firsts: Vec<_> = (0..6).map(|_| POOL.first()).collect();
        assert!(POOL.grant(4).is_none());
        drop(firsts);
        assert_eq!(POOL.held(), 0);
    }

    #[test]
    fn a_capacity_failure_pauses_extra_sessions_but_never_first_ones() {
        static POOL: Pool = Pool::new();
        POOL.pause();
        assert!(POOL.grant(4).is_none());
        let first = POOL.first();
        assert_eq!(POOL.held(), 1);
        drop(first);
        POOL.paused_until.store(0, Ordering::Release);
        assert!(POOL.grant(4).is_some());
    }

    #[test]
    fn a_first_decoder_waits_for_extra_sessions_to_yield_and_none_are_granted_meanwhile() {
        static POOL: Pool = Pool::new();
        let stop = CancellationToken::new();
        let first = POOL.first();
        // Nothing to yield: the first decoder's failure stands at once.
        assert_eq!(POOL.request_yield().released(false, &stop), Released::No);
        let extra = POOL.grant(4).unwrap();
        let own = POOL.grant(4).unwrap();
        let request = POOL.request_yield();
        assert!(POOL.grant(4).is_none(), "no extra session while yielding");
        assert_eq!(POOL.held(), 3, "a withdrawn grant returns its session");
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            drop(extra);
        });
        // A lane holding `own` waits for someone else's.
        assert_eq!(request.released(true, &stop), Released::Yes);
        releaser.join().unwrap();
        assert_eq!(
            request.released(true, &stop),
            Released::No,
            "only its own is left"
        );
        drop(request);
        assert!(POOL.grant(4).is_some());
        drop((own, first));
        assert_eq!(POOL.held(), 0);
    }

    #[test]
    fn a_first_decoder_sees_sessions_returned_before_it_asked_to_yield() {
        static POOL: Pool = Pool::new();
        let stop = CancellationToken::new();
        let _first = POOL.first();
        let extra = POOL.grant(4).unwrap();
        // The first decoder tries and fails; the lane ends before the request.
        let tried = POOL.returned();
        drop(extra);
        let request = POOL.request_yield_since(tried);
        assert_eq!(request.released(false, &stop), Released::Yes);
        assert_eq!(request.released(false, &stop), Released::No, "once");
        // A grant withdrawn for the request was never room.
        assert!(POOL.grant(4).is_none());
        assert_eq!(request.released(false, &stop), Released::No);
    }

    #[test]
    fn a_yield_wait_returns_promptly_when_the_reader_stops() {
        static POOL: Pool = Pool::new();
        let _first = POOL.first();
        let _held = POOL.grant(4).unwrap();
        let stop = CancellationToken::new();
        let request = POOL.request_yield();
        let canceller = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                stop.cancel();
            })
        };
        let started = Instant::now();
        assert_eq!(request.released(false, &stop), Released::Cancelled);
        assert!(started.elapsed() < Duration::from_secs(1));
        canceller.join().unwrap();
    }

    #[test]
    fn nvdec_lanes_need_room_for_another_first_decoder() {
        assert!(!nvdec_room(None), "no context, no lane");
        assert!(!nvdec_room(Some(NVDEC_HEADROOM_BYTES - 1)));
        assert!(nvdec_room(Some(NVDEC_HEADROOM_BYTES)));
    }

    #[test]
    fn host_capacity_divides_cores_and_never_grants_without_a_probe() {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(host_capacity(Hardware::Cpu, 4), (cores / 4).max(1));
        assert_eq!(host_capacity(Hardware::Cpu, usize::MAX), 1);
        #[cfg(not(chowder_nvdec_probe))]
        assert_eq!(host_capacity(Hardware::Nvidia, 1), 0);
    }

    /// Explicitly invoked on a Linux NVIDIA host; limit it with
    /// `CUDA_VISIBLE_DEVICES`.
    #[test]
    #[ignore = "needs an NVIDIA GPU with NVDEC"]
    fn nvdec_probe_counts_engines_on_the_default_device() {
        let engines = nvdec_engines().expect("NVDEC engines");
        eprintln!("NVDEC engines: {engines}");
        assert!(engines > 0);
        assert_eq!(nvdec_engines(), Some(engines), "probed once");
    }
}
