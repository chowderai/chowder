//! Native frame rows over the existing source/cancellation owner. No worker pool.
use crate::media_decoder::Error;
use crate::media_video_decoder::{RgbConverter, VideoDecoder, VideoInfo};
use crate::media_video_hardware::Hardware;
use crate::media_video_lanes::{
    Encoder, LaneError, LaneFactory, LanePlan, Lanes, NewEncoder, Recruit,
};
use crate::media_video_policy::{JPEG_QUALITY, JPEG_SUBSAMPLING, LANE_BUFFER_BYTES};
use crate::media_video_sampling::{Sample, SamplingOptions, VideoSampler};
use crate::media_video_sessions::{self as sessions, Session};
use crate::python_bridge::hardware;
use crate::source_io::BufferedSourceReader;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

pyo3::create_exception!(chowder._native, VideoCodecError, PyRuntimeError);

#[pyfunction]
pub(crate) fn _video_encoder_identity(
    py: Python<'_>,
) -> PyResult<(String, &'static str, u32, String)> {
    let (_, host_identity) = decoder_host(py)?;
    Ok((
        format!(
            "native-video-rgb-bilinear-jpeg{JPEG_QUALITY}-{}-v4",
            JPEG_SUBSAMPLING.0
        ),
        env!("CHOWDER_JPEG_VERSION"),
        ffmpeg_next::software::scaling::version(),
        format!(
            "{}:{host_identity}:{}:{}",
            ffmpeg_next::software::scaling::configuration(),
            std::env::consts::OS,
            std::env::consts::ARCH,
        ),
    ))
}

fn decoder_host(py: Python<'_>) -> PyResult<(Hardware, String)> {
    let profile = py
        .import(hardware::MODULE)?
        .getattr(hardware::PLANNING_HARDWARE)?
        .call0()?;
    let accelerator: String = profile.getattr("accelerator")?.extract()?;
    let visibility = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let hardware = Hardware::from_host(&accelerator, visibility.as_deref());
    // Output equivalence is not a resource-planning fingerprint. CPU affinity,
    // RAM/cgroup budgets and machine UUIDs cannot change decoded pixels.
    // The enclosing identity retains build OS/architecture for native SIMD paths,
    // including host-side conversion after GPU decoding. Cross-platform pixel
    // equivalence has not been established.
    // Keep GPU implementation/selection distinctions until equivalence is proven.
    let identity = match hardware {
        Hardware::Cpu => "Cpu".to_owned(),
        Hardware::Nvidia => {
            let devices: Vec<String> = profile.getattr("accelerator_devices")?.extract()?;
            let driver: Option<String> =
                profile.getattr("accelerator_backend_version")?.extract()?;
            format!("Nvidia:{devices:?}:{driver:?}:{visibility:?}")
        }
    };
    Ok((hardware, identity))
}

pub(crate) struct VideoReadOptions {
    pub window_s: f64,
    pub threads: usize,
    pub content: bool,
    pub grid_range: (i64, Option<i64>),
    pub limit: Option<usize>,
    /// The caller allows several decoder lanes: nothing else reads this file
    /// in step with its frames, as transcription does.
    pub lanes: bool,
    /// Advise the source of upcoming seek spans (only the video cursor reads it).
    pub range_hints: bool,
}

impl VideoReadOptions {
    fn decoder_threads(&self, duration: Option<f64>) -> usize {
        // Unknown-length inputs use conservative single-thread decoding.
        let Some(duration) = duration else {
            return 1;
        };
        let count = crate::media_grid_core::window_count(duration, self.window_s);
        let (start, end) = crate::media_grid_core::grid_index_span(count, self.grid_range);
        let rows = end.saturating_sub(start).max(0) as usize;
        let rows = self.limit.map_or(rows, |limit| rows.min(limit));
        if self.content && rows > 1 {
            self.threads
        } else {
            1
        }
    }
}

/// Every native error that ends a video read leaves native code here, so a
/// hardware failure from any step (opening, decoding, a frame's transfer)
/// first retires a failed shared context, and later readers open a fresh one.
fn to_python(error: Error) -> PyErr {
    crate::media_video_hardware::retire_after(&error);
    match error {
        Error::Source(error) => crate::source_io::error_to_python(&error),
        Error::Codec(error) => VideoCodecError::new_err(error.to_string()),
        error @ (Error::Hardware(_) | Error::Capacity(_)) => {
            PyRuntimeError::new_err(error.to_string())
        }
        Error::Invalid(message) => VideoCodecError::new_err(message),
        Error::Cancelled => crate::query_cancel::PythonCancellation::Programmatic.into_pyerr(),
    }
}

pub(crate) struct Encoding {
    rgb: RgbConverter,
    jpeg: turbojpeg::Compressor,
}

impl Encoding {
    pub(crate) fn new(threads: usize) -> PyResult<Self> {
        let mut jpeg = turbojpeg::Compressor::new().map_err(jpeg_error)?;
        jpeg.set_quality(JPEG_QUALITY).map_err(jpeg_error)?;
        jpeg.set_subsamp(JPEG_SUBSAMPLING.1).map_err(jpeg_error)?;
        Ok(Self {
            rgb: RgbConverter::new(threads).map_err(to_python)?,
            jpeg,
        })
    }

    pub(crate) fn encode(&mut self, frame: &ffmpeg_next::frame::Video) -> PyResult<Vec<u8>> {
        self.rgb
            .with_rgb(frame, |pixels, pitch| {
                self.jpeg.compress_to_vec(turbojpeg::Image {
                    pixels,
                    width: frame.width() as usize,
                    height: frame.height() as usize,
                    pitch,
                    format: turbojpeg::PixelFormat::RGB,
                })
            })
            .map_err(to_python)?
            .map_err(jpeg_error)
    }
}

fn jpeg_error(error: turbojpeg::Error) -> PyErr {
    VideoCodecError::new_err(error.to_string())
}

#[cfg(test)]
mod review_tests {
    use super::*;
    use ffmpeg_next::{format::Pixel, frame::Video};

    #[test]
    fn the_first_decoder_and_its_cursor_stop_in_the_lanes_scope() {
        use crate::source_io::{test_gated_reader, Gate};
        use std::sync::atomic::Ordering;
        use std::time::{Duration, Instant};
        // Opening reads the MP4 and MKV fixtures whole; decoding the larger
        // TS file still reads its source.
        const TS: &[u8] = include_bytes!("../tests/data/gops_h264_96x64.ts");
        for lanes in [true, false] {
            let gate = Arc::new(Gate::default());
            let stop = CancellationToken::new();
            let reader = test_gated_reader(Arc::new(TS.to_vec()), gate.clone(), stop.clone());
            let (first, scope) = open_first(reader, 1, &stop, lanes).unwrap();
            let mut decoder = first.unwrap();
            gate.armed.store(true, Ordering::SeqCst);
            let (done, decoded) = std::sync::mpsc::channel();
            let decoding = std::thread::spawn(move || loop {
                match decoder.next_frame() {
                    Ok(true) => {}
                    end => {
                        let _ = done.send(format!("{:?}", end.map_err(|e| e.to_string())));
                        return;
                    }
                }
            });
            let deadline = Instant::now() + Duration::from_secs(10);
            while !gate.waiting.load(Ordering::SeqCst) {
                assert!(
                    Instant::now() < deadline,
                    "lanes {lanes}: decoding never read"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            scope.cancel();
            let end = decoded.recv_timeout(Duration::from_secs(5));
            let reader_cancelled = stop.is_cancelled();
            // Release a read the scope failed to interrupt, so the test fails
            // instead of hanging.
            stop.cancel();
            decoding.join().unwrap();
            let end = end.unwrap_or_else(|_| panic!("lanes {lanes}: the read was not interrupted"));
            assert!(end.starts_with("Err"), "lanes {lanes}: {end}");
            // With lanes the scope is a child; one session stops with the reader.
            assert_eq!(reader_cancelled, !lanes);
        }
    }

    #[test]
    fn threading_respects_effective_rows_and_projection() {
        let mut options = VideoReadOptions {
            window_s: 5.0,
            threads: 4,
            content: true,
            grid_range: (0, None),
            limit: None,
            lanes: false,
            range_hints: false,
        };
        assert_eq!(options.decoder_threads(Some(20.0)), 4);
        options.limit = Some(1);
        assert_eq!(options.decoder_threads(Some(20.0)), 1);
        assert_eq!(options.decoder_threads(None), 1);
        options.limit = None;
        assert_eq!(options.decoder_threads(None), 1);
        options.grid_range = (3, None);
        assert_eq!(options.decoder_threads(Some(20.0)), 1);
        options.grid_range = (0, None);
        options.content = false;
        assert_eq!(options.decoder_threads(Some(20.0)), 1);
    }

    fn frame(pixel: Pixel, width: u32, height: u32) -> Video {
        let mut frame = Video::new(pixel, width, height);
        for plane in 0..frame.planes() {
            for (i, value) in frame.data_mut(plane).iter_mut().enumerate() {
                *value = ((i * 13 + plane * 73) % 251) as u8;
            }
        }
        frame
    }

    fn packed(encoding: &mut Encoding, frame: &Video) -> Vec<u8> {
        let pixels = encoding.rgb.rgb(frame).unwrap();
        encoding
            .jpeg
            .compress_to_vec(turbojpeg::Image {
                pixels: &pixels,
                width: frame.width() as usize,
                height: frame.height() as usize,
                pitch: frame.width() as usize * 3,
                format: turbojpeg::PixelFormat::RGB,
            })
            .unwrap()
    }

    #[test]
    fn borrowed_stride_jpeg_matches_packed_reference_across_geometry_and_negative_stride() {
        let mut direct = Encoding::new(1).unwrap();
        let mut reference = Encoding::new(1).unwrap();
        for (pixel, width, height) in [
            (Pixel::YUV420P, 64, 48),
            (Pixel::RGB24, 63, 47),
            (Pixel::YUV420P, 96, 64),
        ] {
            let frame = frame(pixel, width, height);
            assert_eq!(
                direct.encode(&frame).unwrap(),
                packed(&mut reference, &frame)
            );
        }
        let mut frame = frame(Pixel::RGB24, 63, 47);
        unsafe {
            let raw = frame.as_mut_ptr();
            (*raw).data[0] = (*raw).data[0].add((*raw).linesize[0] as usize * 46);
            (*raw).linesize[0] = -(*raw).linesize[0];
        }
        assert_eq!(
            direct.encode(&frame).unwrap(),
            packed(&mut reference, &frame)
        );
    }

    #[test]
    #[ignore = "explicit alternating encode microbenchmark, not a query speed claim"]
    fn benchmark_borrowed_rgb() {
        let frame = frame(Pixel::YUV420P, 1920, 1080);
        let mut direct = Encoding::new(1).unwrap();
        let mut reference = Encoding::new(1).unwrap();
        assert_eq!(
            direct.encode(&frame).unwrap(),
            packed(&mut reference, &frame)
        );
        for repeat in 0..6 {
            for is_direct in if repeat % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let start = std::time::Instant::now();
                for _ in 0..40 {
                    std::hint::black_box(if is_direct {
                        direct.encode(&frame).unwrap()
                    } else {
                        packed(&mut reference, &frame)
                    });
                }
                eprintln!(
                    "encode_benchmark direct={is_direct} elapsed_ms={}",
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }
}

struct Producer {
    samples: VideoSampler,
    encoding: Option<Encoding>,
    threads: usize,
    /// What reopens the decoder at the next row after a lack of capacity that
    /// other files' extra lanes yielded to, and the session's kind.
    factory: LaneFactory,
    sampling: SamplingOptions,
    limit: Option<usize>,
    pool: Option<&'static sessions::Pool>,
    next: i64,
    /// Returned after the sampler's decoder drops.
    _session: Option<Session>,
}

impl Producer {
    fn next_row(&mut self, stop: &CancellationToken) -> PyResult<Option<(Vec<u8>, Sample)>> {
        let (factory, sampling, limit, next) =
            (&self.factory, &self.sampling, self.limit, self.next);
        let sampled = crate::media_video_lanes::next_recovering(
            &mut self.samples,
            self.pool,
            factory.stop(),
            || crate::media_video_lanes::sampler_at(factory, sampling, limit, next, None),
        );
        let Some(sample) = sampled.map_err(to_python)? else {
            return Ok(None);
        };
        self.next = sample.index + 1;
        let bytes = if sample.has_frame {
            if self.encoding.is_none() {
                self.encoding = Some(Encoding::new(self.threads)?);
            }
            self.encoding
                .as_mut()
                .expect("initialized encoding")
                .encode(self.samples.frame())?
        } else {
            Vec::new()
        };
        if stop.is_cancelled() {
            return Err(to_python(Error::Cancelled));
        }
        Ok(Some((bytes, sample)))
    }
}

#[allow(clippy::large_enum_variant, reason = "one per reader, never moved")]
enum Rows {
    /// One decoder pulled on the caller's thread: no thread, no prefetch.
    Inline(Producer),
    Lanes(Lanes),
}

#[derive(Default)]
struct State {
    rows: Option<Rows>,
    warning: Option<String>,
}

impl State {
    /// Join decoder lanes, with the GIL detached by the caller; dropping them
    /// only signals, since a drop may hold the GIL.
    fn stop_lanes(&mut self) {
        if let Some(Rows::Lanes(lanes)) = self.rows.as_mut() {
            lanes.stop();
        }
    }
}

/// Lanes for this scan, or the first decoder's session back for the inline
/// decoder. Lanes need frames, a known duration, at least two chunks of rows
/// owed and a container that seeks through its keyframe index; the caller has
/// already required a source every cursor reads independently, no transcript
/// and a host that may grant a second session. The first decoder starts alone;
/// once its device is open, lanes take free sessions, and more as other
/// readers return them, so a long video opened while shorter ones held them
/// still gains lanes.
fn lane_plan(
    first: Session,
    decoder: &VideoDecoder,
    options: &SamplingOptions,
    limit: Option<usize>,
    threads: usize,
) -> Result<LanePlan, Session> {
    if !options.content || decoder.seeks_by_bisection() {
        return Err(first);
    }
    let chunks = crate::media_video_lanes::chunks(
        options,
        limit,
        crate::media_video_lanes::chunk_rows(options.window_s),
    );
    if chunks.len() < 2 {
        return Err(first);
    }
    let kind = decoder.decodes_on();
    Ok(LanePlan {
        lanes: 1,
        chunks,
        budget_bytes: LANE_BUFFER_BYTES,
        sessions: vec![first],
        pool: Some(sessions::pool(kind)),
        recruit: Some(Recruit {
            take: Box::new(move || sessions::extra(kind, threads)),
            short: Arc::new(move || sessions::pause(kind)),
        }),
    })
}

/// The first decoder, and the scope it stops in. With lanes, the scope is a
/// child of the reader's token that the first decoder and its cursor share with
/// every lane, so stopping lanes interrupts a read blocked in any of them;
/// otherwise it is the reader's token. `stop` is `reader`'s token.
fn open_first(
    reader: BufferedSourceReader,
    threads: usize,
    stop: &CancellationToken,
    lanes: bool,
) -> Result<(Option<VideoDecoder>, CancellationToken), Error> {
    let (reader, scope) = if lanes {
        reader.scoped()
    } else {
        (reader, stop.clone())
    };
    Ok((VideoDecoder::open(reader, threads, scope.clone())?, scope))
}

pub(crate) fn new_encoder(threads: usize) -> NewEncoder {
    Arc::new(move || {
        let mut encoding = Encoding::new(threads)?;
        Ok(
            Box::new(move |_: &Sample, frame: &ffmpeg_next::frame::Video| encoding.encode(frame))
                as Encoder,
        )
    })
}

#[pyclass(frozen, name = "_VideoReader", module = "chowder._native")]
pub(crate) struct VideoReader {
    state: Mutex<State>,
    stop: CancellationToken,
    info: Option<VideoInfo>,
    /// The kind of decoder session its frames hold, and the decoder threads.
    sessions: Option<(Hardware, usize)>,
}

impl VideoReader {
    pub(crate) fn open(
        py: Python<'_>,
        reader: BufferedSourceReader,
        options: VideoReadOptions,
        stop: CancellationToken,
    ) -> PyResult<Self> {
        if !options.window_s.is_finite() || options.window_s <= 0.0 {
            return Err(PyValueError::new_err(
                "sampling window must be finite and positive",
            ));
        }
        // Observe host identity once through the existing shared planner cache,
        // outside detached decoding. Metadata-only scans do not probe hardware.
        let hardware = if options.content {
            decoder_host(py)?.0
        } else {
            Hardware::Cpu
        };
        // Lanes need a source every cursor reads independently; range advice
        // comes only from a client transport, which is not one. A scan
        // therefore has lanes or advice, never both.
        let lanes = options.lanes && options.content && reader.random_access();
        let (rows, info, held) = py.detach(|| {
            // Whether lanes may run is decided before the first decoder opens,
            // so it opens in their scope; a reader the host or setting keeps
            // to one decoder stays on its own token.
            let lanes = lanes && sessions::may_lane(hardware, options.threads);
            let reopen = reader.reopen_factory();
            // Short refills only while the sampler advises: it advises only
            // when it seeks, so sequential decoding keeps whole refills.
            let partial = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let hints = options
                .range_hints
                .then(|| reader.range_hints())
                .flatten()
                .map(|advise| {
                    let partial = partial.clone();
                    Arc::new(move |ranges: Option<&[(u64, u64)]>| {
                        partial.store(ranges.is_some(), std::sync::atomic::Ordering::Release);
                        advise(ranges);
                    }) as crate::source_io::RangeHints
                });
            debug_assert!(!lanes || hints.is_none());
            let reader = if hints.is_some() {
                reader.with_partial_refills(partial)
            } else {
                reader
            };
            let (first, scope) =
                open_first(reader, options.threads, &stop, lanes).map_err(to_python)?;
            let Some(mut decoder) = first else {
                return Ok::<_, PyErr>((None, None, None));
            };
            let info = decoder.info;
            let threads = options.decoder_threads(info.duration_s);
            decoder.set_threads_before_decode(threads);
            decoder.set_hardware_before_decode(hardware);
            let factory = LaneFactory::new(
                Arc::new(move |stop: &CancellationToken| {
                    // Lanes pass their own scope: cancelling it interrupts reads.
                    let source = reopen(stop).map_err(|e| Error::Source(Arc::new(e)))?;
                    let mut decoder = VideoDecoder::open(source, threads, stop.clone())?.ok_or(
                        Error::Invalid("video stream missing after pinned-source reopen"),
                    )?;
                    decoder.set_hardware_before_decode(hardware);
                    Ok(decoder)
                }),
                stop.clone(),
            );
            let sampling = SamplingOptions {
                window_s: options.window_s,
                duration_s: info.duration_s,
                grid_range: options.grid_range,
                content: options.content,
            };
            // Only decoding scans hold a session: metadata never decodes.
            let held = options.content.then(|| (decoder.decodes_on(), threads));
            let session = held.map(|(kind, _)| sessions::first(kind));
            let session = match session {
                Some(first) if lanes => {
                    match lane_plan(first, &decoder, &sampling, options.limit, threads) {
                        Ok(plan) => {
                            let lanes = Lanes::new(
                                decoder,
                                scope,
                                factory,
                                sampling,
                                options.limit,
                                plan,
                                new_encoder(threads),
                            );
                            return Ok((Some(Rows::Lanes(lanes)), Some(info), held));
                        }
                        Err(first) => Some(first),
                    }
                }
                session => session,
            };
            let retry = factory.clone();
            let samples = VideoSampler::new(decoder, sampling.clone())
                .map_err(to_python)?
                .with_seek_fallback(options.limit, move || retry.decoder())
                .with_range_hints(options.limit, hints);
            let next = samples.next_index();
            Ok((
                Some(Rows::Inline(Producer {
                    samples,
                    encoding: None,
                    threads,
                    factory,
                    sampling,
                    limit: options.limit,
                    pool: held.map(|(kind, _)| sessions::pool(kind)),
                    next,
                    _session: session,
                })),
                Some(info),
                held,
            ))
        })?;
        Ok(Self {
            state: Mutex::new(State {
                rows,
                warning: None,
            }),
            stop,
            info,
            sessions: held,
        })
    }
}

type VideoRow<'py> = (Bound<'py, PyBytes>, i64, Option<i64>, f64, Option<f64>);

#[pymethods]
impl VideoReader {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[getter]
    fn has_video(&self) -> bool {
        self.info.is_some()
    }
    #[getter]
    fn audio_present(&self) -> bool {
        self.info.is_some_and(|info| info.audio_present)
    }
    #[getter]
    fn duration_s(&self) -> Option<f64> {
        self.info.and_then(|info| info.duration_s)
    }
    #[getter]
    fn origin_s(&self) -> Option<f64> {
        self.info.map(|info| info.origin_s)
    }
    #[getter]
    fn dimensions(&self) -> Option<(u32, u32)> {
        self.info.map(|info| (info.width, info.height))
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<VideoRow<'py>>> {
        let row = py.detach(|| {
            let mut state = self
                .state
                .lock()
                .map_err(|_| PyValueError::new_err("video cursor lock poisoned"))?;
            if self.stop.is_cancelled() {
                state.stop_lanes();
                state.rows.take();
                return Err(to_python(Error::Cancelled));
            }
            let (result, warning) = match state.rows.as_mut() {
                None => return Ok(None),
                Some(Rows::Inline(producer)) => {
                    let result = producer.next_row(&self.stop);
                    let warning = producer
                        .samples
                        .take_decode_error()
                        .map(|error| error.to_string());
                    (result, warning)
                }
                Some(Rows::Lanes(lanes)) => match lanes.next() {
                    Ok(Some((_, _, warning))) if self.stop.is_cancelled() => {
                        (Err(to_python(Error::Cancelled)), warning)
                    }
                    Ok(Some((bytes, sample, warning))) => (Ok(Some((bytes, sample))), warning),
                    Ok(None) => (Ok(None), None),
                    Err(LaneError::Native(error)) => (Err(to_python(error)), None),
                    Err(LaneError::Python(error)) => (Err(error), None),
                },
            };
            if warning.is_some() {
                state.warning = warning;
            }
            if !matches!(result, Ok(Some(_))) {
                state.stop_lanes();
                state.rows.take();
            }
            result
        })?;
        Ok(row.map(|(bytes, sample)| {
            (
                PyBytes::new(py, &bytes),
                sample.index,
                sample.count,
                sample.timestamp_s,
                self.duration_s(),
            )
        }))
    }

    /// Decoders this reader has started for its frames: lanes, recruited ones
    /// included, or one inline decoder; 0 once its rows are finished.
    #[getter]
    fn decoder_lanes(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| {
            self.state
                .lock()
                .map(|state| match state.rows.as_ref() {
                    None => 0,
                    Some(Rows::Inline(_)) => 1,
                    Some(Rows::Lanes(lanes)) => lanes.started(),
                })
                .map_err(|_| PyValueError::new_err("video cursor lock poisoned"))
        })
    }

    /// The capacity of the kind of decoder session this reader's frames hold,
    /// and the sessions of that kind held process-wide now; None without
    /// frames.
    #[getter]
    fn decoder_sessions(&self, py: Python<'_>) -> Option<(usize, usize)> {
        // Capacity may probe the driver.
        py.detach(|| {
            self.sessions
                .map(|(kind, threads)| sessions::usage(kind, threads))
        })
    }

    fn take_warning(&self, py: Python<'_>) -> PyResult<Option<String>> {
        py.detach(|| {
            self.state
                .lock()
                .map(|mut state| state.warning.take())
                .map_err(|_| PyValueError::new_err("video cursor lock poisoned"))
        })
    }

    fn close(&self, py: Python<'_>) {
        self.stop.cancel();
        py.detach(|| {
            if let Ok(mut state) = self.state.lock() {
                state.stop_lanes();
                state.rows.take();
            }
        });
    }
}
