//! Native pull-based PCM decoding using upstream FFmpeg ownership interfaces.
//! Audio decoding and the input/error boundary shared with native video.
//! No executor, model, cache, Python callback or source scheduler lives here.

use ffmpeg_next as ffmpeg;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::{Arc, OnceLock};
use tokio_util::sync::CancellationToken;

pub const RATE: usize = 16_000;

#[derive(Debug)]
pub enum Error {
    Source(Arc<io::Error>),
    Codec(ffmpeg::Error),
    Hardware(String),
    /// A hardware decoder could not be set up for lack of device capacity
    /// (memory, decoder sessions): another decoder's release may cure it.
    Capacity(String),
    Invalid(&'static str),
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source(error) => write!(f, "source read: {error}"),
            Self::Codec(error) => write!(f, "media decode: {error}"),
            Self::Hardware(message) | Self::Capacity(message) => {
                write!(f, "hardware video decode: {message}")
            }
            Self::Invalid(message) => f.write_str(message),
            Self::Cancelled => f.write_str("source read cancelled"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Source(error) => Some(error.as_ref()),
            Self::Codec(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ffmpeg::Error> for Error {
    fn from(error: ffmpeg::Error) -> Self {
        Self::Codec(error)
    }
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

pub(crate) fn seconds(ticks: i64, time_base: ffmpeg::Rational) -> f64 {
    // Multiply the rational before rounding, preserving strict sampling edges.
    (i128::from(ticks) * i128::from(time_base.numerator())) as f64
        / f64::from(time_base.denominator())
}

pub(crate) fn stream_duration(
    stream: &ffmpeg::Stream<'_>,
    input: &ffmpeg::format::context::Input,
) -> Option<f64> {
    if stream.duration() != ffmpeg::ffi::AV_NOPTS_VALUE {
        Some(seconds(stream.duration(), stream.time_base()))
    } else if input.duration() != ffmpeg::ffi::AV_NOPTS_VALUE {
        Some(input.duration() as f64 / 1_000_000.0)
    } else {
        None
    }
}

pub(crate) fn stream_origin(
    stream: &ffmpeg::Stream<'_>,
    input: &ffmpeg::format::context::Input,
) -> f64 {
    if stream.start_time() != ffmpeg::ffi::AV_NOPTS_VALUE {
        seconds(stream.start_time(), stream.time_base())
    } else {
        // The wrapper does not expose AVFormatContext.start_time.
        let start = unsafe { (*input.as_ptr()).start_time };
        if start == ffmpeg::ffi::AV_NOPTS_VALUE {
            0.0
        } else {
            start as f64 / 1_000_000.0
        }
    }
}

/// Metadata required before bounded transcription planning. Match read_audio's
/// existing duration priority (video, audio, container) and AUDIO time origin.
/// Only demuxer probing: no frame iteration or separate codec context here.
pub fn probe_audio<R: Read + Seek + Send + 'static>(
    source: R,
    stop: CancellationToken,
) -> Result<Option<(Option<f64>, f64)>> {
    let (input, status) = open_input(source, stop)?;
    let Some(audio) = input
        .streams()
        .find(|s| s.parameters().medium() == ffmpeg::media::Type::Audio)
    else {
        return Ok(None);
    };
    let duration = input
        .streams()
        .find(|s| s.parameters().medium() == ffmpeg::media::Type::Video)
        .and_then(|video| stream_duration(&video, &input))
        .or_else(|| stream_duration(&audio, &input));
    status.check()?;
    Ok(Some((duration, stream_origin(&audio, &input))))
}

#[derive(Clone)]
pub(crate) struct Status {
    stop: CancellationToken,
    // Integer AVERROR loses the original source cause. One source-local slot
    // retains it, with no mutex/lock acquisition on successful packet reads.
    failure: Arc<OnceLock<Arc<io::Error>>>,
}

impl Status {
    pub(crate) fn check(&self) -> Result<()> {
        if let Some(error) = self.failure.get() {
            return Err(Error::Source(error.clone()));
        }
        if self.stop.is_cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    pub(crate) fn checked<T>(&self, result: std::result::Result<T, ffmpeg::Error>) -> Result<T> {
        self.check()?;
        result.map_err(Error::Codec)
    }
}

/// One source-authority/error/cancellation boundary shared by audio and video.
pub(crate) fn open_input<R: Read + Seek + Send + 'static>(
    source: R,
    stop: CancellationToken,
) -> Result<(ffmpeg::format::context::Input, Status)> {
    let status = Status {
        stop,
        failure: Arc::new(OnceLock::new()),
    };
    status.check()?;
    // FFmpeg 8 registers codecs itself, but the upstream Rust wrapper still
    // needs initialization for its error-message table. Serialize that one-time
    // initialization before any source/codec operation can format an error.
    static INITIALIZED: OnceLock<std::result::Result<(), ffmpeg::Error>> = OnceLock::new();
    INITIALIZED
        .get_or_init(ffmpeg::init)
        .as_ref()
        .map_err(|error| Error::Codec(*error))?;
    let io = ffmpeg::format::context::StreamIo::from_read_seek(ObservedInput {
        inner: source,
        status: status.clone(),
    })?;
    let mut options = ffmpeg::Dictionary::new();
    options.set("protocol_whitelist", "");
    options.set("enable_drefs", "0");
    options.set("use_absolute_path", "0");
    let stop = status.stop.clone();
    let input = status.checked(ffmpeg::format::input_from_stream_with_interrupt(
        io,
        None,
        Some(options),
        move || stop.is_cancelled(),
    ))?;
    Ok((input, status))
}

struct ObservedInput<R> {
    inner: R,
    status: Status,
}

impl<R> ObservedInput<R> {
    fn error(&self, error: io::Error) -> io::Error {
        let error = Arc::new(error);
        let _ = self.status.failure.set(error.clone());
        io::Error::other(error)
    }
}

impl<R: Read> Read for ObservedInput<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        match self.inner.read(output) {
            // Upstream retries EINTR and polls the same native stop callback.
            Err(error) if error.kind() != io::ErrorKind::Interrupted => Err(self.error(error)),
            result => result,
        }
    }
}

impl<R: Seek> Seek for ObservedInput<R> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        match self.inner.seek(position) {
            // An unsupported/invalid probe seek is not a terminal source read
            // error. Version/transport errors still retain their original cause.
            Err(error)
                if !matches!(
                    error.kind(),
                    io::ErrorKind::Interrupted
                        | io::ErrorKind::InvalidInput
                        | io::ErrorKind::Unsupported
                ) =>
            {
                Err(self.error(error))
            }
            result => result,
        }
    }
}

#[derive(PartialEq, Eq)]
enum Phase {
    Packets,
    DecoderDrain,
    FilterDrain,
    Done,
}

pub struct AudioDecoder {
    input: ffmpeg::format::context::Input,
    decoder: ffmpeg::codec::decoder::Audio,
    decoded: ffmpeg::frame::Audio,
    output: ffmpeg::frame::Audio,
    graph: Option<ffmpeg::filter::Graph>,
    stream: usize,
    time_base: ffmpeg::Rational,
    status: Status,
    phase: Phase,
    origin: f64,
    position: i64,
    pending: Vec<f32>,
    pending_start: i64,
}

pub(crate) fn again(error: ffmpeg::Error) -> bool {
    matches!(error, ffmpeg::Error::Other { errno } if errno == ffmpeg::error::EAGAIN)
}

impl AudioDecoder {
    pub fn open<R: Read + Seek + Send + 'static>(
        source: R,
        origin: f64,
        stop: CancellationToken,
    ) -> Result<Option<Self>> {
        if !origin.is_finite() {
            return Err(Error::Invalid("non-finite source origin"));
        }
        let (input, status) = open_input(source, stop)?;
        // Preserve first-audio-stream selection, not FFmpeg's best-stream policy.
        let Some(stream) = input
            .streams()
            .find(|s| s.parameters().medium() == ffmpeg::media::Type::Audio)
        else {
            return Ok(None);
        };
        let index = stream.index();
        let time_base = stream.time_base();
        if time_base.numerator() <= 0 || time_base.denominator() <= 0 {
            return Err(Error::Invalid("invalid audio stream time base"));
        }
        let context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())?;
        let mut decoder = context.decoder();
        decoder.set_packet_time_base(time_base);
        // Slice threading is the audio codec policy; source admission remains
        // owned by the shared reader scheduler.
        decoder.set_threading(ffmpeg::codec::threading::Config {
            kind: ffmpeg::codec::threading::Type::Slice,
            ..Default::default()
        });
        let decoder = decoder.audio()?;
        Ok(Some(Self {
            input,
            decoder,
            decoded: ffmpeg::frame::Audio::empty(),
            output: ffmpeg::frame::Audio::empty(),
            graph: None,
            stream: index,
            time_base,
            status,
            phase: Phase::Packets,
            origin,
            position: 0,
            pending: Vec::new(),
            pending_start: 0,
        }))
    }

    fn graph(&self, frame: &ffmpeg::frame::Audio) -> Result<ffmpeg::filter::Graph> {
        let mut graph = ffmpeg::filter::Graph::new();
        let mut layout = [0 as std::ffi::c_char; 256];
        // Narrow upstream FFI escape: ChannelLayout has no describe API; masks
        // alone cannot represent custom/unspecified layouts correctly.
        let length = unsafe {
            ffmpeg::ffi::av_channel_layout_describe(
                &frame.channel_layout().0,
                layout.as_mut_ptr(),
                layout.len(),
            )
        };
        if length < 0 {
            return Err(ffmpeg::Error::from(length).into());
        }
        if length as usize >= layout.len() || frame.rate() == 0 {
            return Err(Error::Invalid("invalid decoded audio layout/rate"));
        }
        let layout = unsafe { std::ffi::CStr::from_ptr(layout.as_ptr()) }.to_string_lossy();
        let args = format!(
            "time_base={}:sample_rate={}:sample_fmt={}:channel_layout={}",
            self.time_base,
            frame.rate(),
            frame.format().name(),
            layout
        );
        graph.add(
            &ffmpeg::filter::find("abuffer").ok_or(Error::Invalid("missing abuffer"))?,
            "source",
            &args,
        )?;
        graph.add(
            &ffmpeg::filter::find("abuffersink").ok_or(Error::Invalid("missing abuffersink"))?,
            "sink",
            "",
        )?;
        // Use upstream aformat/auto-aresample for the shared mono float PCM rate.
        // Parser linking is fallible, unlike Context::link's ignored return code.
        graph
            .output("source", 0)?
            .input("sink", 0)?
            .parse(&format!(
                "[source]aformat=sample_rates={RATE}:sample_fmts=flt:channel_layouts=mono[sink]"
            ))?;
        graph.validate()?;
        graph
            .get("sink")
            .expect("created sink")
            .sink()
            .set_frame_size(RATE as u32);
        Ok(graph)
    }

    /// At most one second of mono float PCM. Timeline gaps are emitted in the
    /// same bound; overlap/negative priming is trimmed, never accumulated whole.
    pub fn next_block(&mut self) -> Result<Option<Vec<f32>>> {
        loop {
            self.status.check()?;
            if !self.pending.is_empty() {
                if self.pending_start > self.position {
                    let count = (self.pending_start - self.position).min(RATE as i64) as usize;
                    self.position += count as i64;
                    return Ok(Some(vec![0.0; count]));
                }
                let skip = self
                    .position
                    .saturating_sub(self.pending_start)
                    .min(self.pending.len() as i64) as usize;
                let mut samples = std::mem::take(&mut self.pending);
                samples.drain(..skip);
                self.position = self
                    .position
                    .checked_add(samples.len() as i64)
                    .ok_or(Error::Invalid("audio timeline overflow"))?;
                if !samples.is_empty() {
                    return Ok(Some(samples));
                }
            }
            if self.phase == Phase::Done {
                return Ok(None);
            }
            if let Some(graph) = self.graph.as_mut() {
                let output = &mut self.output;
                let mut sink = graph.get("sink").expect("created sink");
                match sink.sink().frame(output) {
                    Ok(()) => {
                        if output.samples() > RATE
                            || output.channels() != 1
                            || output.format()
                                != ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed)
                        {
                            return Err(Error::Invalid("invalid PCM output block"));
                        }
                        let time_base = sink.sink().time_base();
                        let start = output.pts().map(|pts| {
                            ((pts as f64 * f64::from(time_base) - self.origin) * RATE as f64)
                                .round_ties_even()
                        });
                        if start.is_some_and(|v| {
                            !v.is_finite() || v >= i64::MAX as f64 || v <= i64::MIN as f64
                        }) {
                            return Err(Error::Invalid("audio timeline overflow"));
                        }
                        self.pending_start = start.map_or(self.position, |v| v as i64);
                        if output.samples() != 0 {
                            self.pending = output.plane::<f32>(0).to_vec();
                        }
                        continue;
                    }
                    Err(ffmpeg::Error::Eof) => {
                        self.phase = Phase::Done;
                        continue;
                    }
                    Err(error) if again(error) => (),
                    Err(error) => return Err(error.into()),
                }
            }
            if self.phase == Phase::FilterDrain {
                return Err(Error::Invalid(
                    "resampler requested input after decoder EOF",
                ));
            }
            match self.decoder.receive_frame(&mut self.decoded) {
                Ok(()) => {
                    if self.graph.is_none() {
                        self.graph = Some(self.graph(&self.decoded)?);
                    }
                    self.graph
                        .as_mut()
                        .expect("initialized graph")
                        .get("source")
                        .expect("created source")
                        .source()
                        .add(&self.decoded)?;
                    continue;
                }
                Err(ffmpeg::Error::Eof) => {
                    if let Some(graph) = self.graph.as_mut() {
                        graph
                            .get("source")
                            .expect("created source")
                            .source()
                            .flush()?;
                        self.phase = Phase::FilterDrain;
                    } else {
                        self.phase = Phase::Done;
                    }
                    continue;
                }
                Err(error) if again(error) => (),
                Err(error) => return Err(error.into()),
            }
            if self.phase != Phase::Packets {
                return Err(Error::Invalid("decoder requested packets after EOF"));
            }
            loop {
                self.status.check()?;
                let mut packet = ffmpeg::Packet::empty();
                let result = packet.read(&mut self.input);
                self.status.check()?;
                match result {
                    Ok(()) if packet.stream() == self.stream => {
                        self.decoder.send_packet(&packet)?;
                        break;
                    }
                    Ok(()) => (),
                    Err(ffmpeg::Error::Eof) => {
                        self.decoder.send_eof()?;
                        self.phase = Phase::DecoderDrain;
                        break;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }
}
