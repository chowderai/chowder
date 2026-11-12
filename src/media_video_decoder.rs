//! Native video decoding and pixel conversion. Uses the same owned
//! source boundary as audio; no source scheduler, Python objects or row queue.

use crate::media_decoder::{
    again, open_input, seconds, stream_duration, stream_origin, Error, Result, Status,
};
use crate::media_video_hardware::{self, Hardware};
use ffmpeg_next as ffmpeg;
use std::io::{Read, Seek};
use std::ptr::NonNull;
use tokio_util::sync::CancellationToken;

fn checked_send(
    selection: Option<&media_video_hardware::Selection>,
    sent: std::result::Result<(), ffmpeg::Error>,
) -> Result<()> {
    if let Some(selection) = selection {
        selection.check()?;
        sent.map_err(|error| Error::Hardware(error.to_string()))
    } else {
        sent.map_err(Into::into)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VideoInfo {
    pub audio_present: bool,
    pub origin_s: f64,
    pub duration_s: Option<f64>,
    pub width: u32,
    pub height: u32,
    pub time_base: ffmpeg::Rational,
    pub average_rate: Option<f64>,
}

/// Margin below a caller's threshold inside which frames are always decoded.
/// Skipping is an optimization; erring toward decoding never changes output.
const SKIP_MARGIN_S: f64 = 1e-3;

/// True when an H.264 length-prefixed (avcC) access unit is a picture no other
/// picture references: its first slice NAL has `nal_ref_idc == 0`. Every slice
/// of a reference picture has a non-zero `nal_ref_idc`, so one slice suffices.
/// Anything malformed or without a slice is conservatively "referenced".
fn h264_unreferenced(data: &[u8], length_size: usize) -> bool {
    let mut position = 0usize;
    while position + length_size < data.len() {
        let length = data[position..position + length_size]
            .iter()
            .fold(0usize, |value, byte| (value << 8) | usize::from(*byte));
        let start = position + length_size;
        if length == 0 || start + length > data.len() {
            return false;
        }
        let header = data[start];
        match header & 0x1f {
            1 => return header & 0x60 == 0,
            5 => return false,
            _ => position = start + length,
        }
    }
    false
}

/// A packet the caller can never select and no other picture depends on.
fn unwanted(
    packet: &ffmpeg::Packet,
    skip_before: Option<f64>,
    nal_length_size: Option<usize>,
    info: &VideoInfo,
) -> bool {
    let (Some(before), Some(length_size), Some(pts)) = (skip_before, nal_length_size, packet.pts())
    else {
        return false;
    };
    let time_s = seconds(pts, info.time_base) - info.origin_s;
    time_s < before - SKIP_MARGIN_S
        && !packet.is_key()
        && packet
            .data()
            .is_some_and(|data| h264_unreferenced(data, length_size))
}

pub struct VideoDecoder {
    input: ffmpeg::format::context::Input,
    decoder: Option<ffmpeg::codec::decoder::Video>,
    threads: usize,
    hardware: Hardware,
    // Declared after `decoder`: callbacks stop before their borrowed flag drops.
    hardware_format: Option<media_video_hardware::Selection>,
    frame: ffmpeg::frame::Video,
    stream: usize,
    status: Status,
    draining: bool,
    done: bool,
    /// avcC NAL length size for H.264 streams; None disables skipping.
    nal_length_size: Option<usize>,
    /// Media-relative time before which the caller selects no frame.
    skip_before: Option<f64>,
    /// File position of the last keyframe packet sent since opening or seeking.
    key_position: Option<i64>,
    /// That keyframe's presentation timestamp, in stream ticks.
    key_pts: Option<i64>,
    pub info: VideoInfo,
    /// Pictures the decoder has returned, so tests can measure decode work.
    #[cfg(test)]
    pub(crate) emitted: usize,
    /// Byte spans of every packet read, of any stream.
    #[cfg(test)]
    pub(crate) packets: Vec<(u64, u64)>,
}

impl VideoDecoder {
    pub fn open<R: Read + Seek + Send + 'static>(
        source: R,
        threads: usize,
        stop: CancellationToken,
    ) -> Result<Option<Self>> {
        if threads == 0 || threads > i32::MAX as usize {
            return Err(Error::Invalid(
                "video threads must be a positive bounded count",
            ));
        }
        let (input, status) = open_input(source, stop)?;
        let Some(stream) = input
            .streams()
            .find(|s| s.parameters().medium() == ffmpeg::media::Type::Video)
        else {
            return Ok(None);
        };
        let time_base = stream.time_base();
        if time_base.numerator() <= 0 || time_base.denominator() <= 0 {
            return Err(Error::Invalid("invalid video time base"));
        }
        let origin_s = stream_origin(&stream, &input);
        let duration_s = stream_duration(&stream, &input);
        let index = stream.index();
        let rate = f64::from(stream.avg_frame_rate());
        // The wrapper has no parameter dimension getters. Read only the public
        // AVCodecParameters owned by this live stream; opening a codec merely
        // to inspect dimensions would allocate workers for metadata-only scans.
        let parameters = stream.parameters();
        let (width, height, nal_length_size) = unsafe {
            let p = &*parameters.as_ptr();
            let extradata = if p.extradata.is_null() || p.extradata_size < 7 {
                &[][..]
            } else {
                std::slice::from_raw_parts(p.extradata, p.extradata_size as usize)
            };
            // avcC (ISO/IEC 14496-15) starts with configurationVersion 1; its
            // fifth byte carries lengthSizeMinusOne. Annex B streams keep None.
            let nal_length_size = (p.codec_id == ffmpeg::ffi::AVCodecID::AV_CODEC_ID_H264
                && extradata.first() == Some(&1))
            .then(|| usize::from(extradata[4] & 3) + 1);
            (
                p.width.max(0) as u32,
                p.height.max(0) as u32,
                nal_length_size,
            )
        };
        let info = VideoInfo {
            audio_present: input
                .streams()
                .any(|s| s.parameters().medium() == ffmpeg::media::Type::Audio),
            origin_s,
            duration_s,
            width,
            height,
            time_base,
            average_rate: (rate.is_finite() && rate > 0.0).then_some(rate),
        };
        Ok(Some(Self {
            input,
            decoder: None,
            threads,
            hardware: Hardware::Cpu,
            hardware_format: None,
            frame: ffmpeg::frame::Video::empty(),
            stream: index,
            status,
            draining: false,
            done: false,
            nal_length_size,
            skip_before: None,
            key_position: None,
            key_pts: None,
            info,
            #[cfg(test)]
            emitted: 0,
            #[cfg(test)]
            packets: Vec::new(),
        }))
    }

    /// Retain one decoded frame. Consumers convert only selected frames; the
    /// next pull replaces this slot instead of accumulating decoded pictures.
    pub fn next_frame(&mut self) -> Result<bool> {
        self.ensure_decoder()?;
        let decoder = self.decoder.as_mut().expect("initialized decoder");
        loop {
            self.status.check()?;
            if self.done {
                return Ok(false);
            }
            let received = decoder.receive_frame(&mut self.frame);
            if let Some(selection) = &self.hardware_format {
                selection.check()?;
            }
            match received {
                Ok(()) => {
                    if self
                        .hardware_format
                        .as_ref()
                        .is_some_and(|selection| self.frame.format() != selection.format)
                    {
                        return Err(Error::Hardware("decoder returned a software frame".into()));
                    }
                    #[cfg(test)]
                    {
                        self.emitted += 1;
                    }
                    return Ok(true);
                }
                Err(ffmpeg::Error::Eof) => {
                    self.done = true;
                    return Ok(false);
                }
                Err(error) if again(error) => (),
                Err(error) if self.hardware_format.is_some() => {
                    return Err(Error::Hardware(error.to_string()))
                }
                Err(error) => return Err(error.into()),
            }
            if self.draining {
                return Err(Error::Invalid("video decoder requested packets after EOF"));
            }
            loop {
                self.status.check()?;
                let mut packet = ffmpeg::Packet::empty();
                let result = packet.read(&mut self.input);
                self.status.check()?;
                #[cfg(test)]
                if result.is_ok() && packet.position() >= 0 {
                    let start = packet.position() as u64;
                    self.packets.push((start, start + packet.size() as u64));
                }
                match result {
                    Ok(()) if packet.stream() == self.stream => {
                        if unwanted(&packet, self.skip_before, self.nal_length_size, &self.info) {
                            continue;
                        }
                        if packet.is_key() && packet.position() >= 0 {
                            self.key_position = Some(packet.position() as i64);
                            self.key_pts = packet.pts();
                        }
                        let sent = decoder.send_packet(&packet);
                        checked_send(self.hardware_format.as_ref(), sent)?;
                        break;
                    }
                    Ok(()) => (),
                    Err(ffmpeg::Error::Eof) => {
                        let sent = decoder.send_eof();
                        checked_send(self.hardware_format.as_ref(), sent)?;
                        self.draining = true;
                        break;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }

    fn ensure_decoder(&mut self) -> Result<()> {
        self.status.check()?;
        if self.decoder.is_none() {
            let stream = self
                .input
                .stream(self.stream)
                .ok_or(Error::Invalid("missing video stream"))?;
            let context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())?;
            let mut decoder = context.decoder();
            self.hardware_format = media_video_hardware::configure(&mut decoder, self.hardware)?;
            decoder.set_packet_time_base(self.info.time_base);
            decoder.set_threading(ffmpeg::codec::threading::Config::count(self.threads));
            // Upstream's Type enum cannot represent AUTO = FRAME | SLICE.
            unsafe {
                (*decoder.as_mut_ptr()).thread_type = if self.threads > 1 {
                    ffmpeg::ffi::FF_THREAD_FRAME | ffmpeg::ffi::FF_THREAD_SLICE
                } else {
                    ffmpeg::ffi::FF_THREAD_SLICE
                };
            }
            self.decoder = Some(decoder.video().map_err(|error| {
                if self.hardware_format.is_some() {
                    media_video_hardware::setup_error(error.to_string())
                } else {
                    error.into()
                }
            })?);
            self.status.check()?;
        }
        Ok(())
    }

    /// Declare that no frame before `time_s` (media-relative) will be selected.
    /// Pictures before it that no other picture references are then never sent
    /// to the decoder: they cannot affect any later picture, so every selected
    /// frame decodes identically. Referenced pictures are always decoded.
    pub(crate) fn skip_unreferenced_before(&mut self, time_s: Option<f64>) {
        self.skip_before = time_s;
    }

    pub(crate) fn set_threads_before_decode(&mut self, threads: usize) {
        assert!(self.decoder.is_none());
        self.threads = threads;
    }

    pub(crate) fn set_hardware_before_decode(&mut self, hardware: Hardware) {
        assert!(self.decoder.is_none());
        self.hardware = hardware;
    }

    /// The hardware this decoder's pictures will be decoded on, before it
    /// opens any device: CPU when the codec has no configuration for the
    /// hardware it was given.
    pub(crate) fn decodes_on(&self) -> Hardware {
        let codec = self
            .input
            .stream(self.stream)
            .map_or(ffmpeg::ffi::AVCodecID::AV_CODEC_ID_NONE, |stream| {
                stream.parameters().id().into()
            });
        media_video_hardware::decodes_on(self.hardware, codec)
    }

    #[cfg(test)]
    pub(crate) fn decoder_started(&self) -> bool {
        self.decoder.is_some()
    }

    pub fn frame(&self) -> &ffmpeg::frame::Video {
        &self.frame
    }

    pub(crate) fn check_status(&self) -> Result<()> {
        self.status.check()
    }

    pub fn timestamp_s(&self) -> Option<f64> {
        self.frame
            .pts()
            .map(|pts| seconds(pts, self.info.time_base) - self.info.origin_s)
    }

    /// Seek the source for every demuxer seek instead of reading through gaps.
    /// FFmpeg treats a custom input as a network stream: indexed demuxers size
    /// its buffer to the container's interleaving and then read across gaps up
    /// to 1.5 times that size (`ff_configure_buffers_for_index`). A source
    /// fetched by advised range must not be read across the gaps between
    /// samples; the source cursor's own buffer still serves nearby seeks.
    ///
    /// Such a decoder also discards every stream but its video: the demuxer then
    /// skips their samples instead of reading them, so the bytes it needs are
    /// the video stream's alone and advice need not follow audio, subtitle or
    /// data tracks. Decoded frames do not depend on other streams.
    pub(crate) fn seek_directly(&mut self) {
        // SAFETY: the I/O context and streams of this live input; public fields
        // that select buffered or direct access and which streams' packets the
        // demuxer returns, never the bytes of the video stream's packets.
        unsafe {
            let context = self.input.as_mut_ptr();
            (*(*context).pb).direct = 1;
            let streams =
                std::slice::from_raw_parts((*context).streams, (*context).nb_streams as usize);
            for (index, &stream) in streams.iter().enumerate() {
                if index != self.stream {
                    (*stream).discard = ffmpeg::ffi::AVDiscard::AVDISCARD_ALL;
                }
            }
        }
    }

    /// The bytes the demuxer reads to decode the first frame at or after
    /// `time_s` (media-relative), estimated from the video stream's own index:
    /// from the keyframe a seek restarts at to its first entry past the decode
    /// margin, `margin_s` or the frames frame threading and B-frame reordering
    /// hold back when they take longer. Only the video stream counts: an advised
    /// decoder discards the others (`seek_directly`). Prefetch advice only;
    /// None when the container keeps no index for the video stream (MPEG-TS/PS,
    /// Ogg) or its index does not reach `time_s` (a fragmented file indexes
    /// fragments as it reads them). A span past a sized index runs through its
    /// last sample; past a keyframe index (Matroska cues mark cluster starts),
    /// to the end of the file.
    pub(crate) fn index_span(&self, time_s: f64, margin_s: f64) -> Option<(u64, u64)> {
        // Absolute stream ticks, the index's own unit.
        let ticks = |stream: *const ffmpeg::ffi::AVStream, absolute_s: f64| {
            // SAFETY: a stream of this live input.
            let time_base = unsafe { (*stream).time_base };
            let ticks = absolute_s * f64::from(time_base.den) / f64::from(time_base.num);
            (time_base.num > 0
                && time_base.den > 0
                && ticks.is_finite()
                && ticks > i64::MIN as f64
                && ticks < i64::MAX as f64)
                .then_some(ticks as i64)
        };
        // SAFETY: the stream belongs to this live input; index entries are read,
        // not retained, and nothing else uses the context meanwhile.
        unsafe {
            let context = self.input.as_ptr();
            // Demuxers that seek by bisection or index only what they have read
            // (MPEG-TS/PS, Ogg) hold probe points, not a map of the file.
            let flags = (*(*context).iformat).flags;
            if flags & (ffmpeg::ffi::AVFMT_TS_DISCONT | ffmpeg::ffi::AVFMT_GENERIC_INDEX) != 0 {
                return None;
            }
            let video = *(*context).streams.add(self.stream);
            let entry = |ticks, flags| {
                let found = ffmpeg::ffi::av_index_search_timestamp(video, ticks, flags);
                ffmpeg::ffi::avformat_index_get_entry(video, found).as_ref()
            };
            let count = ffmpeg::ffi::avformat_index_get_entries_count(video);
            let last = ffmpeg::ffi::avformat_index_get_entry(video, count - 1).as_ref()?;
            let past = |entry: &ffmpeg::ffi::AVIndexEntry| {
                u64::try_from(entry.pos)
                    .ok()
                    .map(|pos| pos.saturating_add(entry.size().max(0) as u64))
            };
            let target = time_s + self.info.origin_s;
            // Index times may be decode times (MP4), which lead presentation
            // times by the B-frame reordering delay; a seek restarts from a
            // keyframe presented at or before `time_s`. Searching that much
            // earlier can only start a span early, never late. Frame threading
            // holds back one frame per extra thread before the target emerges.
            let (delay_s, held_s) = self.info.average_rate.map_or((0.0, 0.0), |rate| {
                let delay = f64::from((*(*video).codecpar).video_delay.max(0));
                (
                    (delay + 1.0) / rate,
                    (delay + self.threads as f64 + 1.0) / rate,
                )
            });
            // A sample index that ends before the row (allowing for decode times
            // leading presentation) has not read that far (fragments): advice
            // would only guess. A keyframe index ends at the last keyframe,
            // which may precede the row.
            if last.size() > 0
                && seconds(last.timestamp, (*video).time_base.into()) + delay_s < target
            {
                return None;
            }
            let key = entry(
                ticks(video, target - delay_s)?,
                ffmpeg::ffi::AVSEEK_FLAG_BACKWARD,
            )
            .or_else(|| ffmpeg::ffi::avformat_index_get_entry(video, 0).as_ref())?;
            let start = u64::try_from(key.pos).ok()?;
            let horizon = target + margin_s.max(held_s);
            let end = match entry(ticks(video, horizon)?, ffmpeg::ffi::AVSEEK_FLAG_ANY) {
                Some(next) => past(next)?,
                None if last.size() > 0 => past(last)?,
                None => u64::MAX,
            };
            (start < end).then_some((start, end))
        }
    }

    fn seek_ticks(&self, time_s: f64) -> Result<i64> {
        let ticks = (time_s + self.info.origin_s) / f64::from(self.info.time_base);
        if !ticks.is_finite() || ticks <= i64::MIN as f64 || ticks >= i64::MAX as f64 {
            return Err(Error::Invalid("invalid video seek timestamp"));
        }
        Ok(ticks as i64)
    }

    /// The last keyframe sent to the decoder since opening or seeking: its file
    /// position and media-relative presentation time.
    pub(crate) fn last_keyframe(&self) -> Option<(i64, Option<f64>)> {
        let time = |pts| seconds(pts, self.info.time_base) - self.info.origin_s;
        self.key_position
            .map(|position| (position, self.key_pts.map(time)))
    }

    /// Whether a seek to `time_s` would restart decoding from a keyframe later
    /// in the file than the last one already sent to the decoder, predicted from
    /// the container's index without reading media. None when no keyframe has
    /// been sent or the index does not reach `time_s` (it may be built while
    /// reading). Demuxers that seek by binary search (MPEG-TS/PS, Ogg) index
    /// only probe points, so callers check a prediction against the keyframes
    /// they actually decode.
    pub(crate) fn seek_restarts_later(&self, time_s: f64) -> Option<bool> {
        let position = self.key_position?;
        let ticks = self.seek_ticks(time_s).ok()?;
        // SAFETY: the stream belongs to this live input; the index entries are
        // read, not retained, and nothing else uses the context meanwhile.
        unsafe {
            let stream = *(*self.input.as_ptr()).streams.add(self.stream);
            let entry_at = |ticks| {
                let found = ffmpeg::ffi::av_index_search_timestamp(
                    stream,
                    ticks,
                    ffmpeg::ffi::AVSEEK_FLAG_BACKWARD,
                );
                ffmpeg::ffi::avformat_index_get_entry(stream, found).as_ref()
            };
            // Index times are decode times in some containers (MP4) and
            // presentation times in others (Matroska). The current keyframe's
            // own entry gives the offset: the B-frame reordering delay or 0.
            let delay = self
                .key_pts
                .and_then(|pts| Some(pts - entry_at(pts)?.timestamp))
                .unwrap_or(0)
                .max(0);
            let ticks = ticks.saturating_sub(delay);
            if entry_at(ticks).is_some_and(|entry| entry.pos > position) {
                return Some(true);
            }
            // Ruling a later keyframe out needs an index that reaches `time_s`.
            let count = ffmpeg::ffi::avformat_index_get_entries_count(stream);
            let last = ffmpeg::ffi::avformat_index_get_entry(stream, count.max(1) - 1);
            (!last.is_null() && (*last).timestamp >= ticks && entry_at(ticks).is_some())
                .then_some(false)
        }
    }

    /// Whether seeks search timestamps by bisection, as formats with timestamp
    /// discontinuities (MPEG-TS/PS, Ogg) do, rather than resolving through a
    /// container keyframe index (MP4/MOV sample tables, Matroska cues).
    pub(crate) fn seeks_by_bisection(&self) -> bool {
        // SAFETY: the format descriptor belongs to this live input.
        let flags = unsafe { (*(*self.input.as_ptr()).iformat).flags };
        flags & ffmpeg::ffi::AVFMT_TS_DISCONT != 0
    }

    /// Seek to a keyframe at/before the requested media-relative timestamp.
    /// Source errors and cancellation are never converted into codec fallback.
    pub fn seek(&mut self, time_s: f64) -> Result<()> {
        let ticks = self.seek_ticks(time_s)?;
        self.status.check()?;
        // The wrapper's seek uses global microseconds/avformat_seek_file, not
        // the stream-timebase/backward av_seek_frame contract needed here.
        let result = unsafe {
            ffmpeg::ffi::av_seek_frame(
                self.input.as_mut_ptr(),
                self.stream as i32,
                ticks,
                ffmpeg::ffi::AVSEEK_FLAG_BACKWARD,
            )
        };
        self.status.check()?;
        if result < 0 {
            return Err(ffmpeg::Error::from(result).into());
        }
        if let Some(decoder) = self.decoder.as_mut() {
            decoder.flush();
        }
        self.key_position = None;
        self.key_pts = None;
        self.draining = false;
        self.done = false;
        Ok(())
    }
}

/// Reusable upstream dynamic scaler. One exclusive owner; no shared access or
/// hand-written pixel conversion/color model.
pub struct RgbConverter {
    context: Scaler,
    normalization: Option<Scaler>,
}

struct Scaler {
    context: NonNull<ffmpeg::ffi::SwsContext>,
}

// SAFETY: This owns the context, not a borrowed pointer. Every operation needs
// &mut self; no context or frame pointers escape a call. In pinned FFmpeg 8.1.2,
// libswscale/graph.c runs slices synchronously via avpriv_slicethread_execute,
// and graph_free joins workers before release. The context and worker state
// live on the heap, with no caller-thread affinity. Ownership can therefore move
// between blocking workers after a call completes. This intentionally is NOT Sync.
unsafe impl Send for RgbConverter {}

impl Scaler {
    fn new(threads: usize) -> Result<Self> {
        if threads == 0 || threads > i32::MAX as usize {
            return Err(Error::Invalid("invalid scaler thread count"));
        }
        // ffmpeg-next's high-level scaler exposes only the legacy sws_scale API.
        // Use the pinned public frame-aware API with RAII.
        let context = NonNull::new(unsafe { ffmpeg::ffi::sws_alloc_context() })
            .ok_or(Error::Invalid("could not allocate scaler"))?;
        unsafe {
            (*context.as_ptr()).threads = threads as i32;
            (*context.as_ptr()).flags = ffmpeg::ffi::SwsFlags::SWS_BILINEAR as u32;
        }
        Ok(Self { context })
    }
}

impl RgbConverter {
    pub fn new(threads: usize) -> Result<Self> {
        Ok(Self {
            context: Scaler::new(threads)?,
            normalization: None,
        })
    }

    fn normalize_nv12(&mut self, source: &ffmpeg::frame::Video) -> Result<ffmpeg::frame::Video> {
        // Keep each format pair cached independently. Sharing the RGB context
        // rebuilds its graph and thread pool twice per frame. This layout-only
        // conversion needs no additional worker pool.
        if self.normalization.is_none() {
            self.normalization = Some(Scaler::new(1)?);
        }
        let mut planar = ffmpeg::frame::Video::empty();
        planar.set_format(ffmpeg::format::Pixel::YUV420P);
        planar.set_width(source.width());
        planar.set_height(source.height());
        unsafe {
            let result = ffmpeg::ffi::av_frame_copy_props(planar.as_mut_ptr(), source.as_ptr());
            if result < 0 {
                return Err(ffmpeg::Error::from(result).into());
            }
            let result = ffmpeg::ffi::sws_scale_frame(
                self.normalization.as_ref().unwrap().context.as_ptr(),
                planar.as_mut_ptr(),
                source.as_ptr(),
            );
            if result < 0 {
                return Err(ffmpeg::Error::from(result).into());
            }
        }
        Ok(planar)
    }

    #[cfg(test)]
    pub fn rgb(&mut self, frame: &ffmpeg::frame::Video) -> Result<Vec<u8>> {
        self.with_rgb(frame, |pixels, pitch| {
            let stride = frame.width() as usize * 3;
            let mut packed = Vec::new();
            packed
                .try_reserve_exact(stride * frame.height() as usize)
                .map_err(|_| Error::Invalid("RGB allocation failed"))?;
            for row in pixels.chunks(pitch) {
                packed.extend_from_slice(&row[..stride]);
            }
            Ok(packed)
        })?
    }

    /// Borrow RGB pixels only while their owning AVFrame is alive. The normal
    /// positive-stride path does not allocate/copy a packed full-frame Vec.
    pub fn with_rgb<T>(
        &mut self,
        frame: &ffmpeg::frame::Video,
        consume: impl FnOnce(&[u8], usize) -> T,
    ) -> Result<T> {
        let width = frame.width() as usize;
        let height = frame.height() as usize;
        let stride = width
            .checked_mul(3)
            .ok_or(Error::Invalid("RGB width overflow"))?;
        let size = stride
            .checked_mul(height)
            .filter(|_| width > 0 && height > 0)
            .ok_or(Error::Invalid("invalid RGB dimensions"))?;
        // Refcount the buffers, not a deep frame clone; normalize only temporary
        // metadata so reserved HDR tags don't request a transfer conversion.
        let mut source = ffmpeg::frame::Video::empty();
        let mut output = ffmpeg::frame::Video::empty();
        unsafe {
            // Download only frames selected by the existing sampler. FFmpeg
            // owns allocation and synchronization for CUDA frames.
            let hardware = !(*frame.as_ptr()).hw_frames_ctx.is_null();
            let result = if hardware {
                let result =
                    ffmpeg::ffi::av_hwframe_transfer_data(source.as_mut_ptr(), frame.as_ptr(), 0);
                if result < 0 {
                    return Err(Error::Hardware(format!(
                        "frame transfer: {}",
                        ffmpeg::Error::from(result)
                    )));
                }
                ffmpeg::ffi::av_frame_copy_props(source.as_mut_ptr(), frame.as_ptr())
            } else {
                ffmpeg::ffi::av_frame_ref(source.as_mut_ptr(), frame.as_ptr())
            };
            if result < 0 {
                return Err(ffmpeg::Error::from(result).into());
            }
            // Apply the same metadata policy before either scaling operation;
            // layout normalization must not accidentally request HDR conversion.
            source.set_color_transfer_characteristic(
                ffmpeg::color::TransferCharacteristic::Unspecified,
            );
            source.set_color_primaries(ffmpeg::color::Primaries::Unspecified);
            if hardware && source.format() == ffmpeg::format::Pixel::NV12 {
                // Equal YUV samples must use the same RGB conversion path as
                // software H264, independent of hardware's interleaved layout.
                source = self.normalize_nv12(&source)?;
            }
            let result = ffmpeg::ffi::av_frame_copy_props(output.as_mut_ptr(), frame.as_ptr());
            if result < 0 {
                return Err(ffmpeg::Error::from(result).into());
            }
        }
        output
            .set_color_transfer_characteristic(ffmpeg::color::TransferCharacteristic::Unspecified);
        output.set_color_primaries(ffmpeg::color::Primaries::Unspecified);
        output.set_format(ffmpeg::format::Pixel::RGB24);
        output.set_width(frame.width());
        output.set_height(frame.height());
        let result = unsafe {
            ffmpeg::ffi::sws_scale_frame(
                self.context.context.as_ptr(),
                output.as_mut_ptr(),
                source.as_ptr(),
            )
        };
        if result < 0 {
            return Err(ffmpeg::Error::from(result).into());
        }
        // Swscale may alias an already-RGB input. Honor signed stride instead
        // of constructing an unchecked slice with a cast negative linesize.
        unsafe {
            let data = (*output.as_ptr()).data[0];
            let linesize = (*output.as_ptr()).linesize[0] as isize;
            if data.is_null() || linesize.unsigned_abs() < stride {
                return Err(Error::Invalid("invalid RGB plane"));
            }
            if linesize > 0 {
                let pitch = linesize as usize;
                let length = pitch
                    .checked_mul(height - 1)
                    .and_then(|n| n.checked_add(stride))
                    .ok_or(Error::Invalid("RGB plane overflow"))?;
                return Ok(consume(std::slice::from_raw_parts(data, length), pitch));
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size)
                .map_err(|_| Error::Invalid("RGB allocation failed"))?;
            for row in 0..height {
                let offset = linesize
                    .checked_mul(row as isize)
                    .ok_or(Error::Invalid("RGB row overflow"))?;
                bytes.extend_from_slice(std::slice::from_raw_parts(data.offset(offset), stride));
            }
            Ok(consume(&bytes, stride))
        }
    }
}

impl Drop for Scaler {
    fn drop(&mut self) {
        let mut pointer = self.context.as_ptr();
        unsafe {
            ffmpeg::ffi::sws_free_context(&mut pointer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Cursor, SeekFrom};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    /// Synthetic `testsrc2` H.264 (avcC) with B-frames, no B-pyramid and one
    /// 6 s GOP: 1 I, 72 P and 77 non-reference B pictures.
    const B_FRAMES: &[u8] = include_bytes!("../tests/data/bframes_h264_96x64.mp4");

    /// A decoded frame's timestamp and RGB pixels.
    type Decoded = (Option<i64>, Vec<u8>);

    /// Every frame at or after `from` (with skipping before it when `skip`),
    /// plus the number of frames the decoder emitted.
    fn frames_from(from: f64, skip: bool, seek: bool) -> (Vec<Decoded>, usize) {
        let mut decoder =
            VideoDecoder::open(Cursor::new(B_FRAMES.to_vec()), 1, CancellationToken::new())
                .unwrap()
                .unwrap();
        if seek {
            decoder.seek(from).unwrap();
        }
        if skip {
            decoder.skip_unreferenced_before(Some(from));
        }
        let mut rgb = RgbConverter::new(1).unwrap();
        let (mut frames, mut emitted) = (Vec::new(), 0);
        while decoder.next_frame().unwrap() {
            emitted += 1;
            if decoder.timestamp_s().unwrap() >= from {
                frames.push((
                    decoder.frame().timestamp(),
                    rgb.rgb(decoder.frame()).unwrap(),
                ));
            }
        }
        (frames, emitted)
    }

    #[test]
    fn skipping_unreferenced_pictures_never_changes_selected_frames() {
        let (all, total) = frames_from(0.0, false, false);
        assert_eq!(total, 150);
        for from in [0.04, 0.5, 1.37, 2.0, 3.33, 5.9] {
            for seek in [false, true] {
                let (reference, _) = frames_from(from, false, seek);
                let (skipped, emitted) = frames_from(from, true, seek);
                // Same frames, same order, identical pixels at and after `from`.
                assert!(
                    skipped == reference,
                    "frames differ from {from}s (seek {seek})"
                );
                if !seek {
                    assert!(reference[..] == all[total - reference.len()..]);
                }
                // Skipping actually happened: fewer pictures decoded before `from`.
                if from >= 0.5 {
                    assert!(emitted < total, "no picture skipped before {from}s");
                }
            }
        }
    }

    #[test]
    fn nv12_normalization_reuses_separate_scaler_and_preserves_pixels() {
        let mut source = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::NV12, 4, 4);
        source.data_mut(0).fill(100);
        source.data_mut(1).fill(128);
        let mut expected = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 4, 4);
        expected.data_mut(0).fill(100);
        expected.data_mut(1).fill(128);
        expected.data_mut(2).fill(128);
        let pixels = RgbConverter::new(1).unwrap().rgb(&expected).unwrap();
        let mut converter = RgbConverter::new(2).unwrap();
        assert!(converter.normalization.is_none());
        let mut previous = None;
        for _ in 0..3 {
            let planar = converter.normalize_nv12(&source).unwrap();
            let normalization = converter.normalization.as_ref().unwrap().context;
            assert_ne!(normalization, converter.context.context);
            if let Some(previous) = previous {
                assert_eq!(normalization, previous);
            }
            previous = Some(normalization);
            assert_eq!(converter.rgb(&planar).unwrap(), pixels);
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "explicit NVIDIA gate with CHOWDER_TEST_VIDEO_HARDWARE_SOURCE"]
    fn hardware_frames_match_cpu_timestamps_and_sampled_pixels() {
        let path = std::env::var("CHOWDER_TEST_VIDEO_HARDWARE_SOURCE").unwrap();
        let mut cpu = VideoDecoder::open(
            std::fs::File::open(&path).unwrap(),
            4,
            CancellationToken::new(),
        )
        .unwrap()
        .unwrap();
        let mut hardware = VideoDecoder::open(
            std::fs::File::open(&path).unwrap(),
            4,
            CancellationToken::new(),
        )
        .unwrap()
        .unwrap();
        hardware.set_hardware_before_decode(Hardware::Nvidia);
        let mut cpu_rgb = RgbConverter::new(4).unwrap();
        let mut hardware_rgb = RgbConverter::new(4).unwrap();
        let mut frames = 0;
        loop {
            let expected = cpu.next_frame().unwrap();
            assert_eq!(hardware.next_frame().unwrap(), expected);
            if !expected {
                break;
            }
            assert!(
                hardware.hardware_format.is_some(),
                "gate must actually select hardware"
            );
            assert_eq!(hardware.frame().timestamp(), cpu.frame().timestamp());
            // Check all frames in tiny synthetic fixtures as well as periodic
            // samples throughout full-length recordings.
            if frames < 30 || frames % 150 == 0 {
                let expected = cpu_rgb.rgb(cpu.frame()).unwrap();
                let actual = hardware_rgb.rgb(hardware.frame()).unwrap();
                assert!(actual == expected, "sampled RGB differs at frame {frames}");
            }
            frames += 1;
        }
        assert!(frames > 0);
        eprintln!("hardware parity: {frames} decoded frames");
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "explicit NVIDIA gate with CHOWDER_TEST_VIDEO_HARDWARE_SOURCE"]
    fn hardware_sparse_seeks_return_frames() {
        let path = std::env::var("CHOWDER_TEST_VIDEO_HARDWARE_SOURCE").unwrap();
        let mut decoder = VideoDecoder::open(
            std::fs::File::open(&path).unwrap(),
            4,
            CancellationToken::new(),
        )
        .unwrap()
        .unwrap();
        decoder.set_hardware_before_decode(Hardware::Nvidia);
        let duration = decoder.info.duration_s.unwrap();
        let mut actual_rgb = RgbConverter::new(4).unwrap();
        let mut reference_rgb = RgbConverter::new(4).unwrap();
        for index in 0..((duration / 5.0).ceil() as usize).min(40) {
            let target = index as f64 * 5.0;
            decoder.seek(target).unwrap();
            while decoder
                .next_frame()
                .unwrap_or_else(|error| panic!("seek {target}: {error}"))
            {
                if decoder.timestamp_s().is_some_and(|time| time >= target) {
                    break;
                }
            }
            assert!(decoder.hardware_format.is_some());
            assert!(decoder.timestamp_s().is_some_and(|time| time >= target));
            let mut reference = VideoDecoder::open(
                std::fs::File::open(&path).unwrap(),
                4,
                CancellationToken::new(),
            )
            .unwrap()
            .unwrap();
            reference.set_hardware_before_decode(decoder.hardware);
            reference.seek(target).unwrap();
            while reference.next_frame().unwrap() {
                if reference.timestamp_s().is_some_and(|time| time >= target) {
                    break;
                }
            }
            assert_eq!(decoder.timestamp_s(), reference.timestamp_s());
            assert!(
                actual_rgb.rgb(decoder.frame()).unwrap()
                    == reference_rgb.rgb(reference.frame()).unwrap(),
                "seek {target} changed pixels versus fresh decode"
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "explicit NVIDIA gate with CHOWDER_TEST_VIDEO_HARDWARE_SOURCE"]
    fn hardware_cancel_then_reopen_recovers() {
        let path = std::env::var("CHOWDER_TEST_VIDEO_HARDWARE_SOURCE").unwrap();
        for cancel in [true, false] {
            let stop = CancellationToken::new();
            let mut decoder =
                VideoDecoder::open(std::fs::File::open(&path).unwrap(), 4, stop.clone())
                    .unwrap()
                    .unwrap();
            decoder.set_hardware_before_decode(Hardware::Nvidia);
            assert!(decoder.next_frame().unwrap());
            assert!(decoder.hardware_format.is_some());
            if cancel {
                stop.cancel();
                assert!(matches!(decoder.next_frame(), Err(Error::Cancelled)));
            } else {
                assert!(decoder.next_frame().unwrap());
            }
            // Release codec/frame device references before opening the next
            // reader; no query-owned executor or Python finalizer is involved.
            drop(decoder);
        }
    }

    fn ppm() -> Vec<u8> {
        let mut bytes = b"P6\n16 16\n255\n".to_vec();
        bytes.extend((0..16 * 16 * 3).map(|n| (n % 251) as u8));
        bytes
    }

    #[test]
    fn h264_reference_flag_is_read_from_the_first_slice_only() {
        fn unit(nals: &[&[u8]], size: usize) -> Vec<u8> {
            let mut out = Vec::new();
            for nal in nals {
                out.extend_from_slice(&(nal.len() as u32).to_be_bytes()[4 - size..]);
                out.extend_from_slice(nal);
            }
            out
        }
        let sei = &[0x06, 0x05, 0x00][..];
        let nonref_slice = &[0x01, 0x9a][..]; // nal_ref_idc 0, type 1
        let ref_slice = &[0x41, 0x9a][..]; // nal_ref_idc 2, type 1
        let idr = &[0x65, 0x88][..]; // type 5
        for size in [1, 2, 4] {
            assert!(h264_unreferenced(&unit(&[sei, nonref_slice], size), size));
            assert!(!h264_unreferenced(&unit(&[sei, ref_slice], size), size));
            assert!(!h264_unreferenced(&unit(&[idr], size), size));
            assert!(!h264_unreferenced(&unit(&[sei], size), size));
        }
        // Truncated or zero-length units are conservatively decoded.
        assert!(!h264_unreferenced(&[0, 0, 0, 9, 0x01], 4));
        assert!(!h264_unreferenced(&[0, 0, 0, 0, 0x01], 4));
        assert!(!h264_unreferenced(&[], 4));
    }

    #[test]
    fn timestamp_conversion_does_not_round_the_timebase_first() {
        assert_eq!(seconds(5120, ffmpeg::Rational(1, 12288)), 5.0 / 12.0);
    }

    #[test]
    fn exclusive_scaler_can_move_between_workers_after_conversion_completes() {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 48);
        for plane in 0..3 {
            frame.data_mut(plane).fill(128);
        }
        let mut scaler = RgbConverter::new(4).unwrap();
        let expected = scaler.rgb(&frame).unwrap();
        for _ in 0..8 {
            let pixels = expected.clone();
            (scaler, frame) = std::thread::spawn(move || {
                assert_eq!(scaler.rgb(&frame).unwrap(), pixels);
                (scaler, frame)
            })
            .join()
            .unwrap();
        }
        std::thread::spawn(move || drop(scaler)).join().unwrap();
    }

    #[test]
    fn rgb_conversion_preserves_pixels_signed_stride_and_metadata() {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::RGB24, 3, 2);
        let stride = frame.stride(0);
        frame.data_mut(0)[..9].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        frame.data_mut(0)[stride..stride + 9]
            .copy_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18]);
        frame.set_color_transfer_characteristic(ffmpeg::color::TransferCharacteristic::Reserved0);
        let before = frame.color_transfer_characteristic();
        let mut converter = RgbConverter::new(1).unwrap();
        assert_eq!(
            converter.rgb(&frame).unwrap(),
            (1u8..=18).collect::<Vec<_>>()
        );
        assert_eq!(frame.color_transfer_characteristic(), before);
        // A bottom-up frame points at its display-first (last stored) row.
        // The AVBufferRef continues to own the unchanged full allocation.
        unsafe {
            let raw = frame.as_mut_ptr();
            (*raw).data[0] = (*raw).data[0].add(stride);
            (*raw).linesize[0] = -(*raw).linesize[0];
        }
        assert_eq!(
            converter.rgb(&frame).unwrap(),
            (10u8..=18).chain(1..=9).collect::<Vec<_>>()
        );
        assert_eq!(frame.color_transfer_characteristic(), before);
    }

    #[test]
    fn native_video_produces_early_frames_and_observes_cancellation() {
        struct Counted {
            data: Cursor<Vec<u8>>,
            read: Arc<AtomicUsize>,
        }
        impl Read for Counted {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                let n = self.data.read(output)?;
                self.read.fetch_add(n, Ordering::Relaxed);
                Ok(n)
            }
        }
        impl Seek for Counted {
            fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
                self.data.seek(from)
            }
        }
        let bytes = ppm().repeat(10000);
        let size = bytes.len();
        let read = Arc::new(AtomicUsize::new(0));
        let stop = CancellationToken::new();
        let mut decoder = VideoDecoder::open(
            Counted {
                data: Cursor::new(bytes),
                read: read.clone(),
            },
            1,
            stop.clone(),
        )
        .unwrap()
        .unwrap();
        assert!(decoder.next_frame().unwrap());
        assert!(read.load(Ordering::Relaxed) < size / 2);
        let mut converter = RgbConverter::new(1).unwrap();
        assert_eq!(converter.rgb(decoder.frame()).unwrap().len(), 16 * 16 * 3);
        stop.cancel();
        assert!(matches!(decoder.next_frame(), Err(Error::Cancelled)));
        let mut recovered = VideoDecoder::open(Cursor::new(ppm()), 1, CancellationToken::new())
            .unwrap()
            .unwrap();
        assert!(recovered.next_frame().unwrap());
    }

    #[test]
    fn video_source_errors_are_not_codec_errors() {
        struct Failed;
        impl Read for Failed {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::other("video source changed"))
            }
        }
        impl Seek for Failed {
            fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
                Ok(0)
            }
        }
        assert!(
            matches!(VideoDecoder::open(Failed, 1, CancellationToken::new()),
            Err(Error::Source(error)) if error.to_string() == "video source changed")
        );
        assert!(VideoDecoder::open(Cursor::new(ppm()), 0, CancellationToken::new()).is_err());
        assert!(RgbConverter::new(0).is_err());
    }
}
