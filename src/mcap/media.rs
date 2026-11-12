//! Projection-gated visual extraction for message-grain MCAP rows.
//!
//! Still-image envelopes retain their original encoded payload. Video envelopes use Chowder's
//! bundled native FFmpeg codec leaf and return an encoded JPEG, keeping SQL inference on the same
//! encoded-image contract as `read_images` and `read_videos`. Decoder state is per channel and per
//! file scan; the parent MCAP operator is responsible for feeding it messages in physical order.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::datatypes::Schema;
use bytes::Bytes;
use mcap::Channel;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::decode::{DecodedRow, McapMessageEncoding, McapSchemaEncoding};
use super::{
    McapByteValue, McapRow, FORMAT_COLUMN, HEIGHT_COLUMN, IMAGE_COLUMN, IMAGE_ERROR_COLUMN,
    SIZE_BYTES_COLUMN, WIDTH_COLUMN,
};
use crate::image_probe::probe_encoded_image;

#[derive(Clone, Copy, Default)]
pub(super) struct MediaProjection {
    image: bool,
    format: bool,
    width: bool,
    height: bool,
    size_bytes: bool,
    error: bool,
}

impl MediaProjection {
    pub(super) fn from_schema(schema: &Schema) -> Self {
        Self {
            image: schema.field_with_name(IMAGE_COLUMN).is_ok(),
            format: schema.field_with_name(FORMAT_COLUMN).is_ok(),
            width: schema.field_with_name(WIDTH_COLUMN).is_ok(),
            height: schema.field_with_name(HEIGHT_COLUMN).is_ok(),
            size_bytes: schema.field_with_name(SIZE_BYTES_COLUMN).is_ok(),
            error: schema.field_with_name(IMAGE_ERROR_COLUMN).is_ok(),
        }
    }

    pub(super) fn any(self) -> bool {
        self.image || self.format || self.width || self.height || self.size_bytes || self.error
    }

    fn needs_encoded_image(self) -> bool {
        self.image || self.size_bytes
    }
}

#[derive(Default)]
pub(super) struct MediaRow {
    pub(super) image: Option<McapByteValue>,
    pub(super) format: Option<String>,
    pub(super) width: Option<i32>,
    pub(super) height: Option<i32>,
    pub(super) size_bytes: Option<i64>,
    pub(super) error: Option<Arc<str>>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct VideoKey {
    pub(super) channel_id: u16,
    pub(super) token: u64,
}

pub(super) enum MediaDecode {
    Ready(MediaRow),
    Pending(VideoKey),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MediaEnvelope {
    Image,
    Video,
}

enum VideoDecoder {
    Uninitialized,
    Ready(crate::DeferredPy),
    Unavailable(Arc<str>),
}

pub(super) struct MediaDecoderRegistry {
    projection: MediaProjection,
    channel_plans: HashMap<u16, Option<MediaEnvelope>>,
    video: VideoDecoder,
    next_video_token: HashMap<u16, u64>,
    completed_video: HashMap<VideoKey, VideoOutcomeAccumulator>,
    completed_video_errors: HashMap<VideoKey, Arc<str>>,
    completed_video_bytes: usize,
    completed_video_error_bytes: usize,
    finish_errors: HashMap<u16, Arc<str>>,
    global_finish_error: Option<Arc<str>>,
}

// H.264 and H.265 decoded-picture buffers hold at most 16 reordered pictures. Configuration NALs
// are recognized separately; once a VCL packet is older than this codec bound and FFmpeg still has
// not attributed a frame to its PTS token, treat that row as malformed rather than buffering an
// unbounded query behind it.
const MAX_VIDEO_REORDER_FRAMES: u64 = 16;

type PyVideoOutcome = (
    u16,
    u64,
    Option<Vec<u8>>,
    Option<String>,
    Option<i32>,
    Option<i32>,
    usize,
);
type PyPacketError = (u16, u64, String);
type PyVideoBatch = (Vec<PyVideoOutcome>, Vec<PyPacketError>);
type PyFinishedVideo = (Vec<PyVideoOutcome>, Vec<PyPacketError>, Vec<(u16, String)>);

#[derive(Default)]
struct VideoOutcomeAccumulator {
    image: Option<Vec<u8>>,
    format: Option<String>,
    width: Option<i32>,
    height: Option<i32>,
    frame_count: usize,
}

impl VideoOutcomeAccumulator {
    fn retained_bytes(&self) -> usize {
        self.image
            .as_ref()
            .map_or(0, Vec::len)
            .saturating_add(self.format.as_ref().map_or(0, String::len))
    }
}

impl MediaDecoderRegistry {
    pub(super) fn new(schema: &Schema) -> Self {
        Self {
            projection: MediaProjection::from_schema(schema),
            channel_plans: HashMap::new(),
            video: VideoDecoder::Uninitialized,
            next_video_token: HashMap::new(),
            completed_video: HashMap::new(),
            completed_video_errors: HashMap::new(),
            completed_video_bytes: 0,
            completed_video_error_bytes: 0,
            finish_errors: HashMap::new(),
            global_finish_error: None,
        }
    }

    pub(super) fn projected(schema: &Schema) -> bool {
        MediaProjection::from_schema(schema).any()
    }

    pub(super) fn is_projected(&self) -> bool {
        self.projection.any()
    }

    pub(super) fn envelope(&mut self, channel: &Channel<'_>) -> Option<MediaEnvelope> {
        *self
            .channel_plans
            .entry(channel.id)
            .or_insert_with(|| media_envelope_for_channel(channel))
    }

    pub(super) fn recognizes_video_channel(channel: &Channel<'_>) -> bool {
        media_envelope_for_channel(channel) == Some(MediaEnvelope::Video)
    }

    #[cfg(test)]
    fn decode(&mut self, row: &McapRow<'_>, decoded: &DecodedRow, wanted: bool) -> MediaDecode {
        if !self.projection.any() {
            return MediaDecode::Ready(MediaRow::default());
        }
        let Some(envelope) = self.envelope(row.channel) else {
            return MediaDecode::Ready(MediaRow::default());
        };
        self.decode_envelope(row, decoded, wanted, envelope)
    }

    pub(super) fn decode_envelope(
        &mut self,
        row: &McapRow<'_>,
        decoded: &DecodedRow,
        wanted: bool,
        envelope: MediaEnvelope,
    ) -> MediaDecode {
        let Some(payload) = decoded.payload.as_ref() else {
            return MediaDecode::Ready(MediaRow {
                error: decoded
                    .decode_error
                    .as_ref()
                    .map(Arc::clone)
                    .or_else(|| Some("recognized MCAP media message has no binary payload".into())),
                ..MediaRow::default()
            });
        };
        let Some(bytes) = payload.resolve(row.data) else {
            return MediaDecode::Ready(MediaRow {
                error: Some("decoded MCAP media payload is outside message data".into()),
                ..MediaRow::default()
            });
        };
        let Some(codec) = decoded
            .payload_type
            .as_deref()
            .and_then(normalize_media_type)
        else {
            return MediaDecode::Ready(MediaRow {
                error: Some("MCAP media payload has no supported format or codec".into()),
                ..MediaRow::default()
            });
        };

        match envelope {
            MediaEnvelope::Image => MediaDecode::Ready(self.still_image(payload, bytes, codec)),
            MediaEnvelope::Video => self.video_packet(row.channel.id, bytes, codec, wanted),
        }
    }

    fn still_image(&self, payload: &McapByteValue, bytes: &[u8], codec: &'static str) -> MediaRow {
        if !matches!(codec, "jpeg" | "png" | "webp") {
            return MediaRow {
                error: Some(format!("unsupported MCAP image format {codec:?}").into()),
                ..MediaRow::default()
            };
        }
        // Unlike `read_images`, MCAP retains the producer's original bytes separately in
        // `payload`. The derived `image` column therefore has the stronger inference-ready
        // contract: validate the header even when only `image` or `size_bytes` is projected, and
        // leave every visual value null on failure without losing the source payload.
        let (probed_format, width, height, error) = probe_encoded_image(bytes);
        if let Some(error) = error {
            return MediaRow {
                error: self.projection.error.then(|| error.into()),
                ..MediaRow::default()
            };
        }
        let Some(probed_format) = probed_format else {
            return MediaRow {
                error: self
                    .projection
                    .error
                    .then(|| "the encoded image format could not be determined".into()),
                ..MediaRow::default()
            };
        };
        if !matches!(probed_format.as_str(), "jpeg" | "png" | "webp") {
            return MediaRow {
                error: self
                    .projection
                    .error
                    .then(|| format!("unsupported encoded image format {probed_format:?}").into()),
                ..MediaRow::default()
            };
        }
        MediaRow {
            // `Bytes::clone` and `Range::clone` are both cheap: payload and image retain one
            // decoder allocation or one message-buffer view instead of copying encoded images.
            image: self.projection.image.then(|| payload.clone()),
            format: self.projection.format.then_some(probed_format),
            width: self.projection.width.then_some(width).flatten(),
            height: self.projection.height.then_some(height).flatten(),
            size_bytes: self
                .projection
                .size_bytes
                .then(|| i64::try_from(bytes.len()).unwrap_or(i64::MAX)),
            error: None,
        }
    }

    fn video_packet(
        &mut self,
        channel_id: u16,
        bytes: &[u8],
        codec: &'static str,
        wanted: bool,
    ) -> MediaDecode {
        if !matches!(codec, "h264" | "h265") {
            return MediaDecode::Ready(MediaRow {
                error: Some(format!("unsupported MCAP video codec {codec:?}").into()),
                ..MediaRow::default()
            });
        }
        let Some(has_image_nal) = annex_b_has_vcl(codec, bytes) else {
            return MediaDecode::Ready(MediaRow {
                error: Some(format!("{codec} payload is not an Annex-B video packet").into()),
                ..MediaRow::default()
            });
        };
        let token = self.next_video_token.get(&channel_id).copied().unwrap_or(0);
        let key = VideoKey { channel_id, token };

        match self.call_video_decoder(channel_id, key.token, bytes, codec, wanted && has_image_nal)
        {
            Ok(batch) => {
                self.next_video_token
                    .insert(channel_id, token.saturating_add(1));
                self.insert_video_batch(batch);
                // A parameter-only packet is still handed to the codec so its parameter sets prime
                // later pictures, and some codecs reject a picture-free send. The NAL-unit types
                // already prove this row can carry no image, so report that structural fact rather
                // than an expected codec complaint that reads like corruption.
                if wanted && !has_image_nal {
                    return MediaDecode::Ready(MediaRow {
                        error: Some(
                            "video packet contains codec configuration but no image".into(),
                        ),
                        ..MediaRow::default()
                    });
                }
                if self.completed_video_errors.contains_key(&key) {
                    return MediaDecode::Ready(self.finish_video_error(key));
                }
                if !wanted {
                    return MediaDecode::Ready(MediaRow::default());
                }
                MediaDecode::Pending(key)
            }
            Err(error) => MediaDecode::Ready(MediaRow {
                error: Some(error),
                ..MediaRow::default()
            }),
        }
    }

    fn insert_video_outcome(&mut self, outcome: PyVideoOutcome) {
        let (channel_id, token, image, format, width, height, frame_count) = outcome;
        let entry = self
            .completed_video
            .entry(VideoKey { channel_id, token })
            .or_default();
        let previous_bytes = entry.retained_bytes();
        if entry.frame_count == 0 && frame_count > 0 {
            entry.image = image;
            entry.format = format;
            entry.width = width;
            entry.height = height;
        }
        entry.frame_count = entry.frame_count.saturating_add(frame_count);
        self.completed_video_bytes = self
            .completed_video_bytes
            .saturating_sub(previous_bytes)
            .saturating_add(entry.retained_bytes());
    }

    fn insert_video_batch(&mut self, (outcomes, errors): PyVideoBatch) {
        for outcome in outcomes {
            self.insert_video_outcome(outcome);
        }
        for (channel_id, token, error) in errors {
            let error: Arc<str> = error.into();
            let previous = self
                .completed_video_errors
                .insert(VideoKey { channel_id, token }, Arc::clone(&error));
            self.completed_video_error_bytes = self
                .completed_video_error_bytes
                .saturating_sub(previous.as_ref().map_or(0, |value| value.len()))
                .saturating_add(error.len());
        }
    }

    fn take_video_error(&mut self, key: VideoKey) -> Option<Arc<str>> {
        let error = self.completed_video_errors.remove(&key)?;
        self.completed_video_error_bytes =
            self.completed_video_error_bytes.saturating_sub(error.len());
        Some(error)
    }

    fn finish_video_error(&mut self, key: VideoKey) -> MediaRow {
        let error = self
            .take_video_error(key)
            .expect("video error checked before completion");
        if let Some(outcome) = self.completed_video.remove(&key) {
            self.completed_video_bytes = self
                .completed_video_bytes
                .saturating_sub(outcome.retained_bytes());
        }
        MediaRow {
            error: Some(error),
            ..MediaRow::default()
        }
    }

    fn call_video_decoder(
        &mut self,
        channel_id: u16,
        token: u64,
        payload: &[u8],
        codec: &str,
        wanted: bool,
    ) -> Result<PyVideoBatch, Arc<str>> {
        if matches!(self.video, VideoDecoder::Uninitialized) {
            self.video = match Python::attach(|py| -> PyResult<Py<PyAny>> {
                Ok(py
                    .import(crate::python_bridge::mcap_media::MODULE)?
                    .getattr(crate::python_bridge::mcap_media::VIDEO_DECODER)?
                    .call0()?
                    .unbind())
            }) {
                Ok(decoder) => VideoDecoder::Ready(crate::DeferredPy::close_if_present(decoder)),
                Err(error) => VideoDecoder::Unavailable(
                    format!("could not initialize MCAP video decoder: {error}").into(),
                ),
            };
        }
        match &self.video {
            VideoDecoder::Ready(decoder) => Python::attach(|py| {
                decoder
                    .bind(py)
                    .call_method1(
                        "decode",
                        (
                            channel_id,
                            token,
                            codec,
                            PyBytes::new(py, payload),
                            self.projection.needs_encoded_image(),
                            wanted,
                        ),
                    )?
                    .extract()
            })
            .map_err(|error| format!("MCAP video decoder failed: {error}").into()),
            VideoDecoder::Unavailable(error) => Err(Arc::clone(error)),
            VideoDecoder::Uninitialized => unreachable!("video decoder initialized above"),
        }
    }

    pub(super) fn resolve(&mut self, key: VideoKey, finishing: bool) -> Option<MediaRow> {
        let last_token = self
            .next_video_token
            .get(&key.channel_id)
            .copied()
            .and_then(|next| next.checked_sub(1));
        let expired = last_token
            .is_some_and(|last| last >= key.token.saturating_add(MAX_VIDEO_REORDER_FRAMES));
        if !finishing && !expired {
            return None;
        }
        if !finishing {
            if let Some(last_token) = last_token {
                // Once the codec reorder window closes, waiting for this channel bounds ordinary
                // interleaving without a second speculative-row policy in the batch sink.
                self.wait_for_video(key, last_token);
            }
        }
        self.discard(key);
        Some(self.finish_video_outcome(key))
    }

    /// Close a token early because the ordered row queue hit its bound.
    ///
    /// A video channel that is sparse relative to the rest of the file never reaches the codec
    /// reorder bound, so the queue can fill while FFmpeg has already attributed a picture to this
    /// token. Preserve that picture, but keep the bound diagnostic: closing early means a second
    /// image could still arrive later, so the scalar result is useful but not fully verified.
    pub(super) fn abort(&mut self, key: VideoKey, message: &'static str) -> MediaRow {
        // The bound is also Chowder's teardown backstop: never turn eviction into an unbounded
        // wait for an FFmpeg call. Completed work is retained; unfinished work becomes diagnostic.
        self.discard(key);
        if self.completed_video.contains_key(&key) || self.completed_video_errors.contains_key(&key)
        {
            let mut row = self.finish_video_outcome(key);
            if row.error.is_none() {
                row.error = Some(message.into());
            }
            return row;
        }
        MediaRow {
            error: Some(message.into()),
            ..MediaRow::default()
        }
    }

    fn finish_video_outcome(&mut self, key: VideoKey) -> MediaRow {
        if self.completed_video_errors.contains_key(&key) {
            return self.finish_video_error(key);
        }
        let Some(outcome) = self.completed_video.remove(&key) else {
            return MediaRow {
                error: Some(
                    self.finish_errors
                        .get(&key.channel_id)
                        .cloned()
                        .or_else(|| self.global_finish_error.clone())
                        .unwrap_or_else(|| "video packet did not contain a decodable image".into()),
                ),
                ..MediaRow::default()
            };
        };
        self.completed_video_bytes = self
            .completed_video_bytes
            .saturating_sub(outcome.retained_bytes());
        if outcome.frame_count > 1 {
            return MediaRow {
                error: Some(
                    format!(
                        "video message decoded to {} images; read_mcap preserves one row per MCAP message",
                        outcome.frame_count
                    )
                    .into(),
                ),
                ..MediaRow::default()
            };
        }
        if outcome.frame_count == 0 {
            return MediaRow {
                error: Some("video decoder returned an empty frame outcome".into()),
                ..MediaRow::default()
            };
        }
        match (outcome.format, outcome.width, outcome.height) {
            (Some(format), Some(width), Some(height)) => {
                let image = outcome.image.map(Bytes::from);
                let size_bytes = image
                    .as_ref()
                    .map(|image| i64::try_from(image.len()).unwrap_or(i64::MAX));
                MediaRow {
                    image: self
                        .projection
                        .image
                        .then(|| image.clone().map(McapByteValue::Owned))
                        .flatten(),
                    format: self.projection.format.then_some(format),
                    width: self.projection.width.then_some(width),
                    height: self.projection.height.then_some(height),
                    size_bytes: self.projection.size_bytes.then_some(size_bytes).flatten(),
                    error: None,
                }
            }
            _ => MediaRow {
                error: Some("video decoder returned incomplete image metadata".into()),
                ..MediaRow::default()
            },
        }
    }

    fn wait_for_video(&mut self, key: VideoKey, token: u64) {
        let VideoDecoder::Ready(decoder) = &self.video else {
            return;
        };
        let result = Python::attach(|py| -> PyResult<PyVideoBatch> {
            decoder
                .bind(py)
                .call_method1("wait", (key.channel_id, token))?
                .extract()
        });
        match result {
            Ok(batch) => self.insert_video_batch(batch),
            Err(error) => self.insert_video_batch((
                Vec::new(),
                vec![(
                    key.channel_id,
                    key.token,
                    format!("could not wait for MCAP video decoder: {error}"),
                )],
            )),
        }
    }

    pub(super) fn finish(&mut self) {
        let VideoDecoder::Ready(decoder) = &self.video else {
            return;
        };
        let result = Python::attach(|py| -> PyResult<PyFinishedVideo> {
            decoder
                .bind(py)
                .call_method1("finish", (self.projection.needs_encoded_image(),))?
                .extract()
        });
        match result {
            Ok((frames, packet_errors, errors)) => {
                self.insert_video_batch((frames, packet_errors));
                self.finish_errors.extend(
                    errors
                        .into_iter()
                        .map(|(channel_id, error)| (channel_id, error.into())),
                );
            }
            Err(error) => {
                self.global_finish_error =
                    Some(format!("could not drain MCAP video decoder: {error}").into());
            }
        }
    }

    pub(super) fn cancel(&mut self) {
        if let VideoDecoder::Ready(decoder) = &self.video {
            Python::attach(|py| {
                if let Err(error) = decoder.bind(py).call_method0("cancel") {
                    error.write_unraisable(py, Some(decoder.bind(py)));
                }
            });
        }
        self.completed_video.clear();
        self.completed_video_errors.clear();
        self.completed_video_bytes = 0;
        self.completed_video_error_bytes = 0;
        self.finish_errors.clear();
        self.global_finish_error = None;
    }

    fn discard(&self, key: VideoKey) {
        if let VideoDecoder::Ready(decoder) = &self.video {
            Python::attach(|py| {
                let _ = decoder
                    .bind(py)
                    .call_method1("discard", (key.channel_id, key.token));
            });
        }
    }

    pub(super) fn pending_bytes(&self) -> usize {
        self.completed_video_bytes
            .saturating_add(self.completed_video_error_bytes)
    }
}

fn media_envelope_for_channel(channel: &Channel<'_>) -> Option<MediaEnvelope> {
    let schema = channel.schema.as_deref()?;
    let message_encoding = McapMessageEncoding::parse(&channel.message_encoding);
    let schema_encoding = McapSchemaEncoding::parse(&schema.encoding);
    match (message_encoding, schema_encoding, schema.name.as_str()) {
        (
            McapMessageEncoding::Protobuf,
            McapSchemaEncoding::Protobuf,
            "foxglove.CompressedImage",
        )
        | (McapMessageEncoding::Json, McapSchemaEncoding::JsonSchema, "foxglove.CompressedImage")
        | (
            McapMessageEncoding::Ros1,
            McapSchemaEncoding::Ros1Msg,
            "sensor_msgs/CompressedImage" | "foxglove_msgs/CompressedImage",
        )
        | (
            McapMessageEncoding::Cdr,
            McapSchemaEncoding::Ros2Msg | McapSchemaEncoding::Ros2Idl,
            "sensor_msgs/msg/CompressedImage"
            | "sensor_msgs::msg::CompressedImage"
            | "foxglove_msgs/msg/CompressedImage"
            | "foxglove_msgs::msg::CompressedImage",
        ) => Some(MediaEnvelope::Image),
        (
            McapMessageEncoding::Protobuf,
            McapSchemaEncoding::Protobuf,
            "foxglove.CompressedVideo",
        )
        | (McapMessageEncoding::Json, McapSchemaEncoding::JsonSchema, "foxglove.CompressedVideo")
        | (
            McapMessageEncoding::Ros1,
            McapSchemaEncoding::Ros1Msg,
            "foxglove_msgs/CompressedVideo",
        )
        | (
            McapMessageEncoding::Cdr,
            McapSchemaEncoding::Ros2Msg | McapSchemaEncoding::Ros2Idl,
            "foxglove_msgs/msg/CompressedVideo" | "foxglove_msgs::msg::CompressedVideo",
        ) => Some(MediaEnvelope::Video),
        _ => None,
    }
}

/// Whether the cached JSON decoder plan should expose the official media schema's base64 `data`
/// field through the binary payload contract. Keeping this predicate beside the envelope registry
/// prevents arbitrary JSON objects with coincidental `data`/`format` keys from being reinterpreted.
pub(super) fn is_json_media_channel(channel: &Channel<'_>) -> bool {
    McapMessageEncoding::parse(&channel.message_encoding) == McapMessageEncoding::Json
        && media_envelope_for_channel(channel).is_some()
}

fn normalize_media_type(value: &str) -> Option<&'static str> {
    let mut previous_was_h = false;
    for token in value
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
    {
        if token.eq_ignore_ascii_case("jpeg") || token.eq_ignore_ascii_case("jpg") {
            return Some("jpeg");
        }
        if token.eq_ignore_ascii_case("png") {
            return Some("png");
        }
        if token.eq_ignore_ascii_case("webp") {
            return Some("webp");
        }
        if token.eq_ignore_ascii_case("h264") || token.eq_ignore_ascii_case("avc") {
            return Some("h264");
        }
        if token.eq_ignore_ascii_case("h265") || token.eq_ignore_ascii_case("hevc") {
            return Some("h265");
        }
        if previous_was_h {
            if token == "264" {
                return Some("h264");
            }
            if token == "265" {
                return Some("h265");
            }
        }
        previous_was_h = token.eq_ignore_ascii_case("h");
    }
    None
}

fn annex_b_has_vcl(codec: &str, payload: &[u8]) -> Option<bool> {
    let mut position = 0usize;
    let mut found_nal = false;
    while position + 3 <= payload.len() {
        let start = if payload[position..].starts_with(&[0, 0, 1]) {
            Some(position + 3)
        } else if payload[position..].starts_with(&[0, 0, 0, 1]) {
            Some(position + 4)
        } else {
            None
        };
        let Some(nal) = start else {
            position += 1;
            continue;
        };
        found_nal = true;
        let header = *payload.get(nal)?;
        let vcl = match codec {
            // Coded slice NALs, including auxiliary/MVC/SVC slice extensions.
            "h264" => matches!(header & 0x1f, 1..=5 | 19..=21),
            // HEVC reserves NAL unit types 0..=31 for coded video slices.
            "h265" => ((header >> 1) & 0x3f) <= 31,
            _ => return None,
        };
        if vcl {
            return Some(true);
        }
        position = nal.saturating_add(1);
    }
    found_nal.then_some(false)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::BTreeMap;

    use arrow::datatypes::{DataType, Field};
    use mcap::records::MessageHeader;
    use mcap::Schema as McapSchema;

    use super::*;

    const PNG_1X1: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f,
        0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    fn channel(name: &str, schema_encoding: &str, message_encoding: &str) -> Channel<'static> {
        Channel {
            id: 1,
            topic: "/camera".to_owned(),
            schema: Some(Arc::new(McapSchema {
                id: 1,
                name: name.to_owned(),
                encoding: schema_encoding.to_owned(),
                data: Cow::Borrowed(&[]),
            })),
            message_encoding: message_encoding.to_owned(),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn parses_ros_and_video_media_types() {
        assert_eq!(
            normalize_media_type("rgb8; jpeg compressed bgr8"),
            Some("jpeg")
        );
        assert_eq!(normalize_media_type("H.265"), Some("h265"));
        assert_eq!(normalize_media_type("hevc"), Some("h265"));
        assert_eq!(normalize_media_type("application/octet-stream"), None);
    }

    #[test]
    fn recognizes_annex_b_image_and_configuration_packets() {
        assert_eq!(annex_b_has_vcl("h264", &[0, 0, 0, 1, 0x65, 1]), Some(true));
        assert_eq!(annex_b_has_vcl("h264", &[0, 0, 1, 0x67, 1]), Some(false));
        assert_eq!(annex_b_has_vcl("h265", &[0, 0, 0, 1, 0x02, 1]), Some(true));
        assert_eq!(annex_b_has_vcl("h265", &[0, 0, 1, 0x40, 1]), Some(false));
        assert_eq!(annex_b_has_vcl("h265", b"length-prefixed"), None);
    }

    #[test]
    fn recognizes_official_ros_video_schema_names() {
        assert!(MediaDecoderRegistry::recognizes_video_channel(&channel(
            "foxglove_msgs/CompressedVideo",
            "ros1msg",
            "ros1"
        )));
        assert!(MediaDecoderRegistry::recognizes_video_channel(&channel(
            "foxglove_msgs/msg/CompressedVideo",
            "ros2msg",
            "cdr"
        )));
        assert!(MediaDecoderRegistry::recognizes_video_channel(&channel(
            "foxglove.CompressedVideo",
            "jsonschema",
            "json"
        )));
        assert!(!MediaDecoderRegistry::recognizes_video_channel(&channel(
            "sensor_msgs/msg/CompressedImage",
            "ros2msg",
            "cdr"
        )));
        assert_eq!(
            media_envelope_for_channel(&channel(
                "sensor_msgs/msg/CompressedImage",
                "ros2msg",
                "cdr"
            )),
            Some(MediaEnvelope::Image)
        );
        assert_eq!(
            media_envelope_for_channel(&channel("acme_msgs/msg/CompressedVideo", "ros2msg", "cdr")),
            None
        );
        assert_eq!(
            media_envelope_for_channel(&channel(
                "foxglove_msgs/msg/CompressedVideo",
                "ros1msg",
                "cdr"
            )),
            None
        );
    }

    #[test]
    fn recognized_media_without_decoded_payload_has_a_diagnostic() {
        let schema = Schema::new(vec![Field::new(
            IMAGE_ERROR_COLUMN,
            DataType::Utf8View,
            true,
        )]);
        let mut registry = MediaDecoderRegistry::new(&schema);
        let channel = channel("foxglove.CompressedImage", "protobuf", "protobuf");
        let message = MessageHeader {
            channel_id: channel.id,
            sequence: 0,
            log_time: 0,
            publish_time: 0,
        };
        let row = McapRow {
            source: "memory://missing-media-payload.mcap",
            profile: "",
            library: "",
            file_metadata: None,
            channel: &channel,
            message: &message,
            data: &[],
            data_view: None,
        };
        let MediaDecode::Ready(media) = registry.decode(&row, &DecodedRow::default(), true) else {
            panic!("still image should be row-local");
        };
        assert_eq!(
            media.error.as_deref(),
            Some("recognized MCAP media message has no binary payload")
        );
    }

    #[test]
    fn still_image_reuses_the_decoded_payload_allocation() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());
        registry.projection.image = true;
        let payload = McapByteValue::Owned(Bytes::from_static(PNG_1X1));

        let media = registry.still_image(&payload, PNG_1X1, "png");
        let image = media.image.expect("valid PNG should produce an image");

        assert!(image.shares_owned_allocation(&payload));
    }

    #[test]
    fn rejects_multiple_decoded_images_without_changing_message_grain() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());
        registry.projection = MediaProjection {
            image: true,
            format: true,
            width: true,
            height: true,
            size_bytes: true,
            error: true,
        };
        let key = VideoKey {
            channel_id: 4,
            token: 9,
        };

        registry.insert_video_outcome((4, 9, None, None, None, None, 1));
        registry.insert_video_outcome((4, 9, None, None, None, None, 1));
        registry.next_video_token.insert(4, 10);
        assert!(registry.resolve(key, false).is_none());
        registry
            .next_video_token
            .insert(4, key.token + MAX_VIDEO_REORDER_FRAMES + 1);
        let row = registry
            .resolve(key, false)
            .expect("closed reorder window should finalize the token");

        assert!(row.image.is_none());
        assert!(row.format.is_none());
        assert!(row.width.is_none());
        assert!(row.height.is_none());
        assert!(row.size_bytes.is_none());
        assert_eq!(
            row.error.as_deref(),
            Some("video message decoded to 2 images; read_mcap preserves one row per MCAP message")
        );
    }

    #[test]
    fn bounded_reorder_eviction_keeps_an_already_decoded_image() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());
        registry.projection = MediaProjection {
            image: true,
            format: true,
            width: true,
            height: true,
            size_bytes: true,
            error: true,
        };
        let key = VideoKey {
            channel_id: 1,
            token: 0,
        };
        // A video channel that is sparse relative to the rest of the file: FFmpeg attributed this
        // token's picture immediately, but no later packet on the channel closes the reorder
        // window, so the ordered row queue fills with unrelated rows behind it.
        registry.insert_video_outcome((
            1,
            0,
            Some(vec![0xff, 0xd8, 0xff]),
            Some("jpeg".to_owned()),
            Some(4),
            Some(2),
            1,
        ));
        registry.next_video_token.insert(1, 1);
        assert!(registry.resolve(key, false).is_none());

        let row = registry.abort(key, "bounded reorder buffer");

        assert_eq!(row.image.map(|image| image.owned_len()), Some(3));
        assert_eq!(row.format.as_deref(), Some("jpeg"));
        assert_eq!((row.width, row.height), (Some(4), Some(2)));
        assert_eq!(row.size_bytes, Some(3));
        assert_eq!(row.error.as_deref(), Some("bounded reorder buffer"));
        assert!(registry.completed_video.is_empty());
        assert_eq!(registry.pending_bytes(), 0);
    }

    #[test]
    fn packet_error_releases_any_partial_outcome_and_its_accounting() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());
        let key = VideoKey {
            channel_id: 3,
            token: 5,
        };
        registry.insert_video_outcome((
            key.channel_id,
            key.token,
            Some(vec![1, 2, 3]),
            Some("jpeg".to_owned()),
            Some(4),
            Some(2),
            1,
        ));
        registry.insert_video_batch((
            Vec::new(),
            vec![(key.channel_id, key.token, "malformed packet".to_owned())],
        ));
        assert!(registry.pending_bytes() > 0);

        let row = registry.abort(key, "bounded reorder buffer");

        assert_eq!(row.error.as_deref(), Some("malformed packet"));
        assert!(registry.completed_video.is_empty());
        assert!(registry.completed_video_errors.is_empty());
        assert_eq!(registry.pending_bytes(), 0);
    }

    #[test]
    fn bounded_reorder_eviction_without_a_picture_reports_the_bound() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());

        let row = registry.abort(
            VideoKey {
                channel_id: 2,
                token: 5,
            },
            "bounded reorder buffer",
        );

        assert!(row.image.is_none());
        assert_eq!(row.error.as_deref(), Some("bounded reorder buffer"));
    }

    #[test]
    fn rejected_video_packet_does_not_advance_the_decoder_token() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());

        let decoded = registry.video_packet(7, b"not Annex-B", "h264", true);

        assert!(matches!(decoded, MediaDecode::Ready(_)));
        assert!(!registry.next_video_token.contains_key(&7));
    }

    #[test]
    fn failed_video_submission_does_not_advance_the_decoder_token() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());
        registry.video = VideoDecoder::Unavailable("decoder unavailable".into());

        let decoded = registry.video_packet(7, b"\0\0\0\x01\x65", "h264", true);

        assert!(matches!(decoded, MediaDecode::Ready(_)));
        assert!(!registry.next_video_token.contains_key(&7));
    }

    #[test]
    fn finish_errors_are_scoped_to_the_failed_channel() {
        let mut registry = MediaDecoderRegistry::new(&Schema::empty());
        registry
            .finish_errors
            .insert(1, "channel one drain failed".into());

        let failed = registry.finish_video_outcome(VideoKey {
            channel_id: 1,
            token: 0,
        });
        let healthy = registry.finish_video_outcome(VideoKey {
            channel_id: 2,
            token: 0,
        });

        assert_eq!(failed.error.as_deref(), Some("channel one drain failed"));
        assert_eq!(
            healthy.error.as_deref(),
            Some("video packet did not contain a decodable image")
        );
    }
}
