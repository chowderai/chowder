//! Ordered Annex-B messages, using the same pinned codecs/encoding as media readers.
//! Scheduling, byte admission, cancellation and row attribution belong to the caller.

use ffmpeg_next as ffmpeg;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

type Encoder = Arc<Mutex<Option<crate::media_video::Encoding>>>;

struct Decoder {
    parser: NonNull<ffmpeg::ffi::AVCodecParserContext>,
    codec: ffmpeg::decoder::Video,
    finished: bool,
}

// An instance moves between channel workers, but is only accessed under its mutex.
unsafe impl Send for Decoder {}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe { ffmpeg::ffi::av_parser_close(self.parser.as_ptr()) };
    }
}

#[pyclass(name = "_McapPacketDecoder", frozen)]
pub(crate) struct PacketDecoder {
    decoder: Mutex<Decoder>,
    encoder: Encoder,
}

#[pyclass(name = "_McapPacketFrame", frozen)]
pub(crate) struct PacketFrame {
    frame: Mutex<ffmpeg::frame::Video>,
    encoder: Encoder,
}

#[pymethods]
impl PacketFrame {
    #[getter]
    fn pts(&self) -> Option<i64> {
        self.frame.lock().unwrap().pts()
    }

    #[getter]
    fn width(&self) -> u32 {
        self.frame.lock().unwrap().width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.frame.lock().unwrap().height()
    }

    fn encode_jpeg<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| {
            let frame = self.frame.lock().unwrap();
            let mut encoder = self.encoder.lock().unwrap();
            if encoder.is_none() {
                *encoder = Some(crate::media_video::Encoding::new(1)?);
            }
            encoder.as_mut().unwrap().encode(&frame)
        })?;
        Ok(PyBytes::new(py, &bytes))
    }
}

#[pymethods]
impl PacketDecoder {
    #[new]
    fn new(py: Python<'_>, codec: &str) -> PyResult<Self> {
        py.detach(|| Self::build(codec))
    }

    /// Preserve frames produced before a subsequent packet error, as well as that error.
    fn decode_message(
        &self,
        py: Python<'_>,
        payload: &[u8],
        token: i64,
    ) -> (Vec<PacketFrame>, Option<String>) {
        let mut frames = Vec::new();
        let error = py
            .detach(|| {
                self.decoder
                    .lock()
                    .unwrap()
                    .message(payload, token, &mut frames)
            })
            .err()
            .map(|error| error.to_string());
        (self.wrap(frames), error)
    }

    fn finish(&self, py: Python<'_>) -> (Vec<PacketFrame>, Option<String>) {
        let mut frames = Vec::new();
        let error = py
            .detach(|| {
                let mut decoder = self.decoder.lock().unwrap();
                if decoder.finished {
                    return Ok(());
                }
                decoder.finished = true;
                decoder.codec.send_eof()?;
                decoder.receive(&mut frames)
            })
            .err()
            .map(|error: ffmpeg::Error| error.to_string());
        (self.wrap(frames), error)
    }
}

impl PacketDecoder {
    fn build(codec: &str) -> PyResult<Self> {
        let id = match codec {
            "h264" => ffmpeg::codec::Id::H264,
            "hevc" => ffmpeg::codec::Id::HEVC,
            _ => return Err(PyValueError::new_err("unsupported MCAP video codec")),
        };
        let found = ffmpeg::decoder::find(id)
            .ok_or_else(|| PyRuntimeError::new_err("MCAP video decoder unavailable"))?;
        let mut context = ffmpeg::codec::Context::new_with_codec(found);
        context.set_threading(ffmpeg::codec::threading::Config::count(1));
        let codec = context.decoder().video().map_err(codec_error)?;
        let raw_id: ffmpeg::ffi::AVCodecID = id.into();
        let parser = NonNull::new(unsafe { ffmpeg::ffi::av_parser_init(raw_id as i32) })
            .ok_or_else(|| PyRuntimeError::new_err("MCAP video parser unavailable"))?;
        Ok(Self {
            decoder: Mutex::new(Decoder {
                parser,
                codec,
                finished: false,
            }),
            encoder: Arc::new(Mutex::new(None)),
        })
    }
}

fn codec_error(error: ffmpeg::Error) -> PyErr {
    crate::media_video::VideoCodecError::new_err(error.to_string())
}

impl PacketDecoder {
    fn wrap(&self, frames: Vec<ffmpeg::frame::Video>) -> Vec<PacketFrame> {
        frames
            .into_iter()
            .map(|frame| PacketFrame {
                frame: Mutex::new(frame),
                encoder: Arc::clone(&self.encoder),
            })
            .collect()
    }
}

impl Decoder {
    fn receive(&mut self, frames: &mut Vec<ffmpeg::frame::Video>) -> Result<(), ffmpeg::Error> {
        loop {
            let mut frame = ffmpeg::frame::Video::empty();
            match self.codec.receive_frame(&mut frame) {
                Ok(()) => frames.push(frame),
                Err(ffmpeg::Error::Eof) => return Ok(()),
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                    return Ok(())
                }
                Err(error) => return Err(error),
            }
        }
    }

    fn message(
        &mut self,
        payload: &[u8],
        token: i64,
        frames: &mut Vec<ffmpeg::frame::Video>,
    ) -> Result<(), ffmpeg::Error> {
        if self.finished {
            return Err(ffmpeg::Error::Eof);
        }
        if payload.is_empty() {
            return Ok(());
        }
        let size = i32::try_from(payload.len()).map_err(|_| ffmpeg::Error::InvalidData)?;
        // FFmpeg requires zero padding beyond the logical input, including parser input.
        let mut padded =
            Vec::with_capacity(payload.len() + ffmpeg::ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize);
        padded.extend_from_slice(payload);
        padded.resize(
            payload.len() + ffmpeg::ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize,
            0,
        );
        let mut position = 0;
        let mut stalled = false;
        loop {
            let remaining = size - position;
            let mut output = std::ptr::null_mut();
            let mut output_size = 0;
            let consumed = unsafe {
                ffmpeg::ffi::av_parser_parse2(
                    self.parser.as_ptr(),
                    self.codec.as_mut_ptr(),
                    &mut output,
                    &mut output_size,
                    if remaining == 0 {
                        std::ptr::null()
                    } else {
                        padded.as_ptr().add(position as usize)
                    },
                    remaining,
                    token,
                    token,
                    -1,
                )
            };
            if consumed < 0 {
                return Err(ffmpeg::Error::from(consumed));
            }
            if consumed > remaining || output_size < 0 {
                return Err(ffmpeg::Error::InvalidData);
            }
            if output_size > 0 {
                if output.is_null() {
                    return Err(ffmpeg::Error::InvalidData);
                }
                // The parser buffer is only borrowed until the next parse call.
                let bytes = unsafe { std::slice::from_raw_parts(output, output_size as usize) };
                let mut packet = ffmpeg::Packet::copy(bytes);
                packet.set_pts(Some(token));
                packet.set_dts(Some(token));
                self.codec.send_packet(&packet)?;
                self.receive(frames)?;
            }
            if remaining == 0 {
                return Ok(());
            }
            if consumed == 0 && output_size == 0 {
                // After an explicit message-boundary flush, H.264 can first
                // clear its previous boundary without consuming the next input.
                // Retry that state transition, but reject a persistent stall.
                if stalled {
                    return Err(ffmpeg::Error::InvalidData);
                }
                stalled = true;
            } else {
                stalled = false;
            }
            position += consumed;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACCESS_UNIT: &[u8] = include_bytes!("../tests/data/annexb_h264_64x48.h264");

    #[test]
    fn annex_b_packet_retains_token_and_geometry_without_python() {
        let owner = PacketDecoder::build("h264").unwrap();
        let mut decoder = owner.decoder.lock().unwrap();
        let mut frames = Vec::new();
        decoder.message(ACCESS_UNIT, 37, &mut frames).unwrap();
        decoder.codec.send_eof().unwrap();
        decoder.receive(&mut frames).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(
            (frames[0].width(), frames[0].height(), frames[0].pts()),
            (64, 48, Some(37))
        );
        assert!(
            owner.encoder.lock().unwrap().is_none(),
            "metadata decode must not initialize JPEG"
        );
    }

    #[test]
    fn parser_preserves_multiple_images_in_one_message_for_cardinality_checks() {
        let owner = PacketDecoder::build("h264").unwrap();
        let mut decoder = owner.decoder.lock().unwrap();
        let payload = [ACCESS_UNIT, ACCESS_UNIT].concat();
        let mut frames = Vec::new();
        decoder.message(&payload, 9, &mut frames).unwrap();
        decoder.codec.send_eof().unwrap();
        decoder.receive(&mut frames).unwrap();
        assert_eq!(frames.len(), 2);
        assert!(frames.iter().all(|frame| frame.pts() == Some(9)));
    }

    #[test]
    fn parameter_message_primes_later_picture_and_preserves_message_tokens() {
        let owner = PacketDecoder::build("h264").unwrap();
        let mut decoder = owner.decoder.lock().unwrap();
        let mut frames = Vec::new();
        let idr = ACCESS_UNIT
            .windows(4)
            .position(|bytes| bytes[..3] == [0, 0, 1] && bytes[3] & 0x1f == 5)
            .expect("fixture contains IDR");
        // A parameter-only message may be rejected as picture-free. The codec
        // must nevertheless retain its parameter sets for following pictures.
        let _ = decoder.message(&ACCESS_UNIT[..idr], 10, &mut frames);
        assert!(frames.is_empty());
        decoder
            .message(&ACCESS_UNIT[idr..], 11, &mut frames)
            .unwrap();
        decoder
            .message(&ACCESS_UNIT[idr..], 12, &mut frames)
            .unwrap();
        decoder.codec.send_eof().unwrap();
        decoder.receive(&mut frames).unwrap();
        assert_eq!(
            frames.iter().map(|frame| frame.pts()).collect::<Vec<_>>(),
            [Some(11), Some(12)]
        );
    }
}
