//! Bounded PCM delivery to the existing media pipeline. Python is a block-level
//! consumer, never the packet-processing loop. Storage/transport is supplied by
//! the shared native source buffer, independently of the PCM decoder.
use crate::media_decoder::{AudioDecoder, Error};
use crate::source_io::BufferedSourceReader;
use arrow::buffer::Buffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::Mutex;
use tokio_util::sync::CancellationToken;

pyo3::create_exception!(chowder._native, AudioCodecError, PyRuntimeError);

/// Effective runtime identity, not the version of an unrelated Python wrapper.
#[pyfunction]
pub(crate) fn _audio_decoder_identity() -> (&'static str, u32, u32, u32, u32, u32, String) {
    // Equal version numbers do not imply equal decoder builds (for example,
    // external codec selection can differ). Evaluated once by the Python cache
    // identity owner, never per PCM block. Release provenance is recorded by the
    // runtime builder; the actual loaded library configurations also participate.
    let mut build = crate::content_hash::sha256_context();
    for value in [
        std::env::consts::OS,
        std::env::consts::ARCH,
        ffmpeg_next::format::configuration(),
        ffmpeg_next::codec::configuration(),
        ffmpeg_next::filter::configuration(),
        ffmpeg_next::software::resampling::configuration(),
        ffmpeg_next::util::configuration(),
    ] {
        build.update(&(value.len() as u64).to_le_bytes());
        build.update(value.as_bytes());
    }
    (
        "native-ffmpeg-pcm-v1",
        ffmpeg_next::format::version(),
        ffmpeg_next::codec::version(),
        ffmpeg_next::filter::version(),
        ffmpeg_next::software::resampling::version(),
        ffmpeg_next::util::version(),
        crate::content_hash::lower_hex(build.finish().as_ref()),
    )
}

pub(crate) fn error_to_python(error: Error) -> PyErr {
    match error {
        Error::Source(error) => crate::source_io::error_to_python(&error),
        Error::Codec(error) => AudioCodecError::new_err(error.to_string()),
        Error::Invalid(message) => AudioCodecError::new_err(message),
        error @ (Error::Hardware(_) | Error::Capacity(_)) => {
            PyRuntimeError::new_err(error.to_string())
        }
        Error::Cancelled => crate::query_cancel::PythonCancellation::Programmatic.into_pyerr(),
    }
}

#[pyclass(frozen, name = "_AudioReader", module = "chowder._native")]
pub(crate) struct AudioReader {
    decoder: Mutex<Option<AudioDecoder>>,
    stop: CancellationToken,
}

impl AudioReader {
    pub(crate) fn open(
        py: Python<'_>,
        reader: BufferedSourceReader,
        origin: f64,
        stop: CancellationToken,
    ) -> PyResult<Self> {
        let decoder = py
            .detach(|| AudioDecoder::open(reader, origin, stop.clone()))
            .map_err(error_to_python)?;
        Ok(Self {
            decoder: Mutex::new(decoder),
            stop,
        })
    }
}

#[pymethods]
impl AudioReader {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let samples = py.detach(|| {
            let mut guard = self
                .decoder
                .lock()
                .map_err(|_| PyValueError::new_err("audio cursor lock poisoned"))?;
            // Check even after EOF: cancellation must not be mistaken for a
            // successful source completion by the downstream cache owner.
            if self.stop.is_cancelled() {
                guard.take();
                return Err(error_to_python(Error::Cancelled));
            }
            let Some(decoder) = guard.as_mut() else {
                return Ok(None);
            };
            match decoder.next_block() {
                Ok(Some(samples)) => Ok(Some(samples)),
                Ok(None) => {
                    guard.take();
                    Ok(None)
                }
                Err(error) => {
                    guard.take();
                    Err(error_to_python(error))
                }
            }
        })?;
        // Transfer one <=1-second block, not one Python object per sample. Arrow
        // owns the Vec allocation while PyBytes copies its native-endian bytes;
        // numpy.frombuffer can then expose it without another copy.
        Ok(samples.map(|samples| PyBytes::new(py, Buffer::from_vec(samples).as_slice())))
    }

    fn close(&self, py: Python<'_>) {
        // Native cancellation wakes a blocked range read before acquiring its
        // ownership lock. Different readers never share this mutex.
        self.stop.cancel();
        py.detach(|| {
            if let Ok(mut guard) = self.decoder.lock() {
                guard.take();
            }
        });
    }
}
