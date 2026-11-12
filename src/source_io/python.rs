//! Python control-plane bridges for the shared native byte source and cursor.
//! Native codecs own the Rust cursor directly, not this mutex/Python bridge.
use super::{BufferedSourceReader, ByteSource, SourceDigest};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

/// Control-plane access to the same constant-space hash state used by native
/// cursors. Source validation and cache publication remain with existing owners.
#[pyclass(frozen, name = "_SourceDigest", module = "chowder._native")]
pub(crate) struct SourceDigestHandle {
    state: Arc<SourceDigest>,
}

impl SourceDigestHandle {
    pub(crate) fn shared(&self) -> Arc<SourceDigest> {
        self.state.clone()
    }
}

#[pymethods]
impl SourceDigestHandle {
    #[new]
    fn new(size: u64) -> Self {
        Self {
            state: Arc::new(SourceDigest::new(size)),
        }
    }

    fn observe(&self, py: Python<'_>, offset: u64, data: &[u8]) -> PyResult<()> {
        py.detach(|| self.state.observe(offset, data))
            .map_err(PyErr::from)
    }

    #[getter]
    fn covered(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| self.state.covered()).map_err(PyErr::from)
    }

    fn observed(&self, py: Python<'_>) -> PyResult<Option<String>> {
        py.detach(|| self.state.observed()).map_err(PyErr::from)
    }

    fn verified(&self, py: Python<'_>) -> PyResult<Option<String>> {
        py.detach(|| self.state.verified()).map_err(PyErr::from)
    }

    fn install_verified(&self, py: Python<'_>, fresh: &Self) -> PyResult<String> {
        py.detach(|| self.state.install_verified(&fresh.state))
            .map_err(PyErr::from)
    }
}

/// Python's control-plane view of a source usable directly by native decoders.
/// It owns no cursor or scheduler. Cancellation belongs to the calling execution;
/// native consumers poll/drop ObjectSource read_all/read_range/read_into operations under that existing owner.
#[pyclass(frozen, name = "_ByteSource", module = "chowder._native")]
pub(crate) struct ByteSourceHandle {
    source: Mutex<Option<ByteSource>>,
}

impl ByteSourceHandle {
    /// A native transport that takes no advice: its owner streams the source
    /// in order.
    pub(crate) fn from_native_transport(
        size: u64,
        read_at: super::transport::NativeReadAt,
    ) -> Self {
        Self::new(ByteSource::Transport(Arc::new(
            super::transport::RangeTransport::native(size, read_at),
        )))
    }

    /// A native transport whose owner prefetches the ranges decoders advise.
    pub(crate) fn from_advised_transport(
        size: u64,
        read_at: super::transport::NativeReadAt,
        hints: super::RangeHints,
    ) -> Self {
        Self::new(ByteSource::Transport(Arc::new(
            super::transport::RangeTransport::native(size, read_at).with_hints(hints),
        )))
    }

    pub(crate) fn new(source: ByteSource) -> Self {
        Self {
            source: Mutex::new(Some(source)),
        }
    }

    pub(crate) fn snapshot(&self) -> PyResult<ByteSource> {
        self.source
            .lock()
            .map_err(|_| PyValueError::new_err("source handle lock poisoned"))?
            .clone()
            .ok_or_else(|| PyValueError::new_err("source handle is closed"))
    }

    fn cursor(
        &self,
        py: Python<'_>,
        readahead: usize,
        digest: Option<&SourceDigestHandle>,
    ) -> PyResult<(BufferedSourceReader, tokio_util::sync::CancellationToken)> {
        let stop = crate::source_stop::current_signal(py)?
            .map_or_else(tokio_util::sync::CancellationToken::new, |parent| {
                parent.child_token()
            });
        let mut reader = BufferedSourceReader::new(self.snapshot()?, readahead, stop.clone())?;
        if let Some(digest) = digest {
            reader = reader.with_digest(digest.state.clone())?;
        }
        Ok((reader, stop))
    }
}

#[pymethods]
impl ByteSourceHandle {
    /// Private bridge for a transport that already owns range validation and
    /// cancellation (e.g. a custom Python file-like source). Not a source scheduler or a
    /// public alternative to native Local/object-store I/O.
    #[staticmethod]
    fn _from_range_transport(size: u64, read_at: Bound<'_, PyAny>) -> PyResult<Self> {
        if !read_at.is_callable() {
            return Err(PyValueError::new_err("range transport must be callable"));
        }
        Ok(Self::new(ByteSource::Transport(Arc::new(
            super::transport::RangeTransport::new(size, read_at.unbind()),
        ))))
    }

    #[cfg(unix)]
    #[staticmethod]
    #[pyo3(signature = (fd, *, strict_identity=true))]
    fn from_fd(py: Python<'_>, fd: i32, strict_identity: bool) -> PyResult<Self> {
        let source = py.detach(|| super::local::LocalSource::from_fd(fd, strict_identity))?;
        Ok(Self::new(ByteSource::Local(std::sync::Arc::new(source))))
    }

    #[getter]
    fn size(&self) -> PyResult<u64> {
        Ok(self.snapshot()?.size())
    }

    /// A file on a local filesystem, as classified by known filesystem identifiers; unknown platforms or failed
    /// fstatfs retain the local classification. Reads use positioned access.
    #[getter]
    fn is_local(&self) -> PyResult<bool> {
        Ok(self.snapshot()?.is_local())
    }

    fn validate(&self, py: Python<'_>) -> PyResult<()> {
        let source = self.snapshot()?;
        py.detach(|| source.validate()).map_err(PyErr::from)
    }

    /// Release this control-plane owner even if a Python traceback retains it.
    /// Existing cursors own independent source snapshots and remain valid until
    /// their own close/cancellation; never close a descriptor under a live read.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let source = self
                .source
                .lock()
                .map_err(|_| PyValueError::new_err("source handle lock poisoned"))?
                .take();
            drop(source);
            Ok(())
        })
    }

    /// The transport owner calls this after closing all cursors. Generic source
    /// close/Drop must never execute arbitrary Python or global reclamation.
    fn _retire_transport(&self, py: Python<'_>) -> PyResult<()> {
        let transport = {
            let mut slot = self
                .source
                .lock()
                .map_err(|_| PyValueError::new_err("source handle lock poisoned"))?;
            match slot.take() {
                Some(ByteSource::Transport(source)) => match Arc::try_unwrap(source) {
                    Ok(source) => source,
                    Err(source) => {
                        *slot = Some(ByteSource::Transport(source));
                        return Err(PyValueError::new_err("transport still has active cursors"));
                    }
                },
                None => return Ok(()),
                other => {
                    *slot = other;
                    return Err(PyValueError::new_err("source is not a Python transport"));
                }
            }
        };
        // No lock is held across Python finalization.
        transport.retire(py)
    }

    /// A cursor is execution-owned; unlike its immutable source it retains this
    /// execution's stop scope. Native decoders can consume the Rust Read/Seek
    /// implementation directly, without this Python control-plane bridge.
    #[pyo3(signature = (readahead, *, digest=None))]
    fn open_reader(
        &self,
        py: Python<'_>,
        readahead: usize,
        digest: Option<&SourceDigestHandle>,
    ) -> PyResult<ByteSourceReader> {
        let (reader, stop) = self.cursor(py, readahead, digest)?;
        Ok(ByteSourceReader {
            reader: Mutex::new(Some(reader)),
            stop,
        })
    }

    /// Codec iteration owns the cursor directly. Native Local/object/Flight
    /// sources need no Python callbacks; custom Python sources refill this
    /// same bounded native input buffer through their explicit callback.
    #[pyo3(signature = (origin_s, readahead, *, digest=None))]
    fn open_audio(
        &self,
        py: Python<'_>,
        origin_s: f64,
        readahead: usize,
        digest: Option<&SourceDigestHandle>,
    ) -> PyResult<crate::media_audio::AudioReader> {
        let (reader, stop) = self.cursor(py, readahead, digest)?;
        crate::media_audio::AudioReader::open(py, reader, origin_s, stop)
    }

    /// (duration, audio origin), or None when no audio stream exists.
    #[pyo3(signature = (readahead, *, digest=None))]
    fn probe_audio(
        &self,
        py: Python<'_>,
        readahead: usize,
        digest: Option<&SourceDigestHandle>,
    ) -> PyResult<Option<(Option<f64>, f64)>> {
        let (reader, stop) = self.cursor(py, readahead, digest)?;
        py.detach(|| crate::media_decoder::probe_audio(reader, stop))
            .map_err(crate::media_audio::error_to_python)
    }

    #[pyo3(signature = (window_s, readahead, *, threads=4, content=true, grid_range=(0, None), limit=None, digest=None, lanes=false, range_hints=false))]
    #[allow(clippy::too_many_arguments)]
    fn open_video(
        &self,
        py: Python<'_>,
        window_s: f64,
        readahead: usize,
        threads: usize,
        content: bool,
        grid_range: (i64, Option<i64>),
        limit: Option<usize>,
        digest: Option<&SourceDigestHandle>,
        lanes: bool,
        range_hints: bool,
    ) -> PyResult<crate::media_video::VideoReader> {
        let (reader, stop) = self.cursor(py, readahead, digest)?;
        crate::media_video::VideoReader::open(
            py,
            reader,
            crate::media_video::VideoReadOptions {
                window_s,
                threads,
                content,
                grid_range,
                limit,
                lanes,
                range_hints,
            },
            stop,
        )
    }

    pub(crate) fn read_at<'py>(
        &self,
        py: Python<'py>,
        offset: u64,
        length: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let source = self.snapshot()?;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| PyValueError::new_err("source range overflow"))?;
        if end > source.size() {
            return Err(PyValueError::new_err("range exceeds pinned source size"));
        }
        let length = usize::try_from(length)
            .map_err(|_| PyValueError::new_err("source range exceeds addressable memory"))?;
        // Initialize the not-yet-exposed Python bytes directly, avoiding a second
        // native staging allocation. Source I/O runs with the GIL detached.
        PyBytes::new_with(py, length, |output| {
            crate::source_stop::detach_stoppable(py, |stop| source.read_into(offset, output, stop))?
                .map(|_| ())
                .map_err(|error| super::error_to_python(&error))
        })
    }
}

/// Private cursor bridge for existing Python source consumers and contract tests.
/// The per-cursor lock never serializes independent sources or decoder cursors.
#[pyclass(frozen, name = "_ByteSourceReader", module = "chowder._native")]
pub(crate) struct ByteSourceReader {
    reader: Mutex<Option<BufferedSourceReader>>,
    stop: tokio_util::sync::CancellationToken,
}

impl ByteSourceReader {
    fn access<T: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut BufferedSourceReader) -> std::io::Result<T> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let mut guard = self
                .reader
                .lock()
                .map_err(|_| PyValueError::new_err("source cursor lock poisoned"))?;
            let reader = guard
                .as_mut()
                .ok_or_else(|| PyValueError::new_err("source cursor is closed"))?;
            let result = work(reader);
            if self.stop.is_cancelled() {
                guard.take();
                return Err(crate::query_cancel::PythonCancellation::Programmatic.into_pyerr());
            }
            result.map_err(|error| super::error_to_python(&error))
        })
    }
}

#[pymethods]
impl ByteSourceReader {
    /// At most one configured read-ahead block, even for a larger requested read.
    fn read<'py>(&self, py: Python<'py>, length: usize) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.access(py, |reader| {
            let mut bytes = vec![0; length.min(reader.capacity())];
            let count = reader.read(&mut bytes)?;
            bytes.truncate(count);
            Ok(bytes)
        })?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (offset, whence=0))]
    fn seek(&self, py: Python<'_>, offset: i64, whence: u8) -> PyResult<u64> {
        let position = match whence {
            0 if offset >= 0 => SeekFrom::Start(offset as u64),
            1 => SeekFrom::Current(offset),
            2 => SeekFrom::End(offset),
            _ => return Err(PyValueError::new_err("invalid source seek")),
        };
        self.access(py, |reader| reader.seek(position))
    }

    fn tell(&self, py: Python<'_>) -> PyResult<u64> {
        self.access(py, |reader| reader.stream_position())
    }

    fn close(&self, py: Python<'_>) {
        // Wake any native remote read before waiting for its cursor ownership.
        self.stop.cancel();
        py.detach(|| {
            if let Ok(mut guard) = self.reader.lock() {
                guard.take();
            }
        });
    }
}
