//! Range transport boundary borrowed by the shared native buffered source.
//! Native owners refill without Python; custom Python source handles retain
//! their existing deferred-reference and typed-exception behavior.
//! No worker, queue, scheduling policy or transport lifetime is owned here.

use crate::python_bridge::DeferredPy;
use bytes::Bytes;
use futures::future::BoxFuture;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::io;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// The owning transport supplies one bounded asynchronous read. This callback
/// is Rust-only and owns its future; it must not block the Tokio polling thread.
pub(crate) type NativeReadAt =
    Arc<dyn Fn(u64, usize) -> BoxFuture<'static, io::Result<Bytes>> + Send + Sync>;

/// Advice about the byte ranges a decoder will read next, in read order;
/// `None` ends advice. It never changes what a read returns.
pub(crate) type RangeHints = Arc<dyn Fn(Option<&[(u64, u64)]>) + Send + Sync>;

enum ReadAt {
    Python(DeferredPy),
    Native(NativeReadAt),
}

pub(crate) struct RangeTransport {
    size: u64,
    read_at: ReadAt,
    hints: Option<RangeHints>,
}

impl RangeTransport {
    pub(crate) fn new(size: u64, read_at: Py<PyAny>) -> Self {
        Self {
            size,
            read_at: ReadAt::Python(DeferredPy::decref_only(read_at)),
            hints: None,
        }
    }

    pub(crate) fn native(size: u64, read_at: NativeReadAt) -> Self {
        Self {
            size,
            read_at: ReadAt::Native(read_at),
            hints: None,
        }
    }

    /// A native transport whose owner prefetches advised ranges.
    pub(crate) fn with_hints(mut self, hints: RangeHints) -> Self {
        self.hints = Some(hints);
        self
    }

    pub(crate) fn hints(&self) -> Option<RangeHints> {
        self.hints.clone()
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    /// Explicit source-owner retirement, after all decoder cursors have closed.
    /// Finalize only this source's callback, never the process-wide graveyard.
    pub(crate) fn retire(mut self, py: Python<'_>) -> PyResult<()> {
        match &mut self.read_at {
            ReadAt::Python(callback) => callback.finalize(py),
            ReadAt::Native(_) => Ok(()),
        }
    }

    pub(crate) fn read_exact_at(
        &self,
        mut offset: u64,
        mut output: &mut [u8],
        stop: &CancellationToken,
    ) -> io::Result<()> {
        while !output.is_empty() {
            let count = self.read_some_at(offset, output, stop)?;
            offset += count as u64;
            output = &mut output[count..];
        }
        Ok(())
    }

    /// One transport read: at least one byte, possibly fewer than requested.
    /// A cursor refill takes what has arrived instead of waiting for a whole
    /// buffer, so a decoder that needs few bytes past a seek waits for few.
    pub(crate) fn read_some_at(
        &self,
        offset: u64,
        output: &mut [u8],
        stop: &CancellationToken,
    ) -> io::Result<usize> {
        if stop.is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "source read cancelled",
            ));
        }
        let count = match &self.read_at {
            ReadAt::Native(read_at) => {
                let bytes = super::io_runtime().block_on(async {
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => Err(io::Error::new(io::ErrorKind::Interrupted, "source read cancelled")),
                        bytes = read_at(offset, output.len()) => bytes,
                    }
                })?;
                if bytes.is_empty() || bytes.len() > output.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid transport range length",
                    ));
                }
                output[..bytes.len()].copy_from_slice(&bytes);
                bytes.len()
            }
            ReadAt::Python(read_at) => Python::attach(|py| {
                // The source owner enforces its own range and byte budgets.
                // A custom handle may return a short block.
                let result = read_at.bind(py).call1((offset, output.len()));
                let bytes = result.and_then(|value| {
                    let bytes = value.cast::<PyBytes>()?.as_bytes();
                    if bytes.is_empty() || bytes.len() > output.len() {
                        return Err(pyo3::exceptions::PyOSError::new_err(
                            "invalid transport range length",
                        ));
                    }
                    output[..bytes.len()].copy_from_slice(bytes);
                    Ok(bytes.len())
                });
                bytes.map_err(|error| {
                    io::Error::other(TransportError {
                        message: error.to_string(),
                        exception: DeferredPy::decref_only(
                            error.value(py).clone().unbind().into_any(),
                        ),
                    })
                })
            })?,
        };
        Ok(count)
    }
}

/// Once armed, every range read waits until its cursor is stopped, as a
/// network read can.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct Gate {
    pub armed: std::sync::atomic::AtomicBool,
    pub waiting: std::sync::atomic::AtomicBool,
}

/// A cursor over `bytes` whose reads wait on `gate`, stopped by `stop`.
#[cfg(test)]
pub(crate) fn test_gated_reader(
    bytes: Arc<Vec<u8>>,
    gate: Arc<Gate>,
    stop: CancellationToken,
) -> super::BufferedSourceReader {
    use std::sync::atomic::Ordering;
    let size = bytes.len() as u64;
    let source = RangeTransport::native(
        size,
        Arc::new(move |offset, length| {
            if gate.armed.load(Ordering::SeqCst) {
                gate.waiting.store(true, Ordering::SeqCst);
                return Box::pin(futures::future::pending());
            }
            let start = offset as usize;
            let end = (start + length).min(bytes.len());
            let range = Bytes::copy_from_slice(&bytes[start..end]);
            Box::pin(async move { Ok(range) })
        }),
    );
    super::BufferedSourceReader::new(super::ByteSource::Transport(Arc::new(source)), 4096, stop)
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source_io::{BufferedSourceReader, ByteSource};
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn native_partial_ranges_use_the_existing_buffered_cursor() {
        let calls = Arc::new(AtomicUsize::new(0));
        let called = calls.clone();
        let source = RangeTransport::native(
            32,
            Arc::new(move |offset, length| {
                called.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(Bytes::from(
                        (offset..offset + length.min(3) as u64)
                            .map(|i| i as u8)
                            .collect::<Vec<_>>(),
                    ))
                })
            }),
        );
        let stop = CancellationToken::new();
        let mut output = [0; 8];
        source.read_exact_at(5, &mut output, &stop).unwrap();
        assert_eq!(output, [5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let mut cursor =
            BufferedSourceReader::new(ByteSource::Transport(Arc::new(source)), 8, stop).unwrap();
        cursor.seek(SeekFrom::Start(5)).unwrap();
        let mut first = [0; 1];
        cursor.read_exact(&mut first).unwrap();
        assert_eq!(first, [5]);
        let after_refill = calls.load(Ordering::SeqCst);
        cursor.seek(SeekFrom::Start(7)).unwrap();
        let mut next = [0; 2];
        cursor.read_exact(&mut next).unwrap();
        assert_eq!(next, [7, 8]);
        assert_eq!(calls.load(Ordering::SeqCst), after_refill);
        cursor.seek(SeekFrom::Start(31)).unwrap();
        cursor.read_exact(&mut first).unwrap();
        assert_eq!(first, [31]);
        assert_eq!(cursor.read(&mut first).unwrap(), 0);
    }

    #[test]
    fn partial_refill_cursors_take_what_one_transport_read_returns() {
        let calls = Arc::new(AtomicUsize::new(0));
        let called = calls.clone();
        let source = RangeTransport::native(
            32,
            Arc::new(move |offset, length| {
                called.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(Bytes::from(
                        (offset..offset + length.min(3) as u64)
                            .map(|i| i as u8)
                            .collect::<Vec<_>>(),
                    ))
                })
            }),
        );
        let mut cursor = BufferedSourceReader::new(
            ByteSource::Transport(Arc::new(source)),
            8,
            CancellationToken::new(),
        )
        .unwrap()
        .with_partial_refills(Arc::new(std::sync::atomic::AtomicBool::new(true)));
        cursor.seek(SeekFrom::Start(5)).unwrap();
        let mut first = [0; 1];
        cursor.read_exact(&mut first).unwrap();
        assert_eq!(first, [5]);
        // One transport read per refill: the short reply (5..8) is kept rather
        // than waiting to fill the whole buffer.
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let mut next = [0; 3];
        cursor.read_exact(&mut next).unwrap();
        assert_eq!(next, [6, 7, 8]);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn native_refills_reject_empty_and_oversized_replies() {
        for bytes in [Bytes::new(), Bytes::from_static(b"too long")] {
            let source = RangeTransport::native(
                8,
                Arc::new(move |_, _| {
                    let bytes = bytes.clone();
                    Box::pin(async move { Ok(bytes) })
                }),
            );
            assert_eq!(
                source
                    .read_exact_at(0, &mut [0; 2], &CancellationToken::new())
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn cancelled_native_refill_drops_its_pending_future() {
        struct Guard(Arc<AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let retired = Arc::new(AtomicUsize::new(0));
        let observed = retired.clone();
        let stop = CancellationToken::new();
        let cancel = stop.clone();
        let source = RangeTransport::native(
            8,
            Arc::new(move |_, _| {
                let guard = Guard(observed.clone());
                let cancel = cancel.clone();
                Box::pin(async move {
                    let _guard = guard;
                    cancel.cancel();
                    futures::future::pending().await
                })
            }),
        );
        let error = source.read_exact_at(0, &mut [0; 2], &stop).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(retired.load(Ordering::SeqCst), 1);
    }
}

/// Preserve typed cancellation/protocol errors through FFmpeg's io::Error seam.
/// Deferred ownership also covers exceptions whose tracebacks retain transport
/// objects; native decoder Drop must not execute those Python finalizers.
#[derive(Debug)]
struct TransportError {
    message: String,
    exception: DeferredPy,
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TransportError {}

pub(crate) fn error_to_python(error: &io::Error) -> PyErr {
    if let Some(transport) = error
        .get_ref()
        .and_then(|value| value.downcast_ref::<TransportError>())
    {
        Python::attach(|py| PyErr::from_value(transport.exception.bind(py).clone()))
    } else {
        io::Error::new(error.kind(), error.to_string()).into()
    }
}
