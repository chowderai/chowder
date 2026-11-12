//! Bounded native range cursor using standard-library buffering. Seeking changes
//! the logical position only; actual repositioning waits for the next read so
//! size probes and seek-away/seek-back preserve the existing read-ahead buffer.

use std::io::{self, BufReader, Read, Seek, SeekFrom};
use tokio_util::sync::CancellationToken;

use super::{ByteSource, SourceDigest};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

struct RangeInput {
    source: ByteSource,
    position: u64,
    stop: CancellationToken,
    digest: Option<Arc<SourceDigest>>,
    // Response lifetime belongs to the cursor: independent decoders must never
    // wait on another cursor's network read or retain its abandoned response.
    continuation: super::continuation::Continuation,
    /// While set, transport refills take one read's bytes instead of a whole buffer.
    partial: Option<Arc<AtomicBool>>,
}

impl RangeInput {
    fn check_stop(&self) -> io::Result<()> {
        if self.stop.is_cancelled() {
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "source read cancelled",
            ))
        } else {
            Ok(())
        }
    }
}

fn seek_position(base: u64, offset: i64) -> io::Result<u64> {
    base.checked_add_signed(offset)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "source seek out of range"))
}

impl Read for RangeInput {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        self.check_stop()?;
        let count = if let ByteSource::Object(source) = &self.source {
            let length = (source.size().saturating_sub(self.position)).min(output.len() as u64);
            if length == 0 {
                return Ok(0);
            }
            let bytes = super::io_runtime().block_on(async {
                tokio::select! {
                    biased;
                    _ = self.stop.cancelled() => Err(io::Error::new(io::ErrorKind::Interrupted, "source read cancelled")),
                    result = self.continuation.read(source.store.as_ref(), &source.meta, self.position..self.position + length) => result.map_err(io::Error::other),
                }
            })?;
            output[..bytes.len()].copy_from_slice(&bytes);
            bytes.len()
        } else if let (ByteSource::Transport(source), true) = (
            &self.source,
            self.partial
                .as_ref()
                .is_some_and(|partial| partial.load(Ordering::Acquire)),
        ) {
            // A refill takes the bytes that have arrived rather than waiting
            // for a whole buffer the decoder may never read.
            let length = (source.size().saturating_sub(self.position)).min(output.len() as u64);
            if length == 0 {
                return Ok(0);
            }
            source.read_some_at(self.position, &mut output[..length as usize], &self.stop)?
        } else {
            self.source.read_into(self.position, output, &self.stop)?
        };
        self.check_stop()?;
        if let Some(digest) = &self.digest {
            digest.observe(self.position, &output[..count])?;
        }
        self.position += count as u64;
        Ok(count)
    }
}

impl Seek for RangeInput {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.check_stop()?;
        self.position = match position {
            SeekFrom::Start(position) => position,
            SeekFrom::Current(offset) => seek_position(self.position, offset)?,
            SeekFrom::End(offset) => seek_position(self.source.size(), offset)?,
        };
        Ok(self.position)
    }
}

pub(crate) struct BufferedSourceReader {
    input: BufReader<RangeInput>,
    // This position can intentionally differ from the buffered physical cursor
    // after a seek. It is reconciled before reading, not a second read buffer.
    logical_position: u64,
}

impl BufferedSourceReader {
    pub(crate) fn new(
        source: ByteSource,
        capacity: usize,
        stop: CancellationToken,
    ) -> io::Result<Self> {
        if capacity == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "source read-ahead must be positive",
            ));
        }
        Ok(Self {
            input: BufReader::with_capacity(
                capacity,
                RangeInput {
                    source,
                    position: 0,
                    stop,
                    digest: None,
                    continuation: super::continuation::Continuation::default(),
                    partial: None,
                },
            ),
            logical_position: 0,
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.input.capacity()
    }

    pub(crate) fn range_hints(&self) -> Option<super::RangeHints> {
        self.input.get_ref().source.range_hints()
    }

    /// While `active` is set, let transport refills return a short read instead
    /// of filling the whole buffer: for a decoder whose source streams only
    /// advised ranges, a wait for bytes past them would never end in time.
    /// Readers of exact lengths, and this one while advice is off, keep whole
    /// refills.
    pub(crate) fn with_partial_refills(mut self, active: Arc<AtomicBool>) -> Self {
        self.input.get_mut().partial = Some(active);
        self
    }

    /// The same cursor in a new child scope of its token, and that scope:
    /// cancelling the scope interrupts this cursor's reads, and cancelling the
    /// cursor's original token still does.
    pub(crate) fn scoped(mut self) -> (Self, CancellationToken) {
        let scope = self.input.get_ref().stop.child_token();
        self.input.get_mut().stop = scope.clone();
        (self, scope)
    }

    /// A retry retains source identity and digest authority, but no unused read
    /// buffer. Each invocation creates an independent zero cursor stopped by
    /// `stop`: this cursor's token, or a child scope of it.
    pub(crate) fn reopen_factory(
        &self,
    ) -> impl Fn(&CancellationToken) -> io::Result<Self> + Send + Sync + 'static {
        let input = self.input.get_ref();
        let source = input.source.clone();
        let digest = input.digest.clone();
        let capacity = self.input.capacity();
        move |stop| {
            let mut reader = Self::new(source.clone(), capacity, stop.clone())?;
            reader.input.get_mut().digest = digest.clone();
            Ok(reader)
        }
    }

    /// Whether every cursor reads the source independently at any offset:
    /// local files and object stores, not a sequential client transport.
    pub(crate) fn random_access(&self) -> bool {
        !matches!(self.input.get_ref().source, ByteSource::Transport(_))
    }

    pub(crate) fn with_digest(mut self, digest: Arc<SourceDigest>) -> io::Result<Self> {
        if digest.size() != self.input.get_ref().source.size() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "source digest size mismatch",
            ));
        }
        self.input.get_mut().digest = Some(digest);
        Ok(self)
    }
}

impl Read for BufferedSourceReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        self.input.get_ref().check_stop()?;
        self.input.get_ref().source.validate()?;
        if output.is_empty() || self.logical_position >= self.input.get_ref().source.size() {
            return Ok(0);
        }
        let physical = self.input.stream_position()?;
        let delta = i128::from(self.logical_position) - i128::from(physical);
        if let Ok(delta) = i64::try_from(delta) {
            // Unlike BufReader::seek, seek_relative preserves in-buffer bytes.
            self.input.seek_relative(delta)?;
        } else {
            self.input.seek(SeekFrom::Start(self.logical_position))?;
        }
        let length = output.len().min(self.input.capacity());
        let count = self.input.read(&mut output[..length])?;
        self.logical_position += count as u64;
        Ok(count)
    }
}

impl Seek for BufferedSourceReader {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.input.get_ref().check_stop()?;
        self.logical_position = match position {
            SeekFrom::Start(position) => position,
            SeekFrom::Current(offset) => seek_position(self.logical_position, offset)?,
            SeekFrom::End(offset) => seek_position(self.input.get_ref().source.size(), offset)?,
        };
        Ok(self.logical_position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source_io::{io_runtime, ObjectSource};
    use object_store::{memory::InMemory, path::Path, ObjectStoreExt};
    use std::sync::Arc;

    fn reader(capacity: usize) -> BufferedSourceReader {
        let store = Arc::new(InMemory::new());
        let path = Path::from("source");
        let meta = io_runtime().block_on(async {
            store
                .put(&path, bytes::Bytes::from_static(b"0123456789abcdef").into())
                .await
                .unwrap();
            store.head(&path).await.unwrap()
        });
        BufferedSourceReader::new(
            ByteSource::Object(ObjectSource::new(store, meta)),
            capacity,
            CancellationToken::new(),
        )
        .unwrap()
    }

    #[test]
    fn a_scoped_cursor_stops_with_its_scope_or_its_original_token() {
        use crate::source_io::{test_gated_reader, Gate};
        use std::sync::atomic::Ordering;
        use std::time::Duration;
        for cancel_scope in [true, false] {
            let gate = Arc::new(Gate::default());
            let stop = CancellationToken::new();
            let cursor = test_gated_reader(Arc::new(vec![7; 64]), gate.clone(), stop.clone());
            let (mut cursor, scope) = cursor.scoped();
            gate.armed.store(true, Ordering::SeqCst);
            let (done, read) = std::sync::mpsc::channel();
            let reader = std::thread::spawn(move || {
                let mut byte = [0; 1];
                let _ = done.send(cursor.read(&mut byte).map_err(|error| error.kind()));
            });
            while !gate.waiting.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            if cancel_scope {
                scope.cancel();
            } else {
                stop.cancel();
            }
            let result = read.recv_timeout(Duration::from_secs(5));
            // Release a read the scope failed to interrupt, so the test fails
            // instead of hanging.
            stop.cancel();
            reader.join().unwrap();
            assert_eq!(
                result,
                Ok(Err(io::ErrorKind::Interrupted)),
                "cancel scope {cancel_scope}"
            );
            assert!(scope.is_cancelled());
        }
        // The scope is a child: cancelling it leaves the original token live.
        let original = reader(4);
        let token = original.input.get_ref().stop.clone();
        let (_, scope) = original.scoped();
        scope.cancel();
        assert!(!token.is_cancelled());
    }

    #[test]
    fn reopen_factory_has_independent_position_and_shared_stop_and_digest() {
        let original = reader(4);
        let digest = Arc::new(SourceDigest::new(original.input.get_ref().source.size()));
        let mut original = original.with_digest(digest).unwrap();
        let reopen = original.reopen_factory();
        let mut bytes = [0; 2];
        original.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"01");
        let stop = original.input.get_ref().stop.clone();
        let mut retry = reopen(&stop).unwrap();
        retry.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"01");
        original.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"23");
        assert!(Arc::ptr_eq(
            original.input.get_ref().digest.as_ref().unwrap(),
            retry.input.get_ref().digest.as_ref().unwrap()
        ));
        original.input.get_ref().stop.cancel();
        assert_eq!(
            retry.read(&mut bytes).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        assert_eq!(
            reopen(&stop).unwrap().read(&mut bytes).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        // A child scope stops its own cursor without stopping the original's.
        let parent = CancellationToken::new();
        let child = parent.child_token();
        let mut scoped = reopen(&child).unwrap();
        child.cancel();
        assert_eq!(
            scoped.read(&mut bytes).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        assert!(!parent.is_cancelled());
    }

    #[test]
    fn standard_buffer_is_reused_after_size_probe_and_backwards_seek() {
        let mut reader = reader(8);
        let mut byte = [0];
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"0");
        assert_eq!(reader.input.get_ref().position, 8);
        reader.seek(SeekFrom::End(0)).unwrap();
        reader.seek(SeekFrom::Start(3)).unwrap();
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"3");
        assert_eq!(reader.input.get_ref().position, 8);
        reader.seek(SeekFrom::Current(-3)).unwrap();
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"1");
        assert_eq!(reader.input.get_ref().position, 8);
    }

    #[test]
    fn read_trait_supports_full_collection_using_bounded_refills() {
        let mut reader = reader(3);
        let mut output = Vec::new();
        reader.read_to_end(&mut output).unwrap();
        assert_eq!(output, b"0123456789abcdef");
        assert_eq!(reader.stream_position().unwrap(), 16);
        reader.seek(SeekFrom::Start(u64::MAX)).unwrap();
        assert_eq!(reader.read(&mut [0; 1]).unwrap(), 0);
        assert!(reader.seek(SeekFrom::Current(1)).is_err());
        reader.seek(SeekFrom::Start(0)).unwrap();
        assert_eq!(reader.read(&mut [0; 100]).unwrap(), 3);
    }

    #[test]
    fn cancelled_cursor_does_not_deliver_buffered_bytes() {
        let mut reader = reader(8);
        reader.read_exact(&mut [0; 1]).unwrap();
        reader.input.get_ref().stop.cancel();
        assert_eq!(
            reader.read(&mut [0; 1]).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        assert_eq!(
            reader.seek(SeekFrom::Start(0)).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
    }
}
