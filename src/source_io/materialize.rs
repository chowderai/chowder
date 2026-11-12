//! Bounded materialization for readers that consume complete encoded sources.
//!
//! This does not change snapshot or cache authority: callers hash the returned
//! bytes and apply their existing oversize/error policy. The extra byte proves
//! oversize after a stale size hint; it is never a successful truncated payload.
//! Scheduling and cancellation ownership remain with the reader's existing worker.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

fn probe_limit(max_bytes: u64) -> io::Result<u64> {
    max_bytes
        .checked_add(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "source byte limit overflows"))
}

fn allocate(capacity: u64) -> io::Result<Vec<u8>> {
    let capacity = usize::try_from(capacity).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "source size exceeds address space",
        )
    })?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(io::Error::other)?;
    Ok(bytes)
}

/// Read an already-admitted local source without a second pathname probe.
/// The caller must run this blocking operation on its existing I/O worker.
pub(crate) fn read_file_capped(
    path: impl AsRef<Path>,
    size_hint: u64,
    max_bytes: u64,
    cancelled: impl Fn() -> bool,
) -> io::Result<Vec<u8>> {
    check_cancelled(&cancelled)?;
    collect_capped(File::open(path)?, size_hint, max_bytes, cancelled)
}

/// Native random-access consumers retain format-selected reads and seeks, not
/// whole-file materialization or an extra prefetch buffer. The format owns this
/// descriptor through the returned standard-library traits.
pub(crate) fn open_file_seekable(
    path: impl AsRef<Path>,
    cancelled: impl Fn() -> bool,
) -> io::Result<impl Read + Seek> {
    check_cancelled(&cancelled)?;
    Ok(CancellableRead {
        reader: File::open(path)?,
        cancelled,
    })
}

fn check_cancelled(cancelled: &impl Fn() -> bool) -> io::Result<()> {
    if cancelled() {
        // Read::read_to_end retries Interrupted errors. Cancellation is terminal,
        // not an interrupted syscall: returning Interrupted here would spin.
        Err(io::Error::new(
            io::ErrorKind::ConnectionAborted,
            "source read cancelled",
        ))
    } else {
        Ok(())
    }
}

/// Add safe points to std's collector without a second buffer or a new worker.
/// A currently running filesystem syscall still must return cooperatively.
struct CancellableRead<R, F> {
    reader: R,
    cancelled: F,
}

impl<R: Read, F: Fn() -> bool> Read for CancellableRead<R, F> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        check_cancelled(&self.cancelled)?;
        let mut filled = 0;
        while filled < output.len() {
            check_cancelled(&self.cancelled)?;
            let end = output.len().min(filled + 1024 * 1024);
            match self.reader.read(&mut output[filled..end]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        check_cancelled(&self.cancelled)?;
        Ok(filled)
    }
}

impl<R: Seek, F: Fn() -> bool> Seek for CancellableRead<R, F> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        check_cancelled(&self.cancelled)?;
        let position = self.reader.seek(position)?;
        check_cancelled(&self.cancelled)?;
        Ok(position)
    }
}

fn collect_capped(
    mut reader: impl Read,
    size_hint: u64,
    max_bytes: u64,
    cancelled: impl Fn() -> bool,
) -> io::Result<Vec<u8>> {
    check_cancelled(&cancelled)?;
    let read_limit = probe_limit(max_bytes)?;
    let mut bytes = allocate(size_hint.min(read_limit))?;
    while (bytes.len() as u64) < read_limit {
        check_cancelled(&cancelled)?;
        let before = bytes.len();
        // Preserve File's specialized read_to_end/read_buf path, avoiding the
        // generic Read adapter's repeated initialization of spare capacity.
        (&mut reader)
            .take((read_limit - before as u64).min(1024 * 1024))
            .read_to_end(&mut bytes)?;
        check_cancelled(&cancelled)?;
        if bytes.len() == before {
            break;
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    #[ignore = "explicit current materialization microbenchmark"]
    fn benchmark_file_materialization() {
        let context = datafusion::execution::TaskContext::default();
        let file = context
            .runtime_env()
            .disk_manager
            .create_tmp_file("materialization benchmark")
            .unwrap();
        for size in [210_000usize, 5 * 1024 * 1024] {
            std::fs::write(file.path(), vec![71; size]).unwrap();
            for sample in 0..6 {
                let start = std::time::Instant::now();
                for _ in 0..200 {
                    let reader = File::open(file.path()).unwrap();
                    let bytes =
                        super::collect_capped(reader, size as u64, size as u64, || false).unwrap();
                    assert_eq!(bytes.len(), size);
                    std::hint::black_box(bytes);
                }
                eprintln!(
                    "materialize size={size} sample={sample} ms={:.3}",
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }

    #[test]
    fn block_reads_fill_large_requests_and_keep_normal_eof_for_hashers() {
        let data = vec![17; 3 * 1024 * 1024 + 7];
        let mut reader = CancellableRead {
            reader: Cursor::new(&data),
            cancelled: || false,
        };
        let mut output = vec![0; data.len()];
        assert_eq!(reader.read(&mut output).unwrap(), data.len());
        assert_eq!(output, data);
        assert_eq!(reader.read(&mut output).unwrap(), 0);
        reader.rewind().unwrap();
        let mut oversized = vec![0; data.len() + 100];
        assert_eq!(reader.read(&mut oversized).unwrap(), data.len());
        assert_eq!(&oversized[..data.len()], data);
    }

    #[test]
    fn block_reads_check_cancellation_between_chunks() {
        use std::cell::Cell;
        let checks = Cell::new(0);
        let mut reader = CancellableRead {
            reader: Cursor::new(vec![17; 3 * 1024 * 1024]),
            cancelled: || {
                checks.set(checks.get() + 1);
                checks.get() >= 3
            },
        };
        assert_eq!(
            reader
                .read(&mut vec![0; 3 * 1024 * 1024])
                .unwrap_err()
                .kind(),
            io::ErrorKind::ConnectionAborted
        );
        assert_eq!(reader.reader.position(), 1024 * 1024);
    }

    #[test]
    fn seekable_input_preserves_random_access_and_checks_stop_before_open_and_seek() {
        use std::cell::Cell;
        let stopped = Cell::new(false);
        let mut reader = CancellableRead {
            reader: Cursor::new(b"0123456789"),
            cancelled: || stopped.get(),
        };
        assert_eq!(reader.seek(SeekFrom::End(-3)).unwrap(), 7);
        let mut bytes = [0; 2];
        reader.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"78");
        assert_eq!(reader.seek(SeekFrom::Start(1)).unwrap(), 1);
        reader.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"12");
        stopped.set(true);
        assert_eq!(
            reader.seek(SeekFrom::Start(0)).unwrap_err().kind(),
            io::ErrorKind::ConnectionAborted
        );
        assert_eq!(reader.reader.position(), 3);
        assert_eq!(
            reader.read_exact(&mut bytes).unwrap_err().kind(),
            io::ErrorKind::ConnectionAborted
        );
        assert_eq!(
            open_file_seekable("/not-a-source", || true)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::ConnectionAborted
        );
    }

    // Existing collection contract controls without cancellation.
    fn collect_capped(reader: impl Read, hint: u64, limit: u64) -> io::Result<Vec<u8>> {
        super::collect_capped(reader, hint, limit, || false)
    }

    #[test]
    fn cancellation_during_read_discards_partial_bytes_without_retrying() {
        use std::cell::Cell;
        let stopped = Cell::new(false);
        let reads = Cell::new(0);
        struct StopsDuringRead<'a>(&'a Cell<bool>, &'a Cell<usize>);
        impl Read for StopsDuringRead<'_> {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                self.1.set(self.1.get() + 1);
                output[0] = 7;
                self.0.set(true);
                Ok(1)
            }
        }
        let error =
            super::collect_capped(StopsDuringRead(&stopped, &reads), 10, 10, || stopped.get())
                .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
        // Cancellation is checked between bounded collection chunks; repeated
        // short reads within that chunk cannot exceed cap+1 bytes here.
        assert!(reads.get() <= 11);
    }

    #[test]
    fn each_filesystem_read_is_bounded_and_pre_cancel_never_opens_a_path() {
        let error = read_file_capped("/not-a-source", 0, 10, || true).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
        struct BoundedReader(Cursor<Vec<u8>>);
        impl Read for BoundedReader {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                assert!(output.len() <= 1024 * 1024);
                self.0.read(output)
            }
        }
        let mut reader = CancellableRead {
            reader: BoundedReader(Cursor::new(vec![7; 2 * 1024 * 1024])),
            cancelled: || false,
        };
        let mut output = vec![0; 2 * 1024 * 1024];
        assert_eq!(reader.read(&mut output).unwrap(), 2 * 1024 * 1024);
    }

    #[test]
    fn hint_never_authorizes_truncation_or_reading_past_the_probe_byte() {
        for hint in [0, 2, 5, 500] {
            for length in 0..12 {
                let input: Vec<u8> = (0..length).collect();
                let mut cursor = Cursor::new(&input);
                let actual = collect_capped(&mut cursor, hint, 5).unwrap();
                let consumed = input.len().min(6);
                assert_eq!(actual, input[..consumed]);
                assert_eq!(cursor.position(), consumed as u64);
            }
        }
    }

    #[test]
    fn zero_limit_still_distinguishes_empty_from_oversize() {
        assert!(collect_capped(Cursor::new([]), 0, 0).unwrap().is_empty());
        assert_eq!(collect_capped(Cursor::new([7, 8]), 0, 0).unwrap(), [7]);
    }

    #[test]
    fn a_body_error_is_not_published_as_a_successful_partial_source() {
        struct FailedBody(bool);
        impl Read for FailedBody {
            fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
                if self.0 {
                    return Err(io::Error::new(io::ErrorKind::BrokenPipe, "body failed"));
                }
                self.0 = true;
                bytes[0] = 42;
                Ok(1)
            }
        }
        assert_eq!(
            collect_capped(FailedBody(false), 1, 10).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn ordinary_interrupted_reads_retain_standard_library_retry_semantics() {
        struct InterruptedOnce(bool);
        impl Read for InterruptedOnce {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                if !self.0 {
                    self.0 = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                Ok(0)
            }
        }
        assert!(collect_capped(InterruptedOnce(false), 0, 5)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn an_overflowing_limit_is_rejected_before_reading() {
        struct Unreadable;
        impl Read for Unreadable {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                panic!("invalid limit reached the source")
            }
        }
        assert_eq!(
            collect_capped(Unreadable, 0, u64::MAX).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
}
