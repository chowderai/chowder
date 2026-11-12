//! Shared content-digest primitives.
//!
//! Cache identity, payload validation, and image provenance must spell SHA-256 identically. Keep
//! the streaming/file and bytes-in-hand implementations here so those correctness boundaries
//! cannot drift.

use std::io::{self, Read};
use std::path::Path;

use ring::digest::{self, Context, SHA256};

pub(crate) fn sha256_context() -> Context {
    Context::new(&SHA256)
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    lower_hex(digest::digest(&SHA256, bytes).as_ref())
}

pub(crate) fn sha256_file(path: &Path) -> io::Result<String> {
    sha256_reader(std::fs::File::open(path)?)
}

/// Hash a caller-owned byte stream without changing its I/O/cancellation policy.
pub(crate) fn sha256_reader(mut reader: impl Read) -> io::Result<String> {
    let mut hasher = sha256_context();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(read) => read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(lower_hex(hasher.finish().as_ref()))
}

pub(crate) fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(crate) fn lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_sha256_known_answers_are_backend_independent() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn bytes_and_file_hashes_are_identical_lowercase_sha256() {
        let path = std::env::temp_dir().join(format!(
            "chowder-content-hash-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, b"chowder").unwrap();
        let bytes = sha256_hex(b"chowder");
        assert_eq!(sha256_file(&path).unwrap(), bytes);
        assert!(is_sha256_hex(&bytes));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn streamed_hash_preserves_short_reads_and_propagates_late_failure() {
        struct ShortReader<'a>(&'a [u8]);
        impl Read for ShortReader<'_> {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                assert!(out.len() <= 1 << 20);
                let length = out.len().min(3);
                self.0.read(&mut out[..length])
            }
        }
        let bytes = b"one complete source, delivered in short reads";
        assert_eq!(
            sha256_reader(ShortReader(bytes)).unwrap(),
            sha256_hex(bytes)
        );

        struct FailedTail;
        impl Read for FailedTail {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "source stopped",
                ))
            }
        }
        let error = sha256_reader(ShortReader(bytes).chain(FailedTail)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
        assert_eq!(error.to_string(), "source stopped");
    }

    #[test]
    fn interrupted_reads_retry_without_changing_the_digest() {
        struct InterruptedReader<'a> {
            bytes: &'a [u8],
            interrupt: bool,
        }
        impl Read for InterruptedReader<'_> {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                self.interrupt = !self.interrupt;
                if self.interrupt {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                let length = out.len().min(3);
                self.bytes.read(&mut out[..length])
            }
        }
        let bytes = b"a source read interrupted between successful short reads";
        assert_eq!(
            sha256_reader(InterruptedReader {
                bytes,
                interrupt: false,
            })
            .unwrap(),
            sha256_hex(bytes)
        );
    }
}
