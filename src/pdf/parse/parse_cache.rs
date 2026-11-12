//! Streaming and bytes-in-hand SHA-256 helpers for parsed-document identity.
//!
//! Both paths must hash exactly the same input bytes so local and remote copies share
//! cache entries. Shared Source I/O owns reading; the result-cache layer retains
//! digest interpretation and catalog membership. Hash incrementally to bound memory.

use std::path::PathBuf;

use pyo3::prelude::*;

/// Streaming SHA-256 of a file, in 1 MiB chunks so a large PDF is never fully resident.
///
/// Releases the GIL around read+hash on admitted-source cache probes, including hits.
#[pyfunction]
pub(crate) fn sha256_of_file(py: Python<'_>, path: PathBuf) -> PyResult<String> {
    crate::source_stop::detach_stoppable(py, |stop| {
        crate::source_io::open_file_seekable(&path, || stop.is_cancelled())
            .and_then(crate::content_hash::sha256_reader)
    })?
    .map_err(Into::into)
}

/// SHA-256 of an in-memory buffer — byte-identical to [`sha256_of_file`] on the same content, so a
/// remotely-fetched document and the same file on disk land on ONE cache entry.
#[pyfunction]
pub(crate) fn sha256_of_bytes(py: Python<'_>, data: &[u8]) -> String {
    py.detach(|| crate::content_hash::sha256_hex(data))
}

/// Whether `s` is a well-formed SHA-256 hex digest — the guard on anything read back from the uri
/// hint index, which is untrusted-by-construction (a stale or corrupt hint must degrade to a MISS,
/// never to a wrong lookup).
#[pyfunction]
pub(crate) fn is_sha256_hex(s: &str) -> bool {
    crate::content_hash::is_sha256_hex(s)
}
