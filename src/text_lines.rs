//! Shared incremental line decoder; source ownership and batching stay with the caller.

use bytes::Bytes;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::pyclass::{PyTraverseError, PyVisit};

pub(crate) struct LineDecoder {
    chunk: Bytes,
    offset: usize,
    partial: Vec<u8>,
    has_partial: bool,
    content: bool,
    pub(crate) done: bool,
}

impl LineDecoder {
    pub(crate) fn new(content: bool) -> Self {
        Self {
            chunk: Bytes::new(),
            offset: 0,
            partial: Vec::new(),
            has_partial: false,
            content,
            done: false,
        }
    }

    /// Called only after next_line has consumed the preceding chunk.
    pub(crate) fn push(&mut self, chunk: Bytes) {
        debug_assert!(self.chunk.is_empty());
        debug_assert!(!self.done);
        self.chunk = chunk;
        self.offset = 0;
    }

    /// Outer None means more input is needed (or EOF); inner None is a counted
    /// row whose content was not requested. Count-only scans never retain tails.
    pub(crate) fn next_line(&mut self) -> Option<Option<String>> {
        let remaining = &self.chunk[self.offset..];
        if let Some(end) = remaining.iter().position(|&byte| byte == b'\n') {
            let line = if !self.content {
                None
            } else if self.partial.is_empty() {
                Some(decode_line(&remaining[..end]))
            } else {
                self.partial.extend_from_slice(&remaining[..end]);
                let line = decode_line(&self.partial);
                self.partial.clear();
                Some(line)
            };
            self.has_partial = false;
            self.offset += end + 1;
            return Some(line);
        }
        if !remaining.is_empty() {
            self.has_partial = true;
            if self.content {
                self.partial.extend_from_slice(remaining);
            }
        }
        self.chunk = Bytes::new();
        self.offset = 0;
        if self.done && self.has_partial {
            self.has_partial = false;
            let line = self.content.then(|| decode_line(&self.partial));
            self.partial.clear();
            return Some(line);
        }
        None
    }
}

fn decode_line(raw: &[u8]) -> String {
    let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    String::from_utf8_lossy(raw).into_owned()
}

/// Thin file-like adapter for uploaded sources. Python retains explicit close
/// ownership; line scanning/decoding detaches the GIL and shares the native core.
#[pyclass(module = "chowder._native")]
pub(crate) struct TextLines {
    reader: Option<Py<PyAny>>,
    decoder: LineDecoder,
    chunk_size: usize,
}

#[pymethods]
impl TextLines {
    #[new]
    fn new(reader: Py<PyAny>, chunk_size: usize, content: bool) -> PyResult<Self> {
        if chunk_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "text chunk size must be positive",
            ));
        }
        Ok(Self {
            reader: Some(reader),
            decoder: LineDecoder::new(content),
            chunk_size,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.reader)
    }

    fn __clear__(&mut self) {
        self.reader = None;
        self.decoder = LineDecoder::new(false);
        self.decoder.done = true;
    }

    pub(crate) fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<String>> {
        loop {
            if let Some(line) = py.detach(|| self.decoder.next_line()) {
                return Ok(Some(line.unwrap_or_default()));
            }
            if self.decoder.done {
                return Ok(None);
            }
            let chunk: PyBackedBytes = self
                .reader
                .as_ref()
                .expect("live decoder retains its source")
                .bind(py)
                .call_method1("read", (self.chunk_size,))?
                .extract()?;
            if chunk.is_empty() {
                self.decoder.done = true;
            } else {
                self.decoder.push(Bytes::from_owner(chunk));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_only_discards_arbitrarily_long_partial_lines() {
        let mut decoder = LineDecoder::new(false);
        for _ in 0..20 {
            decoder.push(Bytes::from(vec![b'x'; 100_000]));
            assert!(decoder.next_line().is_none());
            assert!(decoder.chunk.is_empty());
            assert_eq!(decoder.partial.capacity(), 0);
        }
        decoder.done = true;
        assert_eq!(decoder.next_line(), Some(None));
        assert_eq!(decoder.next_line(), None);
    }

    #[test]
    fn byte_boundaries_preserve_decoding_and_final_line() {
        let input = b"\xef\xbb\xbffirst\r\n\n\xef\xbb\xbf\xe0\xae\xa4\n\xfftail\r";
        for size in 1..=input.len() {
            let mut decoder = LineDecoder::new(true);
            let mut lines = Vec::new();
            for chunk in input.chunks(size) {
                decoder.push(Bytes::copy_from_slice(chunk));
                while let Some(line) = decoder.next_line() {
                    lines.push(line.unwrap());
                }
            }
            decoder.done = true;
            while let Some(line) = decoder.next_line() {
                lines.push(line.unwrap());
            }
            assert_eq!(lines, ["first", "", "த", "\u{fffd}tail"]);
        }
    }
}
