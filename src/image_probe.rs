//! `read_images('*.jpg')` encoded-image-grain source: the GIL-free image probe.
//!
//! `probe_images(data)` takes a batch of encoded image byte buffers and returns, columnar, the
//! per-frame metadata the Python producer assembles into an `IMAGE_SCHEMA` RecordBatch: the probed
//! `format` and pixel `width`/`height`, plus an optional row-local SHA-256 for video frames. It is DECODE-FREE
//! in the pixel sense — `ImageReader::into_dimensions` reads only the header — so a large corpus
//! probes fast. Like `tokenize`/`similarity`, the heavy work runs **inside** the call over rayon with the
//! GIL released (`py.detach`), keeping the engine single-partition.
//!
//! The bytes are NOT copied into Rust: we borrow each `&[u8]` out of the caller's `bytes` objects
//! (`PyBackedBytes`, which keeps the Python buffer alive without the GIL) and hand plain slices to
//! rayon — the encoded payload itself is carried into Arrow on the Python side, so Rust only reads.
//!
//! A byte buffer that isn't a recognizable image doesn't fail the batch: its `format`/`width`/
//! `height` come back `None` and the message lands in `errors`, so the row is still emitted with its
//! bytes (`read_images` never silently drops a file).

use std::io::Cursor;

use image::ImageReader;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use rayon::prelude::*;

/// One probed frame: `(content_hash_hex, format, width, height, error)`. The optional hash names the
/// row-local `image_content_id` for a video frame. `format`/`width`/`height` are `None` when the
/// bytes couldn't be recognized/read as an image (the message is in `error`).
type ProbeRow = (
    Option<String>,
    Option<String>,
    Option<i32>,
    Option<i32>,
    Option<String>,
);

/// Probe one encoded image buffer: optional row-local content id + best-effort header metadata.
fn probe_one(bytes: &[u8], hash_content: bool) -> ProbeRow {
    let id = hash_content.then(|| crate::content_hash::sha256_hex(bytes));
    // `with_guessed_format` sniffs the magic bytes; `into_dimensions` reads ONLY the header (no full
    // pixel decode). The format is the sniffed encoding, independent of the filename extension.
    match ImageReader::new(Cursor::new(bytes)).with_guessed_format() {
        Ok(reader) => {
            let format = reader.format().map(|f| format!("{f:?}").to_lowercase());
            match reader.into_dimensions() {
                Ok((w, h)) => (id, format, Some(w as i32), Some(h as i32), None),
                Err(e) => (id, format, None, None, Some(format!("probe: {e}"))),
            }
        }
        Err(e) => (id, None, None, None, Some(format!("probe: {e}"))),
    }
}

/// Header-only probe shared by native sources that already own encoded image bytes. Unlike the
/// Python-facing batch helper this does not hash or copy the payload; callers keep the original
/// buffer and receive only its lightweight visual metadata and row-local diagnostic.
pub(crate) fn probe_encoded_image(
    bytes: &[u8],
) -> (Option<String>, Option<i32>, Option<i32>, Option<String>) {
    let (_, format, width, height, error) = probe_one(bytes, false);
    (format, width, height, error)
}

/// Probe a batch of encoded image buffers, GIL-free over rayon. Returns the per-frame columns
/// `(optional_content_hash, format, width, height, error)` in input order; the Python image
/// producer assembles them + the carried bytes into an
/// `IMAGE_SCHEMA` RecordBatch. See `docs/design/` (multimodal read).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn probe_images(
    py: Python<'_>,
    data: Vec<PyBackedBytes>,
    hash_content: bool,
) -> PyResult<(
    Vec<Option<String>>,
    Vec<Option<String>>,
    Vec<Option<i32>>,
    Vec<Option<i32>>,
    Vec<Option<String>>,
)> {
    // Borrow plain `&[u8]` slices out of the Python buffers (no copy). `data` outlives this call, so
    // the slices stay valid while the GIL is released; `&[u8]` carries no GIL affinity, so rayon can
    // run over them off-GIL. The encoded bytes themselves are carried into Arrow on the Python side.
    let slices: Vec<&[u8]> = data.iter().map(|b| b.as_ref()).collect();
    let rows: Vec<ProbeRow> = py.detach(|| {
        slices
            .par_iter()
            .map(|&b| probe_one(b, hash_content))
            .collect()
    });

    let n = rows.len();
    let mut ids = Vec::with_capacity(n);
    let mut formats = Vec::with_capacity(n);
    let mut widths = Vec::with_capacity(n);
    let mut heights = Vec::with_capacity(n);
    let mut errors = Vec::with_capacity(n);
    for (id, format, width, height, error) in rows {
        ids.push(id);
        formats.push(format);
        widths.push(width);
        heights.push(height);
        errors.push(error);
    }
    Ok((ids, formats, widths, heights, errors))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal 1×1 PNG (valid header) — enough for `into_dimensions` to report 1×1.
    const PNG_1X1: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];

    #[test]
    fn probes_png_header() {
        let (id, format, w, h, err) = probe_one(PNG_1X1, true);
        assert_eq!(
            id.as_deref().map(str::len),
            Some(64),
            "sha256 hex is 64 chars"
        );
        assert_eq!(format.as_deref(), Some("png"));
        assert_eq!(w, Some(1));
        assert_eq!(h, Some(1));
        assert!(err.is_none());
    }

    #[test]
    fn non_image_bytes_carry_error_not_panic() {
        let (id, format, w, h, err) = probe_one(b"not an image", false);
        assert!(id.is_none(), "unrequested content id is not computed");
        assert!(format.is_none());
        assert!(w.is_none() && h.is_none());
        assert!(
            err.is_some(),
            "the failure message is surfaced, not a panic"
        );
    }

    #[test]
    fn id_matches_python_hashlib_hex() {
        // sha256(b"") — the well-known empty digest; proves hex formatting matches hashlib.
        let (id, ..) = probe_one(b"", true);
        assert_eq!(
            id.as_deref(),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
    }
}
