//! Decide when an invisible OCR overlay can be replaced by fresh recognition.
//!
//! The script guard must retain overlays outside the recognizer's coverage rather than
//! replace readable text with Latin transliteration. Vote over letters only, using
//! Python-compatible general-category L* (not Rust's broader is_alphabetic).
//!
//! Latin coverage includes code points below U+0370 plus U+1E00–U+1EFF. The second range
//! is required for precomposed Vietnamese diacritics. Invisible overlays are identified
//! by rendering mode 3 or a glyphless font when the rendering mode is unavailable.

use pyo3::prelude::*;

use crate::pdf::layout::python_text::py_is_alpha;
use crate::pdf::parse::parse_types::TextToken;

/// pdfium's text render mode for invisible text — the canonical OCR-overlay signal.
const TRM_INVISIBLE: i64 = 3;

/// Font-name markers used ONLY when pdfium could not recover the owning text object's TRM.
/// Tesseract / OCRmyPDF / pdfsandwich consistently use `GlyphLessFont`; older engines vary, and
/// these substrings cover the observed cases.
const GLYPHLESS_FONT_MARKERS: [&str; 2] = ["glyphless", "tesseractocr"];

const NON_LATIN_SCRIPT_START: u32 = 0x0370;
const LATIN_EXTENDED_ADDITIONAL: std::ops::Range<u32> = 0x1E00..0x1F00;

fn is_glyphless_font(font_name: Option<&str>) -> bool {
    match font_name {
        None => false,
        Some(name) => {
            let lower = name.to_lowercase();
            GLYPHLESS_FONT_MARKERS.iter().any(|m| lower.contains(m))
        }
    }
}

fn is_latin_letter(ch: char) -> bool {
    let cp = ch as u32;
    cp < NON_LATIN_SCRIPT_START || LATIN_EXTENDED_ADDITIONAL.contains(&cp)
}

/// Whether EVERY char looks like part of a scan-page OCR overlay rather than typed PDF content.
///
/// Batched because that is how it is used — the caller's question is about the whole page, and an
/// empty page is not an overlay.
#[pyfunction]
pub(crate) fn all_chars_look_like_overlay(chars: Vec<(Option<i64>, Option<String>)>) -> bool {
    if chars.is_empty() {
        return false;
    }
    chars.into_iter().all(|(trm, font_name)| {
        // TRM is canonical; the glyphless-font name is the fallback for chars whose TRM pdfium
        // could not determine.
        trm == Some(TRM_INVISIBLE) || (trm.is_none() && is_glyphless_font(font_name.as_deref()))
    })
}

/// Whether an all-invisible-overlay page's text is in a script the recognizer can read.
///
/// Letters-only majority vote. An overlay with no letters at all (digits / punctuation) counts as
/// readable — there is nothing for the script check to object to.
#[pyfunction]
pub(crate) fn overlay_is_ocr_readable(texts: Vec<String>) -> bool {
    let (mut latin, mut non_latin) = (0usize, 0usize);
    for text in &texts {
        for ch in text.chars() {
            if !py_is_alpha(ch) {
                continue; // digits and punctuation don't vote
            }
            if is_latin_letter(ch) {
                latin += 1;
            } else {
                non_latin += 1;
            }
        }
    }
    if latin + non_latin == 0 {
        return true;
    }
    latin >= non_latin
}

/// For each region, whether at least one character centroid falls inside,
/// allowing 1 px of slack.
///
/// The tolerance must match native assembly's partition rule: a character at
/// `cx = right + 0.5` belongs to the region and must prevent redundant OCR.
/// Centroids are collected once per page and the region scan releases the GIL.
#[pyfunction]
pub(crate) fn regions_with_text_coverage(
    py: Python<'_>,
    regions: Vec<(f64, f64, f64, f64)>,
    chars: Vec<Bound<'_, PyAny>>,
) -> PyResult<Vec<bool>> {
    let centroids: Vec<(f64, f64)> = chars
        .iter()
        .map(|c| {
            let (l, t, r, b) = c.cast::<TextToken>()?.get().bbox;
            Ok(((l + r) / 2.0, (t + b) / 2.0))
        })
        .collect::<PyResult<_>>()?;
    Ok(py.detach(move || {
        regions
            .into_iter()
            .map(|(rl, rt, rr, rb)| {
                centroids.iter().any(|&(cx, cy)| {
                    rl - 1.0 <= cx && cx <= rr + 1.0 && rt - 1.0 <= cy && cy <= rb + 1.0
                })
            })
            .collect()
    }))
}
