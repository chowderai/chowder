//! Extract and normalize table-cell text through the shared native PageTextSession.
//!
//! Read session and PageCoords once per table to convert pixel bounds to PDF points.

use pyo3::prelude::*;

use crate::pdf::layout::ocr_spans::px_to_pt;
use crate::pdf::layout::python_text::py_strip;
use crate::pdf::models::pdfium_render::{pdfium_sanitize_text, PageTextSession};
use crate::pdf::parse::parse_types::TextToken;

type Bbox = (f64, f64, f64, f64);

/// The pixel-to-point mapping of one page, as `chowder.pdf.coords.PageCoords` exposes it.
#[derive(Clone, Copy)]
pub(crate) struct PxToPt {
    scale: f64,
    crop_l: f64,
    crop_b: f64,
    crop_w_pt: f64,
    crop_h_pt: f64,
    rotation: i64,
}

impl PxToPt {
    pub(crate) fn from_coords(coords: &Bound<'_, PyAny>) -> PyResult<Self> {
        let cropbox: Bbox = coords.getattr("cropbox")?.extract()?;
        Ok(PxToPt {
            scale: coords.getattr("scale")?.extract()?,
            crop_l: cropbox.0,
            crop_b: cropbox.1,
            crop_w_pt: coords.getattr("crop_w_pt")?.extract()?,
            crop_h_pt: coords.getattr("crop_h_pt")?.extract()?,
            rotation: coords.getattr("rotation")?.extract()?,
        })
    }

    pub(crate) fn convert(&self, bbox_px: Bbox) -> Bbox {
        px_to_pt(
            bbox_px,
            self.scale,
            self.crop_l,
            self.crop_b,
            self.crop_w_pt,
            self.crop_h_pt,
            self.rotation,
        )
    }
}

/// One page's text session and coordinate mapping, read from a `PageTextCtx`.
pub(crate) struct PageText<'py> {
    session: Bound<'py, PageTextSession>,
    coords: PxToPt,
}

impl<'py> PageText<'py> {
    pub(crate) fn from_ctx(ctx: &Bound<'py, PyAny>) -> PyResult<Self> {
        Ok(PageText {
            session: ctx.getattr("session")?.cast_into::<PageTextSession>()?,
            coords: PxToPt::from_coords(&ctx.getattr("coords")?)?,
        })
    }

    pub(crate) fn coords(&self) -> PxToPt {
        self.coords
    }

    /// `extract_region_texts`: the text inside each pixel bbox, control/noncharacters stripped,
    /// whitespace-trimmed, and symbol-font glyphs remapped where `chars` is given and non-empty.
    pub(crate) fn region_texts(
        &self,
        py: Python<'py>,
        regions: &[(Bbox, Option<&[Py<TextToken>]>)],
    ) -> PyResult<Vec<String>> {
        if regions.is_empty() {
            return Ok(Vec::new());
        }
        let rects: Vec<Bbox> = regions
            .iter()
            .map(|(bbox, _)| self.coords.convert(*bbox))
            .collect();
        let raw = self.session.borrow().region_texts_of(py, &rects)?;
        let mut out = Vec::with_capacity(raw.len());
        for (text, (_, chars)) in raw.into_iter().zip(regions) {
            let mut text = py_strip(&pdfium_sanitize_text(text)).to_string();
            if let Some(chars) = chars {
                if !chars.is_empty() {
                    text = remap_symbol_font_text(py, text, chars);
                }
            }
            out.push(text);
        }
        Ok(out)
    }
}

/// Wingdings glyphs that mean a checkbox: the codepoint pdfium reports and the Unicode it stands for.
const WINGDINGS_REMAP: [(&str, &str); 2] = [("\u{a8}", "\u{2610}"), ("x", "\u{2612}")];

fn dingbat_family(font_name: Option<&str>) -> Option<&'static str> {
    let name = font_name?;
    if name.is_empty() {
        return None;
    }
    let name = name
        .rsplit_once('+')
        .map_or(name, |(_, tail)| tail)
        .to_lowercase();
    if name.contains("wingdings") {
        Some("wingdings")
    } else {
        None
    }
}

/// `chowder.pdf.text.remap_symbol_font_text`: replace symbol-font glyph codepoints with the
/// Unicode they stand for, unless the same codepoint also occurs as a real text-font glyph.
fn remap_symbol_font_text(py: Python<'_>, mut text: String, chars: &[Py<TextToken>]) -> String {
    if text.is_empty() || chars.is_empty() {
        return text;
    }
    // Insertion-ordered `setdefault` map, as the Python dict was.
    let mut remappable: Vec<(&str, &str)> = Vec::new();
    let mut text_font_chars = std::collections::HashSet::new();
    for tok in chars {
        let t = tok.bind(py).get();
        let c = t.text.as_str();
        if c.is_empty() {
            continue;
        }
        let family = dingbat_family(t.font_name.as_deref());
        if let Some(_family) = family {
            if let Some(&(from, to)) = WINGDINGS_REMAP.iter().find(|(from, _)| *from == c) {
                if !remappable.iter().any(|(f, _)| *f == from) {
                    remappable.push((from, to));
                }
            }
        } else {
            text_font_chars.insert(c.to_string());
        }
    }
    remappable.retain(|(from, _)| !text_font_chars.contains(*from));
    for (from, to) in remappable {
        text = text.replace(from, to);
    }
    text
}

/// The same font-gated remapping used by table and block region queries.
#[pyfunction]
#[pyo3(name = "remap_symbol_font_text")]
pub(crate) fn remap_symbol_font_text_py(
    py: Python<'_>,
    text: String,
    chars: Vec<Py<TextToken>>,
) -> String {
    remap_symbol_font_text(py, text, &chars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_controls_and_noncharacters_but_keeps_line_breaks() {
        let s = "a\u{0}b\tc\nd\u{7f}e\u{fdd0}f\u{ffff}g\u{1fffe}h\u{85}";
        assert_eq!(pdfium_sanitize_text(s.to_string()), "ab\tc\ndefgh");
    }

    #[test]
    fn subset_tag_is_dropped_before_the_family_match() {
        assert_eq!(
            dingbat_family(Some("FAAAAA+Wingdings-Regular")),
            Some("wingdings")
        );
        assert_eq!(dingbat_family(Some("Helvetica")), None);
        assert_eq!(dingbat_family(None), None);
    }
}
