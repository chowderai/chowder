//! Ranked font weight and italic style from PDFium's per-char font signals.
//!
//! PDFium reports `FPDFText_GetFontWeight` from the font descriptor's declared `/FontWeight`
//! (PDFium 153, pypdfium2 5.13.0; older builds estimated it from `/StemV`). Many producers declare
//! only the coarse values 400 and 700, so a Book face and a Medium face of the same family both
//! report 400 and the weight contrast that marks subheadings disappears. The base font name usually
//! still carries the face's weight class (`FuturaBT-Medium`, `Calibri-Bold`,
//! `SourceSansPro-SemiboldIt`), so the ranked weight starts from the reported weight and refines the
//! coarse values with the name's style keyword:
//!
//! - an unknown or absent style keyword keeps the reported weight;
//! - a reported 400 (normal) takes the name's class, so Light < Book < Medium < Semibold < Bold;
//! - a reported 700 (bold) takes the name's class when that class is itself bold-ish (600 or more),
//!   so Semibold < Bold < Heavy < Black;
//! - any other reported weight is specific and is kept.
//!
//! Italic is a style, not a weight: [`is_italic_name`] reports it separately so callers can keep a
//! change of slant from reading as a change of weight.

/// Name fragments the pre-ranking fallback treated as bold when a char reports no weight.
const BOLD_NAME_FRAGMENTS: [&str; 5] = ["bold", "black", "heavy", "extrabold", "ultrabold"];

/// Style keywords and their CSS/OpenType weight classes, longest first so that `semibold` wins
/// over `bold` and `extralight` over `light`.
const STYLE_CLASSES: [(&str, i64); 21] = [
    ("extralight", 200),
    ("ultralight", 200),
    ("extrablack", 950),
    ("ultrablack", 950),
    ("extrabold", 800),
    ("ultrabold", 800),
    ("semilight", 350),
    ("demilight", 350),
    ("semibold", 600),
    ("demibold", 600),
    ("hairline", 100),
    ("regular", 400),
    ("medium", 500),
    ("normal", 400),
    ("black", 900),
    ("heavy", 800),
    ("light", 300),
    ("roman", 400),
    ("thin", 100),
    ("book", 400),
    ("bold", 700),
];

/// `demi` alone (`Futura-Demi`, `AvenirNext-DemiBold` is caught by `demibold`) is a semibold face.
const DEMI_CLASS: i64 = 600;

/// The font name without a subset tag: `ABCDEF+FuturaBT-Medium` → `FuturaBT-Medium`.
pub(crate) fn base_font_name(name: &str) -> &str {
    match name.split_once('+') {
        Some((tag, rest)) if tag.len() == 6 && tag.bytes().all(|b| b.is_ascii_uppercase()) => rest,
        _ => name,
    }
}

/// The style segments of a base font name, rightmost first: the parts after the family, split on
/// `-` and `,`, lowercased, with the PostScript vendor suffixes `MT` and `PS` removed. Empty when
/// the name has no separator, since a family name alone (`Bookman`, `BlackChancery`, `Lighthouse`)
/// carries no reliable style. Scanning every segment keeps the style of composite fonts whose
/// BaseFont appends a CMap (`Arial-BoldMT-Identity-H`, `STSong-Light-UniGB-UCS2-H`).
fn style_segments(name: &str) -> Vec<String> {
    let base = base_font_name(name);
    let mut segments: Vec<&str> = base.split(['-', ',']).skip(1).collect();
    segments.reverse();
    segments
        .into_iter()
        .map(|seg| {
            let mut seg = seg.to_ascii_lowercase();
            for suffix in ["mt", "ps"] {
                if seg.len() > suffix.len() && seg.ends_with(suffix) {
                    seg.truncate(seg.len() - suffix.len());
                }
            }
            seg
        })
        .filter(|seg| !seg.is_empty())
        .collect()
}

fn segment_class(seg: &str) -> Option<i64> {
    for (keyword, class) in STYLE_CLASSES {
        if seg.contains(keyword) {
            return Some(class);
        }
    }
    seg.contains("demi").then_some(DEMI_CLASS)
}

/// The weight class named by a font's style keyword (the rightmost style segment that names one),
/// or `None` when the name does not name one.
pub(crate) fn style_weight_class(name: &str) -> Option<i64> {
    style_segments(name)
        .iter()
        .find_map(|seg| segment_class(seg))
}

/// Whether the font name marks an italic or oblique face: `Italic`/`Oblique` anywhere in the base
/// name, or a style segment ending in the `It` abbreviation (`MinionPro-It`, `-BoldIt`).
pub(crate) fn is_italic_name(name: &str) -> bool {
    let lower = base_font_name(name).to_ascii_lowercase();
    if lower.contains("italic") || lower.contains("oblique") {
        return true;
    }
    style_segments(name).iter().any(|seg| seg.ends_with("it"))
}

/// The ranked weight of one char: the reported weight refined by the name's style keyword (see
/// the module docs). With no reported weight, the name's class, else the bold-fragment fallback
/// (700 or 400); `None` only when there is neither a weight nor a (non-empty) name.
pub(crate) fn ranked_weight(reported: Option<i64>, font_name: Option<&str>) -> Option<i64> {
    // PDFium reports an unnamed font as "", which carries no signal.
    let font_name = font_name.filter(|n| !n.is_empty());
    let class = font_name.and_then(style_weight_class);
    if let Some(w) = reported.filter(|&w| w > 0) {
        return Some(match class {
            Some(c) if w == 400 => c,
            Some(c) if w == 700 && c >= 600 => c,
            _ => w,
        });
    }
    let name = font_name?;
    if let Some(c) = class {
        return Some(c);
    }
    let lower = name.to_ascii_lowercase();
    Some(if BOLD_NAME_FRAGMENTS.iter().any(|f| lower.contains(f)) {
        700
    } else {
        400
    })
}

/// Whether most of a line's named tokens are italic. Tokens without a font name do not vote.
pub(crate) fn mostly_italic<'a>(names: impl IntoIterator<Item = Option<&'a str>>) -> bool {
    let (mut italic, mut total) = (0usize, 0usize);
    for name in names.into_iter().flatten() {
        if name.is_empty() {
            continue;
        }
        total += 1;
        if is_italic_name(name) {
            italic += 1;
        }
    }
    total > 0 && 2 * italic > total
}

/// The weight class from which a face counts as bold (CSS/OpenType Semibold). Used only to compare
/// two lines with each other in [`weight_step_breaks`]; heading scoring compares weights with the
/// page's own modal weight, never with an absolute scale.
const BOLD_CLASS_MIN: i64 = 600;

/// One line's weight signals for a paragraph-break decision.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LineWeight {
    /// The line's dominant (modal) ranked weight.
    pub(crate) dominant: i64,
    /// The ranked weight at the join with the other line: the modal weight of the outermost
    /// full-size alphanumeric chars at the earlier line's right edge, or the later line's left.
    pub(crate) edge: Option<i64>,
    /// Whether the line is mostly italic.
    pub(crate) italic: bool,
}

/// Whether a weight change between two consecutive lines breaks the paragraph.
///
/// - The dominant weights must differ by at least `min_step`.
/// - So must the weights at the join, when both are known. A run-in lead (`❖ Research and
///   Innovation: promotion` / `of research …`) changes the first line's dominant weight but the
///   sentence continues in the body weight across the join, so it does not break.
/// - Italic is a style, not a weight. When the heavier line is mostly italic and both lines are in
///   the regular class (below Semibold), the step is emphasis, not structure: an emphasised
///   sentence set in a heavier italic (`FuturaBT-MediumItalic` inside `FuturaBT-Book` text) stays
///   in its paragraph. A heavier upright line is structure and still breaks, even above italic
///   body text, as does a bold-italic heading. An italic regular-class subheading over body text
///   is indistinguishable from emphasis by weight and does not break on weight alone.
pub(crate) fn weight_step_breaks(prev: LineWeight, curr: LineWeight, min_step: i64) -> bool {
    if (prev.dominant - curr.dominant).abs() < min_step {
        return false;
    }
    if let (Some(t), Some(h)) = (prev.edge, curr.edge) {
        if (t - h).abs() < min_step {
            return false;
        }
    }
    let regular = |w: i64| w < BOLD_CLASS_MIN;
    let heavier_is_italic = if prev.dominant > curr.dominant {
        prev.italic
    } else {
        curr.italic
    };
    !(heavier_is_italic && regular(prev.dominant) && regular(curr.dominant))
}

/// One alphanumeric char for [`edge_weights`]: left and right x, height, ranked weight.
pub(crate) type EdgeChar = (f64, f64, f64, Option<i64>);

/// How many outermost chars decide an edge's weight.
const EDGE_CHARS: usize = 4;
/// Chars shorter than this fraction of the line's median char height (superscripts, footnote
/// markers) do not decide an edge.
const EDGE_MIN_HEIGHT_RATIO: f64 = 0.7;

/// The weight at a horizontal line's left and right edges: the modal ranked weight of its
/// [`EDGE_CHARS`] leftmost and rightmost full-size alphanumeric chars, ties going to the outermost
/// char. Chosen by position, since a line's chars follow the content stream.
pub(crate) fn edge_weights(chars: &[EdgeChar]) -> (Option<i64>, Option<i64>) {
    let mut heights: Vec<f64> = chars.iter().map(|c| c.2).filter(|h| *h > 0.0).collect();
    if heights.is_empty() {
        return (None, None);
    }
    heights.sort_by(f64::total_cmp);
    let min_h = heights[heights.len() / 2] * EDGE_MIN_HEIGHT_RATIO;
    let mut full: Vec<&EdgeChar> = chars.iter().filter(|c| c.2 >= min_h).collect();
    let modal = |side: &[&EdgeChar]| -> Option<i64> {
        let mut best: Option<(Option<i64>, usize)> = None;
        for c in side {
            let n = side.iter().filter(|o| o.3 == c.3).count();
            if best.is_none_or(|(_, bn)| n > bn) {
                best = Some((c.3, n));
            }
        }
        best.and_then(|(w, _)| w)
    };
    full.sort_by(|a, b| a.0.total_cmp(&b.0));
    let head = modal(&full[..full.len().min(EDGE_CHARS)]);
    full.sort_by(|a, b| b.1.total_cmp(&a.1));
    let tail = modal(&full[..full.len().min(EDGE_CHARS)]);
    (head, tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_subset_tags_only() {
        assert_eq!(base_font_name("BCDGEE+Calibri"), "Calibri");
        assert_eq!(
            base_font_name("FDFJEG+Wingdings-Regular"),
            "Wingdings-Regular"
        );
        assert_eq!(base_font_name("Abc+Def"), "Abc+Def");
        assert_eq!(base_font_name("Calibri"), "Calibri");
    }

    #[test]
    fn style_classes_from_names() {
        let cases = [
            ("FuturaBT-Book", Some(400)),
            ("FuturaBT-BookItalic", Some(400)),
            ("FuturaBT-Medium", Some(500)),
            ("FuturaBT-MediumItalic", Some(500)),
            ("FuturaBT-Bold", Some(700)),
            ("FuturaBT-BoldItalic", Some(700)),
            ("FuturaBT-Light", Some(300)),
            ("Futura-Heavy", Some(800)),
            ("Calibri-Bold", Some(700)),
            ("Arial,BoldItalic", Some(700)),
            ("Arial-BoldMT", Some(700)),
            ("TimesNewRomanPS-BoldItalicMT", Some(700)),
            ("Times-Roman", Some(400)),
            ("MyriadPro-Semibold", Some(600)),
            ("SourceSansPro-SemiboldIt", Some(600)),
            ("AvenirNext-DemiBold", Some(600)),
            ("Futura-Demi", Some(600)),
            ("NotoSans-ExtraBold", Some(800)),
            ("NotoSans-ExtraLight", Some(200)),
            ("Inter-Thin", Some(100)),
            ("Inter-Black", Some(900)),
            ("ABCDEF+Lato-Medium", Some(500)),
            // No separator: the family name alone carries no reliable style.
            ("Calibri", None),
            ("Bookman", None),
            ("BlackChancery", None),
            ("ArialMT", None),
            // A separator with no known keyword.
            ("MinionPro-It", None),
            ("Helvetica-Condensed", None),
            // Composite (Type0) fonts append the CMap to the BaseFont.
            ("ABCDEF+Arial-BoldMT-Identity-H", Some(700)),
            ("STSong-Light-UniGB-UCS2-H", Some(300)),
            ("KozMinPro-Regular-Acro-UniJIS-UCS2-H", Some(400)),
            ("Calibri-Identity-H", None),
        ];
        for (name, want) in cases {
            assert_eq!(style_weight_class(name), want, "{name}");
        }
    }

    #[test]
    fn italic_is_detected_from_names() {
        for name in [
            "FuturaBT-BookItalic",
            "FuturaBT-MediumItalic",
            "Helvetica-BoldOblique",
            "MinionPro-It",
            "SourceSansPro-SemiboldIt",
            "TimesNewRomanPS-ItalicMT",
            "ABCDEF+Georgia-Italic",
            "ABCDEF+Arial-ItalicMT-Identity-H",
            "Arial-BoldIt-Identity-H",
        ] {
            assert!(is_italic_name(name), "{name}");
        }
        for name in [
            "FuturaBT-Book",
            "FuturaBT-Medium",
            "Calibri-Bold",
            "Arial,Bold",
            "Futura-Heavy",
            "Calibri",
            "Wingdings-Regular",
            "Arial-BoldMT-Identity-H",
            "DS-Digital",
            "Capital-Regular",
        ] {
            assert!(!is_italic_name(name), "{name}");
        }
    }

    #[test]
    fn coarse_declared_weights_are_refined_by_name() {
        // PDFium 153 reports the declared /FontWeight: Book and Medium both 400.
        assert_eq!(ranked_weight(Some(400), Some("FuturaBT-Book")), Some(400));
        assert_eq!(ranked_weight(Some(400), Some("FuturaBT-Medium")), Some(500));
        assert_eq!(ranked_weight(Some(400), Some("FuturaBT-Light")), Some(300));
        assert_eq!(ranked_weight(Some(400), Some("Futura-Heavy")), Some(800));
        assert_eq!(ranked_weight(Some(700), Some("FuturaBT-Bold")), Some(700));
        assert_eq!(ranked_weight(Some(700), Some("Inter-Black")), Some(900));
        assert_eq!(
            ranked_weight(Some(700), Some("MyriadPro-Semibold")),
            Some(600)
        );
    }

    #[test]
    fn unknown_names_and_specific_weights_keep_the_reported_weight() {
        assert_eq!(ranked_weight(Some(400), Some("Calibri")), Some(400));
        assert_eq!(ranked_weight(Some(700), Some("Calibri")), Some(700));
        assert_eq!(ranked_weight(Some(400), Some("MinionPro-It")), Some(400));
        // A specific (non-coarse) weight is trusted over the name.
        assert_eq!(ranked_weight(Some(530), Some("FuturaBT-Medium")), Some(530));
        assert_eq!(ranked_weight(Some(500), Some("FuturaBT-Bold")), Some(500));
        // A bold declaration is not lowered by a light-looking name.
        assert_eq!(ranked_weight(Some(700), Some("Foo-Light")), Some(700));
    }

    #[test]
    fn missing_weight_falls_back_to_the_name() {
        assert_eq!(ranked_weight(None, Some("FuturaBT-Medium")), Some(500));
        assert_eq!(ranked_weight(None, Some("ArialBold")), Some(700));
        assert_eq!(ranked_weight(Some(0), Some("Wingdings")), Some(400));
        assert_eq!(ranked_weight(Some(-1), Some("Calibri-Bold")), Some(700));
        assert_eq!(ranked_weight(None, None), None);
        assert_eq!(ranked_weight(None, Some("")), None);
        assert_eq!(ranked_weight(Some(400), Some("")), Some(400));
    }

    /// The World Bank report's descriptors (tests/data/World-Bank-000ce165-…): every Futura face
    /// declares /FontWeight 400 except Bold/BoldItalic (700). Ranked, the faces keep the order their
    /// stems show (Light 62 < Book 78 < Medium 106 < Heavy 140 < Bold 174 by /StemV), with the
    /// italic of a face ranked with its upright.
    #[test]
    fn world_bank_font_set_regains_its_weight_order() {
        let declared = [
            ("FuturaBT-Light", 400),
            ("FuturaBT-Book", 400),
            ("FuturaBT-BookItalic", 400),
            ("FuturaBT-Medium", 400),
            ("FuturaBT-MediumItalic", 400),
            ("FuturaBT-Bold", 700),
            ("FuturaBT-BoldItalic", 700),
        ];
        let ranked: Vec<i64> = declared
            .iter()
            .map(|(n, w)| ranked_weight(Some(*w), Some(n)).unwrap())
            .collect();
        assert_eq!(ranked, vec![300, 400, 400, 500, 500, 700, 700]);
        assert!(ranked_weight(Some(400), Some("Futura-Heavy")) > Some(500));
    }

    fn lw(dominant: i64, edge: i64, italic: bool) -> LineWeight {
        LineWeight {
            dominant,
            edge: Some(edge),
            italic,
        }
    }

    #[test]
    fn a_heavier_subheading_line_breaks_from_body() {
        // FuturaBT-Medium subheading (ranked 500) above FuturaBT-Book body (400).
        assert!(weight_step_breaks(
            lw(500, 500, false),
            lw(400, 400, false),
            100
        ));
        // A bold heading above regular body.
        assert!(weight_step_breaks(
            lw(700, 700, false),
            lw(400, 400, false),
            100
        ));
        // Same weights never break.
        assert!(!weight_step_breaks(
            lw(400, 400, false),
            lw(400, 400, false),
            100
        ));
    }

    #[test]
    fn a_run_in_lead_continuing_in_body_weight_does_not_break() {
        // "❖ Research and Innovation: promotion" is mostly Medium but ends in Book.
        assert!(!weight_step_breaks(
            lw(500, 400, false),
            lw(400, 400, false),
            100
        ));
        // Unknown edges fall back to the dominant weights.
        let unknown = LineWeight {
            dominant: 500,
            edge: None,
            italic: false,
        };
        assert!(weight_step_breaks(unknown, lw(400, 400, false), 100));
    }

    #[test]
    fn italic_emphasis_does_not_break_but_bold_italic_headings_do() {
        // A sentence in FuturaBT-MediumItalic (500) starting mid-line in Book (400) text.
        assert!(!weight_step_breaks(
            lw(400, 400, false),
            lw(500, 500, true),
            100
        ));
        assert!(!weight_step_breaks(
            lw(500, 500, true),
            lw(400, 400, false),
            100
        ));
        // An upright Medium heading above italic Book body is structure, not emphasis.
        assert!(weight_step_breaks(
            lw(500, 500, false),
            lw(400, 400, true),
            100
        ));
        // A TimesNewRomanPS-BoldItalicMT heading (PDFium 1244) above regular body (550).
        assert!(weight_step_breaks(
            lw(1244, 1244, true),
            lw(550, 550, false),
            100
        ));
        // A TimesNewRomanPS-BoldMT heading (788) above a bold-italic subheading (1244).
        assert!(weight_step_breaks(
            lw(788, 788, false),
            lw(1244, 1244, true),
            100
        ));
    }

    #[test]
    fn edges_ignore_superscripts_and_single_chars() {
        // "Introduction¹": a bold heading whose footnote marker is set small in the regular face.
        let mut heading: Vec<EdgeChar> = (0..12)
            .map(|i| (i as f64 * 6.0, i as f64 * 6.0 + 5.0, 10.0, Some(700)))
            .collect();
        heading.push((73.0, 76.0, 5.0, Some(400)));
        assert_eq!(edge_weights(&heading), (Some(700), Some(700)));
        // One regular char at the edge of a bold run does not decide the edge.
        let mut run: Vec<EdgeChar> = (0..6)
            .map(|i| (i as f64 * 6.0, i as f64 * 6.0 + 5.0, 10.0, Some(700)))
            .collect();
        run.push((40.0, 45.0, 10.0, Some(400)));
        assert_eq!(edge_weights(&run).1, Some(700));
        // Content-stream order does not matter.
        let mut reversed = run.clone();
        reversed.reverse();
        assert_eq!(edge_weights(&reversed), edge_weights(&run));
        assert_eq!(edge_weights(&[]), (None, None));
    }

    #[test]
    fn mostly_italic_counts_named_tokens() {
        assert!(mostly_italic([
            Some("A-Italic"),
            Some("A-Italic"),
            Some("A-Book")
        ]));
        assert!(!mostly_italic([Some("A-Italic"), Some("A-Book")]));
        assert!(!mostly_italic([None, None]));
        assert!(mostly_italic([Some("A-Italic"), None, Some("")]));
    }
}
