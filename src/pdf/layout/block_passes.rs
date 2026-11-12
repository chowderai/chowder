//! Ordered block-normalization passes over native ContentBlocks.
//!
//! Heading-text predicates live in heading_text. Preserve these demotion guards:
//! - Alphaless headings stay when adjacent to an alpha-bearing header (chapter numbers).
//! - Sentence lead-ins use a colon terminator; periods may end legitimate SEC headings.
//! - Only lowercase single-letter list markers trigger that rule; A. and 2.1 may be headings.
//! - Demote bare dates only when there is one; repeated dates may form a timeline,
//!   even though the benchmark has no such fixture.
//!
//! Demote to text, never list_item, so numbered lead-ins retain their literal markers.

use pyo3::prelude::*;

use crate::pdf::layout::heading_text::{
    is_bare_date, is_heading_like_line, is_lead_in_sentence, is_numbered_section_heading,
    is_overlong_heading, is_sentence_like,
};
use crate::pdf::layout::python_text::{py_is_alpha, py_is_space, py_strip, py_trim_start};
use crate::pdf::parse::parse_types::ContentBlock;

const SECTION_HEADER: &str = "section_header";
const TEXT: &str = "text";

/// Rebuild `block` as `kind`, preserving every other field — the native `dataclasses.replace`.
fn demoted(py: Python<'_>, block: &ContentBlock, kind: &str) -> PyResult<Py<ContentBlock>> {
    Py::new(
        py,
        ContentBlock {
            kind: kind.to_string(),
            text: block.text.clone(),
            bbox: block.bbox,
            bbox_px: block.bbox_px,
            source: block.source.clone(),
            confidence: block.confidence,
            table: block.table.as_ref().map(|t| t.clone_ref(py)),
            repeated_boilerplate: block.repeated_boilerplate,
        },
    )
}

/// Borrow each carrier as a `ContentBlock`. A non-block in the list is a programmer error, so this
/// propagates rather than skipping — a silently-dropped block would lose page content.
fn as_blocks<'py>(blocks: &'py [Bound<'py, PyAny>]) -> PyResult<Vec<&'py ContentBlock>> {
    blocks
        .iter()
        .map(|b| Ok(b.cast::<ContentBlock>()?.get()))
        .collect()
}

/// Walk `blocks`, demoting index `i` to `text` wherever `should_demote(i)` says so.
fn demote_where<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
    should_demote: impl Fn(&[&ContentBlock], usize) -> bool,
) -> PyResult<Vec<Py<PyAny>>> {
    let borrowed = as_blocks(&blocks)?;
    let mut out = Vec::with_capacity(blocks.len());
    for (i, carrier) in blocks.iter().enumerate() {
        if should_demote(&borrowed, i) {
            out.push(demoted(py, borrowed[i], TEXT)?.into_any());
        } else {
            out.push(carrier.clone().unbind());
        }
    }
    Ok(out)
}

/// Demote `section_header` blocks whose stripped text has NO alphabetic character and that are not
/// adjacent to an alpha-bearing header.
///
/// The adjacency guard is what separates a chapter number from a run of equation fragments: pairing
/// with a real title anchors `## 2`; nothing anchors `## = 0,` repeated three times.
#[pyfunction]
pub(crate) fn demote_alphaless_headings<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let has_alpha_heading = |all: &[&ContentBlock], idx: isize| -> bool {
        if idx < 0 || idx as usize >= all.len() {
            return false;
        }
        let b = all[idx as usize];
        b.kind == SECTION_HEADER && b.text.chars().any(py_is_alpha)
    };
    demote_where(py, blocks, |all, i| {
        let b = all[i];
        if b.kind != SECTION_HEADER {
            return false;
        }
        let text = py_strip(&b.text);
        if text.is_empty() || text.chars().any(py_is_alpha) {
            return false;
        }
        // The adjacency guard: a neighbouring alpha-bearing header anchors this as a chapter
        // number rather than a stray fragment.
        !has_alpha_heading(all, i as isize - 1) && !has_alpha_heading(all, i as isize + 1)
    })
}

/// Demote `section_header` blocks whose text reads like a paragraph sentence.
///
/// Either discriminator fires: an over-long line (a script-neutral word ceiling that catches RTL
/// and CJK paragraphs a Latin-terminator gate would miss), or a colon-terminated lead-in.
#[pyfunction]
pub(crate) fn demote_sentence_like_headings<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    demote_where(py, blocks, |all, i| {
        let b = all[i];
        b.kind == SECTION_HEADER && (is_overlong_heading(&b.text) || is_lead_in_sentence(&b.text))
    })
}

/// Demote lettered list-item lead-ins (`n. In-store Sorting...`) that were promoted to headings.
///
/// LOWERCASE single-letter markers only — `A.` and `2.1` are real numbered headings.
#[pyfunction]
pub(crate) fn demote_list_marker_lead_in_headings<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    demote_where(py, blocks, |all, i| {
        let b = all[i];
        b.kind == SECTION_HEADER && lowercase_list_lead_in(py_strip(&b.text))
    })
}

/// `^[a-z][.)]\s+\S` — a lowercase letter, a `.` or `)`, whitespace, then something.
fn lowercase_list_lead_in(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    if !matches!(chars.next(), Some('.') | Some(')')) {
        return false;
    }
    let rest: String = chars.collect();
    let trimmed = py_trim_start(&rest);
    rest.len() != trimmed.len() && !trimmed.is_empty()
}

/// Demote a LONE bare-date `section_header` (`June 2023`) — a cover-page subtitle over-promoted by
/// size rarity on a sparse title page.
///
/// Two or more bare dates are left alone: that is a timeline or changelog where each date IS a
/// section. The guard matters more than most because the bench holds no such document, so it cannot
/// catch this regression — bench-gating alone would not make this pass safe.
#[pyfunction]
pub(crate) fn demote_bare_date_headings<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let borrowed = as_blocks(&blocks)?;
    let date_idxs: Vec<usize> = borrowed
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == SECTION_HEADER && is_bare_date(&b.text))
        .map(|(i, _)| i)
        .collect();
    if date_idxs.len() >= 2 {
        // A sequence of dates is structural — return the input untouched.
        return Ok(blocks.into_iter().map(|b| b.unbind()).collect());
    }
    demote_where(py, blocks, |_all, i| date_idxs.contains(&i))
}

/// Demote a `section_header` that INTRODUCES a table (`## The following table sets forth ...`).
///
/// Two conditions, and the successor one is why this pass must run AFTER reading order: the block
/// that follows in READING order has to be the table. Before ordering, "next" is detection order,
/// which on a multi-column page is not adjacency at all.
#[pyfunction]
pub(crate) fn demote_table_lead_in_headings<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    demote_where(py, blocks, |all, i| {
        let b = all[i];
        b.kind == SECTION_HEADER
            && all.get(i + 1).is_some_and(|next| next.kind == "table")
            && is_sentence_like(py_strip(&b.text))
    })
}

/// Max words for the colon-caps field-label demotion. Form and RFC labels (`COMMENTS:`,
/// `AGENCY CUSTOMER ID:`) are short; a longer all-caps colon line is left alone so a genuine
/// multi-word heading (`THE GRAND JURY CHARGES:`) survives.
const COLON_CAPS_LABEL_MAX_WORDS: usize = 3;

/// Document-division keywords. A colon-terminated all-caps header containing one of these is a real
/// division (`ANNEXURE I:`, `SYNTHESIS CHAPTER:`), not a field label.
///
/// `TITLE` is deliberately absent: `TITLE:` is more often a form field, and genuine
/// `E. TITLE NOTICES:` divisions are already caught by the enumerator guard.
const DIVISION_KEYWORDS: [&str; 10] = [
    "ANNEX", "ANNEXURE", "APPENDIX", "ARTICLE", "CHAPTER", "EXHIBIT", "PART", "SCHEDULE",
    "SECTION", "VOLUME",
];

/// `\b(?:…)\b` over [`DIVISION_KEYWORDS`], plus BOOK — word-boundary matched so `PARTY` does not
/// count as `PART`.
fn has_division_keyword(core: &str) -> bool {
    core.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| w == "BOOK" || DIVISION_KEYWORDS.contains(&w))
}

/// `^\s*(?:\d+|[IVXLCDM]+|[A-Za-z])\s*[.:)]` — a leading enumerator.
///
/// Covers the `:`-suffixed roman/letter case (`I: PATIENT INFORMATION:`) that the
/// whitespace-after-prefix numbered-heading rule does not.
fn has_leading_enumerator(text: &str) -> bool {
    let s = py_trim_start(text);
    let mut chars = s.char_indices().peekable();
    let mut end = 0usize;
    if let Some(&(_, first)) = chars.peek() {
        if first.is_ascii_digit() {
            while let Some(&(i, c)) = chars.peek() {
                if c.is_ascii_digit() {
                    end = i + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
        } else if "IVXLCDM".contains(first) {
            while let Some(&(i, c)) = chars.peek() {
                if "IVXLCDM".contains(c) {
                    end = i + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
        } else if first.is_ascii_alphabetic() {
            end = first.len_utf8();
            chars.next();
        } else {
            return false;
        }
    } else {
        return false;
    }
    let rest = &s[end..];
    let rest = py_trim_start(rest);
    rest.starts_with(['.', ':', ')'])
}

/// Demote short all-caps colon-terminated field labels heron promoted (RFC `COMMENTS:`, form
/// `PROPERTY ADDRESS:`).
///
/// Three guards keep real headings: a leading enumerator, a numbered-section shape, or a
/// document-division keyword all exempt the line. Without them this pass eats `I: PATIENT
/// INFORMATION:` and `ANNEXURE I:`.
#[pyfunction]
pub(crate) fn demote_colon_terminated_caps_headings<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    demote_where(py, blocks, |all, i| {
        let b = all[i];
        if b.kind != SECTION_HEADER {
            return false;
        }
        let stripped = py_strip(&b.text);
        let Some(core) = stripped.strip_suffix(':') else {
            return false;
        };
        let core = py_strip(core);
        !core.is_empty()
            && core.chars().any(py_is_alpha)
            && !core.chars().any(|c| c.is_lowercase())
            && core.split_whitespace().count() <= COLON_CAPS_LABEL_MAX_WORDS
            && !has_leading_enumerator(stripped)
            && !is_numbered_section_heading(stripped)
            && !has_division_keyword(core)
    })
}

/// Drop orphan list-marker blocks — heron emits each bullet as its own block on two-column
/// "bullet | item text" layouts, which renders as a paragraph containing a single glyph.
///
/// Deliberately SUBTRACTIVE: the marker goes, the item text stays as a paragraph. The visual list
/// structure is not reconstructed, because promoting the following text to `list_item` means
/// deciding how many text blocks belong to each marker — fragile as soon as a non-text block
/// intervenes. Removing the visible noise is the smaller, safer win.
#[pyfunction]
pub(crate) fn drop_orphan_list_marker_blocks<'py>(
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let borrowed = as_blocks(&blocks)?;
    let mut out = Vec::with_capacity(blocks.len());
    for (i, carrier) in blocks.iter().enumerate() {
        let b = borrowed[i];
        let droppable = matches!(b.kind.as_str(), "text" | "list_item");
        if droppable && is_list_marker_only(&b.text) {
            continue;
        }
        out.push(carrier.clone().unbind());
    }
    Ok(out)
}

/// `^\s*[•●○▪▫◦·■□◾◽◆◇◈▶▸►➤\-–—\*]\s*$` — the same glyph set `markdown_export` strips from
/// list-item text, so a block that is ONLY a marker renders as nothing.
fn is_list_marker_only(text: &str) -> bool {
    const MARKERS: &str = "•●○▪▫◦·■□◾◽◆◇◈▶▸►➤-–—*";
    let core = py_strip(text);
    let mut chars = core.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => MARKERS.contains(c),
        _ => false,
    }
}

/// Demote a `code` block whose contents are prose, not code.
///
/// The canonical case is an RFC: typeset in monospace, so heron labels it CODE, but the content is
/// paragraphs of English. Four rules, in order, and the first three are all "keep as code" — the
/// pass is biased toward LEAVING code alone, because mislabelling real code as prose reflows it.
///
/// - Empty → keep.
/// - Any strong syntax marker (`;`/`{`/`}`, ` = `, or `word(`) → keep. Prose almost never has
///   those; `(see Figure 3)` has whitespace before the paren, which is why the function-call test
///   requires a word character immediately before it.
/// - ASCII-art dominance (more `|+-*` than alpha-bearing words) → keep. That is a diagram.
/// - Fewer than 5 alpha words → keep. Too short to judge.
#[pyfunction]
pub(crate) fn demote_code_blocks_with_prose_content<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    demote_where(py, blocks, |all, i| {
        let b = all[i];
        if b.kind != "code" {
            return false;
        }
        let text = py_strip(&b.text);
        if text.is_empty() {
            return false;
        }
        if has_code_syntax(text) {
            return false;
        }
        let art_chars = text.chars().filter(|c| "|+-*".contains(*c)).count();
        let alpha_words = text
            .split_whitespace()
            .filter(|w| w.chars().any(py_is_alpha))
            .count();
        if art_chars > alpha_words {
            return false;
        }
        alpha_words >= 5
    })
}

/// `[;{}]`, `\s=\s`, or `\w\(` — the three strong code markers.
fn has_code_syntax(text: &str) -> bool {
    if text.contains([';', '{', '}']) {
        return true;
    }
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '='
            && i > 0
            && i + 1 < chars.len()
            && py_is_space(chars[i - 1])
            && py_is_space(chars[i + 1])
        {
            return true;
        }
        if c == '(' && i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_') {
            return true;
        }
    }
    false
}

/// Split a `section_header` that holds several heading LINES into one header per line.
///
/// Only when EVERY line looks like a heading on its own. That "all" is the guard: a wrapped title
/// (`Groundbreaking Algorithmic` / `Advancements`) has continuation lines that are not
/// heading-shaped, so it stays whole rather than being shattered into fragments.
///
/// Each split keeps the parent's bbox. Per-line bboxes would need line detection re-run here, and
/// downstream consumers are fine seeing siblings share a region.
#[pyfunction]
pub(crate) fn split_multi_heading_blocks<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let borrowed = as_blocks(&blocks)?;
    let mut out: Vec<Py<PyAny>> = Vec::with_capacity(blocks.len());
    for (i, carrier) in blocks.iter().enumerate() {
        let b = borrowed[i];
        if b.kind != SECTION_HEADER {
            out.push(carrier.clone().unbind());
            continue;
        }
        let lines: Vec<&str> = split_block_lines(&b.text);
        if lines.len() < 2 || !lines.iter().all(|ln| is_heading_like_line(ln)) {
            out.push(carrier.clone().unbind());
            continue;
        }
        for ln in lines {
            out.push(retexted(py, b, ln)?.into_any());
        }
    }
    Ok(out)
}

/// `\s*[\r\n]+\s*` split, dropping empties — the soft-break run pdfium emits between the visual
/// lines of a multi-line text region.
fn split_block_lines(text: &str) -> Vec<&str> {
    text.split(['\r', '\n'])
        .map(py_strip)
        .filter(|s| !s.is_empty())
        .collect()
}

/// Rebuild `block` with new `text`, preserving every other field.
fn retexted(py: Python<'_>, block: &ContentBlock, text: &str) -> PyResult<Py<ContentBlock>> {
    Py::new(
        py,
        ContentBlock {
            kind: block.kind.clone(),
            text: text.to_string(),
            bbox: block.bbox,
            bbox_px: block.bbox_px,
            source: block.source.clone(),
            confidence: block.confidence,
            table: block.table.as_ref().map(|t| t.clone_ref(py)),
            repeated_boilerplate: block.repeated_boilerplate,
        },
    )
}

/// Blocks in a page band — the header/footer strip these two passes operate on.
fn is_page_band(kind: &str) -> bool {
    matches!(kind, "page_header" | "page_footer")
}

/// Split a multi-line page-header/footer block into one block per line, slicing the bbox.
///
/// The two coordinate systems run OPPOSITE ways and both are sliced here, which is the only real
/// trap in this pass: `bbox` is pdfium points with origin BOTTOM-left, so the visually-top line
/// takes the LARGER y; `bbox_px` is image pixels with origin TOP-left, so the visually-top line
/// takes the SMALLER y. Slicing both the same direction silently inverts one of them, and the
/// blocks still look plausible.
///
/// The slice is uniform, which assumes constant leading — true for the cell-stack pattern this
/// targets.
#[pyfunction]
pub(crate) fn split_multi_line_page_band_blocks<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let borrowed = as_blocks(&blocks)?;
    let mut out: Vec<Py<PyAny>> = Vec::with_capacity(blocks.len());
    for (i, carrier) in blocks.iter().enumerate() {
        let b = borrowed[i];
        if !is_page_band(&b.kind) {
            out.push(carrier.clone().unbind());
            continue;
        }
        let lines = split_block_lines(&b.text);
        if lines.len() < 2 {
            out.push(carrier.clone().unbind());
            continue;
        }
        let n = lines.len() as f64;
        let (pl, pbot, pr, ptop) = b.bbox;
        let per_line_pt = (ptop - pbot) / n;
        let (xl, xtop, xr, xbot) = b.bbox_px;
        let per_line_px = (xbot - xtop) / n;
        for (k, line) in lines.iter().enumerate() {
            let k = k as f64;
            let sub_pt = (
                pl,
                ptop - (k + 1.0) * per_line_pt,
                pr,
                ptop - k * per_line_pt,
            );
            let sub_px = (
                xl,
                xtop + k * per_line_px,
                xr,
                xtop + (k + 1.0) * per_line_px,
            );
            out.push(
                Py::new(
                    py,
                    ContentBlock {
                        kind: b.kind.clone(),
                        text: line.to_string(),
                        bbox: sub_pt,
                        bbox_px: sub_px,
                        source: b.source.clone(),
                        confidence: b.confidence,
                        table: b.table.as_ref().map(|t| t.clone_ref(py)),
                        repeated_boilerplate: b.repeated_boilerplate,
                    },
                )?
                .into_any(),
            );
        }
    }
    Ok(out)
}

/// Y tolerance for grouping page-band cells into one visual row.
const PAGE_BAND_ROW_Y_TOLERANCE_PT: f64 = 6.0;

/// Merge page-band cells that sit on one visual row into a single block.
///
/// Heron emits a header laid out in columns as several blocks; rendered separately they read as
/// unrelated fragments. Grouping is greedy over y-centre within tolerance, walking top-to-bottom —
/// and "top" here means DESCENDING y-centre, because `bbox` is pdfium points with origin
/// bottom-left.
///
/// The merged block anchors to the row's MINIMUM original index, and everything is re-interleaved
/// by index at the end. That is what keeps the merged row in its original position relative to the
/// non-band blocks: without it, merging would silently reorder the page.
#[pyfunction]
pub(crate) fn merge_page_band_rows<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let borrowed = as_blocks(&blocks)?;
    let y_center = |b: &ContentBlock| (b.bbox.1 + b.bbox.3) / 2.0;

    let mut headers: Vec<usize> = Vec::new();
    let mut rest: Vec<usize> = Vec::new();
    for (i, b) in borrowed.iter().enumerate() {
        if is_page_band(&b.kind) {
            headers.push(i);
        } else {
            rest.push(i);
        }
    }
    if headers.len() <= 1 {
        return Ok(blocks.into_iter().map(|b| b.unbind()).collect());
    }

    // Descending y-centre = visually top-to-bottom in pdfium points. `sort_by` is stable, so ties
    // keep document order, matching Python's stable `sorted`.
    headers.sort_by(|&a, &b| {
        y_center(borrowed[b])
            .partial_cmp(&y_center(borrowed[a]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Greedy: a cell joins the current row when its y-centre is within tolerance of the row's
    // ANCHOR (its first member), not of a running mean — so a long row cannot drift.
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for idx in headers {
        let joins = rows.last().is_some_and(|row| {
            (y_center(borrowed[idx]) - y_center(borrowed[row[0]])).abs()
                <= PAGE_BAND_ROW_Y_TOLERANCE_PT
        });
        if joins {
            rows.last_mut().expect("checked above").push(idx);
        } else {
            rows.push(vec![idx]);
        }
    }

    let mut merged: Vec<(usize, Py<PyAny>)> = Vec::new();
    for mut row in rows {
        row.sort_by(|&a, &b| {
            borrowed[a]
                .bbox
                .0
                .partial_cmp(&borrowed[b].bbox.0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let anchor = *row.iter().min().expect("non-empty row");
        if row.len() == 1 {
            merged.push((anchor, blocks[row[0]].clone().unbind()));
            continue;
        }
        let cells: Vec<&ContentBlock> = row.iter().map(|&i| borrowed[i]).collect();
        let text = cells
            .iter()
            .map(|c| py_strip(&c.text))
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let l = cells.iter().map(|c| c.bbox.0).fold(f64::INFINITY, f64::min);
        let bot = cells.iter().map(|c| c.bbox.1).fold(f64::INFINITY, f64::min);
        let r = cells
            .iter()
            .map(|c| c.bbox.2)
            .fold(f64::NEG_INFINITY, f64::max);
        let top = cells
            .iter()
            .map(|c| c.bbox.3)
            .fold(f64::NEG_INFINITY, f64::max);
        let first = cells[0];
        merged.push((
            anchor,
            Py::new(
                py,
                ContentBlock {
                    kind: first.kind.clone(),
                    text,
                    bbox: (l, bot, r, top),
                    bbox_px: first.bbox_px,
                    source: first.source.clone(),
                    confidence: first.confidence,
                    table: first.table.as_ref().map(|t| t.clone_ref(py)),
                    repeated_boilerplate: first.repeated_boilerplate,
                },
            )?
            .into_any(),
        ));
    }

    // Re-interleave by ORIGINAL index so the page's overall sequencing survives the merge.
    let mut combined: Vec<(usize, Py<PyAny>)> = rest
        .into_iter()
        .map(|i| (i, blocks[i].clone().unbind()))
        .collect();
    combined.extend(merged);
    combined.sort_by_key(|(i, _)| *i);
    Ok(combined.into_iter().map(|(_, b)| b).collect())
}
