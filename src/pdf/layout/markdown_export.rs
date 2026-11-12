//! Render native PageResult, ContentBlock and TableGrid values as markdown.
//!
//! Preserve the original Python text semantics:
//! - whitespace includes C0 separators U+001C–U+001F in addition to Unicode White_Space;
//!   use the expanded regex classes and [`py_strip`];
//! - alphabetic means Unicode general category L*, excluding Other_Alphabetic marks;
//! - string lengths and table padding count code points, not UTF-8 bytes.
//!
//! These distinctions affect PDF text and table output.

use crate::pdf::layout::paragraph_merge::{continuation_targets, ParagraphBlock};
use crate::pdf::layout::python_text::{py_is_alpha, py_strip};
use crate::pdf::parse::parse_types::{
    ContentBlock, DocumentEnvelope, PageResult, TableCell, TableGrid,
};
use pyo3::prelude::*;
use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

/// Python's `\s`: Unicode `White_Space` plus the C0 separators `str.isspace()` also accepts.
const PY_SPACE: &str = r"[\s\x1c-\x1f]";

/// Kinds whose line structure is meaningful, so soft line breaks are NOT collapsed.
fn preserves_newlines(kind: &str) -> bool {
    kind == "code" || kind == "table"
}

static SOFT_BREAK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"{PY_SPACE}*[\r\n]+{PY_SPACE}*")).unwrap());

/// One leading bullet/marker glyph on `list_item` / `section_header` / `title` text.
///
/// Two arms by ambiguity, exactly as the Python: an unambiguous bullet GLYPH may hug its text
/// (`•item`), so trailing whitespace is optional; a dash/asterisk is ambiguous (`-5` is a negative
/// number, `*x` a product) so it counts as a marker ONLY with trailing whitespace — markdown's own
/// rule, and without it `-5 °C` silently loses its minus sign.
static LIST_MARKER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"^{PY_SPACE}*(?:[•●○▪▫◦·■□◾◽◆◇◈▶▸►➤]{PY_SPACE}*|[-–—*]{PY_SPACE}+)"
    ))
    .unwrap()
});

/// A leading numbered/lettered marker that is ALREADY a source list prefix preserved by our rendering convention — preserved
/// as-is instead of getting a `- ` (docling's `OrigListItemMarkerMode.AUTO`).
static NUMBERED_LIST_MARKER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"^(?:\d{{1,4}}[\.\)]|\(\d{{1,4}}\)|\[\d{{1,4}}\]|[a-zA-Z][\.\)]|[ivxIVX]{{1,8}}\.){PY_SPACE}+[^{}]",
        r"\s\x1c-\x1f"
    ))
    .unwrap()
});

static WS_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(r"{PY_SPACE}+")).unwrap());

/// A line break plus the following leading whitespace and first visible char (captured, so the
/// substitution can branch on word-boundary vs mid-token wrap).
static CELL_LINEBREAK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"{PY_SPACE}*[\r\n]+{PY_SPACE}*([^{}]?)",
        r"\s\x1c-\x1f"
    ))
    .unwrap()
});

static BACKTICK_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"`+").unwrap());

/// Marker-free document default. Keep this equal to the Python wrapper and `_native.pyi` defaults.
const DEFAULT_PAGE_SEPARATOR: &str = "\n\n";

/// Typographic punctuation → ASCII at the markdown-output boundary.
///
/// Conservative on purpose: quote-class chars, the non-breaking space, and the ellipsis only. Em/en
/// dashes are NOT collapsed to hyphens — they are typographically distinct and most converters keep
/// them. The chars stored on `TextToken` are untouched; this is an output-boundary normalization so
/// downstream text consumers (regex, grep, LLM ingestion, bench scorers) see one ASCII baseline.
fn normalize_punct(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' => out.push('"'),
            '\u{00A0}' => out.push(' '),
            '\u{2026}' => out.push_str("..."),
            other => out.push(other),
        }
    }
    out
}

/// Collapse a cell's intra-cell visual line breaks with the word-vs-mid-token heuristic.
///
/// A narrow cell whose content wraps comes back with `\r\n` between visual lines. A naive
/// `\s+ → " "` collapse inserts a space mid-value — `28,663,827` typeset across two lines renders as
/// `28,663 ,827`. Rule: a break followed by an alphabetic char is a word boundary (→ space); one
/// followed by anything else is a mid-token wrap (→ nothing).
fn collapse_cell_soft_wraps(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for caps in CELL_LINEBREAK_RE.captures_iter(text) {
        let m = caps.get(0).unwrap();
        out.push_str(&text[last..m.start()]);
        let nxt = caps.get(1).map(|g| g.as_str()).unwrap_or("");
        if let Some(c) = nxt.chars().next() {
            if py_is_alpha(c) {
                out.push(' ');
            }
            out.push_str(nxt);
        }
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

/// A pdfium cell value as one inline string: soft wraps collapsed, whitespace runs squashed.
fn cell_text_to_inline(raw: &str) -> String {
    let collapsed = collapse_cell_soft_wraps(raw);
    py_strip(&WS_RUN_RE.replace_all(&collapsed, " ")).to_string()
}

/// `(row, col)` → the covering cell, built once so slot lookup isn't a linear scan of `cells`.
fn cells_by_slot(py: Python<'_>, grid: &TableGrid) -> HashMap<(i64, i64), Py<TableCell>> {
    let mut map = HashMap::new();
    for cell in grid.cells.iter() {
        let c = cell.get();
        for i in c.row_start..c.row_end {
            for j in c.col_start..c.col_end {
                map.insert((i, j), cell.clone_ref(py));
            }
        }
    }
    map
}

/// `cell_text` as a lookup, keyed by the owning cell's `(row_start, col_start)`.
fn cell_text_map(entries: &[((i64, i64), String)]) -> HashMap<(i64, i64), &str> {
    entries.iter().map(|(k, v)| (*k, v.as_str())).collect()
}

/// Render the grid as an HTML `<table>`.
///
/// HTML rather than a pipe-table because the grid carries rowspan/colspan that pipe-tables cannot
/// express. `<td>` for every cell including headers: TEDS normalizes `<th>` → `<td>` before its
/// tree-edit comparison, and the bench GT uses `<td>` uniformly. The pretty-printed one-tag-per-line
/// layout with `<td> text </td>` spacing mirrors that GT, so the post-whitespace-normalization
/// character sequences align for MHS.
fn render_table_html(
    py: Python<'_>,
    grid: &TableGrid,
    cell_text: &HashMap<(i64, i64), &str>,
) -> String {
    if grid.n_rows == 0 || grid.n_cols == 0 {
        return String::new();
    }
    let by_slot = cells_by_slot(py, grid);
    let escape = |t: &str| {
        t.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };

    let mut lines: Vec<String> = vec!["<table>".to_string()];
    for i in 0..grid.n_rows {
        lines.push(" <tr>".to_string());
        for j in 0..grid.n_cols {
            let Some(slot) = by_slot.get(&(i, j)) else {
                lines.push("  <td></td>".to_string());
                continue;
            };
            let c = slot.get();
            if i != c.row_start || j != c.col_start {
                continue;
            }
            let mut attrs = String::new();
            let rowspan = c.row_end - c.row_start;
            let colspan = c.col_end - c.col_start;
            if rowspan > 1 {
                attrs.push_str(&format!(" rowspan=\"{rowspan}\""));
            }
            if colspan > 1 {
                attrs.push_str(&format!(" colspan=\"{colspan}\""));
            }
            let text = escape(
                cell_text
                    .get(&(c.row_start, c.col_start))
                    .copied()
                    .unwrap_or(""),
            );
            if text.is_empty() {
                lines.push(format!("  <td{attrs}></td>"));
            } else {
                lines.push(format!("  <td{attrs}> {text} </td>"));
            }
        }
        lines.push(" </tr>".to_string());
    }
    lines.push("</table>".to_string());
    lines.join("\n")
}

/// Concatenate a single-row grid's cells into one plain-text line — the demote for degenerate
/// 1-row "tables" (a heron mis-classification artifact). `None` when every cell is empty, so the
/// caller can drop the block entirely.
fn render_single_row_table_as_text(
    grid: &TableGrid,
    cell_text: &HashMap<(i64, i64), &str>,
) -> Option<String> {
    if grid.n_rows == 0 || grid.n_cols == 0 {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    for j in 0..grid.n_cols {
        let raw = cell_text.get(&(0, j)).copied().unwrap_or("");
        if raw.is_empty() {
            continue;
        }
        let inline = cell_text_to_inline(raw);
        if !inline.is_empty() {
            parts.push(inline);
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(normalize_punct(&parts.join(" ")))
}

/// Render the grid as a GFM pipe-table.
///
/// Spans flatten to "content at the top-left slot, trailing slots blank" — the docling convention;
/// `table_format='html'` is the structural-fidelity option. The divider always lands after the first
/// RENDERED row: GFM allows exactly one header row before it, and the detected `is_column_header`
/// row is not guaranteed to be the topmost (an absorbed caption can sit above it), so anchoring on
/// the header row would put the divider mid-table, which most parsers reject as not-a-table.
fn render_pipe_table(
    py: Python<'_>,
    grid: &TableGrid,
    cell_text: &HashMap<(i64, i64), &str>,
) -> String {
    if grid.n_rows == 0 || grid.n_cols == 0 {
        return String::new();
    }
    let by_slot = cells_by_slot(py, grid);

    let cell_value = |i: i64, j: i64| -> String {
        let Some(slot) = by_slot.get(&(i, j)) else {
            return String::new();
        };
        let c = slot.get();
        if i != c.row_start || j != c.col_start {
            return String::new();
        }
        let raw = cell_text
            .get(&(c.row_start, c.col_start))
            .copied()
            .unwrap_or("");
        // Escape pipe + backslash so cell content can't break row parsing.
        let mut out = String::new();
        for ch in cell_text_to_inline(raw).chars() {
            if ch == '|' || ch == '\\' {
                out.push('\\');
            }
            out.push(ch);
        }
        out
    };

    // Materialize each row's values ONCE — the empty-row check and the column-width pass both read
    // the same list.
    let mut rows: Vec<Vec<String>> = Vec::new();
    for i in 0..grid.n_rows {
        let vs: Vec<String> = (0..grid.n_cols).map(|j| cell_value(i, j)).collect();
        if vs.iter().all(|v| py_strip(v).is_empty()) {
            continue;
        }
        rows.push(vs);
    }
    if rows.is_empty() {
        return String::new();
    }

    // Two-pass auto-format: max display width per column, then pad each cell and the divider to it
    // (the Prettier/docling aligned look). Min width 3 satisfies GFM's three-hyphen divider rule.
    // Widths are CODE POINTS — Python's `len()`/`ljust()` — not bytes.
    let n_cols = grid.n_cols as usize;
    let mut col_widths = vec![3usize; n_cols];
    for vs in &rows {
        for (j, v) in vs.iter().enumerate() {
            col_widths[j] = col_widths[j].max(v.chars().count());
        }
    }
    let pad = |v: &str, w: usize| -> String {
        let mut s = v.to_string();
        for _ in v.chars().count()..w {
            s.push(' ');
        }
        s
    };
    let fmt_row = |vs: &Vec<String>| -> String {
        let cells: Vec<String> = vs
            .iter()
            .enumerate()
            .map(|(j, v)| pad(v, col_widths[j]))
            .collect();
        format!("| {} |", cells.join(" | "))
    };
    let divider = format!(
        "| {} |",
        col_widths
            .iter()
            .map(|w| "-".repeat(*w))
            .collect::<Vec<_>>()
            .join(" | ")
    );

    let mut lines: Vec<String> = rows.iter().map(fmt_row).collect();
    lines.insert(1, divider);
    lines.join("\n")
}

/// Replace the FIRST regex match (Python's `sub(..., count=1)`).
fn sub_once(re: &Regex, text: &str) -> String {
    match re.find(text) {
        Some(m) => format!("{}{}", &text[..m.start()], &text[m.end()..]),
        None => text.to_string(),
    }
}

/// Render one `ContentBlock` as a markdown fragment; `None` when there is nothing renderable.
///
/// Running headers/footers flagged `repeated_boilerplate` render FAITHFULLY — the flag, not the
/// render, is the signal, so a consumer that wants running furniture dropped filters on it.
fn render_block(py: Python<'_>, block: &ContentBlock, table_format: &str) -> Option<String> {
    let kind = block.kind.as_str();
    let mut text = py_strip(&block.text).to_string();

    if kind == "table" || kind == "document_index" {
        // AssemblyStage routes both TABLE and DOCUMENT_INDEX detections through TATR, so a TOC page
        // carries a populated `table` and renders through this same path.
        let table = block.table.as_ref()?;
        let table = table.get();
        let grid_py = table.grid.bind(py);
        let grid = grid_py.get();
        let text_map = cell_text_map(&table.cell_text);
        // A single-row grid is heron mis-classifying a small text region as a TABLE (a logo cell
        // plus a descriptor, a running reference code). Demote to a paragraph in either mode.
        if grid.n_rows <= 1 {
            return render_single_row_table_as_text(grid, &text_map);
        }
        let rendered = if table_format == "html" {
            render_table_html(py, grid, &text_map)
        } else {
            render_pipe_table(py, grid, &text_map)
        };
        return if rendered.is_empty() {
            None
        } else {
            Some(normalize_punct(&rendered))
        };
    }

    // Collapse soft line breaks in paragraph-style blocks: pdfium returns multi-line content with
    // `\r\n` between visual lines, which inside a heading or paragraph produces `## Heading\nSecond
    // line` artifacts. Only `code` / `table` keep their line structure.
    if !preserves_newlines(kind) {
        text = py_strip(&SOFT_BREAK_RE.replace_all(&text, " ")).to_string();
    }
    text = normalize_punct(&text);

    if kind == "picture" {
        // chowder diverges from docling here: the pdfium text INSIDE a picture region is kept, so
        // chart labels and diagram annotations stay reachable for LLM consumers.
        return Some(if text.is_empty() {
            "<!-- image -->".to_string()
        } else {
            format!("{text}\n\n<!-- image -->")
        });
    }
    if text.is_empty() {
        return None;
    }

    match kind {
        "title" => {
            let cleaned = sub_once(&LIST_MARKER_RE, &text);
            (!cleaned.is_empty()).then(|| format!("# {cleaned}"))
        }
        "section_header" => {
            // PDFs typeset decorative bullets on heading lines (`■ Operational Risk`); the glyph is
            // ornamentation, not the heading.
            let cleaned = sub_once(&LIST_MARKER_RE, &text);
            (!cleaned.is_empty()).then(|| format!("## {cleaned}"))
        }
        "list_item" => {
            // An existing numbered/lettered marker encodes list position; re-prefixing `- ` would
            // double-mark it (docling's OrigListItemMarkerMode.AUTO).
            if NUMBERED_LIST_MARKER_RE.is_match(&text) {
                return Some(text);
            }
            let cleaned = sub_once(&LIST_MARKER_RE, &text);
            (!cleaned.is_empty()).then(|| format!("- {cleaned}"))
        }
        "code" => {
            // CommonMark's variable-length fence rule: MORE backticks than the longest run inside,
            // else an embedded ``` closes the block early and the rest of the doc renders as code.
            let longest = BACKTICK_RUN_RE
                .find_iter(&text)
                .map(|m| m.as_str().len())
                .max()
                .unwrap_or(0);
            let fence = "`".repeat(std::cmp::max(3, longest + 1));
            Some(format!("{fence}\n{text}\n{fence}"))
        }
        // The checkbox glyph (☐/☒) is already in the extracted text — heron's region bbox covers
        // label + glyph — so the line as-is reproduces what's visible, and adding `- [x]` markup
        // would depend on a classification that can be wrong.
        "checkbox_selected" | "checkbox_unselected" => Some(text),
        // `formula` / `caption` / `footnote` / `text` / unknown — plain paragraph. The text already
        // carries its own structure; we don't editorialize.
        _ => Some(text),
    }
}

fn group_continuations(fragments: &[String], targets: &[usize]) -> Vec<String> {
    let mut grouped = vec![String::new(); fragments.len()];
    for (index, fragment) in fragments.iter().enumerate() {
        if fragment.is_empty() {
            continue;
        }
        let target = targets[index];
        if !grouped[target].is_empty() {
            grouped[target].push(' ');
        }
        grouped[target].push_str(fragment);
    }
    grouped
}

fn join_page_groups(
    grouped: &[String],
    targets: &[usize],
    bare_images: &[bool],
    range: std::ops::Range<usize>,
) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let mut prev_was_bare_image = false;
    for index in range {
        if targets[index] != index || grouped[index].is_empty() {
            continue;
        }
        let is_bare_image = bare_images[index];
        if is_bare_image && prev_was_bare_image {
            continue;
        }
        parts.push(&grouped[index]);
        prev_was_bare_image = is_bare_image;
    }
    parts.join("\n\n")
}

struct RenderedBlocks<'a> {
    fragments: Vec<String>,
    blocks: Vec<ParagraphBlock<'a>>,
    bare_images: Vec<bool>,
}

impl<'a> RenderedBlocks<'a> {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            fragments: Vec::with_capacity(capacity),
            blocks: Vec::with_capacity(capacity),
            bare_images: Vec::with_capacity(capacity),
        }
    }

    fn push_page(
        &mut self,
        py: Python<'_>,
        page: &'a PageResult,
        table_format: &str,
    ) -> std::ops::Range<usize> {
        let start = self.fragments.len();
        for block_py in page.content.iter() {
            let block = block_py.get();
            self.fragments
                .push(render_block(py, block, table_format).unwrap_or_default());
            self.blocks.push(ParagraphBlock {
                kind: &block.kind,
                text: &block.text,
            });
            self.bare_images
                .push(block.kind == "picture" && py_strip(&block.text).is_empty());
        }
        start..self.fragments.len()
    }

    fn render_range_locally(&self, range: std::ops::Range<usize>) -> String {
        let fragments = &self.fragments[range.clone()];
        let blocks = &self.blocks[range.clone()];
        let bare_images = &self.bare_images[range];
        let targets = continuation_targets(blocks);
        let grouped = group_continuations(fragments, &targets);
        join_page_groups(&grouped, &targets, bare_images, 0..fragments.len())
    }
}

/// One `ContentBlock` as a markdown fragment; `None` when there is nothing renderable.
///
/// The block grain of the same renderer — `chowder.pdf.markdown_export.render_block_markdown`.
#[pyfunction]
#[pyo3(signature = (block, table_format="markdown"))]
pub(crate) fn render_block_markdown_native(
    py: Python<'_>,
    block: &Bound<'_, ContentBlock>,
    table_format: &str,
) -> Option<String> {
    render_block(py, block.get(), table_format)
}

/// Render every block of a page exactly once: the per-block fragments (aligned 1:1 with
/// `page.content`) and the page markdown they compose. Paragraph continuations join only in the
/// page markdown; the individual fragments and source blocks remain intact.
#[pyfunction]
#[pyo3(signature = (page, table_format="markdown"))]
pub(crate) fn render_page_blocks_native(
    py: Python<'_>,
    page: &Bound<'_, PageResult>,
    table_format: &str,
) -> (Vec<String>, String) {
    render_page_blocks_rs(py, page.get(), table_format)
}

/// The Rust-side page renderer for native callers that already hold a `&PageResult`.
///
/// The page string also collapses runs of bare `<!-- image -->` placeholders; the fragment list
/// deliberately does not, because block-grain consumers keep every block's own fragment.
pub(crate) fn render_page_blocks_rs(
    py: Python<'_>,
    page: &PageResult,
    table_format: &str,
) -> (Vec<String>, String) {
    let mut rendered = RenderedBlocks::with_capacity(page.content.len());
    let range = rendered.push_page(py, page, table_format);
    let markdown = rendered.render_range_locally(range);
    (rendered.fragments, markdown)
}

/// Render a complete envelope with document-wide paragraph continuation while leaving every
/// page-local block untouched. This preserves the benchmark/tooling behavior that motivated the
/// original paragraph merger without corrupting the SQL-facing page and bbox model.
#[pyfunction]
#[pyo3(signature = (env, page_separator="\n\n", table_format="markdown"))]
pub(crate) fn render_document_markdown_native(
    py: Python<'_>,
    env: &Bound<'_, DocumentEnvelope>,
    page_separator: &str,
    table_format: &str,
) -> String {
    let env = env.get();
    let block_count = env.pages.iter().map(|page| page.get().content.len()).sum();
    let mut rendered = RenderedBlocks::with_capacity(block_count);
    let mut page_ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(env.pages.len());

    for page_py in env.pages.iter() {
        page_ranges.push(rendered.push_page(py, page_py.get(), table_format));
    }

    // An explicit marker promises page-addressable chunks. Keep continuation planning page-local
    // in that mode so no fragment can cross (and thereby erase) its source page's marker. The
    // shared default remains a marker-free document blob and preserves cross-page prose continuity.
    if page_separator != DEFAULT_PAGE_SEPARATOR {
        return page_ranges
            .into_iter()
            .map(|range| rendered.render_range_locally(range))
            .filter(|page| !page.is_empty())
            .collect::<Vec<_>>()
            .join(page_separator);
    }

    let targets = continuation_targets(&rendered.blocks);
    let grouped = group_continuations(&rendered.fragments, &targets);
    page_ranges
        .into_iter()
        .map(|range| join_page_groups(&grouped, &targets, &rendered.bare_images, range))
        .filter(|page| !page.is_empty())
        .collect::<Vec<_>>()
        .join(page_separator)
}
