//! Heading scoring and block promotion over native TextLine/TextToken carriers.
//! Geometry and font statistics run outside the GIL; one page-level statistics snapshot serves
//! both line classification and block promotion.
//!
//! Parity traps handled: Python `round(x, 1)` = correctly-rounded decimal, half-to-even (via
//! format-then-parse); `Counter.most_common(1)` = highest count, first-inserted wins ties; the
//! `_block_text` per-visual-row reconstruction; `bold_votes > total/2` as a FLOAT compare.
//! The lexical predicates (`is_numbered_section_heading`, `is_sentence_like`, `is_short_all_caps`,
//! `is_latin_dominant`, `alpha_word_ratio`) are reused from `crate::pdf::layout::heading_text`.

use std::collections::HashSet;
use std::sync::OnceLock;

use pyo3::prelude::*;
use regex::Regex;

use crate::pdf::layout::bbox::{contains_centroid_of, HERON_CENTROID_SLACK_PX};
use crate::pdf::parse::parse_types::TextLine;

use crate::pdf::layout::heading_text::{
    alpha_word_ratio, is_latin_dominant, is_numbered_section_heading, is_sentence_like,
    is_short_all_caps, mid_sentence_break_re, word_count,
};

const SIZE_RARITY_WEIGHT: f64 = 0.5;
const WEIGHT_RARITY_WEIGHT: f64 = 0.3;
const HEADING_PROBABILITY_THRESHOLD: f64 = 0.75;
const MIN_SIZE_INCREASE_PX: f64 = 1.0;
const SENTENCE_DAMP_MULTIPLIER: f64 = 0.4;
const ALL_CAPS_BOOST: f64 = 0.50;
const BOLD_BLOCK_BOOST: f64 = 0.20;
const BOLD_BLOCK_MIN_FRACTION: f64 = 0.90;
const BOLD_BLOCK_MIN_WORDS: usize = 1;
const BOLD_BLOCK_MAX_WORDS: usize = 12;
const ISO_SUBHEAD_MIN: f64 = 0.24;
const ISO_SIDE_MIN: f64 = 0.55;
const STYLED_SUBHEAD_MIN_ALPHA_WORD_RATIO: f64 = 0.60;
const STYLED_SUBHEAD_BOOST: f64 = 0.18;
const NUMBERED_SECTION_BOOST: f64 = 0.50;
const NUMBERED_SECTION_MAX_BLOCK_HEIGHT_RATIO: f64 = 2.5;
const NUMBERED_SECTION_SIZE_GATE_TOLERANCE_PX: f64 = 0.5;
const NUMBERED_SECTION_LIST_CONTEXT_WINDOW: i64 = 4;
const NUMBERED_SECTION_LIST_CONTEXT_RATIO: f64 = 0.5;
const NUMBERED_SECTION_LIST_CONTEXT_MIN_MATCHES: usize = 2;
const BLOCK_GROUP_SIZE_TOLERANCE_PX: f64 = 0.5;
/// Two boxes share a visual row when their vertical overlap is at least this fraction of the
/// shorter one's height.
const SAME_ROW_MIN_OVERLAP: f64 = 0.5;
/// A candidate's own content: a line starting within this many body heights under it, overlapping
/// it horizontally. A heading's space-after is about one line (BoolQ's two-column section headings
/// measure 1.6 body heights).
const OWN_CONTENT_MAX_GAP_BODY_HEIGHTS: f64 = 3.0;
/// Side labels form a column: their left edges align within this many body heights.
const LABEL_COLUMN_ALIGN_BODY_HEIGHTS: f64 = 0.5;
/// A paragraph beside a candidate runs on below its row when a line beside it starts within this
/// many body heights under the row (paragraph leading is a fraction of a line) and reaches past it.
const PARAGRAPH_RUN_ON_BODY_HEIGHTS: f64 = 1.5;
/// Two aligned candidates are separate label rows, not the wrapped lines of one heading, when the
/// gap between them exceeds this many line heights.
const LABEL_ROWS_APART_HEIGHTS: f64 = 1.5;
fn styled_subhead_veto_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^\s*(?:Source|Sources|Note|Notes|Exhibit|Figure|Fig\.?|Table|Chart|Caption|Copyright|©)\b",
        )
        .unwrap()
    })
}

/// One token's marshalled geometry + font signals.
struct Token {
    bl: f64,
    bt: f64,
    br: f64,
    bb: f64,
    loose: Option<(f64, f64, f64, f64)>,
    font_weight: Option<i64>,
    font_name: Option<String>,
    text: String,
}

/// A text-line OR a `_block_union` of lines (bbox spans all, tokens concatenated).
struct Line {
    bt: f64,
    bb: f64,
    bl: f64,
    br: f64,
    tokens: Vec<Token>,
}

struct FontStats {
    size_mode: f64,
    weight_mode: i64,
    rare_larger_sizes: Vec<f64>,
    rare_higher_weights: Vec<i64>,
}

/// Python `round(x, 1)` — correctly-rounded to 1 decimal place, ties-to-even. Rust's fixed-precision
/// formatting rounds the same way, so format-then-parse reproduces it exactly.
fn py_round_1(x: f64) -> f64 {
    format!("{x:.1}").parse::<f64>().unwrap_or(x)
}

/// `Counter.most_common(1)[0][0]` for f64 keys: highest count; ties → first-inserted. `None` if empty.
fn most_common_f(items: &[f64]) -> Option<f64> {
    let mut counts: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut order: Vec<f64> = Vec::new();
    for &x in items {
        let k = x.to_bits();
        if !counts.contains_key(&k) {
            order.push(x);
        }
        *counts.entry(k).or_insert(0) += 1;
    }
    let mut best: Option<f64> = None;
    let mut best_count = 0usize;
    for &k in &order {
        let c = counts[&k.to_bits()];
        if c > best_count {
            best_count = c;
            best = Some(k);
        }
    }
    best
}

/// `Counter.most_common(1)[0][0]` for i64 keys.
fn most_common_i(items: &[i64]) -> Option<i64> {
    let mut counts: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    let mut order: Vec<i64> = Vec::new();
    for &x in items {
        if !counts.contains_key(&x) {
            order.push(x);
        }
        *counts.entry(x).or_insert(0) += 1;
    }
    let mut best: Option<i64> = None;
    let mut best_count = 0usize;
    for &k in &order {
        let c = counts[&k];
        if c > best_count {
            best_count = c;
            best = Some(k);
        }
    }
    best
}

fn token_effective_weight(tok: &Token) -> Option<i64> {
    effective_weight(tok.font_weight, tok.font_name.as_deref())
}

/// `_token_effective_weight` over primitives: the ranked weight (the reported weight refined by the
/// font name's style keyword, see [`crate::pdf::layout::font_weight`]), else `None` so callers can
/// tell "voted regular" apart from "no signal at all".
///
/// Takes the two fields rather than a struct so every caller reaches ONE implementation: this rule
/// is consumed both by the heading scorer's internal `Line` and by callers holding native
/// `TextToken` pyclasses, and two copies of a weight heuristic drift silently.
pub(crate) fn effective_weight(font_weight: Option<i64>, font_name: Option<&str>) -> Option<i64> {
    crate::pdf::layout::font_weight::ranked_weight(font_weight, font_name)
}

/// `_line_size_px` over primitives: modal rounded loose-bbox height, `None` when no token has one.
pub(crate) fn line_size_from_loose(loose_heights: &[Option<f64>]) -> Option<f64> {
    let heights: Vec<f64> = loose_heights
        .iter()
        .filter_map(|h| h.map(py_round_1))
        .filter(|&h| h > 0.0)
        .collect();
    most_common_f(&heights)
}

/// `_line_weight` over primitives: the modal ranked weight over the line's tokens, `None` when no
/// token carries a weight signal (no reported weight and no font name). Line and char weights are
/// on the same ranked scale and count the same tokens, so a line never reads as lighter or heavier
/// than its own chars; ties go to the first token, as `Counter.most_common` did.
pub(crate) fn line_weight_from_tokens(tokens: &[(Option<i64>, Option<String>)]) -> Option<i64> {
    let ranked: Vec<i64> = tokens
        .iter()
        .filter_map(|(w, name)| effective_weight(*w, name.as_deref()))
        .collect();
    most_common_i(&ranked)
}

/// `_line_size_px`: modal rounded loose-bbox height; `None` if no token has a loose bbox.
fn line_size_px(line: &Line) -> Option<f64> {
    let heights: Vec<Option<f64>> = line
        .tokens
        .iter()
        .map(|t| t.loose.map(|(_, lt, _, lb)| lb - lt))
        .collect();
    line_size_from_loose(&heights)
}

/// `_line_weight`: `None` for a line with no weight signal; callers treat it as the page's modal
/// weight.
fn line_weight(line: &Line) -> Option<i64> {
    let tokens: Vec<(Option<i64>, Option<String>)> = line
        .tokens
        .iter()
        .map(|t| (t.font_weight, t.font_name.clone()))
        .collect();
    line_weight_from_tokens(&tokens)
}

/// `_bold_char_fraction`.
fn bold_char_fraction(line: &Line, weight_mode: i64) -> f64 {
    if line.tokens.is_empty() {
        return 0.0;
    }
    let mut bold = 0usize;
    let mut total = 0usize;
    for tok in &line.tokens {
        // A char with no weight signal at all is not evidence of boldness.
        let w_eff = token_effective_weight(tok).unwrap_or(weight_mode);
        if w_eff > weight_mode {
            bold += 1;
        }
        total += 1;
    }
    if total > 0 {
        bold as f64 / total as f64
    } else {
        0.0
    }
}

/// `_tokens_text`: x-sort + gap-statistics reconstruction over ONE visual row.
fn tokens_text(tokens: &[&Token]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let mut sorted: Vec<&&Token> = tokens.iter().collect();
    sorted.sort_by(|a, b| a.bl.partial_cmp(&b.bl).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() == 1 {
        return sorted[0].text.clone();
    }
    let gaps: Vec<f64> = (1..sorted.len())
        .map(|i| sorted[i].bl - sorted[i - 1].br)
        .collect();
    let mut sg = gaps.clone();
    sg.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_gap = sg[sg.len() / 2];
    let threshold = (median_gap * 2.0).max(1.5);
    let mut out = String::from(&sorted[0].text);
    for (i, &gap) in gaps.iter().enumerate() {
        if gap > threshold {
            out.push(' ');
        }
        out.push_str(&sorted[i + 1].text);
    }
    out
}

/// `_split_token_rows`: split tokens into visual rows by y-center vs running band bottom.
fn split_token_rows(tokens: &[Token]) -> Vec<Vec<&Token>> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut by_y: Vec<&Token> = tokens.iter().collect();
    by_y.sort_by(|a, b| {
        ((a.bt + a.bb) / 2.0)
            .partial_cmp(&((b.bt + b.bb) / 2.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rows: Vec<Vec<&Token>> = vec![vec![by_y[0]]];
    let mut band_bottom = by_y[0].bb;
    for &tok in &by_y[1..] {
        let center = (tok.bt + tok.bb) / 2.0;
        if center > band_bottom {
            rows.push(vec![tok]);
        } else {
            rows.last_mut().unwrap().push(tok);
        }
        band_bottom = band_bottom.max(tok.bb);
    }
    rows
}

/// `_block_text`: reconstruct each visual row separately, join with spaces.
fn block_text(line: &Line) -> String {
    split_token_rows(&line.tokens)
        .iter()
        .map(|row| tokens_text(row))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `_rarity_boost` over f64 ranks (sizes).
fn rarity_boost_f(value: f64, ranked: &[f64]) -> f64 {
    let n = ranked.len();
    if n == 0 {
        return 0.0;
    }
    for (i, &v) in ranked.iter().enumerate() {
        if v == value {
            return (i + 1) as f64 / n as f64;
        }
    }
    0.0
}

/// `_rarity_boost` over i64 ranks (weights).
fn rarity_boost_i(value: i64, ranked: &[i64]) -> f64 {
    let n = ranked.len();
    if n == 0 {
        return 0.0;
    }
    for (i, &v) in ranked.iter().enumerate() {
        if v == value {
            return (i + 1) as f64 / n as f64;
        }
    }
    0.0
}

/// `_isolation_boost`.
fn isolation_boost(line: &Line, prev: Option<&Line>, next: Option<&Line>, body_h: f64) -> f64 {
    if body_h <= 0.0 {
        return 0.0;
    }
    let above = match prev {
        None => 0.15,
        Some(p) => (((line.bt - p.bb).max(0.0)) / body_h).min(1.0) * 0.15,
    };
    let below = match next {
        None => 0.15,
        Some(nx) => (((nx.bt - line.bb).max(0.0)) / body_h).min(1.0) * 0.15,
    };
    above + below
}

/// `_is_bold_block_heading`.
fn is_bold_block_heading(
    line: &Line,
    text: &str,
    weight_mode: i64,
    bypass_word_cap: bool,
    bold_frac: Option<f64>,
) -> bool {
    let stripped = text.trim();
    if stripped.is_empty() {
        return false;
    }
    if !stripped
        .chars()
        .any(crate::pdf::layout::python_text::py_is_alpha)
    {
        return false;
    }
    let n_words = word_count(stripped);
    if n_words < BOLD_BLOCK_MIN_WORDS {
        return false;
    }
    if !bypass_word_cap && n_words > BOLD_BLOCK_MAX_WORDS {
        return false;
    }
    let bf = bold_frac.unwrap_or_else(|| bold_char_fraction(line, weight_mode));
    bf >= BOLD_BLOCK_MIN_FRACTION
}

/// `_is_regular_body_successor`.
fn is_regular_body_successor(next_line: &Line, stats: &FontStats, is_caps: bool) -> bool {
    let nxt_size = line_size_px(next_line);
    let ok = line_weight(next_line).is_none_or(|w| w <= stats.weight_mode)
        && bold_char_fraction(next_line, stats.weight_mode) < 0.5
        && nxt_size.is_none_or(|s| !stats.rare_larger_sizes.contains(&s));
    if !ok {
        return false;
    }
    !(is_caps && is_short_all_caps(&block_text(next_line)))
}

/// `_is_isolated_styled_subheading`.
#[allow(clippy::too_many_arguments)]
fn is_isolated_styled_subheading(
    line: &Line,
    prev: Option<&Line>,
    next: Option<&Line>,
    stats: &FontStats,
    text: &str,
    block_h: f64,
    bold_frac: f64,
) -> bool {
    let stripped = text.trim();
    if stripped.is_empty() {
        return false;
    }
    let body_h = stats.size_mode;
    if body_h <= 0.0 {
        return false;
    }
    let is_bold = bold_frac >= BOLD_BLOCK_MIN_FRACTION;
    let is_caps = is_short_all_caps(stripped);
    if !(is_bold || is_caps) {
        return false;
    }
    if alpha_word_ratio(stripped) < STYLED_SUBHEAD_MIN_ALPHA_WORD_RATIO {
        return false;
    }
    if !is_latin_dominant(stripped) {
        return false;
    }
    if stripped.contains(':') || styled_subhead_veto_re().is_match(stripped) {
        return false;
    }
    if mid_sentence_break_re().is_match(stripped) {
        return false;
    }
    if isolation_boost(line, prev, next, body_h) < ISO_SUBHEAD_MIN {
        return false;
    }
    let above_ok = prev.is_none_or(|p| (line.bt - p.bb) >= ISO_SIDE_MIN * body_h);
    let below_ok = next.is_none_or(|nx| (nx.bt - line.bb) >= ISO_SIDE_MIN * body_h);
    if !(above_ok && below_ok) {
        return false;
    }
    if block_h > NUMBERED_SECTION_MAX_BLOCK_HEIGHT_RATIO * body_h {
        return false;
    }
    next.is_none_or(|nx| is_regular_body_successor(nx, stats, is_caps))
}

/// `_numbered_section_boost`.
fn numbered_section_boost(
    line: &Line,
    text: &str,
    size_boost: f64,
    stats: &FontStats,
    in_list_context: bool,
) -> f64 {
    if stats.size_mode <= 0.0 {
        return 0.0;
    }
    if !is_numbered_section_heading(text) {
        return 0.0;
    }
    let block_h = line.bb - line.bt;
    if block_h > NUMBERED_SECTION_MAX_BLOCK_HEIGHT_RATIO * stats.size_mode {
        return 0.0;
    }
    match line_size_px(line) {
        None => return 0.0,
        Some(s) if s < stats.size_mode - NUMBERED_SECTION_SIZE_GATE_TOLERANCE_PX => return 0.0,
        _ => {}
    }
    if size_boost <= 0.0 && in_list_context {
        return 0.0;
    }
    NUMBERED_SECTION_BOOST
}

/// `heading_probability`.
fn heading_probability(
    line: &Line,
    prev: Option<&Line>,
    next: Option<&Line>,
    stats: &FontStats,
    in_list_context: bool,
    text: &str,
) -> f64 {
    let line_size = line_size_px(line);
    let line_weight_v = line_weight(line);
    let size_boost = line_size.map_or(0.0, |s| {
        rarity_boost_f(s, &stats.rare_larger_sizes) * SIZE_RARITY_WEIGHT
    });
    let weight_boost = line_weight_v.map_or(0.0, |w| {
        rarity_boost_i(w, &stats.rare_higher_weights) * WEIGHT_RARITY_WEIGHT
    });
    let iso_boost = isolation_boost(line, prev, next, stats.size_mode);
    if !is_latin_dominant(text) {
        return 0.0;
    }
    let bold_frac = bold_char_fraction(line, stats.weight_mode);
    let is_bold = bold_frac >= BOLD_BLOCK_MIN_FRACTION;
    let styled =
        is_isolated_styled_subheading(line, prev, next, stats, text, line.bb - line.bt, bold_frac);
    let caps_boost = if is_short_all_caps(text) {
        ALL_CAPS_BOOST
    } else {
        0.0
    };
    let bold_boost =
        if is_bold_block_heading(line, text, stats.weight_mode, styled, Some(bold_frac)) {
            BOLD_BLOCK_BOOST
        } else {
            0.0
        };
    let styled_bold_boost = if styled && is_bold {
        STYLED_SUBHEAD_BOOST
    } else {
        0.0
    };
    let numbered_boost = numbered_section_boost(line, text, size_boost, stats, in_list_context);
    let mut raw_prob = iso_boost
        + size_boost
        + weight_boost
        + caps_boost
        + bold_boost
        + styled_bold_boost
        + numbered_boost;
    if is_sentence_like(text) && !styled {
        raw_prob *= SENTENCE_DAMP_MULTIPLIER;
    }
    raw_prob
}

/// `compute_font_stats`.
fn compute_font_stats(lines: &[Line]) -> Option<FontStats> {
    let mut sizes: Vec<f64> = Vec::new();
    let mut weights: Vec<i64> = Vec::new();
    for line in lines {
        match line_size_px(line) {
            None => continue,
            Some(size) => {
                sizes.push(size);
                weights.extend(line_weight(line));
            }
        }
    }
    if sizes.is_empty() {
        return None;
    }
    let size_mode = most_common_f(&sizes).unwrap();
    let weight_mode = if weights.is_empty() {
        400
    } else {
        most_common_i(&weights).unwrap()
    };

    let mut seen_sizes: HashSet<u64> = HashSet::new();
    let mut rare_larger_sizes: Vec<f64> = Vec::new();
    for &s in &sizes {
        if seen_sizes.insert(s.to_bits()) && s >= size_mode + MIN_SIZE_INCREASE_PX {
            rare_larger_sizes.push(s);
        }
    }
    rare_larger_sizes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut seen_weights: HashSet<i64> = HashSet::new();
    let mut rare_higher_weights: Vec<i64> = Vec::new();
    for &w in &weights {
        if seen_weights.insert(w) && w > weight_mode {
            rare_higher_weights.push(w);
        }
    }
    rare_higher_weights.sort_unstable();

    Some(FontStats {
        size_mode,
        weight_mode,
        rare_larger_sizes,
        rare_higher_weights,
    })
}

/// `_group_into_blocks` → groups of ORIGINAL line indices (y-sorted).
fn group_into_blocks(lines: &[Line]) -> Vec<Vec<usize>> {
    if lines.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| {
        lines[a]
            .bt
            .partial_cmp(&lines[b].bt)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut groups_in_order: Vec<Vec<usize>> = vec![vec![0]];
    for k in 1..order.len() {
        let prev = &lines[order[k - 1]];
        let curr = &lines[order[k]];
        let prev_size = line_size_px(prev);
        let curr_size = line_size_px(curr);
        match (prev_size, curr_size) {
            (Some(ps), Some(cs)) if (ps - cs).abs() <= BLOCK_GROUP_SIZE_TOLERANCE_PX => {
                let x_overlap = (prev.br.min(curr.br) - prev.bl.max(curr.bl)).max(0.0);
                if x_overlap <= 0.0 {
                    groups_in_order.push(vec![k]);
                    continue;
                }
                let line_h = cs;
                let gap = curr.bt - prev.bb;
                if gap > 0.5 * line_h {
                    groups_in_order.push(vec![k]);
                } else {
                    groups_in_order.last_mut().unwrap().push(k);
                }
            }
            _ => groups_in_order.push(vec![k]),
        }
    }
    groups_in_order
        .into_iter()
        .map(|g| g.into_iter().map(|k| order[k]).collect())
        .collect()
}

/// `_block_union` → a `Line` (bbox spans all members, tokens concatenated in member order).
fn block_union(lines: &[Line], indices: &[usize]) -> Line {
    let x0 = indices
        .iter()
        .map(|&i| lines[i].bl)
        .fold(f64::INFINITY, f64::min);
    let y0 = indices
        .iter()
        .map(|&i| lines[i].bt)
        .fold(f64::INFINITY, f64::min);
    let x1 = indices
        .iter()
        .map(|&i| lines[i].br)
        .fold(f64::NEG_INFINITY, f64::max);
    let y1 = indices
        .iter()
        .map(|&i| lines[i].bb)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut tokens: Vec<Token> = Vec::new();
    for &i in indices {
        for tok in &lines[i].tokens {
            tokens.push(Token {
                bl: tok.bl,
                bt: tok.bt,
                br: tok.br,
                bb: tok.bb,
                loose: tok.loose,
                font_weight: tok.font_weight,
                font_name: tok.font_name.clone(),
                text: tok.text.clone(),
            });
        }
    }
    Line {
        bt: y0,
        bb: y1,
        bl: x0,
        br: x1,
        tokens,
    }
}

/// `_is_in_numbered_list_context`.
fn is_in_numbered_list_context(is_numbered: &[bool], bi: usize) -> bool {
    let n = is_numbered.len() as i64;
    let k = NUMBERED_SECTION_LIST_CONTEXT_WINDOW;
    let side = |start: i64, stop: i64, step: i64| -> bool {
        let mut candidates = 0usize;
        let mut matches = 0usize;
        let mut idx = start;
        while idx != stop {
            candidates += 1;
            if is_numbered[idx as usize] {
                matches += 1;
            }
            idx += step;
        }
        if candidates == 0 {
            return false;
        }
        if matches < NUMBERED_SECTION_LIST_CONTEXT_MIN_MATCHES {
            return false;
        }
        matches as f64 / candidates as f64 >= NUMBERED_SECTION_LIST_CONTEXT_RATIO
    };
    let bi = bi as i64;
    side(bi + 1, (bi + 1 + k).min(n), 1) || side(bi - 1, (bi - 1 - k).max(-1), -1)
}

/// `classify_headings` → per-line `is_heading`, same length + order as input.
fn classify(lines: &[Line], stats: &FontStats, other_content: &[Bbox]) -> Vec<bool> {
    let groups = group_into_blocks(lines);
    let blocks: Vec<Line> = groups.iter().map(|g| block_union(lines, g)).collect();
    let block_texts: Vec<String> = blocks.iter().map(block_text).collect();
    let is_numbered: Vec<bool> = block_texts
        .iter()
        .map(|t| is_numbered_section_heading(t))
        .collect();
    let candidate: Vec<bool> = (0..groups.len())
        .map(|bi| {
            let prev = if bi > 0 { Some(&blocks[bi - 1]) } else { None };
            let next = blocks.get(bi + 1);
            let in_list = is_numbered[bi] && is_in_numbered_list_context(&is_numbered, bi);
            heading_probability(&blocks[bi], prev, next, stats, in_list, &block_texts[bi])
                > HEADING_PROBABILITY_THRESHOLD
        })
        .collect();
    let side = side_labels(&blocks, &candidate, other_content, stats.size_mode);
    let mut out = vec![false; lines.len()];
    for (bi, group) in groups.iter().enumerate() {
        if candidate[bi] && !side[bi] {
            for &li in group {
                out[li] = true;
            }
        }
    }
    out
}

/// Vertical overlap of two `(top, bottom)` spans is at least [`SAME_ROW_MIN_OVERLAP`] of the
/// shorter span.
fn same_row((at, ab): (f64, f64), (bt, bb): (f64, f64)) -> bool {
    let shorter = (ab - at).min(bb - bt);
    shorter > 0.0 && ab.min(bb) - at.max(bt) >= SAME_ROW_MIN_OVERLAP * shorter
}

type Bbox = (f64, f64, f64, f64);

/// A heading introduces the content BELOW it; a label introduces the content BESIDE it. Returns,
/// per block, whether the candidate is a side label (a row label, a term in a two-column list): a
/// non-heading line shares its row to its right and ends with that row (a side heading's paragraph
/// runs on below it), no content of its own sits under it, where
/// content is any line except another side label, or any non-text layout block (`other_content`:
/// a list, table or figure), and another such label in its style starts at
/// the same left edge. `Seed` / `Series A` / `Series B` slide rows,
/// whose descriptions run to their right, are side labels all the way down. A heading in the left
/// column of a two-column page also has body text beside it, in the right column, but its own
/// column continues below it (body text, or a subheading over body text), so it stays a heading.
///
/// "Below" is strictly lower, so evaluating bottom-up settles every block below a candidate first.
fn side_labels(
    blocks: &[Line],
    candidate: &[bool],
    other_content: &[Bbox],
    body_h: f64,
) -> Vec<bool> {
    let mut order: Vec<usize> = (0..blocks.len()).filter(|&i| candidate[i]).collect();
    order.sort_by(|&a, &b| blocks[b].bt.total_cmp(&blocks[a].bt));
    let mut side = vec![false; blocks.len()];
    for ci in order {
        let c = &blocks[ci];
        let beside = |oi: usize, o: &Line| oi != ci && !candidate[oi] && o.bl >= c.br;
        // The text beside the candidate on its row; its left edge closes the candidate's column.
        let Some(beside_left) = blocks
            .iter()
            .enumerate()
            .filter(|&(oi, o)| beside(oi, o) && same_row((c.bt, c.bb), (o.bt, o.bb)))
            .map(|(_, o)| o.bl)
            .min_by(f64::total_cmp)
        else {
            continue;
        };
        // A row label's description ends with its row; a side heading's paragraph runs on below
        // it (a line beside it starting, or reaching, past the row).
        let text_beside_runs_on = blocks.iter().enumerate().any(|(oi, o)| {
            beside(oi, o)
                && o.bb > c.bb + body_h
                && o.bt <= c.bb + PARAGRAPH_RUN_ON_BODY_HEIGHTS * body_h
        });
        if text_beside_runs_on {
            continue;
        }
        // Own content lies in the candidate's column: from its left edge up to the text beside
        // it, not just under its own glyphs, so a list indented past a short heading (`Aims`)
        // counts while the next row's description does not.
        let under = |(l, t, r, _): Bbox| {
            t >= c.bb
                && t - c.bb <= OWN_CONTENT_MAX_GAP_BODY_HEIGHTS * body_h
                && l < beside_left
                && r > c.bl
        };
        let own_content_below = blocks
            .iter()
            .enumerate()
            .any(|(oi, o)| oi != ci && !side[oi] && under((o.bl, o.bt, o.br, o.bb)))
            || other_content.iter().any(|&b| under(b));
        side[ci] = !own_content_below;
    }
    // A label column repeats: keep a side label only when another one in the same style starts at
    // the same left edge, a row apart. A lone title with a slide number at the far end of its row,
    // the last heading of a column with the next column beside it, or a side heading wrapped onto
    // two lines (`Executive` / `Summary` beside its first paragraph) stays a heading.
    let style = |b: &Line| (line_size_px(b), line_weight(b));
    (0..blocks.len())
        .map(|ci| {
            side[ci]
                && (0..blocks.len()).any(|oi| {
                    oi != ci
                        && side[oi]
                        && style(&blocks[oi]) == style(&blocks[ci])
                        && (blocks[oi].bl - blocks[ci].bl).abs()
                            <= LABEL_COLUMN_ALIGN_BODY_HEIGHTS * body_h
                        && rows_apart(&blocks[oi], &blocks[ci])
                })
        })
        .collect()
}

/// Two candidates are separate rows, not the wrapped lines of one heading, when the vertical gap
/// between them exceeds [`LABEL_ROWS_APART_HEIGHTS`] of the taller one's height.
fn rows_apart(a: &Line, b: &Line) -> bool {
    let gap = (a.bt - b.bb).max(b.bt - a.bb);
    gap > LABEL_ROWS_APART_HEIGHTS * (a.bb - a.bt).max(b.bb - b.bt)
}

/// `Counter.most_common(1)[0][0]` over WEIGHTED f64 counts — the `_block_modal_size` shape, where a
/// line contributes its token count rather than 1.
///
/// Ties resolve to the FIRST key inserted, matching `Counter.most_common` on a dict that preserves
/// insertion order. That tie rule decides which size is "the" modal size on a block with two
/// equally-common sizes, so it is not incidental.
fn most_common_weighted_f(pairs: &[(f64, usize)]) -> Option<f64> {
    let mut counts: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut order: Vec<f64> = Vec::new();
    for &(value, weight) in pairs {
        let k = value.to_bits();
        if !counts.contains_key(&k) {
            order.push(value);
        }
        *counts.entry(k).or_insert(0) += weight;
    }
    let mut best: Option<f64> = None;
    let mut best_count = 0usize;
    for &value in &order {
        let c = counts[&value.to_bits()];
        if c > best_count {
            best_count = c;
            best = Some(value);
        }
    }
    best
}

/// Promote body blocks the heading classifier flagged into `section_header`.
///
/// The classifier works on LINES; this projects its verdict onto heron's BLOCKS. A block is
/// promoted when it contains at least one flagged line AND either:
///
/// - its modal font size is one of the page's rare-larger sizes (the block is visually dominated by
///   heading-sized text), or
/// - EVERY line it contains was flagged.
///
/// Both are needed. Rare-size alone would promote a body block containing one large pull-quote;
/// all-lines-flagged alone would miss a two-line heading whose second line the classifier scored
/// just under threshold but which is unambiguously heading-sized.
///
/// The modal size is weighted by TOKEN COUNT, not line count, so one short line in a big font does
/// not outvote a full line of body text.
#[pyfunction]
pub(crate) fn promote_blocks_to_headings_native<'py>(
    py: Python<'py>,
    blocks: Vec<Bound<'py, PyAny>>,
    lines: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    // Read native TextLines/TextTokens directly to avoid GIL-held tuple marshalling.
    let parsed: Vec<Line> = lines
        .iter()
        .map(|line| {
            let line = line.cast::<TextLine>()?.get();
            let (bl, bt, br, bb) = line.bbox;
            let tokens = line
                .tokens
                .iter()
                .map(|tok| {
                    let t = tok.bind(py).get();
                    let (l, tt, r, b) = t.bbox;
                    Token {
                        bl: l,
                        bt: tt,
                        br: r,
                        bb: b,
                        loose: t.bbox_loose,
                        font_weight: t.font_weight,
                        font_name: t.font_name.clone(),
                        text: t.text.clone(),
                    }
                })
                .collect();
            Ok(Line {
                bl,
                bt,
                br,
                bb,
                tokens,
            })
        })
        .collect::<PyResult<_>>()?;

    let unchanged = |blocks: Vec<Bound<'py, PyAny>>| -> Vec<Py<PyAny>> {
        blocks.into_iter().map(|b| b.unbind()).collect()
    };
    if blocks.is_empty() || parsed.is_empty() {
        return Ok(unchanged(blocks));
    }
    // Content the lines do not carry: the page lines come from `text` regions only, so a list,
    // table, figure or layout-labelled heading under a candidate is seen through its block box.
    let other_content: Vec<Bbox> = blocks
        .iter()
        .filter_map(|b| {
            let b = b
                .cast::<crate::pdf::parse::parse_types::ContentBlock>()
                .ok()?
                .get();
            (!matches!(b.kind.as_str(), "text" | "page_header" | "page_footer"))
                .then_some(b.bbox_px)
        })
        .collect();
    // Font statistics and classification need no Python; release the GIL.
    let Some((parsed, stats, flags)) = py.detach(move || {
        // No loose-bbox data anywhere (synthetic lines) — the classifier degrades to a no-op.
        let stats = compute_font_stats(&parsed)?;
        let flags = classify(&parsed, &stats, &other_content);
        Some((parsed, stats, flags))
    }) else {
        return Ok(unchanged(blocks));
    };
    if !flags.iter().any(|&f| f) {
        return Ok(unchanged(blocks));
    }
    let rare: Vec<u64> = stats
        .rare_larger_sizes
        .iter()
        .map(|s| s.to_bits())
        .collect();

    let mut out: Vec<Py<PyAny>> = Vec::with_capacity(blocks.len());
    for carrier in &blocks {
        let block = carrier
            .cast::<crate::pdf::parse::parse_types::ContentBlock>()?
            .get();
        if !matches!(block.kind.as_str(), "text" | "list_item") {
            out.push(carrier.clone().unbind());
            continue;
        }
        let bpx = block.bbox_px;
        let in_block: Vec<usize> = (0..parsed.len())
            .filter(|&i| {
                let l = &parsed[i];
                contains_centroid_of(bpx, (l.bl, l.bt, l.br, l.bb), HERON_CENTROID_SLACK_PX)
            })
            .collect();
        let flagged: Vec<usize> = in_block.iter().copied().filter(|&i| flags[i]).collect();
        if flagged.is_empty() {
            out.push(carrier.clone().unbind());
            continue;
        }
        // Modal size over the block's lines, each weighted by its token count.
        let weighted: Vec<(f64, usize)> = in_block
            .iter()
            .filter_map(|&i| line_size_px(&parsed[i]).map(|s| (s, parsed[i].tokens.len())))
            .collect();
        let rare_dominated =
            most_common_weighted_f(&weighted).is_some_and(|m| rare.contains(&m.to_bits()));
        if rare_dominated || flagged.len() == in_block.len() {
            out.push(
                Py::new(
                    py,
                    crate::pdf::parse::parse_types::ContentBlock {
                        kind: "section_header".to_string(),
                        text: block.text.clone(),
                        bbox: block.bbox,
                        bbox_px: block.bbox_px,
                        source: block.source.clone(),
                        confidence: block.confidence,
                        table: block.table.as_ref().map(|t| t.clone_ref(py)),
                        repeated_boilerplate: block.repeated_boilerplate,
                    },
                )?
                .into_any(),
            );
        } else {
            out.push(carrier.clone().unbind());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(x: f64, weight: Option<i64>, name: Option<&str>) -> Token {
        Token {
            bl: x,
            bt: 0.0,
            br: x + 5.0,
            bb: 10.0,
            loose: Some((x, 0.0, x + 5.0, 10.0)),
            font_weight: weight,
            font_name: name.map(str::to_string),
            text: "x".to_string(),
        }
    }

    fn line(y: f64, weight: Option<i64>, name: Option<&str>, n: usize) -> Line {
        let tokens: Vec<Token> = (0..n)
            .map(|i| {
                let mut t = tok(i as f64 * 6.0, weight, name);
                t.bt = y;
                t.bb = y + 10.0;
                t.loose = Some((t.bl, y, t.br, y + 10.0));
                t
            })
            .collect();
        Line {
            bt: y,
            bb: y + 10.0,
            bl: 0.0,
            br: n as f64 * 6.0,
            tokens,
        }
    }

    /// `n` glyphs of height `h` from `x0` on the row starting at `y`, 6 px apart (1 px gaps).
    fn row(x0: f64, y: f64, n: usize, h: f64, name: &str) -> Line {
        let tokens: Vec<Token> = (0..n)
            .map(|i| {
                let l = x0 + i as f64 * 6.0;
                Token {
                    bl: l,
                    bt: y,
                    br: l + 5.0,
                    bb: y + h,
                    loose: Some((l, y, l + 5.0, y + h)),
                    font_weight: Some(400),
                    font_name: Some(name.to_string()),
                    text: "x".to_string(),
                }
            })
            .collect();
        Line {
            bt: y,
            bb: y + h,
            bl: x0,
            br: x0 + n as f64 * 6.0 - 1.0,
            tokens,
        }
    }

    const BOLD: &str = "ABCDEF+Roboto-Bold";
    const BODY: &str = "ABCDEF+Roboto-Medium";

    /// Flags for `lines` under their own page statistics.
    fn flags(lines: &[Line]) -> Vec<bool> {
        let stats = compute_font_stats(lines).expect("stats");
        classify(lines, &stats, &[])
    }

    #[test]
    fn row_labels_with_their_text_beside_them_are_not_headings() {
        // A slide's `Seed` / `Series A` / `Series B` rows: a short bold label, its one-line
        // description to the right on the same row, the next row well below.
        let mut lines = Vec::new();
        for r in 0..3 {
            let y = 100.0 + r as f64 * 80.0;
            lines.push(row(0.0, y, 4, 11.0, BOLD));
            lines.push(row(100.0, y, 40, 10.0, BODY));
        }
        lines.push(row(0.0, 20.0, 50, 10.0, BODY));
        let f = flags(&lines);
        assert!(!f.iter().any(|&x| x));
        // Rows a line apart read as a paragraph running on beside each label, which side headings
        // also have, so a dense definition list keeps its headings.
        let mut lines = Vec::new();
        for r in 0..3 {
            let y = 100.0 + r as f64 * 24.0;
            lines.push(row(0.0, y, 4, 11.0, BOLD));
            lines.push(row(100.0, y, 40, 10.0, BODY));
        }
        lines.push(row(0.0, 20.0, 50, 10.0, BODY));
        let f = flags(&lines);
        assert_eq!([f[0], f[2], f[4]], [true; 3]);
    }

    #[test]
    fn a_short_heading_over_its_own_text_stays_a_heading() {
        // The same rows with each label's text below it, as a section heading has, after
        // 1.6 body heights of space (BoolQ's two-column section headings).
        let mut lines = Vec::new();
        for r in 0..3 {
            let y = 100.0 + r as f64 * 80.0;
            lines.push(row(0.0, y, 4, 11.0, BOLD));
            lines.push(row(100.0, y, 40, 10.0, BODY));
            lines.push(row(0.0, y + 27.0, 15, 10.0, BODY));
        }
        lines.push(row(0.0, 20.0, 50, 10.0, BODY));
        let f = flags(&lines);
        assert_eq!([f[0], f[3], f[6]], [true, true, true]);
    }

    #[test]
    fn a_heading_over_a_title_over_body_text_stays_a_heading() {
        // World Bank p52: `ENGLAND` over a bold multi-line title over `Summary` over body text,
        // all in the left column, with right-column bullets beside each of them.
        let mut lines = vec![
            row(0.0, 100.0, 7, 11.0, BOLD),
            row(0.0, 120.0, 30, 13.0, BOLD),
            row(0.0, 160.0, 7, 12.0, BOLD),
        ];
        for i in 0..8 {
            let y = 100.0 + i as f64 * 12.0;
            lines.push(row(300.0, y, 40, 10.0, BODY));
            lines.push(row(0.0, 180.0 + i as f64 * 12.0, 40, 10.0, BODY));
        }
        assert_eq!(flags(&lines)[..3], [true, true, true]);
    }

    #[test]
    fn a_left_column_heading_beside_the_right_column_stays_a_heading() {
        // Two columns: the heading shares its row with right-column body text, but its own
        // column's text follows directly below it.
        let mut lines = vec![row(0.0, 100.0, 4, 11.0, BOLD)];
        for i in 0..6 {
            let y = 100.0 + i as f64 * 12.0;
            lines.push(row(300.0, y, 40, 10.0, BODY));
            lines.push(row(0.0, y + 16.0, 40, 10.0, BODY));
        }
        assert!(flags(&lines)[0]);
    }

    /// One glyph per char of `text`, height `h`, from `x0` on the row starting at `y`.
    fn text_row(x0: f64, y: f64, text: &str, h: f64, name: &str) -> Line {
        let mut l = row(x0, y, text.chars().count(), h, name);
        for (t, c) in l.tokens.iter_mut().zip(text.chars()) {
            t.text = c.to_string();
        }
        l
    }

    #[test]
    fn short_headings_over_indented_lists_beside_a_column_stay_headings() {
        // `Aims` / `Uses` / `Tips`, each over a list indented 30 px past the heading's own
        // short box, with right-column text beside each heading row.
        let page = |list_lines: bool| {
            let mut lines = Vec::new();
            for r in 0..3 {
                let y = 100.0 + r as f64 * 100.0;
                lines.push(text_row(0.0, y, "Aims", 12.0, BOLD));
                lines.push(row(300.0, y, 40, 10.0, BODY));
            }
            lines.extend((0..5).map(|i| row(300.0, 20.0 + i as f64 * 12.0, 40, 10.0, BODY)));
            if list_lines {
                lines.extend((0..3).map(|r| row(30.0, 120.0 + r as f64 * 100.0, 30, 10.0, BODY)));
            }
            lines
        };
        let lists: Vec<Bbox> = (0..3)
            .map(|r| {
                let top = 120.0 + r as f64 * 100.0;
                (30.0, top, 250.0, top + 60.0)
            })
            .collect();
        // Lists as layout blocks (`list_item`), and as `text`-region lines.
        for (lines, other) in [(page(false), lists.as_slice()), (page(true), &[][..])] {
            let stats = compute_font_stats(&lines).expect("stats");
            let f = classify(&lines, &stats, other);
            assert_eq!([f[0], f[2], f[4]], [true; 3]);
        }
    }

    #[test]
    fn stacked_headings_over_lists_beside_a_column_stay_headings() {
        // Three aligned bold headings in the left column, each over a bullet list (list_item
        // blocks, whose lines are not page lines), with text beside them.
        let mut lines: Vec<Line> = (0..3)
            .map(|r| row(0.0, 100.0 + r as f64 * 138.0, 7, 12.0, BOLD))
            .collect();
        // One line of text beside each heading, so only the lists tell headings from labels.
        lines.extend((0..3).map(|r| row(300.0, 100.0 + r as f64 * 138.0, 40, 10.0, BODY)));
        lines.extend((0..5).map(|i| row(300.0, 20.0 + i as f64 * 12.0, 40, 10.0, BODY)));
        let lists: Vec<Bbox> = (0..3)
            .map(|r| {
                let top = 120.0 + r as f64 * 138.0;
                (10.0, top, 250.0, top + 100.0)
            })
            .collect();
        let stats = compute_font_stats(&lines).expect("stats");
        assert_eq!(classify(&lines, &stats, &lists)[..3], [true, true, true]);
        // Without the lists they read as a label column.
        assert_eq!(classify(&lines, &stats, &[])[..3], [false, false, false]);
    }

    #[test]
    fn a_side_heading_wrapped_onto_two_lines_stays_a_heading() {
        // OpenDataLoader doc 079: `Executive` / `Summary` in a left column, its paragraphs to the
        // right, nothing under it. Two lines of one heading are not a column of labels.
        let mut lines = vec![
            row(0.0, 100.0, 9, 30.0, BOLD),
            row(0.0, 150.0, 7, 30.0, BOLD),
        ];
        lines.extend((0..30).map(|i| row(200.0, 100.0 + i as f64 * 12.0, 40, 10.0, BODY)));
        assert_eq!(flags(&lines)[..2], [true, true]);
    }

    #[test]
    fn side_headings_beside_their_paragraphs_stay_headings() {
        // Two margin side headings on one page, each with its paragraph to the right running on
        // below it and nothing under it: not a label column.
        let mut lines = Vec::new();
        for top in [100.0, 300.0] {
            lines.push(row(0.0, top, 9, 11.0, BOLD));
            lines.push(row(0.0, top + 14.0, 7, 11.0, BOLD));
            lines.extend((0..8).map(|i| row(200.0, top + i as f64 * 12.0, 40, 10.0, BODY)));
        }
        let f = flags(&lines);
        assert_eq!([f[0], f[1], f[10], f[11]], [true; 4]);
    }

    #[test]
    fn a_lone_title_with_a_slide_number_beside_it_stays_a_heading() {
        // One bold title, a slide number at the far end of its row, its content well below.
        let mut lines = vec![
            row(0.0, 100.0, 20, 14.0, BOLD),
            row(1200.0, 100.0, 2, 10.0, BODY),
        ];
        lines.extend((0..6).map(|i| row(0.0, 160.0 + i as f64 * 12.0, 40, 10.0, BODY)));
        assert!(flags(&lines)[0]);
    }

    #[test]
    fn a_uniform_page_of_any_rank_is_not_bold_against_itself() {
        for (weight, name) in [
            (None, "Inter-Black"),
            (Some(700), "Inter-Black"),
            (Some(400), "FuturaBT-Medium"),
            (None, "FuturaBT-Light"),
            (Some(400), "Calibri"),
        ] {
            let lines: Vec<Line> = (0..5)
                .map(|i| line(i as f64 * 12.0, weight, Some(name), 20))
                .collect();
            let stats = compute_font_stats(&lines).expect("stats");
            assert_eq!(Some(stats.weight_mode), line_weight(&lines[0]), "{name}");
            for l in &lines {
                assert_eq!(bold_char_fraction(l, stats.weight_mode), 0.0, "{name}");
            }
            assert!(stats.rare_higher_weights.is_empty(), "{name}");
        }
    }

    #[test]
    fn missing_weight_lines_keep_their_ranks() {
        let black = line(0.0, None, Some("Inter-Black"), 10);
        assert_eq!(line_weight(&black), Some(900));
        let medium = line(0.0, None, Some("FuturaBT-Medium"), 10);
        assert_eq!(line_weight(&medium), Some(500));
        let book = line(0.0, None, Some("FuturaBT-Book"), 10);
        assert_eq!(line_weight(&book), Some(400));
        // No weight and no (or an empty) font name: no signal, not a 400 vote.
        assert_eq!(line_weight(&line(0.0, None, None, 10)), None);
        assert_eq!(line_weight(&line(0.0, None, Some(""), 10)), None);
    }

    #[test]
    fn a_medium_subheading_over_book_body_is_bold_through_the_fallback() {
        let mut lines = vec![line(0.0, None, Some("FuturaBT-Medium"), 8)];
        lines.extend((1..6).map(|i| line(i as f64 * 12.0, None, Some("FuturaBT-Book"), 30)));
        let stats = compute_font_stats(&lines).expect("stats");
        assert_eq!(stats.weight_mode, 400);
        assert_eq!(stats.rare_higher_weights, vec![500]);
        assert_eq!(bold_char_fraction(&lines[0], stats.weight_mode), 1.0);
        assert_eq!(bold_char_fraction(&lines[1], stats.weight_mode), 0.0);
    }

    #[test]
    fn chars_without_any_weight_signal_are_not_bold_on_a_light_page() {
        // PDFium gives an unnamed font as "" with no weight.
        let mut l = line(0.0, None, Some("Inter-Light"), 10);
        l.tokens
            .extend((0..10).map(|i| tok(100.0 + i as f64 * 6.0, None, Some(""))));
        assert_eq!(bold_char_fraction(&l, 300), 0.0);
        // A whole line without a signal stays out of the page statistics.
        let mut lines: Vec<Line> = (0..4)
            .map(|i| line(i as f64 * 12.0, None, Some("Inter-Light"), 20))
            .collect();
        lines.push(line(60.0, None, Some(""), 20));
        let stats = compute_font_stats(&lines).expect("stats");
        assert_eq!(stats.weight_mode, 300);
        assert!(stats.rare_higher_weights.is_empty());
    }

    #[test]
    fn a_line_mixing_reporting_and_name_only_tokens_is_not_bold_against_itself() {
        // Inter-Black body without a declared weight (rank 900), one reported-400 glyph per line.
        let lines: Vec<Line> = (0..5)
            .map(|i| {
                let mut l = line(i as f64 * 12.0, None, Some("ABCDEF+Inter-Black"), 19);
                l.tokens
                    .push(tok(200.0, Some(400), Some("Wingdings-Regular")));
                l
            })
            .collect();
        let stats = compute_font_stats(&lines).expect("stats");
        assert_eq!(stats.weight_mode, 900);
        for l in &lines {
            assert!(bold_char_fraction(l, stats.weight_mode) < BOLD_BLOCK_MIN_FRACTION);
        }
    }
}
