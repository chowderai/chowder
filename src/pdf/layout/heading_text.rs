//! Pure lexical heading and non-heading predicates shared by the heading classifier and
//! normalization passes. Each is a pure `str -> bool`/`f64` operation.
//!
//! Regex parity: Python `re` `\d`/`\w` are Unicode (Nd / word) and so is the `regex` crate; `[A-Z]`
//! is ASCII in both; case-insensitive Unicode expansions differ, so parity is scoped to tested pipeline inputs. `str.split()`
//! / `.strip()` map to `split_whitespace` / `trim` — these agree on all whitespace the parse pipeline
//! can produce (control chars are stripped upstream by `strip_control_nonchars`).

use std::collections::HashSet;
use std::sync::OnceLock;

use crate::pdf::layout::python_text::py_is_alpha;
use pyo3::prelude::*;
use regex::Regex;

const NUMBERED_SECTION_MIN_WORDS: usize = 2;
const NUMBERED_SECTION_MAX_WORDS: usize = 12;
const SENTENCE_DAMP_MIN_WORDS: usize = 10;
const SENTENCE_TERMINATORS: [char; 5] = ['.', '!', '?', ':', ';'];
const MAX_HEADING_WORDS: usize = 40;
const MULTI_SENTENCE_MIN_WORDS: usize = 20;
const ALL_CAPS_MIN_WORDS: usize = 3;
const ALL_CAPS_MAX_WORDS: usize = 10;

fn numbered_heading_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:\d+|[A-Z])\s*(?:\.\s*\d+)*\s*\.?\s+[A-Z]\w").unwrap())
}
fn caption_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^\s*(?:Table|Figure|Fig\.?|Chart|Equation|Eq\.?|Exhibit|Appendix|Diagram|Plate|Map|Photo|Photograph|Illustration)\s+[\dA-Z]",
        )
        .unwrap()
    })
}
pub(crate) fn mid_sentence_break_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z][.!?]\s+[A-Z]").unwrap())
}
fn year_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:19|20)\d{2}$").unwrap())
}
fn day_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\d{1,2}(?:st|nd|rd|th)?$").unwrap())
}
fn date_punct_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\d,./\-]+$").unwrap())
}

fn month_names() -> &'static HashSet<&'static str> {
    static S: OnceLock<HashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| {
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "jan",
            "feb",
            "mar",
            "apr",
            "jun",
            "jul",
            "aug",
            "sep",
            "sept",
            "oct",
            "nov",
            "dec",
        ]
        .into_iter()
        .collect()
    })
}

fn continuation_words() -> &'static HashSet<&'static str> {
    static S: OnceLock<HashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| {
        [
            "OR", "AND", "BUT", "NOR", "YET", "SO", "A", "AN", "THE", "OF", "FOR", "FROM", "TO",
            "WITH", "IN", "ON", "AT", "BY", "AS", "INTO", "ONTO", "UPON", "OVER", "UNDER", "ABOUT",
            "BETWEEN", "AMONG", "VIA", "IS", "ARE", "WAS", "WERE", "BE", "BEEN",
        ]
        .into_iter()
        .collect()
    })
}

pub(crate) fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

/// `_is_numbered_section_heading`.
pub(crate) fn is_numbered_section_heading(text: &str) -> bool {
    let stripped = text.trim();
    if stripped.is_empty() || !numbered_heading_re().is_match(stripped) {
        return false;
    }
    let n = word_count(stripped);
    (NUMBERED_SECTION_MIN_WORDS..=NUMBERED_SECTION_MAX_WORDS).contains(&n)
}

/// `_is_sentence_like`.
pub(crate) fn is_sentence_like(text: &str) -> bool {
    let stripped = text.trim_end();
    match stripped.chars().last() {
        Some(c) if SENTENCE_TERMINATORS.contains(&c) => {
            word_count(stripped) >= SENTENCE_DAMP_MIN_WORDS
        }
        _ => false,
    }
}

/// `_is_overlong_heading`.
pub(crate) fn is_overlong_heading(text: &str) -> bool {
    word_count(text) > MAX_HEADING_WORDS
}

/// `_is_lead_in_sentence`.
pub(crate) fn is_lead_in_sentence(text: &str) -> bool {
    if !is_sentence_like(text) {
        return false;
    }
    let stripped = text.trim_end();
    let wc = word_count(stripped);
    let last = stripped.chars().last().unwrap();
    if last == ':' {
        return true;
    }
    if last == '.' && caption_prefix_re().is_match(stripped) {
        return true;
    }
    wc >= MULTI_SENTENCE_MIN_WORDS && mid_sentence_break_re().is_match(stripped)
}

/// `_is_heading_like_line`.
pub(crate) fn is_heading_like_line(text: &str) -> bool {
    let stripped = text.trim();
    if stripped.is_empty() {
        return false;
    }
    let words: Vec<&str> = stripped.split_whitespace().collect();
    let last = words[words.len() - 1]
        .trim_end_matches(|c| ".,:;!?-".contains(c))
        .to_uppercase();
    if continuation_words().contains(last.as_str()) {
        return false;
    }
    if is_numbered_section_heading(stripped) {
        return true;
    }
    if words.len() < 2 {
        return false;
    }
    let has_alpha = stripped.chars().any(py_is_alpha);
    let all_upper = !stripped.chars().any(|c| c.is_lowercase());
    has_alpha && all_upper
}

/// `_is_bare_date`.
pub(crate) fn is_bare_date(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    let mut has_month = false;
    let mut has_year = false;
    for w in words {
        let wl = w.trim_matches(|c| c == '.' || c == ',').to_lowercase();
        if month_names().contains(wl.as_str()) {
            has_month = true;
        } else if year_re().is_match(&wl) {
            has_year = true;
        } else if day_re().is_match(&wl) || date_punct_re().is_match(&wl) {
            continue;
        } else {
            return false;
        }
    }
    has_month && has_year
}

/// `_is_short_all_caps`.
pub(crate) fn is_short_all_caps(text: &str) -> bool {
    let stripped = text.trim();
    if stripped.is_empty() {
        return false;
    }
    let mut has_alpha = false;
    for c in stripped.chars() {
        if py_is_alpha(c) {
            has_alpha = true;
            if c.is_lowercase() {
                return false;
            }
        }
    }
    if !has_alpha {
        return false;
    }
    let n = word_count(stripped);
    (ALL_CAPS_MIN_WORDS..=ALL_CAPS_MAX_WORDS).contains(&n)
}

/// `_alpha_word_ratio`.
pub(crate) fn alpha_word_ratio(text: &str) -> f64 {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return 0.0;
    }
    let mut words = 0usize;
    for tok in &tokens {
        let mut run = 0usize;
        for ch in tok.chars() {
            if py_is_alpha(ch) {
                run += 1;
                if run >= 2 {
                    words += 1;
                    break;
                }
            } else {
                run = 0;
            }
        }
    }
    words as f64 / tokens.len() as f64
}

/// `_is_latin_dominant`.
pub(crate) fn is_latin_dominant(text: &str) -> bool {
    let mut latin = 0usize;
    let mut non_latin = 0usize;
    for ch in text.chars() {
        if !py_is_alpha(ch) {
            continue;
        }
        let cp = ch as u32;
        if cp < 0x0370 || (0x1E00..0x1F00).contains(&cp) {
            latin += 1;
        } else {
            non_latin += 1;
        }
    }
    if latin + non_latin == 0 {
        return true;
    }
    latin >= non_latin
}

macro_rules! bool_pyfn {
    ($name:ident, $inner:ident) => {
        #[pyfunction]
        pub(crate) fn $name(text: &str) -> bool {
            $inner(text)
        }
    };
}

bool_pyfn!(ht_is_numbered_section_heading, is_numbered_section_heading);
bool_pyfn!(ht_is_sentence_like, is_sentence_like);
bool_pyfn!(ht_is_overlong_heading, is_overlong_heading);
bool_pyfn!(ht_is_lead_in_sentence, is_lead_in_sentence);
bool_pyfn!(ht_is_heading_like_line, is_heading_like_line);
bool_pyfn!(ht_is_bare_date, is_bare_date);
bool_pyfn!(ht_is_short_all_caps, is_short_all_caps);
bool_pyfn!(ht_is_latin_dominant, is_latin_dominant);

#[pyfunction]
pub(crate) fn ht_alpha_word_ratio(text: &str) -> f64 {
    alpha_word_ratio(text)
}
