//! Python-compatible character predicates shared by PDF text heuristics and rendering.
//!
//! The renderer's contract was originally defined by Python `str` methods. Rust's similarly named
//! predicates differ at a few Unicode edges, so every heuristic that feeds rendering must use the
//! same definitions rather than silently making a different structural decision.

use unicode_general_category::{get_general_category, GeneralCategory};

/// Python's `str.isspace()` for one character: Unicode `White_Space` plus C0 separators.
pub(crate) fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.isalpha()` — Unicode general category `L*`.
pub(crate) fn py_is_alpha(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

/// Python's `str.strip()`.
pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

/// Python's `str.lstrip()`.
pub(crate) fn py_trim_start(s: &str) -> &str {
    s.trim_start_matches(py_is_space)
}

/// Python's `str.rstrip()`.
pub(crate) fn py_trim_end(s: &str) -> &str {
    s.trim_end_matches(py_is_space)
}
