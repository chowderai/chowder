//! Cross-page running-header/footer detection.
//!
//! Return an optional replacement kind per flattened block from text, position and page
//! recurrence. The caller owns block rebuilding and page-band geometry helpers.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use pyo3::prelude::*;
use regex::Regex;

use super::heading_text::word_count;

const REPETITION_THRESHOLD: f64 = 0.15;
const MIN_PAGES: usize = 3;
const MIN_REPETITION_COUNT: i64 = 3;
const MAX_BOILERPLATE_WORDS: usize = 30;
const HIGH_REPETITION_COUNT: i64 = 5;
const HIGH_REPETITION_MIN_WORDS: usize = 7;
const TOP_BAND_FRAC: f64 = 0.20;
const BOTTOM_BAND_FRAC: f64 = 0.80;
const RULE2_POSITION_TOL: f64 = 0.10;
/// The only kinds the demotion pass may re-kind.
const DEMOTABLE_KINDS: [&str; 4] = ["text", "section_header", "page_header", "page_footer"];

/// Normalize Unicode decimal digit runs to `<N>`.
fn digit_run_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\d+").expect("static \\d+ regex"))
}

/// `" ".join(text.split())` — collapse all whitespace runs to single spaces, strip ends.
fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Collapse whitespace, then normalize digit runs.
fn normalize_text(text: &str) -> String {
    digit_run_re()
        .replace_all(&collapse_ws(text), "<N>")
        .into_owned()
}

/// `"top"` / `"bottom"` / `None` by relative y-position; `None` on missing geometry.
fn position_band(y_center: f64, page_h: f64) -> Option<&'static str> {
    if page_h <= 0.0 {
        return None;
    }
    let rel = y_center / page_h;
    if rel <= TOP_BAND_FRAC {
        Some("top")
    } else if rel >= BOTTOM_BAND_FRAC {
        Some("bottom")
    } else {
        None
    }
}

/// Mean of the two middle values for even length.
fn median(values: &[f64]) -> f64 {
    let mut ordered: Vec<f64> = values.to_vec();
    ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = ordered.len() / 2;
    if ordered.len() % 2 == 1 {
        ordered[mid]
    } else {
        (ordered[mid - 1] + ordered[mid]) / 2.0
    }
}

/// Rule 2's demotion-time positional gate.
fn near_signature_position(y_center: f64, page_h: f64, positions: &[f64]) -> bool {
    if page_h <= 0.0 || positions.is_empty() {
        return false;
    }
    let rel = y_center / page_h;
    (rel - median(positions)).abs() <= RULE2_POSITION_TOL
}

/// Per input block: `Some(new_kind)` if demoted to page_header/page_footer, else `None`.
#[allow(clippy::too_many_arguments)]
fn demote(
    kinds: &[String],
    texts: &[String],
    y_centers: &[f64],
    page_indices: &[usize],
    page_heights: &[f64],
) -> Vec<Option<String>> {
    let n_blocks = kinds.len();
    let n_pages = page_heights.len();
    if n_pages < MIN_PAGES {
        return vec![None; n_blocks];
    }

    // Group block indices by page, preserving order (the per-page dedup needs page boundaries).
    let mut page_to_blocks: Vec<Vec<usize>> = vec![Vec::new(); n_pages];
    for (i, &pi) in page_indices.iter().enumerate() {
        page_to_blocks[pi].push(i);
    }

    // Rule 1: (digit-normalized text, band) → page count (deduped per page).
    let mut sig_counter: HashMap<(String, String), i64> = HashMap::new();
    // Rule 2: exact-text → page count (deduped per page) + band distribution + every relative-y.
    let mut text_counter: HashMap<String, i64> = HashMap::new();
    let mut text_band_distribution: HashMap<String, HashMap<String, i64>> = HashMap::new();
    let mut text_rely: HashMap<String, Vec<f64>> = HashMap::new();

    for (pi, block_idxs) in page_to_blocks.iter().enumerate() {
        let page_h = page_heights[pi];
        let mut seen_band: HashSet<(String, String)> = HashSet::new();
        let mut seen_text: HashSet<String> = HashSet::new();
        for &i in block_idxs {
            let raw = &texts[i];
            if raw.trim().is_empty() {
                continue;
            }
            let text = normalize_text(raw);
            let exact = collapse_ws(raw);
            if word_count(&text) > MAX_BOILERPLATE_WORDS {
                continue;
            }
            let band = position_band(y_centers[i], page_h);
            if let Some(b) = band {
                let sig = (text.clone(), b.to_string());
                if !seen_band.contains(&sig) {
                    *sig_counter.entry(sig.clone()).or_insert(0) += 1;
                    seen_band.insert(sig);
                }
            }
            if !seen_text.contains(&exact) {
                *text_counter.entry(exact.clone()).or_insert(0) += 1;
                seen_text.insert(exact.clone());
            }
            if let Some(b) = band {
                *text_band_distribution
                    .entry(exact.clone())
                    .or_default()
                    .entry(b.to_string())
                    .or_insert(0) += 1;
            }
            if page_h > 0.0 {
                text_rely
                    .entry(exact.clone())
                    .or_default()
                    .push(y_centers[i] / page_h);
            }
        }
    }

    let threshold_count =
        MIN_REPETITION_COUNT.max((n_pages as f64 * REPETITION_THRESHOLD).round_ties_even() as i64);
    let mut boilerplate_kind: HashMap<(String, String), &'static str> = HashMap::new();
    for (sig, &count) in &sig_counter {
        if count >= threshold_count {
            let kind = if sig.1 == "top" {
                "page_header"
            } else {
                "page_footer"
            };
            boilerplate_kind.insert(sig.clone(), kind);
        }
    }

    let mut high_rep_kind: HashMap<String, &'static str> = HashMap::new();
    for (text, &count) in &text_counter {
        if count < HIGH_REPETITION_COUNT {
            continue;
        }
        if word_count(text) < HIGH_REPETITION_MIN_WORDS {
            continue;
        }
        let bands = text_band_distribution.get(text);
        let kind = match bands {
            Some(b)
                if b.get("bottom").copied().unwrap_or(0) > b.get("top").copied().unwrap_or(0) =>
            {
                "page_footer"
            }
            _ => "page_header",
        };
        high_rep_kind.insert(text.clone(), kind);
    }

    if boilerplate_kind.is_empty() && high_rep_kind.is_empty() {
        return vec![None; n_blocks];
    }

    let mut result: Vec<Option<String>> = vec![None; n_blocks];
    for i in 0..n_blocks {
        if !DEMOTABLE_KINDS.contains(&kinds[i].as_str()) {
            continue;
        }
        let raw = &texts[i];
        let text = normalize_text(raw);
        let exact = collapse_ws(raw);
        let page_h = page_heights[page_indices[i]];
        let band = position_band(y_centers[i], page_h);

        let new_kind: Option<&'static str> = if let Some(b) = band.and_then(|bd| {
            boilerplate_kind
                .get(&(text.clone(), bd.to_string()))
                .copied()
        }) {
            Some(b)
        } else if let Some(&hk) = high_rep_kind.get(&exact) {
            let positions = text_rely.get(&exact).map(|v| v.as_slice()).unwrap_or(&[]);
            if near_signature_position(y_centers[i], page_h, positions) {
                Some(hk)
            } else {
                None
            }
        } else {
            None
        };
        result[i] = new_kind.map(|k| k.to_string());
    }
    result
}

/// Python entry: flattened per-block signals → per-block
/// `Some(new_kind)` (demoted) / `None` (unchanged). GIL released for the scan.
#[pyfunction]
pub(crate) fn demote_boilerplate(
    py: Python<'_>,
    kinds: Vec<String>,
    texts: Vec<String>,
    y_centers: Vec<f64>,
    page_indices: Vec<usize>,
    page_heights: Vec<f64>,
) -> PyResult<Vec<Option<String>>> {
    let n = kinds.len();
    if texts.len() != n || y_centers.len() != n || page_indices.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "demote_boilerplate: per-block array length mismatch",
        ));
    }
    if let Some(&pi) = page_indices.iter().max() {
        if pi >= page_heights.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "demote_boilerplate: page_index out of range",
            ));
        }
    }
    Ok(py.detach(move || demote(&kinds, &texts, &y_centers, &page_indices, &page_heights)))
}

#[cfg(test)]
mod tests {
    use super::demote;

    #[test]
    fn repetition_threshold_rounds_ties_to_even() {
        // 30 pages requires round(4.5) = 4 occurrences; 50 requires round(7.5) = 8.
        // Short text keeps this test independent of the high-repetition rule.
        for (pages, occurrences, expected) in
            [(30, 3, false), (30, 4, true), (50, 7, false), (50, 8, true)]
        {
            let result = demote(
                &vec!["text".into(); occurrences],
                &vec!["Running header".into(); occurrences],
                &vec![50.0; occurrences],
                &(0..occurrences).collect::<Vec<_>>(),
                &vec![1000.0; pages],
            );
            assert!(result.iter().all(|kind| kind.is_some() == expected));
        }
    }
}
