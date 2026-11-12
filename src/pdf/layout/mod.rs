//! Page geometry, reading order, heading and OCR-placement heuristics, and rendering.
//!
//! These passes perform no model inference or I/O. Behavior changes require the
//! OpenDataLoader quality gate described in `the repository engineering invariants`; table-grid code lives in
//! `pdf::table`.

pub(crate) mod bbox;
pub(crate) mod block_passes;
pub(crate) mod boilerplate;
pub(crate) mod font_weight;
pub(crate) mod heading_score;
pub(crate) mod heading_text;
pub(crate) mod layout_dedupe;
pub(crate) mod markdown_export;
pub(crate) mod ocr_spans;
pub(crate) mod ocr_targeting;
pub(crate) mod ocr_targets;
pub(crate) mod paragraph_merge;
pub(crate) mod python_text;
pub(crate) mod reading_order;
pub(crate) mod segmentation;
pub(crate) mod text_lines;
