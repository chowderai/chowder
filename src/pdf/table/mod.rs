//! Build table grids from TATR detections and pdfium text lines.
//!
//! `pipeline.rs` composes the geometry helpers. See `src/pdf/table/mod.rs` and
//! `src/pdf/table/merge_stream_order.rs`.

pub(crate) mod absorb_markers;
pub(crate) mod assign_grid;
pub(crate) mod build_grid;
pub(crate) mod column_separators;
pub(crate) mod merge_stream_order;
pub(crate) mod merge_tatr_rows;
pub(crate) mod pipeline;
pub(crate) mod region_text;
pub(crate) mod rescue_rows;
pub(crate) mod table_lines;
