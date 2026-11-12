//! PDF models, page assembly, layout heuristics, table grids and parse runtime.
//!
//! `lib.rs` registers PDF functions and supplies the PDF-stage resolver to the
//! domain-neutral pipeline runtime. Keep that runtime independent of PDF policy.
//! See `src/pdf/mod.rs` for the native boundary.

pub(crate) mod assembly;
pub(crate) mod layout;
pub(crate) mod models;
pub(crate) mod parse;
pub(crate) mod table;
