//! The Rust-native AI inference transport; the per-row hot path is GIL-free.
//!
//! [`parse`] — response parsing. The parser is the single source of truth,
//! golden-tested in-crate (`src/ai/parse.rs` `tests`). The async `reqwest` transport
//! ([`transport`]) and the Rust dedup memo ([`memo`]) sit alongside it, behind the operator.

pub(crate) mod backend;
pub(crate) mod call;
pub(crate) mod classifier;
pub(crate) mod confidence;
pub(crate) mod envelope;
pub(crate) mod image_prep;
pub(crate) mod lists;
pub(crate) mod memo;
pub(crate) mod parse;
pub(crate) mod prompt;
pub(crate) mod prompt_lists;
pub(crate) mod router;
pub(crate) mod row_work;
pub(crate) mod runtime;
pub(crate) mod schema;
pub(crate) mod served_files;
pub(crate) mod transcription;
pub(crate) mod transport;
