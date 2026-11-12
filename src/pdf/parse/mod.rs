//! The parse runtime, data model, and Arrow assembly.
//!
//! [`parse_types`] is the native `WorkUnit`/envelope data model every other module here speaks;
//! [`stages`] holds the PDF stages the domain-neutral `crate::pipeline_rt` runtime drives.
//! [`decompose`], [`page_partition`], [`page_geometry`], and [`page_batch`] carry a document from
//! a path to Arrow batches; [`cache_pass`] and [`parse_cache`] replay what a previous run already
//! produced; [`parse_feed`] and [`drive_pipeline`] wire the producer to the scan; [`skeleton`] is
//! the metadata-only page producer behind mechanism #2 of `lazy-to-query-granularity`.

pub(crate) mod cache_pass;
pub(crate) mod decompose;
pub(crate) mod drive_pipeline;
pub(crate) mod page_batch;
pub(crate) mod page_geometry;
pub(crate) mod page_partition;
pub(crate) mod parse_cache;
pub(crate) mod parse_feed;
pub(crate) mod parse_types;
pub(crate) mod skeleton;
pub(crate) mod source_window;
pub(crate) mod stages;
