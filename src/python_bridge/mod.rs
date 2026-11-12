//! Native ownership and execution boundary for Python-backed DataFusion sources.
//!
//! The package keeps callback names, cancellation propagation, deferred finalization, structural
//! pushdown, provider planning, and physical execution behind one crate-facing facade.

mod callbacks;
mod cancellation;
mod execution;
mod finalization;
mod provider;
mod pushdown;

pub(crate) use callbacks::{
    boilerplate, cancel, decompose, fast_parse, hardware, mcap_media, model_download, pdf_types,
    pdfium, pipeline, pipeline_errors, producer_document, producer_image, producer_shared,
    release_catalog, ALL,
};
pub(crate) use cancellation::with_python_cancel_token;
pub(crate) use cancellation::{invoke_count_probe, invoke_stage_probe};
pub(crate) use cancellation::{with_python_query_cancel, PythonQueryCancel};
#[cfg(test)]
pub(crate) use execution::PyGenProgressRun;
pub(crate) use execution::{
    pygen_source_progress_registries, PyGenExec, PyScanProgress, ScanHints,
};
pub(crate) use finalization::{flush_python_graveyard, DeferredPy};
pub(crate) use provider::{project_schema_named, PyGenProvider};
