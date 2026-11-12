//! Authoritative names for callbacks the Rust core resolves in Python.
//!
//! These names are part of the native ABI even though the compiler cannot see them. Keep every
//! module attribute here, use the constants at call sites, and expose [`ALL`] through
//! `lockstep_snapshot`; the Python bridge test then proves every callback still resolves.

pub(crate) mod producer_document {
    pub(crate) const MODULE: &str = "chowder.arrow._producer.document";
    pub(crate) const CACHE: &str = "_cache";
    pub(crate) const FULL_BATCHES: &str = "_full_batches";
    pub(crate) const LOG: &str = "_log";
    pub(crate) const PLACEHOLDER_BATCHES: &str = "_placeholder_batches";
    pub(crate) const DOCUMENT_FAILURE_BATCHES: &str = "_document_failure_batches";
    pub(crate) const REPLAY_CACHED_DOC: &str = "_replay_cached_doc";
    pub(crate) const SOURCE_DONE: &str = "SourceDone";
}

pub(crate) mod producer_image {
    pub(crate) const MODULE: &str = "chowder.arrow._producer.image";
    pub(crate) const LOG: &str = "_log";
}

pub(crate) mod producer_shared {
    pub(crate) const MODULE: &str = "chowder.arrow._producer.shared";
    pub(crate) const INT_LITERAL: &str = "_int_literal";
    pub(crate) const SKIP_OVERSIZE: &str = "_skip_oversize";
}

pub(crate) mod pipeline {
    pub(crate) const MODULE: &str = "chowder.pipeline";
    pub(crate) const TAGGED: &str = "Tagged";
}

pub(crate) mod cancel {
    pub(crate) const MODULE: &str = "chowder._cancel";
    pub(crate) const BIND_CANCEL_TOKEN: &str = "bind_cancel_token";
    pub(crate) const CURRENT_CANCEL_TOKEN: &str = "current_cancel_token";
    pub(crate) const CAPTURE_CANCEL_CHECK: &str = "capture_cancel_check";
    pub(crate) const IS_CANCELLED: &str = "is_cancelled";
    pub(crate) const POLL_SECONDS: &str = "CANCEL_POLL_S";
    pub(crate) const RESET_CANCEL_TOKEN: &str = "reset_cancel_token";
}

pub(crate) mod pipeline_errors {
    pub(crate) const MODULE: &str = "chowder.pipeline.errors";
    pub(crate) const ERROR_ENVELOPE: &str = "ErrorEnvelope";
}

pub(crate) mod pdfium {
    pub(crate) const MODULE: &str = "chowder.pdf._pdfium";
    pub(crate) const PAGE_COUNT: &str = "page_count";
    pub(crate) const PAGE_COUNT_PATH: &str = "page_count_path";
}

pub(crate) mod pdf_types {
    pub(crate) const MODULE: &str = "chowder.pdf.types";
    pub(crate) const DOCUMENT_ENVELOPE: &str = "DocumentEnvelope";
    pub(crate) const PAGE_CLASS: &str = "PageClass";
    pub(crate) const PAGE_RESULT: &str = "PageResult";
}

pub(crate) mod model_download {
    pub(crate) const MODULE: &str = "chowder.pdf.model_download";
    pub(crate) const MODEL_ARTIFACT_ERROR: &str = "ModelArtifactError";
}

pub(crate) mod release_catalog {
    pub(crate) const MODULE: &str = "chowder.runtime.release_catalog";
    pub(crate) const RESOLVE_RELEASE_FILE: &str = "resolve_release_file";
}

pub(crate) mod hardware {
    pub(crate) const MODULE: &str = "chowder.runtime.hardware";
    pub(crate) const PLANNING_HARDWARE: &str = "planning_hardware";
}

pub(crate) mod fast_parse {
    pub(crate) const MODULE: &str = "chowder.pdf.stages.fast_parse";
    pub(crate) const EXTRACT_CONTENT_BLOCKS: &str = "_extract_content_blocks";
}

pub(crate) mod decompose {
    pub(crate) const MODULE: &str = "chowder.pdf.stages.decompose";
    pub(crate) const EXPLODE_CHUNK_PAGES: &str = "EXPLODE_CHUNK_PAGES";
    pub(crate) const EXTRACT_CHUNK_LOCKED: &str = "_extract_chunk_locked";
    pub(crate) const LOG: &str = "_log";
    pub(crate) const PACED_PATIENCE_S: &str = "_PACED_PATIENCE_S";
    pub(crate) const SHARD_PAGES: &str = "_shard_pages";
}

pub(crate) mod boilerplate {
    pub(crate) const MODULE: &str = "chowder.pdf.boilerplate";
    pub(crate) const DEMOTE_REPEATED: &str = "demote_repeated_boilerplate";
}

pub(crate) mod mcap_media {
    pub(crate) const MODULE: &str = "chowder.arrow.mcap_media";
    pub(crate) const VIDEO_DECODER: &str = "_McapVideoDecoder";
}

/// Centralized shared `(module, attribute)` callback constants. The call sites use the same
/// constants, so this is an executable inventory of these shared callbacks. Dynamic stage methods and other
/// attribute lookups are outside this table.
pub(crate) const ALL: &[(&str, &str)] = &[
    (hardware::MODULE, hardware::PLANNING_HARDWARE),
    (producer_document::MODULE, producer_document::CACHE),
    (producer_document::MODULE, producer_document::FULL_BATCHES),
    (
        producer_document::MODULE,
        producer_document::DOCUMENT_FAILURE_BATCHES,
    ),
    (producer_document::MODULE, producer_document::LOG),
    (
        producer_document::MODULE,
        producer_document::PLACEHOLDER_BATCHES,
    ),
    (
        producer_document::MODULE,
        producer_document::REPLAY_CACHED_DOC,
    ),
    (producer_document::MODULE, producer_document::SOURCE_DONE),
    (producer_image::MODULE, producer_image::LOG),
    (producer_shared::MODULE, producer_shared::INT_LITERAL),
    (producer_shared::MODULE, producer_shared::SKIP_OVERSIZE),
    (pipeline::MODULE, pipeline::TAGGED),
    (cancel::MODULE, cancel::BIND_CANCEL_TOKEN),
    (cancel::MODULE, cancel::CURRENT_CANCEL_TOKEN),
    (cancel::MODULE, cancel::CAPTURE_CANCEL_CHECK),
    (cancel::MODULE, cancel::IS_CANCELLED),
    (cancel::MODULE, cancel::POLL_SECONDS),
    (cancel::MODULE, cancel::RESET_CANCEL_TOKEN),
    (pipeline_errors::MODULE, pipeline_errors::ERROR_ENVELOPE),
    (pdfium::MODULE, pdfium::PAGE_COUNT),
    (pdfium::MODULE, pdfium::PAGE_COUNT_PATH),
    (pdf_types::MODULE, pdf_types::DOCUMENT_ENVELOPE),
    (pdf_types::MODULE, pdf_types::PAGE_CLASS),
    (pdf_types::MODULE, pdf_types::PAGE_RESULT),
    (model_download::MODULE, model_download::MODEL_ARTIFACT_ERROR),
    (
        release_catalog::MODULE,
        release_catalog::RESOLVE_RELEASE_FILE,
    ),
    (fast_parse::MODULE, fast_parse::EXTRACT_CONTENT_BLOCKS),
    (decompose::MODULE, decompose::EXPLODE_CHUNK_PAGES),
    (decompose::MODULE, decompose::EXTRACT_CHUNK_LOCKED),
    (decompose::MODULE, decompose::LOG),
    (decompose::MODULE, decompose::PACED_PATIENCE_S),
    (decompose::MODULE, decompose::SHARD_PAGES),
    (boilerplate::MODULE, boilerplate::DEMOTE_REPEATED),
    (mcap_media::MODULE, mcap_media::VIDEO_DECODER),
];
