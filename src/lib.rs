//! Chowder's native SQL engine, streaming runtime and Python extension bindings.
//!
//! `ChowderSession` hosts DataFusion and registers source providers and SQL functions.
//! Python-backed sources receive one `ScanHints` object with projection, limit, budget
//! and structural predicates. Pushdown is best-effort; retained filters recheck rows.
//! Dropping a source stream closes its generator and stops further production.

use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_arrow::PySchema;

mod config;
mod content_hash;
mod count_star;
mod defer_ai_projection;
mod dialect;
mod execution_boundary;
mod operators;
mod session;
mod source_progress;
mod sql_types;
mod udf_progress;

mod ai;
mod flight;
mod object_store_env;
mod object_version;
mod remote_source;
mod source_io;
mod source_stop;
mod source_stores;
// Native lazy MCAP source over local and object-store inputs.
mod mcap;

mod image_probe;
mod image_scan;
mod knn;
mod knn_join;
mod media_audio;
mod media_decoder;
mod media_grid;
mod media_grid_core;
mod media_packet;
mod media_video;
mod media_video_decoder;
mod media_video_hardware;
mod media_video_lanes;
mod media_video_policy;
mod media_video_sampling;
mod media_video_sessions;
mod model_cache;
mod model_manager;
mod onnx_session;
mod similarity;
mod tabular_source;
mod text_lines;
mod text_scan;
mod text_source;
mod tokenize;
#[cfg(feature = "audio")]
mod whisper;
#[cfg(feature = "audio")]
mod whisper_ffi;

mod pipeline_admission;
mod pipeline_rt;
mod pushdown_bounds;
mod python_bridge;
mod reader_config;
#[cfg(test)]
pub(crate) use python_bridge::PyGenProgressRun;
pub(crate) use python_bridge::{
    flush_python_graveyard, project_schema_named, pygen_source_progress_registries, DeferredPy,
    PyGenExec, PyGenProvider, PyScanProgress, ScanHints,
};
mod query_cancel;
mod quota_flush;
mod result_cache;
mod row_budget;

mod pdf;

/// Every Rust value that MUST agree with a Python authority, in one snapshot — so a test can ASSERT
/// the agreement instead of a comment claiming it.
///
/// These pairs are the "kept in lockstep" class: a rule
/// spelled on both sides of the FFI, where a divergence neither fails to compile nor fails any
/// existing test, and instead changes behavior silently. The repo already threads the values it can
/// (`source_exts` / `source_pushdown_cols` / `source_schemas` are passed INTO `ChowderSession::new`
/// precisely so they cannot drift); the entries here are the residue that is awkward to thread —
/// a predicate, an optimizer-rule registry, a tuning constant — so they get a test instead.
///
/// Introspection only: nothing in the engine reads this.
#[pyfunction]
fn lockstep_snapshot(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let d = pyo3::types::PyDict::new(py);
    // ↔ `chowder.arrow._source_kinds.NATIVE_KINDS`: which kinds are native file tables.
    d.set_item(
        "native_tvf_kinds",
        session::NATIVE_TVFS
            .iter()
            .map(|&(kind, _)| kind)
            .collect::<Vec<_>>(),
    )?;
    // ↔ `chowder.arrow._source_kinds.READ_FN_BY_KIND`: the SQL name each native TVF registers under.
    d.set_item(
        "native_tvf_names",
        session::NATIVE_TVFS
            .iter()
            .map(|&(_, name)| name)
            .collect::<Vec<_>>(),
    )?;
    // ≥ `chowder.pdf.stages.decompose.EXPLODE_CHUNK_PAGES`: a paced claim is one chunk, so a warmup
    // below the chunk size puts the anti-starvation valve back on the hot path.
    d.set_item(
        "dyn_warmup_rows_default",
        operators::ai_conveyor::DYN_WARMUP_ROWS_DEFAULT,
    )?;
    // ↔ `chowder._progress._native`: the untyped native-counter vector must be decoded at the exact
    // schema version and width Rust emitted.
    d.set_item(
        "udf_counter_schema_version",
        udf_progress::PROGRESS_SCHEMA_VERSION,
    )?;
    d.set_item("udf_counter_arity", udf_progress::PROGRESS_COUNTER_ARITY)?;
    // ↔ `chowder._progress._native`: the native-source tuple has the same exact-version contract.
    d.set_item(
        "source_counter_schema_version",
        source_progress::PROGRESS_SCHEMA_VERSION,
    )?;
    d.set_item(
        "source_counter_arity",
        std::mem::size_of::<source_progress::SourceProgressCounts>() / std::mem::size_of::<u64>(),
    )?;
    // ↔ `chowder._progress._native._PHASE_TERMINATION_KEY`: the monitor recognizes PyGen
    // termination-only runs by this key prefix rather than as a counted native source.
    d.set_item(
        "source_phase_termination_prefix",
        source_progress::PHASE_TERMINATION_KEY_PREFIX,
    )?;
    // Every Python module attribute the Rust core resolves by string. Unlike a source regex, this
    // includes callbacks reached through a stored module object, and the call sites consume these
    // exact constants.
    d.set_item("python_callbacks", python_bridge::ALL.to_vec())?;
    Ok(d.into_any().unbind())
}

/// The Rust env-flag policy, exposed so a test can pin it against the Python peer
/// (`chowder._config.env_flag`). The two gate the SAME security rail from opposite sides —
/// `CHOWDER_ALLOW_INSECURE_BIND` lets the SERVER bind cleartext and lets the CLIENT send a token over
/// cleartext — so a vocabulary that differed could opt one half of a deployment in and not the
/// other. Introspection only.
#[pyfunction]
fn env_flag_native(name: &str) -> bool {
    config::env_flag(name)
}

/// Join native pipeline workers, then release deferred Python objects and model caches at exit.
/// The caches are currently the whisper
/// contexts (see `whisper::release_cache`: ggml-Metal's static destructor SIGABRTs if one is still
/// resident at `exit()`). Registered via `atexit` in `chowder/__init__.py`; without the `audio`
/// feature, worker joining and deferred Python cleanup still run. Tokenizer caches stay resident.
#[pyfunction]
fn release_model_caches(py: Python<'_>) -> PyResult<()> {
    // Keep the entire sequence inside one native call. Returning to Python after the join
    // would deliver a pending SIGINT there and skip cache release (a ggml-Metal exit abort).
    let shutdown_result = pipeline_rt::shutdown_pipeline_workers(py);
    // Consume a signal that arrived during the join before invoking Python finalizers.
    // Preserve its exception until cleanup is done instead of injecting it into a close().
    let signal_result = shutdown_result.and(py.check_signals());
    flush_python_graveyard(py);
    #[cfg(feature = "audio")]
    whisper::release_cache();
    signal_result
}

/// The engine's versioned scoring identity, as the Rust core reports it.
///
/// The `chowder.serve()` capability advertisement needs this string so a client can version its
/// results cache on the semantics the SERVER scored with. Exposing it from the crate keeps one
/// source of truth: there is no Python-side copy that could drift from what actually ran.
#[pyfunction]
fn confidence_method() -> &'static str {
    ai::confidence::confidence_method()
}

/// Canonical Chowder SQL spellings for every field of a materialized Arrow schema, in schema
/// order. `chowder.display()` labels its column headers with these so a notebook table and
/// relation display share the one type formatter behind SQL `DESCRIBE`; there is no Python-side
/// copy of the spelling rules that could drift from what the planner prints.
#[pyfunction]
fn format_sql_types(schema: PySchema) -> Vec<String> {
    schema
        .into_inner()
        .fields()
        .iter()
        .map(|field| sql_types::format_sql_type(field.data_type()))
        .collect()
}

#[pymodule]
#[pyo3(name = "_native")]
fn chowder_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // whisper.cpp and GGML otherwise write every initialization/device diagnostic straight to
    // stderr. Install the severity filter before any context can be constructed; errors remain
    // visible, while CHOWDER_WHISPER_LOGS=1 retains the complete upstream stream.
    #[cfg(feature = "audio")]
    whisper::configure_native_logging();

    // `lib.rs` is the composition root: the neutral runtime learns about PDF-native stages through
    // a resolver callback and never depends on the PDF module tree itself.
    pipeline_rt::register_domain_native_stage_resolver(pdf::parse::stages::native_stage);
    pipeline_rt::register_worker_job_check(pdf::models::pdfium_render::debug_assert_unlocked);
    m.add_class::<PyGenProvider>()?;
    m.add_class::<ScanHints>()?;
    m.add_class::<PyScanProgress>()?;
    m.add_class::<query_cancel::QueryCancelToken>()?;
    m.add_class::<session::QueryExecution>()?;
    m.add_class::<session::QueryPlan>()?;
    m.add_class::<session::ChowderSession>()?;
    m.add_class::<session::MediaFlightTransport>()?;
    m.add_class::<session::NativeFlightConnection>()?;
    m.add_class::<session::DocumentLane>()?;
    m.add_class::<session::MediaFlightExchange>()?;
    m.add_class::<session::QueryStream>()?;
    m.add(
        "QueryCancelledError",
        m.py().get_type::<session::QueryCancelledError>(),
    )?;
    let sql_error = m.py().get_type::<session::SQLError>();
    // A remote server's refusal sets these per instance (see session::error::remote_status_pyerr);
    // every other SQL error reads them as None.
    sql_error.setattr("status", m.py().None())?;
    sql_error.setattr("code", m.py().None())?;
    m.add("SQLError", sql_error)?;
    m.add(
        "SQLPlanningError",
        m.py().get_type::<session::SQLPlanningError>(),
    )?;
    m.add(
        "SQLExecutionError",
        m.py().get_type::<session::SQLExecutionError>(),
    )?;
    // One cross-language authority for the textual Arrow C-stream markers and cooperative poll
    // cadence. Python imports these values; it does not duplicate protocol literals.
    m.add(
        "_QUERY_INTERRUPTED_MARKER",
        query_cancel::INTERRUPTED_MARKER,
    )?;
    m.add("_QUERY_CANCELLED_MARKER", query_cancel::CANCELLED_MARKER)?;
    m.add("_QUERY_CANCEL_POLL_S", query_cancel::POLL_SECONDS)?;
    m.add("_MEDIA_READ_SIZE", flight::media_protocol::READ_SIZE)?;
    m.add("_MEDIA_READAHEAD", flight::media_protocol::READAHEAD)?;
    m.add(
        "_MEDIA_RESULT_CREDITS",
        flight::media_protocol::RESULT_CREDITS,
    )?;
    // The image-preparation policy version joins the local vision model hash in Python.
    m.add("_IMAGE_PREPARATION", ai::image_prep::IMAGE_PREPARATION)?;
    m.add_function(pyo3::wrap_pyfunction!(
        query_cancel::current_execution_id,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        query_cancel::capture_current_cancel_token,
        m
    )?)?;
    m.add_class::<source_progress::QuerySourceProgress>()?;
    m.add_class::<model_manager::PyModelLease>()?;
    m.add_class::<model_manager::PyLocalModelManager>()?;
    m.add(
        "ModelMemoryError",
        m.py().get_type::<model_manager::ModelMemoryError>(),
    )?;
    m.add(
        "UpstreamUnreachableError",
        m.py().get_type::<ai::transport::UpstreamUnreachableError>(),
    )?;
    m.add_class::<remote_source::RemoteSource>()?;
    m.add_class::<source_io::python::ByteSourceHandle>()?;
    m.add_class::<flight::server_python::NativeFlightServer>()?;
    m.add_class::<flight::server_python::NativeMediaExchange>()?;
    m.add_class::<source_stop::SourceStopToken>()?;
    m.add_class::<source_io::python::ByteSourceReader>()?;
    m.add_class::<source_io::python::SourceDigestHandle>()?;
    m.add_class::<media_audio::AudioReader>()?;
    m.add_class::<media_video::VideoReader>()?;
    m.add_class::<media_packet::PacketDecoder>()?;
    m.add_class::<media_packet::PacketFrame>()?;
    m.add(
        "_VideoCodecError",
        m.py().get_type::<media_video::VideoCodecError>(),
    )?;
    m.add_function(wrap_pyfunction!(media_audio::_audio_decoder_identity, m)?)?;
    m.add_function(wrap_pyfunction!(media_video::_video_encoder_identity, m)?)?;
    m.add(
        "_AudioCodecError",
        m.py().get_type::<media_audio::AudioCodecError>(),
    )?;
    // Flight-serving/test seams: each consumes a whole batch with one runtime + reusable HTTP
    // client and bounded ordered concurrency. The SQL operators call the async transports directly.
    m.add_function(pyo3::wrap_pyfunction!(ai::transport::boolean_batch, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ai::transport::embed_batch, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        ai::transport::prompt_list_conformance,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(ai::transport::infer_batch, m)?)?;
    m.add_class::<ai::transport::BatchProgress>()?;
    m.add_class::<ai::transport::AiServingRuntime>()?;
    m.add_class::<ai::served_files::ServedModelFiles>()?;
    m.add_function(pyo3::wrap_pyfunction!(
        ai::transcription::transcribe_openai,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(ai::transcription::plan_speech, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        ai::transcription::transcribe_span,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(confidence_method, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(format_sql_types, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(image_probe::probe_images, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(lockstep_snapshot, m)?)?;
    m.add_class::<result_cache::ResultCache>()?;
    m.add_function(pyo3::wrap_pyfunction!(env_flag_native, m)?)?;
    m.add_class::<row_budget::RowBudget>()?;
    m.add_class::<pdf::models::pdfium_render::PageTextSession>()?;
    m.add_class::<pdf::models::mnn_ocr::MnnOCRRuntime>()?;
    m.add(
        "MnnInferenceError",
        m.py().get_type::<pdf::models::mnn_ocr::MnnInferenceError>(),
    )?;
    m.add_class::<pdf::parse::parse_types::TextToken>()?;
    m.add_class::<pdf::parse::parse_types::TextLine>()?;
    m.add_class::<pdf::parse::parse_types::TableCell>()?;
    m.add_class::<pdf::parse::parse_types::TableGrid>()?;
    m.add_class::<pdf::parse::parse_types::TriageDecision>()?;
    m.add_class::<pdf::parse::parse_types::ImagePayload>()?;
    m.add_class::<pdf::parse::parse_types::LayoutDetection>()?;
    m.add_class::<pdf::parse::parse_types::LayoutResult>()?;
    m.add_class::<pdf::parse::parse_types::TextExtractResult>()?;
    m.add_class::<pdf::parse::parse_types::BitmapRect>()?;
    m.add_class::<pdf::parse::parse_types::BitmapRects>()?;
    m.add_class::<pdf::parse::parse_types::OCRTarget>()?;
    m.add_class::<pdf::parse::parse_types::OCRSpan>()?;
    m.add_class::<pdf::parse::parse_types::OCRResult>()?;
    m.add_class::<pdf::parse::parse_types::TableDetection>()?;
    m.add_class::<pdf::parse::parse_types::TableStructureResult>()?;
    m.add_class::<pdf::parse::parse_types::Page>()?;
    m.add_class::<pdf::parse::parse_types::TokenAssignment>()?;
    m.add_class::<pdf::parse::parse_types::TableContent>()?;
    m.add_class::<pdf::parse::parse_types::ContentBlock>()?;
    m.add_class::<pdf::parse::parse_types::PageResult>()?;
    m.add_class::<pdf::parse::parse_types::DocumentEnvelope>()?;
    m.add_class::<pdf::parse::parse_types::WorkUnit>()?;
    m.add_class::<pdf::parse::parse_types::ErrorEnvelope>()?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::markdown_export::render_page_blocks_native,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::markdown_export::render_block_markdown_native,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::markdown_export::render_document_markdown_native,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_batch::envelope_to_batches,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_batch::native_page_schema,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_render_page,
        m
    )?)?;
    m.add_class::<pdf::models::pdfium_render::PdfiumLockGuard>()?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_image_rects,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_sanitize_text,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_split_pages,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_page_count_path,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_page_count_bytes,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_page_coords,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pdfium_render::pdfium_text_tokens,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::ocr_det::db_postprocess,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::ocr_targets::ocr_target_components,
        m
    )?)?;
    // Test-only: pins the runtime's stream-end-flush semantics. See src/pipeline_rt.rs.
    m.add_function(pyo3::wrap_pyfunction!(pipeline_rt::_test_flush_calls, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::layout_dedupe::dedupe_layout_indices,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::ocr_det::ocr_crop_rotate,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::det::ocr_resize_bounds,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(pdf::models::tatr::tatr_detect, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pdf::models::heron::heron_detect, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::heron::heron_acceleration_status,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        onnx_session::onnx_runtime_status,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::triage::triage_route_batch,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::pil_resize::pil_resize_bilinear,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(pdf::models::ocr_page::ocr_page, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::models::mnn_ocr::mnn_ocr_status,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(pipeline_rt::run_pipeline, m)?)?;
    m.add_class::<pipeline_admission::PipelineAdmission>()?;
    m.add_class::<pipeline_admission::PipelinePermit>()?;
    m.add_class::<pipeline_admission::WorkerSlots>()?;
    m.add_function(pyo3::wrap_pyfunction!(pipeline_rt::run_native_stage, m)?)?;
    m.add_class::<pdf::parse::skeleton::SkeletonBatches>()?;
    m.add_class::<pdf::parse::cache_pass::CacheReplayPass>()?;
    m.add_class::<pdf::parse::parse_feed::ParseUnitFeed>()?;
    m.add_class::<pdf::parse::source_window::DocumentSourceFeed>()?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::source_window::release_document_source,
        m
    )?)?;
    m.add_class::<image_scan::ImageFileScan>()?;
    m.add_class::<pdf::parse::drive_pipeline::DrivePipeline>()?;
    m.add_class::<quota_flush::QuotaFlusher>()?;
    m.add_class::<text_scan::TextLineScan>()?;
    m.add_class::<text_lines::TextLines>()?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::ocr_spans::filter_spans_overlapping_chars,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::ocr_spans::group_spans_into_rows,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(pdf::layout::ocr_spans::px_to_pt, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::ocr_spans::join_text_spans,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::ocr_targeting::all_chars_look_like_overlay,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::ocr_targeting::overlay_is_ocr_readable,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::ocr_targeting::regions_with_text_coverage,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::demote_alphaless_headings,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::demote_sentence_like_headings,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::demote_list_marker_lead_in_headings,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::demote_bare_date_headings,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::demote_table_lead_in_headings,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::demote_colon_terminated_caps_headings,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::drop_orphan_list_marker_blocks,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::demote_code_blocks_with_prose_content,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::split_multi_heading_blocks,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::split_multi_line_page_band_blocks,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::block_passes::merge_page_band_rows,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_score::promote_blocks_to_headings_native,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_geometry::tight_bbox_of_chars,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_geometry::line_style_changed,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_geometry::cluster_lines_to_paragraphs_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_geometry::is_degenerate_bbox,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_geometry::deviation_from_horizontal,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_geometry::is_redundant_to_layout_text,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_partition::partition_chars_by_region,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_partition::partition_spans_by_region,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_partition::count_chars_in_bboxes,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(pdf::layout::bbox::bbox_area, m)?)?;
    m.add(
        "HERON_CENTROID_SLACK_PX",
        pdf::layout::bbox::HERON_CENTROID_SLACK_PX,
    )?;
    m.add_function(pyo3::wrap_pyfunction!(pdf::layout::bbox::bbox_overlap, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::bbox::contains_centroid_of,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::bbox::is_covered_by_layout_union,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::parse_cache::sha256_of_file,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::parse_cache::sha256_of_bytes,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::parse_cache::is_sha256_hex,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        model_manager::llama_server_looks_like_oom,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        model_manager::llama_server_build,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(media_grid::window_count, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(media_grid::grid_index_span, m)?)?;
    m.add_class::<media_grid::AudioWindows>()?;
    m.add_function(pyo3::wrap_pyfunction!(media_grid::audio_windows, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pushdown_bounds::grid_bounds, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pushdown_bounds::size_bounds, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        image_scan::_test_image_files_read,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        image_scan::_test_image_tasks_in_flight,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::boilerplate::demote_boilerplate,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_numbered_section_heading,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_sentence_like,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_overlong_heading,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_lead_in_sentence,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_heading_like_line,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_bare_date,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_short_all_caps,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_is_latin_dominant,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::heading_text::ht_alpha_word_ratio,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::reading_order::order_blocks_native,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::text_lines::detect_text_lines_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::table_content_from_text,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::table_content_from_ocr,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::table_content_from_column_separators,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::rescue_overmerged_text_lines_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::derive_column_separators_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::validate_column_separators_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::merge_text_lines_by_stream_order_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::merge_text_lines_by_tatr_rows_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::rescue_undersegmented_merged_lines_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::snap_lines_to_tatr_bands_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::build_grid_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::assign_text_to_grid_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::region_text::remap_symbol_font_text_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::assign_ocr_tokens_to_grid_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::assign_grid_indices,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::table::pipeline::absorb_marker_only_rows_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::segmentation::partition_by_y_gaps_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::segmentation::partition_by_x_gaps_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::layout::segmentation::split_chars_into_cells_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::orphans::orphan_band_is_table_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::orphans::orphan_band_table_block_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::orphans::build_orphan_text_block_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::orphans::recover_orphans_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::parse::page_geometry::has_minimum_readable_chars,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::rotated::partition_rotated_chars_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::rotated::rotated_char_runs_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::rotated::build_rotated_text_blocks_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::blocks::build_blocks_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::blocks::normalize_blocks_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::blocks::ocr_rows_for_region_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::blocks::group_ocr_spans_into_rows_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::blocks::orphan_ocr_span_blocks_py,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        pdf::assembly::blocks::normalize_block_passes,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(release_model_caches, m)?)?;
    m.add_class::<pipeline_rt::PythonWorkerHandle>()?;
    m.add_function(pyo3::wrap_pyfunction!(pipeline_rt::start_python_worker, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(flight::flight_wire_version, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        flight::data_lease::data_lease_identity,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        onnx_session::onnx_runtime_identity,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        onnx_session::configure_onnx_runtime_library,
        m
    )?)?;
    // `read_videos` audio transcription (16 kHz mono f32 → timestamped segments), GIL-free. Present
    // only when built with the `audio` feature; the Python producer raises a clear error otherwise.
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(whisper::transcribe, m)?)?;
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(
        whisper::native_media_window_supported,
        m
    )?)?;
    #[cfg(feature = "audio")]
    m.add_class::<whisper::NativeMediaSession>()?;
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(whisper::whisper_model_resident, m)?)?;
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(whisper::preload_whisper_model, m)?)?;
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(
        whisper::configure_whisper_runtime,
        m
    )?)?;
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(
        whisper::whisper_runtime_identity,
        m
    )?)?;
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(whisper::whisper_runtime_status, m)?)?;
    #[cfg(feature = "audio")]
    m.add_function(pyo3::wrap_pyfunction!(
        whisper::remote_whisper_capability,
        m
    )?)?;
    Ok(())
}
