//! PDF implementations of the domain-neutral native-stage contract.
//!
//! Python declares the DAG and selects a native implementation with __native_stage__;
//! lib.rs registers this module's resolver. Each worker exclusively owns mutable stage
//! state while the runtime owns cancellation, backpressure and end-of-stream routing.
//!
//! [`NativeStage::accept`] consumes one carrier; [`NativeStage::poll`] drains its output.
//! Pulling bounds explode memory to a chunk and works both for flume and a caller-thread
//! Python iterator without an extra thread that would lose caller context.
//!
//! [`NativeStage::flush`] drains buffered state at clean end-of-stream. Never flush after
//! cancellation or a stage error: that could expose incomplete parents as successful output.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use pyo3::prelude::*;

use crate::pdf::parse::parse_types::{DetachedException, ErrorEnvelope, PageResult, WorkUnit};
use crate::pdf::parse::source_window::{
    SourceCredit, SourceOutputs, SourceScope, SourceWork, SOURCE_RESULT_KEY, SOURCE_WORK_KEY,
};
use crate::pipeline_rt::{NativeStage, Routed};

/// Output a stage has produced and the driver has not pulled yet.
///
/// Every stage but the explode produces a small, already-known set per carrier, so they compute in
/// `accept`, park it here, and let `poll` hand it over one at a time. Bounded by construction: the
/// 1:1 stages park exactly one carrier, the reducer at most one per input plus its end-of-stream
/// backlog (which it is already holding in memory anyway).
#[derive(Default)]
struct Queued(std::collections::VecDeque<Routed>);

impl Queued {
    fn push(&mut self, routed: Routed) {
        self.0.push_back(routed);
    }
    fn take(&mut self) -> Option<Routed> {
        self.0.pop_front()
    }
}

/// True if `item` is an `ErrorEnvelope` — the pass-through case every stage shares.
fn is_error_envelope(item: &Bound<'_, PyAny>) -> bool {
    item.is_instance_of::<ErrorEnvelope>()
}

/// Page isolation must not turn query cancellation or Python control flow into data.
fn is_control_flow_error(py: Python<'_>, error: &PyErr) -> bool {
    crate::query_cancel::PythonCancellation::from_pyerr(py, error).is_some()
        || !error.is_instance_of::<pyo3::exceptions::PyException>(py)
}

/// Managed-model resolution is a process/query capability failure, not malformed row data. Keep
/// these exceptions outside the page-isolation envelope so the caller sees the actionable download,
/// authentication, or integrity diagnostic and the pipeline cancels its remaining work.
fn is_model_artifact_error(py: Python<'_>, error: &PyErr) -> PyResult<bool> {
    let kind = py
        .import(crate::python_bridge::model_download::MODULE)?
        .getattr(crate::python_bridge::model_download::MODEL_ARTIFACT_ERROR)?;
    error.value(py).is_instance(&kind)
}

/// `EmptyPageStage` — wrap an EMPTY-routed page as a `PageResult` with no content.
///
/// The page was classified EMPTY by triage (zero pdfium content objects), so there is nothing to
/// render, lay out, or OCR. It still has to FLOW: the reducer counts it, so the assembled envelope
/// reports an accurate `page_count` and `env.pages[i]` stays the i-th page of the source.
struct EmptyPageStage {
    worker_id: String,
    out: Queued,
}

impl NativeStage for EmptyPageStage {
    fn poll(&mut self, _py: Python<'_>) -> PyResult<Option<Routed>> {
        Ok(self.out.take())
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if is_error_envelope(item) {
            self.out.push((None, item.clone().unbind()));
            return Ok(());
        }
        let unit = item.cast::<WorkUnit>()?;
        // An EMPTY page is this session's last user: release the held pdfium document now.
        if let Some(session) = unit.get().metadata.bind(py).get_item("page_session")? {
            session.call_method0("close")?;
        }
        let result = PageResult {
            content: crate::pdf::parse::parse_types::Seq::empty(),
            route: "EMPTY".to_string(),
            error: None,
            worker_id: self.worker_id.clone(),
            elapsed_s: 0.0,
            page_width_px: 0,
            page_height_px: 0,
            render_dpi: 0.0,
            n_chars_in_page: 0,
            n_chars_assigned: 0,
            n_chars_unassigned: 0,
        };
        // Replace the payload while preserving all carrier identity and metadata.
        let u = unit.get();
        let out = Py::new(
            py,
            WorkUnit {
                payload: Py::new(py, result)?.into_any(),
                parent_id: u.parent_id.clone(),
                sequence: u.sequence,
                total_in_parent: u.total_in_parent,
                metadata: u.metadata.clone_ref(py),
                unit_id: u.unit_id.clone(),
            },
        )?;
        self.out.push((None, out.into_any()));
        Ok(())
    }
}

/// `PageRouterStage` — route each page by its triage label.
///
/// A page whose `metadata["triage"]` is missing or not a `TriageDecision` is a programmer error
/// (upstream must be TriageStage), so it goes to the error channel rather than being misrouted
/// silently.
///
/// SCAN routes to HYBRID deliberately: the HYBRID path already runs layout plus targeted OCR per
/// region, which is what a scan needs — region-aware structured extraction instead of a full-page
/// OCR shortcut, at the cost of ~200-500 ms of layout. SCAN stays a useful telemetry label; it just
/// isn't a separate route.
struct PageRouterStage {
    stage_name: String,
    out: Queued,
}

impl NativeStage for PageRouterStage {
    fn poll(&mut self, _py: Python<'_>) -> PyResult<Option<Routed>> {
        Ok(self.out.take())
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if is_error_envelope(item) {
            self.out.push((Some("error"), item.clone().unbind()));
            return Ok(());
        }
        let unit = item.cast::<WorkUnit>()?;
        let decision = unit.get().metadata.bind(py).get_item("triage")?;
        let label = match decision.as_ref().map(|d| d.getattr("label")) {
            Some(Ok(l)) => l,
            _ => {
                let exc = pyo3::exceptions::PyRuntimeError::new_err(
                    "PageRouterStage: WorkUnit.metadata['triage'] is missing or not a \
                     TriageDecision; upstream must be TriageStage.",
                );
                let env = Py::new(
                    py,
                    ErrorEnvelope {
                        item: item.clone().unbind(),
                        exception: DetachedException::new(exc.value(py).clone().into_any())?,
                        stage_name: self.stage_name.clone(),
                    },
                )?;
                self.out.push((Some("error"), env.into_any()));
                return Ok(());
            }
        };
        let name: String = label.getattr("value").and_then(|v| v.extract())?;
        let channel = match name.as_str() {
            "FAST" => "fast",
            "EMPTY" => "empty",
            _ => "hybrid",
        };
        self.out.push((Some(channel), item.clone().unbind()));
        Ok(())
    }
}

/// A per-page SENSOR stage: read the page bytes off the carrier's metadata, run one pure
/// extraction, stamp the result back onto the metadata.
///
/// `TextExtractStage` and `BitmapRectsStage` are the same stage with a different extraction and a
/// different metadata key — so they are one implementation parameterized by those two, rather than
/// two copies of an error-handling contract that is easy to get subtly wrong (and was: inverting
/// the two failure kinds below is how one bad page took down a whole run earlier in this phase).
struct SensorStage {
    /// Metadata key holding the single-page PDF bytes.
    pdf_bytes_key: String,
    /// Metadata key the result is stamped onto.
    out_key: &'static str,
    /// The pure extraction: `module.func(pdf_bytes, dpi=...)`.
    module: &'static str,
    func: &'static str,
    stage_name: String,
    out: Queued,
}

impl NativeStage for SensorStage {
    fn poll(&mut self, _py: Python<'_>) -> PyResult<Option<Routed>> {
        Ok(self.out.take())
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if is_error_envelope(item) {
            self.out.push((None, item.clone().unbind()));
            return Ok(());
        }
        let unit = item.cast::<WorkUnit>()?;
        let u = unit.get();
        let meta = u.metadata.bind(py);

        // A missing/wrong-typed bytes key is a pipeline-WIRING bug (RenderStage must populate it),
        // so it PROPAGATES. A corrupt page is a per-item data failure, so it becomes an
        // ErrorEnvelope and the stream continues. Two different failures, two different fates —
        // the split the Python stages draw with a deliberately narrow `except PdfiumError`.
        let raw = meta.get_item(&self.pdf_bytes_key)?;
        let Some(pdf_bytes) = raw.as_ref().and_then(|b| b.extract::<Vec<u8>>().ok()) else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "{}: WorkUnit.metadata[{:?}] missing or wrong type. RenderStage (or equivalent) \
                 must populate it with single-page PDF bytes.",
                self.stage_name, self.pdf_bytes_key
            )));
        };
        let dpi: f64 = match meta.get_item("render_dpi")? {
            Some(v) => v.extract().unwrap_or(144.0),
            None => 144.0,
        };

        let session = meta.get_item("page_session")?;
        let result = match self.extract(py, &pdf_bytes, dpi, session) {
            Ok(r) => r,
            Err(err) if is_control_flow_error(py, &err) => return Err(err),
            Err(err) => {
                let env = Py::new(
                    py,
                    ErrorEnvelope {
                        item: item.clone().unbind(),
                        exception: DetachedException::new(err.value(py).clone().into_any())?,
                        stage_name: self.stage_name.clone(),
                    },
                )?;
                self.out.push((None, env.into_any()));
                return Ok(());
            }
        };

        let new_meta = meta.copy()?;
        new_meta.set_item(self.out_key, result)?;
        let out = Py::new(
            py,
            WorkUnit {
                payload: u.payload.clone_ref(py),
                parent_id: u.parent_id.clone(),
                sequence: u.sequence,
                total_in_parent: u.total_in_parent,
                metadata: new_meta.unbind(),
                unit_id: u.unit_id.clone(),
            },
        )?;
        self.out.push((None, out.into_any()));
        Ok(())
    }
}

impl SensorStage {
    /// Invoke extraction through the Python stage callback, keeping wrapper/orchestration
    /// ownership in Python while character walking, coordinate projection and extraction
    /// compute use the shared native implementations.
    fn extract<'py>(
        &self,
        py: Python<'py>,
        pdf_bytes: &[u8],
        dpi: f64,
        session: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("dpi", dpi)?;
        if let Some(session) = session {
            kwargs.set_item("session", session)?;
        }
        py.import(self.module)?.call_method(
            self.func,
            (pyo3::types::PyBytes::new(py, pdf_bytes),),
            Some(&kwargs),
        )
    }
}

/// `FastParseStage` — the FAST route's whole parse: single-page PDF bytes to `ContentBlock`s in
/// reading order, plus the page's real render-pixel geometry.
///
/// FAST computes the same CropBox x scale geometry HYBRID gets from its raster, so the doc-level
/// passes (boilerplate banding) run on the TRUE ruler on both routes rather than a
/// max-block-bottom estimate.
///
/// The error catch here is deliberately BROAD, unlike the sensors': `_extract_content_blocks` is a
/// whole chowder-owned subsystem (char walk -> reading order -> the normalize_blocks chain), so this
/// is the engine's per-item contract — one pathological page is isolated instead of killing a
/// 200-page parse. It is not the masking pattern: the exception is RECORDED on the envelope, so a
/// systemic drift surfaces as all-error output rather than silently empty pages.
struct FastParseStage {
    worker_id: String,
    stage_name: String,
    dpi: f64,
    config: Py<PyAny>,
    out: Queued,
}

type FastPageExtract = (Vec<Py<PyAny>>, i64, i64, i64, i64, i64);

fn extract_fast_page(parsed: &Bound<'_, PyAny>) -> PyResult<FastPageExtract> {
    Ok((
        parsed.getattr("blocks")?.extract()?,
        parsed.getattr("page_w_px")?.extract()?,
        parsed.getattr("page_h_px")?.extract()?,
        parsed.getattr("n_chars_in_page")?.extract()?,
        parsed.getattr("n_chars_assigned")?.extract()?,
        parsed.getattr("n_chars_unassigned")?.extract()?,
    ))
}

impl NativeStage for FastParseStage {
    fn poll(&mut self, _py: Python<'_>) -> PyResult<Option<Routed>> {
        Ok(self.out.take())
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if is_error_envelope(item) {
            self.out.push((None, item.clone().unbind()));
            return Ok(());
        }
        let unit = item.cast::<WorkUnit>()?;
        let started = std::time::Instant::now();
        let parsed = py
            .import(crate::python_bridge::fast_parse::MODULE)?
            .call_method(
                crate::python_bridge::fast_parse::EXTRACT_CONTENT_BLOCKS,
                (unit.get().payload.bind(py), self.config.bind(py)),
                Some(&{
                    let kwargs = pyo3::types::PyDict::new(py);
                    if let Some(session) = unit.get().metadata.bind(py).get_item("page_session")? {
                        kwargs.set_item("session", session)?;
                    }
                    kwargs
                }),
            )
            .and_then(|parsed| extract_fast_page(&parsed));
        let parsed = match parsed {
            Ok(v) => v,
            Err(err) if is_control_flow_error(py, &err) => return Err(err),
            Err(err) => {
                let env = Py::new(
                    py,
                    ErrorEnvelope {
                        item: item.clone().unbind(),
                        exception: DetachedException::new(err.value(py).clone().into_any())?,
                        stage_name: self.stage_name.clone(),
                    },
                )?;
                self.out.push((None, env.into_any()));
                return Ok(());
            }
        };
        let (blocks, page_w_px, page_h_px, n_chars_in_page, n_chars_assigned, n_chars_unassigned) =
            parsed;
        let elapsed = started.elapsed().as_secs_f64();

        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("content", blocks)?;
        kwargs.set_item("route", "FAST")?;
        kwargs.set_item("worker_id", &self.worker_id)?;
        kwargs.set_item("elapsed_s", elapsed)?;
        kwargs.set_item("page_width_px", page_w_px)?;
        kwargs.set_item("page_height_px", page_h_px)?;
        kwargs.set_item("render_dpi", self.dpi)?;
        kwargs.set_item("n_chars_in_page", n_chars_in_page)?;
        kwargs.set_item("n_chars_assigned", n_chars_assigned)?;
        kwargs.set_item("n_chars_unassigned", n_chars_unassigned)?;
        let result = py
            .import(crate::python_bridge::pdf_types::MODULE)?
            .getattr(crate::python_bridge::pdf_types::PAGE_RESULT)?
            .call((), Some(&kwargs))?;

        let u = unit.get();
        let out = Py::new(
            py,
            WorkUnit {
                payload: result.unbind(),
                parent_id: u.parent_id.clone(),
                sequence: u.sequence,
                total_in_parent: u.total_in_parent,
                metadata: u.metadata.clone_ref(py),
                unit_id: u.unit_id.clone(),
            },
        )?;
        self.out.push((None, out.into_any()));
        Ok(())
    }
}

/// The stage's configured metadata key for the page bytes, or the shared default.
fn pdf_bytes_key(config: Option<&Bound<'_, PyAny>>) -> String {
    config
        .and_then(|c| c.getattr("pdf_bytes_metadata_key").ok())
        .and_then(|v| v.extract().ok())
        .unwrap_or_else(|| "page_pdf_bytes".to_string())
}

/// Resolve a stage's `__native_stage__` name to its implementation.
///
/// `stage` is the Python Stage object. Native implementations retain callbacks for Python
/// wrapper/orchestration policy; model inference, preprocessing and geometry use native cores.
pub(crate) fn native_stage(
    name: &str,
    stage_name: &str,
    config: Option<&Bound<'_, PyAny>>,
    stage: &Bound<'_, PyAny>,
) -> Option<Box<dyn NativeStage>> {
    match name {
        "ocr" => Some(Box::new(PayloadMapStage {
            stage: stage.clone().unbind(),
            method: "_run_ocr",
            stage_name: stage_name.to_string(),
            out: Queued::default(),
        })),
        "triage" => Some(Box::new(TriageStage {
            stage: stage.clone().unbind(),
            stage_name: stage_name.to_string(),
            batch_size: config
                .and_then(|c| c.getattr("batch_size").ok())
                .and_then(|v| v.extract().ok())
                .unwrap_or(32),
            threshold: stage
                .getattr("_threshold")
                .and_then(|v| v.extract())
                .unwrap_or(0.5),
            model_version: stage
                .getattr("_model_version")
                .and_then(|v| v.extract())
                .ok(),
            batch: Vec::new(),
            out: Queued::default(),
        })),
        "empty_page" => Some(Box::new(EmptyPageStage {
            worker_id: format!("empty-{stage_name}"),
            out: Queued::default(),
        })),
        "page_router" => Some(Box::new(PageRouterStage {
            stage_name: stage_name.to_string(),
            out: Queued::default(),
        })),
        "text_extract" => Some(Box::new(SensorStage {
            pdf_bytes_key: pdf_bytes_key(config),
            out_key: "text_extract",
            module: "chowder.pdf.stages.text_extract",
            func: "_extract_text",
            stage_name: stage_name.to_string(),
            out: Queued::default(),
        })),
        "reduce" => Some(Box::new(ReducerStage {
            docs: std::collections::HashMap::new(),
            order: Vec::new(),
            completed: std::collections::HashSet::new(),
            completed_fifo: std::collections::VecDeque::new(),
            window: crate::config::env_usize("CHOWDER_REDUCER_DEDUP_WINDOW", 8192),
            out: Queued::default(),
            pending_flush: std::collections::VecDeque::new(),
            source_scope: None,
            outputs: std::collections::HashMap::new(),
        })),
        "fast_parse" => Some(Box::new(FastParseStage {
            worker_id: format!("fast-{stage_name}"),
            stage_name: stage_name.to_string(),
            dpi: config
                .and_then(|c| c.getattr("dpi").ok())
                .and_then(|v| v.extract().ok())
                .unwrap_or(144.0),
            config: config?.clone().unbind(),
            out: Queued::default(),
        })),
        "bitmap_rects" => Some(Box::new(SensorStage {
            pdf_bytes_key: pdf_bytes_key(config),
            out_key: "bitmap_rects",
            module: "chowder.pdf.stages.bitmap_rects",
            func: "_extract_bitmap_rects",
            stage_name: stage_name.to_string(),
            out: Queued::default(),
        })),
        "decompose" => Some(Box::new(crate::pdf::parse::decompose::DecomposeStage::new(
            stage_name.to_string(),
        ))),
        _ => None,
    }
}

/// Replace the carrier's PAYLOAD with the result of one Python method on the stage.
///
/// The catch is deliberately BROAD, unlike the pdfium sensors': the method behind it is a whole
/// chowder-owned subsystem (OCR: letterbox -> detect -> recognize -> un-pad), so this is the engine's
/// per-item contract — one pathological page is isolated instead of killing a 200-page parse. It is
/// not the masking pattern: the exception is RECORDED on the envelope, so a systemic drift surfaces
/// as all-error output rather than silently empty pages.
struct PayloadMapStage {
    stage: Py<PyAny>,
    /// The stage method taking the payload and returning the new one.
    method: &'static str,
    stage_name: String,
    out: Queued,
}

impl NativeStage for PayloadMapStage {
    fn poll(&mut self, _py: Python<'_>) -> PyResult<Option<Routed>> {
        Ok(self.out.take())
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if is_error_envelope(item) {
            self.out.push((None, item.clone().unbind()));
            return Ok(());
        }
        let unit = item.cast::<WorkUnit>()?;
        let payload = unit.get().payload.bind(py).clone();
        let mapped = match self.stage.bind(py).call_method1(self.method, (payload,)) {
            Ok(v) => v,
            Err(err) if is_control_flow_error(py, &err) => return Err(err),
            Err(err) if is_model_artifact_error(py, &err)? => return Err(err),
            Err(err) => {
                let env = Py::new(
                    py,
                    ErrorEnvelope {
                        item: item.clone().unbind(),
                        exception: DetachedException::new(err.value(py).clone().into_any())?,
                        stage_name: self.stage_name.clone(),
                    },
                )?;
                self.out.push((None, env.into_any()));
                return Ok(());
            }
        };
        let u = unit.get();
        let out = Py::new(
            py,
            WorkUnit {
                payload: mapped.unbind(),
                parent_id: u.parent_id.clone(),
                sequence: u.sequence,
                total_in_parent: u.total_in_parent,
                metadata: u.metadata.clone_ref(py),
                unit_id: u.unit_id.clone(),
            },
        )?;
        self.out.push((None, out.into_any()));
        Ok(())
    }
}

/// `TriageStage` — classify each page FAST vs HYBRID, batching the CNN.
///
/// The fold, not the model: pages the cheap pdfium pre-check defers are buffered until
/// `batch_size` of them accumulate, because the CNN costs ~3 ms/image at batch 1 and ~0.3 ms at
/// batch 32. Everything that must keep its stream position — an `ErrorEnvelope`, a committed
/// pre-check decision, end of stream — FLUSHES the pending batch first, so batching never reorders
/// the stream.
///
/// Python stage callbacks retain orchestration/policy while pdfium work, tensor preprocessing
/// and model inference run through the shared native implementations.
struct TriageStage {
    stage: Py<PyAny>,
    stage_name: String,
    batch_size: usize,
    threshold: f64,
    model_version: Option<String>,
    /// Pages awaiting the CNN: the carrier and its preprocessed thumbnail.
    batch: Vec<(Py<PyAny>, Py<PyAny>)>,
    out: Queued,
}

impl TriageStage {
    /// Rebuild `unit` with `decision` stamped on a copy of its metadata, preserving identity.
    fn with_decision(
        &self,
        py: Python<'_>,
        unit: &Bound<'_, PyAny>,
        decision: Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let u = unit.cast::<WorkUnit>()?;
        let u = u.get();
        let meta = u.metadata.bind(py).copy()?;
        meta.set_item("triage", decision)?;
        Ok(Py::new(
            py,
            WorkUnit {
                payload: u.payload.clone_ref(py),
                parent_id: u.parent_id.clone(),
                sequence: u.sequence,
                total_in_parent: u.total_in_parent,
                metadata: meta.unbind(),
                unit_id: u.unit_id.clone(),
            },
        )?
        .into_any())
    }

    /// Run the CNN on everything buffered and queue one output per page.
    ///
    /// A session-level failure can't be attributed to one page, so the WHOLE batch is enveloped
    /// with the exception recorded — not masked. The catch is deliberately broad for the reason the
    /// Python carried: onnxruntime exposes no public exception base, and numpy-stack + session.run
    /// is a chowder-owned subsystem rather than a bare third-party call.
    fn run_batch(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let batch = std::mem::take(&mut self.batch);
        let arrs: Vec<Py<PyAny>> = batch.iter().map(|(_, a)| a.clone_ref(py)).collect();
        let probs: Vec<f64> = match self
            .stage
            .bind(py)
            .call_method1("_infer_batch", (arrs,))
            .and_then(|v| v.extract())
        {
            Ok(p) => p,
            Err(err) if is_control_flow_error(py, &err) => return Err(err),
            Err(err) => {
                let exception = err.value(py).clone().unbind().into_any();
                for (unit, _) in batch {
                    let env = Py::new(
                        py,
                        ErrorEnvelope {
                            item: unit,
                            exception: DetachedException::new(exception.bind(py).clone())?,
                            stage_name: self.stage_name.clone(),
                        },
                    )?;
                    self.out.push((None, env.into_any()));
                }
                return Ok(());
            }
        };
        if probs.len() != batch.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "TriageStage._infer_batch returned {} probabilities for {} pages",
                probs.len(),
                batch.len()
            )));
        }

        let types = py.import(crate::python_bridge::pdf_types::MODULE)?;
        let page_class = types.getattr(crate::python_bridge::pdf_types::PAGE_CLASS)?;
        let (hybrid, fast) = (page_class.getattr("HYBRID")?, page_class.getattr("FAST")?);
        for ((unit, _), prob) in batch.into_iter().zip(probs) {
            let label = if prob > self.threshold {
                &hybrid
            } else {
                &fast
            };
            let decision = Py::new(
                py,
                crate::pdf::parse::parse_types::TriageDecision {
                    label: label.clone().unbind(),
                    source: "cnn".to_string(),
                    routing_prob: Some(prob),
                    threshold: Some(self.threshold),
                    model_version: self.model_version.clone(),
                },
            )?;
            let out = self.with_decision(py, unit.bind(py), decision.into_bound(py).into_any())?;
            self.out.push((None, out));
        }
        Ok(())
    }
}

impl NativeStage for TriageStage {
    fn idle_timeout(&self) -> Option<std::time::Duration> {
        // Keep nearby pages together, but never require another admitted source
        // to finish this source's CNN work. This affects batch formation only;
        // source admission, native model limits and EOS remain runtime-owned.
        (!self.batch.is_empty()).then_some(crate::pipeline_rt::PENDING_WORK_POLL)
    }

    fn flush_pending(&mut self, py: Python<'_>) -> PyResult<()> {
        self.run_batch(py)
    }

    fn poll(&mut self, _py: Python<'_>) -> PyResult<Option<Routed>> {
        Ok(self.out.take())
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if is_error_envelope(item) {
            // Flush before forwarding, so the envelope keeps its stream position.
            self.run_batch(py)?;
            self.out.push((None, item.clone().unbind()));
            return Ok(());
        }
        let unit = item.cast::<WorkUnit>()?;
        // Probe via the shared page session; committed EMPTY/SCAN decisions avoid CNN work.
        // A render-pool worker can reload page bytes for the thumbnail.
        let classified = self.stage.bind(py).call_method1(
            "_classify_or_render",
            (unit.get().payload.bind(py), unit.get().metadata.bind(py)),
        );
        // `_classify_or_render` returns `(decision_or_thumbnail, page_session)`: the page it opened
        // for the probe stays open and rides the unit's metadata so render, text extraction,
        // bitmap rects, and assembly (or fast parse) reuse it in-process. Render-pool workers can load their own page bytes.
        let classified = classified.and_then(|pair| {
            let (result, session): (Bound<'py, PyAny>, Bound<'py, PyAny>) = pair.extract()?;
            unit.get()
                .metadata
                .bind(py)
                .set_item("page_session", session)?;
            Ok(result)
        });
        let result = match classified {
            Ok(r) => r,
            // A corrupt page is a per-item data failure. Narrow (bug #36): an AttributeError-class
            // pdfium API drift must surface loudly instead of masking as a dead page.
            Err(err) if crate::pdf::parse::decompose::is_pdfium_error(py, &err) => {
                self.run_batch(py)?;
                let env = Py::new(
                    py,
                    ErrorEnvelope {
                        item: item.clone().unbind(),
                        exception: DetachedException::new(err.value(py).clone().into_any())?,
                        stage_name: self.stage_name.clone(),
                    },
                )?;
                self.out.push((None, env.into_any()));
                return Ok(());
            }
            Err(err) => return Err(err),
        };

        if result.is_instance_of::<crate::pdf::parse::parse_types::TriageDecision>() {
            // The pre-check committed; flush the in-flight batch first so per-page order holds.
            self.run_batch(py)?;
            let out = self.with_decision(py, item, result)?;
            self.out.push((None, out));
            return Ok(());
        }

        // Defer to the CNN: normalize the thumbnail now, queue for batched inference.
        let arr = self.stage.bind(py).call_method1("_preprocess", (result,))?;
        self.batch.push((item.clone().unbind(), arr.unbind()));
        if self.batch.len() >= self.batch_size {
            self.run_batch(py)?;
        }
        Ok(())
    }

    fn flush(&mut self, py: Python<'_>) -> PyResult<()> {
        self.run_batch(py)
    }
}

/// Per-document state the reducer accumulates until a document's page fence is reached.
struct DocState {
    /// Successful `PageResult`s by sequence.
    pages: std::collections::HashMap<i64, Py<PyAny>>,
    /// Every sequence ACCOUNTED FOR — arrived OR errored — so a doc emits as soon as all its pages
    /// are resolved one way or the other, not only when they all succeeded.
    seen: std::collections::HashSet<i64>,
    /// The recorded exception message for each sequence that ERRORED, published on its backfilled
    /// placeholder as `metadata['error']`.
    errors: std::collections::HashMap<i64, String>,
    /// The shard's page fence (`total_in_parent`).
    total: i64,
    /// Shard anchoring: `(page_offset, pages_total, source_unit_id, shard_index)`.
    anchors: (i64, Option<i64>, Option<String>, Option<i64>),
    /// A LIMIT-truncated explode.
    truncated: bool,
    /// Admission/result ownership, without retaining the processing token. Otherwise a missing
    /// page would prevent the very source-completion signal that finalizes this state.
    source: Option<(String, Arc<SourceCredit>)>,
}

/// A document-level failure (an unopened source) is its source's only output. Re-carry it so the
/// consumer holds the source's result token instead of its processing token: consuming the
/// envelope then returns the slot, as consuming a document's envelope does, even if the original
/// carrier is still referenced somewhere.
fn source_failure(py: Python<'_>, env: &Bound<'_, ErrorEnvelope>) -> PyResult<Py<PyAny>> {
    let envelope = env.get();
    let Ok(failed) = envelope.item.bind(py).cast::<WorkUnit>() else {
        return Ok(env.clone().unbind().into_any());
    };
    let unit = failed.get();
    let Some(work) = unit.metadata.bind(py).get_item(SOURCE_WORK_KEY)? else {
        return Ok(env.clone().unbind().into_any());
    };
    let credit = work.cast::<SourceWork>()?.get().credit.clone();
    let metadata = unit.metadata.bind(py).copy()?;
    metadata.del_item(SOURCE_WORK_KEY)?;
    metadata.set_item(
        SOURCE_RESULT_KEY,
        Py::new(py, SourceOutputs::new(credit).emitted(1))?,
    )?;
    let item = Py::new(
        py,
        WorkUnit {
            payload: unit.payload.clone_ref(py),
            parent_id: unit.parent_id.clone(),
            sequence: unit.sequence,
            total_in_parent: unit.total_in_parent,
            metadata: metadata.unbind(),
            unit_id: unit.unit_id.clone(),
        },
    )?;
    Ok(Py::new(
        py,
        ErrorEnvelope {
            item: item.into_any(),
            exception: DetachedException::new(envelope.exception.bind(py).clone())?,
            stage_name: envelope.stage_name.clone(),
        },
    )?
    .into_any())
}

/// Stamped by decompose: how many shard documents a source was split into.
const DOC_SHARDS_KEY: &str = "doc_shards";

/// `ReducerStage` folds PageResult units into DocumentEnvelope per parent/shard.
/// Buffers by parent, emits completed fences, and flushes remaining units at finish.
/// Missing sequences within a completed unit receive flagged placeholders. Page-count equality
/// applies to a complete, uncapped, unfiltered source scan, not every LIMIT/page-capped scan.
struct ReducerStage {
    docs: std::collections::HashMap<String, DocState>,
    /// Insertion order of `docs`, because the stream-end flush walks them in that order (Python
    /// dicts preserve insertion order, and the emitted document order is observable).
    order: Vec<String>,
    /// Guards a LATE or duplicate page arriving after its doc emitted. BOUNDED to a FIFO window:
    /// an unbounded set here is one entry per DOCUMENT for the life of a glob (~500 MB over a
    /// 10M-doc corpus). A doc's pages complete within the pipeline's bounded in-flight window, and
    /// chowder's pipeline is exactly-once, so this is pure defense and safe to bound.
    completed: std::collections::HashSet<String>,
    completed_fifo: std::collections::VecDeque<String>,
    window: usize,
    out: Queued,
    /// Doc ids still to release at end of stream, pulled one per `poll`.
    pending_flush: std::collections::VecDeque<String>,
    source_scope: Option<Arc<SourceScope>>,
    /// Each admitted source's output carriers and the shard count it decomposed into, until no
    /// further output of it can follow. Its slot returns when the last output is consumed.
    outputs: std::collections::HashMap<String, (Arc<SourceOutputs>, i64)>,
}

impl ReducerStage {
    fn mark_completed(&mut self, doc_id: &str) {
        self.completed.insert(doc_id.to_string());
        self.completed_fifo.push_back(doc_id.to_string());
        if self.completed_fifo.len() > self.window {
            if let Some(old) = self.completed_fifo.pop_front() {
                self.completed.remove(&old);
            }
        }
    }

    /// Register a doc's fence + anchors on first sight (later units must not overwrite them).
    fn register(
        &mut self,
        doc_id: &str,
        total: i64,
        meta: &Bound<'_, pyo3::types::PyDict>,
    ) -> PyResult<()> {
        let truncated = meta
            .get_item("explode_truncated")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false);
        if let Some(state) = self.docs.get_mut(doc_id) {
            state.truncated |= truncated;
            return Ok(());
        }
        let get_i = |k: &str| -> Option<i64> {
            meta.get_item(k)
                .ok()
                .flatten()
                .and_then(|v| v.extract().ok())
        };
        let get_s = |k: &str| -> Option<String> {
            meta.get_item(k)
                .ok()
                .flatten()
                .and_then(|v| v.extract().ok())
        };
        let source = if let Some(work) = meta.get_item(SOURCE_WORK_KEY)? {
            let work = work.cast::<SourceWork>()?.get();
            if let Some(scope) = &self.source_scope {
                if !Arc::ptr_eq(scope, &work.scope) {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "one document pipeline cannot mix source-admission scopes",
                    ));
                }
            } else {
                self.source_scope = Some(work.scope.clone());
            }
            work.observed.store(true, Ordering::Release);
            let shards = get_i(DOC_SHARDS_KEY).unwrap_or(1).max(1);
            self.outputs
                .entry(work.source_id.clone())
                .or_insert_with(|| (SourceOutputs::new(work.credit.clone()), shards));
            Some((work.source_id.clone(), work.credit.clone()))
        } else {
            None
        };
        self.docs.insert(
            doc_id.to_string(),
            DocState {
                pages: std::collections::HashMap::new(),
                seen: std::collections::HashSet::new(),
                errors: std::collections::HashMap::new(),
                total,
                anchors: (
                    get_i("shard_page_offset").unwrap_or(0),
                    get_i("doc_pages_total"),
                    get_s("doc_unit_id"),
                    get_i("shard_index"),
                ),
                truncated,
                source,
            },
        );
        self.order.push(doc_id.to_string());
        Ok(())
    }

    /// Build the envelope, backfill every missing page, and run cross-page boilerplate detection.
    fn emit<'py>(&mut self, py: Python<'py>, doc_id: &str) -> PyResult<Py<PyAny>> {
        let state = self
            .docs
            .get(doc_id)
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(doc_id.to_string()))?;
        let types = py.import(crate::python_bridge::pdf_types::MODULE)?;

        let mut ordered: Vec<Py<PyAny>> = Vec::with_capacity(state.total.max(0) as usize);
        let mut backfilled = false;
        for seq in 0..state.total {
            match state.pages.get(&seq) {
                Some(p) => ordered.push(p.clone_ref(py)),
                None => {
                    // A backfilled page renders to a flagged row (routing='FAILED', incomplete)
                    // with empty content — visible, never silently lost. `error` carries the
                    // stage exception when one was recorded; a page that simply never arrived
                    // says so, so `metadata['error']` is never NULL on a placeholder.
                    let error = state.errors.get(&seq).cloned().unwrap_or_else(|| {
                        "reduce: page was dropped by the parse pipeline without a result"
                            .to_string()
                    });
                    let placeholder = PageResult::failed("failed-reduce", error);
                    ordered.push(Py::new(py, placeholder)?.into_any());
                    backfilled = true;
                }
            }
        }

        let (page_offset, pages_total, source_unit_id, shard_index) = &state.anchors;
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("doc_id", doc_id)?;
        kwargs.set_item("page_count", state.total)?;
        kwargs.set_item("pages", ordered)?;
        // Truncated (LIMIT) OR any backfilled page => the parse is partial: `incomplete` keeps the
        // doc out of the cache and lets consumers filter it.
        kwargs.set_item("incomplete", state.truncated || backfilled)?;
        kwargs.set_item("page_offset", *page_offset)?;
        kwargs.set_item("pages_total", *pages_total)?;
        kwargs.set_item("source_unit_id", source_unit_id.clone())?;
        kwargs.set_item("shard_index", *shard_index)?;
        let mut envelope = types
            .getattr(crate::python_bridge::pdf_types::DOCUMENT_ENVELOPE)?
            .call((), Some(&kwargs))?;

        // Boilerplate demotion is the only doc-level block-model pass. Paragraph continuation is a
        // derived markdown-rendering concern: mutating blocks here would discard the absorbed
        // region's bbox and could move text out of its source page. Backfilled pages have no blocks
        // and are inert to demotion.
        envelope = py
            .import(crate::python_bridge::boilerplate::MODULE)?
            .call_method1(
                crate::python_bridge::boilerplate::DEMOTE_REPEATED,
                (envelope,),
            )?;

        let metadata = pyo3::types::PyDict::new(py);
        if let Some((source_id, _)) = &state.source {
            if let Some((outputs, shards)) = self.outputs.get(source_id) {
                metadata.set_item(SOURCE_RESULT_KEY, Py::new(py, outputs.emitted(*shards))?)?;
            }
        }
        Ok(Py::new(
            py,
            WorkUnit {
                payload: envelope.unbind(),
                parent_id: doc_id.to_string(),
                sequence: 0,
                total_in_parent: 1,
                metadata: metadata.unbind(),
                unit_id: crate::pdf::parse::parse_types::new_unit_id(py)?,
            },
        )?
        .into_any())
    }

    fn forget(&mut self, doc_id: &str) {
        let source = self
            .docs
            .remove(doc_id)
            .and_then(|state| state.source.map(|(id, _)| id));
        self.order.retain(|d| d != doc_id);
        if let Some(source_id) = source {
            if self
                .outputs
                .get(&source_id)
                .is_some_and(|(outputs, _)| outputs.is_finished())
            {
                self.outputs.remove(&source_id);
            }
        }
    }

    /// The source retired (its carriers are gone, or the stream ended): once none of its documents
    /// remain buffered, no further output of it can follow.
    fn finish_source_if_drained(&mut self, source_id: &str) {
        let buffered = self
            .docs
            .values()
            .any(|state| state.source.as_ref().is_some_and(|(id, _)| id == source_id));
        if !buffered {
            if let Some((outputs, _)) = self.outputs.remove(source_id) {
                outputs.finish();
            }
        }
    }

    /// Account for `seq` on `doc_id` and queue the document if its fence is now met.
    fn account(&mut self, py: Python<'_>, doc_id: &str, seq: i64) -> PyResult<()> {
        let done = {
            let state = self.docs.get_mut(doc_id).expect("registered above");
            state.seen.insert(seq);
            state.seen.len() as i64 >= state.total
        };
        if !done {
            return Ok(());
        }
        let out = self.emit(py, doc_id)?;
        self.mark_completed(doc_id);
        self.forget(doc_id);
        self.out.push((None, out));
        Ok(())
    }
}

impl NativeStage for ReducerStage {
    fn idle_timeout(&self) -> Option<std::time::Duration> {
        self.source_scope
            .as_ref()
            .map(|_| crate::pipeline_rt::PENDING_WORK_POLL)
    }

    fn flush_pending(&mut self, _py: Python<'_>) -> PyResult<()> {
        let mut retired = Vec::new();
        if let Some(scope) = &self.source_scope {
            while let Ok(end) = scope.ends.try_recv() {
                retired.push(end.source_id.clone());
                // This is an explicit retirement fence, NOT a timeout deciding that a page is
                // missing. All processing carriers are gone, so finalize this source alone.
                self.pending_flush.extend(
                    self.order
                        .iter()
                        .filter(|doc_id| {
                            self.docs.get(*doc_id).is_some_and(|state| {
                                state
                                    .source
                                    .as_ref()
                                    .is_some_and(|(id, _)| *id == end.source_id)
                            })
                        })
                        .cloned(),
                );
            }
        }
        // A retired source with nothing buffered (its shards all emitted, or none ever arrived)
        // has no further output: its slot returns once what it emitted is consumed.
        for source_id in retired {
            self.finish_source_if_drained(&source_id);
        }
        Ok(())
    }

    fn poll(&mut self, py: Python<'_>) -> PyResult<Option<Routed>> {
        if let Some(routed) = self.out.take() {
            return Ok(Some(routed));
        }
        // End-of-stream: release the incomplete docs one at a time, so the driver keeps its
        // per-item backpressure over the flush too.
        match self.pending_flush.pop_front() {
            Some(doc_id) => {
                let source = self
                    .docs
                    .get(&doc_id)
                    .and_then(|state| state.source.as_ref().map(|(id, _)| id.clone()));
                let result = self.emit(py, &doc_id)?;
                self.mark_completed(&doc_id);
                self.forget(&doc_id);
                // A retired or end-of-stream source emits what it has; nothing more can follow.
                if let Some(source_id) = source {
                    self.finish_source_if_drained(&source_id);
                }
                Ok(Some((None, result)))
            }
            None => Ok(None),
        }
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if is_error_envelope(item) {
            let env = item.cast::<ErrorEnvelope>()?;
            let failed = env.get().item.bind(py);
            // A PAGE-level failure carries decompose's anchor keys — account for its sequence so
            // the doc still emits a full page set (the slot is backfilled at emit). A DOC-level
            // error (the bytes couldn't be decomposed) has no anchors: pass it through so
            // DrivePipeline can publish a document failure with unknown page identity.
            let is_page_level = failed.is_instance_of::<WorkUnit>()
                && failed
                    .cast::<WorkUnit>()
                    .map(|u| {
                        u.get()
                            .metadata
                            .bind(py)
                            .contains("doc_pages_total")
                            .unwrap_or(false)
                    })
                    .unwrap_or(false);
            if !is_page_level {
                let out = source_failure(py, env)?;
                self.out.push((None, out));
                return Ok(());
            }
            let unit = failed.cast::<WorkUnit>()?;
            let (doc_id, total, seq) = {
                let u = unit.get();
                (u.parent_id.clone(), u.total_in_parent, u.sequence)
            };
            if self.completed.contains(&doc_id) {
                return Ok(());
            }
            let meta = unit.get().metadata.bind(py).clone();
            self.register(&doc_id, total, &meta)?;
            let message = env.get().failure_message(py);
            self.docs
                .get_mut(&doc_id)
                .expect("registered above")
                .errors
                .insert(seq, message);
            self.account(py, &doc_id, seq)?;
            return Ok(());
        }

        let unit = item.cast::<WorkUnit>()?;
        let (doc_id, total, seq) = {
            let u = unit.get();
            (u.parent_id.clone(), u.total_in_parent, u.sequence)
        };
        // Late arrival after we already emitted (at-least-once safety): drop, don't re-emit.
        if self.completed.contains(&doc_id) {
            return Ok(());
        }
        let meta = unit.get().metadata.bind(py).clone();
        self.register(&doc_id, total, &meta)?;
        self.docs
            .get_mut(&doc_id)
            .expect("registered above")
            .pages
            .insert(seq, unit.get().payload.clone_ref(py));
        self.account(py, &doc_id, seq)?;
        Ok(())
    }

    fn flush(&mut self, _py: Python<'_>) -> PyResult<()> {
        // Any doc whose pages never all resolved (some dropped without an error). The envelope
        // build backfills the gaps, so it still emits `total` rows, flagged incomplete.
        if let Some(scope) = &self.source_scope {
            // All upstreams ended. Global EOF now covers every remaining source fence, including
            // a last retirement notification racing with EOS. Do not leave a queued notification
            // holding a credit in a caller-retained source feed after the reducer has retired.
            scope.close();
        }
        self.pending_flush = self
            .order
            .iter()
            .filter(|d| !self.completed.contains(*d))
            .cloned()
            .collect();
        // End of stream: a source with nothing left buffered has emitted all it ever will.
        let idle: Vec<String> = self.outputs.keys().cloned().collect();
        for source_id in idle {
            self.finish_source_if_drained(&source_id);
        }
        Ok(())
    }
}
